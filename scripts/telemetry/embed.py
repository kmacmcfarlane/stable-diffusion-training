"""Image embedders (GPU, fp16) and a per-model embedding cache keyed by file sha256.

Models (all loaded together, < 6 GB VRAM in fp16; images decoded once and fed to every model):
  dinov2   facebook/dinov2-large, pooled CLS; views 'center' (square crop) and 'pad' (letterbox)
  siglip2  google/siglip2-so400m-patch14-384, projected image features; same views
  csd      CSD ViT-L (tomg-group-umd/CSD-ViT-L), style head; 'full' = resize 224 + centre crop
           (the CSD repo's transforms_branch0) and 'tiles' = mean of a 2x2 grid of tile embeddings
  sscd     sscd_disc_mixup torchscript, 'full' = squash to 320x320 (SSCD README example)
  dreamsim DreamSim ensemble embedding, its own preprocess (squash to 224x224)

The CSD backbone is built with open_clip ('ViT-L-14-quickgelu', no pretrained weights; the same
module names as OpenAI CLIP's visual tower that the CSD repo wraps) and loaded from the CSD
checkpoint; loading is strict on the backbone keys, so a mismatch fails loudly.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


def square_view(im: Image.Image, view: str) -> Image.Image:
    w, h = im.size
    if view == "center":
        s = min(w, h)
        return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    if view == "pad":
        s = max(w, h)
        mean = tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0))
        out = Image.new("RGB", (s, s), mean)
        out.paste(im, ((s - w) // 2, (s - h) // 2))
        return out
    raise ValueError(view)


def tiles_2x2(im: Image.Image) -> list[Image.Image]:
    w, h = im.size
    return [im.crop((x * w // 2, y * h // 2, (x + 1) * w // 2, (y + 1) * h // 2))
            for y in range(2) for x in range(2)]


class Cache:
    """{key: vector} in one npz per model, saved after each update (as skew_metric.py)."""

    def __init__(self, path: Path):
        self.path = path
        self.d: dict[str, np.ndarray] = {}
        if path.is_file():
            z = np.load(path, allow_pickle=False)
            self.d = dict(zip(z["keys"].tolist(), z["emb"]))

    def __contains__(self, k):
        return k in self.d

    def get(self, k):
        return self.d[k]

    def put(self, k, v):
        self.d[k] = np.asarray(v, np.float32)

    def save(self):
        if not self.d:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ks = list(self.d)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, keys=np.array(ks), emb=np.stack([self.d[k] for k in ks]))
        os.replace(tmp, self.path)


class Models:
    """All embedders; prep() runs on CPU threads, run() on the GPU."""

    def __init__(self, weights_dir: Path, device="cuda", which=("dinov2", "siglip2", "csd", "sscd", "dreamsim")):
        import torch
        import torchvision.transforms as T
        self.torch, self.device, self.which = torch, device, list(which)
        self.dtype = torch.float16
        self.versions = {"torch": torch.__version__}
        if "dinov2" in which or "siglip2" in which:
            import transformers
            from transformers import AutoImageProcessor, AutoModel
            self.versions["transformers"] = transformers.__version__
        self.m, self.prep_fns = {}, {}
        if "dinov2" in which:
            name = "facebook/dinov2-large"
            proc = AutoImageProcessor.from_pretrained(name)
            self.m["dinov2"] = AutoModel.from_pretrained(name, dtype=self.dtype).to(device).eval()
            self.prep_fns["dinov2"] = lambda im, p=proc: p(images=im, return_tensors="pt")["pixel_values"][0]
            self.versions["dinov2"] = name
        if "siglip2" in which:
            name = "google/siglip2-so400m-patch14-384"
            proc = AutoImageProcessor.from_pretrained(name)
            self.m["siglip2"] = AutoModel.from_pretrained(name, dtype=self.dtype).to(device).eval()
            self.prep_fns["siglip2"] = lambda im, p=proc: p(images=im, return_tensors="pt")["pixel_values"][0]
            self.versions["siglip2"] = name
        if "csd" in which:
            self.m["csd"] = self._load_csd(weights_dir / "csd-vit-l" / "pytorch_model.bin")
            t = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                           T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
            self.prep_fns["csd"] = t
            self.versions["csd"] = "tomg-group-umd/CSD-ViT-L (open_clip ViT-L-14-quickgelu backbone)"
        if "sscd" in which:
            self.m["sscd"] = torch.jit.load(str(weights_dir / "sscd_disc_mixup.torchscript.pt")).to(device).eval()
            self.prep_fns["sscd"] = T.Compose([T.Resize((320, 320), interpolation=T.InterpolationMode.BICUBIC),
                                               T.ToTensor(), T.Normalize(IMNET_MEAN, IMNET_STD)])
            self.versions["sscd"] = "sscd_disc_mixup.torchscript"
        if "dreamsim" in which:
            import dreamsim as ds
            model, _ = ds.dreamsim(pretrained=True, device=device, cache_dir=str(weights_dir / "dreamsim"))
            self.m["dreamsim"] = model
            self.prep_fns["dreamsim"] = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                                                   T.ToTensor()])
            self.versions["dreamsim"] = "dreamsim ensemble " + getattr(ds, "__version__", "0.2.1")

    def _load_csd(self, path: Path):
        import open_clip
        torch = self.torch
        model = open_clip.create_model("ViT-L-14-quickgelu", pretrained=None)
        visual = model.visual
        st = path.with_name("csd_model.safetensors")
        if not st.is_file():
            convert_csd(path, st)
        from safetensors.torch import load_file
        sd = load_file(str(st))
        bb = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        visual.proj = None
        missing, unexpected = visual.load_state_dict(bb, strict=False)
        missing = [k for k in missing if k != "proj"]
        if missing or unexpected:
            raise RuntimeError(f"CSD backbone mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
        self.csd_style = sd["last_layer_style"].to(self.device, self.dtype)
        self.versions["open_clip"] = open_clip.__version__
        return visual.to(self.device, self.dtype).eval()

    # ---- per image (CPU thread) -> {(model, view): tensor or [tensors]}
    def prep(self, im: Image.Image, views=("center",)) -> dict:
        out = {}
        for v in views:
            sq = square_view(im, v)
            for name in ("dinov2", "siglip2"):
                if name in self.prep_fns:
                    out[(name, v)] = self.prep_fns[name](sq)
        if "csd" in self.prep_fns:
            out[("csd", "full")] = self.prep_fns["csd"](im)
            out[("csd", "tiles")] = [self.prep_fns["csd"](t) for t in tiles_2x2(im)]
        if "sscd" in self.prep_fns:
            out[("sscd", "full")] = self.prep_fns["sscd"](im)
        if "dreamsim" in self.prep_fns:
            out[("dreamsim", "full")] = self.prep_fns["dreamsim"](im)
        return out

    def _forward(self, name, x):
        torch = self.torch
        m = self.m[name]
        if name == "dinov2":
            return m(pixel_values=x).pooler_output
        if name == "siglip2":
            o = m.get_image_features(pixel_values=x)
            return o if isinstance(o, torch.Tensor) else o.pooler_output
        if name == "csd":
            return m(x) @ self.csd_style
        if name == "sscd":
            return m(x.float())
        if name == "dreamsim":
            return m.embed(x.float())
        raise KeyError(name)

    def run(self, preps: list[dict]) -> list[dict]:
        """Batched forward of every (model, view) in the preps -> [{(model, view): vec}]."""
        torch = self.torch
        keys = sorted({k for p in preps for k in p})
        out = [dict() for _ in preps]
        with torch.no_grad():
            for key in keys:
                name, view = key
                idx = [i for i, p in enumerate(preps) if key in p]
                if view == "tiles":
                    flat = [t for i in idx for t in preps[i][key]]
                    x = torch.stack(flat).to(self.device, self.dtype)
                    e = torch.nn.functional.normalize(self._forward(name, x).float(), dim=-1)
                    e = e.view(len(idx), -1, e.shape[-1]).mean(1)
                else:
                    x = torch.stack([preps[i][key] for i in idx]).to(self.device, self.dtype)
                    e = self._forward(name, x).float()
                e = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
                for j, i in enumerate(idx):
                    out[i][key] = e[j]
        return out


def convert_csd(src: Path, dst: Path):
    """One-time: the HF checkpoint is a full training pickle (optimizer, numpy scalars, args), which
    torch's weights_only loader refuses. Unpickle it once (source: the official HF repo), keep only
    the model tensors, and save them as safetensors; later loads never unpickle."""
    import torch
    from safetensors.torch import save_file
    ck = torch.load(str(src), map_location="cpu", weights_only=False)  # trusted official checkpoint, once
    sd = ck.get("model_state_dict", ck)
    sd = {k.replace("module.", "", 1): v.contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}
    save_file(sd, str(dst))


def log(*a):
    print(*a, file=sys.stderr, flush=True)
