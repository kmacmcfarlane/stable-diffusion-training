#!/usr/bin/env python3
"""Image -> Ideogram 4 structured JSON captions.

Subcommands:
  prompt     print the system prompt and user text for one image (for captioners run by hand,
             e.g. Claude sub-agents)
  caption    caption images through an OpenAI-compatible chat endpoint (llama-server, vLLM, ...)
  normalize  turn raw model outputs (<stem>.raw.txt) into normalised captions (<stem>.json)
  check      run Ideogram's caption verifier and count Qwen3-VL tokens (needs musubi-tuner's
             venv: run with its python)
  variants   derive ablation variants from full captions (no bboxes, no element palettes, ...)

Output layout of a captioner run directory:
  <stem>.raw.txt   the model's raw reply
  <stem>.json      normalised caption, minified exactly as Ideogram's pipeline serialises it
  run.jsonl        one line per image: timing, usage, parse status

Bboxes: every captioner is asked for x-first [x1,y1,x2,y2] boxes (what vision models emit
natively); normalisation converts them to Ideogram's [ymin,xmin,ymax,xmax].
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import time
import urllib.request
from math import gcd
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PROMPT = HERE / "prompts" / "ideogram4_image_caption_v1.md"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

MEDIUMS = {"photograph", "illustration", "painting", "3d_render", "graphic_design"}
MEDIUM_ALIASES = {
    "photo": "photograph",
    "3d render": "3d_render",
    "3d-render": "3d_render",
    "3d": "3d_render",
    "render": "3d_render",
    "graphic design": "graphic_design",
    "digital painting": "painting",
    "digital art": "illustration",
}
STYLE_ORDER_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
STYLE_ORDER_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
IMAGE_PALETTE_MAX = 16
ELEMENT_PALETTE_MAX = 5
HEX6 = re.compile(r"^#?([0-9A-Fa-f]{6})$")
HEX3 = re.compile(r"^#?([0-9A-Fa-f]{3})$")


# ---------------------------------------------------------------- serialisation

def dumps(caption: dict) -> str:
    """Ideogram's pipeline serialisation: minified, non-ASCII kept."""
    return json.dumps(caption, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------- prompt

def aspect_ratio(width: int, height: int, max_den: int = 16) -> str:
    g = gcd(width, height)
    rw, rh = width // g, height // g
    if rw <= max_den and rh <= max_den:
        return f"{rw}:{rh}"
    target = width / height
    best = min(
        ((abs(max(1, round(target * q)) / q - target), max(1, round(target * q)), q) for q in range(1, max_den + 1))
    )
    return f"{best[1]}:{best[2]}"


def build_prompt(prompt_path: Path, ar: str, dataset_instructions: str) -> tuple[str, str]:
    text = prompt_path.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    _, _, rest = text.partition("[SYSTEM]")
    system, _, user = rest.partition("[USER]")
    system = system.replace("{{dataset_instructions}}", dataset_instructions.strip() or "None.").strip()
    user = user.replace("{{aspect_ratio}}", ar).strip()
    return system, user


# ---------------------------------------------------------------- normalisation

def extract_json(raw: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    for candidate in (text[start : end + 1], close_brackets(text[start:])):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        return obj if isinstance(obj, dict) else None
    return None


def close_brackets(text: str) -> str:
    """Append the closers a truncated or under-closed JSON object is missing (small models
    sometimes drop the final brace). Strings are skipped; nothing else is repaired."""
    stack, in_str, esc = [], False, False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    return text.rstrip() + "".join(reversed(stack))


def norm_hex(c) -> str | None:
    if not isinstance(c, str):
        return None
    s = c.strip()
    m = HEX6.match(s)
    if m:
        return "#" + m.group(1).upper()
    m = HEX3.match(s)
    if m:
        return "#" + "".join(ch * 2 for ch in m.group(1)).upper()
    return None


def norm_palette(p, cap: int) -> list[str]:
    out: list[str] = []
    for c in p if isinstance(p, list) else []:
        h = norm_hex(c)
        if h and h not in out:
            out.append(h)
    return out[:cap]


def canon_medium(m) -> str:
    if not isinstance(m, str):
        return "illustration"
    key = m.strip().rstrip(".").strip().lower()
    if key in MEDIUMS:
        return key
    if key in MEDIUM_ALIASES:
        return MEDIUM_ALIASES[key]
    for token in ("photograph", "painting", "illustration", "graphic_design", "3d_render"):
        if token.replace("_", " ") in key or token in key:
            return token
    return m.strip()


def xyxy_to_yxyx(bbox) -> list[int] | None:
    """[x1,y1,x2,y2] (0-1000) -> Ideogram's [ymin,xmin,ymax,xmax], clamped; None if degenerate."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    clamp = lambda v: max(0, min(1000, round(v)))
    x1, x2 = sorted((clamp(x1), clamp(x2)))
    y1, y2 = sorted((clamp(y1), clamp(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return [y1, x1, y2, x2]


def normalize(data: dict, bbox_order: str = "xyxy", strip_bbox: bool = False) -> dict:
    """Coerce a parsed caption into the verifier's schema and key orders.

    bbox_order: 'xyxy' when the captioner was asked for x-first boxes (our prompt),
    'yxyx' when boxes are already in Ideogram order.
    """
    sd_in = data.get("style_description") if isinstance(data.get("style_description"), dict) else {}
    medium = canon_medium(sd_in.get("medium"))
    is_photo = medium == "photograph"
    sd: dict = {}
    for key in STYLE_ORDER_PHOTO if is_photo else STYLE_ORDER_ART:
        if key == "medium":
            sd["medium"] = medium
        elif key == "color_palette":
            sd["color_palette"] = norm_palette(sd_in.get("color_palette"), IMAGE_PALETTE_MAX)
        elif key == "photo":
            sd["photo"] = str(sd_in.get("photo") or sd_in.get("art_style") or "")
        elif key == "art_style":
            sd["art_style"] = str(sd_in.get("art_style") or sd_in.get("photo") or "")
        else:
            sd[key] = str(sd_in.get(key, ""))

    cd_in = data.get("compositional_deconstruction") if isinstance(data.get("compositional_deconstruction"), dict) else {}
    elements = []
    for el in cd_in.get("elements", []) if isinstance(cd_in.get("elements"), list) else []:
        if not isinstance(el, dict):
            continue
        etype = "text" if el.get("type") == "text" else "obj"
        out: dict = {"type": etype}
        if "bbox" in el and not strip_bbox:
            box = xyxy_to_yxyx(el["bbox"]) if bbox_order == "xyxy" else xyxy_to_yxyx(
                [el["bbox"][1], el["bbox"][0], el["bbox"][3], el["bbox"][2]] if isinstance(el["bbox"], list) and len(el["bbox"]) == 4 else None
            )
            if box:
                out["bbox"] = box
        if etype == "text":
            out["text"] = str(el.get("text", ""))
        out["desc"] = str(el.get("desc", ""))
        pal = norm_palette(el.get("color_palette"), ELEMENT_PALETTE_MAX)
        if pal:
            out["color_palette"] = pal
        elements.append(out)

    return {
        "high_level_description": str(data.get("high_level_description", "")),
        "style_description": sd,
        "compositional_deconstruction": {"background": str(cd_in.get("background", "")), "elements": elements},
    }


# ---------------------------------------------------------------- variants (scope 3 ablations)

def variant(caption: dict, name: str) -> dict:
    c = json.loads(json.dumps(caption))
    els = c["compositional_deconstruction"]["elements"]
    if name in ("no_bbox", "minimal"):
        for e in els:
            e.pop("bbox", None)
    if name in ("no_element_palette", "minimal"):
        for e in els:
            e.pop("color_palette", None)
    if name == "no_style_detail":
        sd = c["style_description"]
        sd["aesthetics"] = ""
        if "art_style" in sd:
            sd["art_style"] = ""
    return c


VARIANTS = ("full", "no_bbox", "no_element_palette", "no_style_detail", "minimal")  # no_bbox/minimal only matter for boxed captions


# ---------------------------------------------------------------- captioning via OpenAI-compatible API

def encode_image(path: Path, max_side: int) -> tuple[str, int, int]:
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        im = im.convert("RGB")
        if max(w, h) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode(), w, h


def chat(base_url: str, model: str, system: str, user: str, image_b64: str, max_tokens: int, temperature: float, timeout: int, extra: dict) -> dict:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    {"type": "text", "text": user},
                ],
            },
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        **extra,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def list_images(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTS)
        elif p.suffix == ".txt":
            base = p.parent
            out += [Path(l.strip()) if Path(l.strip()).is_absolute() else base / l.strip() for l in p.read_text().splitlines() if l.strip()]
        else:
            out.append(p)
    return out


def caption_files(d: Path) -> list[Path]:
    return sorted(f for f in d.glob("*.json") if f.name != "check.json")


def cmd_prompt(a):
    from PIL import Image

    with Image.open(a.image) as im:
        w, h = im.size
    system, user = build_prompt(Path(a.prompt), aspect_ratio(w, h), read_opt(a.dataset_instructions))
    print("=== SYSTEM ===\n" + system + "\n=== USER ===\n" + user)


def read_opt(path: str | None) -> str:
    return Path(path).read_text(encoding="utf-8") if path else ""


def cmd_caption(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = json.loads(a.extra_body) if a.extra_body else {}
    instructions = read_opt(a.dataset_instructions)
    for img in list_images(a.images):
        stem = img.stem
        if (out / f"{stem}.raw.txt").exists() and not a.overwrite:
            print(f"skip {stem}")
            continue
        b64, w, h = encode_image(img, a.max_side)
        system, user = build_prompt(Path(a.prompt), aspect_ratio(w, h), instructions)
        rec = {"image": str(img), "model": a.model, "width": w, "height": h, "attempts": []}
        raw, parsed = "", None
        for attempt in range(a.retries + 1):
            body = dict(extra)
            temp = a.temperature + a.retry_temp_step * attempt
            if attempt:
                body["repeat_penalty"] = round(float(extra.get("repeat_penalty", 1.0)) + 0.05 * attempt, 3)
            t0 = time.time()
            att = {"temperature": temp, "repeat_penalty": body.get("repeat_penalty")}
            try:
                resp = chat(a.base_url, a.model, system, user, b64, a.max_tokens, temp, a.timeout, body)
                raw = resp["choices"][0]["message"].get("content") or ""
                att.update(usage=resp.get("usage"), finish=resp["choices"][0].get("finish_reason"))
            except Exception as e:  # keep going; record the failure
                raw = ""
                att["error"] = repr(e)
            att["seconds"] = round(time.time() - t0, 1)
            parsed = extract_json(raw) if att.get("finish") != "length" else None
            att["parsed"] = parsed is not None
            rec["attempts"].append(att)
            if parsed is not None:
                break
        rec["seconds"] = round(sum(x["seconds"] for x in rec["attempts"]), 1)
        rec["parsed"] = parsed is not None
        (out / f"{stem}.raw.txt").write_text(raw, encoding="utf-8")
        if parsed is not None:
            (out / f"{stem}.json").write_text(dumps(normalize(parsed, a.bbox_order, a.strip_bbox)), encoding="utf-8")
        with open(out / "run.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{stem}: {rec['seconds']}s attempts={len(rec['attempts'])} parsed={rec['parsed']}", flush=True)


def cmd_normalize(a):
    for d in map(Path, a.dirs):
        for raw in sorted(d.glob("*.raw.txt")):
            stem = raw.name[: -len(".raw.txt")]
            parsed = extract_json(raw.read_text(encoding="utf-8"))
            if parsed is None:
                print(f"{d.name}/{stem}: unparseable")
                continue
            (d / f"{stem}.json").write_text(dumps(normalize(parsed, a.bbox_order, a.strip_bbox)), encoding="utf-8")


def cmd_check(a):
    from musubi_tuner.ideogram4.caption_verifier import CaptionVerifier
    from musubi_tuner.ideogram4.ideogram4_utils import load_ideogram4_tokenizer

    verifier = CaptionVerifier()
    tok = load_ideogram4_tokenizer()
    for d in map(Path, a.dirs):
        rows = []
        for f in caption_files(d):
            raw = f.read_text(encoding="utf-8")
            warns = verifier.verify_raw(raw)
            msgs = [{"role": "user", "content": [{"type": "text", "text": raw}]}]
            n = len(tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)["input_ids"])
            cap = json.loads(raw)
            els = cap["compositional_deconstruction"]["elements"]
            rows.append(
                {
                    "stem": f.stem,
                    "tokens": n,
                    "warnings": warns,
                    "elements": len(els),
                    "bboxes": sum("bbox" in e for e in els),
                    "element_palettes": sum("color_palette" in e for e in els),
                    "medium": cap["style_description"].get("medium"),
                }
            )
        (d / "check.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        if rows:
            toks = sorted(r["tokens"] for r in rows)
            ok = sum(not r["warnings"] for r in rows)
            print(
                f"{d.name}: {len(rows)} captions, {ok} pass verifier, tokens min/med/max {toks[0]}/{toks[len(toks)//2]}/{toks[-1]}, "
                f"over 2048: {sum(t > 2048 for t in toks)}"
            )
            for r in rows:
                if r["warnings"]:
                    print(f"  {r['stem']}: {r['warnings'][:3]}")


def cmd_variants(a):
    src = Path(a.src)
    for name in a.names:
        out = Path(a.out) / name
        out.mkdir(parents=True, exist_ok=True)
        for f in caption_files(src):
            cap = json.loads(f.read_text(encoding="utf-8"))
            (out / f.name).write_text(dumps(variant(cap, name)), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prompt")
    s.add_argument("image")
    s.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    s.add_argument("--dataset-instructions")
    s.set_defaults(fn=cmd_prompt)

    s = sub.add_parser("caption")
    s.add_argument("images", nargs="+", help="image files, directories, or .txt lists of image paths")
    s.add_argument("--out", required=True)
    s.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    s.add_argument("--model", default="local")
    s.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    s.add_argument("--dataset-instructions")
    s.add_argument("--max-side", type=int, default=1536, help="longest image side sent to the model")
    s.add_argument("--max-tokens", type=int, default=8192)
    s.add_argument("--temperature", type=float, default=0.2)
    s.add_argument("--timeout", type=int, default=900)
    s.add_argument("--extra-body", help="JSON merged into the request body")
    s.add_argument("--bbox-order", choices=("xyxy", "yxyx"), default="xyxy")
    s.add_argument("--strip-bbox", action="store_true", help="drop any bbox the model emits")
    s.add_argument("--retries", type=int, default=2, help="extra tries when the reply is cut off or unparseable")
    s.add_argument("--retry-temp-step", type=float, default=0.15)
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_caption)

    s = sub.add_parser("normalize")
    s.add_argument("dirs", nargs="+")
    s.add_argument("--bbox-order", choices=("xyxy", "yxyx"), default="xyxy")
    s.add_argument("--strip-bbox", action="store_true")
    s.set_defaults(fn=cmd_normalize)

    s = sub.add_parser("check")
    s.add_argument("dirs", nargs="+")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("variants")
    s.add_argument("src")
    s.add_argument("--out", required=True)
    s.add_argument("--names", nargs="+", default=list(VARIANTS[1:]), choices=VARIANTS)
    s.set_defaults(fn=cmd_variants)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
