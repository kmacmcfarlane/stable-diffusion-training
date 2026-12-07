#!/usr/bin/env python3
"""Write the E1 evaluation prompts (Ideogram 4 JSON captions) for a trigger-phrase LoRA.

  make_e1_prompts.py --trigger T --aesthetics "..." --art-style "..." --out prompts.json

Transfer prompts (content unlike the dataset) and anchor prompts (dataset-like content), each in
the `phrase` form the LoRA is trained on, plus trigger ablations on two of them:
  phrase      "<T>. <content>" + fixed phrase in aesthetics/art_style (the training form)
  slug        "<T>. <content>" + neutral style fields
  phraseonly  "<content>"     + fixed phrase
  none        "<content>"     + neutral style fields
"""
from __future__ import annotations

import argparse
import json

NEUTRAL = {"aesthetics": "calm, balanced", "art_style": "painterly rendering with soft blended brushwork and moderate detail"}

SUBJECTS = [  # name, kind, content HLD, lighting, background, palette
    ("portrait", "transfer", "An elderly woman with silver hair seen head and shoulders, facing the viewer with a gentle smile.",
     "soft daylight from the upper left, gentle shadow on the right cheek", "A plain muted backdrop, lighter behind the head.",
     ["#C8A890", "#8A6A58", "#E8E0D8", "#5A5A60", "#3A3030", "#B0B8C0"]),
    ("street", "transfer", "A narrow city street at dusk with parked bicycles and lit shop windows receding to a vanishing point.",
     "warm light spilling from the shop windows at the lower left and right, cooler dim sky at the top", "A dusk sky band at the top above two rows of building facades.",
     ["#2A3048", "#E8A050", "#5A5060", "#C8C0B0", "#1A1820", "#7088A8"]),
    ("stilllife", "transfer", "A still life of three pears and a glass jug on a wooden table.",
     "single soft light from the left, long shadows to the right", "A dark wall above a wooden tabletop.",
     ["#B8A040", "#6A4A2A", "#E0D8C0", "#3A3028", "#8AA0A8", "#2A2420"]),
    ("animal", "transfer", "A red fox sitting in snow, looking to the right.",
     "bright overcast light, soft shadows below", "A snowy field fading to pale grey at the top.",
     ["#E8ECF0", "#C86030", "#F0F0F4", "#5A4038", "#A0A8B0", "#2A2A30"]),
    ("landscape", "transfer", "A mountain lake at sunrise with pine trees on the near shore and peaks reflected in still water.",
     "low warm sun behind the peaks at the top centre, cool shadow over the near shore", "Sky at the top, mountains in the middle band, water and shore at the bottom.",
     ["#F0B070", "#4A6A88", "#2A3A30", "#C8D0D8", "#8A6A70", "#1A2028"]),
    ("poster", "transfer", "A travel poster with the word 'LUMEN' in large letters above a lighthouse on a rocky coast.",
     "even bright light, a beam from the lighthouse toward the upper right", "Sea and sky split by a horizon line at the lower third.",
     ["#1A3A5A", "#F0E0C0", "#C84030", "#5A8AA8", "#2A2A2A", "#E8C060"]),
    ("anchor-mandala", "anchor", "A large radiant mandala filling the centre of a square frame, the surrounding space dense with ornament.",
     "bright white glow at the centre fading to deep colour at the corners", "Deep blue at the edges warming to gold near the centre.",
     ["#1A2A6A", "#F0D060", "#E8E8F0", "#8A3A9A", "#2A8AC0", "#C84A2A"]),
    ("anchor-figure", "anchor", "A seated meditating figure at the centre, a glowing disc behind the head, the rest of the frame dense with flowing forms.",
     "brightest at the upper centre behind the head, falling off to dark violet at the corners", "Deep violet and teal at the edges, warmer orange near the centre.",
     ["#3A1A5A", "#F0A040", "#1A6A7A", "#E8E0F0", "#C85A8A", "#0A0A20"]),
]
ABLATE = ("portrait", "landscape")


def caption(hld, aesthetics, art_style, lighting, background, palette):
    return {"high_level_description": hld,
            "style_description": {"aesthetics": aesthetics, "lighting": lighting, "medium": "painting",
                                  "art_style": art_style, "color_palette": palette},
            "compositional_deconstruction": {"background": background, "elements": []}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--aesthetics", required=True)
    ap.add_argument("--art-style", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = []
    for name, kind, hld, light, bg, pal in SUBJECTS:
        variants = ["phrase", "slug", "phraseonly", "none"] if name in ABLATE else ["phrase"]
        for v in variants:
            h = f"{a.trigger}. {hld}" if v in ("phrase", "slug") else hld
            st = (a.aesthetics, a.art_style) if v in ("phrase", "phraseonly") else (NEUTRAL["aesthetics"], NEUTRAL["art_style"])
            out.append({"name": f"{name}-{v}", "kind": kind, "variant": v, "caption": caption(h, *st, light, bg, pal)})
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"wrote {len(out)} prompts to {a.out}")


if __name__ == "__main__":
    main()
