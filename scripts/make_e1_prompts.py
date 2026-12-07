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

SUBJECTS = [  # name, kind, content HLD, lighting, background, palette  (~300 tokens per caption, close to
    # the training captions' length; Ideogram 4 draws a refusal card more often for short captions)
    ("portrait", "transfer",
     "An elderly woman with short silver hair and soft wrinkles, seen head and shoulders and facing the viewer with a gentle closed-mouth smile, wearing a dark green knitted cardigan over a pale collared blouse, a thin gold chain at her neck, centred in a vertical portrait.",
     "soft daylight from the upper left falling across the forehead and left cheek, a gentle shadow under the chin and on the right side of the face, a faint warm rim along the hair at the upper right, low overall contrast",
     "A plain muted backdrop of warm grey that is lighter directly behind the head and darkens toward the lower corners. The lower edge is a deeper brown-grey band behind the shoulders.",
     ["#C8A890", "#8A6A58", "#E8E0D8", "#5A5A60", "#3A3030", "#B0B8C0", "#2E4A3A", "#D8C8A8"]),
    ("street", "transfer",
     "A narrow cobblestone city street at dusk, lined with three-storey buildings on both sides, bicycles parked along the left wall and lit shop windows receding toward a vanishing point at the centre, a lone pedestrian with an umbrella walking away in the middle distance.",
     "warm amber light spilling from the shop windows at the lower left and lower right onto the wet cobbles, cooler dim blue light from the sky at the top, small bright points from street lamps along both upper sides, moderate contrast",
     "A dusk sky band of deep blue fading to violet at the top centre, above two converging rows of building facades in dark brown and grey. The lower third is wet cobblestone reflecting warm and cool light.",
     ["#2A3048", "#E8A050", "#5A5060", "#C8C0B0", "#1A1820", "#7088A8", "#8A6A48", "#F0D090"]),
    ("stilllife", "transfer",
     "A still life of three ripe pears, one lying on its side, beside a tall clear glass jug half full of water and a folded white linen cloth, arranged on a worn wooden table and seen from slightly above.",
     "a single soft light from the left casting long shadows to the right across the tabletop, bright highlights on the glass rim and the pear skins, deep shadow in the upper right corner, moderate to high contrast",
     "A dark olive-brown wall fills the upper two thirds, slightly lighter on the left. The lower third is a wooden tabletop with visible grain running left to right.",
     ["#B8A040", "#6A4A2A", "#E0D8C0", "#3A3028", "#8AA0A8", "#2A2420", "#D8C870", "#F4F0E8"]),
    ("animal", "transfer",
     "A red fox sitting upright in fresh snow, its bushy tail curled around its front paws, head turned to the right with ears up and amber eyes alert, a few snowflakes falling, the fox centred and filling the lower half of a square frame.",
     "bright overcast light from above with soft shadows below the fox and inside the paw prints, a slightly brighter area at the upper left, low contrast overall with crisp detail in the fur",
     "A snowy field that is pure white in the foreground and fades to pale grey haze toward the top. A row of faint bare trees runs along the upper edge.",
     ["#E8ECF0", "#C86030", "#F0F0F4", "#5A4038", "#A0A8B0", "#2A2A30", "#E09050", "#C8CCD4"]),
    ("landscape", "transfer",
     "A mountain lake at sunrise with tall pine trees on the near shore at the left, a range of snow-capped peaks across the middle, and the peaks mirrored in perfectly still water, a small wooden dock reaching into the lake at the lower right.",
     "a low warm sun just behind the peaks at the top centre casting a golden glow along the ridgeline, cool blue shadow over the near shore and the water at the bottom, soft mist on the water in the middle band",
     "Sky at the top shading from pale gold near the peaks to clear blue at the upper corners, mountains in the middle band, and still water with mirrored reflections across the lower half. The near shore at the lower left is dark green and brown.",
     ["#F0B070", "#4A6A88", "#2A3A30", "#C8D0D8", "#8A6A70", "#1A2028", "#E8D8B0", "#6A8AA8"]),
    ("poster", "transfer",
     "A vintage travel poster with the word 'LUMEN' in large bold cream letters across the top third, above a white and red lighthouse standing on a rocky coast, waves breaking against the rocks and two seagulls in the sky.",
     "even bright light across the whole frame, a pale beam from the lighthouse lamp fanning toward the upper right, flat poster-style shading with little cast shadow",
     "Sea and sky split by a horizon line at the lower third: a flat dark-blue sky above and a lighter blue-green sea below. A band of grey rocks runs along the bottom edge.",
     ["#1A3A5A", "#F0E0C0", "#C84030", "#5A8AA8", "#2A2A2A", "#E8C060", "#F4F4F0", "#3A6A7A"]),
    ("anchor-mandala", "anchor",
     "A large radiant mandala filling the centre of a square frame, with concentric bands of petal shapes and small circles around a glowing core, the surrounding space dense with ornament that thins toward the corners.",
     "bright white glow at the centre fading through gold to deep colour at the corners, soft halos around the inner rings, high contrast between the luminous core and the darker outer field",
     "Deep blue at the edges and corners warming to gold and orange near the centre. The ground is densely patterned everywhere outside the mandala's outer ring.",
     ["#1A2A6A", "#F0D060", "#E8E8F0", "#8A3A9A", "#2A8AC0", "#C84A2A", "#F4A040", "#0A1030"]),
    ("anchor-figure", "anchor",
     "A seated meditating figure at the centre with crossed legs and open hands resting on the knees, a large glowing disc behind the head, the rest of the frame dense with flowing forms that curl outward from the figure.",
     "brightest at the upper centre behind the head, light radiating outward in soft rays, falling off to dark violet at the corners, warm rim light along the figure's outline",
     "Deep violet and teal at the edges, warmer orange and gold near the centre behind the figure. The lower edge is a dark band of curling forms.",
     ["#3A1A5A", "#F0A040", "#1A6A7A", "#E8E0F0", "#C85A8A", "#0A0A20", "#F4D080", "#5A2A7A"]),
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
