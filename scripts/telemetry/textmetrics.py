"""OCR text scoring: character error rate (CER) and normalised edit distance (NED).

Strings are normalised before scoring (NFKC, casefold, every non-alphanumeric run -> one space,
trimmed), because ornate display lettering is read with arbitrary case and spacing.

  cer(hyp, ref)       = lev(hyp, ref) / len(ref)            (can exceed 1)
  ned(hyp, ref)       = lev(hyp, ref) / max(len(hyp), len(ref))   (in [0, 1])
  substring_cer(ref, hyp) = min over substrings s of hyp of lev(ref, s) / len(ref)
                        (scores one title line inside a read that also holds other text)
"""
from __future__ import annotations

import re
import unicodedata

_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def normalise(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").casefold()
    return _NON_ALNUM.sub(" ", s).strip()


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def substring_distance(ref: str, hyp: str) -> int:
    """Semi-global edit distance: ref aligned against the best-matching substring of hyp."""
    prev = [0] * (len(hyp) + 1)  # free start anywhere in hyp
    for i, cr in enumerate(ref, 1):
        cur = [i]
        for j, ch in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cr != ch)))
        prev = cur
    return min(prev)  # free end anywhere in hyp


def cer(hyp: str, ref: str) -> float:
    h, r = normalise(hyp), normalise(ref)
    if not r:
        return float("nan")
    return levenshtein(h, r) / len(r)


def ned(hyp: str, ref: str) -> float:
    h, r = normalise(hyp), normalise(ref)
    m = max(len(h), len(r))
    return 0.0 if m == 0 else levenshtein(h, r) / m


def substring_cer(ref: str, hyp: str) -> float:
    h, r = normalise(hyp), normalise(ref)
    if not r:
        return float("nan")
    return substring_distance(r, h) / len(r)


def text_targets(caption: dict) -> list[str]:
    """Text elements of an Ideogram JSON caption in reading order (bbox ymin, then xmin)."""
    els = (caption.get("compositional_deconstruction") or {}).get("elements") or []
    texts = [e for e in els if e.get("type") == "text" and e.get("text")]
    texts.sort(key=lambda e: (e.get("bbox") or [0, 0])[:2])
    return [e["text"] for e in texts]


def main_target(caption: dict) -> str:
    """The text element with the largest bbox area (the title line)."""
    els = (caption.get("compositional_deconstruction") or {}).get("elements") or []
    texts = [e for e in els if e.get("type") == "text" and e.get("text")]
    if not texts:
        return ""

    def area(e):
        b = e.get("bbox") or [0, 0, 0, 0]
        return (b[2] - b[0]) * (b[3] - b[1])
    return max(texts, key=area)["text"]
