"""XY (Generation 6) Pokemon-EX -> Scarlet & Violet ex: the other way from xycompose.py.

An XY Pokemon-EX print's own frame is taken off its art, and the card is then set by compose.py the way a Sword &
Shield V is (`python -m svrestyle card xyp-XY133`).

- The XY frame is known pixel for pixel (xyframe.py: the name bar, and the type's panel with the window's bottom bar,
  the weakness row and the rule box): what on the print matches it is frame, what differs is art popping out over it
  (the Pokemon's legs, its bubbles), which stays. The print's own words, numbers and icons (xyframe.own_print) and the
  rule box go whole. LaMa rebuilds what was taken off; most of it is the lower card, which the SV panel covers again.
- The XY art window is laid over the SV one (ART_ZOOM, 8.5%): the XY window's own frame (its side strips, the bars)
  goes under the SV border and bars, and what the XY art shows outside its window with it.
- The SV panel is mapped from the art's brightness as it is, and the effect text broken as a paragraph
  (PANEL_CONTRAST, MIN_TRACKING): the way a V is set would blotch the rebuilt lower card and space lines out.
- The card: TCGdex's record read as compose.read_card reads a V. "EX" becomes "ex", and so does "Pokémon-EX" in effect
  text; the name as the card prints it (PRINTED_NAMES: TCGdex writes Ash-Greninja without its hyphen); no regulation
  mark (XY printed none); a promo's copyright year read off its print (printed_year: the XY promos span 2013-2016). A promo prints its set box and number as Scarlet & Violet promos do ("XYP EN" 133), with the
  Scarlet & Violet Black Star promo mark for its rarity; a set card its number over the set's count and two stars.
"""
import functools
import re

import cv2
import numpy as np

from . import cache, compose, inpaint, tcg, xyframe
from .imaging import dilate, fill_holes, hsv, load_rgba, luminance, save_rgba

W, H = 733, 1024
CLEAN_VERSION = 4
FRAME_TOL = 16             # RGB levels (max channel) within which a print's pixel is the frame's (58% of XY133's panel)
PRINTED_NAMES = {"Ash Greninja": "Ash-Greninja"}
XY_SETS = re.compile(r"(xy\d+|xyp|g1|dc1)-")
# The XY art window (x 53-678 inside its frame's side strips, which end at 52 and start at 679 on XY133; y 110-506)
# laid over the SV one (x 27-705, a pixel under the border either side; y 94-523, under the name bar to under the
# window bar): the art zoomed this much about this point, so the XY window's frame goes under the SV border and bars.
ART_ZOOM, ZOOM_CENTRE = (705 - 27) / (678 - 53), (W / 2, 300.0)
# The SV panel over art that is mostly LaMa's (what lay under the XY panel): its brightness mapped as it is
# (compose.panel's contrast), not rank for rank, which stretches the near-flat fill into blotches; and the effect text
# broken as a paragraph (compose.text_block's min_tracking), not line by line, which spaces lines out by 2-3 px a
# letter where a long word just misses (XY133: 0.4-1.0 px).
PANEL_CONTRAST, MIN_TRACKING = 0.8, -0.6
# XY promos span years TCGdex's one set date does not: the copyright year's last figure ("©2016 Pokémon") is matched
# against prints of known years (©2014, ©2015, ©2016) and taken when it stands out by YEAR_MARGIN.
YEAR_FIGURES = {"4": ("xy3-20", "xyp-XY20"), "5": ("xy5-54",), "6": ("xy10-20", "g1-24")}
YEAR_BOX = (62, 976, 82, 993)
YEAR_MARGIN = 0.03


def is_xy_ex(card_id):
    return bool(XY_SETS.match(card_id)) and tcg.card(card_id).get("name", "").endswith(" EX")


def sv_wording(text):
    """Effect text as Scarlet & Violet prints it: a Pokemon-EX is a Pokemon ex."""
    return re.sub(r"Pok[eé]mon-EX\b", "Pokémon ex", text)


def read_card(card_id):
    """TCGdex's XY Pokemon-EX as compose.read_card's dict."""
    c = tcg.card(card_id)
    name = c.get("name", "")
    if c.get("category") != "Pokemon" or not name.endswith(" EX") or not XY_SETS.match(card_id):
        raise SystemExit(f"{card_id} is {name!r}: only XY Pokemon-EX convert from the XY frame")
    if name.startswith(("M ", "Primal ")) or c.get("stage") == "MEGA":
        raise SystemExit(f"{card_id}: Mega and Primal EX are not converted (their bar is not taken off yet)")
    types = c.get("types") or []
    if not types or types[0] not in xyframe.REFS:
        raise SystemExit(f"{card_id}: no XY frame for type {types[:1]} yet (have: {', '.join(xyframe.REFS)}); "
                         "the frame is matched off the print to take it off")
    s = tcg.set_info(c["set"]["id"])
    local = c.get("localId", "")
    promo = c["set"]["id"] == "xyp"
    official = (s.get("cardCount") or {}).get("official") or (c["set"].get("cardCount") or {}).get("official")
    digits = re.sub(r"\D", "", local)
    if promo:
        number = f"{int(digits):03d}" if digits else local          # XY133 -> 133, as Scarlet & Violet promos print
    else:
        number = f"{int(local):0{len(str(official))}d}/{official}" if local.isdigit() and official else local
    base = name[:-3].strip()
    printed = lambda t: sv_wording((t or "").replace("'", "’"))
    for b in (c.get("abilities") or []) + (c.get("attacks") or []):
        b["effect"] = printed(b.get("effect"))
        b["name"] = printed(b.get("name"))
    prefix = next((p for p in compose.PREFIXES if base.startswith(p + " ")), "")
    year = (s.get("releaseDate") or "")[:4]
    if promo:
        year = printed_year(tcg.scan(card_id), year)
    return {
        "id": card_id, "type": types[0], "prefix": prefix,
        "name": PRINTED_NAMES.get(base, base)[len(prefix):].strip(), "hp": str(c.get("hp", "")),
        "abilities": c.get("abilities") or [], "attacks": c.get("attacks") or [],
        "weakness": (c.get("weaknesses") or [None])[0], "resistance": (c.get("resistances") or [None])[0],
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "reg_mark": "", "set_code": ((s.get("abbreviation") or {}).get("official") or "").upper(),
        "number": number, "year": year,
        "stage": 0, "evolves_from": "", "portrait": "", "retype": False,
        "rarity_mark": "promo" if promo else "double",
    }


def _year_ink(scan):
    """How dark each pixel of the copyright year's last figure prints against the panel round it."""
    x0, y0, x1, y1 = YEAR_BOX
    lum = np.clip(luminance(scan[y0 - 12:y1 + 12, x0 - 12:x1 + 12, :3]), 0, 255).astype(np.uint8)
    bg = cv2.medianBlur(lum, 15).astype(np.float32)
    return np.clip((bg - lum) / np.maximum(bg - 40, 1), 0, 1)[12:-12, 12:-12]


def _ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


@functools.lru_cache(maxsize=1)
def _year_templates():
    return {d: [_year_ink(tcg.scan(c)) for c in ids] for d, ids in YEAR_FIGURES.items()}


def printed_year(scan, fallback):
    """The copyright year an XY print prints, or fallback when no figure stands out (XY133: 2016; its set: 2013)."""
    ink = _year_ink(scan)
    scores = []
    for figure, templates in _year_templates().items():
        best = -1.0
        for t in templates:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    moved = cv2.warpAffine(ink, np.float32([[1, 0, dx], [0, 1, dy]]), (t.shape[1], t.shape[0]))
                    best = max(best, _ncc(moved, t))
        scores.append((best, figure))
    scores.sort(reverse=True)
    return f"201{scores[0][1]}" if scores[0][0] - scores[1][0] >= YEAR_MARGIN else fallback


def xy_print(scan, type_name):
    """bool HxW: the XY frame and print on an XY EX scan: its name bar's and panel's pixels (as the type's clean
    layers show them, within FRAME_TOL), the rule box, and the print's own words, numbers and icons. Art popping out
    over the frame differs from it and is left."""
    rgb = scan[..., :3]
    out = xyframe.own_print(scan)
    for layer in (xyframe.bar(type_name, False), xyframe.panel(type_name)):
        on = layer[..., 3] > 127
        out |= on & (np.abs(rgb - layer[..., :3]).max(-1) <= FRAME_TOL)
    out |= xyframe.poly_alpha(xyframe.RULE_BOX) > 0.5
    # the window's bottom bar: its black, gold and silver (a print's own bar strays from the measured one), not the
    # art crossing it (the Pokemon's legs, bubbles: coloured)
    y0, y1 = xyframe.WINDOW_BAR
    band = np.zeros(out.shape, bool)
    band[y0 - 2:y1 + 2, xyframe.TUBE_X[0] - 6:xyframe.SLEEVE_X[1] + 4] = True
    hue, sat, val = hsv(rgb)
    bar_colours = (sat < 0.25) | (val < 0.2) | ((hue > 35) & (hue < 60) & (sat > 0.4))
    out |= band & bar_colours
    out = fill_holes(dilate(out, 1), max_area=60)     # anti-aliased edges, single frame pixels inside the art's grain
    return out | (scan[..., 3] < 255)                 # the transparent corners: LaMa must not see their black


def clean_art(card_id):
    """RGBA HxW: the XY print's art with its frame and print rebuilt by LaMa and its window laid onto the SV one
    (ART_ZOOM; cached), and the mask taken off (on the print)."""
    f = cache.path("art", f"{card_id}-from-xy-v{CLEAN_VERSION}.png")
    scan = tcg.scan(card_id)
    mask = xy_print(scan, (tcg.card(card_id).get("types") or ["Water"])[0])
    if f.exists():
        return load_rgba(f), mask
    art = inpaint.inpaint(scan, mask)
    cx, cy = ZOOM_CENTRE
    m = np.float32([[ART_ZOOM, 0, cx * (1 - ART_ZOOM)], [0, ART_ZOOM, cy * (1 - ART_ZOOM)]])
    art = cv2.warpAffine(art, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    art[..., 3] = scan[..., 3]
    save_rgba(art, f)
    return art, mask


def compose_card(card_id, opts, card=None):
    """-> (RGBA HxW, report): the XY Pokemon-EX set as a Scarlet & Violet ex by compose.py."""
    art, _ = clean_art(card_id)
    return compose.compose(card_id, opts, card=card or read_card(card_id), art=art, panel_contrast=PANEL_CONTRAST,
                           min_tracking=MIN_TRACKING)
