"""A Pokemon-GX print edited in place (the editor's GX, gxprint.py): its name and HP, abilities and attacks (its GX
attack too: cost, name, damage, text), weakness, resistance and retreat, in the Sun & Moon GX look, the way modern.py
edits a Scarlet & Violet print; its Stage pieces too (STAGE: gxstage.py, set on the print once its words are taken
off). Only what changed is taken off and set again; the rest keeps the print's pixels.

Every regular GX and TAG TEAM prints its text alike (measured on gxprint.SOURCES' 128 regular prints and its 31 TAG
TEAM, their TCG Live scans; README "Pokemon-GX kept as printed" has the numbers):
- Name: Gill Sans Bold 49.5 px at 0.90 width, pen at x 137.4 on baseline 77.5, the print's own GX logo 2.8 px after it
  (a TAG TEAM's smaller one: tag_logo); a regional prefix smaller. HP: the GX prints' own figures (hp_glyphs).
- Attacks: Sun & Moon's cost icons (icons, lifted) on slots 40.7 px apart from x 70.7, 16 px above the name's baseline;
  the name GillSans Condensed Bold 41 at 0.885 from x 236.3 (276.3 past a five-icon cost), every name in that column;
  the damage in the Scarlet & Violet damage figures (GX prints share them). An Ability: the prints' red badge, its name
  dark red in the same column.
- Effect text: Gill Sans Medium 26.3 px from x 58, 617 px wide, justified by word spacing (paragraph), black in a white
  keyline; italic in parentheses; Energy as its symbol.
- The blocks stack up from the GX banner: the last baseline 12 px over the banner's top, 34.25 px from a name to its
  text's first baseline, 28.6 px a line, 66 px from a block's last baseline to the next name (72 from a name alone).
  Without the GX attack they stack down to where the card's text ended (NO_GX_LAST), and a block whose text is as
  printed breaks it as the print does (Printed.lines).
- The GX attack: in the banner (y 722; a TAG TEAM's 693), its icons without the white ring; its name white, the attack
  names' face leant 0.2, the banner's white GX logo after it; a TAG TEAM's "+" after its icons; the damage white. Its
  text in blue under the banner at the print's own size and breaks (Printed.gx_set: the body's size on most prints,
  smaller for a long text), the GX reminder in Medium Italic (REMINDER_RATIO of it) with the blue GX logo.
- Weakness row: Sun & Moon's small icons, the values in the prints' own glyphs (row_glyphs).

Taking off (Printed): the original is set again and each piece moved onto the print (each block up or down to where
the print's ink lies under it, as modern.moves_as_printed moves an ex's); the print's letters as Sun & Moon prints
them (dark strokes keyed in white, gx.strokes) on those rows and on the print's own lines of text there, the cost icons
found on their slots and the badges, come off and LaMa rebuilds the art under them. The banner's content is set back
to the banner as the prints show it without (banner_template); the weakness row is filled along its rows
(modern.fill_band). Cached per print and edit (cleaned).
"""
import copy
import functools
import hashlib
import json
import re
import threading
import warnings

import cv2
import numpy as np

from . import cache, compose, gx, hybrid, inpaint, layers, lifted, tcg
from . import typeset as ts
from .imaging import dilate, fill_holes, hsv, load_rgba, luminance, put_sprite, save_rgba

W, H = 733, 1024
ASSET_VERSION = "1"       # lifted sprites, glyphs and the banner template: bump when what they hold changes
CLEAN_VERSION = 5         # cleaned prints: bump when what is taken off changes
SHINY_VERSION = 6         # ... a shiny full-art print's (shinyfill.py): bump when that fill changes

# What the editor changes, by group (changed): the name bar, the blocks above the GX banner, the GX attack, the row
# (the words taken off and set again); and STAGE, the Stage pieces top left (gxstage.py: set on the cleaned print).
GROUPS = ("name", "moves", "gx", "row")
STAGE = "stage"

# ---------------------------------------------------------------- inks
INK = np.array([24, 20, 19], np.float32)                   # black print (the cores of 25 attack names)
WHITE = np.array([255, 255, 255], np.float32)
KEYLINE = (np.array([248, 250, 248], np.float32), 2.3, 1.0)     # its white keyline: whole 2 px out, a third of the 3rd
BLUE = np.array([6, 93, 173], np.float32)                  # the GX attack's text (7 prints' cores)
RED = np.array([156, 22, 27], np.float32)                  # an Ability's name (4 prints)
UB_RED = np.array([231, 4, 8], np.float32)                 # an Ultra Beast's GX attack text (49 prints' cores)

# ---------------------------------------------------------------- name bar
NAME_FACE, NAME_SIZE, NAME_X, NAME_BASE, NAME_XSCALE = ts.BOLD, 49.5, 137.4, 77.5, 0.90
NAME_MIN_XSCALE = 0.6
PREFIX_RATIO, PREFIX_GAP = 0.62, 6          # "Alolan": smaller, on the same baseline
LOGO_GAP = 2.8                              # px from the name's pen end to the GX logo
LOGO_HP_GAP = 8                             # px the logo keeps clear of the HP label
# The HP: the Scarlet & Violet figures (lifted.coverage("hp")) scaled HP_SCALE about their bottom right, moved there.
HP_SCALE, HP_SV_CORNER, HP_GX_CORNER = 1.02, (636.0, 86.0), (639.0, 91.0)

# ---------------------------------------------------------------- abilities and attacks
ATK_FACE, ATK_SIZE, ATK_XSCALE = ts.COND_BOLD, 41.0, 0.885
COL_X, COL_GAP = 236.3, 21.7                # the names' column; past the widest cost: its last icon's rim + this
COST_X0, COST_PITCH, COST_DY = 70.7, 40.7, -16.0
COST_R = 21.1                               # a cost icon with its white ring
BANNER_R = 18.5                             # an icon in the GX banner (no white ring)
ROW_R = 12.6                                # the weakness row's icons
DMG_RIGHT = 676                             # (the Scarlet & Violet damage glyphs end here; lifted)
BODY_FACE, BODY_ITALIC, BODY_SIZE, BODY_X, BODY_W = ts.MEDIUM, ts.MEDIUM_ITALIC, 26.3, 58.0, 617.0
PITCH, FIRST = 28.6, 34.25                  # px a line; from a name's baseline to its text's first baseline
GAP_TEXT, GAP_HEAD = 66.0, 72.0             # from a block's last baseline (text, name alone) to the next name's
BOTTOM_TEXT, BOTTOM_HEAD = 12.0, 12.0          # the last baseline (text, a name alone) above the banner's top (23 prints)
TOP_LIMIT = 400                             # a stack reaching above this sets its text smaller (SHRINK)
# A block set again with its text as printed (the stack moved: its GX attack gone, another block edited) keeps the
# print's line breaks: the loosest of these squeezes (paragraph) giving the print's number of lines (Printed.lines).
AS_PRINTED = (0.4, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.2, 0.1)
BREAK_MARGIN = 0.01  # F1 (Printed.lines): a way of breaking not this much worse than SQUEEZE's may stand
BREAK_CLEAR = 0.05   # ... and one this much better stands whatever the count of lines (a short last line goes uncounted)
LINE_FIT = 8          # px a block's lines may lie off the composers' when breaks are scored (_line_fit)
LINE_SPREAD = (1.0, 1.1, 1.2)     # ... and how much further apart than PITCH (sm9-33's lie 34 px apart, not 28.6)
SQUEEZE = 0.4                               # least share of a word space a justified line keeps (paragraph:
#                                             the line counts of 129 of 165 printed blocks; 1.0: 111)
SHRINK = (1.0, 0.95, 0.9, 0.85, 0.8)
BADGE_X0, BADGE_DY = 50, -34                # the Ability badge sprite's crop, from x 50 and its name's baseline - 34

# ---------------------------------------------------------------- the GX attack
BANNER_AT = gx.BANNER_AT                    # {"gx": 722, "tag": 693}: the banner's top
BANNER_ROWS = (0, 57)                       # its rows from the top
BANNER_ICON_DY, BANNER_NAME_DY = 28.5, 44.75
BANNER_SHEAR = 0.2                          # the name's lean (x per px up)
BANNER_NAME = dict(face=ts.COND_BOLD, size=40.5, xscale=0.89)
BANNER_LOGO_GAP = 6.0                       # px from the name's pen end to the banner's GX logo
BANNER_DMG_GAP = 14                         # px the banner's GX logo keeps clear of the damage
BANNER_MIN_XSCALE = 0.8                     # a name too long for the banner: narrower down to this, then smaller
BANNER_INNER = (48, 700)                    # x: the banner's ends (its rounded left, slanted right) lie past these
BORDER_X, BANNER_END = 703, 722             # the card's right border from x 703; the banner's slanted end runs to 722
GX_FIRST = 85.0                             # px under the banner's top, the text's first baseline (at GX_SIZE)
# The GX attack's text where its print's is not known (zgx's Z tools; a GX attack on a print that had none). A print's
# own is read off it (Printed.gx_set): the body's size (BODY_SIZE) on most (its words' widths: sm8-132's, sm10-140's,
# sm2-22's), smaller where the text is long (sm10-163's four lines: 22.25), never larger. Its lines lie PITCH apart at
# the body's size, closer at a smaller one (paragraph's pitch reckoned from BODY_SIZE: the prints' 28-29 px).
GX_SIZE = 24.6
GX_BOTTOM = 872.0                           # the text's last baseline stays above this (the weakness row at 878)
GX_CLOSE = 0.91       # ... its lines closed up to this share of their pitch first (sm10-163's 22.25 px lines 22 apart)
# With the GX attack taken off, the blocks above stack down to where the card's text ended: the GX attack's text's last
# baseline on the prints (126 of gxprint.SOURCES' 128: median 837, quartiles 814 and 838), not to the weakness row.
NO_GX_LAST = 838.0
# "GX" in the effect text as typeset.energy_text marks it in Sun & Moon's style (the body's italic): the reminder's
# is set as the logo instead (text_logo).
GX_MARK = ts.PHRASE_MARKS["GX", BODY_ITALIC]
REMINDER = re.compile(r"\(\s*You can.t use more than 1[\s" + ts.GLUE + r"](?:GX|" + GX_MARK
                      + r") attack in a game\.?\s*\)")
REMINDER_SIZE = 17.6                        # (in the GX attack's text, set at GX_SIZE)
REMINDER_RATIO = REMINDER_SIZE / 24.6       # the reminder's size against its text's
REMINDER_PITCH = 25.0                       # a line of reminder alone
# the TAG TEAM's "+" after its icons
PLUS_GAP = 14.0
PLUS_HALF = 16.0                            # px the plus reaches each side of its centre (plus_sign: 33 px)

# ---------------------------------------------------------------- weakness row
ROW_Y = 895.5
ROW_ICONS = {"weakness": 138.0, "resistance": 350.0}
RETREAT_X0, RETREAT_PITCH = 560.0, 29.5
ROW_BOXES = {"weakness": (150, 878, 230, 914), "resistance": (362, 878, 440, 914)}
ROW_SHIFT = {"weakness": (10.0, -1.0), "resistance": (32.0, -1.0)}   # Gill Sans fall-back from compose's place
ROW_BAND = (20, 878, 712, 914)

_lock = threading.RLock()


def _locked(build):
    """build run alone (the GUI renders on threads), its warnings kept out of the render's (the prints it reads warn
    of a GX banner not found, the one-off build's business)."""
    @functools.wraps(build)
    def run(*a, **k):
        with _lock, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return build(*a, **k)
    return run


def _asset(name):
    return cache.path("assets", f"gxedit-v{ASSET_VERSION}", name)


# ================================================================ card data
def regular_attacks(card):
    """The attacks set above the banner: every one but the GX attack (the last whose name ends in GX)."""
    g = gx_attack(card)
    return [a for a in card.get("attacks") or [] if a is not g]


def gx_attack(card):
    """The attack the banner holds: the last one whose name ends in GX, or None."""
    found = [a for a in card.get("attacks") or [] if gx.is_gx_attack(a)]
    return found[-1] if found else None


def _norm(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def _text(t):
    from . import edit, wording
    return wording.fix_terms(edit.printed(" ".join(str(t or "").split())))


def _attack_view(a):
    damage = str(a.get("damage") or "").strip().replace("x", "×").replace("−", "-")
    return [list(a.get("cost") or []), _text(a.get("name")), damage, _text(a.get("effect"))]


def _side_view(v):
    if not v:
        return None
    return [v.get("type"), str(v.get("value") or "").strip().replace("x", "×").replace("−", "-")]


def as_printed(original):
    """The card as its print shows it (what the edits are set against): its resistance's value the print's own.
    gxprint.read_card reads tcg.card, which makes every resistance -30 (tcg.RESISTANCE_DEFAULT), so a print's -20
    read as the -30 an edit (or the default) asks for, and stayed on the card (until 2026-12-09)."""
    side = original.get("resistance")
    if not side or not original.get("id"):
        return original
    printed = (tcg.as_printed(original["id"]).get("resistances") or [None])[0]
    if not printed or not printed.get("value") or printed.get("type") != side.get("type"):
        return original
    return {**original, "resistance": {**side, "value": printed["value"]}}


def changed(original, card):
    """Which of GROUPS (and STAGE) the edits change (texts compared as edit.apply sets them: an attack read off TCGdex
    and the same attack sent back by the editor are the same). The blocks above the banner stack up from it: a GX
    attack gone (or come) moves them too."""
    from . import gxstage
    out = []
    if any(" ".join(str(original.get(k) or "").split()) != " ".join(str(card.get(k) or "").split())
           for k in ("prefix", "name", "hp")):
        out.append("name")
    g0, g1 = gx_attack(original), gx_attack(card)
    above = lambda c: _norm([[[_text(a.get("name")), _text(a.get("effect"))] for a in c.get("abilities") or []],
                             [_attack_view(a) for a in regular_attacks(c)]])
    if above(original) != above(card) or (g0 is None) != (g1 is None):
        out.append("moves")
    if _norm(g0 and _attack_view(g0)) != _norm(g1 and _attack_view(g1)):
        out.append("gx")
    if (_norm([_side_view(original.get(s)) for s in ("weakness", "resistance")])
            != _norm([_side_view(card.get(s)) for s in ("weakness", "resistance")])
            or int(original.get("retreat") or 0) != int(card.get("retreat") or 0)):
        out.append("row")
    if gxstage.changes(original, card):
        out.append(STAGE)
    return tuple(out)


def banner_top(card):
    """The GX banner's top row: where the prints set it (BANNER_AT), or, on a fan-made card (fancards.py), where the
    fan drew it (gx.find_banner: Thanos & Mewtwo's 10 px higher)."""
    from . import fancards
    kind = "tag" if card.get("tag_team") else "gx"
    if fancards.is_card(card.get("id")):
        return _found_banner(card["id"], kind)
    return BANNER_AT[kind]


@functools.lru_cache(maxsize=32)
def _found_banner(card_id, kind):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gx.find_banner(tcg.scan(card_id)[..., :3].astype(np.float32), kind)[0]


# ================================================================ lifted pieces (built once from the prints)
def _scan_rgb(card_id):
    return tcg.scan(card_id)[..., :3].astype(np.float32)


def _sources():
    from . import gxprint
    return [i for t in gxprint.SOURCES for i in gxprint.SOURCES[t]], list(gxprint.TAG_SOURCES)


def _crop4(rgb, cx, cy, r):
    """A (2r+1)*4 px square of rgb about (cx, cy) at 4x, the point exactly at its centre."""
    size = 2 * r * 4 + 1
    m = np.float32([[0.25, 0, cx - r], [0, 0.25, cy - r]])
    return cv2.warpAffine(rgb.astype(np.float32), m, (size, size), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


EMPTY = "Empty"       # the empty grey disc Sun & Moon prints for an attack that costs nothing (sm7-85, sm11-1, sm3-84)


def _aligned_median(crops, inner, rounds=3):
    """The per-pixel median of crops (n x h x w x 3, 4x) aligned on their median's middle (a disc of radius inner, 4x
    px) by phase correlation."""
    stack = np.stack(crops)
    h, w = stack.shape[1:3]
    yy, xx = np.mgrid[:h, :w]
    disc = (np.hypot(xx - w // 2, yy - h // 2) < inner).astype(np.float64)
    cur = stack
    for _ in range(rounds):
        ref = luminance(np.median(cur, 0)) * disc
        moved = []
        for s in stack:
            (dx, dy), _ = cv2.phaseCorrelate(ref, luminance(s) * disc)
            m = np.float32([[1, 0, -dx], [0, 1, -dy]])
            moved.append(cv2.warpAffine(s, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        cur = np.stack(moved)
    return np.median(cur, 0)


def _slot_rows(rgb, y0, y1):
    """Centre rows of the cost icons on the first slot between y0 and y1, top to bottom."""
    gray = cv2.GaussianBlur(cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), (3, 3), 0.8)
    f = cv2.HoughCircles(gray[y0:y1, 40:105], cv2.HOUGH_GRADIENT, dp=1, minDist=40, param1=80, param2=15,
                         minRadius=16, maxRadius=23)
    found = [] if f is None else [float(y + y0) for x, y, r in f[0] if abs(x + 40 - COST_X0) < 5]
    return sorted(found)


def _disc_sprite4(med4, r):
    """A sprite (crop rgb, alpha, cx, cy, origin at 0) from a 4x median square: downsampled, alpha a disc of radius
    r about its centre."""
    n = med4.shape[0] // 4
    small = cv2.resize(med4, (n, n), interpolation=cv2.INTER_AREA)
    c = (n - 1) / 2
    yy, xx = np.mgrid[:n, :n]
    alpha = np.clip(r + 0.5 - np.hypot(xx - c, yy - c), 0, 1).astype(np.float32)
    return small.astype(np.float32), alpha, c, c, (0, 0)


def _save_sprites(name, sprites):
    path = _asset(name)
    arrays = {}
    meta = {}
    for k, (crop, alpha, cx, cy, origin) in sprites.items():
        arrays[f"{k}__rgb"], arrays[f"{k}__a"] = crop, alpha
        meta[k] = [float(cx), float(cy), list(origin)]
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")


_sprites = cache.Recent(32 << 20)         # the sprite files read, by file, time of change and size


def _load_sprites(name):
    """The sprites _save_sprites wrote, or None. A card's render asks for the icons once per icon it sets: the file is
    read once (until it changes), each answer its own copy of the sprites."""
    path = _asset(name)
    key = cache.file_key(path), cache.file_key(path.with_suffix(".json"))
    if None in key:
        return None
    held = _sprites.get(key)
    if held is None:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(path) as d:
            held = {k: (d[f"{k}__rgb"], d[f"{k}__a"], cx, cy, tuple(o)) for k, (cx, cy, o) in meta.items()}
        if all(map(cache.settled, key)):
            _sprites.put(key, held, sum(rgb.nbytes + a.nbytes for rgb, a, *_ in held.values()))
    return {k: (rgb.copy(), a.copy(), cx, cy, o) for k, (rgb, a, cx, cy, o) in held.items()}


@_locked
def icons():
    """{"cost" | "banner" | "row": {type: sprite}}: Sun & Moon's energy icons as the GX prints set them (a cost icon in
    its white ring, the banner's without, the weakness row's small ones), each the median of its prints' icons aligned
    on one another. Dragon, never a cost, is its name-bar icon made each kind's size."""
    out = {}
    for kind in ("cost", "banner", "row"):
        got = _load_sprites(f"icons-{kind}.npz")
        if got is None:
            got = _build_icons(kind)
            _save_sprites(f"icons-{kind}.npz", got)
        out[kind] = got
    return out


def _icon_places(kind):
    """{type: [(card id, cx, cy)]} of the prints' icons of a kind."""
    regular, tag = _sources()
    places = {}
    for card_id in regular + tag:
        c = tcg.card(card_id)
        rgb = _scan_rgb(card_id)
        top, _ = gx.find_banner(rgb, "tag" if card_id in tag else "gx")
        attacks = c.get("attacks") or []
        if kind == "cost":
            regular = [a for a in attacks if not gx.is_gx_attack(a)]      # a cost-free one prints an empty disc
            rows = _slot_rows(rgb, 330, top - 4)
            if len(rows) != len(regular):
                continue
            for cy, a in zip(rows, regular):
                for i, t in enumerate(a.get("cost") or [EMPTY]):
                    places.setdefault(t, []).append((card_id, COST_X0 + COST_PITCH * i, cy))
        elif kind == "banner":
            g = [a for a in attacks if gx.is_gx_attack(a)]
            for i, t in enumerate((g[-1].get("cost") or [EMPTY]) if g else []):
                places.setdefault(t, []).append((card_id, COST_X0 + COST_PITCH * i, top + BANNER_ICON_DY))
        else:
            for side in ("weakness", "resistance"):
                v = (c.get("weaknesses" if side == "weakness" else "resistances") or [None])[0]
                if v:
                    places.setdefault(v["type"], []).append((card_id, ROW_ICONS[side], ROW_Y))
            for i in range(int(c.get("retreat") or 0)):
                places.setdefault("Colorless", []).append((card_id, RETREAT_X0 + RETREAT_PITCH * i, ROW_Y))
    return places


def _build_icons(kind):
    r_alpha = {"cost": COST_R, "banner": BANNER_R, "row": ROW_R}[kind]
    half = int(np.ceil(r_alpha)) + 3
    out = {}
    for t, places in _icon_places(kind).items():
        places = places[:60]
        crops = [_crop4(_scan_rgb(cid), cx, cy, half) for cid, cx, cy in places]
        if len(crops) < (1 if t == EMPTY else 2):          # the empty disc: few prints have it
            continue
        out[t] = _disc_sprite4(_aligned_median(crops, (r_alpha - 3) * 4), r_alpha)
    if "Dragon" not in out:
        out["Dragon"] = _dragon_icon(r_alpha, kind == "cost")
    return out


def _dragon_icon(r, ring):
    """Dragon's icon at radius r (a cost icon with the white ring the others print): its name-bar icon, scaled."""
    from . import gxprint
    tmpl = gxprint.template("Dragon")
    cx, cy = gxprint.ICON
    src_r = gxprint.ICON_R
    inner = r - (2.4 if ring else 0.0)
    half = int(np.ceil(r)) + 3
    n = 2 * half + 1
    scale = src_r / inner
    m = np.float32([[scale, 0, cx - half * scale], [0, scale, cy - half * scale]])
    crop = cv2.warpAffine(tmpl, m, (n, n), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[:n, :n]
    d = np.hypot(xx - half, yy - half)
    if ring:
        a = np.clip(inner + 0.5 - d, 0, 1)[..., None]
        crop = crop * a + KEYLINE[0] * (1 - a)
    alpha = np.clip(r + 0.5 - d, 0, 1).astype(np.float32)
    return crop.astype(np.float32), alpha, float(half), float(half), (0, 0)


def icon(type_name, kind="cost"):
    """The sprite of a type's icon of a kind ("cost", "banner", "row"; EMPTY: the disc of an attack costing nothing).
    A hybrid cost ("Fire|Water"): the two icons on one disc, cut along its 45° line (hybrid.py)."""
    if hybrid.is_hybrid(type_name):
        return hybrid.sprite(icon, type_name, kind)
    sprites = icons()[kind]
    return sprites.get(type_name) or sprites.get("Colorless")


def put_icon(canvas, type_name, cx, cy, kind="cost"):
    with layers.kind("row_icon" if kind == "row" else "icon"):
        put_sprite(canvas, icon(type_name, kind), cx, cy)


# ---------------------------------------------------------------- badge, logos, plus, banner template
def _shared(crops, spread=18.0):
    """(median, alpha) of aligned crops of something every one of them prints over a background each has its own:
    the pixels they agree on (median absolute deviation under spread), holes filled, edges softened."""
    stack = np.stack(crops)
    med = np.median(stack, 0)
    mad = np.median(np.abs(stack - med).max(-1), 0)
    same = fill_holes(cv2.morphologyEx((mad < spread).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0)
    return med.astype(np.float32), cv2.GaussianBlur(_main_parts(same).astype(np.float32), (0, 0), 0.6)


def _main_parts(mask, share=0.2):
    """mask's pieces at least share of its biggest one's size (a logo's letters, not specks of art)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = areas >= share * areas.max()
    return keep[labels]


@_locked
def badge():
    """Sun & Moon's Ability badge (sprite; its reference point the crop's top left, set at (BADGE_X0, baseline +
    BADGE_DY)): the median of the Ability prints' badges, where they agree."""
    got = _load_sprites("badge.npz")
    if got is None:
        crops = []
        regular, tag = _sources()
        for card_id in regular + tag:
            c = tcg.card(card_id)
            if not c.get("abilities"):
                continue
            rgb = _scan_rgb(card_id)
            hue, sat, val = hsv(rgb)
            red = ((hue < 15) | (hue > 340)) & (sat > 0.55) & (val > 0.4)
            share = red[:, 70:200].mean(1)
            share[:330] = 0
            ys = np.flatnonzero(share > 0.6)
            if not len(ys):
                continue
            base = ys.min() + 28                       # the red starts 28 px above the name's baseline
            crop = rgb[base + BADGE_DY:base + BADGE_DY + 40, BADGE_X0:BADGE_X0 + 172]
            if crop.shape[:2] == (40, 172):
                crops.append(crop)
        med, alpha = _shared(crops, 30.0)
        hull = np.zeros(alpha.shape, np.uint8)
        pts = np.argwhere(alpha > 0.5)[:, ::-1].astype(np.int32)
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
        alpha = cv2.GaussianBlur(hull.astype(np.float32), (0, 0), 0.6)
        got = {"badge": (med, alpha, 0.0, 0.0, (0, 0))}
        _save_sprites("badge.npz", got)
    return got["badge"]


def _white_alpha(rgb, ground):
    """How much of each pixel is white over the ground under it (0..1)."""
    lum, bg = luminance(rgb), luminance(ground)
    return np.clip((lum - bg) / np.maximum(255.0 - bg, 1.0), 0, 1).astype(np.float32)


@_locked
def banner_template():
    """{"gx" | "tag": the rows of the GX banner as every print shows it without content (63 rows from 3 above its top,
    RGB)}: per pixel, the median of the prints that print nothing there (their white words, figures and logo, their
    icons and a TAG TEAM's plus left out). Twice: the second time a print's pixel that lies BANNER_OFF off the first
    median is content too (an icon's soft rim, a word's anti-aliasing), and a pixel one print alone shows is taken
    from it (under the first icon only a GX attack costing nothing shows the banner); what none shows is filled from
    round it (the banner's shading is smooth)."""
    path = _asset("banner.npz")
    if not path.exists():
        regular, tag = _sources()
        out = {}
        for kind, ids in (("gx", regular), ("tag", tag)):
            stack, valid = [], []
            for card_id in ids:
                rgb = _scan_rgb(card_id)
                top, _ = gx.find_banner(rgb, kind)
                rows = rgb[top - 3:top + 60]
                _, sat, _ = hsv(rows)
                content = (luminance(rows) > 150) & (sat < 0.3)        # white words, figures, logo
                content[:7] = content[-7:] = False                      # the silver rims are the banner
                content = dilate(content, 4)
                content[:, 40:300] |= _icon_cover(rows.shape, card_id, top)
                stack.append(rows)
                valid.append(~content)
            stack, valid = np.stack(stack), np.stack(valid)
            first = _median_filled(stack, valid, BANNER_MIN)
            off = np.abs(stack - first[None]).max(-1) > BANNER_OFF
            off[:, :7] = off[:, -7:] = False
            valid &= ~np.stack([dilate(o, 2) for o in off])
            out[kind] = _median_filled(stack, valid, 1)
        np.savez_compressed(path, **out)
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def _median_filled(stack, valid, least):
    """Per pixel the median of the stack where valid, where at least `least` are; the rest filled from round it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(valid[..., None], stack, np.nan), 0)
    few = valid.sum(0) < least
    med[few] = 0
    u8 = np.clip(med, 0, 255).astype(np.uint8)
    return cv2.inpaint(u8, few.astype(np.uint8), 7, cv2.INPAINT_TELEA).astype(np.float32)


BANNER_OFF = 30.0
BANNER_MIN = 8


def _icon_cover(shape, card_id, top):
    """The banner's icon discs (rows of the banner crop from top - 3, columns from x 40), as the GX attack's cost puts
    them, and the TAG TEAM plus after them."""
    c = tcg.card(card_id)
    g = [a for a in c.get("attacks") or [] if gx.is_gx_attack(a)]
    n = len((g[-1].get("cost") or [])) if g else 0
    out = np.zeros((shape[0], 260), bool)
    yy, xx = np.mgrid[:shape[0], :260]
    for i in range(n):
        out |= np.hypot(xx + 40 - (COST_X0 + COST_PITCH * i), yy - 3 - BANNER_ICON_DY) < BANNER_R + 5
    if " & " in (c.get("name") or "") and n:
        x = COST_X0 + COST_PITCH * (n - 1) + BANNER_R + PLUS_GAP
        out |= (np.abs(xx + 40 - x) < 18) & (np.abs(yy - 3 - BANNER_ICON_DY) < 18)
    return out


@_locked
def banner_logo():
    """The banner's white GX logo (sprite, reference point: its pen point, BANNER_LOGO_GAP right of the name's pen end
    on the name's baseline): the median of the prints' logos, found after each name, over the banner template."""
    got = _load_sprites("banner-logo.npz")
    if got is None:
        tmpl = banner_template()
        crops, grounds = [], []
        regular, _ = _sources()
        for card_id in regular:
            c = tcg.card(card_id)
            g = [a for a in c.get("attacks") or [] if gx.is_gx_attack(a)]
            if not g:
                continue
            rgb = _scan_rgb(card_id)
            top, _ = gx.find_banner(rgb, "gx")
            end = _banner_pen_end(g[-1]["name"], _name_column(c))
            x0 = int(round(end + BANNER_LOGO_GAP)) - 8
            base = top + BANNER_NAME_DY
            crop = rgb[int(base) - 40:int(base) + 8, x0:x0 + 110]
            ground = tmpl["gx"][int(base) - 40 - top + 3:int(base) + 8 - top + 3, x0:x0 + 110]
            if crop.shape == ground.shape:
                crops.append(crop)
                grounds.append(ground)
        # align on the median's whiteness
        al = [_white_alpha(c, g) for c, g in zip(crops, grounds)]
        ref = np.median(np.stack(al), 0)
        aligned = []
        for a, c in zip(al, crops):
            (dx, dy), _ = cv2.phaseCorrelate(ref.astype(np.float64), a.astype(np.float64))
            m = np.float32([[1, 0, -dx], [0, 1, -dy]])
            aligned.append(cv2.warpAffine(a, m, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR))
        alpha = np.median(np.stack(aligned), 0)
        alpha[alpha < 0.04] = 0
        alpha *= dilate(_main_parts(alpha > 0.3), 2)          # the name's last letter, ending just before it: off
        got = {"logo": (np.full(alpha.shape + (3,), 255, np.float32), alpha.astype(np.float32), 8.0, 40.0, (0, 0))}
        _save_sprites("banner-logo.npz", got)
    return got["logo"]


def _banner_pen_end(name, col):
    base_name = gx.base_name(name).replace("'", "’")
    return col + ts.text_width(base_name, BANNER_NAME["face"], BANNER_NAME["size"], BANNER_NAME["xscale"])


# ================================================================ typesetting
def _name_column(card):
    """x of every attack's (and Ability's) name: COL_X, or past the card's widest cost."""
    widest = max([len(a.get("cost") or []) for a in card.get("attacks") or []] or [0])
    return max(COL_X, COST_X0 + COST_PITCH * (widest - 1) + COST_R + COL_GAP) if widest else COL_X


def stamp(canvas, cov, fill=INK, edge=KEYLINE):
    ts.stamp(canvas, cov, fill, edge)


HP_BOX = (470, 26, 652, 100)      # x0, y0, x1, y1: the HP and its label, on every GX print
HP_FIGURE_H = 30                  # px: shorter shapes there are the label's letters


def keyed_cover(rgb, box, ink_max=120, white_min=185, white_sat=0.3, ring=2, share=0.55):
    """HxW coverage (0..1) of the dark letters keyed in white in box: each dark shape whose rim is mostly the white
    keyline, as dark as it is between the keyline's white and the ink (a figure's counter, the bar's colour inside
    a white ring, is no letter)."""
    x0, y0, x1, y1 = (int(max(0, box[0] - 8)), int(max(0, box[1] - 8)), int(min(W, box[2] + 8)),
                      int(min(H, box[3] + 8)))
    sub = rgb[y0:y1, x0:x1]
    lum = luminance(sub)
    _, sat, _ = hsv(sub)
    white = (lum > white_min) & (sat < white_sat)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((lum < ink_max).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 6:
            continue
        piece = np.zeros(lum.shape, bool)
        piece[y:y + h, x:x + w] = labels[y:y + h, x:x + w] == i
        rim = dilate(piece[max(0, y - ring):y + h + ring, max(0, x - ring):x + w + ring], ring)
        rim &= ~piece[max(0, y - ring):y + h + ring, max(0, x - ring):x + w + ring]
        if rim.any() and white[max(0, y - ring):y + h + ring, max(0, x - ring):x + w + ring][rim].mean() >= share:
            keep[i] = True
    letters = dilate(fill_holes(keep[labels], 30), 1)
    out = np.zeros(rgb.shape[:2], np.float32)
    out[y0:y1, x0:x1] = np.clip((235.0 - lum) / (235.0 - 35.0), 0, 1) * letters
    inside = np.zeros(rgb.shape[:2], bool)
    inside[int(max(0, box[1])):int(min(H, box[3])), int(max(0, box[0])):int(min(W, box[2]))] = True
    return out * inside


def _hp_samples(rgb, hp):
    """lifted's samples of a GX print's HP (keyed_cover in HP_BOX): its figures, then its label."""
    cov = keyed_cover(rgb, HP_BOX)
    figures = lifted.shapes(cov, min_h=HP_FIGURE_H)
    if len(figures) != len(hp):
        return []
    letters = [f for f in lifted.shapes(cov, 8, HP_FIGURE_H - 6) if f[0] + f[2] < figures[0][0] and f[1] > 55][-2:]
    seq = (lifted.LABEL, *hp)
    out = [(seq, j + 1, lifted.cut(cov, f[4], *f[:4])) for j, f in enumerate(figures)]
    if len(letters) == 2:
        x0, y0 = min(f[0] for f in letters), min(f[1] for f in letters)
        x1, y1 = max(f[0] + f[2] for f in letters), max(f[1] + f[3] for f in letters)
        out.append((seq, 0, lifted.cut(cov, letters[0][4] | letters[1][4], x0, y0, x1 - x0, y1 - y0)))
    return out


@_locked
def hp_glyphs():
    """The GX prints' own HP figures and label (lifted.Glyphs: x right-aligned as printed, y on the card), lifted
    off every regular GX and TAG TEAM print as lifted.py lifts the Scarlet & Violet ones."""
    shapes_file, model_file = _asset("hp.npz"), _asset("hp.json")
    if not model_file.exists():
        samples = []
        regular, tag = _sources()
        for card_id in regular + tag:
            samples += _hp_samples(_scan_rgb(card_id), str(tcg.card(card_id).get("hp") or ""))
        _save_glyphs(lifted.fit(lifted.average(samples)), shapes_file, model_file)
    return _load_glyphs(shapes_file, model_file)


def _save_glyphs(glyphs, shapes_file, model_file):
    names = sorted(glyphs.shapes)
    np.savez_compressed(shapes_file, *[glyphs.shapes[n] for n in names])
    model_file.write_text(json.dumps({
        "names": names, "x": glyphs.x, "y": glyphs.y, "advance": glyphs.advance,
        "kern": [[a, b, v] for (a, b), v in glyphs.kern.items()]}, ensure_ascii=False), encoding="utf-8")


def _load_glyphs(shapes_file, model_file):
    model = json.loads(model_file.read_text(encoding="utf-8"))
    with np.load(shapes_file) as data:
        stored = [data[f"arr_{i}"] for i in range(len(model["names"]))]
    return lifted.Glyphs(shapes=dict(zip(model["names"], stored)), x=model["x"], y=model["y"],
                         advance=model["advance"], kern={(a, b): v for a, b, v in model["kern"]})


def hp_cover(hp):
    """The HP and its label as GX prints set them: their own lifted figures (hp_glyphs); a figure they never print in
    the Scarlet & Violet figures, HP_SCALE larger, moved to the GX bar."""
    hp = str(hp)
    glyphs = hp_glyphs()
    seq = lifted.sequence("hp", hp)
    if hp and all(c in glyphs.shapes for c in seq):
        return lifted.render([(glyphs.shapes[ch], x, y) for ch, x, y in lifted.place(glyphs, seq)])
    cov = lifted.coverage("hp", hp)
    if cov is None:
        return compose.hp_coverage(hp)
    sx, sy = HP_SV_CORNER
    gx_, gy = HP_GX_CORNER
    m = np.float32([[HP_SCALE, 0, gx_ - sx * HP_SCALE], [0, HP_SCALE, gy - sy * HP_SCALE]])
    return cv2.warpAffine(cov, m, (W, H), flags=cv2.INTER_LINEAR)


def hp_left(hp):
    cols = np.flatnonzero(hp_cover(hp).max(0) > 0.1)
    return float(cols[0]) if len(cols) else 520.0


def name_items(card, room):
    """typeset items of the name (a regional prefix smaller) fitting room px from NAME_X; -> (items, pen end)."""
    prefix, name = compose.name_parts(card)
    if card.get("tag_team"):                       # a TAG TEAM prints its names run together: Pikachu&Zekrom
        name = re.sub(r"\s*&\s*", "&", name)
    gap = PREFIX_GAP if prefix else 0
    small = NAME_SIZE * PREFIX_RATIO
    words = ts.text_width(prefix, NAME_FACE, small) + ts.text_width(name, NAME_FACE, NAME_SIZE)
    xscale = min(NAME_XSCALE, (room - gap) / max(words, 1.0))
    size = NAME_SIZE
    if xscale < NAME_MIN_XSCALE:
        k = max(0.75, xscale / NAME_MIN_XSCALE)
        size, xscale = size * k, min(NAME_MIN_XSCALE, xscale / k)
        small = size * PREFIX_RATIO
        if xscale < NAME_MIN_XSCALE:
            warnings.warn(f"name {card['name']!r} squeezed to {xscale:.2f} width to fit the bar")
    x_big = NAME_X + ts.text_width(prefix, NAME_FACE, small, xscale) + gap
    items = [dict(text=prefix, face=NAME_FACE, size=small, x=NAME_X, base=NAME_BASE, xscale=xscale),
             dict(text=name, face=NAME_FACE, size=size, x=x_big, base=NAME_BASE, xscale=xscale)]
    return items, x_big + ts.text_width(name, NAME_FACE, size, xscale)


def draw_name(canvas, card, logo):
    """Name, the GX logo after it (logo: (sprite, its width) as the print has it) and the HP."""
    hp = str(card["hp"])
    left = hp_left(hp)
    logo_w = logo[1] if logo else 0
    room = left - LOGO_HP_GAP - logo_w - LOGO_GAP - NAME_X
    items, end = name_items(card, room)
    with layers.kind("name"):
        stamp(canvas, ts.coverage(items))
    if logo:
        sprite, _ = logo
        with layers.kind("logo"):
            put_sprite(canvas, sprite, end + LOGO_GAP, 0)
    with layers.kind("hp"):
        stamp(canvas, hp_cover(hp))


# ---------------------------------------------------------------- effect text
def _words(text, size, reminder_from=None):
    """[(word, face, size, small)]: roman, italic in parentheses; from the GX reminder on, small italic (small)."""
    out = []
    for i, (word, face) in enumerate(ts.words(text, BODY_FACE, BODY_ITALIC)):
        small = reminder_from is not None and i >= reminder_from
        out.append((word, BODY_ITALIC if small else face, size * REMINDER_RATIO if small else size, small))
    return out


def _word_width(word, face, size, small):
    """A word's width as text_cover sets it: glued words with their space, Energy as its gap, the reminder's GX as
    its logo."""
    return _word_width_in(ts._font_dir, word, face, size, small)


@functools.lru_cache(maxsize=8192)
def _word_width_in(font_dir, word, face, size, small):
    """_word_width, kept (Printed.gx_set breaks one text at every size and squeeze), by the fonts it was measured in."""
    return (sum(_piece_width(p, face, size, small) for p in word.split(ts.GLUE))
            + _space(face, size) * word.count(ts.GLUE))


def _piece_width(piece, face, size, small):
    if small and piece.strip("().,") in ("GX", GX_MARK):
        lead, trail = piece.split(piece.strip("().,"), 1)
        return ts.length(lead, face, size) + _GX_TEXT_W * size / REMINDER_SIZE + ts.length(trail, face, size)
    return ts.length(piece, face, size)


def _space(face, size):
    return _space_in(ts._font_dir, face, size)


@functools.lru_cache(maxsize=1024)
def _space_in(font_dir, face, size):
    return ts.font(face, size).getlength(" ") / ts.SS


def paragraph_key(text, size, squeeze):
    """How paragraph breaks the text at size with squeeze: the words on each line."""
    return tuple(len(ws) for ws, _, _ in paragraph(text, size, squeeze=squeeze))


def paragraph(text, size, full=None, width=BODY_W, squeeze=None):
    """Lines of the effect text at size (its full size: full, BODY_SIZE; GX_SIZE for the GX attack's), broken
    greedily: a word joins a line while the line fits with its spaces squeezed to SQUEEZE of their width (the prints
    justify by word spacing, squeezing as well as spreading). -> [(words [(word, face, size, small)], px added to
    each space (negative: taken off), line pitch)]: full lines justified by their spaces, the last natural; a line
    of the GX reminder alone at its own pitch."""
    full = full or BODY_SIZE
    squeeze = SQUEEZE if squeeze is None else squeeze
    rem = REMINDER.search(text)
    words = _words(text, size, len(text[:rem.start()].split()) if rem else None)
    lines, cur = [], []
    letters = lambda ws: sum(_word_width(*w) for w in ws)
    spaces = lambda ws: sum(_space(f, s) for _, f, s, _ in ws[:-1])
    for w in words:
        trial = cur + [w]
        if cur and letters(trial) + squeeze * spaces(trial) > width:
            lines.append(cur)
            cur = [w]
        else:
            cur = trial
    if cur:
        lines.append(cur)
    out = []
    for i, ws in enumerate(lines):
        last = i == len(lines) - 1
        natural = letters(ws) + spaces(ws)
        extra = 0.0 if len(ws) < 2 or (last and natural <= width) else (width - natural) / (len(ws) - 1)
        alone = all(small for *_, small in ws)
        out.append((ws, extra, (REMINDER_PITCH if alone else PITCH) * size / full))
    return out


def text_cover(lines, x, first_base, symbol_types, ink_drawn):
    """Coverage of set lines from first_base down; energy symbols ({G}...) drawn into ink_drawn (HxW, the most of
    it). -> (coverage of the letters, [baselines], the reminder's GX logos [(pen x, baseline, size)])"""
    items, bases, logos = [], [], []
    types = iter(symbol_types)
    base = first_base
    for i, (ws, extra, pitch) in enumerate(lines):
        if i:
            base += pitch
        bases.append(base)
        cursor = x
        for j, (word, face, size, small) in enumerate(ws):
            for k, piece in enumerate(word.split(ts.GLUE)):
                if k:
                    cursor += _space(face, size)
                if small and piece.strip("().,") in ("GX", GX_MARK):
                    lead, trail = piece.split(piece.strip("().,"), 1)
                    if lead:
                        items.append(dict(text=lead, face=face, size=size, x=cursor, base=base))
                        cursor += ts.length(lead, face, size)
                    logos.append((cursor, base, size))
                    cursor += _GX_TEXT_W * size / REMINDER_SIZE
                    if trail:
                        items.append(dict(text=trail, face=face, size=size, x=cursor, base=base))
                        cursor += ts.length(trail, face, size)
                    continue
                for mark, part in ts.split_marks(piece):
                    if mark:
                        adv = ts.advance(mark, size)
                        if ts.phrase_of(mark):          # "TAG TEAM", "Pokémon-GX": text in the phrase's face
                            phrase, phrase_face = ts.phrase_of(mark)
                            items.append(dict(text=phrase, face=phrase_face, size=size, x=cursor, base=base))
                        else:
                            cov = compose.energy_symbol(next(types), cursor + adv / 2, base,
                                                        size * compose.BODY_SIZE / BODY_SIZE)
                            np.maximum(ink_drawn, cov, out=ink_drawn)
                        cursor += adv
                    if part:
                        items.append(dict(text=part, face=face, size=size, x=cursor, base=base))
                        cursor += ts.font(face, size).getlength(part) / ts.SS
            if j < len(ws) - 1:
                cursor += _space(face, size) + extra
    return ts.coverage(items), bases, logos


_GX_TEXT_W = 44.0     # px the reminder's GX logo takes at REMINDER_SIZE (text_logo: 45 with its keyline)


def _effect(block):
    """(text with energy marks, their types): the effect as the prints set it, a type spelled out before Energy or
    Pokémon as its symbol (trainer.symbols: "Discard 3 {R} Energy"), a number kept with the word after it."""
    from . import trainer
    return ts.energy_text(ts.glue_numbers(trainer.symbols(block.get("effect") or "")), ts.PHRASES_SM)


# ---------------------------------------------------------------- blocks above the banner
def _laid(card, size, printed_lines=None):
    """[(kind, block, its text's lines, energy types)]. printed_lines: {effect text: squeeze} (Printed.lines): such a
    text is broken as the print breaks it."""
    blocks = [("ability", a) for a in card.get("abilities") or []] + [("attack", a) for a in regular_attacks(card)]
    out = []
    for kind, b in blocks:
        text, types = _effect(b)
        squeeze = (printed_lines or {}).get(b.get("effect") or "")
        out.append((kind, b, paragraph(text, size, squeeze=squeeze) if text else [], types))
    return out


def _stack(laid, bottom, size):
    """Header baselines of laid blocks stacked up from bottom (the banner's top, or the text zone's foot)."""
    k = size / BODY_SIZE
    heads = []
    y = None
    for kind, b, lines, _ in reversed(laid):
        if y is None:
            last = bottom - (BOTTOM_TEXT if lines else BOTTOM_HEAD)
        else:
            last = y - (GAP_TEXT if lines else GAP_HEAD)
        span = sum(p for _, _, p in lines[1:])
        head = last - span - FIRST * k if lines else last
        heads.append(head)
        y = head
    return heads[::-1]


def layout(card, bottom, size=None, printed_lines=None):
    """(body size, laid blocks, their header baselines): the first of SHRINK whose stack stays under TOP_LIMIT, from
    size (the print's own body size) down. printed_lines: _laid's."""
    start = size or BODY_SIZE
    for k in SHRINK:
        s = start * k
        laid = _laid(card, s, printed_lines if k == 1.0 else None)
        heads = _stack(laid, bottom, s)
        if not heads or heads[0] - 30 >= TOP_LIMIT:
            return s, laid, heads
    return s, laid, heads


# ---------------------------------------------------------------- the GX attack
def banner_logo_width():
    """px the banner's GX logo takes past its pen point."""
    _, a, rx, _, _ = banner_logo()
    cols = np.flatnonzero(a.max(0) > 0.1)
    return float(cols[-1] - rx) if len(cols) else 90.0


def banner_fit(name, col, figures=None, right=DMG_RIGHT):
    """(the name's xscale, its size, its width) set from col so it and the GX logo after it end by right (the damage
    column), or BANNER_DMG_GAP short of the damage (figures: its coverage): a long name, or one set past a wide
    cost, narrower first (to BANNER_MIN_XSCALE), then smaller. A name that fits is set as the prints set it."""
    if figures is not None and figures.max() > 0.1:
        right = float(np.flatnonzero(figures.max(0) > 0.1)[0]) - BANNER_DMG_GAP
    limit = right - banner_logo_width() - BANNER_LOGO_GAP
    face, size, xscale = BANNER_NAME["face"], BANNER_NAME["size"], BANNER_NAME["xscale"]
    width = ts.text_width(name, face, size, xscale)
    for _ in range(4):             # (widths are not quite in proportion to the size: hinting)
        if col + width <= limit + 0.25 or width <= 0:
            break
        r = max(limit - col, 1.0) / width
        squeeze = max(BANNER_MIN_XSCALE / xscale, r)
        xscale *= squeeze
        size *= max(0.6 / (size / BANNER_NAME["size"]), r / squeeze) if size > 0.6 * BANNER_NAME["size"] else 1.0
        width = ts.text_width(name, face, size, xscale)
    return xscale, size, width


def banner_name_cover(name, col, top, xscale=None, size=None):
    """Coverage of the GX attack's name leant as the banner sets it, from col on its baseline (xscale, size:
    banner_fit's, default the prints')."""
    base = top + BANNER_NAME_DY
    look = dict(BANNER_NAME, xscale=xscale or BANNER_NAME["xscale"], size=size or BANNER_NAME["size"])
    cov = ts.coverage([dict(text=name, x=col, base=base, **look)])
    m = np.float32([[1, -BANNER_SHEAR, BANNER_SHEAR * base], [0, 1, 0]])
    return cv2.warpAffine(cov, m, (W, H), flags=cv2.INTER_LINEAR)


@_locked
def plus_sign():
    got = _load_sprites("plus.npz")
    if got is None:
        _, tag = _sources()
        tmpl = banner_template()["tag"]
        crops = []
        for card_id in tag:
            c = tcg.card(card_id)
            g = [a for a in c.get("attacks") or [] if gx.is_gx_attack(a)]
            n = len(g[-1].get("cost") or []) if g else 0
            if not n:
                continue
            rgb = _scan_rgb(card_id)
            top, _ = gx.find_banner(rgb, "tag")
            x = COST_X0 + COST_PITCH * (n - 1) + BANNER_R + PLUS_GAP
            y = top + BANNER_ICON_DY
            crop = rgb[int(y) - 16:int(y) + 17, int(x) - 16:int(x) + 17]
            ground = tmpl[int(y) - 16 - top + 3:int(y) + 17 - top + 3, int(x) - 16:int(x) + 17]
            if crop.shape == ground.shape:
                crops.append(_white_alpha(crop, ground))
        alpha = np.median(np.stack(crops), 0)
        alpha[alpha < 0.08] = 0
        got = {"plus": (np.full(alpha.shape + (3,), 255, np.float32), alpha.astype(np.float32),
                        16.0 + (float(x) - int(x)), 16.0 + (float(y) - int(y)), (0, 0))}
        _save_sprites("plus.npz", got)
    return got["plus"]


@_locked
def text_logo():
    """The GX attack reminder's blue GX logo (sprite; reference point its pen point on the baseline), the median of
    the prints' where they agree."""
    got = _load_sprites("text-logo.npz")
    if got is None:
        got = {"logo": _lift_text_logo()}
        _save_sprites("text-logo.npz", got)
    return got["logo"]


TEXT_LOGO_REF = ("sm1-61", (380, 814, 436, 844), 837)   # a print, the box round its reminder's GX logo, baseline


def _blueness(rgb):
    return np.clip((rgb[..., 2] - rgb[..., 0]) / 120.0, 0, 1).astype(np.float32)


def _lift_text_logo():
    """The reminder's GX logo on every regular GX print that prints one, found by matching TEXT_LOGO_REF's (its blue)
    in the text under the banner, the crops aligned there and their median taken where they agree (the art round
    the logo differs print to print)."""
    ref_id, (x0, y0, x1, y1), base = TEXT_LOGO_REF
    ref = _blueness(_scan_rgb(ref_id)[y0:y1, x0:x1])
    crops = []
    regular, _ = _sources()
    for card_id in regular:
        c = tcg.card(card_id)
        g = [a for a in c.get("attacks") or [] if gx.is_gx_attack(a)]
        if not g or "GX attack in a game" not in (g[-1].get("effect") or ""):
            continue
        rgb = _scan_rgb(card_id)
        top, _ = gx.find_banner(rgb, "gx")
        zy0 = top + 60
        zone = _blueness(rgb[zy0:880, 40:706])
        res = np.nan_to_num(cv2.matchTemplate(zone, ref, cv2.TM_CCORR_NORMED))
        _, score, _, (mx, my) = cv2.minMaxLoc(res)
        if score < 0.85:
            continue
        cx, cy = 40 + mx, zy0 + my
        crop = rgb[cy:cy + (y1 - y0), cx:cx + (x1 - x0)]
        if crop.shape[:2] == ref.shape:
            crops.append(crop)
    if len(crops) < 5:
        raise SystemExit("too few GX prints to lift the reminder's GX logo from")
    med = np.median(np.stack(crops), 0)
    # the logo's blue strokes (where the prints agree on blue), in their own blue, ringed by the white keyline every
    # print sets round it (as round the text's letters)
    blue = cv2.GaussianBlur(_blueness(med), (0, 0), 0.5)
    shape = _main_parts(fill_holes(blue > 0.45))
    fill = np.median(med[shape], 0)
    cov = np.clip(blue / max(float(np.percentile(blue[shape], 75)), 1e-3), 0, 1) * dilate(shape, 1)
    ring = cv2.dilate(cov, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    rgb = np.where(cov[..., None] > 0, fill * cov[..., None] + KEYLINE[0] * (1 - cov[..., None]), KEYLINE[0])
    cols = np.flatnonzero(ring.max(0) > 0.5)
    return rgb.astype(np.float32), ring.astype(np.float32), float(cols[0] - 1), float(base - y0), (0, 0)


# ---------------------------------------------------------------- weakness row
@_locked
def row_glyphs(kind):
    """The GX prints' own glyphs of a weakness-row value (lifted.Glyphs, its x right-aligned as printed), or None."""
    shapes_file, model_file = _asset(f"row-{kind}.npz"), _asset(f"row-{kind}.json")
    if not model_file.exists():
        samples = []
        regular, tag = _sources()
        for card_id in regular + tag:
            c = tcg.as_printed(card_id)         # the values the prints show (tcg.card's resistances are all -30)
            side = (c.get("weaknesses" if kind == "weakness" else "resistances") or [{}])[0]
            value = str(side.get("value") or "").replace("x", "×").replace("−", "-")
            if value:
                samples += lifted.row_samples(tcg.scan(card_id), value, ROW_BOXES[kind])
        if not samples:
            return None
        _save_glyphs(lifted.fit(lifted.average(samples)), shapes_file, model_file)
    return _load_glyphs(shapes_file, model_file)


def row_value(kind, value):
    """Coverage of a weakness-row value as GX prints set it: their own glyphs, else Gill Sans where Scarlet & Violet
    sets it, moved to the GX row."""
    value = str(value).replace("x", "×").replace("−", "-")
    glyphs = row_glyphs(kind)
    if glyphs is not None and value and all(ch in glyphs.shapes for ch in value):
        return lifted.render([(glyphs.shapes[ch], x, y) for ch, x, y in lifted.place(glyphs, list(value))])
    items = []
    if kind == "weakness":
        if value.startswith("+"):
            items.append(dict(text=value, **compose.ROW_DIGITS, x=146))
        else:
            items += [dict(compose.ROW_TIMES), dict(text=value.lstrip("×"), **compose.ROW_DIGITS, x=163.5)]
    else:
        items += [dict(compose.ROW_DASH), dict(text=value.lstrip("-"), **compose.ROW_DIGITS, x=349, tracking=-1.0)]
    dx, dy = ROW_SHIFT[kind]
    for it in items:
        it["x"] = it["x"] + dx
        it["base"] = it["base"] + dy
    return ts.coverage(items)


def draw_row(canvas, card, sides=("weakness", "resistance"), retreat=None):
    """The weakness row's icons and values: sides that are set, and the Retreat circles retreat = (first, end)."""
    cov = np.zeros((H, W), np.float32)
    for side in sides:
        v = card.get(side)
        if v:
            put_icon(canvas, v["type"], ROW_ICONS[side], ROW_Y, "row")
            np.maximum(cov, row_value(side, v.get("value") or ("×2" if side == "weakness" else "-30")), out=cov)
    a, b = retreat or (0, int(card.get("retreat") or 0))
    for i in range(a, b):
        put_icon(canvas, "Colorless", RETREAT_X0 + RETREAT_PITCH * i, ROW_Y, "row")
    with layers.kind("row_text"):
        ts.stamp(canvas, cov, INK)



# ================================================================ finding what is printed
STROKE = 3            # px: a letter's ink lies this near its white keyline (gx.strokes)
NEAR = 7              # px round where the composers set the printed card that its print may lie
SHIFT = 12            # px a block of the print may lie above or below where the composers stack it
# ... and a whole line or two off it, when the print breaks a block's text (or one below it) into more lines than the
# composers (sm8-121 Tyranitar's Ability at full spacing in 4 lines, theirs in 3: its header 32 px higher, left on the
# card): a block's header alone (badge or cost and name) looked for this far, taken when it lands HEAD_GAIN better on
# the print's letters than at the SHIFT found (survey of 562 prints, 2026-12-10: 21 blocks gain 0.13-0.44, all a line
# off; every other block at most 0.08, a few px of jitter)
HEAD_REACH = 70
HEAD_GAIN = 0.1
NAME_SHIFT = 4        # px the name bar's print may lie off the composers'
KEYLINE_GROW = 3      # px round the letters taken off: their white keyline and its soft edge
SHINY_KEYLINE_GROW = 1    # ... on a shiny full-art print (keyline_grow): measured on SV48 and 157a, no ghost left
ICON_GROW = 2         # px round an icon taken off
SIZES = (26.3, 25.6, 24.9, 24.2, 23.5)   # body sizes a print's text is looked for at (its own, set again)
# ... the GX attack's text's (Printed.gx_set): typeset's sizes (fonts come a quarter px apart) up to the body's
GX_FIT_SIZES = tuple(q / 4 for q in range(80, int(BODY_SIZE * 4 + 0.5) + 1))      # 20.0 .. 26.25
GX_FIT_BLUR = 0.8     # px: the print's letters and the composers' blurred alike before they are compared (_line_ncc)
GX_FIT_DY = 4         # px a line of the print may lie under or over the composers' first, or the line before it
GX_FIT_ROWS = (22, 6)     # px over (at GX_SIZE; in proportion) and under a baseline a line of it is compared on
TEXT_X = (40, 706)    # the columns a line of print may reach
GX_SHIFT = 6          # px the GX attack's text may lie under or over the composers'
LINES_ABOVE = 60      # px over the composers' first block the print's own lines of text are looked for
LINE_UP, LINE_DOWN = 32, 10    # px a printed line's letters reach above and below its baseline
LINE_SKIP = 16        # px past a block's name baseline (and short of the next one's) its text's baselines lie (half
#                       of FIRST: the print's names lie a few px off the composers')
LINE_SHARE = 0.3      # share of a zone's fullest rows of ink a row of a line of text holds (_baselines)
NAME_ZONE = (128, 26, 652, 102)          # x0, y0, x1, y1: the name, its GX logo and the HP (not the tab, the icon)
STRIP_TOP = 95        # a Stage card's "Evolves from" line starts on this row (its letters' tops at 97)


def keyed_ink(rgb, box, ink_max=130, white_min=185, white_sat=0.3):
    """bool HxW: the dark strokes of the letters keyed in white in box (keyed without the keyline): what a fit of the
    composers' letters to the print is scored on."""
    x0, y0, x1, y1 = (int(max(0, box[0])), int(max(0, box[1])), int(min(W, box[2])), int(min(H, box[3])))
    out = np.zeros((H, W), bool)
    if x1 <= x0 or y1 <= y0:
        return out
    sub = rgb[y0:y1, x0:x1]
    lum = luminance(sub)
    _, sat, _ = hsv(sub)
    out[y0:y1, x0:x1] = (lum < ink_max) & dilate((lum > white_min) & (sat < white_sat), STROKE)
    return out


ENCLOSED = 600       # px: the most a letter's dark strokes cover, enclosed by their white keyline (_darkness)


def _darkness(rgb, box, white_min=185, white_sat=0.3, dark=75.0):
    """float HxW: the letters in box, soft: how dark each pixel is (0 at white_min's luminance, 1 at dark's) where
    the white keyline encloses it. Not keyed_ink's dark near white: on dark art that holds the art's edge round the
    keyline too, a shell 2-3 px outside the letters (sm8-159), which fits larger letters better."""
    x0, y0, x1, y1 = (int(max(0, box[0])), int(max(0, box[1])), int(min(W, box[2])), int(min(H, box[3])))
    out = np.zeros((H, W), np.float32)
    if x1 <= x0 or y1 <= y0:
        return out
    sub = rgb[y0:y1, x0:x1]
    lum = luminance(sub)
    _, sat, _ = hsv(sub)
    white = (lum > white_min) & (sat < white_sat)
    closed = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    inside = fill_holes(closed, ENCLOSED) & ~white
    out[y0:y1, x0:x1] = np.clip((white_min - lum) / (white_min - dark), 0, 1) * inside
    return out


def _ncc(a, b):
    """The normalised cross-correlation of two equal arrays (0 where either is flat)."""
    a, b = a - a.mean(), b - b.mean()
    n = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / n if n > 0 else 0.0


def _line_ncc(mine, print_, bases, size, y0, y1):
    """How well set lines (mine: their letters, bases: their baselines) lie on the print (print_: its letters'
    darkness, _darkness), both blurred alike: each line's rows (GX_FIT_ROWS) correlated (_ncc) with the print's, moved
    up or down (GX_FIT_DY) from where the line before lay (the first from where the composers set it: lines the print
    sets closer or further apart followed), weighed by the line's ink."""
    up, down = int(round(GX_FIT_ROWS[0] * size / GX_SIZE)), GX_FIT_ROWS[1]
    x0, x1 = TEXT_X
    total = weight = 0.0
    prev = 0
    for base in bases:
        base = int(round(base))
        r0, r1 = base - up, base + down
        a = mine[r0:r1, x0:x1]
        best, at = None, prev
        for dy in range(prev - GX_FIT_DY, prev + GX_FIT_DY + 1):
            if r0 + dy < y0 or r1 + dy > y1:
                continue
            v = _ncc(a, print_[r0 + dy:r1 + dy, x0:x1])
            if best is None or v > best:
                best, at = v, dy
        prev = at
        w = float(a.sum())
        total += (best or 0.0) * w
        weight += w
    return total / weight if weight > 0 else 0.0


def keyed(rgb, box, ink_max=130, white_min=185, white_sat=0.3):
    """bool HxW: the letters printed in box (x0, y0, x1, y1) as Sun & Moon prints them: dark strokes (black, the GX
    text's blue, an Ability's red) within STROKE px of a white keyline, the keyline within as much of them, and what
    they enclose (gx.strokes)."""
    x0, y0, x1, y1 = (int(max(0, box[0])), int(max(0, box[1])), int(min(W, box[2])), int(min(H, box[3])))
    out = np.zeros((H, W), bool)
    if x1 <= x0 or y1 <= y0:
        return out
    sub = rgb[y0:y1, x0:x1]
    lum = luminance(sub)
    _, sat, _ = hsv(sub)
    out[y0:y1, x0:x1] = gx.strokes((lum > white_min) & (sat < white_sat), lum < ink_max)
    return out


def _cover(drawn, kinds=None):
    out = np.zeros((H, W), np.float32)
    for k, v in drawn.items():
        if kinds is None or k in kinds:
            np.maximum(out, v, out=out)
    return out


def _drawn(draw, *args, **kw):
    with layers.recording() as drawn, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        canvas = np.zeros((H, W, 4), np.float32)
        result = draw(canvas, *args, **kw)
    return drawn, result


def _baselines(ink, box, least=40, tall=10):
    """Baselines of the lines of text ink (bool HxW) holds in box, top to bottom: each band of rows holding at least
    `least` px of it and LINE_SHARE of the fullest rows' (the art's keyed specks and the descenders between lines
    hold less; at least `tall` rows), its baseline the last row holding 40 % of its fullest row (descenders are
    sparse)."""
    x0, y0, x1, y1 = box
    prof = ink[y0:y1, x0:x1].sum(1)
    least = max(least, LINE_SHARE * float(np.percentile(prof, 95))) if len(prof) else least
    out, y = [], 0
    while y < len(prof):
        if prof[y] >= least:
            start = y
            while y < len(prof) and prof[y] >= least:
                y += 1
            band = prof[start:y]
            if y - start >= tall:
                out.append(y0 + start + int(np.flatnonzero(band >= 0.4 * band.max())[-1]) + 1)
        y += 1
    return out


def _rows_of(mask, grow):
    """bool HxW: the text zone's columns (TEXT_X) on the rows mask holds anything in, grown grow rows: the print of a
    line is taken whole, however far its words lie off the composers' (they break and space lines their own way)."""
    rows = dilate(mask.any(1)[:, None], grow)[:, 0] if mask.any() else np.zeros(H, bool)
    out = np.zeros((H, W), bool)
    out[rows, TEXT_X[0]:TEXT_X[1]] = True
    return out


def _box_of(mask, pad):
    ys, xs = np.nonzero(mask)
    return (xs.min() - pad, ys.min() - pad, xs.max() + 1 + pad, ys.max() + 1 + pad)


def _best_dy(letters, cover, reach):
    """The shift down of cover (bool) that lands it best on the print's letters (the nearest 0 of the best), and how
    well: twice what they share over both their sizes, the print's letters counted on the rows cover is shifted to
    (a smaller or larger cover is no better for it)."""
    best, score = 0, -1.0
    for dy in sorted(range(-reach, reach + 1), key=abs):
        moved = np.roll(cover, dy, 0)
        rows = moved.any(1)
        both = int((moved & letters).sum())
        s = 2 * both / max(1, int(moved.sum()) + int(letters[rows].sum()))
        if s > score + 1e-9:
            best, score = dy, s
    return best, score


def _head_dy(letters, drawn, head, dy):
    """dy (_best_dy's, within SHIFT), or how far the block's header (its layers on its name's rows: the badge or the
    cost, the name) lies off when HEAD_REACH finds it HEAD_GAIN better on the print's letters there (a text above or in
    it the print sets in more lines than the composers: sm8-121's Ability)."""
    h = int(round(head))
    header = np.zeros((H, W), bool)
    rows = slice(max(0, h - LINE_UP), h + LINE_DOWN)
    header[rows] = _cover(drawn)[rows] > 0.5
    if not header.any():
        return dy
    wide, wide_at = _best_dy(letters, header, HEAD_REACH)
    _, at = _best_dy(letters, np.roll(header, dy, 0), 0)
    return wide if wide_at >= at + HEAD_GAIN else dy


def _draw_block(canvas, card, kind, b, lines, types, head, size, col, fill=INK):
    """One block above the banner: an Ability (badge, red name) or an attack (icons, name, damage), and its text."""
    k = size / BODY_SIZE
    drawn = np.zeros((H, W), np.float32)
    letters = []
    if kind == "ability":
        with layers.kind("badge"):
            put_sprite(canvas, badge(), BADGE_X0, head + BADGE_DY)
        with layers.kind("ability_name"):
            stamp(canvas, ts.coverage([dict(text=b.get("name", ""), face=ATK_FACE, size=ATK_SIZE, x=col, base=head,
                                            xscale=compose.name_fit(b.get("name", ""), col, DMG_RIGHT))]), RED)
    else:
        for i, t in enumerate(b.get("cost") or [EMPTY]):
            put_icon(canvas, t, COST_X0 + COST_PITCH * i, head + COST_DY)
        figures = compose.damage_figures(b.get("damage"), head)
        if figures is not None:
            np.maximum(drawn, figures, out=drawn)
        letters.append(dict(text=b.get("name", ""), face=ATK_FACE, size=ATK_SIZE, x=col, base=head,
                            xscale=compose.name_fit(b.get("name", ""), col, compose.name_end(figures, DMG_RIGHT))))
    if lines:
        cov, _, _ = text_cover(lines, BODY_X, head + FIRST * k, types, drawn)
        np.maximum(drawn, cov, out=drawn)
    with layers.kind("text"):
        stamp(canvas, np.maximum(ts.coverage(letters), drawn), fill)


def draw_moves(canvas, card, bottom, size=None, fill=INK, printed_lines=None):     # noqa: F811 - (_draw_block)
    """The abilities and attacks above the banner, stacked up from bottom (the banner's top, or where the print's
    stack ends); a text as printed broken as the print breaks it (printed_lines: Printed.lines). -> the body size
    set."""
    s, laid, heads = layout(card, bottom, size, printed_lines)
    col = _name_column(card)
    for (kind, b, lines, types), head in zip(laid, heads):
        _draw_block(canvas, card, kind, b, lines, types, head, s, col, fill)
    return s


def _blocks_drawn(card, bottom, size):
    """(body size, [(kind, block, its layers, header baseline)]): the blocks above the banner as draw_moves sets them,
    one by one."""
    s, laid, heads = layout(card, bottom, size)
    col = _name_column(card)
    out = []
    for (kind, b, lines, types), head in zip(laid, heads):
        drawn, _ = _drawn(_draw_block, card, kind, b, lines, types, head, s, col)
        out.append((kind, b, drawn, head))
    return s, out


def _gx_first(size):
    """px under the banner's top of the GX attack's text's first baseline at size (its capitals' tops kept)."""
    return GX_FIRST - (1 - size / GX_SIZE) * ts.cap_height(BODY_FACE, GX_SIZE)


def _gx_fitted(text, size, top, tries):
    """(lines, first baseline under the banner's top) of the GX attack's text at size, broken with the first of tries
    (squeezes) that ends it above GX_BOTTOM (its lines closed up to GX_CLOSE first: the prints set four small lines
    closer); None if none does."""
    first = _gx_first(size)
    room = GX_BOTTOM - top - first
    alone = None
    for q in tries:
        lines = paragraph(text, size, BODY_SIZE, squeeze=q)
        span = sum(p for _, _, p in lines[1:])
        if span <= room:
            got = lines, first
        elif span * GX_CLOSE <= room:
            got = [(ws, extra, p * room / span) for ws, extra, p in lines], first
        else:
            continue
        if len(lines) > 1 and len(lines[-1][0]) == 1:     # a word alone on the last line ("game.)"): a tighter
            alone = alone or got                          # break may take it up
            continue
        return got
    return alone


def _gx_lines(text, size, top, squeeze=None, most=None):
    """(lines, first baseline under the banner's top) of the GX attack's text at size broken with squeeze (the
    print's, Printed.gx_set; else SQUEEZE), so long as it ends above GX_BOTTOM; else broken tighter (AS_PRINTED's
    squeezes down to SQUEEZE: a line saved, as the prints squeeze to save one), then smaller (SHRINK). most: the
    print's count of lines (Printed.gx_count): a text that takes fewer at size (an edit made it shorter) is set
    larger, the largest of GX_FIT_SIZES up to the body's taking no more lines than the print's, broken from full
    spacing (the prints set a long text smaller, not a short one: sm5-63's three lines of 20 px made one sentence)."""
    squeeze = SQUEEZE if squeeze is None else squeeze
    tries = [squeeze] + [q for q in sorted(AS_PRINTED, reverse=True) if SQUEEZE <= q < squeeze]
    if most and len(paragraph(text, size, BODY_SIZE, squeeze=squeeze)) < most:
        loose = [q for q in sorted(AS_PRINTED, reverse=True) if SQUEEZE <= q <= max(1.0, squeeze)]
        for s in reversed(GX_FIT_SIZES):
            if s <= size:
                break
            for q in loose:                         # a line saved by squeezing before the text is set smaller
                got = _gx_fitted(text, s, top, [q])
                if got is not None and len(got[0]) <= most:
                    return got
    for k in SHRINK:
        got = _gx_fitted(text, size * k, top, tries)
        if got is not None:
            return got
    s = size * SHRINK[-1]
    return paragraph(text, s, BODY_SIZE, squeeze=tries[-1]), _gx_first(s)


def gx_text_logo(fill=BLUE):
    """The reminder's GX logo (text_logo, blue in its white keyline) in fill: each pixel's share of blue (read off its
    red channel, as zgx.text_logo does) given to fill instead."""
    if np.array_equal(np.asarray(fill, np.float32), BLUE):
        return text_logo()
    rgb, a, rx, ry, o = text_logo()
    t = np.clip((255.0 - rgb[..., :1]) / (255.0 - float(BLUE[0])), 0, 1)
    return (WHITE * (1 - t) + np.asarray(fill, np.float32) * t).astype(np.float32), a, rx, ry, o


def _draw_gx_text(canvas, card, top, size, dy=0, fill=BLUE, squeeze=None, most=None):
    g = gx_attack(card)
    text, types = _effect(g) if g else ("", [])
    if not text:
        return
    lines, first = _gx_lines(text, size, top, squeeze, most)
    drawn = np.zeros((H, W), np.float32)
    cov, _, logos = text_cover(lines, BODY_X, top + first + dy, types, drawn)
    with layers.kind("text"):
        stamp(canvas, np.maximum(cov, drawn), fill)
    for x, b, sz in logos:
        with layers.kind("text"):
            put_sprite(canvas, gx_text_logo(fill), x, b, scale=sz / REMINDER_SIZE)


def draw_gx(canvas, card, top, size=None, dy=0, fill=BLUE, squeeze=None, most=None):    # noqa: F811 - _draw_gx_text
    """The GX attack in the banner (top: its top row) and its text under it at size broken with squeeze (the print's:
    Printed.gx_set; a text shorter than the print's set larger, in no more lines than most: Printed.gx_count; dy:
    where the print's text lies off the composers'; fill: its colour, the print's: Printed.gx_ink)."""
    g = gx_attack(card)
    if g is None:
        return
    col = _name_column(card)
    base = top + BANNER_NAME_DY
    cost = g.get("cost") or []
    for i, t in enumerate(cost or [EMPTY]):
        put_icon(canvas, t, COST_X0 + COST_PITCH * i, top + BANNER_ICON_DY, "banner")
    if card.get("tag_team") and cost:
        plus_x = COST_X0 + COST_PITCH * (len(cost) - 1) + BANNER_R + PLUS_GAP
        with layers.kind("icon"):
            put_sprite(canvas, plus_sign(), plus_x, top + BANNER_ICON_DY)
        col = max(col, plus_x + PLUS_HALF + COL_GAP)     # a cost of 4 or more: the name starts past the plus
    name = gx.base_name(g.get("name", "")).replace("'", "’")
    figures = compose.damage_figures(g.get("damage"), base)
    xscale, size_n, width = banner_fit(name, col, figures)
    with layers.kind("gx_name"):
        stamp(canvas, banner_name_cover(name, col, top, xscale, size_n), WHITE, None)
        put_sprite(canvas, banner_logo(), col + width + BANNER_LOGO_GAP, base)
        if figures is not None:
            stamp(canvas, figures, WHITE, None)
    _draw_gx_text(canvas, card, top, size or GX_SIZE, dy, fill, squeeze, most)


def _line_fit(mine, bases, ink, y0, y1, k):
    """How well set lines (mine: their letters, bases: their baselines) lie on the print's dark strokes (ink) in rows
    y0..y1: the block moved up or down (LINE_FIT px at most) and its lines spread (LINE_SPREAD: some prints, the TAG
    TEAM's, set their lines further apart than the composers' pitch), together, to where they overlap most: F1 of the
    letters and the print's strokes."""
    up, down = int(LINE_UP * k), int(LINE_DOWN * k)
    bands = [(int(base) - up, int(base) + down) for base in bases]
    best = 0
    for spread in LINE_SPREAD:
        for d in range(-LINE_FIT, LINE_FIT + 1):
            inter = 0
            for j, (r0, r1) in enumerate(bands):
                off = d + int(round(j * (spread - 1) * PITCH * k))
                a0, a1 = max(y0, r0 + off), min(y1, r1 + off)      # the block's rows only
                if a1 > a0:
                    inter += int((mine[a0 - off:a1 - off] & ink[a0:a1]).sum())
            best = max(best, inter)
    mine_px, ink_px = int(mine[y0:y1].sum()), int(ink[y0:y1].sum())
    return 2 * best / max(1, mine_px + ink_px)


_printed = cache.Recent(2)                # printed_of's last two (counted, not weighed)


def printed_of(scan, original):
    """Printed(scan, original), the last two kept. What it finds on the print (where the words lie, their size, how
    the print breaks its lines) takes seconds and does not depend on the edit, and a card is set again after every
    one; its holofoil asks for the same too. Known by the scan's pixels and the card as printed (a retyped scan is
    another), and holding its own copies of both."""
    key = cache.digest(scan, json.dumps(original, sort_keys=True, ensure_ascii=False, default=repr))
    held = _printed.get(key)
    if held is None:
        held = Printed(scan.copy(), copy.deepcopy(original))
        _printed.put(key, held, 1)
    return held


class Printed:
    """Where the print sets the original's groups, found by setting them again (the composers) and moving each piece
    onto the print's letters: the name bar; the blocks above the banner (their body size, each block's shift); the
    GX attack's text (its size and shift); the weakness row."""

    def __init__(self, scan, original):
        self.scan, self.original = scan, original
        self.rgb = scan[..., :3]
        self.top = banner_top(original)

    @functools.cached_property
    def name(self):
        """bool HxW: the name and HP's letters (keyed, in the name bar right of the Stage tab, left of the icon)."""
        from . import gxprint
        drawn, _ = _drawn(draw_name, self.original, None)
        cover = _cover(drawn) > 0.3
        letters = keyed(self.rgb, NAME_ZONE) & ~gxprint.tab()
        if self.original.get("stage"):                       # the "Evolves from" strip's letters are not the name's
            letters &= ~gxprint.stage_pieces()
            x0, _, x1, _ = gx.STAGE_PIECES[1]
            letters[STRIP_TOP:, x0:x1] = False
        dy, _ = _best_dy(letters, cover, NAME_SHIFT)
        return letters & _rows_of(np.roll(cover, dy, 0), NEAR)

    @functools.cached_property
    def moves(self):
        """(body size, [(kind, block, layers, dy: how far the print lies under the composers')], the letters): the
        best of SIZES; a block whose header lies a line or more off theirs (_head_dy) moved to it."""
        letters = keyed(self.rgb, (30, 330, 705, self.top))
        ink = keyed_ink(self.rgb, (30, 330, 705, self.top))
        best = None
        for size in SIZES:
            _, blocks = _blocks_drawn(self.original, self.top, size)
            if not blocks:
                return BODY_SIZE, [], letters
            total, landed, moved = 0, 0.0, []
            for kind, b, drawn, head in blocks:
                cover = _cover(drawn, ("text", "ability_name")) > 0.5
                dy, share = _best_dy(ink, cover, SHIFT)
                total += int(cover.sum())
                landed += share * int(cover.sum())
                moved.append((kind, b, drawn, dy, head))
            score = landed / max(total, 1)
            if best is None or score > best[0] + 0.01:
                best = (score, size, moved)
        self._heads = [head for *_, head in best[2]]
        self._text_dy = [dy for _, _, _, dy, _ in best[2]]          # _best_dy's (moves_bottom)
        return best[1], [(kind, b, drawn, _head_dy(letters, drawn, head, dy))
                         for kind, b, drawn, dy, head in best[2]], letters

    @functools.cached_property
    def off_line(self):
        """[(y0, y1)]: the rows of each block whose print moves found a line or more off the composers' (_head_dy: past
        SHIFT), from its header's top to the next block's (the last: to the banner). Its text, set in more lines than
        theirs, is taken off whole there (a short last line, "discard pile.", holds too little ink for _baselines)."""
        _, moved, _ = self.moves
        tops = [int(round(head + dy)) - LINE_UP for head, (_, _, _, dy) in zip(self._heads, moved)]
        return [(tops[i], tops[i + 1] if i + 1 < len(tops) else self.top)
                for i, (_, _, _, dy) in enumerate(moved) if abs(dy) > SHIFT]

    @functools.cached_property
    def lines(self):
        """{effect text: squeeze} for the blocks above the banner whose print breaks its text otherwise than SQUEEZE
        does. Each way AS_PRINTED's squeezes break it is scored by how its letters lie on the print's dark strokes
        (_line_fit; set from FIRST under the block's name, where the composers set it moved as the print lies, on the
        block's rows: from its name to the next one's, the last block's to the banner); of those not BREAK_MARGIN worse
        than SQUEEZE's, the loosest in the print's number of lines (the prints break a line about where its words stop
        fitting at full spacing, squeezing harder only to save a line), else the best when BREAK_CLEAR better."""
        from . import fancards
        size, moved, _ = self.moves
        if not moved or fancards.is_card(self.original.get("id")):   # a fan's font is not the prints': its breaks
            return {}                                                  # would cram Gill Sans's words (as SQUEEZE does)
        _, blocks = _blocks_drawn(self.original, self.top, size)
        ink = keyed_ink(self.rgb, (30, 330, 705, self.top))
        bases = _baselines(ink, (30, 330, 705, self.top))
        heads = [head + dy for (_, _, _, head), (_, _, _, dy) in zip(blocks, moved)]
        k = size / BODY_SIZE
        out = {}
        for i, (kind, b, _, _) in enumerate(blocks):
            if not b.get("effect"):
                continue
            text, types = _effect(b)
            below = heads[i + 1] - LINE_SKIP if i + 1 < len(heads) else self.top        # the last: to the banner
            y0, y1 = int(heads[i] + LINE_SKIP), int(below)
            mine = [y for y in bases if y0 < y < y1]
            if y1 <= y0 or not mine:
                continue
            # the print's lines: from the first (FIRST under the name) to its last baseline, a PITCH each (lines set
            # close merge into one band of ink, whose baseline is its last line's)
            n = 1 + max(0, round((max(mine) - heads[i] - FIRST * k) / (PITCH * k)))
            dy, gap = moved[i][3], None
            if abs(dy) > SHIFT:                     # its header found a line or more off (_head_dy): the print's
                below = moved[i + 1][3] if i + 1 < len(moved) else self._text_dy[-1]    # lines told by how far
                gap = len(paragraph(text, size)) + round((below - dy) / (PITCH * k))    # (art read as lines: 121)
            scored, seen = {}, set()
            for squeeze in sorted(AS_PRINTED, reverse=True):        # the loosest way of each break first
                lines = paragraph(text, size, squeeze=squeeze)
                key = tuple(len(ws) for ws, _, _ in lines)
                if key in seen and squeeze != SQUEEZE:
                    continue
                seen.add(key)
                cov, at, _ = text_cover(lines, BODY_X, heads[i] + FIRST * k, types, np.zeros((H, W), np.float32))
                scored[squeeze] = (_line_fit(cov > 0.5, at, ink, y0, y1, k), len(lines))
            if gap is not None and any(count == gap for _, count in scored.values()):
                n = gap                             # (a count no squeeze reaches: the print sets it otherwise)
            default = scored[SQUEEZE][0]
            fair = [q for q in sorted(scored, reverse=True) if scored[q][0] >= default - BREAK_MARGIN]
            counted = [q for q in fair if scored[q][1] == n]
            if counted:                             # the loosest with the print's lines
                pick = counted[0]
            else:                                   # a short last line too faint to count: the best fit, if clearly
                pick = max(fair, key=lambda q: scored[q][0])
                pick = pick if scored[pick][0] >= default + BREAK_CLEAR else SQUEEZE
            if paragraph_key(text, size, pick) != paragraph_key(text, size, SQUEEZE):
                out[b["effect"]] = pick
        return out

    @property
    def moves_bottom(self):
        """Where the print's stack ends: the banner's top, moved as its last block's text lies off the composers' (not
        its header: one found a line off lies so for a text in more lines, which ends where theirs does)."""
        _, moved, _ = self.moves
        return self.top + (self._text_dy[-1] if moved else 0)

    def moves_off(self):
        """_moves_off, the caller's own copy: found once for the print (printed_of keeps it from one render of the
        card to the next, and its holofoil asks for it too)."""
        return self._moves_off.copy()

    @functools.cached_property
    def _moves_off(self):
        """bool HxW: the print of the blocks above the banner: their letters (keyed) on the rows the composers' blocks
        lie on and on the print's own lines of text there (_baselines: a block set otherwise than the composers set
        it, a line more or less, is taken whole too), the cost icons on their slots (found on the print) and the
        Ability badges (their red pills)."""
        _, moved, letters = self.moves
        out = np.zeros((H, W), bool)
        rows = np.zeros((H, W), bool)
        top = self.top
        for kind, b, drawn, dy in moved:
            rows |= _rows_of(np.roll(_cover(drawn) > 0.2, dy, 0), NEAR)
        for y0, y1 in self.off_line:
            rows[max(0, y0):y1, TEXT_X[0]:TEXT_X[1]] = True
        if rows.any():
            first = int(np.flatnonzero(rows.any(1))[0])
            box = (TEXT_X[0], max(330, first - LINES_ABOVE), TEXT_X[1], top)
            for base in _baselines(keyed_ink(self.rgb, box), box):
                rows[max(0, base - LINE_UP):base + LINE_DOWN, TEXT_X[0]:TEXT_X[1]] = True
        out |= letters & rows
        y0 = max(330, int(np.flatnonzero(rows.any(1))[0]) - 10) if rows.any() else 330
        out |= _slot_icons(self.rgb, y0, top - 2)
        hue, sat, val = hsv(self.rgb)
        out |= gx.badge_pills(hue, sat, val, y0, top - 2)
        return out

    @functools.cached_property
    def gx_set(self):
        """(size, squeeze) the print sets its GX attack's text at, found by setting it again at each of GX_FIT_SIZES,
        broken each way AS_PRINTED's squeezes break it there, and comparing each with the print line by line
        (_line_ncc): the best. (A comparison of shapes, not of pixels shared: the print's strokes are bolder than the
        composers' letters, and a count of pixels shared took larger letters for a better fit.) Its squeeze: of those
        breaking the text as the best does at its size, the nearest full spacing (1.0: the prints break a line about
        where its words stop fitting at full spacing), which an edited text is broken with too. (GX_SIZE, SQUEEZE) for
        a card without the GX attack's text."""
        g = gx_attack(self.original)
        text, types = _effect(g) if g else ("", [])
        if not text:
            return GX_SIZE, SQUEEZE
        x0, x1 = TEXT_X
        y0, y1 = self.top + 60, 880
        sig = np.zeros((H, W), np.float32)
        sig[y0:y1, x0:x1] = cv2.GaussianBlur(_darkness(self.rgb, (x0, y0, x1, y1))[y0:y1, x0:x1], (0, 0),
                                             GX_FIT_BLUR)
        scored = []                                 # (score, size, squeeze, the lines' word counts)

        def at_size(size):
            first = self.top + _gx_first(size)
            seen = {}
            for squeeze in sorted(AS_PRINTED, reverse=True):
                lines = paragraph(text, size, BODY_SIZE, squeeze=squeeze)
                key = tuple(len(ws) for ws, _, _ in lines)
                if key not in seen:
                    drawn = np.zeros((H, W), np.float32)
                    cov, at, _ = text_cover(lines, BODY_X, first, types, drawn)
                    mine = np.zeros((H, W), np.float32)
                    mine[y0:y1, x0:x1] = cv2.GaussianBlur(np.maximum(cov, drawn)[y0:y1, x0:x1], (0, 0), GX_FIT_BLUR)
                    seen[key] = _line_ncc(mine, sig, at, size, y0, y1)
                scored.append((seen[key], size, squeeze, key))

        for size in GX_FIT_SIZES:                   # every one (half a px apart and then the best's neighbours missed
            at_size(size)                           # the best on 20 of 558 prints: a peak a quarter px wide)
        best = max(scored, key=lambda t: t[0])
        alike = [t[2] for t in scored if t[1] == best[1] and t[3] == best[3]]
        return best[1], min(alike, key=lambda q: (abs(q - 1.0), -q))

    @property
    def gx_squeeze(self):
        """The squeeze the print's GX attack's text breaks with (gx_set): an edited text broken with it too."""
        return self.gx_set[1]

    @functools.cached_property
    def gx_count(self):
        """How many lines the print's GX attack's text takes, set again as gx_set has it (_gx_lines' most: a shorter
        text set larger in as many); None without it."""
        g = gx_attack(self.original)
        text, _ = _effect(g) if g else ("", [])
        if not text:
            return None
        size, squeeze = self.gx_set
        return len(_gx_lines(text, size, self.top, squeeze)[0])

    @functools.cached_property
    def gx(self):
        """(size, dy, the letters of the GX attack's text under the banner): its size the print's (gx_set; set
        smaller still where an edited text does not fit); dy, how far its first line lies under the composers' (at
        most GX_SHIFT). The letters taken off: those on the rows of the text set again as the print sets it, and on
        the print's own lines of text there."""
        if gx_attack(self.original) is None:
            return GX_SIZE, 0, np.zeros((H, W), bool)
        box = (30, self.top + 60, 705, 880)
        letters, ink = keyed(self.rgb, box), keyed_ink(self.rgb, box)
        bases = _baselines(ink, box)
        size, squeeze = self.gx_set
        drawn, _ = _drawn(_draw_gx_text, self.original, self.top, size, squeeze=squeeze)
        cover = _cover(drawn, ("text",)) > 0.5
        mine = _baselines(cover, box)
        dy = int(np.clip(round(bases[0] - mine[0]), -GX_SHIFT, GX_SHIFT)) if bases and mine else 0
        rows = _rows_of(np.roll(cover, dy, 0), NEAR)
        for base in bases:
            rows[max(0, base - LINE_UP):base + LINE_DOWN, TEXT_X[0]:TEXT_X[1]] = True
        return size, dy, letters & rows

    @functools.cached_property
    def gx_ink(self):
        """The colour the print sets its GX attack's text in: UB_RED on a print with the Ultra Beast banner (its own,
        BANNER_OWN off the template) whose text's strokes lie near red more than near blue (66 prints), else BLUE
        (a red ground beside blue letters outnumbers them: sm12-213, sm3-132)."""
        if gx_attack(self.original) is None:
            return BLUE
        kind = "tag" if self.original.get("tag_team") else "gx"
        if _banner_aligned(self.rgb, self.banner_off(), self.top, kind)[0] <= BANNER_OWN:
            return BLUE
        px = self.rgb[keyed_ink(self.rgb, (30, self.top + 60, 705, 880)) & self.gx[2]]
        red = int(((px[:, 0] > 150) & (px[:, 1] < 80) & (px[:, 2] < 80)).sum())
        blue = int(((px[:, 2] > 120) & (px[:, 0] < 80) & (px[:, 2] > px[:, 1] + 40)).sum())     # (not teal: sm4-105)
        return UB_RED if red > blue else BLUE

    def banner_off(self):
        """bool HxW: what the banner holds over its ground: white words, figures and logos, the icons, the plus."""
        top = self.top
        rows = self.rgb[top - 3:top + 60]
        _, sat, _ = hsv(rows)
        content = (luminance(rows) > 150) & (sat < 0.3)
        content[:7] = content[-7:] = False                    # the silver rims, and the banner's two ends: the banner
        content[:, :BANNER_INNER[0]] = content[:, BANNER_INNER[1]:] = False
        content = dilate(content, 2)
        content[:, 40:300] |= _icon_cover_of(rows.shape, self.original, top)
        out = np.zeros((H, W), bool)
        out[top - 3:top + 60] = content
        out[:, :40] = out[:, 712:] = False
        return out

    def row_off(self, sides, retreat):
        """bool HxW: the row's print an edit takes off: the sides that change, the Retreat circles dropped."""
        canvas = np.zeros((H, W, 4), np.float32)
        with layers.recording() as drawn, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            draw_row(canvas, self.original, sides, retreat)
        kept = _retreat_printed(self.rgb, range(retreat[0]) if retreat else (), grow=0)
        icons_ = (dilate(drawn.get("row_icon", np.zeros((H, W))) > 0.05, ICON_GROW)
                  | _retreat_printed(self.rgb, range(*retreat) if retreat else ())) & ~kept
        text = drawn.get("row_text", np.zeros((H, W))) > 0.05
        lum = luminance(self.rgb)
        bg = cv2.medianBlur(np.clip(lum, 0, 255).astype(np.uint8), 31).astype(np.float32)
        dark = (bg - lum) > 25
        found = dark & dilate(text, NEAR)
        n, labels = cv2.connectedComponents(found.astype(np.uint8))
        hit = np.unique(labels[found & dilate(text, 2)])
        whole = np.isin(labels, hit[hit > 0])
        return (icons_ | dilate(found | whole, 2)) & ~kept


RETREAT_REACH = 12    # px from where the composers set a Retreat circle that a print's own may lie (a fan-made card's
                      # are set 27.5 px apart, not 29.5: its third 6 px left of the composers')


def _retreat_printed(rgb, slots, grow=1 + ICON_GROW):
    """bool HxW: the Retreat circles the print shows at those slots (0 the first), as found on it: each the circle
    found within RETREAT_REACH of its slot, grow px round it; none found there: nothing (the composers' circle, drawn,
    stands for it). The circles kept (grow 0) are left out of what is taken off: a fan-made card's touch."""
    out = np.zeros((H, W), bool)
    slots = list(slots)
    if not slots:
        return out
    y0, y1, x0 = int(ROW_Y - 22), int(ROW_Y + 22), int(RETREAT_X0 - 30)
    gray = cv2.GaussianBlur(cv2.cvtColor(np.clip(rgb[y0:y1, x0:], 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY),
                            (3, 3), 0.8)
    f = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=20, param1=80, param2=12,
                         minRadius=int(ROW_R) - 3, maxRadius=int(ROW_R) + 4)
    found = [] if f is None else [(cx + x0, cy + y0, r) for cx, cy, r in f[0]]
    yy, xx = np.mgrid[:H, :W]
    for i in slots:
        want = RETREAT_X0 + RETREAT_PITCH * i
        near = [c for c in found if abs(c[0] - want) <= RETREAT_REACH and abs(c[1] - ROW_Y) <= 6]
        if near:
            cx, cy, r = min(near, key=lambda c: abs(c[0] - want))
            out |= np.hypot(xx - cx, yy - cy) <= max(r, ROW_R) + grow
    return out


def _slot_icons(rgb, y0, y1):
    """bool HxW: the cost icons printed on the cost slots between rows y0 and y1 (circles found there), each with its
    white ring and a pixel round it."""
    gray = cv2.GaussianBlur(cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), (3, 3), 0.8)
    out = np.zeros((H, W), bool)
    if y1 - y0 < 30:
        return out
    x1 = int(COST_X0 + COST_PITCH * 4 + COST_R + 4)
    f = cv2.HoughCircles(gray[y0:y1, 40:x1], cv2.HOUGH_GRADIENT, dp=1, minDist=30, param1=80, param2=15,
                         minRadius=15, maxRadius=24)
    yy, xx = np.mgrid[:H, :W]
    for cx, cy, r in ([] if f is None else f[0]):
        cx, cy = cx + 40, cy + y0
        slot = round((cx - COST_X0) / COST_PITCH)
        if 0 <= slot < 5 and abs(cx - (COST_X0 + COST_PITCH * slot)) <= 6:
            out |= np.hypot(xx - (COST_X0 + COST_PITCH * slot), yy - cy) <= COST_R + 1.5
    return out


def _icon_cover_of(shape, card, top):
    """_icon_cover for a card dict (its GX attack's cost; a TAG TEAM's plus)."""
    g = gx_attack(card)
    n = len((g.get("cost") or [])) if g else 0
    out = np.zeros((shape[0], 260), bool)
    yy, xx = np.mgrid[:shape[0], :260]
    for i in range(n):
        out |= np.hypot(xx + 40 - (COST_X0 + COST_PITCH * i), yy - 3 - BANNER_ICON_DY) < BANNER_R + 4
    if card.get("tag_team") and n:
        x = COST_X0 + COST_PITCH * (n - 1) + BANNER_R + PLUS_GAP
        out |= (np.abs(xx + 40 - x) < 18) & (np.abs(yy - 3 - BANNER_ICON_DY) < 18)
    return out


# ================================================================ editing
def _fill_banner(img, content, top, kind):
    """The banner's content pixels set back to the banner (banner_template), the template moved onto the card's
    banner first (the shift, up to BANNER_ALIGN px each way, that fits what the card shows of it best: the banner
    shades steeply down its rows, so a pixel off reads as a row of light or dark), then shaded as the card's banner is
    round them: their difference smoothed along the rows (BANNER_SMOOTH px) more than across them. A banner the
    template does not fit (BANNER_OWN: the Ultra Beasts' red swirls, 66 prints, 50-90 off where every other print lies
    under 7) is filled by LaMa: its swirls carry on through the hole, where the template's smoothed colour left the
    old words' shapes."""
    y0, y1 = top - 3, top + 60
    rows = img[y0:y1, :, :3]
    hole = content[y0:y1]
    err, tmpl, seen = _banner_aligned(img, content, top, kind)
    if err > BANNER_OWN:
        return inpaint.inpaint(img, content)
    diff = np.where(seen[..., None], rows - tmpl, 0).astype(np.float32)
    sig = (BANNER_SMOOTH, 1.5)
    w = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), sigmaX=sig[0], sigmaY=sig[1])
    d = cv2.GaussianBlur(diff, (0, 0), sigmaX=sig[0], sigmaY=sig[1]) / np.maximum(w, 1e-3)[..., None]
    wide = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 12)
    d_wide = cv2.GaussianBlur(diff, (0, 0), 12) / np.maximum(wide, 1e-3)[..., None]
    d = np.where((w > 0.05)[..., None], d, d_wide)      # a row the content fills all along: the broad shading
    out = img.copy()
    out[y0:y1, :, :3] = np.where(hole[..., None], tmpl + d, rows)
    return out


BANNER_ALIGN, BANNER_SMOOTH = 2, 18


def _banner_aligned(img, content, top, kind):
    """(mean px off, the template moved onto the card's banner, the banner pixels it was fitted on): the shift of
    banner_template, up to BANNER_ALIGN px each way, that fits what img shows of its banner round the content best."""
    tmpl = banner_template()[kind]
    rows = img[top - 3:top + 60, :, :3]
    seen = ~dilate(content[top - 3:top + 60], 5)    # the card's banner round the content, past its soft shadows
    seen[:, :BANNER_INNER[0]] = seen[:, BANNER_INNER[1]:] = False
    seen[:7] = seen[-7:] = False                    # its silver rims: their edges would rule the fit
    best = None
    for dy in range(-BANNER_ALIGN, BANNER_ALIGN + 1):
        for dx in range(-BANNER_ALIGN, BANNER_ALIGN + 1):
            moved = np.roll(tmpl, (dy, dx), axis=(0, 1))
            err = float(np.abs(rows - moved)[seen].mean()) if seen.any() else 0.0
            if best is None or err < best[0]:
                best = (err, moved)
    return best[0], best[1], seen
BANNER_OWN = 25.0      # mean px off the template past which a print's banner is its own design (LaMa fills it)


def _banner_rows(original, over_border=False):
    """bool HxW: the GX banner's rows, over the art (x 28 to BORDER_X), or (over_border) where its slanted right end
    runs over the card's border."""
    top = banner_top(original)
    out = np.zeros((H, W), bool)
    if over_border:
        out[top - 3:top + 60, BORDER_X:BANNER_END] = True
    else:
        out[top - 3:top + 60, 28:BORDER_X] = True
    return out


def _fill_columns(img, where):
    """where's pixels filled down each column from the rows just above and below it (the card's border: the same
    all the way down)."""
    out = img.copy()
    for x in np.flatnonzero(where.any(0)):
        ys = np.flatnonzero(where[:, x])
        a, b = ys.min() - 1, ys.max() + 1
        t = ((ys - a) / max(1, b - a))[:, None]
        out[ys, x, :3] = img[a, x, :3] * (1 - t) + img[b, x, :3] * t
    return out


TAG_LOGO_REF = ("sm9-33", (403, 42, 508, 96))      # a TAG TEAM print and the box round its name bar's GX logo
TAG_LOGO_SCORE = 0.6


@_locked
def tag_logo():
    """(the TAG TEAM name bar's GX logo as TAG_LOGO_REF prints it: grey patch for matching, bool patch: the logo's own
    pixels, its rim in): smaller than a GX's (gxprint.logo misses it); where the TAG TEAM prints' logos, each found by
    matching, agree."""
    from . import gxprint
    path = _asset("tag-logo.npz")
    if not path.exists():
        ref_id, (x0, y0, x1, y1) = TAG_LOGO_REF
        patch = _scan_rgb(ref_id).mean(-1)[y0:y1, x0:x1].astype(np.float32)
        crops = []
        for card_id in gxprint.TAG_SOURCES:
            rgb = _scan_rgb(card_id)
            at = _match_logo(rgb, patch)
            if at:
                crops.append(rgb[at[1]:at[1] + y1 - y0, at[0]:at[0] + x1 - x0])
        crops = np.stack(crops)
        _, share, _ = gxprint._mode(crops, np.ones(crops.shape[:3], bool))
        shape = np.zeros(share.shape, np.uint8)
        pts = np.argwhere(share >= 0.8)[:, ::-1].astype(np.int32)
        cv2.fillConvexPoly(shape, cv2.convexHull(pts), 1)
        np.savez_compressed(path, patch=patch, shape=cv2.dilate(shape, np.ones((3, 3), np.uint8)) > 0)
    data = np.load(path)
    return data["patch"], data["shape"]


def _match_logo(rgb, patch):
    """(x, y) of the logo's box on the print, if it matches well (TAG_LOGO_SCORE)."""
    from . import gxprint
    x0, y0, x1, y1 = gxprint.LOGO_SEARCH
    res = cv2.matchTemplate(rgb.mean(-1)[y0:y1, x0:x1].astype(np.float32), patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return (x0 + x, y0 + y) if score >= TAG_LOGO_SCORE else None


def logo_shape(scan, tag=False):
    """bool HxW: the name bar's GX logo on the print (a TAG TEAM's its own, smaller), none found: all False."""
    from . import gxprint
    if not tag:
        return gxprint.logo_mask(scan[..., :3])
    patch, shape = tag_logo()
    out = np.zeros(scan.shape[:2], bool)
    found = _match_logo_sized(scan[..., :3], patch, shape)
    if found:
        (x, y), shape = found
        h, w = shape.shape
        out[y:y + h, x:x + w] = shape[:out.shape[0] - y, :out.shape[1] - x]
    return out


TAG_LOGO_SURE = 0.85     # a TAG TEAM logo matching this well at its size is the prints' (they match 0.95 and up)
TAG_LOGO_SIZES = (0.9, 0.925, 0.95, 0.975, 1.025, 1.05, 1.075, 1.1)   # else tried at these sizes: a fan-made card's
                                                                        # (fancards.py) is drawn 5 % smaller


def _match_logo_sized(rgb, patch, shape):
    """((x, y), shape there) of the TAG TEAM logo on the print: at its size, or, matching less than TAG_LOGO_SURE so,
    at the size of TAG_LOGO_SIZES that matches best (its shape resized with it); None if none matches TAG_LOGO_SCORE."""
    from . import gxprint
    x0, y0, x1, y1 = gxprint.LOGO_SEARCH
    gray = rgb.mean(-1)[y0:y1, x0:x1].astype(np.float32)

    def match(size):
        p = patch if size == 1 else cv2.resize(patch, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, p.astype(np.float32), cv2.TM_CCOEFF_NORMED))
        return score, size, (x0 + x, y0 + y)

    best = match(1)
    if best[0] < TAG_LOGO_SURE:
        best = max([best] + [match(z) for z in TAG_LOGO_SIZES])
    score, size, at = best
    if score < TAG_LOGO_SCORE:
        return None
    if size != 1:
        shape = cv2.resize(shape.astype(np.float32), None, fx=size, fy=size, interpolation=cv2.INTER_LINEAR) > 0.5
    return at, shape


def _logo_mask(scan, tag=False):
    return dilate(logo_shape(scan, tag), 1)


def keyline_grow(card_id):
    """px the letters taken off are grown by: KEYLINE_GROW, or SHINY_KEYLINE_GROW on a shiny full-art print (its words
    lie on the art itself, a thin white keyline round them: grown more, the lines' masks merge into solid bands and
    the art between the letters, the outlines going on under them, is lost to LaMa's guess)."""
    from . import shinyfill
    return SHINY_KEYLINE_GROW if shinyfill.applies(tcg.card(card_id)) else KEYLINE_GROW


def taken_off(scan, original, card, groups, printed=None, grow=KEYLINE_GROW):
    """(mask for LaMa, mask filled along its rows (the weakness row), the banner's content) of what the edited groups
    take off the print; the letters grown grow px (keyline_grow)."""
    p = printed or Printed(scan, original)
    lama, row, banner = (np.zeros((H, W), bool) for _ in range(3))
    if "name" in groups:
        lama |= p.name | _logo_mask(scan, bool(original.get("tag_team")))
    if "moves" in groups:
        lama |= p.moves_off()
    if "gx" in groups:
        lama |= p.gx[2]
        if gx_attack(card) is None:          # the banner goes: the art rebuilt under it, the border down its columns
            lama |= _banner_rows(original)
            row |= _banner_rows(original, over_border=True)
            if gx_attack(original) is not None:     # and every letter of its text (a print may wrap its reminder
                top = banner_top(original)          # onto a line the composers' does not: sm12-110's "a game.)")
                lama |= keyed(p.rgb, (30, top + 60, 705, 880))
        else:
            banner |= p.banner_off()
    if "row" in groups:
        sides = [s for s in ("weakness", "resistance") if _side_view(original.get(s)) != _side_view(card.get(s))]
        a, b = int(original.get("retreat") or 0), int(card.get("retreat") or 0)
        row |= p.row_off(sides, (min(a, b), a))
    lama = dilate(lama, grow)
    if lama.any():
        lama = _closed(lama, original)
    return lama & ~banner, row, banner


CLOSE = 11      # px: a sliver of the print narrower than this between what is taken off (between lines of text, under
                # a word, between the text and the GX banner's rim) taken too: LaMa's fill round it showed it as dashes


def _closed(lama, original):
    """lama with its narrow gaps closed (CLOSE), the GX banner's rows (a print's banner, kept) and the weakness row's
    band counted as taken off while closing so the gaps down to their rims go too, but not taken off themselves."""
    wall = np.zeros((H, W), bool)
    x0, y0, x1, y1 = ROW_BAND
    wall[y0:y1, x0:x1] = True
    if gx_attack(original) is not None:
        top = banner_top(original)
        wall[top:top + BANNER_ROWS[1] + 2, 28:BORDER_X] = True      # its outline to its bottom rim (row 58)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE, CLOSE))
    closed = cv2.morphologyEx((lama | wall).astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    return (closed & ~wall) | lama


def keep_shown(card_id, scan, original, lama):
    """lama (taken_off's) without a shiny full-art print's own outlines (shinyfill.shown_outlines): the letter finder
    takes its flat cyan, next to the white ground, for letters' ink, and they would be filled again from a guess.
    Other prints' lama as it is."""
    from . import shinyfill
    if not lama.any() or not shinyfill.applies(tcg.card(card_id)):
        return lama
    rgb = scan[..., :3]
    exclude = _banner_rows(original) | _slot_icons(rgb, 330, H - 120) | _logo_mask(scan, bool(original.get("tag_team")))
    return lama & ~shinyfill.shown_outlines(rgb, lama, shinyfill.outline_colour(rgb, ~lama), exclude)


def cleaned(card_id, scan, original, card, groups, printed=None, from_textless=True):
    """The print with what the edited groups set taken off (LaMa; the banner's content from its template; the weakness
    row along its rows), cached by the print and what is taken off. A shiny full-art print (Hidden Fates' Shiny Vault
    GX, 157a) is filled by shinyfill: its outlines kept crisp and its sparkles whole. Any other print whose textless
    print Qwen made (textless.py; from_textless) is filled from it (_from_textless). -> RGBA float32"""
    from . import modern, shinyfill, shinytwin
    from . import textless as made
    shiny = shinyfill.applies(tcg.card(card_id))
    twin = shiny and shinytwin.twin(card_id) is not None      # its Japanese print shows art the words hide
    kept = None if shiny or not from_textless else made.stored(card_id, False)
    if kept is not None and printed is None:
        printed = printed_of(scan, original)
    lama, row, banner = taken_off(scan, original, card, groups, printed, keyline_grow(card_id))
    lama = keep_shown(card_id, scan, original, lama)
    key = hashlib.sha256(np.ascontiguousarray(scan, np.float32).tobytes() + lama.tobytes() + row.tobytes()
                         + banner.tobytes()).hexdigest()[:12]
    how = f"shiny{SHINY_VERSION}-{'jp' + str(shinytwin.VERSION) + '-' if twin else ''}" if shiny else ""
    if kept is not None:                  # the textless print itself in the name: a redone one is not served stale
        how += f"qwen{made.VERSION}-{hashlib.sha256(np.ascontiguousarray(kept).tobytes()).hexdigest()[:8]}-"
    out = cache.path("art", f"gxedit-v{CLEAN_VERSION}-{how}{card_id}-{'-'.join(groups)}-{key}.png")
    if out.exists():
        return load_rgba(out)
    # the banner's end over the border first: LaMa, rebuilding the art beside it, would carry its dark navy on
    border = row & _banner_rows(original, over_border=True)
    base = _fill_columns(scan, border) if border.any() else scan
    keep = True
    if not lama.any():
        art = base.copy()
    elif shiny:
        guide = None
        if twin:
            try:
                guide = shinytwin.guide(card_id, base, lama)
            except cache.DownloadError as e:      # offline: filled without it this once, not kept
                warnings.warn(f"{card_id}: its Japanese print could not be fetched ({e}); filled without it")
                keep = False
        art = shinyfill.fill(base, lama, guide=guide)
    elif kept is not None:
        art = _from_textless(card_id, base, lama, kept, _stale_textless(printed, tcg.scan(card_id), kept))
    else:
        art = inpaint.inpaint(base, lama)
    if banner.any():
        art = _fill_banner(art, banner, banner_top(original), "tag" if original.get("tag_team") else "gx")
    if (row & ~border).any():                 # not sampled off a Retreat circle kept beside it (a fan card's touch)
        a, b = int(original.get("retreat") or 0), int(card.get("retreat") or 0)
        kept = dilate(_retreat_printed(scan[..., :3], range(min(a, b)), grow=0), 1)
        art = modern.fill_band(art, row & ~border, keep=kept)
    if keep:
        save_rgba(art, out)
    return art


TEXTLESS_MOVED_GROW = 4     # px round what a retype changed on the print that the textless print's art is not used in
STALE_NEAR = 40             # levels: a textless print's pixel this near the print's still shows it
STALE_SHARE = 0.5           # share of a header's letters a textless print still shows that makes its block's rows stale


def _stale_textless(printed, own, kept):
    """bool HxW: the rows (Printed.off_line) of each block found a line off the composers' whose header's letters the
    textless print (kept) still shows, STALE_SHARE of them within STALE_NEAR of the print (own): it was made with a hole
    that missed them (sm8-121's "Ability Lost Out", made before HEAD_REACH: Qwen redrew the half in its hole). LaMa
    fills them; a textless print made again without them is used there."""
    out = np.zeros((H, W), bool)
    if own.shape != kept.shape:
        return out
    _, _, letters = printed.moves
    near = np.abs(kept[..., :3] - own[..., :3]).max(-1) < STALE_NEAR
    for y0, y1 in printed.off_line:
        head = np.zeros((H, W), bool)
        head[max(0, y0):y0 + LINE_UP + LINE_DOWN, TEXT_X[0]:TEXT_X[1]] = True
        head &= letters
        if head.any() and (head & near).sum() >= STALE_SHARE * head.sum():
            out[max(0, y0 - KEYLINE_GROW - CLOSE):y1, :] = True
    return out


def _from_textless(card_id, base, lama, kept, stale=None):
    """base with lama filled from the print's textless print (kept, the no-GX one: art wherever words were). Not where
    the textless print kept the print's own pixels (outside its hole, 3 px past what it changed: nothing of Qwen's to
    take) or where base is not
    the print (a retype's recoloured bar and band, the banner's end filled over the border; TEXTLESS_MOVED_GROW px
    round them: the textless art has the old colours there), nor where it is stale (_stale_textless): LaMa fills those
    as before."""
    own = tcg.scan(card_id)
    if own.shape != base.shape or kept.shape != base.shape:
        return inpaint.inpaint(base, lama)
    rebuilt = dilate(np.abs(kept[..., :3] - own[..., :3]).max(-1) > 0.5, 3)   # and its few unchanged px among them
    moved = dilate(np.abs(base[..., :3] - own[..., :3]).max(-1) > 0.5, TEXTLESS_MOVED_GROW)
    use = lama & rebuilt & ~moved
    if stale is not None:
        use &= ~stale
    art = base.copy()
    art[..., :3] = np.where(use[..., None], kept[..., :3], base[..., :3])
    rest = lama & ~use
    return inpaint.inpaint(art, rest) if rest.any() else art


def _logo_sprite(scan, tag=False):
    """(the print's own GX logo as a sprite, its reference point its left edge on row 0; its width), or None."""
    shape = logo_shape(scan, tag)
    if not shape.any():
        return None
    shape = dilate(shape, 1)
    ys, xs = np.nonzero(shape)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    alpha = cv2.GaussianBlur(shape[y0:y1, x0:x1].astype(np.float32), (0, 0), 0.6)
    return (scan[y0:y1, x0:x1, :3].copy(), alpha, float(x0), 0.0, (int(x0), int(y0))), float(x1 - x0)


def no_gx_bottom():
    """The stack's bottom (_stack's, as the banner's top is) on a card without its GX attack: its last baseline at
    NO_GX_LAST, where the prints end the GX attack's text."""
    return NO_GX_LAST + BOTTOM_TEXT


def blank(original, with_gx):
    """The print's card with nothing to set on it (no name's worth kept, no Ability or attack but, with_gx, its GX
    attack, no weakness, resistance or Retreat): what taken_off takes everything off the print for."""
    attacks = [a for a in original.get("attacks") or [] if with_gx and gx_attack({"attacks": [a]}) is not None]
    return {**original, "abilities": [], "attacks": attacks, "weakness": None, "resistance": None, "retreat": 0}


def textless(card_id, scan, original, with_gx, printed=None):
    """A shiny full-art print (shinyfill.applies) with all its words taken off: name and HP, Abilities and attacks
    with their costs, the GX attack's text, the weakness row's values; with_gx its GX banner left empty for a GX
    attack to be set in, else gone, the art rebuilt under it. The editor sets every word of a shiny print on this
    (off_card), so what an edit shows never hangs on which fields it changed. The one Qwen-Image-Edit made and kept
    (textless.py: python -m svrestyle textless) if there is one, a retyped scan's changes (157a's icon) carried onto
    it; else cleaned's fill (shinyfill), made once and kept."""
    from . import textless as made
    kept = made.stored(card_id, with_gx)
    if kept is None:
        return cleaned(card_id, scan, original, blank(original, with_gx), GROUPS, printed)
    own = tcg.scan(card_id)
    moved = np.abs(scan - own).max(-1) > 0.5            # what a retype changed on the print
    same = np.abs(kept[..., :3] - own[..., :3]).max(-1) < 0.5   # what the textless print kept of it
    out = np.where((moved & same)[..., None], scan, kept)
    out[..., 3] = scan[..., 3]
    return out


def off_card(card_id, original, card, groups):
    """(the card what is taken off is reckoned against, the groups set again): a shiny full-art print with any edit
    is set again whole on its textless print; any other print loses only what the edits change."""
    from . import shinyfill
    if groups and shinyfill.applies(tcg.card(card_id)):
        return blank(original, gx_attack(card) is not None), GROUPS + tuple(g for g in groups if g == STAGE)
    return card, groups


def compose_edits(card_id, scan, original, card, groups=None):
    """The GX print (scan: as printed, or retyped) with the edits set in place (groups: what to set again, default
    what the edits change; a shiny full-art print: every word, on its textless print). The words are taken off
    (cleaned), then the Stage pieces set (gxstage: a Stage card made Basic loses them first), then the words set.
    -> RGBA float32"""
    from . import gxstage
    original = as_printed(original)
    groups = changed(original, card) if groups is None else tuple(groups)
    if not groups:
        return scan
    printed = printed_of(scan, original)
    off, groups = off_card(card_id, original, card, groups)
    words = tuple(g for g in groups if g in GROUPS)
    if off is not card:                     # a shiny print: set again whole on its textless print
        canvas = textless(card_id, scan, original, gx_attack(card) is not None, printed).copy()
    elif words:
        canvas = cleaned(card_id, scan, original, off, words, printed).copy()
    else:
        canvas = scan.copy()
    if STAGE in groups:
        canvas = gxstage.erase(card_id, canvas, original, card)
        gxstage.draw(canvas, scan, original, card)
    top = banner_top(card)
    if "name" in groups:
        draw_name(canvas, card, _logo_sprite(scan, bool(card.get("tag_team"))))
    if "moves" in groups:
        size, _, _ = printed.moves
        bottom = printed.moves_bottom if gx_attack(card) is not None else no_gx_bottom()
        draw_moves(canvas, card, bottom, size, printed_lines=printed.lines)
    if "gx" in groups and gx_attack(card) is not None:
        size, dy, _ = printed.gx
        draw_gx(canvas, card, top, size, dy, printed.gx_ink, printed.gx_squeeze, printed.gx_count)
    if "row" in groups:
        shown = original if off is card else off     # what the canvas's row still shows: the print's, or nothing
        sides = tuple(s for s in ("weakness", "resistance") if _side_view(shown.get(s)) != _side_view(card.get(s)))
        a, b = int(shown.get("retreat") or 0), int(card.get("retreat") or 0)
        draw_row(canvas, card, sides, (min(a, b), b))
    canvas[..., 3] = scan[..., 3]
    return canvas
