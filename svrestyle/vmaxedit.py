"""A Sword & Shield Pokemon VMAX kept as printed and edited in place (the editor's "vmax" layout): its name and HP,
type (its name-bar icon), abilities and attacks (cost, name, damage, text), weakness, resistance and retreat, in the
Sword & Shield look, the way gxedit.py edits a Pokemon-GX print. Only what an edit changes is taken off and set again;
the rest keeps the print's pixels (an unedited VMAX is its scan). The card stays a VMAX: its name, its VMAX logo,
stage box, "Evolves from ... V" strip, Gigantamax / Dynamax tag, VMAX rule and footer are the print's.

Every VMAX prints its text alike: the regular Holo Rare VMAX of swsh1 to swsh12.5 (SOURCES, their TCG Live scans),
the promos, Shining Fates' Shiny Vault and Crown Zenith share one template. Measured on SOURCES:
- Name: Gill Sans Bold 50.5 px at 0.88 width, pen at x 139.5 on baseline 78.5, black in a white keyline; the print's
  own VMAX logo (lifted where every print agrees: logo) on row LOGO_Y, its box LOGO_GAP px after the name's pen end
  (median of 103 prints; the letters' side bearings spread it +-3). The name is set narrower to keep the logo from
  running past NAME_END (the prints' names end by x 403.5: Galarian Slowking, Shadow Rider Calyrex); a regional or
  form prefix ("Galarian", "Single Strike", "Ice Rider") is set PREFIX_RATIO the size at PREFIX_XSCALE width, PREFIX_GAP
  before the name (the six prefixed prints).
- HP: white figures and label in a dark keyline (the reverse of a GX's), the prints' own (hp_glyphs: lifted as
  gxedit lifts the GX ones, off the print turned negative).
- Abilities and attacks: set as Sun & Moon GX prints set them (gxedit's composers score the same on VMAX prints,
  0.48 median against 0.48 on GX prints): the names GillSans Condensed Bold 41 at 0.885 from x 236.3, the damage in the
  Scarlet & Violet figures, the effect text Gill Sans Medium 26.3 px from x 58, 617 px wide, justified (gxedit.
  paragraph), lines 28.6 px apart. What differs, measured the same way on both: the cost icons are 44 px apart from
  x 72 (a GX's 40.7 from 70.7), centred COST_DY over the name's baseline; past a five-icon cost the names start at
  x 280; the first line of text lies FIRST under its name (0.55 px further than a GX's); a block's last baseline lies
  GAP_TEXT over the next name (1 px closer). The stack ends with its last baseline BOTTOM_TEXT over STACK_BOTTOM. An
  Ability: the prints' red badge (badge), its name in RED.
- Weakness row: white words on a black bar; the type icons at x 127.5 and 319.5, Retreat's 28 px apart from x 540.5,
  all on row 895.5; the values (x2, -30) in the prints' own white glyphs (row_glyphs).
- Type icon: centred at TYPE_ICON, each type's the median of its prints' icons (type_icons). Fairy, which no VMAX
  prints, is the Sun & Moon GX name-bar icon (gxprint), scaled.

Taking off (Printed): the original set again and each piece moved onto the print, as gxedit does; the name's letters
(keyed in white), the VMAX logo (found by matching) and the HP's white figures and dark rim, the blocks' letters and
cost icons and badges, and the weakness row's changed values and icons come off. LaMa rebuilds the art under the
name and blocks; the weakness row is filled along its rows (fill_rows). Cached per print and edit (cleaned).
"""
import copy
import functools
import hashlib
import json
import threading
import warnings

import cv2
import numpy as np

from . import cache, compose, gxedit, hybrid, inpaint, layers, lifted, tcg
from . import typeset as ts
from .imaging import dilate, fill_holes, hsv, load_rgba, luminance, put_sprite, save_rgba

W, H = 733, 1024
ASSET_VERSION = "1"       # lifted sprites and glyphs: bump when what they hold changes
CLEAN_VERSION = 4         # cleaned prints: bump when what is taken off changes

# What the editor changes, by group (changed): the name bar (name, logo, HP), the type icon, the blocks, the row.
GROUPS = ("name", "type", "moves", "row")
TYPES = ("Grass", "Fire", "Water", "Lightning", "Psychic", "Fighting", "Darkness", "Metal", "Fairy", "Dragon",
         "Colorless")
SUFFIX = " VMAX"

# The regular Holo Rare VMAX prints of the main sets in the TCG Live extract, measured on and lifted from.
SOURCES = (
    "swsh1-116", "swsh1-142", "swsh1-50", "swsh1-80", "swsh10-026", "swsh10-073", "swsh10.5-048", "swsh11-049",
    "swsh12-058", "swsh12.5-054", "swsh12.5-066", "swsh12.5-101", "swsh12.5-104", "swsh2-122", "swsh2-137",
    "swsh2-18", "swsh2-36", "swsh2-50", "swsh2-71", "swsh2-93", "swsh3-115", "swsh3-117", "swsh3-119", "swsh3-144",
    "swsh3-2", "swsh3-20", "swsh3-34", "swsh3.5-15", "swsh3.5-17", "swsh3.5-23", "swsh4-127", "swsh4-141", "swsh4-21",
    "swsh4-37", "swsh4-44", "swsh4-99", "swsh4.5-19", "swsh4.5-38", "swsh4.5-45", "swsh4.5-51", "swsh4.5-55",
    "swsh5-110", "swsh5-19", "swsh5-22", "swsh5-51", "swsh5-86", "swsh5-88", "swsh6-100", "swsh6-113", "swsh6-125",
    "swsh6-21", "swsh6-46", "swsh6-75", "swsh6-8", "swsh6-90", "swsh7-101", "swsh7-111", "swsh7-123", "swsh7-14",
    "swsh7-18", "swsh7-29", "swsh7-30", "swsh7-41", "swsh7-51", "swsh7-59", "swsh7-65", "swsh7-75", "swsh7-8",
    "swsh7-92", "swsh7-95", "swsh8-104", "swsh8-114", "swsh8-157", "swsh8-218", "swsh8-23", "swsh8-40", "swsh8-45",
    "swsh8-79", "swsh9-029", "swsh9-069", "swsh9-097",
)

# ---------------------------------------------------------------- inks
INK = gxedit.INK                                            # black print
WHITE = gxedit.WHITE
KEYLINE = gxedit.KEYLINE                                    # the name's and the text's white keyline
HP_EDGE = (np.array([14, 14, 16], np.float32), 2.4, 1.0)    # the HP's dark keyline (2 px whole, a soft third)
RED = np.array([148, 16, 16], np.float32)                   # an Ability's name (21 prints' darkest red)

# ---------------------------------------------------------------- name bar
NAME_FACE, NAME_SIZE, NAME_X, NAME_BASE, NAME_XSCALE = ts.BOLD, 50.5, 139.5, 78.5, 0.88
NAME_MIN_XSCALE = 0.6
PREFIX_RATIO, PREFIX_XSCALE, PREFIX_GAP = 0.6, 0.72, 6.0
NAME_END = 403.5                       # x a name ends by, its logo after it (the longest prints' names)
NAME_HP_ROOM = 114.5                   # ... and as far left of the HP's left edge (518 on a three-figure HP)
LOGO_REF = ("swsh3-20", (352, 30, 454, 94))     # a print and the box round its VMAX logo
LOGO_Y = 30                            # the logo's box top on every print
LOGO_GAP = 2.5                         # px from the name's pen end to the logo's box
LOGO_SEARCH = (150, 16, 640, 104)      # where a print's logo is looked for
LOGO_SCORE = 0.5
NAME_ZONE = (128, 26, 640, 95)         # the name (right of the stage box, above the "Evolves from" strip)
HP_BOX = (480, 30, 639, 95)            # the HP and its label (left of the type icon)
HP_FIGURE_H = 36                       # px: shorter shapes there are the label's letters (14 px)

# ---------------------------------------------------------------- type icon
TYPE_ICON = (669.5, 61.5)
TYPE_ICON_R = 29.5                     # its white ring's outer edge
TYPE_ICON_COVER = 31.5                 # what a new icon covers (the ring's soft dark rim)

# ---------------------------------------------------------------- abilities and attacks
ATK_FACE, ATK_SIZE, ATK_XSCALE = gxedit.ATK_FACE, gxedit.ATK_SIZE, gxedit.ATK_XSCALE
COL_X, COL_GAP = gxedit.COL_X, 11.0    # the names' column; past the widest cost: its last icon's rim + this (x 280)
COST_X0, COST_PITCH, COST_DY = 72.0, 44.0, -16.8
COST_R = 21.0                          # a cost icon with its white ring
DMG_RIGHT = gxedit.DMG_RIGHT
BODY_SIZE, BODY_X = gxedit.BODY_SIZE, gxedit.BODY_X
FIRST = 34.8                           # px from a name's baseline to its text's first baseline
GAP_TEXT, GAP_HEAD = 65.0, 67.0        # from a block's last baseline (text, name alone) to the next name's
#                                        (the residual over every print: 30 gaps after text, median 0; 4 after a name alone)
STACK_BOTTOM = 863.0                   # the stack's foot: its last baseline BOTTOM_TEXT over it
BOTTOM_TEXT = BOTTOM_HEAD = 12.0
TOP_LIMIT = 400                        # a stack reaching above this sets its text smaller (SHRINK)
SHRINK = gxedit.SHRINK
SIZES = gxedit.SIZES
ROW_TOP = 876                          # the weakness row's first row: the blocks' print ends above it
BADGE_X0, BADGE_DY, BADGE_W, BADGE_H = 36, -36, 200, 40     # the badge sprite's crop: from x 36, baseline - 36
BADGE_REDTOP = 32                      # the badge's red starts this far over its name's baseline (21 prints)
BADGE_RED, BADGE_LETTERS, BADGE_COLS, BADGE_RUN = 0.6, 0.35, (70, 200), (16, 40)

# ---------------------------------------------------------------- weakness row
ROW_Y = 895.5
ROW_ICONS = {"weakness": 127.5, "resistance": 319.5}
ROW_R = 12.8
RETREAT_X0, RETREAT_PITCH = 540.5, 28.0
ROW_BOXES = {"weakness": (140, 887, 214, 906), "resistance": (332, 887, 410, 906)}   # the black bar inside
ROW_BAND = (20, 880, 712, 912)
ROW_INSIDE = (884, 909)
KEPT_MARGIN = 1.5                      # px past a kept Retreat circle's rim it keeps (a print's lies a px or two off)                # the bar's black inside, between its silver rims
ROW_FALLBACK = dict(face=ts.BOLD, size=34.0, base=906.5)    # a value the prints never print, in Gill Sans
ROW_FALLBACK_X = {"weakness": 144.0, "resistance": 336.0}

# ---------------------------------------------------------------- finding what is printed
NEAR = gxedit.NEAR
SHIFT = gxedit.SHIFT
NAME_SHIFT = 4
KEYLINE_GROW = gxedit.KEYLINE_GROW
HP_GROW = 3            # px round the HP's white figures: their dark keyline
ICON_GROW = gxedit.ICON_GROW
TEXT_X = gxedit.TEXT_X
LINES_ABOVE, LINE_UP, LINE_DOWN, LINE_SKIP = (gxedit.LINES_ABOVE, gxedit.LINE_UP, gxedit.LINE_DOWN,
                                               gxedit.LINE_SKIP)

_lock = threading.RLock()


def _locked(build):
    """build run alone (the GUI renders on threads), its warnings kept out of the render's."""
    @functools.wraps(build)
    def run(*a, **k):
        with _lock, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return build(*a, **k)
    return run


def _asset(name):
    return cache.path("assets", f"vmaxedit-v{ASSET_VERSION}", name)


def _scan_rgb(card_id):
    return tcg.scan(card_id)[..., :3].astype(np.float32)


# ================================================================ card data
def is_vmax(record):
    """A TCGdex record of a Pokemon VMAX."""
    return record.get("category") == "Pokemon" and (record.get("stage") == "VMAX"
                                                    or str(record.get("name") or "").endswith(SUFFIX))


def takes_name(name):
    return str(name).endswith(SUFFIX)


def base_name(name):
    name = str(name)
    return name[:-len(SUFFIX)] if name.endswith(SUFFIX) else name


def read_card(card_id):
    """A Pokemon VMAX as printed, in the shape the editor and the export take: its name (without VMAX; a regional or
    form prefix apart, as the bar sets it smaller) and HP, type, abilities and attacks, weakness, resistance and
    retreat are edited on its print. It evolves from the V it names ("evolves_from"), a Stage 1 to the export. Its
    texts as the cards print them (curly apostrophes, "Pokémon"), as edit.apply sets them, so an unedited card reads
    unedited."""
    from . import edit
    c = copy.deepcopy(tcg.card(card_id))
    name = c.get("name", "")
    if not is_vmax(c):
        raise SystemExit(f"{card_id} is {name!r}: not a Pokemon VMAX")
    if c["set"]["id"] in tcg.CLASSIC_SETS:
        raise SystemExit(f"{card_id} is {name!r}, a Classic Collection reprint: edit the card it reprints")
    types = c.get("types") or []
    if not types:
        raise SystemExit(f"{card_id}: TCGdex gives {name!r} no type")
    base = edit.printed(base_name(name))
    prefix = next((p for p in compose.PREFIXES if base.startswith(p + " ")), "")
    blocks = [dict(b) for b in (c.get("abilities") or []) + (c.get("attacks") or [])]
    for b in blocks:
        b["name"] = edit.printed(b.get("name"))
        b["effect"] = edit.printed(b.get("effect"))
    n_ab = len(c.get("abilities") or [])
    return {
        "id": card_id, "vmax_print": True, "type": types[0], "prefix": prefix, "name": base[len(prefix):].strip(),
        "hp": str(c.get("hp", "")), "stage": 1, "evolves_from": edit.printed(c.get("evolveFrom") or ""),
        "abilities": blocks[:n_ab], "attacks": blocks[n_ab:],
        "weakness": _side((c.get("weaknesses") or [None])[0]), "resistance": _side((c.get("resistances") or [None])[0]),
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "reg_mark": c.get("regulationMark") or "", "rarity_name": c.get("rarity") or "",
        "retype": True,                 # its type shows in its name-bar icon alone: any type can take its place
    }


def _value(value):
    """A weakness-row value as printed (×2, -30)."""
    return str(value or "").strip().replace("x", "×").replace("−", "-")


def _side(v):
    """A weakness or resistance as read_card keeps it: its value as edit.apply writes it (_value)."""
    return {**v, "value": _value(v.get("value"))} if v else None


def _side_view(v):
    return gxedit._side_view(v)


def changed(original, card):
    """Which of GROUPS the edits change (texts compared as edit.apply sets them)."""
    out = []
    if any(" ".join(str(original.get(k) or "").split()) != " ".join(str(card.get(k) or "").split())
           for k in ("prefix", "name", "hp")):
        out.append("name")
    if original.get("type") != card.get("type"):
        out.append("type")
    view = lambda c: gxedit._norm([[[gxedit._text(a.get("name")), gxedit._text(a.get("effect"))]
                                    for a in c.get("abilities") or []],
                                   [gxedit._attack_view(a) for a in c.get("attacks") or []]])
    if view(original) != view(card):
        out.append("moves")
    if (gxedit._norm([_side_view(original.get(s)) for s in ("weakness", "resistance")])
            != gxedit._norm([_side_view(card.get(s)) for s in ("weakness", "resistance")])
            or int(original.get("retreat") or 0) != int(card.get("retreat") or 0)):
        out.append("row")
    return tuple(out)


# ================================================================ lifted pieces (built once from the prints)
def _save_sprites(name, sprites):
    path = _asset(name)
    arrays, meta = {}, {}
    for k, (crop, alpha, cx, cy, origin) in sprites.items():
        arrays[f"{k}__rgb"], arrays[f"{k}__a"] = crop, alpha
        meta[k] = [float(cx), float(cy), list(origin)]
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")


_sprites = cache.Recent(32 << 20)         # the sprite files read, by file, time of change and size


def _load_sprites(name):
    """The sprites _save_sprites wrote, or None: the file read once (until it changes), each answer its own copy."""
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


def _slot_rows(rgb, y0, y1):
    """Centre rows of the cost icons on the first slot between y0 and y1, top to bottom."""
    gray = cv2.GaussianBlur(cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), (3, 3), 0.8)
    f = cv2.HoughCircles(gray[y0:y1, 40:105], cv2.HOUGH_GRADIENT, dp=1, minDist=40, param1=80, param2=15,
                         minRadius=16, maxRadius=23)
    found = [] if f is None else [float(y + y0) for x, y, r in f[0] if abs(x + 40 - COST_X0) < 5]
    return sorted(found)


def _icon_places(kind):
    """{type: [(card id, cx, cy)]} of the prints' icons of a kind ("cost", "row", "name")."""
    places = {}
    for card_id in SOURCES:
        c = tcg.card(card_id)
        if kind == "name":
            places.setdefault((c.get("types") or ["Colorless"])[0], []).append((card_id, *TYPE_ICON))
            continue
        if kind == "cost":
            attacks = c.get("attacks") or []
            rows = _slot_rows(_scan_rgb(card_id), 400, ROW_TOP)
            if len(rows) != len(attacks):
                continue
            for cy, a in zip(rows, attacks):
                for i, t in enumerate(a.get("cost") or [gxedit.EMPTY]):
                    places.setdefault(t, []).append((card_id, COST_X0 + COST_PITCH * i, cy))
            continue
        for side in ("weakness", "resistance"):
            v = (c.get("weaknesses" if side == "weakness" else "resistances") or [None])[0]
            if v:
                places.setdefault(v["type"], []).append((card_id, ROW_ICONS[side], ROW_Y))
        for i in range(int(c.get("retreat") or 0)):
            places.setdefault("Colorless", []).append((card_id, RETREAT_X0 + RETREAT_PITCH * i, ROW_Y))
    return places


def _build_icons(kind):
    r_alpha = {"cost": COST_R, "row": ROW_R, "name": TYPE_ICON_COVER}[kind]
    inner = {"cost": COST_R - 3, "row": ROW_R - 3, "name": TYPE_ICON_R - 6}[kind]
    half = int(np.ceil(r_alpha)) + 3
    out = {}
    for t, places in _icon_places(kind).items():
        places = places[:60]
        crops = [gxedit._crop4(_scan_rgb(cid), cx, cy, half) for cid, cx, cy in places]
        if len(crops) < (1 if t == gxedit.EMPTY else 2):
            continue
        out[t] = gxedit._disc_sprite4(gxedit._aligned_median(crops, inner * 4), r_alpha)
    return out


def _gx_icon(type_name, r, ring_r):
    """A type no VMAX prints (Fairy, Dragon as a cost): the Sun & Moon GX name-bar icon (gxprint), its symbol disc
    scaled to the ring's inside and ringed in white as the Sword & Shield icons are."""
    from . import gxprint
    tmpl = gxprint.template(type_name if type_name in gxprint.TYPES else "Colorless")
    cx, cy = gxprint.ICON
    inner = ring_r - max(2.0, ring_r * 0.08)
    half = int(np.ceil(r)) + 3
    n = 2 * half + 1
    scale = gxprint.ICON_R / inner
    m = np.float32([[scale, 0, cx - half * scale], [0, scale, cy - half * scale]])
    crop = cv2.warpAffine(tmpl, m, (n, n), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[:n, :n]
    d = np.hypot(xx - half, yy - half)
    a = np.clip(inner + 0.5 - d, 0, 1)[..., None]
    crop = crop * a + KEYLINE[0] * (1 - a)
    alpha = np.clip(r + 0.5 - d, 0, 1).astype(np.float32)
    return crop.astype(np.float32), alpha, float(half), float(half), (0, 0)


@_locked
def icons():
    """{"cost" | "row" | "name": {type: sprite}}: Sword & Shield's energy icons as the VMAX prints set them (a cost
    icon in its white ring, the weakness row's small ones, the name bar's type icon), each the median of up to 60 of
    its prints' icons aligned on one another."""
    out = {}
    for kind in ("cost", "row", "name"):
        got = _load_sprites(f"icons-{kind}.npz")
        if got is None:
            got = _build_icons(kind)
            _save_sprites(f"icons-{kind}.npz", got)
        out[kind] = got
    return out


def icon(type_name, kind="cost"):
    """The sprite of a type's icon of a kind ("cost", "row", "name"; gxedit.EMPTY: an attack costing nothing). A hybrid
    cost ("Fire|Water"): the two icons on one disc, cut along its 45° line (hybrid.py)."""
    if hybrid.is_hybrid(type_name):
        return hybrid.sprite(icon, type_name, kind)
    sprites = icons()[kind]
    if type_name in sprites:
        return sprites[type_name]
    if type_name == gxedit.EMPTY:
        return gxedit.icon(gxedit.EMPTY, "cost") if kind == "cost" else sprites.get("Colorless")
    r, ring = {"cost": (COST_R, COST_R - 0.6), "row": (ROW_R, ROW_R - 0.4),
               "name": (TYPE_ICON_COVER, TYPE_ICON_R)}[kind]
    return _gx_icon(type_name, r, ring)


def put_icon(canvas, type_name, cx, cy, kind="cost"):
    with layers.kind("row_icon" if kind == "row" else "icon"):
        put_sprite(canvas, icon(type_name, kind), cx, cy)


@_locked
def badge():
    """Sword & Shield's Ability badge (sprite; its reference point the crop's top left, set at (BADGE_X0, baseline +
    BADGE_DY)): the median of the Ability prints' badges, where they agree."""
    got = _load_sprites("badge.npz")
    if got is None:
        crops = []
        for card_id in SOURCES:
            c = tcg.card(card_id)
            if not c.get("abilities"):
                continue
            rgb = _scan_rgb(card_id)
            hue, sat, val = hsv(rgb)
            red = ((hue < 15) | (hue > 340)) & (sat > 0.55) & (val > 0.4)
            share = red[:, BADGE_COLS[0]:BADGE_COLS[1]].mean(1)
            share[:400] = 0
            share[ROW_TOP:] = 0
            ys = np.flatnonzero(share > BADGE_RED)
            if not len(ys):
                continue
            base = ys.min() + BADGE_REDTOP
            crop = rgb[base + BADGE_DY:base + BADGE_DY + BADGE_H, BADGE_X0:BADGE_X0 + BADGE_W]
            if crop.shape[:2] == (BADGE_H, BADGE_W):
                crops.append(crop)
        if len(crops) < 3:
            raise SystemExit("too few VMAX Ability prints to lift the badge from")
        med, alpha = gxedit._shared(crops, 30.0)
        hull = np.zeros(alpha.shape, np.uint8)
        pts = np.argwhere(alpha > 0.5)[:, ::-1].astype(np.int32)
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
        alpha = cv2.GaussianBlur(hull.astype(np.float32), (0, 0), 0.6)
        got = {"badge": (med, alpha, 0.0, 0.0, (0, 0))}
        _save_sprites("badge.npz", got)
    return got["badge"]


def _badge_span():
    """x0, x1 of the badge sprite's pill on the card."""
    _, alpha, _, _, _ = badge()
    cols = np.flatnonzero(alpha.max(0) > 0.5)
    return BADGE_X0 + int(cols[0]), BADGE_X0 + int(cols[-1]) + 1


def badge_pills(rgb, y0, y1):
    """bool HxW: the red Ability badges printed between rows y0 and y1, each the pill the badge sprite covers."""
    hue, sat, val = hsv(rgb)
    share = (((hue < 15) | (hue > 340)) & (sat > 0.55) & (val > 0.4))[:, BADGE_COLS[0]:BADGE_COLS[1]].mean(1)
    out = np.zeros(rgb.shape[:2], bool)
    x0, x1 = _badge_span()
    y = y0
    while y < y1:
        if share[y] > BADGE_RED:
            start = y
            while y < y1 and share[y] > BADGE_LETTERS:
                y += 1
            if BADGE_RUN[0] <= y - start <= BADGE_RUN[1]:
                out |= ts.rounded_box(x0 - 2, start - 4, x1 + 2, y + 4, (y - start) / 2 + 4) > 0.02
        y += 1
    return out


# ---------------------------------------------------------------- the VMAX logo
def _match_logo(rgb, patch):
    """(x, y) of the logo's box on the print, if it matches well (LOGO_SCORE)."""
    x0, y0, x1, y1 = LOGO_SEARCH
    res = cv2.matchTemplate(rgb.mean(-1)[y0:y1, x0:x1].astype(np.float32), patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return (x0 + x, y0 + y) if score >= LOGO_SCORE else None


@_locked
def logo():
    """(grey patch the logo is found by, bool patch: the logo's own pixels): the VMAX logo where the prints' logos,
    each found by matching LOGO_REF's, agree (the art round it differs print to print)."""
    path = _asset("logo.npz")
    if not path.exists():
        ref_id, (x0, y0, x1, y1) = LOGO_REF
        patch = _scan_rgb(ref_id).mean(-1)[y0:y1, x0:x1].astype(np.float32)
        crops = []
        for card_id in SOURCES:
            rgb = _scan_rgb(card_id)
            at = _match_logo(rgb, patch)
            if at:
                crops.append(rgb[at[1]:at[1] + y1 - y0, at[0]:at[0] + x1 - x0])
        _, alpha = gxedit._shared(crops, 24.0)
        shape = fill_holes(alpha > 0.5)
        np.savez_compressed(path, patch=patch, shape=cv2.dilate(shape.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    with np.load(path) as data:
        return data["patch"], data["shape"]


def logo_shape(scan):
    """bool HxW: the name bar's VMAX logo on the print (none found: all False)."""
    patch, shape = logo()
    out = np.zeros(scan.shape[:2], bool)
    at = _match_logo(scan[..., :3], patch)
    if at:
        h, w = shape.shape
        out[at[1]:at[1] + h, at[0]:at[0] + w] = shape
    return out


def _logo_sprite(scan):
    """(the print's own VMAX logo as a sprite, its reference point its box's left edge on row 0; its width), or None."""
    shape = logo_shape(scan)
    if not shape.any():
        return None
    patch, box = logo()
    ys, xs = np.nonzero(shape)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    alpha = cv2.GaussianBlur(shape[y0:y1, x0:x1].astype(np.float32), (0, 0), 0.6)
    bx = x0 - int(np.flatnonzero(box.any(0))[0])            # the box's left edge on the print
    return (scan[y0:y1, x0:x1, :3].copy(), alpha, float(bx), 0.0, (int(x0), int(y0))), float(x1 - bx)


# ---------------------------------------------------------------- HP
def _hp_cover_print(rgb):
    """HxW coverage of the HP's white figures and label, keyed by their dark rim (the print turned negative)."""
    return gxedit.keyed_cover(255.0 - rgb, HP_BOX, ink_max=110, white_min=170)


def _hp_samples(rgb, hp):
    cov = _hp_cover_print(rgb)
    figures = [f for f in lifted.shapes(cov, min_h=HP_FIGURE_H) if f[2] >= 10]
    if len(figures) != len(hp):
        return []
    letters = [f for f in lifted.shapes(cov, 8, HP_FIGURE_H - 12) if f[0] + f[2] < figures[0][0] and f[1] > 62][-2:]
    seq = (lifted.LABEL, *hp)
    out = [(seq, j + 1, lifted.cut(cov, f[4], *f[:4])) for j, f in enumerate(figures)]
    if len(letters) == 2:
        x0, y0 = min(f[0] for f in letters), min(f[1] for f in letters)
        x1, y1 = max(f[0] + f[2] for f in letters), max(f[1] + f[3] for f in letters)
        out.append((seq, 0, lifted.cut(cov, letters[0][4] | letters[1][4], x0, y0, x1 - x0, y1 - y0)))
    return out


@_locked
def hp_glyphs():
    """The VMAX prints' own HP figures and label (lifted.Glyphs, right-aligned as printed), lifted off every print of
    SOURCES as gxedit lifts the GX ones."""
    shapes_file, model_file = _asset("hp.npz"), _asset("hp.json")
    if not model_file.exists():
        samples = []
        for card_id in SOURCES:
            samples += _hp_samples(_scan_rgb(card_id), str(tcg.card(card_id).get("hp") or ""))
        gxedit._save_glyphs(lifted.fit(lifted.average(samples)), shapes_file, model_file)
    return gxedit._load_glyphs(shapes_file, model_file)


HP_FALLBACK = dict(face=ts.COND_BOLD, size=64.0, xscale=0.89, x=633.5, base=87.0, anchor="r")   # F1 0.85 on "330"
HP_LABEL_GAP = 4          # px from the label's right edge to the figures' left (the lifted 330's)


def hp_cover(hp):
    """The HP and its label as the VMAX prints set them: their own lifted figures (VMAX print HPs from 300 to 340
    alone: figures 0 to 4); an HP with a figure they never print in HP_FALLBACK, the print's label HP_LABEL_GAP
    before it."""
    hp = str(hp)
    glyphs = hp_glyphs()
    seq = lifted.sequence("hp", hp)
    if hp and all(c in glyphs.shapes for c in seq):
        return lifted.render([(glyphs.shapes[ch], x, y) for ch, x, y in lifted.place(glyphs, seq)])
    figures = ts.coverage([dict(text=hp, **HP_FALLBACK)])
    if lifted.LABEL not in glyphs.shapes:
        return figures
    _, x, y = lifted.place(glyphs, [lifted.LABEL, "0"])[0]
    label = lifted.render([(glyphs.shapes[lifted.LABEL], x, y)])
    cols, ends = np.flatnonzero(figures.max(0) > 0.3), np.flatnonzero(label.max(0) > 0.3)
    if not len(cols) or not len(ends):
        return figures
    shift = float(cols[0] - HP_LABEL_GAP - ends[-1])
    return np.maximum(figures, cv2.warpAffine(label, np.float32([[1, 0, shift], [0, 1, 0]]), (W, H)))


def hp_left(hp):
    cols = np.flatnonzero(hp_cover(hp).max(0) > 0.1)
    return float(cols[0]) if len(cols) else 518.0


# ================================================================ typesetting
def _name_column(card):
    """x of every attack's (and Ability's) name: COL_X, or past the card's widest cost."""
    widest = max([len(a.get("cost") or []) for a in card.get("attacks") or []] or [0])
    return max(COL_X, COST_X0 + COST_PITCH * (widest - 1) + COST_R + COL_GAP) if widest else COL_X


def name_items(card, end):
    """typeset items of the name (a prefix smaller) ending by x end; -> (items, pen end)."""
    prefix, name = compose.name_parts(card)
    small = NAME_SIZE * PREFIX_RATIO
    gap = PREFIX_GAP if prefix else 0.0
    pre_w = ts.text_width(prefix, NAME_FACE, small, PREFIX_XSCALE) if prefix else 0.0
    room = end - NAME_X - pre_w - gap
    natural = ts.text_width(name, NAME_FACE, NAME_SIZE)
    xscale = min(NAME_XSCALE, room / max(natural, 1.0))
    size = NAME_SIZE
    if xscale < NAME_MIN_XSCALE:
        k = max(0.75, xscale / NAME_MIN_XSCALE)
        size, xscale = size * k, min(NAME_MIN_XSCALE, room / max(natural * k, 1.0))
        if xscale < NAME_MIN_XSCALE - 1e-6:
            warnings.warn(f"name {card['name']!r} squeezed to {xscale:.2f} width to fit the bar")
    x_big = NAME_X + pre_w + gap
    items = [dict(text=prefix, face=NAME_FACE, size=small, x=NAME_X, base=NAME_BASE, xscale=PREFIX_XSCALE),
             dict(text=name, face=NAME_FACE, size=size, x=x_big, base=NAME_BASE, xscale=xscale)]
    return items, x_big + ts.text_width(name, NAME_FACE, size, xscale)


def name_end(hp, logo_w):
    """x the name must end by: NAME_END, or further left on an HP reaching further left."""
    return min(NAME_END, hp_left(hp) - NAME_HP_ROOM) if logo_w else hp_left(hp) - 20.0


def draw_name(canvas, card, logo_sprite):
    """Name, the VMAX logo after it (logo_sprite: (sprite, its width) as the print has it) and the HP."""
    hp = str(card["hp"])
    items, end = name_items(card, name_end(hp, logo_sprite[1] if logo_sprite else 0))
    with layers.kind("name"):
        ts.stamp(canvas, ts.coverage(items), INK, KEYLINE)
    if logo_sprite:
        sprite, _ = logo_sprite
        with layers.kind("logo"):
            put_sprite(canvas, sprite, end + LOGO_GAP, 0)      # (the sprite keeps the print's row)
    with layers.kind("hp"):
        ts.stamp(canvas, hp_cover(hp), WHITE, HP_EDGE)


def draw_type(canvas, type_name):
    with layers.kind("icon"):
        put_sprite(canvas, icon(type_name, "name"), *TYPE_ICON)


# ---------------------------------------------------------------- blocks
def _laid(card, size, printed_lines=None):
    """[(kind, block, its text's lines, energy types)] (gxedit.paragraph). printed_lines: {effect text: squeeze}."""
    blocks = [("ability", a) for a in card.get("abilities") or []] + [("attack", a) for a in card.get("attacks") or []]
    out = []
    for kind, b in blocks:
        text, types = gxedit._effect(b)
        squeeze = (printed_lines or {}).get(b.get("effect") or "")
        out.append((kind, b, gxedit.paragraph(text, size, squeeze=squeeze) if text else [], types))
    return out


GAPS = (FIRST, GAP_TEXT, GAP_HEAD)    # a stack's spacing (another Sword & Shield print's: vedit.GAPS, a Pokemon V's)


def _stack(laid, bottom, size, gaps=None):
    """Header baselines of laid blocks stacked up from bottom (gaps: (FIRST, GAP_TEXT, GAP_HEAD), default GAPS)."""
    first, gap_text, gap_head = gaps or GAPS
    k = size / BODY_SIZE
    heads, y = [], None
    for kind, b, lines, _ in reversed(laid):
        if y is None:
            last = bottom - (BOTTOM_TEXT if lines else BOTTOM_HEAD)
        else:
            last = y - (gap_text if lines else gap_head)
        span = sum(p for _, _, p in lines[1:])
        head = last - span - first * k if lines else last
        heads.append(head)
        y = head
    return heads[::-1]


def layout(card, bottom, size=None, printed_lines=None, gaps=None):
    """(body size, laid blocks, their header baselines): the first of SHRINK whose stack stays under TOP_LIMIT."""
    start = size or BODY_SIZE
    s, laid, heads = start, [], []
    for k in SHRINK:
        s = start * k
        laid = _laid(card, s, printed_lines if k == 1.0 else None)
        heads = _stack(laid, bottom, s, gaps)
        if not heads or heads[0] - 30 >= TOP_LIMIT:
            return s, laid, heads
    return s, laid, heads


def _draw_block(canvas, card, kind, b, lines, types, head, size, col, fill=INK, first=None, badge_sprite=None):
    """One block: an Ability (badge, red name) or an attack (icons, name, damage), and its text (its first line
    first px under the name, default FIRST). badge_sprite: (sprite, x, dy) an Ability's badge is set as, its reference
    point at (x, head + dy) (default the VMAX prints' badge(); a VSTAR's own: vstaredit.badge)."""
    first = FIRST if first is None else first
    k = size / BODY_SIZE
    drawn = np.zeros((H, W), np.float32)
    letters = []
    if kind == "ability":
        sprite, bx, bdy = badge_sprite or (badge(), BADGE_X0, BADGE_DY)
        with layers.kind("badge"):
            put_sprite(canvas, sprite, bx, head + bdy)
        with layers.kind("ability_name"):
            ts.stamp(canvas, ts.coverage([dict(text=b.get("name", ""), face=ATK_FACE, size=ATK_SIZE, x=col, base=head,
                                               xscale=compose.name_fit(b.get("name", ""), col, DMG_RIGHT))]),
                     RED, KEYLINE)
    else:
        for i, t in enumerate(b.get("cost") or [gxedit.EMPTY]):
            put_icon(canvas, t, COST_X0 + COST_PITCH * i, head + COST_DY)
        figures = compose.damage_figures(b.get("damage"), head)
        if figures is not None:
            np.maximum(drawn, figures, out=drawn)
        letters.append(dict(text=b.get("name", ""), face=ATK_FACE, size=ATK_SIZE, x=col, base=head,
                            xscale=compose.name_fit(b.get("name", ""), col, compose.name_end(figures, DMG_RIGHT))))
    if lines:
        cov, _, _ = gxedit.text_cover(lines, BODY_X, head + first * k, types, drawn)
        np.maximum(drawn, cov, out=drawn)
    with layers.kind("text"):
        ts.stamp(canvas, np.maximum(ts.coverage(letters), drawn), fill, KEYLINE)


def draw_moves(canvas, card, bottom=STACK_BOTTOM, size=None, printed_lines=None, gaps=None, badge_sprite=None):
    """The abilities and attacks stacked up from bottom (gaps: _stack's; badge_sprite: _draw_block's); -> the body
    size set."""
    s, laid, heads = layout(card, bottom, size, printed_lines, gaps)
    col = _name_column(card)
    first = (gaps or GAPS)[0]
    for (kind, b, lines, types), head in zip(laid, heads):
        _draw_block(canvas, card, kind, b, lines, types, head, s, col, first=first, badge_sprite=badge_sprite)
    return s


def _blocks_drawn(card, bottom, size, gaps=None):
    """(body size, [(kind, block, its layers, header baseline)]): the blocks as draw_moves sets them, one by one."""
    s, laid, heads = layout(card, bottom, size, gaps=gaps)
    col = _name_column(card)
    first = (gaps or GAPS)[0]
    out = []
    for (kind, b, lines, types), head in zip(laid, heads):
        drawn, _ = gxedit._drawn(_draw_block, card, kind, b, lines, types, head, s, col, first=first)
        out.append((kind, b, drawn, head))
    return s, out


# ---------------------------------------------------------------- weakness row
def _row_cover_print(rgb, box):
    """HxW coverage of the white print on the row's black bar in box."""
    x0, y0, x1, y1 = box
    out = np.zeros(rgb.shape[:2], np.float32)
    lum = luminance(rgb[y0:y1, x0:x1])
    out[y0:y1, x0:x1] = np.clip((lum - 90.0) / (230.0 - 90.0), 0, 1)
    return out


def _row_samples(rgb, value, box):
    cov = _row_cover_print(rgb, box)
    x0, _, x1, _ = box
    found = [s for s in lifted.shapes(cov, 2, 30, min_px=8) if s[0] > x0 and s[0] + s[2] < x1]
    if len(found) != len(value):
        return []
    seq = tuple(value)
    return [(seq, j, lifted.cut(cov, s[4], *s[:4])) for j, s in enumerate(found)]


@_locked
def row_glyphs(kind):
    """The VMAX prints' own white glyphs of a weakness-row value (lifted.Glyphs), or None."""
    shapes_file, model_file = _asset(f"row-{kind}.npz"), _asset(f"row-{kind}.json")
    if not model_file.exists():
        samples = []
        for card_id in SOURCES:
            c = tcg.card(card_id)
            side = (c.get("weaknesses" if kind == "weakness" else "resistances") or [{}])[0]
            value = _value(side.get("value"))
            if value:
                samples += _row_samples(_scan_rgb(card_id), value, ROW_BOXES[kind])
        if not samples:
            return None
        gxedit._save_glyphs(lifted.fit(lifted.average(samples)), shapes_file, model_file)
    return gxedit._load_glyphs(shapes_file, model_file)


def row_value(kind, value):
    """Coverage of a weakness-row value as the VMAX prints set it: their own glyphs, else Gill Sans Bold."""
    value = _value(value)
    glyphs = row_glyphs(kind)
    if glyphs is not None and value and all(ch in glyphs.shapes for ch in value):
        return lifted.render([(glyphs.shapes[ch], x, y) for ch, x, y in lifted.place(glyphs, list(value))])
    return ts.coverage([dict(text=value, x=ROW_FALLBACK_X[kind], **ROW_FALLBACK)])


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
        ts.stamp(canvas, cov, WHITE)


# ================================================================ finding what is printed
_printed = cache.Recent(2)                # printed_of's last two (counted, not weighed)


def printed_of(scan, original):
    """Printed(scan, original), the last two kept (as gxedit.printed_of): what it finds on the print does not depend on
    the edit, and a card is set again after every one, its holofoil asking for the same."""
    key = cache.digest(scan, json.dumps(original, sort_keys=True, ensure_ascii=False, default=repr))
    held = _printed.get(key)
    if held is None:
        held = Printed(scan.copy(), copy.deepcopy(original))
        _printed.put(key, held, 1)
    return held


class Printed:
    """Where the print sets the original's groups, found by setting them again and moving each piece onto the print's
    letters: the name bar; the blocks (their body size, each block's shift); the weakness row. BOTTOM and GAPS: where
    the composers end the stack and how they space it (a Pokemon V's: vedit.Printed); TOP and END: the rows the
    blocks' print is looked for between (a Pokemon VSTAR's two stacks: vstaredit.Printed)."""
    BOTTOM = STACK_BOTTOM
    GAPS = GAPS
    TOP, END = 330, ROW_TOP

    def __init__(self, scan, original):
        self.scan, self.original = scan, original
        self.rgb = scan[..., :3]

    @functools.cached_property
    def name(self):
        """bool HxW: the name's letters (keyed in white, the shapes where the composers' name lies, left of the
        logo)."""
        items, _ = name_items(self.original, name_end(self.original["hp"], 1))
        cover = ts.coverage(items) > 0.3
        x0, y0, x1, y1 = NAME_ZONE
        logo_at = np.flatnonzero(logo_shape(self.scan).any(0))
        right = int(logo_at[0]) + 2 if len(logo_at) else x1
        letters = gxedit.keyed(self.rgb, (x0, y0, right, y1))
        dy, _ = gxedit._best_dy(letters, cover, NAME_SHIFT)
        near = dilate(np.roll(cover, dy, 0), NEAR)
        n, labels = cv2.connectedComponents(letters.astype(np.uint8))
        hit = np.unique(labels[letters & near])
        return np.isin(labels, hit[hit > 0]) & near

    def hp(self):
        """bool HxW: the HP's white figures and label with their dark rim."""
        return dilate(_hp_cover_print(self.rgb) > 0.05, HP_GROW)

    @functools.cached_property
    def moves(self):
        """(body size, [(kind, block, layers, dy)], the letters): the best of SIZES."""
        letters = gxedit.keyed(self.rgb, (30, self.TOP, 705, self.END))
        ink = gxedit.keyed_ink(self.rgb, (30, self.TOP, 705, self.END))
        best = None
        for size in SIZES:
            _, blocks = _blocks_drawn(self.original, self.BOTTOM, size, self.GAPS)
            if not blocks:
                return BODY_SIZE, [], letters
            total, landed, moved = 0, 0.0, []
            for kind, b, drawn, head in blocks:
                cover = gxedit._cover(drawn, ("text", "ability_name")) > 0.5
                dy, share = gxedit._best_dy(ink, cover, SHIFT)
                total += int(cover.sum())
                landed += share * int(cover.sum())
                moved.append((kind, b, drawn, dy))
            score = landed / max(total, 1)
            if best is None or score > best[0] + 0.01:
                best = (score, size, moved)
        return best[1], best[2], letters

    @functools.cached_property
    def lines(self):
        """{effect text: squeeze} for blocks whose print breaks its text otherwise than gxedit.SQUEEZE does (as
        gxedit.Printed.lines finds them)."""
        size, moved, _ = self.moves
        if not moved:
            return {}
        _, blocks = _blocks_drawn(self.original, self.BOTTOM, size, self.GAPS)
        box = (30, self.TOP, 705, self.END)
        ink = gxedit.keyed_ink(self.rgb, box)
        bases = gxedit._baselines(ink, box)
        heads = [head + dy for (_, _, _, head), (_, _, _, dy) in zip(blocks, moved)]
        k = size / BODY_SIZE
        first = self.GAPS[0]
        out = {}
        for i, (kind, b, _, _) in enumerate(blocks):
            if not b.get("effect"):
                continue
            text, types = gxedit._effect(b)
            below = heads[i + 1] - LINE_SKIP if i + 1 < len(heads) else self.END
            y0, y1 = int(heads[i] + LINE_SKIP), int(below)
            mine = [y for y in bases if y0 < y < y1]
            if y1 <= y0 or not mine:
                continue
            n = 1 + max(0, round((max(mine) - heads[i] - first * k) / (gxedit.PITCH * k)))
            scored, seen = {}, set()
            for squeeze in sorted(gxedit.AS_PRINTED, reverse=True):
                lines = gxedit.paragraph(text, size, squeeze=squeeze)
                key = tuple(len(ws) for ws, _, _ in lines)
                if key in seen and squeeze != gxedit.SQUEEZE:
                    continue
                seen.add(key)
                cov, at, _ = gxedit.text_cover(lines, BODY_X, heads[i] + first * k, types,
                                               np.zeros((H, W), np.float32))
                scored[squeeze] = (gxedit._line_fit(cov > 0.5, at, ink, y0, y1, k), len(lines))
            pick = self.pick_break(scored, n)
            if gxedit.paragraph_key(text, size, pick) != gxedit.paragraph_key(text, size, gxedit.SQUEEZE):
                out[b["effect"]] = pick
        return out

    @staticmethod
    def pick_break(scored, n):
        """The squeeze a print breaks a paragraph as, of scored ({squeeze: (fit, lines)}, the loosest way of each break;
        n: the print's lines), as gxedit.Printed.lines picks it: of those not BREAK_MARGIN worse than SQUEEZE's, the
        loosest in n lines, else the best when BREAK_CLEAR better."""
        default = scored[gxedit.SQUEEZE][0]
        fair = [q for q in sorted(scored, reverse=True) if scored[q][0] >= default - gxedit.BREAK_MARGIN]
        counted = [q for q in fair if scored[q][1] == n]
        if counted:
            return counted[0]
        pick = max(fair, key=lambda q: scored[q][0])
        return pick if scored[pick][0] >= default + gxedit.BREAK_CLEAR else gxedit.SQUEEZE

    @property
    def moves_bottom(self):
        """Where the print's stack ends: BOTTOM, moved as its last block lies off the composers'."""
        _, moved, _ = self.moves
        return self.BOTTOM + (moved[-1][3] if moved else 0)

    def moves_off(self):
        """_moves_off, the caller's own copy: found once for the print (printed_of keeps it from one render of the
        card to the next, and its holofoil asks for it too)."""
        return self._moves_off.copy()

    @functools.cached_property
    def _moves_off(self):
        """bool HxW: the print of the blocks: their letters on the rows the composers' blocks lie on and on the
        print's own lines of text there, the cost icons on their slots and the Ability badges."""
        _, moved, letters = self.moves
        out = np.zeros((H, W), bool)
        rows = np.zeros((H, W), bool)
        for kind, b, drawn, dy in moved:
            rows |= gxedit._rows_of(np.roll(gxedit._cover(drawn) > 0.2, dy, 0), NEAR)
        if rows.any():
            first = int(np.flatnonzero(rows.any(1))[0])
            box = (TEXT_X[0], max(self.TOP, first - LINES_ABOVE), TEXT_X[1], self.END)
            for base in gxedit._baselines(gxedit.keyed_ink(self.rgb, box), box):
                rows[max(0, base - LINE_UP):base + LINE_DOWN, TEXT_X[0]:TEXT_X[1]] = True
        rows[self.END - 2:] = False
        out |= letters & rows
        y0 = max(self.TOP, int(np.flatnonzero(rows.any(1))[0]) - 10) if rows.any() else self.TOP
        out |= _slot_icons(self.rgb, y0, self.END - 2)
        out |= badge_pills(self.rgb, y0, self.END - 2)
        return out

    def row_off(self, sides, retreat):
        """bool HxW: the row's print an edit takes off: the sides that change, the Retreat circles dropped."""
        canvas = np.zeros((H, W, 4), np.float32)
        with layers.recording() as drawn, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            draw_row(canvas, self.original, sides, retreat)
        icon_drawn = drawn.get("row_icon", np.zeros((H, W))) > 0.05
        icons_ = dilate(icon_drawn, ICON_GROW)
        marks = (drawn.get("row_text", np.zeros((H, W))) > 0.05) | icon_drawn
        lum = luminance(self.rgb)
        bg = cv2.medianBlur(np.clip(lum, 0, 255).astype(np.uint8), 31).astype(np.float32)
        light = (lum - bg) > 25
        light[:ROW_INSIDE[0]] = light[ROW_INSIDE[1]:] = False   # the bar's silver rims are not print
        # the print's light letters and icon rings by those set again (a print's icon may lie a px or two off the
        # composers': the Shiny Vault's, its lower rim left behind)
        found = light & dilate(marks, NEAR)
        n, labels = cv2.connectedComponents(found.astype(np.uint8))
        hit = np.unique(labels[found & dilate(marks, 2)])
        whole = np.isin(labels, hit[hit > 0])
        out = icons_ | dilate(found | whole, 2)
        # the Retreat circles that stay: their rings touch the next one's, which the light shapes would take with it
        yy, xx = np.mgrid[:H, :W]
        for i in range((retreat or (int(self.original.get("retreat") or 0), 0))[0]):
            out &= np.hypot(xx - (RETREAT_X0 + RETREAT_PITCH * i), yy - ROW_Y) > ROW_R + KEPT_MARGIN
        x0, y0, x1, y1 = ROW_BAND
        keep = np.zeros((H, W), bool)
        keep[y0:y1, x0:x1] = True
        return out & keep


def _slot_icons(rgb, y0, y1):
    """bool HxW: the cost icons printed on the cost slots between rows y0 and y1, each with its white ring."""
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


# ================================================================ editing
def taken_off(scan, original, card, groups, printed=None, grow=KEYLINE_GROW):
    """(mask for LaMa, mask filled along its rows (the weakness row)) of what the edited groups take off the print."""
    p = printed or Printed(scan, original)
    lama, row = np.zeros((H, W), bool), np.zeros((H, W), bool)
    if "name" in groups:
        lama |= dilate(p.name, grow) | dilate(logo_shape(scan), 1) | p.hp()
    if "moves" in groups:
        lama |= dilate(p.moves_off(), grow)
    if "row" in groups:
        sides = [s for s in ("weakness", "resistance") if _side_view(original.get(s)) != _side_view(card.get(s))]
        a, b = int(original.get("retreat") or 0), int(card.get("retreat") or 0)
        row |= p.row_off(sides, (min(a, b), a))
    return lama, row


def cleaned(card_id, scan, original, card, groups, printed=None):
    """The print with what the edited groups set taken off (LaMa; the weakness row along its rows), cached by the
    print and what is taken off. -> RGBA float32"""
    lama, row = taken_off(scan, original, card, groups, printed)
    key = hashlib.sha256(np.ascontiguousarray(scan, np.float32).tobytes() + lama.tobytes()
                         + row.tobytes()).hexdigest()[:12]
    out = cache.path("art", f"vmaxedit-v{CLEAN_VERSION}-{card_id}-{'-'.join(groups)}-{key}.png")
    if out.exists():
        return load_rgba(out)
    art = inpaint.inpaint(scan, lama) if lama.any() else scan.copy()
    if row.any():
        art = fill_rows(art, row)
    save_rgba(art, out)
    return art


ROW_SAMPLE = 3          # px either side of a gap its ends are read from (their median)
ROW_REACH = 40          # px a gap's end is looked for, past what is printed beside it
ROW_PRINT = 25          # a pixel this much lighter than its row's median on the bar is print (a letter, an icon)


def fill_rows(img, where, inside=ROW_INSIDE, dark=False):
    """where's pixels filled along each pixel row: every gap blends from the colour just left of it to the colour just
    right of it (the median of ROW_SAMPLE px each side, past the print beside it: a Retreat circle kept next to one
    taken off). The weakness row is a black bar between silver rims that run along it, so a gap's rows carry on from
    either side (modern.fill_band, made for the Scarlet & Violet band's grain, finds no clean sample on the black and
    leaves rows of it unfilled). inside: the rows of the bar the print lies on; dark: the print is darker than the bar
    (a Pokemon VSTAR's black words on its silver bars: vstaredit), not lighter."""
    out = img.copy()
    lum = luminance(np.clip(img[..., :3], 0, 255))
    x0b, _, x1b, _ = ROW_BAND
    for y in np.flatnonzero(where.any(1)):
        line = where[y]
        skip = line.copy()
        if inside[0] <= y < inside[1]:
            off = lum[y] - np.median(lum[y, x0b:x1b])
            skip |= (-off if dark else off) > ROW_PRINT
        x = 0
        while x < W:
            if not line[x]:
                x += 1
                continue
            g0 = x
            while x < W and line[x]:
                x += 1
            a = _row_end(img[y], skip, g0 - 1, -1)
            b = _row_end(img[y], skip, x, 1)
            a = b if a is None else a
            b = a if b is None else b
            if a is None:
                continue
            t = ((np.arange(g0, x) - (g0 - 1)) / (x - g0 + 1))[:, None]
            out[y, g0:x, :3] = a * (1 - t) + b * t
    return out


def _row_end(row, skip, x, step):
    """The median of the first ROW_SAMPLE pixels from x on (step -1: leftwards) that skip does not hold, within
    ROW_REACH px; None if there are none."""
    got = []
    for i in range(ROW_REACH):
        xi = x + step * i
        if not 0 <= xi < W:
            break
        if not skip[xi]:
            got.append(row[xi, :3])
            if len(got) == ROW_SAMPLE:
                break
    return np.median(got, 0) if got else None


def compose_edits(card_id, scan, original, card, groups=None):
    """The VMAX print with the edits set in place (groups: what to set again, default what the edits change).
    -> RGBA float32"""
    groups = changed(original, card) if groups is None else tuple(groups)
    if not groups:
        return scan
    printed = printed_of(scan, original)
    taking = tuple(g for g in groups if g != "type")
    canvas = cleaned(card_id, scan, original, card, taking, printed).copy() if taking else scan.copy()
    if "type" in groups:
        draw_type(canvas, card["type"])
    if "name" in groups:
        draw_name(canvas, card, _logo_sprite(scan))
    if "moves" in groups:
        size, _, _ = printed.moves
        draw_moves(canvas, card, printed.moves_bottom, size, printed_lines=printed.lines, gaps=printed.GAPS)
    if "row" in groups:
        sides = tuple(s for s in ("weakness", "resistance") if _side_view(original.get(s)) != _side_view(card.get(s)))
        a, b = int(original.get("retreat") or 0), int(card.get("retreat") or 0)
        draw_row(canvas, card, sides, (min(a, b), b))
    canvas[..., 3] = scan[..., 3]
    return canvas


def compose_card(card_id, card, original=None):
    """(RGBA float, info): the VMAX scan with the edits to its name, HP, type icon, abilities, attacks and weakness row
    set in place."""
    scan = tcg.scan(card_id)
    original = original or read_card(card_id)
    return compose_edits(card_id, scan, original, card), {"card": card}
