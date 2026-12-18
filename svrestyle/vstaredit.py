"""A Sword & Shield Pokemon VSTAR kept as printed and edited in place (the editor's "vstar" layout): its name and HP,
type (its name-bar icon), the attacks and Abilities over the art, its VSTAR Power (an Ability or an attack in the
VSTAR Power panel), weakness, resistance and retreat, in the Sword & Shield look, the way vmaxedit.py edits a VMAX.
Only what an edit changes is taken off and set again; an unedited VSTAR is its scan. It stays a VSTAR: its VSTAR tab,
the V's portrait and "Evolves from ... V" strip, VSTAR logo, the VSTAR Power banner, VSTAR rule and footer are the
print's.

Every VSTAR prints on one template (the Holo Rare VSTAR of swsh9 to swsh12.5, SOURCES, their TCG Live scans; the
promos and the rainbow and gold Secret Rares alike). Measured on SOURCES:
- Name: Gill Sans Bold 50 px at 0.888 width, pen at x 139 on baseline 78.5 (F1 0.92 on 21 prints), the print's own
  ink (black; white on a Darkness band), no keyline. A name too long for the bar is set narrower to end by NAME_END
  (the logo after it: the longest prints', all ending there), below NAME_MIN_XSCALE smaller too; a regional or form
  prefix ("Hisuian", "Origin Forme", "Alolan") at PREFIX_RATIO the size, PREFIX_GAP before the name (9 prints).
- The VSTAR logo on row 32, its box LOGO_GAP px after the name's pen end (median of 50 prints; the letters' side
  bearings spread it +-2); found on a print by a match of its own pixels (logo, logo_at).
- HP: black figures and label on the frame's silver (hp_glyphs: the prints' own, lifted; the 1 and 9, which no VSTAR
  prints, are the V prints' (vedit.hp_glyphs): the same figures at the same size).
- Type icon: where a VMAX's is (to the half px on 20 prints), each type's the median of its VSTAR prints' icons.
- Weakness row: silver bars, black words; the icons where a VMAX's are (Hough on 80 prints), each its VSTAR prints'
  median; the values in the prints' own black glyphs (row_glyphs).
- Abilities and attacks: set as the V prints set them (vmaxedit's composers, vedit.GAPS). The VSTAR Power (the last
  Ability or the last attack, as "vstar_power" names its kind) is set in the VSTAR Power panel, the others over the
  art above it. The panel has two heights (BANNERS): its "VSTAR Power" banner on row 672 (a short panel: up to three
  lines of text) or 611 (a tall one: up to five); 44 prints short, 36 tall. The panel's background is fixed to the
  card (the banner clips it: the starburst lies where it lies on both), its block's name baseline HEAD px under the
  banner's words (80.5 on 32 prints, both heights), its text from GAPS' first; the blocks over the art stack up from
  UPPER_GAP px over the banner (32 prints: residual median 0, spread +-5).

Editing the VSTAR Power keeps the print's panel when the new text fits it (at the print's size, squeezed as tightly as
the prints squeeze a line to keep a panel short: PANEL_SQUEEZES); a short panel that cannot hold it grows to the tall
one (panel_template: the tall panel's top as the regular prints share it, the art above it covered, the blocks over
the art set again higher), where the panel's background is the regular one (can_grow: the dark starburst; the rainbow
and gold Secret Rares' panels are their own); otherwise the text is set smaller (vmaxedit.SHRINK). A tall panel keeps
its height when the text gets shorter (the art under it is not on the print).

Taking off (Printed): as vmaxedit does, each piece found by setting the original again and moving it onto the print:
the name's letters (by its ink) and the VSTAR logo, the HP's figures, the blocks over the art (vmaxedit.Printed
between TOP and the banner) and in the panel (its block at HEAD, the size and line breaks that fit the print best),
the weakness row's changed values and icons. LaMa rebuilds what is under the name, HP and blocks; the weakness row is
filled along its rows (vmaxedit.fill_rows). Cached per print and edit (cleaned).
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

from . import cache, compose, gxedit, inpaint, layers, lifted, tcg
from . import typeset as ts
from . import vedit
from . import vmaxedit as vm
from .imaging import dilate, fill_holes, hsv, load_rgba, luminance, put_sprite, save_rgba

W, H = 733, 1024
ASSET_VERSION = "1"       # lifted sprites, glyphs and the panel template: bump when what they hold changes
CLEAN_VERSION = 1         # cleaned prints: bump when what is taken off changes

# What the editor changes, by group (changed): the name bar (name, logo, HP), the type icon, the blocks over the art,
# the VSTAR Power panel's block, the weakness row.
GROUPS = ("name", "type", "moves", "power", "row")
TYPES = vm.TYPES
SUFFIX = " VSTAR"
LAYOUT = "vstar"          # the layout a VSTAR renders and exports as (gui.py, export.py)
POWER_KINDS = ("ability", "attack")

# The regular Holo Rare VSTAR prints of the main sets in the TCG Live extract (Mewtwo VSTAR's TCGdex calls Holo Rare
# VMAX), measured on and lifted from; the promos print the same frame.
SOURCES = (
    "swsh10-018", "swsh10-040", "swsh10-054", "swsh10-084", "swsh10-099", "swsh10-102", "swsh10-114", "swsh10.5-031",
    "swsh10.5-050", "swsh11-057", "swsh11-093", "swsh11-119", "swsh11-131", "swsh11-136", "swsh11-147", "swsh12-008",
    "swsh12-034", "swsh12-066", "swsh12-071", "swsh12-136", "swsh12-139", "swsh12.5-014", "swsh12.5-019",
    "swsh12.5-023", "swsh12.5-046", "swsh12.5-055", "swsh12.5-096", "swsh12.5-099", "swsh12.5-114", "swsh9-014",
    "swsh9-018", "swsh9-065", "swsh9-123",
)
PROMOS = (
    "swshp-SWSH195", "swshp-SWSH197", "swshp-SWSH214", "swshp-SWSH236", "swshp-SWSH249", "swshp-SWSH254",
    "swshp-SWSH256", "swshp-SWSH262", "swshp-SWSH265", "swshp-SWSH268", "swshp-SWSH291", "swshp-SWSH298",
    "swshp-SWSH307",
)

# What a VSTAR shares with a VMAX (one Sword & Shield template), named as vmaxedit names it: foil.build_vmax reads these
# of the module it is given.
TYPE_ICON, TYPE_ICON_R, TYPE_ICON_COVER = vm.TYPE_ICON, vm.TYPE_ICON_R, vm.TYPE_ICON_COVER
COST_X0, COST_PITCH, COST_R = vm.COST_X0, vm.COST_PITCH, vm.COST_R
ROW_ICONS, ROW_Y, ROW_R = vm.ROW_ICONS, vm.ROW_Y, vm.ROW_R
RETREAT_X0, RETREAT_PITCH, KEPT_MARGIN = vm.RETREAT_X0, vm.RETREAT_PITCH, vm.KEPT_MARGIN
ROW_TOP = vm.ROW_TOP
_side_view = vm._side_view
# Its holofoil (foil.build_vmax): a VSTAR's plate cuts out its blocks' words alone (its name lies on a matte band, its HP
# and weakness row are no holes) and its etch blacks out its badge alone (the name band's etch is solid, its HP's and
# row's black already); a grown panel takes the tall panel's plate and etch (foil_edit).
FOIL_CUT = ()
FOIL_CUTS = ("ability_name", "text")
FOIL_ETCH_BLACK = ("badge",)

# ---------------------------------------------------------------- inks
INK = np.array([30, 27, 30], np.float32)     # a name's black, the HP's, the weakness row's words
WHITE = vm.WHITE                              # a name's on a Darkness band
KEYLINE = vm.KEYLINE

# ---------------------------------------------------------------- name bar
NAME_FACE, NAME_SIZE, NAME_X, NAME_BASE, NAME_XSCALE = ts.BOLD, 50.0, 139.0, 78.5, 0.888
NAME_MIN_XSCALE = 0.68                 # a name squeezed past this is set smaller too (Hisuian Typhlosion: 47 px)
PREFIX_RATIO, PREFIX_XSCALE, PREFIX_GAP = 0.64, 0.72, 4.5
PREFIX_XSCALES = {"Origin Forme": 0.66}
NAME_END = 376.0                       # x a name ends by, its logo after it (the longest prints')
NAME_HP_ROOM = 140.0                   # ... and as far left of the HP's left edge
NAME_ZONE = (128, 30, 500, 96)         # the name and its logo (right of the VSTAR tab, above the strip)
NAME_SHIFT = vm.NAME_SHIFT
NAME_DARK, NAME_LIGHT = 100.0, 170.0   # a black name's pixels are darker than this, a white one's lighter
KEYLINE_SHARE = 0.25                   # a name keyed in white: its rim this much more white than the band past it
LOGO_REF = ("swsh9-123", (283, 32, 396, 93))     # a print and the box round its VSTAR logo
LOGO_Y = 32                            # the logo's box top on every print
LOGO_GAP = -4.0                        # px from the name's pen end to the logo's box
LOGO_SEARCH = (150, 24, 600, 44)       # where a print's logo box is looked for (x0, y0 of its box, x1, y1)
LOGO_SCORE = 0.6                       # (lifting it: the reference's grey patch matched this well)
LOGO_TOL = 40.0                        # a print's logo: its own pixels within this of the lifted one's (rms levels)
LOGO_GROW = 2
LOGO_LIGHT_BAND = 175.0                # lifting the logo's shape: bands lighter than this left out (its outline is white)
LOGO_BAND_DIFF = 45.0                  # ... a pixel this far off its print's band is the logo's
LOGO_VOTE = 0.7                        # ... on this share of the prints
HP_BOX = (500, 30, 641, 96)            # the HP and its label
HP_FIGURE_H = 30                       # px: shorter shapes there are the label's letters (14 px)
HP_GROW = 2

# ---------------------------------------------------------------- blocks
GAPS = vedit.GAPS                      # a block's spacing: as the V prints space it
BANNER_REF = ("swsh9-018", (290, 672, 450, 700))  # a print and the box round its banner's "VSTAR Power"
BANNERS = (672, 611)                   # that box's top on a short panel, a tall one
BANNER_SHORT, BANNER_TALL = BANNERS
BANNER_SEARCH = (250, 590, 500, 720)
BANNER_SCORE = 0.6
UPPER_GAP = 6.5                        # the blocks over the art: their stack's foot this far over the banner's box
UPPER_TOP = 330                        # ... their print looked for below this row
HEAD = 80.5                            # the panel's block: its name's baseline under the banner's box top
PANEL_LAST = 850.0                     # ... its last baseline no lower than this (a short panel: 3 lines, tall: 5)
PANEL_SHIFT = 8                        # px the print's panel block may lie off HEAD
PANEL_SQUEEZES = (0.3, 0.2)            # a line squeezed this much (word spaces' share) to keep a panel as it is
GROW_ROWS = (590, 720)                 # the rows a short panel grown to a tall one changes (its top, the old banner)
GROW_DIFF = 18.0                       # ... where the tall panel's template is this far off the short one's
PANEL_ROWS = (722, 872)                # rows of the panel's background read to tell a regular panel (can_grow)
PANEL_FITS = 28.0                      # ... the print's within this of the template's (median levels)

# ---------------------------------------------------------------- weakness row
ROW_BOXES = {"weakness": (140, 882, 216, 910), "resistance": (332, 882, 412, 910)}
ROW_LIGHT, ROW_DARK = 190.0, 50.0      # the silver bar, the black words: a value's coverage runs between them
ROW_INSIDE = (880, 908)                # the bars' rows (the print lies on them)
ROW_FALLBACK = vm.ROW_FALLBACK
ROW_FALLBACK_X = vm.ROW_FALLBACK_X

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
    return cache.path("assets", f"vstaredit-v{ASSET_VERSION}", name)


def _scan_rgb(card_id):
    return tcg.scan(card_id)[..., :3].astype(np.float32)


# ================================================================ card data
REMINDER = "(You can’t use more than 1 VSTAR Power in a game.)"
LIVE_POWER = re.compile(r"\[VSTAR Power\]\s*(\[Ability\])?\s*(.*)")
LIVE_V_MARK = re.compile(r'<sprite name="?(v|vmax|vstar)_atk"?[^>]*>', re.I)     # TCG Live's V mark in a text


def is_vstar(record):
    """A TCGdex record of a Pokemon VSTAR."""
    return record.get("category") == "Pokemon" and (record.get("stage") == "VSTAR"
                                                    or str(record.get("name") or "").endswith(SUFFIX))


def takes_name(name):
    return str(name).endswith(SUFFIX)


def base_name(name):
    name = str(name)
    return name[:-len(SUFFIX)] if name.endswith(SUFFIX) else name


def _live_row(card_id):
    """The card's row in TCG Live's card database (livedata.rows), or None."""
    from . import livedata
    try:
        live = tcg.tcglive_id(card_id)
    except Exception:                       # noqa: BLE001 - a card TCG Live does not map
        return None
    if not live:
        return None
    try:
        rows = livedata.rows(live.rsplit("_", 1)[0])
    except Exception:                       # noqa: BLE001 - no database there
        return None
    return next((r for r in rows if r.get("cardID") == live), None)


def _live_power(card_id, name):
    """(kind, name, text) of the VSTAR Power TCG Live's card database gives the card (its own row, else another
    printing of the same name's), or None. TCGdex lists a VSTAR Power attack among the attacks but leaves most VSTAR
    Power Abilities out (swsh9-014 Shaymin VSTAR's Star Bloom): the database names both ("[VSTAR Power][Ability]
    Star Bloom")."""
    from . import livedata
    rows = [_live_row(card_id)]
    if rows[0] is None:
        try:
            hits = tcg.search("name", name)
        except Exception:                   # noqa: BLE001 - offline: no other printing to ask
            hits = []
        rows = [_live_row(h["id"]) for h in hits[:12]]
    for row in rows:
        if not row:
            continue
        for i in range(1, 5):
            sfx = "" if i == 1 else f" {i}"
            m = LIVE_POWER.fullmatch((row.get(f"EN Attack Name{sfx}") or "").strip())
            if m:
                text = livedata.text(LIVE_V_MARK.sub(lambda v: v[1].upper(), row.get(f"EN Attack Text{sfx}") or ""))
                return ("ability" if m[1] else "attack"), m[2].strip(), text.replace("{VSTAR}", "VSTAR")
    return None


def _is_power(block):
    return "VSTAR Power" in str(block.get("effect") or "")


def _same(a, b):
    norm = lambda s: " ".join(str(s or "").replace("’", "'").split()).casefold()
    return norm(a) == norm(b)


def read_card(card_id):
    """A Pokemon VSTAR as printed, in the shape the editor and the export take: its name (without VSTAR; a regional or
    form prefix apart, as the bar sets it smaller) and HP, type, abilities and attacks, weakness, resistance and
    retreat are edited on its print. "vstar_power": the kind of block its VSTAR Power panel holds ("ability" or
    "attack"): the last of that kind is its VSTAR Power (TCG Live's card database says which, and gives the VSTAR
    Power Abilities TCGdex leaves out). It evolves from the V it names ("evolves_from"), a Stage 1 to the export. Its
    texts as the cards print them (curly apostrophes, "Pokémon"), as edit.apply sets them, so an unedited card reads
    unedited."""
    from . import edit
    c = copy.deepcopy(tcg.card(card_id))
    name = c.get("name", "")
    if not is_vstar(c):
        raise SystemExit(f"{card_id} is {name!r}: not a Pokemon VSTAR")
    if c["set"]["id"] in tcg.CLASSIC_SETS:
        raise SystemExit(f"{card_id} is {name!r}, a Classic Collection reprint: edit the card it reprints")
    types = c.get("types") or []
    if not types:
        raise SystemExit(f"{card_id}: TCGdex gives {name!r} no type")
    base = edit.printed(base_name(name))
    prefix = next((p for p in compose.PREFIXES if base.startswith(p + " ")), "")
    abilities = [dict(b) for b in c.get("abilities") or []]
    attacks = [dict(b) for b in c.get("attacks") or []]
    live = _live_power(card_id, name)
    if live:
        kind, power_name, power_text = live
        blocks = abilities if kind == "ability" else attacks
        hit = next((b for b in blocks if _same(b.get("name"), power_name)), None)
        if hit is not None:
            blocks.remove(hit)
            blocks.append(hit)                          # the VSTAR Power: the last of its kind
        elif kind == "ability":
            blocks.append({"type": "Ability", "name": power_name, "effect": power_text})
    else:                                               # no database: the block carrying the VSTAR Power reminder
        kind = next((k for k, blocks in (("attack", attacks), ("ability", abilities))
                     if any(_is_power(b) for b in blocks)), "attack" if attacks else "ability")
        blocks = abilities if kind == "ability" else attacks
        hit = next((b for b in blocks if _is_power(b)), None)
        if hit is not None:
            blocks.remove(hit)
            blocks.append(hit)
    for b in abilities + attacks:
        b["name"] = edit.printed(b.get("name"))
        b["effect"] = edit.printed(b.get("effect"))
    return {
        "id": card_id, "vstar_print": True, "type": types[0], "prefix": prefix, "name": base[len(prefix):].strip(),
        "hp": str(c.get("hp", "")), "stage": 1, "evolves_from": edit.printed(c.get("evolveFrom") or ""),
        "abilities": abilities, "attacks": attacks, "vstar_power": kind,
        "weakness": vm._side((c.get("weaknesses") or [None])[0]),
        "resistance": vm._side((c.get("resistances") or [None])[0]),
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "reg_mark": c.get("regulationMark") or "", "rarity_name": c.get("rarity") or "",
        "retype": True,                 # its type shows in its name-bar icon alone: any type can take its place
    }


def power_of(card):
    """(kind, index) of the card's VSTAR Power: the last block of the kind "vstar_power" names (the last of the other
    kind when it has none of that); None on a card with no blocks."""
    kind = card.get("vstar_power") if card.get("vstar_power") in POWER_KINDS else "attack"
    for k in (kind, "attack" if kind == "ability" else "ability"):
        blocks = card.get("abilities" if k == "ability" else "attacks") or []
        if blocks:
            return k, len(blocks) - 1
    return None


def upper(card):
    """The card with its VSTAR Power left out: the blocks set over the art, above the VSTAR Power panel."""
    out = {**card, "abilities": list(card.get("abilities") or []), "attacks": list(card.get("attacks") or [])}
    power = power_of(card)
    if power:
        out["abilities" if power[0] == "ability" else "attacks"].pop(power[1])
    return out


def panel(card):
    """The card with its VSTAR Power alone: the block set in the VSTAR Power panel."""
    out = {**card, "abilities": [], "attacks": []}
    power = power_of(card)
    if power:
        key = "abilities" if power[0] == "ability" else "attacks"
        out[key] = [card[key][power[1]]]
    return out


def _blocks_view(card):
    return gxedit._norm([[[gxedit._text(a.get("name")), gxedit._text(a.get("effect"))]
                          for a in card.get("abilities") or []],
                         [gxedit._attack_view(a) for a in card.get("attacks") or []]])


def changed(original, card):
    """Which of GROUPS the edits change (texts compared as edit.apply sets them): the blocks over the art ("moves")
    and the VSTAR Power ("power") apart."""
    out = [g for g in vm.changed(original, card) if g != "moves"]
    if _blocks_view(upper(original)) != _blocks_view(upper(card)):
        out.insert(len([g for g in out if g in ("name", "type")]), "moves")
    if _blocks_view(panel(original)) != _blocks_view(panel(card)):
        out.insert(len([g for g in out if g in ("name", "type", "moves")]), "power")
    return tuple(out)


def _name_changed(original, card):
    return any(" ".join(str(original.get(k) or "").split()) != " ".join(str(card.get(k) or "").split())
               for k in ("prefix", "name"))


def _hp_changed(original, card):
    return str(original.get("hp") or "").strip() != str(card.get("hp") or "").strip()


# ================================================================ lifted pieces (built once from the prints)
def _save(name, sprites):
    path = _asset(name)
    arrays, meta = {}, {}
    for k, (crop, alpha, cx, cy, origin) in sprites.items():
        arrays[f"{k}__rgb"], arrays[f"{k}__a"] = crop, alpha
        meta[k] = [float(cx), float(cy), list(origin)]
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")


_sprites = cache.Recent(16 << 20)


def _load(name):
    """The sprites _save wrote, or None: the file read once (until it changes), each answer its own copy."""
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


def _icon_places(kind):
    """{type: [(card id, cx, cy)]} of the VSTAR prints' icons of a kind ("name", "row")."""
    places = {}
    for card_id in SOURCES + PROMOS:
        c = tcg.card(card_id)
        if kind == "name":
            places.setdefault((c.get("types") or ["Colorless"])[0], []).append((card_id, *TYPE_ICON))
            continue
        for side in ("weakness", "resistance"):
            v = (c.get("weaknesses" if side == "weakness" else "resistances") or [None])[0]
            if v:
                places.setdefault(v["type"], []).append((card_id, ROW_ICONS[side], ROW_Y))
        for i in range(int(c.get("retreat") or 0)):
            places.setdefault("Colorless", []).append((card_id, RETREAT_X0 + RETREAT_PITCH * i, ROW_Y))
    return places


@_locked
def icons():
    """{"name" | "row": {type: sprite}}: the name bar's type icon and the weakness row's icons as the VSTAR prints set
    them, each the median of up to 40 of its prints' icons aligned on one another (a cost icon is vmaxedit's: the
    same Sword & Shield icon in its white ring, over the art or the panel alike)."""
    out = {}
    for kind in ("name", "row"):
        got = _load(f"icons-{kind}.npz")
        if got is None:
            r_alpha = TYPE_ICON_COVER if kind == "name" else ROW_R
            inner = TYPE_ICON_R - 6 if kind == "name" else ROW_R - 3
            half = int(np.ceil(r_alpha)) + 3
            got = {}
            for t, places in _icon_places(kind).items():
                crops = [gxedit._crop4(_scan_rgb(cid), cx, cy, half) for cid, cx, cy in places[:40]]
                if len(crops) >= 2:
                    got[t] = gxedit._disc_sprite4(gxedit._aligned_median(crops, inner * 4), r_alpha)
            _save(f"icons-{kind}.npz", got)
        out[kind] = got
    return out


def icon(type_name, kind="cost"):
    """The sprite of a type's icon of a kind ("cost", "row", "name"; gxedit.EMPTY: an attack costing nothing): the
    VSTAR prints' own name and row icons, vmaxedit's for the rest (a cost; a type no VSTAR prints there)."""
    if kind in ("name", "row"):
        own = icons()[kind]
        if type_name in own:
            return own[type_name]
    return vm.icon(type_name, kind)


def put_icon(canvas, type_name, cx, cy, kind="cost"):
    with layers.kind("row_icon" if kind == "row" else "icon"):
        put_sprite(canvas, icon(type_name, kind), cx, cy)


def draw_type(canvas, type_name):
    with layers.kind("icon"):
        put_sprite(canvas, icon(type_name, "name"), *TYPE_ICON)


BADGE_PAD = 6                          # px round vmaxedit's badge crop the VSTAR badge is lifted with
BADGE_RIM = 6                          # px of silver rim round the badge's red


@_locked
def badge():
    """(sprite, x, dy) of the VSTAR prints' Ability badge (a red pill in a silver rim, unlike a VMAX's), as
    vmaxedit._draw_block takes it: the median of the VSTAR Power Abilities' badges (each where its panel's block is
    found), aligned on one another; its shape the red and the light rim round it."""
    got = _load("badge.npz")
    if got is None:
        crops = []
        for card_id in SOURCES + PROMOS:
            original = read_card(card_id)
            if (power_of(original) or ("",))[0] != "ability":
                continue
            p = Printed(tcg.scan(card_id), original)
            y = int(round(p.panel.head + vm.BADGE_DY)) - BADGE_PAD
            x = vm.BADGE_X0 - BADGE_PAD
            crop = _scan_rgb(card_id)[y:y + vm.BADGE_H + 2 * BADGE_PAD, x:x + vm.BADGE_W + 2 * BADGE_PAD]
            if crop.shape[:2] == (vm.BADGE_H + 2 * BADGE_PAD, vm.BADGE_W + 2 * BADGE_PAD):
                crops.append(crop)
        if len(crops) < 3:
            raise SystemExit("too few VSTAR Ability prints to lift the badge from")
        ref = luminance(np.median(np.stack(crops), 0)).astype(np.float64)
        aligned = []
        for c in crops:
            (dx, dy), _ = cv2.phaseCorrelate(ref, luminance(c).astype(np.float64))
            aligned.append(cv2.warpAffine(c, np.float32([[1, 0, dx], [0, 1, dy]]), (c.shape[1], c.shape[0]),
                                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                          borderMode=cv2.BORDER_REPLICATE))
        med = np.median(np.stack(aligned), 0).astype(np.float32)
        hue, sat, val = hsv(med)
        red = gxedit._main_parts(((hue < 20) | (hue > 330)) & (sat > 0.45) & (val > 0.25), 0.5)
        pill = fill_holes((dilate(red, BADGE_RIM) & (red | (luminance(med) > 140))) | red)
        alpha = cv2.GaussianBlur(pill.astype(np.float32), (0, 0), 0.6)
        got = {"badge": (med, alpha, 0.0, 0.0, (0, 0))}
        _save("badge.npz", got)
    return got["badge"], vm.BADGE_X0 - BADGE_PAD, vm.BADGE_DY - BADGE_PAD


# ---------------------------------------------------------------- the VSTAR logo
@_locked
def logo():
    """(RGB patch, bool: the logo's pixels, bool: those of them every print shows alike): the VSTAR logo as the prints
    show it, the median of the prints' logos (each found by matching LOGO_REF's grey patch). Its shape: the pixels
    unlike the band round the logo on LOGO_VOTE of the prints whose band is not light (the white outline and the V's
    pale inside stand out of every other band), its holes filled; its own pixels: where every print agrees (the V's
    holo inside is not among them)."""
    path = _asset("logo.npz")
    if not path.exists():
        ref_id, (x0, y0, x1, y1) = LOGO_REF
        patch = _scan_rgb(ref_id).mean(-1)[y0:y1, x0:x1].astype(np.float32)
        sx0, sy0, sx1, sy1 = 150, 16, 600, 104
        crops = []
        for card_id in SOURCES + PROMOS:
            rgb = _scan_rgb(card_id)
            res = cv2.matchTemplate(rgb.mean(-1)[sy0:sy1, sx0:sx1].astype(np.float32), patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(res)
            if score >= LOGO_SCORE:
                crops.append(rgb[sy0 + y:sy0 + y + y1 - y0, sx0 + x:sx0 + x + x1 - x0])
        if len(crops) < 5:
            raise SystemExit("too few VSTAR prints to lift the VSTAR logo from")
        med, alpha = gxedit._shared(crops, 24.0)
        own = alpha > 0.5
        near = dilate(own, 7)
        votes, n = np.zeros(own.shape, np.float32), 0
        for c in crops:
            band = np.median(c[~near], 0)
            if float(luminance(band[None, None])[0, 0]) > LOGO_LIGHT_BAND:
                continue
            votes += np.abs(c - band).max(-1) > LOGO_BAND_DIFF
            n += 1
        shape = cv2.morphologyEx((votes > LOGO_VOTE * max(n, 1)).astype(np.uint8), cv2.MORPH_CLOSE,
                                 np.ones((3, 3), np.uint8)) > 0
        shape = fill_holes(gxedit._main_parts(shape, 0.3))
        np.savez_compressed(path, patch=med, shape=shape, own=own & shape)
    with np.load(path) as data:
        return data["patch"], data["shape"]


def _logo_core():
    """bool: the logo's pixels that are its own on every print, short of its rim (which mixes with what is round
    it)."""
    logo()
    with np.load(_asset("logo.npz")) as data:
        own = data["own"]
    return cv2.erode(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def logo_at(rgb):
    """(x, y) of the logo's box on the print (its own pixels within LOGO_TOL of the lifted logo's), or None."""
    patch, shape = logo()
    core = _logo_core()
    sx0, sy0, sx1, sy1 = LOGO_SEARCH
    h, w = shape.shape
    zone = np.ascontiguousarray(np.clip(rgb[sy0:sy1 + h, sx0:sx1 + w], 0, 255), np.float32)
    mask = np.ascontiguousarray(np.repeat(core[..., None], 3, -1), np.float32)
    res = cv2.matchTemplate(zone, np.ascontiguousarray(patch, np.float32), cv2.TM_SQDIFF, mask=mask)
    res = np.where(np.isfinite(res), res, np.inf)
    low, _, (x, y), _ = cv2.minMaxLoc(res)
    rms = float(np.sqrt(max(low, 0.0) / max(1.0, 3.0 * core.sum())))
    return (sx0 + x, sy0 + y) if rms <= LOGO_TOL else None


def logo_shape(scan, at=None):
    """bool HxW: the name bar's VSTAR logo on the print (none found: all False)."""
    _, shape = logo()
    out = np.zeros(scan.shape[:2], bool)
    at = at or logo_at(scan[..., :3])
    if at:
        h, w = shape.shape
        out[at[1]:at[1] + h, at[0]:at[0] + w] = shape
    return out


def _logo_sprite(scan, at=None):
    """(the print's own VSTAR logo as a sprite, its reference point its box's left edge on row 0; its width), or
    None."""
    at = at or logo_at(scan[..., :3])
    if not at:
        return None
    _, shape = logo()
    h, w = shape.shape
    x, y = at
    rgb = scan[y:y + h, x:x + w, :3].astype(np.float32).copy()
    alpha = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 0.6)
    cols = np.flatnonzero(shape.any(0))
    return (rgb, alpha, float(x), 0.0, (int(x), int(y))), float(cols[-1] + 1)


# ---------------------------------------------------------------- HP
def _hp_cover_print(rgb):
    """HxW coverage of the HP's black figures and label (keyed by the light frame round them)."""
    return gxedit.keyed_cover(rgb, HP_BOX, ink_max=110, white_min=150, white_sat=0.45)


def _hp_samples(rgb, hp):
    cov = _hp_cover_print(rgb)
    figures = [f for f in lifted.shapes(cov, min_h=HP_FIGURE_H) if f[2] >= 10]
    if len(figures) != len(hp):
        return []
    letters = [f for f in lifted.shapes(cov, 8, HP_FIGURE_H - 8) if f[0] + f[2] < figures[0][0] and f[1] > 62][-2:]
    seq = (lifted.LABEL, *hp)
    out = [(seq, j + 1, lifted.cut(cov, f[4], *f[:4])) for j, f in enumerate(figures)]
    if len(letters) == 2:
        x0, y0 = min(f[0] for f in letters), min(f[1] for f in letters)
        x1, y1 = max(f[0] + f[2] for f in letters), max(f[1] + f[3] for f in letters)
        out.append((seq, 0, lifted.cut(cov, letters[0][4] | letters[1][4], x0, y0, x1 - x0, y1 - y0)))
    return out


@_locked
def hp_glyphs():
    """The VSTAR prints' own HP figures and label (lifted.Glyphs, right-aligned as printed), lifted off every print
    of SOURCES and PROMOS; a figure none prints (the 1, the 9) is the V prints' (vedit.hp_glyphs: the same figures at
    the same size, 43 px tall), placed by the figures both have."""
    shapes_file, model_file = _asset("hp.npz"), _asset("hp.json")
    if not model_file.exists():
        samples = []
        for card_id in SOURCES + PROMOS:
            samples += _hp_samples(_scan_rgb(card_id), str(tcg.card(card_id).get("hp") or ""))
        own = lifted.fit(lifted.average(samples))
        v = vedit.hp_glyphs()
        both = [c for c in own.shapes if c in v.shapes and c != lifted.LABEL]
        dx = float(np.median([own.x[c] - v.x[c] for c in both])) if both else 0.0
        dy = float(np.median([own.y[c] - v.y[c] for c in both])) if both else 0.0
        shapes, x, y, adv = dict(own.shapes), dict(own.x), dict(own.y), dict(own.advance)
        for c in v.shapes:
            if c not in shapes:
                shapes[c], x[c], y[c], adv[c] = v.shapes[c], v.x[c] + dx, v.y[c] + dy, v.advance.get(c, 0.0)
        gxedit._save_glyphs(lifted.Glyphs(shapes=shapes, x=x, y=y, advance=adv, kern=dict(own.kern)),
                            shapes_file, model_file)
    return gxedit._load_glyphs(shapes_file, model_file)


def hp_cover(hp):
    """The HP and its label as the VSTAR prints set them (their own lifted figures); a figure neither they nor the V
    prints have in vmaxedit.HP_FALLBACK."""
    hp = str(hp)
    glyphs = hp_glyphs()
    seq = lifted.sequence("hp", hp)
    if hp and all(c in glyphs.shapes for c in seq):
        return lifted.render([(glyphs.shapes[ch], x, y) for ch, x, y in lifted.place(glyphs, seq)])
    return ts.coverage([dict(text=hp, **vm.HP_FALLBACK)])


def hp_left(hp):
    cols = np.flatnonzero(hp_cover(hp).max(0) > 0.1)
    return float(cols[0]) if len(cols) else 516.0


def draw_hp(canvas, hp):
    with layers.kind("hp"):
        ts.stamp(canvas, hp_cover(hp), INK)


# ---------------------------------------------------------------- name
def name_end(hp):
    return min(NAME_END, hp_left(hp) - NAME_HP_ROOM)


def name_items(card, end=NAME_END):
    """typeset items of the name (a prefix smaller) ending by x end; -> (items, pen end)."""
    prefix, name = compose.name_parts(card)
    small = NAME_SIZE * PREFIX_RATIO
    gap = PREFIX_GAP if prefix else 0.0
    pre_xs = PREFIX_XSCALES.get(prefix, PREFIX_XSCALE)
    pre_w = ts.text_width(prefix, NAME_FACE, small, pre_xs) if prefix else 0.0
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
    items = [dict(text=prefix, face=NAME_FACE, size=small, x=NAME_X, base=NAME_BASE, xscale=pre_xs),
             dict(text=name, face=NAME_FACE, size=size, x=x_big, base=NAME_BASE, xscale=xscale)]
    return items, x_big + ts.text_width(name, NAME_FACE, size, xscale)


def draw_name(canvas, card, logo_sprite, ink, keyline=False):
    """The name in ink (keyline: in a white keyline, as a Secret Rare's) and the VSTAR logo after it (logo_sprite:
    (sprite, its width) as the print has it)."""
    items, end = name_items(card, name_end(card["hp"]))
    with layers.kind("name"):
        ts.stamp(canvas, ts.coverage(items), ink, KEYLINE if keyline else None)
    if logo_sprite:
        sprite, _ = logo_sprite
        with layers.kind("logo"):
            put_sprite(canvas, sprite, end + LOGO_GAP, 0)      # (the sprite keeps the print's row)


# ---------------------------------------------------------------- the VSTAR Power panel
def _panel_lines(b, size, squeeze=None):
    text, _ = gxedit._effect(b)
    return gxedit.paragraph(text, size, squeeze=squeeze) if text else []


def _last_base(head, lines, size):
    """The baseline of a block's last line (its name's when it has no text)."""
    if not lines:
        return head
    return head + GAPS[0] * size / vm.BODY_SIZE + sum(p for _, _, p in lines[1:])


def draw_power(canvas, card, head, size, squeeze=None):
    """The card's VSTAR Power (panel()) as a block whose name's baseline is head; -> its layers' kinds drawn."""
    sub = panel(card)
    blocks = [("ability", a) for a in sub["abilities"]] + [("attack", a) for a in sub["attacks"]]
    for kind, b in blocks:
        _, types = gxedit._effect(b)
        vm._draw_block(canvas, sub, kind, b, _panel_lines(b, size, squeeze), types, head, size, vm._name_column(sub),
                       first=GAPS[0], badge_sprite=badge())


@_locked
def panel_template():
    """(RGB GROW_ROWS high, alpha): the top of a tall VSTAR Power panel (its banner and the background under it, as
    far down as a short panel's banner reaches) as the regular prints share it, where it is unlike a short panel's
    (alpha: the rows of art it covers, the short banner it hides). Each tall print's own with its block's print left
    out, their median; holes the print covers on every one filled from round them."""
    path = _asset("panel.npz")
    if not path.exists():
        y0, y1 = GROW_ROWS
        tall, short = [], []
        for card_id in SOURCES + PROMOS:
            scan = tcg.scan(card_id)
            p = Printed(scan, read_card(card_id))
            if p.banner is None:
                continue
            rgb = scan[y0:y1, :, :3].astype(np.float32).copy()
            off = dilate(p.panel.moves_off() | p.upper.moves_off(), 4)[y0:y1]
            rgb[off] = np.nan
            (tall if p.banner == BANNER_TALL else short).append(rgb)
        if len(tall) < 3 or len(short) < 3:
            raise SystemExit("too few VSTAR prints to lift the VSTAR Power panel from")
        t = np.nanmedian(np.stack(tall), 0)
        s = np.nanmedian(np.stack(short), 0)
        spread_t = np.nanmedian(np.abs(np.stack(tall) - t).max(-1), 0)
        holes = ~np.isfinite(t).all(-1)
        filled = cv2.inpaint(np.clip(np.nan_to_num(t), 0, 255).astype(np.uint8), holes.astype(np.uint8), 5,
                             cv2.INPAINT_TELEA).astype(np.float32)
        t = np.where(holes[..., None], filled, t)
        s = np.nan_to_num(s)
        rows = np.arange(y0, y1)[:, None]
        own = np.nan_to_num(spread_t, nan=255.0) < GROW_DIFF          # every tall print alike: the panel, the frame
        unlike = np.abs(t - s).max(-1) > GROW_DIFF                     # ... not as the short prints have it
        shape = (own & (rows < BANNER_SHORT)) | (unlike & (rows >= BANNER_SHORT - 12))
        shape = cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
        shape = gxedit._main_parts(fill_holes(shape), 0.3)
        np.savez_compressed(path, rgb=t.astype(np.float32), shape=shape)
    with np.load(path) as data:
        return data["rgb"], cv2.GaussianBlur(data["shape"].astype(np.float32), (0, 0), 0.8)


def grow_panel(canvas):
    """A short panel made tall (panel_template laid over its top)."""
    rgb, alpha = panel_template()
    y0, y1 = GROW_ROWS
    a = alpha[..., None]
    canvas[y0:y1, :, :3] = canvas[y0:y1, :, :3] * (1 - a) + rgb * a


@_locked
def panel_background():
    """(RGB, bool: known) of the regular panel's background in PANEL_ROWS: the short prints' median, their blocks'
    print left out (can_grow reads a print against it)."""
    path = _asset("panel-bg.npz")
    if not path.exists():
        y0, y1 = PANEL_ROWS
        got = []
        for card_id in SOURCES:
            scan = tcg.scan(card_id)
            p = Printed(scan, read_card(card_id))
            rgb = scan[y0:y1, :, :3].astype(np.float32).copy()
            rgb[dilate(p.panel.moves_off(), 4)[y0:y1]] = np.nan
            got.append(rgb)
        med = np.nanmedian(np.stack(got), 0)
        known = np.isfinite(med).all(-1)
        np.savez_compressed(path, rgb=np.nan_to_num(med).astype(np.float32), known=known)
    with np.load(path) as data:
        return data["rgb"], data["known"]


@_locked
def foil_panel_template():
    """(plate, etch: card space, GROW_ROWS high) of a tall VSTAR Power panel's top on the regular prints' holofoil
    (TCG Live's SunPillar plates and their etches), the median of the tall prints' with their blocks' print left out;
    None when there are none to read (no TCG Live extract)."""
    from . import foil
    path = _asset("panel-foil.npz")
    if not path.exists():
        y0, y1 = GROW_ROWS
        plates, etches = [], []
        for card_id in SOURCES:
            scan = tcg.scan(card_id)
            p = Printed(scan, read_card(card_id))
            if p.banner != BANNER_TALL:
                continue
            record = foil.printings(card_id)["base"]
            if not foil.is_foil(record) or not record.get("_e"):
                continue
            etch = foil.texture(record, record.get("_e"))
            if etch is None:
                continue
            off = dilate(p.panel.moves_off() | p.upper.moves_off(), 4)[y0:y1]
            plate = foil.plate(record).astype(np.float32)[y0:y1].copy()
            e = cv2.resize(foil._planes(etch)[..., 0].astype(np.float32), (foil.TEX, foil.TEX))
            e = e[y0:y1, tcg.BLEED_X:tcg.BLEED_X + W].copy()
            plate[off], e[off] = np.nan, np.nan
            plates.append(plate)
            etches.append(e)
        if len(plates) < 3:
            return None
        out = {}
        for name, stack in (("plate", plates), ("etch", etches)):
            med = np.nanmedian(np.stack(stack), 0)
            holes = ~np.isfinite(med)
            filled = cv2.inpaint(np.clip(np.nan_to_num(med), 0, 255).astype(np.uint8), holes.astype(np.uint8), 5,
                                 cv2.INPAINT_TELEA).astype(np.float32)
            out[name] = np.where(holes, filled, med).astype(np.float32)
        np.savez_compressed(path, **out)
    with np.load(path) as data:
        return data["plate"], data["etch"]


def foil_edit(plate, etch, scan, original, card, printed):
    """foil.build_vmax's hook: a short panel grown tall (plan) takes the tall panel's plate and etch
    (foil_panel_template) where the print takes its RGB (panel_template). -> (plate, etch, card-space bool mask now
    as the edit wants it)."""
    from . import foil
    held = np.zeros((H, W), bool)
    how = plan(printed, original, card, changed(original, card))
    got = foil_panel_template() if how["grow"] else None
    if got is None:
        return plate, etch, held
    tpl_plate, tpl_etch = got
    _, alpha = panel_template()
    y0, y1 = GROW_ROWS
    plate = plate.copy()
    plate[y0:y1] = plate[y0:y1] * (1 - alpha) + tpl_plate * alpha
    held[y0:y1] = alpha > 0.5
    if etch is not None:
        view = foil._planes(etch)
        n = view.shape[0]
        whole = np.zeros((H, W), np.float32)
        whole[y0:y1] = alpha
        a = np.clip(foil._etch_space(whole, n), 0, 1)
        sheet = np.zeros((H, W), np.float32)
        sheet[y0:y1] = tpl_etch
        t = foil._etch_space(sheet, n)
        etch = etch.copy()
        view = foil._planes(etch)
        colours = min(3, view.shape[2])
        e = view[..., 0].astype(np.float32) * (1 - a) + t * a
        view[..., :colours] = np.round(np.clip(e, 0, 255))[..., None].astype(view.dtype)
    return plate, etch, held


# ---------------------------------------------------------------- weakness row
def _row_cover_print(rgb, box):
    """HxW coverage of the black print on the row's silver bar in box."""
    x0, y0, x1, y1 = box
    out = np.zeros(rgb.shape[:2], np.float32)
    out[y0:y1, x0:x1] = np.clip((ROW_LIGHT - luminance(rgb[y0:y1, x0:x1])) / (ROW_LIGHT - ROW_DARK), 0, 1)
    return out


def _row_samples(rgb, value, box):
    cov = _row_cover_print(rgb, box)
    x0, _, x1, _ = box
    found = [s for s in lifted.shapes(cov, 2, 30, min_px=8) if s[0] > x0 and s[0] + s[2] < x1]
    if len(found) != len(value):
        return []
    return [(tuple(value), j, lifted.cut(cov, s[4], *s[:4])) for j, s in enumerate(found)]


@_locked
def row_glyphs(kind):
    """The VSTAR prints' own black glyphs of a weakness-row value (lifted.Glyphs), or None."""
    shapes_file, model_file = _asset(f"row-{kind}.npz"), _asset(f"row-{kind}.json")
    if not model_file.exists():
        samples = []
        for card_id in SOURCES + PROMOS:
            c = tcg.as_printed(card_id)
            side = (c.get("weaknesses" if kind == "weakness" else "resistances") or [{}])[0]
            value = vm._value(side.get("value"))
            if value:
                samples += _row_samples(_scan_rgb(card_id), value, ROW_BOXES[kind])
        if not samples:
            return None
        gxedit._save_glyphs(lifted.fit(lifted.average(samples)), shapes_file, model_file)
    return gxedit._load_glyphs(shapes_file, model_file)


def row_value(kind, value):
    """Coverage of a weakness-row value as the VSTAR prints set it: their own glyphs, else Gill Sans Bold."""
    value = vm._value(value)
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
        ts.stamp(canvas, cov, INK)


# ================================================================ finding what is printed
def find_banner(rgb):
    """The top of the box round the "VSTAR Power" banner's words (one of BANNERS), or None."""
    ref_id, (x0, y0, x1, y1) = BANNER_REF
    patch = _banner_patch()
    sx0, sy0, sx1, sy1 = BANNER_SEARCH
    res = cv2.matchTemplate(rgb.mean(-1)[sy0:sy1, sx0:sx1].astype(np.float32), patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (_, y) = cv2.minMaxLoc(res)
    if score < BANNER_SCORE:
        return None
    return min(BANNERS, key=lambda b: abs(b - (sy0 + y)))


@functools.lru_cache(maxsize=1)
def _banner_patch():
    ref_id, (x0, y0, x1, y1) = BANNER_REF
    return np.ascontiguousarray(_scan_rgb(ref_id).mean(-1)[y0:y1, x0:x1], np.float32)


class _Upper(vm.Printed):
    """vmaxedit.Printed on the blocks over the art: stacked up from over the banner (BOTTOM), as the V prints space
    them, found between UPPER_TOP and the banner."""
    GAPS = GAPS

    def __init__(self, scan, original, banner):
        super().__init__(scan, original)
        self.BOTTOM = banner - UPPER_GAP
        self.TOP, self.END = UPPER_TOP, banner - 4

    pick_break = staticmethod(vedit.Printed.pick_break)


class _Panel(vm.Printed):
    """vmaxedit.Printed on the VSTAR Power panel's one block: set HEAD under the banner (not stacked from a foot),
    found at the body size, line breaks and shift (PANEL_SHIFT) that land it best on the print's letters."""
    GAPS = GAPS

    def __init__(self, scan, original, banner):
        super().__init__(scan, original)
        self.banner = banner
        self.TOP, self.END = banner + 34, ROW_TOP

    @functools.cached_property
    def fit(self):
        """(body size, squeeze, [(kind, block, layers, dy)], letters, score)."""
        letters = gxedit.keyed(self.rgb, (30, self.TOP, 705, self.END))
        ink = gxedit.keyed_ink(self.rgb, (30, self.TOP, 705, self.END))
        sub = self.original
        blocks = [("ability", a) for a in sub.get("abilities") or []] + [("attack", a) for a in sub.get("attacks")
                                                                         or []]
        if not blocks:
            return vm.BODY_SIZE, None, [], letters, 0.0
        kind, b = blocks[0]
        text, types = gxedit._effect(b)
        col = vm._name_column(sub)
        head = self.banner + HEAD

        def tried(size, squeeze):
            lines = gxedit.paragraph(text, size, squeeze=squeeze) if text else []
            drawn, _ = gxedit._drawn(vm._draw_block, sub, kind, b, lines, types, head, size, col, first=GAPS[0])
            cover = gxedit._cover(drawn, ("text", "ability_name")) > 0.5
            dy, share = gxedit._best_dy(ink, cover, PANEL_SHIFT)
            return share, drawn, dy

        best = None
        for size in vm.SIZES:                    # the size, at the composers' breaks
            share, drawn, dy = tried(size, None)
            if best is None or share > best[0] + 0.01:
                best = (share, size, None, drawn, dy)
        _, size, _, _, _ = best
        seen = {gxedit.paragraph_key(text, size, gxedit.SQUEEZE)} if text else set()
        for squeeze in sorted(gxedit.AS_PRINTED, reverse=True) if text else ():    # ... then the print's breaks
            key = gxedit.paragraph_key(text, size, squeeze)
            if key in seen:
                continue
            seen.add(key)
            share, drawn, dy = tried(size, squeeze)
            if share > best[0] + gxedit.BREAK_CLEAR / 2:
                best = (share, size, squeeze, drawn, dy)
        share, size, squeeze, drawn, dy = best
        return size, squeeze, [(kind, b, drawn, dy)], letters, share

    @functools.cached_property
    def moves(self):
        size, _, moved, letters, _ = self.fit
        return size, moved, letters

    @functools.cached_property
    def lines(self):
        size, squeeze, moved, _, _ = self.fit
        if squeeze is None or not moved:
            return {}
        return {moved[0][1]["effect"]: squeeze}

    @property
    def head(self):
        """Where the print sets its block's name's baseline."""
        _, _, moved, _, _ = self.fit
        return self.banner + HEAD + (moved[0][3] if moved else 0)


_printed = cache.Recent(2)                # printed_of's last two (counted, not weighed)


def printed_of(scan, original):
    """Printed(scan, original), the last two kept (as vmaxedit.printed_of)."""
    key = cache.digest(scan, json.dumps(original, sort_keys=True, ensure_ascii=False, default=repr))
    held = _printed.get(key)
    if held is None:
        held = Printed(scan.copy(), copy.deepcopy(original))
        _printed.put(key, held, 1)
    return held


class Printed:
    """Where the print sets the original's groups: the VSTAR Power banner (its panel's height), the blocks over the
    art (upper) and in the panel (panel), the name bar, the weakness row."""

    def __init__(self, scan, original):
        self.scan, self.original = scan, original
        self.rgb = scan[..., :3]

    @functools.cached_property
    def banner(self):
        return find_banner(self.rgb)

    @property
    def _banner(self):
        return self.banner if self.banner is not None else BANNER_SHORT

    @functools.cached_property
    def upper(self):
        return _Upper(self.scan, upper(self.original), self._banner)

    @functools.cached_property
    def panel(self):
        return _Panel(self.scan, panel(self.original), self._banner)

    @property
    def moves(self):
        """(body size, [(kind, block, layers, dy)], letters): the blocks over the art and the panel's, as vmaxedit.
        Printed.moves gives them (foil.vmax_own_icons, foil._vmax_badge_box read them)."""
        size, moved, letters = self.upper.moves
        _, more, panel_letters = self.panel.moves
        return size, list(moved) + list(more), letters | panel_letters

    @functools.cached_property
    def can_grow(self):
        """Whether the print's panel is the regular one (its background as the regular prints share it), which a
        short panel grows from: not a Secret Rare's own rainbow or gold."""
        if self.banner != BANNER_SHORT:
            return False
        rgb, known = panel_background()
        y0, y1 = PANEL_ROWS
        mine = self.rgb[y0:y1].astype(np.float32)
        use = known & ~dilate(self.panel.moves_off(), 4)[y0:y1]
        use[:, :40] = use[:, 690:] = False
        if use.sum() < 1000:
            return False
        return float(np.median(np.abs(mine - rgb).max(-1)[use])) <= PANEL_FITS

    @functools.cached_property
    def logo_at(self):
        return logo_at(self.rgb)

    def logo_mask(self):
        return logo_shape(self.scan, self.logo_at)

    @functools.cached_property
    def name_light(self):
        """Whether the name is white (on a Darkness band), not black."""
        items, _ = name_items(self.original, name_end(self.original["hp"]))
        cover = ts.coverage(items) > 0.5
        lum = luminance(self.rgb)
        dark = (lum < NAME_DARK) & cover
        light = (lum > NAME_LIGHT) & cover
        return int(light.sum()) > int(dark.sum())

    @functools.cached_property
    def name(self):
        """bool HxW: the name's letters (by their ink, the shapes where the composers' name lies, left of the
        logo)."""
        items, _ = name_items(self.original, name_end(self.original["hp"]))
        cover = ts.coverage(items) > 0.3
        x0, y0, x1, y1 = NAME_ZONE
        logo_cols = np.flatnonzero(self.logo_mask().any(0))
        right = int(logo_cols[0]) + 3 if len(logo_cols) else x1
        lum = luminance(self.rgb)
        ink = (lum > NAME_LIGHT) if self.name_light else (lum < NAME_DARK)
        zone = np.zeros((H, W), bool)
        zone[y0:y1, x0:right] = True
        letters = ink & zone
        dy, _ = gxedit._best_dy(letters, cover, NAME_SHIFT)
        near = dilate(np.roll(cover, dy, 0), vm.NEAR)
        n, labels = cv2.connectedComponents(letters.astype(np.uint8))
        hit = np.unique(labels[letters & near])
        return np.isin(labels, hit[hit > 0]) & near

    @functools.cached_property
    def name_keyline(self):
        """Whether the name is keyed in white: every Secret Rare's (over its gold or rainbow; on a pale rainbow the
        rim hardly stands out of it) and a print's whose letters' rim is KEYLINE_SHARE more white than the band a few
        px further out (two promos: SWSH262, SWSH291); a regular band's name has none (on a light band its rim is as
        white as the band round it)."""
        if self.original.get("rarity_name") == "Secret Rare":
            return True
        letters = self.name
        if letters.sum() < 30:
            return False
        _, sat, _ = hsv(self.rgb)
        white = (luminance(self.rgb) > 215) & (sat < 0.25)
        rim = dilate(letters, 2) & ~letters
        out = dilate(letters, 7) & ~dilate(letters, 5)
        return float(white[rim].mean() - white[out].mean()) > KEYLINE_SHARE

    @functools.cached_property
    def name_ink(self):
        """The name's colour on the print: its letters' cores."""
        core = cv2.erode(self.name.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if core.sum() < 30:
            return WHITE if self.name_light else INK
        return np.median(self.rgb[core].astype(np.float32), 0)

    def hp(self):
        """bool HxW: the HP's black figures and label."""
        return dilate(_hp_cover_print(self.rgb) > 0.05, HP_GROW)

    def row_off(self, sides, retreat):
        """bool HxW: the row's print an edit takes off: the sides that change, the Retreat circles dropped."""
        canvas = np.zeros((H, W, 4), np.float32)
        with layers.recording() as drawn, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            draw_row(canvas, self.original, sides, retreat)
        icon_drawn = drawn.get("row_icon", np.zeros((H, W))) > 0.05
        icons_ = dilate(icon_drawn, vm.ICON_GROW)
        marks = (drawn.get("row_text", np.zeros((H, W))) > 0.05) | icon_drawn
        lum = luminance(self.rgb)
        bg = cv2.medianBlur(np.clip(lum, 0, 255).astype(np.uint8), 31).astype(np.float32)
        dark = (bg - lum) > 25
        dark[:ROW_INSIDE[0]] = dark[ROW_INSIDE[1]:] = False
        found = dark & dilate(marks, vm.NEAR)
        n, labels = cv2.connectedComponents(found.astype(np.uint8))
        hit = np.unique(labels[found & dilate(marks, 2)])
        whole = np.isin(labels, hit[hit > 0])
        out = icons_ | dilate(found | whole, 2)
        yy, xx = np.mgrid[:H, :W]
        for i in range((retreat or (int(self.original.get("retreat") or 0), 0))[0]):
            out &= np.hypot(xx - (RETREAT_X0 + RETREAT_PITCH * i), yy - ROW_Y) > ROW_R + KEPT_MARGIN
        x0, y0, x1, y1 = vm.ROW_BAND
        keep = np.zeros((H, W), bool)
        keep[y0:y1, x0:x1] = True
        return out & keep


# ================================================================ planning the edit
EVEN = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)      # word spaces' shares a new text's breaks are also tried at


def _evenest(b, size, squeeze):
    """Of the ways to break the block's text into as many lines as squeeze does (None: SQUEEZE) at EVEN's word
    spaces or looser, the one whose full lines' word spaces move least (squeezed or spread) off their natural width:
    a line is not squeezed, nor spread, that need not be (as vmaxedit.Printed.pick_break reads a print's breaks).
    -> a squeeze."""
    n = len(_panel_lines(b, size, squeeze))
    least = gxedit.SQUEEZE if squeeze is None else squeeze
    best, pick = None, squeeze
    for q in sorted({least, *(q for q in EVEN if q > least)}):
        lines = _panel_lines(b, size, q)
        if len(lines) != n:
            continue
        worst = max([abs(extra) for _, extra, _ in lines[:-1]] or [0.0])
        if best is None or worst < best - 0.05:
            best, pick = worst, (None if q == gxedit.SQUEEZE and squeeze is None else q)
    return pick


def upper_lines(printed, card, size):
    """{effect text: squeeze} the blocks over the art are broken by: a text the print sets as it breaks it
    (vmaxedit.Printed.lines), a new one as evenly as it goes in as many lines (_evenest)."""
    out = dict(printed.upper.lines)
    own = {b.get("effect") for b in upper(printed.original)["abilities"] + upper(printed.original)["attacks"]}
    for b in upper(card)["abilities"] + upper(card)["attacks"]:
        text = b.get("effect") or ""
        if text and text not in own:
            q = _evenest(b, size, None)
            if q is not None:
                out[text] = q
    return out


def plan(printed, original, card, groups):
    """How the edits are set: {"banner": the panel's banner box top, "grow": a short panel made tall, "head": the
    VSTAR Power's name baseline, "size", "squeeze": its text's, "upper_bottom": the foot of the blocks over the art}."""
    p = printed
    banner = p._banner
    size0 = p.panel.moves[0]
    dy = p.panel.head - (banner + HEAD)
    out = {"banner": banner, "grow": False, "head": p.panel.head, "size": size0, "squeeze": None,
           "upper_bottom": p.upper.moves_bottom}
    if "power" not in groups:
        return out
    power = power_of(card)
    if power is None:
        return out
    b = card["abilities" if power[0] == "ability" else "attacks"][power[1]]
    same_text = gxedit._text(b.get("effect")) == gxedit._text(
        (panel(original)["abilities"] + panel(original)["attacks"] or [{}])[0].get("effect"))
    first = p.panel.lines.get(b.get("effect") or "") if same_text else None

    def fits(top, size, squeeze):
        return _last_base(top + HEAD + dy, _panel_lines(b, size, squeeze), size) <= PANEL_LAST

    tries = [(banner, size0, first)] + [(banner, size0, q) for q in PANEL_SQUEEZES]
    if banner == BANNER_SHORT and p.can_grow:
        tries += [(BANNER_TALL, size0, None)] + [(BANNER_TALL, size0, q) for q in PANEL_SQUEEZES]
    last = tries[-1][0]
    tries += [(last, size0 * k, None) for k in vm.SHRINK[1:]]
    top, size, squeeze = next((t for t in tries if fits(*t)), tries[-1])
    if not fits(top, size, squeeze):
        warnings.warn("the VSTAR Power's text runs past its panel: shorten it")
    if not (same_text and squeeze == first):    # a new text: its lines as even as they go in as many lines
        squeeze = _evenest(b, size, squeeze)
    out.update(banner=top, grow=top != banner, head=top + HEAD + dy, size=size, squeeze=squeeze)
    if out["grow"]:
        out["upper_bottom"] = p.upper.moves_bottom - (banner - top)
    return out


def _groups(original, card, groups, how):
    """groups with what a grown panel sets again too: the blocks over the art (they move up with the banner) and the
    VSTAR Power (its name sits under the banner)."""
    if not how["grow"]:
        return groups
    more = [g for g in ("moves", "power") if g not in groups]
    return tuple(g for g in GROUPS if g in groups or g in more)


# ================================================================ editing
def _taken(scan, original, card, groups, printed, grow=vm.KEYLINE_GROW):
    """(mask for LaMa, mask filled along its rows (the weakness row)) of what the edited groups take off the print."""
    p = printed
    lama, row = np.zeros((H, W), bool), np.zeros((H, W), bool)
    if "name" in groups:
        if _name_changed(original, card):
            lama |= dilate(p.name, grow) | dilate(p.logo_mask(), LOGO_GROW)
        if _hp_changed(original, card):
            lama |= p.hp()
    if "moves" in groups:
        lama |= dilate(p.upper.moves_off(), grow)
    if "power" in groups:
        lama |= dilate(p.panel.moves_off(), grow)
    if "row" in groups:
        sides = [s for s in ("weakness", "resistance") if _side_view(original.get(s)) != _side_view(card.get(s))]
        a, b = int(original.get("retreat") or 0), int(card.get("retreat") or 0)
        row |= p.row_off(sides, (min(a, b), a))
    return lama, row


def taken_off(scan, original, card, groups, printed=None, grow=vm.KEYLINE_GROW):
    """(what the edited groups take off the print and LaMa rebuilds, mask filled along its rows (the weakness row)),
    as vmaxedit.taken_off gives them (foil.build_vmax rebuilds the same on the holofoil)."""
    p = printed or Printed(scan, original)
    how = plan(p, original, card, groups)
    return _taken(scan, original, card, _groups(original, card, groups, how), p, grow)


def cleaned(card_id, scan, original, card, groups, printed=None):
    """The print with what the edited groups set taken off (LaMa; the weakness row along its rows), cached by the
    print and what is taken off. -> RGBA float32"""
    p = printed or Printed(scan, original)
    lama, row = _taken(scan, original, card, groups, p)
    if not lama.any() and not row.any():
        return scan.copy()
    key = hashlib.sha256(np.ascontiguousarray(scan, np.float32).tobytes() + lama.tobytes()
                         + row.tobytes()).hexdigest()[:12]
    out = cache.path("art", f"vstaredit-v{CLEAN_VERSION}-{card_id}-{'-'.join(groups)}-{key}.png")
    if out.exists():
        return load_rgba(out)
    art = inpaint.inpaint(scan, lama) if lama.any() else scan.copy()
    if row.any():
        art = vm.fill_rows(art, row, ROW_INSIDE, dark=True)
    save_rgba(art, out)
    return art


def compose_edits(card_id, scan, original, card, groups=None):
    """The VSTAR print with the edits set in place (groups: what to set again, default what the edits change).
    -> RGBA float32"""
    groups = changed(original, card) if groups is None else tuple(groups)
    if not groups:
        return scan
    printed = printed_of(scan, original)
    how = plan(printed, original, card, groups)
    groups = _groups(original, card, groups, how)
    taking = tuple(g for g in groups if g != "type")
    canvas = cleaned(card_id, scan, original, card, taking, printed).copy() if taking else scan.copy()
    if how["grow"]:
        grow_panel(canvas)
    if "type" in groups:
        draw_type(canvas, card["type"])
    if "name" in groups and _name_changed(original, card):
        draw_name(canvas, card, _logo_sprite(scan, printed.logo_at), printed.name_ink, printed.name_keyline)
    if "name" in groups and _hp_changed(original, card):
        draw_hp(canvas, card["hp"])
    if "moves" in groups:
        size, _, _ = printed.upper.moves
        vm.draw_moves(canvas, upper(card), how["upper_bottom"], size, printed_lines=upper_lines(printed, card, size),
                      gaps=GAPS, badge_sprite=badge())
    if "power" in groups:
        draw_power(canvas, card, how["head"], how["size"], how["squeeze"])
    if "row" in groups:
        sides = tuple(s for s in ("weakness", "resistance") if _side_view(original.get(s)) != _side_view(card.get(s)))
        a, b = int(original.get("retreat") or 0), int(card.get("retreat") or 0)
        draw_row(canvas, card, sides, (min(a, b), b))
    canvas[..., 3] = scan[..., 3]
    return canvas


def compose_card(card_id, card, original=None):
    """(RGBA float, info): the VSTAR scan with the edits to its name, HP, type icon, abilities, attacks, VSTAR Power
    and weakness row set in place."""
    scan = tcg.scan(card_id)
    original = original or read_card(card_id)
    return compose_edits(card_id, scan, original, card), {"card": card}
