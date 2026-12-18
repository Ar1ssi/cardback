"""Compose a Sword & Shield Basic V or a Sun & Moon Pokemon-GX as a Scarlet & Violet ex card.

Card text comes from TCGdex. Layout constants were measured at 733x1024 on real SV scans: Absol ex (name bar,
attacks, weakness row), Paldean Clodsire ex (regional-form name), Mew ex and Chien-Pao ex (ability rows),
Wo-Chien ex (four-cost attacks, damage), Alakazam ex (footer, resistance).

The art is the old card's with its frame and text rebuilt: a V's by swsh.py, a GX's by gx.py. A GX keeps its stage
(Stage 1 and 2 GX: the Scarlet & Violet Stage pieces, the old portrait moved into the ring) and, on a TAG TEAM, its
three Prize cards; its GX attack is left off (no Gen 9 card has one, and the text then fits the window as an ex card's
does). A GX's default style is "mega": the Mega Evolution era's Mega ex frame (mega_card).
"""
import contextvars
import re
import warnings
from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import cache, dual, frame, gx, hybrid, layers, lifted, megarule, meframe, refs, stage, swsh, tcg
from . import typeset as ts
from .imaging import load_rgba, luminance, put_sprite, save_rgba

W, H = 733, 1024
WHITE = np.array([255, 255, 255], np.float32)
NAME_EDGE = ([8, 32, 38], 1.0, 0.55)          # soft dark edge under white name-bar text (Absol)
ART_EDGE = ([14, 14, 18], 1.7, 0.95)          # keyline for white text set directly on the art (hybrid)
LIGHT_KEYLINE = (WHITE, 1.7, 1.0)              # white keyline under dark footer text (Alakazam)
DARK_KEYLINE = ([20, 20, 24], 1.7, 1.0)        # dark keyline under white footer text (Absol)
ABILITY_RED = np.array([192, 26, 32], np.float32)
COPYRIGHT_GREY = np.array([52, 52, 56], np.float32)

PREFIXES = ("Galarian", "Alolan", "Hisuian", "Paldean", "Origin Forme", "Rapid Strike", "Single Strike",
            "Fusion Strike", "Ice Rider", "Shadow Rider", "Dusk Mane", "Dawn Wings",
            "Teal Mask", "Wellspring Mask", "Hearthflame Mask", "Cornerstone Mask")    # Ogerpon's masks (Tera ex)
# A Trainer's Pokemon prints its Trainer's name the size of a regional prefix: "Steven’s" of "Steven’s Metagross",
# "Team Rocket’s" of "Team Rocket’s Crobat" (Scarlet & Violet and Mega Evolution, regular and ex).
OWNER = re.compile(r"^(.+?['’]s) (\S.*)$")

NAME_BASE, NAME_X, PREFIX_RATIO, NAME_SIZE, NAME_MAX_XSCALE, NAME_MIN_XSCALE = 78, 141, 0.62, 49.5, 0.89, 0.6
# A regular card prints that smaller part narrower than an ex card does: 0.85-0.88 of the name's width (Steven's
# Metang sv10-144, Cynthia's Milotic sv10-053, N's Zekrom me02.5-155, Paldean Tauros sv08-018 and me02-048, Alolan
# Geodude sv09-044, Hisuian Growlithe sv06-099); an ex card at the name's (Steven's Metagross ex sv10-145, Team
# Rocket's Crobat ex sv10-122). PREFIX_GAP: px between it and the name, ex and regular.
REGULAR_PREFIX_XSCALE, PREFIX_GAP = 0.87, {True: 8, False: 6}
NAME_MIN_SIZE = 0.75     # share of NAME_SIZE a name too long for NAME_MIN_XSCALE may shrink to (TAG TEAM names)
EX_LOGO_GAP, EX_LOGO_RIGHT_LIMIT = 5, 462
HP_SIZE, HP_XSCALE, HP_RIGHT, HP_BASE = 64.0, 0.86, 635, 85

ATK_FACE, ATK_SIZE, ATK_XSCALE, ATK_X = ts.COND_BOLD, 41.0, 0.885, 237
ABILITY_SIZE, ABILITY_XSCALE, ABILITY_X, BADGE_X = 39.5, 0.90, 238, 55
DMG_SIZE, DMG_XSCALE, DMG_RIGHT = 41.0, 0.80, 672
COST_X0, COST_PITCH, COST_R = 71, 44, 18.8
BODY_FACE, BODY_SIZE, BODY_X, BODY_FULL_W, BODY_TRACK = ts.MEDIUM, 24.9, 60, 615, 0.6
BODY_PITCH, NAME_TO_BODY, BLOCK_GAP, NAME_ROW_H = 29, 45, 51, 30
# Effect text breaks for the paragraph as a whole, a number with the word after it, no line tighter than EX_MIN_TRACK
# (typeset.compose_paragraph), as the Mega Evolution layout's does: the breaks of 42 of the 46 paragraphs of SV ex and
# Mega ex Double Rares measured (line by line, a word joining only while the line fits untightened: 20; its lines ran
# loose, spread by letter-spacing, where the print squeezes a word more onto the line).
EX_MIN_TRACK = -0.1
EX_FALLBACK_SIZE = 1.25        # the ex mark in Gill Sans Heavy Italic when none is lifted: its x-height near the mark's
EX_GAIN = 1.3                  # contrast on the lifted ex mark's coverage: full ink inside, as printed (sv04-168)
BLOCK_CENTRE, BLOCK_TOP_MIN, BLOCK_BOTTOM_MAX = (597 + 794) / 2, 540, 862
SHRINK_STEPS = (1.0, 0.95, 0.9, 0.85, 0.8)

ROW_ICON_R, ROW_Y = 12.8, 895.6
WEAK_ICON_X, RES_ICON_X, RETREAT_X0, RETREAT_PITCH = 126.7, 320.5, 540.2, 30
# Weakness-row icons: (x, y, radius) for weakness and resistance, (x0, y, radius, pitch) for retreat.
SV_ROW_ICONS = {"weakness": (WEAK_ICON_X, ROW_Y, ROW_ICON_R), "resistance": (RES_ICON_X, ROW_Y, ROW_ICON_R),
                "retreat": (RETREAT_X0, ROW_Y, ROW_ICON_R, RETREAT_PITCH)}
# Weakness and resistance values as SV / ME print them (fitted on sv04-128, sv03.5-064, sv02-086 and four ex: glyph
# boxes and ink): digits a weight between Gill Sans Medium and Bold, a short hyphen, a small bold ×.
ROW_DIGITS = dict(face=ts.BOLD, size=31.5, thin=0.25, base=907.5)
ROW_TIMES = dict(text="×", face=ts.COND_BOLD, size=24.0, x=145, base=905.5)
ROW_DASH = dict(text="-", face=ts.MEDIUM, size=34.0, xscale=1.1, x=338.5, base=905.5)
COST_DY = 14                                    # cost icon centre below the attack name's cap top (Absol)
INLINE_R = 0.32          # energy symbol in effect text: radius per px of body size (me01-003: 16 px at 24.9)
INLINE_SYMBOL_R = 0.78   # the symbol lies inside this share of the icon radius (the rest is rim)
NAME_ICON_R = refs.ICON_R + 1.0                 # Mega Evolution icon over the SV bar's own, covering its rim
NAME_ICON_CLEAR = refs.ICON_R + 4.5             # the SV icon's glow reaches this far (Mew ex)
BAR_ROWS = slice(487, 522)
RULE_ROWS, RULE_COLS = (905, 996), (245, 726)  # the rule box in the common frame (frame.common_frame keys it there)


@dataclass
class Options:
    style: str = "hybrid"        # "hybrid": no panel over the art; "panel": the SV translucent type panel;
    #                              "border": a GX kept as printed, only its border made Mega Evolution's (gx.reborder);
    #                              "mega": a GX on the Mega ex frame, the Pokemon ex rule in its rule box (mega_card)
    attacks: bool = True         # False: no ability/attack block (names, text, costs, damage)


# ---------------------------------------------------------------- card data
def is_v(record):
    """A TCGdex record restyled by this layout as a V: a Sword & Shield Basic Pokemon V."""
    return record.get("category") == "Pokemon" and record.get("stage") == "Basic" \
        and (record.get("name") or "").endswith(" V")


def restyles(record):
    """Whether this layout takes the TCGdex record: a Basic Pokemon V or a Pokemon-GX (TAG TEAM too)."""
    return is_v(record) or gx.is_gx(record)


def takes_name(name):
    """The same by name alone (a set list names its cards): "... V", "... GX" or "...-GX"."""
    return str(name).endswith(" V") or bool(gx.SUFFIX.search(str(name)))


def read_card(card_id):
    c = tcg.card(card_id)
    name = c.get("name", "")
    old = "v" if is_v(c) else "gx" if gx.is_gx(c) else None
    if not old:
        raise SystemExit(f"{card_id} is {name!r} ({c.get('stage')}): only Sword & Shield Basic Pokemon V and Sun & "
                         f"Moon Pokemon-GX are restyled as ex")
    if c["set"]["id"] in gx.CLASSIC_SETS:
        raise SystemExit(f"{card_id} is {name!r}, a Classic Collection reprint: restyle the card it reprints")
    types = c.get("types") or []
    if not types or (types[0] not in refs.TYPES and not (old == "gx" and types[0] in refs.DERIVED)):
        raise SystemExit(f"{card_id}: no Scarlet & Violet frame for type {types[:1]}")
    if types[0] in refs.DERIVED:        # a Fairy GX: Psychic's frame made Fairy's, from the TCG Live extract's coins
        from . import fairy
        if not fairy.available():
            raise SystemExit(f"{card_id}: a {types[0]} card's ex frame is made from the Pokemon TCG Live extract "
                             "(--tcglive DIR or SVRESTYLE_TCGLIVE)")
    s = tcg.set_info(c["set"]["id"])
    official = (s.get("cardCount") or {}).get("official") or (c["set"].get("cardCount") or {}).get("official")
    local = c.get("localId", "")
    if old == "gx":                 # promos and the Shiny Vault print their numbers as Mega Evolution cards do
        from . import mecompose
        number, set_code = mecompose.card_number(local, official, s), mecompose.set_code(c["set"]["id"], s)
    else:
        number = f"{int(local):0{len(str(official))}d}/{official}" if local.isdigit() and official else local
        set_code = ((s.get("abbreviation") or {}).get("official") or s.get("tcgOnline") or "").upper()
    base = name[:-2] if old == "v" else gx.base_name(name)
    prefix = next((p for p in PREFIXES if base.startswith(p + " ")), "")
    printed = lambda s: (s or "").replace("'", "’")      # TCGdex uses straight apostrophes; cards print ’
    for b in (c.get("abilities") or []) + (c.get("attacks") or []):
        b["effect"] = printed(b.get("effect"))
        b["name"] = printed(b.get("name"))
    stage_no = gx.stage_of({**c, "id": card_id}) if old == "gx" else 0
    evolves = printed(c.get("evolveFrom")) if stage_no else ""
    attacks = c.get("attacks") or []
    if old == "gx":                     # no GX attack: the text takes the window an ex card's does (gx_attacks: dropped)
        dropped = [a for a in attacks if gx.is_gx_attack(a)]
        attacks = [a for a in attacks if not gx.is_gx_attack(a)]
    card = {
        "id": card_id, "type": types[0], "prefix": prefix, "name": base[len(prefix):].strip(), "hp": str(c.get("hp", "")),
        "abilities": c.get("abilities") or [], "attacks": attacks,
        "weakness": (c.get("weaknesses") or [None])[0], "resistance": (c.get("resistances") or [None])[0],
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "reg_mark": c.get("regulationMark") or "", "set_code": set_code,
        "number": number, "year": (s.get("releaseDate") or "")[:4],
        "stage": stage_no, "evolves_from": evolves, "portrait": "",   # a V is Basic; the editor can make it Stage
        "retype": True,                 # set on its type's frame: the editor can change the type (edit.retypes)
        "old_frame": old,               # the frame the art is cleaned of: "v" (swsh.py) or "gx" (gx.py)
        "lost_zone": False,             # the Lost Zone ribbons round the art: offered (lostzone; no V or GX prints them)
    }
    if old == "gx":
        card["gx_attacks"] = dropped    # as printed: the border style keeps them (export)
        if stage_no:                    # the old portrait box shows this (stage.portrait keeps it while it still does)
            card["portrait_of"] = evolves
        if gx.is_tag_team(c):
            card["tag_team"] = True     # three Prize cards (its rule box says so; the simulator reads subtypes)
    elif not card_id.startswith("ja-"):
        # restyled as ex; True keeps it the V as printed, edited on its print (edit.apply hands it to vedit.py). A
        # Japanese V kept as printed would stay Japanese: it is restyled (its words set again in English) or refused.
        card["keep_v"] = False
    return card


def edited(card, card_id):
    """Whether card differs from the card as printed (read_card's)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return card != read_card(card_id)


def clean_art(card_id):
    """The card's art with the old frame and text rebuilt (a V's: swsh.py; a GX's: gx.py); cached (LaMa takes ~15 s)."""
    record = tcg.card(card_id)
    if gx.is_gx(record):
        out = cache.path("art", f"gx-v{gx.ART_VERSION}-{card_id}.png")
        if out.exists():
            return load_rgba(out), None
        art, mask, report = gx.clean(tcg.scan(card_id), record)
    else:
        out = cache.path("art", f"{card_id}.png")
        if out.exists():
            return load_rgba(out), None
        art, mask, report = swsh.clean(tcg.scan(card_id))
    save_rgba(art, out)
    return art, report


def old_text_mask(card_id):
    """(what the art cleaning rebuilt on the old scan, rows the art moved down, rows masked at the top whatever was
    found) for the card's old frame: the holofoil plate is moved and filled the same way."""
    record = tcg.card(card_id)
    if gx.is_gx(record):
        return gx.text_mask(tcg.scan(card_id), record)[0], gx.SHIFT_DOWN, gx.TOP_MASKED
    return swsh.text_mask(tcg.scan(card_id))[0], swsh.SHIFT_DOWN, swsh.TOP_MASKED


# ---------------------------------------------------------------- layers
def name_parts(card):
    """(smaller, full size): the name as the bar sets it: the regional prefix, or a Trainer's Pokemon's Trainer
    ("Steven’s Metagross": OWNER), smaller; then the rest."""
    if card["prefix"]:
        return card["prefix"], card["name"]
    owner = OWNER.match(card["name"])
    return (owner[1], owner[2]) if owner else ("", card["name"])


def panel(art, gradient, contrast=None):
    """SV type panel over the lower art: the art's brightness, rank for rank, mapped onto the reference panel's
    colours (darkest to brightest), so the art shows through in the type's own palette.
    contrast: map the brightness itself instead, its median onto the panel's middle colour and contrast x 255 levels
    onto the whole range: for art made up under the panel (an XY Pokemon-EX's, rebuilt by LaMa), whose near-flat
    fill the ranks would stretch into blotches."""
    canvas = art.copy()
    rows, cols = slice(487, 996), slice(28, 704)
    lum = luminance(art[rows, cols])
    if contrast is None:
        ranks = lum.ravel().argsort().argsort().reshape(lum.shape) / max(1, lum.size - 1)
    else:
        ranks = np.clip(0.5 + (lum - np.median(lum)) * contrast / 255, 0, 1)
    pos = ranks * (len(gradient) - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(gradient) - 1)
    t = (pos - lo)[..., None]
    canvas[rows, cols, :3] = gradient[lo] * (1 - t) + gradient[hi] * t
    return canvas


def name_bar_text(canvas, card, prof, ex=True, name_right_limit=EX_LOGO_RIGHT_LIMIT, logo=None, inks=None):
    """Name (regional prefix or Trainer's name smaller: name_parts), ex logo when ex, and HP. -> horizontal squeeze
    applied to the name. logo: (sprite, left x, right x) like frame.ex_logo(), which is the default. inks: {"name" |
    "hp": (fill RGB, keyline or None)}, each kind's own (a print's, modern.name_inks); default the type's ink (prof)."""
    typed = (prof["ink"], NAME_EDGE if prof["light_text"] else None)
    name_ink, name_edge = (inks or {}).get("name", typed)
    hp_ink, hp_edge = (inks or {}).get("hp", typed)
    logo, logo_left, logo_right = logo or frame.ex_logo()
    logo_room = (logo_right - logo_left) + EX_LOGO_GAP if ex else 0
    prefix, name = name_parts(card)
    narrow = 1.0 if ex else REGULAR_PREFIX_XSCALE          # the smaller part's width against the name's
    size = NAME_SIZE
    gap = PREFIX_GAP[bool(ex)] if prefix else 0
    words = ts.text_width(prefix, ts.BOLD, size * PREFIX_RATIO) * narrow + ts.text_width(name, ts.BOLD, size)
    room = name_right_limit - logo_room - NAME_X - gap
    xscale = min(NAME_MAX_XSCALE, room / words)
    if xscale < NAME_MIN_XSCALE:        # a TAG TEAM's names: smaller (to NAME_MIN_SIZE) before narrower still
        k = max(NAME_MIN_SIZE, xscale / NAME_MIN_XSCALE)
        size, xscale = size * k, min(NAME_MIN_XSCALE, xscale / k)
    if xscale < NAME_MIN_XSCALE:
        warnings.warn(f"name {card['prefix']} {card['name']!r} squeezed to {xscale:.2f} width to fit the bar")
    small = size * PREFIX_RATIO
    x_big = NAME_X + ts.text_width(prefix, ts.BOLD, small, xscale * narrow) + gap
    name_right = x_big + ts.text_width(name, ts.BOLD, size, xscale)
    with layers.kind("name"):
        ts.stamp(canvas, ts.coverage([
            dict(text=prefix, face=ts.BOLD, size=small, x=NAME_X, base=NAME_BASE, xscale=xscale * narrow),
            dict(text=name, face=ts.BOLD, size=size, x=x_big, base=NAME_BASE, xscale=xscale),
        ]), name_ink, name_edge)
    if ex:
        ox, oy = logo[4]
        with layers.kind("logo"):
            put_sprite(canvas, logo, ox + name_right + EX_LOGO_GAP - logo_left, oy)   # same height as on Absol
    with layers.kind("hp"):
        ts.stamp(canvas, hp_coverage(card["hp"]), hp_ink, hp_edge)
    return xscale


def hp_coverage(hp):
    """The HP and its label: in the print's own figures, or Gill Sans when they could not be lifted."""
    figures = figures_cover(lifted.coverage("hp", hp))
    if figures is not None:
        return figures
    hp_w = ts.text_width(hp, ts.COND_BOLD, HP_SIZE, HP_XSCALE)
    return ts.coverage([
        dict(text=hp, face=ts.COND_BOLD, size=HP_SIZE, x=HP_RIGHT, base=HP_BASE, xscale=HP_XSCALE, anchor="r"),
        dict(text="HP", face=ts.COND_BOLD, size=19.4, x=HP_RIGHT - hp_w - 4, base=84, anchor="r"),
    ])


def name_icon(canvas, type_name):
    """Swap the SV bar's type icon for the Mega Evolution one. Some SV icons (Psychic) have a wide glow, so the old
    icon is first painted over with the bar colour from a ring just outside it."""
    cx, cy = frame.type_ref(type_name).icon
    yy, xx = np.mgrid[:H, :W]
    d = np.hypot(xx - cx, yy - cy)
    ring = (d > NAME_ICON_CLEAR + 2) & (d < NAME_ICON_CLEAR + 5) & (yy < 104)
    bar = np.median(canvas[ring, :3], axis=0)
    a = np.clip(NAME_ICON_CLEAR + 0.5 - d, 0, 1)[..., None]
    canvas[..., :3] = canvas[..., :3] * (1 - a) + bar * a
    with layers.kind("type_icon"):
        energy(type_name, cx, cy, NAME_ICON_R, canvas, kind="name")


# A print that sets its icons and Ability badge in a style of its own (a Black White Rare's palette, bwr.Style):
# inside styled(style), energy icons, the Ability badge and Ability names are drawn as style has them.
_style = contextvars.ContextVar("compose_style", default=None)


@contextmanager
def styled(style):
    """Draw icons, badges, Ability names and lifted figures in style's look inside: style.icon(type_name, kind) ->
    (sprite, radius) as meframe.icon; style.ability_badge() -> (sprite, (w, h)) as frame.ability_badge;
    style.ability_ink -> (fill RGB, keyline); style.figures(coverage) -> coverage."""
    token = _style.set(style)
    try:
        yield style
    finally:
        _style.reset(token)


def icon(type_name, kind="cost"):
    """(sprite, radius) of the energy icon drawn for a type: the current style's (styled), else Mega Evolution's. A
    hybrid cost ("Fire|Water"): the style's two icons cut along the 45° line (hybrid.py)."""
    style = _style.get()
    fn = style.icon if style is not None else meframe.icon
    return hybrid.icon(fn, type_name, kind) if hybrid.is_hybrid(type_name) else fn(type_name, kind)


def figures_cover(cover):
    """Coverage of figures lifted off the prints (lifted.py: HP, damage, the weakness row's values) as the current
    style sets them (styled: a print whose figures are crisper than the lifted ones' soft insides); None stays None."""
    style = _style.get()
    return style.figures(cover) if style is not None and cover is not None else cover


def energy(type_name, cx, cy, r, canvas, kind="cost"):
    """A Mega Evolution energy icon ('cost' or 'name' style) of radius r, rim included, centred on (cx, cy); the
    current style's inside styled()."""
    sprite, base_r = icon(type_name, kind)
    scale = r / base_r
    if abs(scale - 1) < 0.03:            # cost icons are drawn at their scanned size: paste them unresampled
        put_sprite(canvas, sprite, cx, cy, snap=True)
    else:
        put_sprite(canvas, sprite, cx, cy, scale=scale)


def energy_symbol(type_name, cx, base, size):
    """Coverage of an energy symbol in effect text, its gap centred on cx in a line of body text at size: the print's
    own symbol (lifted.py), else inline_energy. type_name typeset.EX: the ex mark ("Pokémon ex"), the print's own,
    else set in Gill Sans Heavy Italic."""
    if type_name == ts.PRISM:
        return prism_symbol(cx, base, size)
    printed = lifted.symbol(type_name, cx, base, size / BODY_SIZE)
    if type_name == ts.EX:
        if printed is not None:          # the averaged samples are soft inside (0.92): the print's mark is solid
            return np.clip(0.5 + (printed - 0.5) * EX_GAIN, 0, 1).astype(np.float32)
        return ts.coverage([dict(text="ex", face=ts.HEAVY_ITALIC, size=size * EX_FALLBACK_SIZE, x=cx, base=base,
                                 anchor="c")])
    if printed is None and type_name in meframe.DERIVED and lifted.load("energy") is not None:
        from . import fairy                     # never printed: its symbol where the lifted ones sit
        shape, x, y = fairy.glyph(lifted.UP, size / BODY_SIZE)
        printed = lifted.render([(shape, cx * lifted.UP + x, base * lifted.UP + y)])
    if printed is not None:
        return printed
    return inline_energy(type_name, cx, base - ts.cap_height(BODY_FACE, size) / 2, size * INLINE_R)


# The Prism Star icon in effect text (typeset.PRISM_MARK), in units of the text's size, as Sun & Moon print it (5
# prints, sm8-14 sm8-87 sm8-93 sm12-147 sm12-148, text 26.3 px): a diamond outline 18.5 x 26.5 px, its top 21.5 px
# over the baseline, a stroke about 2 px; inside, an eight-point star about 9 px across, its upright points longest.
PRISM_W, PRISM_H, PRISM_TOP = 0.70, 1.0, 0.82
PRISM_STROKE, PRISM_STAR = 0.075, 0.18          # the star's longest point from its centre


def prism_symbol(cx, base, size):
    """Coverage of the Prism Star icon in effect text, centred on cx in a line on baseline base at text size."""
    ss = ts.SS
    w, h, stroke = PRISM_W * size, PRISM_H * size, PRISM_STROKE * size
    top = base - PRISM_TOP * size
    cy = top + h / 2
    img = Image.new("L", (W * ss, H * ss), 0)
    d = ImageDraw.Draw(img)
    outer = [(cx, top), (cx + w / 2, cy), (cx, top + h), (cx - w / 2, cy)]
    d.polygon([(x * ss, y * ss) for x, y in outer], fill=255)
    k = stroke * np.hypot(w / 2, h / 2) / (w / 2)       # the inset along the axis giving a stroke this thick
    inner = [(cx, top + k), (cx + w / 2 - k * w / h, cy), (cx, top + h - k), (cx - w / 2 + k * w / h, cy)]
    d.polygon([(x * ss, y * ss) for x, y in inner], fill=0)
    r = PRISM_STAR * size
    points = []
    for i in range(16):
        a = np.pi / 2 + i * np.pi / 8
        rad = (r if i % 4 == 0 else 0.72 * r) if i % 2 == 0 else 0.32 * r
        points.append(((cx + rad * np.cos(a)) * ss, (cy - rad * np.sin(a)) * ss))
    d.polygon(points, fill=255)
    return cv2.resize(np.asarray(img, np.float32) / 255, (W, H), interpolation=cv2.INTER_AREA)


def inline_energy(type_name, cx, cy, r):
    """Coverage of an energy symbol in effect text without the print's own: a disc in the text's ink with the type's
    symbol knocked out (cut from the Mega Evolution icon: what differs from its disc colour)."""
    (crop, alpha, scx, scy, (ox, oy)), base_r = meframe.icon(type_name)
    lum = luminance(crop)
    yy, xx = np.mgrid[:crop.shape[0], :crop.shape[1]]
    inner = np.hypot(xx + ox - scx, yy + oy - scy) < base_r * INLINE_SYMBOL_R
    disc = np.median(lum[inner & (alpha > 0.9)])
    contrast = disc - lum if type_name == "Dragon" else np.abs(lum - disc)     # Dragon: a dark symbol on a shaded disc
    symbol = np.clip((contrast - 25) / 40, 0, 1) * inner
    shape = alpha * (1 - symbol)
    scale = r / base_r
    size = (max(1, round(shape.shape[1] * scale)), max(1, round(shape.shape[0] * scale)))
    shape = cv2.resize(shape.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W), np.float32)
    x0, y0 = round(cx - (scx - ox) * scale), round(cy - (scy - oy) * scale)
    h, w = shape.shape
    out[y0:y0 + h, x0:x0 + w] = shape[:max(0, H - y0), :max(0, W - x0)]
    return out


def damage_figures(damage, base):
    """Coverage of an attack's damage (120, 30+, 50×) set right at DMG_RIGHT on the attack name's baseline base: in
    the print's own figures (lifted.py), else Gill Sans. None when it prints none."""
    dmg = str(damage or "").replace("x", "×")
    m = re.fullmatch(r"(\d+)([+×-]?)", dmg)
    if not m:
        return None
    figures = figures_cover(lifted.coverage("damage", dmg, base=base))
    if figures is not None:
        return figures
    digits, suffix = m.groups()
    set_as = [dict(text=digits, face=ATK_FACE, size=DMG_SIZE, x=DMG_RIGHT, base=base, xscale=DMG_XSCALE, anchor="r")]
    if suffix:
        set_as.append(dict(text=suffix, face=ATK_FACE, size=DMG_SIZE, x=DMG_RIGHT + 1, base=base, xscale=DMG_XSCALE))
    return ts.coverage(set_as)


def sv_ex_layout(laid, pitch):
    """Absol ex: blocks stacked with a fixed gap and centred on the panel. laid: [(kind, block, lines)].
    -> (top of each block's name cap, whether it fits)"""
    heights = [(NAME_TO_BODY + pitch * (len(lines) - 1)) if lines else NAME_ROW_H for _, _, lines in laid]
    span = sum(heights) + BLOCK_GAP * (len(laid) - 1)
    top = round(BLOCK_CENTRE - span / 2)
    tops = []
    for h in heights:
        tops.append(top)
        top += h + BLOCK_GAP
    return tops, BLOCK_TOP_MIN <= tops[0] and tops[0] + span <= BLOCK_BOTTOM_MAX - pitch


# Ancient Traits (XY: Roaring Skies' Δ, Ancient Origins' θ, Primal Clash's α and Ω), which no Gen 9 card prints and
# which are no Abilities: a block whose name starts with a trait's letter is set as an Ability without the Ability
# badge, its name from where the badge would start, in the colour XY printed the trait's label in (Δ green, θ purple:
# xy6-61, xy6-76, xy7-8, xy7-43, xy7-98; lighter where the text is white), the Greek letter in TRAIT_FONTS (Gill Sans
# has none) at the name's cap height.
TRAIT = re.compile(r"^\s*([ΑαΔδΘθΩω])\s*(.*)$")
TRAIT_CANON = {"Α": "α", "α": "α", "Δ": "Δ", "δ": "Δ", "Θ": "θ", "θ": "θ", "Ω": "Ω", "ω": "Ω"}
TRAIT_INK = {"Δ": (0, 138, 52), "θ": (124, 60, 140)}
TRAIT_INK_LIGHT = {"Δ": (110, 215, 130), "θ": (200, 150, 235)}     # on a card whose text is white (Darkness)
TRAIT_FONTS = ("segoeuib.ttf", "arialbd.ttf", "tahomabd.ttf")
TRAIT_X, TRAIT_GAP = BADGE_X + 2, 6


def trait_of(name):
    """(letter, rest of the name) of an Ancient Trait's name ("Δ Wild"), or None."""
    m = TRAIT.match(name or "")
    return (TRAIT_CANON[m.group(1)], m.group(2)) if m else None


def trait_items(name, x, base):
    """typeset items of an Ancient Trait's name set from x on baseline base: its letter in a face that has it (the
    first of TRAIT_FONTS found; none: the name as is, its letter Gill Sans's box), then the rest as Ability names."""
    letter, rest = trait_of(name)
    from . import stage
    face = next((f for f in map(stage._font_file, TRAIT_FONTS) if f), None)
    if face is None:
        warnings.warn(f"no font with the Greek {letter} ({', '.join(TRAIT_FONTS)}): the trait's letter prints as a box")
        return [dict(text=name, face=ATK_FACE, size=ABILITY_SIZE, x=x, base=base, xscale=ABILITY_XSCALE)]
    size = ABILITY_SIZE * ts.cap_height(ATK_FACE, ABILITY_SIZE) / ts.cap_height(face, ABILITY_SIZE)
    items = [dict(text=letter, face=face, size=size, x=x, base=base)]
    if rest:
        items.append(dict(text=rest, face=ATK_FACE, size=ABILITY_SIZE, x=x + ts.text_width(letter, face, size)
                          + TRAIT_GAP, base=base, xscale=ABILITY_XSCALE))
    return items


# An attack's name ends ATK_NAME_GAP px left of its damage (or at the text's right edge): a longer one (a GX attack's
# name, "Peerless Hundred Blows GX") is set narrower, down to ATK_MIN_XSCALE, as the prints condense a long name.
ATK_NAME_GAP, ATK_MIN_XSCALE = 14, 0.62


def name_end(figures, right):
    """x an attack's name must end by: ATK_NAME_GAP left of its damage figures' ink, else right."""
    if figures is None:
        return right
    cols = np.nonzero(figures.max(0) > 0.05)[0]
    return min(right, cols[0] - ATK_NAME_GAP) if len(cols) else right


def name_fit(name, x, end):
    """The attack name's xscale: ATK_XSCALE, or narrower (not under ATK_MIN_XSCALE) so it ends by x end."""
    width = ts.text_width(name, ATK_FACE, ATK_SIZE, ATK_XSCALE)
    if x + width <= end or width <= 0:
        return ATK_XSCALE
    fit = ATK_XSCALE * (end - x) / width
    if fit < ATK_MIN_XSCALE:
        warnings.warn(f"attack name {name!r} runs into its damage even at {ATK_MIN_XSCALE / ATK_XSCALE:.2f} width")
    return max(ATK_MIN_XSCALE, fit)


def held_left(coverage, limit):
    """coverage moved left as far as its ink runs past x limit."""
    cols = np.nonzero(coverage.max(0) > 0.05)[0]
    over = int(np.ceil(cols[-1] + 1 - limit)) if len(cols) else 0
    if over <= 0:
        return coverage
    out = np.zeros_like(coverage)
    out[:, :-over] = coverage[:, over:]
    return out


def fit_blocks(card, layout, steps=SHRINK_STEPS, body_size=BODY_SIZE, width=BODY_FULL_W, fit_tracking=None,
               min_tracking=None, track=BODY_TRACK):
    """The abilities and attacks laid out, nothing drawn: their text broken at the first of steps (body size factors)
    whose layout(laid, pitch) fits, else at the last. -> (factor, body size, pitch, laid, tops, fits, effects) or None
    for no blocks. See text_block."""
    blocks = [("ability", a) for a in card["abilities"]] + [("attack", a) for a in card["attacks"]]
    if not blocks:
        return None
    glued = ts.glue_numbers if min_tracking is not None else (lambda t: t)
    effects = [ts.energy_text(glued(b.get("effect") or "")) for _, b in blocks]   # (text with marks, symbol types)
    for k in steps:
        size, pitch = body_size * k, round(BODY_PITCH * k)
        laid = [(kind, b, (ts.justify(text, size, width, track, fit_tracking) if min_tracking is None else
                           ts.compose_paragraph(text, size, width, track, min_tracking)) if text else [])
                for (kind, b), (text, _) in zip(blocks, effects)]
        tops, fits = layout(laid, pitch)
        if fits:
            break
    return k, size, pitch, laid, tops, fits, effects


def text_block(canvas, card, fill, edge, layout=sv_ex_layout, name_to_body=NAME_TO_BODY, fit_tracking=None,
               red_edge=None, cost_r=COST_R, cost_dy=COST_DY, symbol=None, body_size=BODY_SIZE, dmg_limit=None,
               min_tracking=None, dx=0, width=BODY_FULL_W, body_ink=None, track=BODY_TRACK):
    """Abilities then attacks, placed by layout(laid, pitch); body text shrinks until the layout fits.
    dx, width: the block moved right by dx and its text set width wide (an ACE SPEC panel, between its banners).
    min_tracking: break each text as a paragraph (typeset.compose_paragraph, no line tighter than this), a number
    staying with the word after it; default: line by line (typeset.justify, words joining while they fit_tracking).
    track: the text's natural letter-spacing (a last line's; the one a justified line spreads from).
    red_edge: keyline under the red Ability names (default: a white one when the text has an edge).
    symbol(type, centre x, baseline, body size): coverage of an energy symbol in effect text (energy_symbol).
    dmg_limit: x a damage's ink may not pass (a Trainer's narrower panel: "30+" moves left).
    body_ink: (fill, edge) of the effect text when a print sets it in another ink than the attack names and damage
    (a full art's light text under dark names: Groudon me06-111); default the same."""
    symbol = symbol or energy_symbol
    fitted = fit_blocks(card, layout, body_size=body_size, width=width, fit_tracking=fit_tracking,
                        min_tracking=min_tracking, track=track)
    if fitted is None:
        return None
    k, size, pitch, laid, tops, fits, effects = fitted
    if not fits:
        warnings.warn(f"{card['id']}: abilities and attacks run taller than the panel holds")
    style = _style.get()
    ability_ink, ability_edge = style.ability_ink if style is not None else (ABILITY_RED, None)
    atk_cap = ts.cap_height(ATK_FACE, ATK_SIZE)
    body_cap = ts.cap_height(BODY_FACE, size)
    items, red_items, icons, traits = [], [], [], []
    drawn = np.zeros((H, W), np.float32)            # set outside typeset: energy symbols, damage in lifted figures
    body, body_drawn = (items, drawn) if body_ink is None else ([], np.zeros((H, W), np.float32))
    for (kind, b, lines), top, (_, types) in zip(laid, tops, effects):
        if kind == "ability" and trait_of(b.get("name")):      # an Ancient Trait: no badge, its own colour
            inks = TRAIT_INK_LIGHT if float(np.mean(fill)) > 128 and edge is None else TRAIT_INK   # keyed: dark
            traits.append((inks.get(trait_of(b["name"])[0], tuple(ABILITY_RED)),
                           trait_items(b["name"], TRAIT_X, top + ts.cap_height(ATK_FACE, ABILITY_SIZE))))
        elif kind == "ability":
            badge, (bw, bh) = (style or frame).ability_badge()
            with layers.kind("badge"):
                put_sprite(canvas, badge, BADGE_X, top - 5)     # Chien-Pao: badge rim top 551, name cap top 556
            red_items.append(dict(text=b["name"], face=ATK_FACE, size=ABILITY_SIZE, x=ABILITY_X,
                                  base=top + ts.cap_height(ATK_FACE, ABILITY_SIZE), xscale=ABILITY_XSCALE))
        else:
            cost = b.get("cost") or [meframe.FREE]      # costing nothing: the empty grey disc in the first slot
            for i, t in enumerate(cost):
                icons.append((t, COST_X0 + dx + COST_PITCH * i, top + cost_dy))
            name_x = dx + (max(ATK_X, COST_X0 + COST_PITCH * (len(cost) - 1) + cost_r + 14) if cost else ATK_X)
            figures = damage_figures(b.get("damage"), top + atk_cap)
            if figures is not None:
                figures = held_left(figures, dmg_limit) if dmg_limit else figures
                np.maximum(drawn, figures, out=drawn)
            items.append(dict(text=b["name"], face=ATK_FACE, size=ATK_SIZE, x=name_x, base=top + atk_cap,
                              xscale=name_fit(b["name"], name_x, name_end(figures, dx + BODY_X + width))))
        body_top = top + name_to_body
        marked = iter(types)
        for i, (runs, tracking) in enumerate(lines):
            base, marks = body_top + i * pitch + body_cap, []
            body += ts.line_items(runs, tracking, size, BODY_X + dx, base, marks)
            for cx in marks:
                np.maximum(body_drawn, symbol(next(marked), cx, base, size), out=body_drawn)
    with layers.kind("text"):
        ts.stamp(canvas, np.maximum(ts.coverage(items), drawn), fill, edge)
        if body_ink is not None:
            ts.stamp(canvas, np.maximum(ts.coverage(body), body_drawn), *body_ink)
    if red_items:
        with layers.kind("ability_name"):
            ts.stamp(canvas, ts.coverage(red_items), ability_ink,
                     ability_edge or red_edge or (LIGHT_KEYLINE if edge else None))
    for ink, trait in traits:
        with layers.kind("ability_name"):
            ts.stamp(canvas, ts.coverage(trait), np.array(ink, np.float32),
                     red_edge or (LIGHT_KEYLINE if edge else None))
    with layers.kind("icon"):
        for t, cx, cy in icons:
            energy(t, cx, cy, cost_r, canvas)
    return size / body_size


def weakness_row(canvas, card, fill, edge, labels=True, icons=SV_ROW_ICONS, retreat=None):
    """retreat: (first, end) of the Retreat circles to set; default all of card["retreat"]."""
    label = 22.0 * 69 / ts.text_width("weakness", ts.MEDIUM, 22.0)      # Absol's "weakness" ink is 69 px wide
    items = [dict(text="weakness", face=ts.MEDIUM, size=label, x=41, base=901),
             dict(text="resistance", face=ts.MEDIUM, size=label, x=229, base=901),
             dict(text="retreat", face=ts.MEDIUM, size=label, x=457, base=901)] if labels else []
    printed = []                                     # values in the print's own glyphs (Gill Sans without)
    if card["weakness"]:
        value = card["weakness"].get("value", "×2").replace("x", "×")
        weakness = figures_cover(lifted.coverage("weakness", value))
        if weakness is not None:
            printed.append(weakness)
        elif value.startswith("+"):                  # older cards: +20
            items.append(dict(text=value, **ROW_DIGITS, x=146))
        else:
            items += [dict(ROW_TIMES), dict(text=value.lstrip("×"), **ROW_DIGITS, x=163.5)]
    if card["resistance"]:
        value = card["resistance"].get("value", "-30").replace("−", "-")
        resistance = figures_cover(lifted.coverage("resistance", value))
        if resistance is not None:
            printed.append(resistance)
        else:
            items += [dict(ROW_DASH), dict(text=value.lstrip("-"), **ROW_DIGITS, x=349, tracking=-1.0)]
    with layers.kind("row_text"):
        ts.stamp(canvas, np.maximum.reduce([ts.coverage(items), *printed]), fill, edge)
    with layers.kind("row_icon"):
        for side in ("weakness", "resistance"):
            if card[side]:
                energy(card[side]["type"], *icons[side], canvas)
        x0, y, r, pitch = icons["retreat"]
        for i in range(*(retreat or (0, card["retreat"]))):
            energy("Colorless", x0 + pitch * i, y, r, canvas)


# A TAG TEAM's rule box: Alakazam ex's (frame.common_frame) says "takes 2 Prize cards"; a TAG TEAM GX made ex gives
# three, so its "2" is taken off (each row filled with the pill's own shade beside it) and a "3" set where it stood, in
# the face, size and place the "2" fits (fitted on the frame's own glyph), in the rule text's ink.
RULE_DIGIT_BOX = (539, 954, 552, 969)          # x0, y0, x1, y1 round the printed "2" (ink x 541-549, y 956-968)
RULE_SHADE_COLS = (520, 580)                   # the pill's light shade each row is filled from
RULE_DIGIT = dict(face=ts.BOLD, size=15.75, x=540.625, base=967.625, xscale=1.08)   # residual 4.4 of 65 px of ink
RULE_INK = np.array([24, 24, 24], np.float32)


def tag_team_rule(canvas):
    """The rule box's "2 Prize cards" made "3 Prize cards" (a TAG TEAM's three)."""
    x0, y0, x1, y1 = RULE_DIGIT_BOX
    region = canvas[y0:y1, RULE_SHADE_COLS[0]:RULE_SHADE_COLS[1], :3]
    light = luminance(region) > 170
    for i in range(y1 - y0):
        row = region[i][light[i]]
        if len(row):
            canvas[y0 + i, x0:x1, :3] = np.median(row, axis=0)
    with layers.kind("rule"):
        ts.stamp(canvas, ts.coverage([dict(text="3", **RULE_DIGIT)]), RULE_INK)


DOUBLE_STEP = (16.2, 5.2)          # px: the Double Rare's second star from its first
DOUBLE_LIFT = -1.1                 # px the second star sits above the mark's base line (below: negative)
DOUBLE_R = (8.3, 3.4)              # outer, inner radius: the pair's stars are a touch larger than a lone Rare's


def rarity_mark(symbol, x, y=980.5, scale=1.0):
    """Coverage of the rarity symbol(s) starting at x: 'common' circle, 'uncommon' diamond, 'rare' star,
    'double' two stars (Double Rare, as on ex). scale: their size against the ex cards'."""
    k = scale
    if symbol == "common":
        yy, xx = np.mgrid[:H, :W]
        return np.clip(5.6 * k - np.hypot(xx - (x + 6 * k), yy - y), 0, 1).astype(np.float32)
    if symbol == "uncommon":
        yy, xx = np.mgrid[:H, :W]
        return np.clip(6.8 * k - (np.abs(xx - (x + 6.5 * k)) + np.abs(yy - y)), 0, 1).astype(np.float32)
    if symbol == "double":
        # Double Rare prints two stars staggered, the second DOUBLE_STEP right and down of the first, slightly
        # overlapping (measured on SV and ME scans: sv03.5-003 213.7,976.8 -> 230.0,982.1; me01-003 211.9,974.6 ->
        # 228.1,979.8). A level pair was a blind judge's tell (2026-11-06).
        dx, dy = DOUBLE_STEP
        ro, ri = DOUBLE_R
        first = ts.star(x + 7 * k, y - (dy + DOUBLE_LIFT) * k, ro * k, ri * k)
        return np.maximum(first, ts.star(x + (7 + dx) * k, y - DOUBLE_LIFT * k, ro * k, ri * k))
    return ts.star(x + 7 * k, y, 7.6 * k, 3.1 * k)


# The Mega ex frame's rendering a GX takes (megaex.printing: me02 / me02.5 / me05's, the later sets').
MEGA_PRINTING = "b"


# The footer as the ex cards print it (Absol, Alakazam): the illustrator line, the card number after the set box,
# the rarity mark after the number ("*": every symbol; a symbol's own entry overrides it). Layouts measured apart
# pass their own (mecompose.FOOTER).
PROMO_GAP, PROMO_Y = 7.0, 976.5          # the Black Star promo mark: px after the number, its middle (svp-054)
FOOTER = {"illus": dict(size=15.5, xscale=0.97, x=46, base=953),
          "number": dict(gap=8.5, size=16.6, xscale=1.11, base=988),
          "rarity": {"*": dict(gap=6, base=980.5, scale=1.0)}}


def footer(canvas, card, white_text, rarity="double", shift=None, keyline=True, style=None):
    """shift: {part: (dx, dy)} moves the illustrator line ("illus"), the regulation mark and set code boxes
    ("boxes"), the card number ("number"), the rarity mark ("rarity") and the copyright line ("copyright") off where
    the Pokemon cards print them (Trainers: trainer.FOOTER_SHIFT). keyline: the illustrator, number and rarity in a
    keyline, as ex cards print them over their art; Mega Evolution regular cards and Trainers print none.
    style: FOOTER's parts, as another layout prints them ("copyright_face": the copyright line's face, a full art's
    heavier; a rarity entry's "ink" and the "copyright_ink" colour those
    marks; ACE SPEC prints a pink star and a darker line)."""
    with layers.kind("footer"):
        _footer(canvas, card, white_text, rarity, shift or {}, keyline, {**FOOTER, **(style or {})})


def _set_box(code):
    """Widths of the set code and "EN", and the right edge of the set box around them."""
    code_w = ts.text_width(code, ts.COND_BOLD, 19.5, 0.8)
    en_w = ts.text_width("EN", ts.COND_BOLD, 11.5, 0.85)
    return code_w, en_w, max(115.5, 73 + code_w + 1.5 + en_w + 3)


def footer_box_rects(reg_mark, set_code):
    """[(x0, y0, x1, y1, corner radius)] of the footer's regulation-mark and set boxes, where the Pokemon cards print
    them."""
    rects = []
    if reg_mark:
        rects.append((44.5, 960.5, 62.5, 987.5, 3))
    if set_code:
        rects.append((67.5, 960.5, _set_box(set_code)[2], 987.5, 3.2))
    return rects


def footer_boxes(reg_mark, set_code):
    """Coverage of the footer's regulation-mark and set boxes, where the Pokemon cards print them."""
    out = np.zeros((H, W), np.float32)
    for rect in footer_box_rects(reg_mark, set_code):
        out = np.maximum(out, ts.rounded_box(*rect))
    return out


def _footer(canvas, card, white_text, rarity, shift, keyline, style):
    ink, edge = (WHITE, DARK_KEYLINE) if white_text else (np.array(frame.DARK_INK, np.float32), LIGHT_KEYLINE)
    keyline = edge if keyline else None
    dark = np.array([38, 33, 38], np.float32)
    ix, iy = shift.get("illus", (0, 0))
    bx, by = shift.get("boxes", (0, 0))
    nx, ny = shift.get("number", (0, 0))
    rx, ry = shift.get("rarity", (0, 0))
    cx, cy = shift.get("copyright", (0, 0))
    illus, number = style["illus"], style["number"]
    mark = {**style["rarity"].get("*", {}), **style["rarity"].get(rarity, {})}
    if not (card.get("illustrator") or "").strip():     # a set read from TCG Live's card database (livedata) has none
        warnings.warn(f"{card.get('id', 'card')}: no illustrator known: the footer prints \"Illus.\" alone "
                      "(set the illustrator in the editor)")
    ts.stamp(canvas, ts.coverage([dict(text=f"Illus. {card['illustrator']}", face=ts.BOLD_ITALIC,
                                       size=illus["size"], x=illus["x"] + ix, base=illus["base"] + iy,
                                       xscale=illus["xscale"])]), ink, keyline)
    if card["reg_mark"]:
        ts.stamp(canvas, ts.rounded_box(44.5 + bx, 960.5 + by, 62.5 + bx, 987.5 + by, 3), dark)
        ts.stamp(canvas, ts.rounded_box(45.6 + bx, 961.6 + by, 61.4 + bx, 986.4 + by, 2.2), WHITE)
        ts.stamp(canvas, ts.coverage([dict(text=card["reg_mark"], face=ts.COND_BOLD, size=19.5, x=53.6 + bx,
                                           base=981 + by, anchor="c")]), dark)
    if card["set_code"]:
        code_w, en_w, box_x1 = _set_box(card["set_code"])
        ts.stamp(canvas, ts.rounded_box(67.5 + bx, 960.5 + by, box_x1 + bx, 987.5 + by, 3.2), dark)
        ts.stamp(canvas, ts.rounded_box(69.0 + bx, 962.0 + by, box_x1 - 1.5 + bx, 986.0 + by, 2.4), WHITE)
        ts.stamp(canvas, ts.rounded_box(70.2 + bx, 963.2 + by, box_x1 - 2.7 + bx, 984.8 + by, 1.8), [28, 24, 28])
        left = (67.5 + box_x1) / 2 - (code_w + 1.5 + en_w) / 2 + bx
        ts.stamp(canvas, ts.coverage([dict(text=card["set_code"], face=ts.COND_BOLD, size=19.5, x=left,
                                           base=981 + by, xscale=0.8),
                                      dict(text="EN", face=ts.COND_BOLD, size=11.5, x=left + code_w + 1.5,
                                           base=981 + by, xscale=0.85)]), WHITE)
        num_x = box_x1 + number["gap"]
    else:                                   # promos print no set code: the number follows the regulation mark
        num_x = 71.0 if card["reg_mark"] else 46.0
    ts.stamp(canvas, ts.coverage([dict(text=card["number"], face=ts.HEAVY_ITALIC, size=number["size"],
                                       x=num_x + nx, base=number["base"] + ny, xscale=number["xscale"])]),
             ink, keyline)
    num_right = num_x + ts.text_width(card["number"], ts.HEAVY_ITALIC, number["size"], number["xscale"])
    if rarity == "promo":                    # the Black Star promo mark, as svp-054 prints it after its number
        sprite, _ = frame.promo_mark()
        put_sprite(canvas, sprite, num_right + PROMO_GAP + rx, PROMO_Y + ry, snap=True)
    else:
        ts.stamp(canvas, rarity_mark(rarity, num_right + mark["gap"] + rx, mark["base"] + ry, mark["scale"]),
                 mark.get("ink", ink), keyline)
    ts.stamp(canvas, ts.coverage([dict(text=f"©{card['year']} Pokémon / Nintendo / Creatures / GAME FREAK",
                                       face=style.get("copyright_face", ts.REGULAR), size=12.6, x=367 + cx,
                                       base=1011 + cy, anchor="c")]),
             style.get("copyright_ink", COPYRIGHT_GREY))


def compose(card_id, opts, card=None, art=None, panel_contrast=None, min_tracking=None, popout=None):
    """-> (RGBA float32 733x1024, report dict). card: read_card's dict, possibly edited (default: read it).
    art: the card's art with its own frame and print taken off (default: the Sword & Shield V's, clean_art; an XY
    Pokemon-EX passes its own, xyex.clean_art). panel_contrast: see panel (default: frame.sv_panel's fit).
    min_tracking: break effect text as a paragraph no tighter than this (see text_block; default EX_MIN_TRACK).
    popout: (RGB, alpha) HxW of art set over the border, window bar and panel (not the rule box, the name bar or any
    words), as the art of an XY Pokemon-EX ran over its own frame, with the water a print of its type splashes round the panel and what lies behind the panel,
    at the share it shows through (xyex.compose_card)."""
    card = card or read_card(card_id)
    if opts.style == "border":          # a GX as printed, only its border made Mega Evolution's (gx.reborder)
        if card.get("old_frame") != "gx":
            raise SystemExit(f"{card_id}: the border style keeps a Pokemon-GX as printed; this card is not one")
        if edited(card, card_id):
            warnings.warn(f"{card_id}: the border style keeps the card as printed: edits are not shown")
        return gx.reborder(tcg.scan(card_id), tcg.card(card_id)["types"][0]), {"card": card, "style": "border"}
    if opts.style == "mega":            # a GX on the Mega Evolution era's Mega ex frame, its rule the Pokemon ex rule
        if card.get("old_frame") != "gx":
            raise SystemExit(f"{card_id}: the Mega ex frame style is for a Pokemon-GX; this card is not one")
        return mega_card(card_id, card, opts)
    art, clean_report = (art, None) if art is not None else clean_art(card_id)
    printed = (tcg.card(card_id).get("types") or [card["type"]])[0]
    if card["type"] != printed and card.get("old_frame", "v") == "v":
        art = swsh.retint(art, printed, card["type"])   # the V frame's gradient behind the text, in the new colour
    if card.get("old_frame") == "gx":   # its art as the GX printed it: moved down under the ex frame's under-bar
        if card.get("tag_team"):
            art = gx.put_banner(art.copy(), tcg.scan(card_id), 0)
        art = gx.shifted(art)
    prof = frame.profile(card["type"])
    hybrid = opts.style == "hybrid"
    if hybrid:
        canvas = art.copy()
    elif panel_contrast is None:
        canvas = frame.sv_panel(art, card["type"])                       # the prints' translucent panel
    else:                               # art made up under the panel (an XY Pokemon-EX's): brightness mapped
        canvas = panel(art, prof["gradient"], panel_contrast)
    if card.get("lost_zone"):           # the Lost Zone ribbons beside the art and under it, the frame set over them
        from . import lostzone
        lostzone.lay(canvas, "ex")

    common = frame.common_frame()
    fa = common[..., 3:4] / 255
    if hybrid:
        fa = fa.copy()
        fa[BAR_ROWS, 28:704] = 0                       # no window bar without a panel to divide from
    canvas[..., :3] = canvas[..., :3] * (1 - fa) + common[..., :3] * fa
    if popout is not None:                         # over the frame, under the rule box (it keeps its own rows)
        prgb, pa = popout
        pa = pa.copy()
        rule = (slice(RULE_ROWS[0], RULE_ROWS[1]), slice(RULE_COLS[0], RULE_COLS[1]))
        pa[rule] *= 1 - fa[rule][..., 0]
        canvas[..., :3] = canvas[..., :3] * (1 - pa[..., None]) + prgb * pa[..., None]
        with layers.kind("popout"):
            layers.record(pa)
    bar = frame.name_bar(card["type"])
    ba = bar[..., 3:4] / 255
    canvas[..., :3] = canvas[..., :3] * (1 - ba) + bar[..., :3] * ba
    with layers.kind("frame"):
        layers.record(np.maximum(fa, ba)[..., 0])
    canvas[..., 3] = tcg.scan(refs.ABSOL.card_id, refs.ABSOL.sha)[..., 3]     # rounded corners
    if card.get("dual"):                # a dual-type card's render on one of its types (dual.renders): both icons
        canvas = dual.bare(canvas, frame.type_ref(card["type"]).icon, NAME_ICON_CLEAR + 2)
        dual.draw_pair(canvas, card["dual"])
    else:
        name_icon(canvas, card["type"])
    if card.get("stage"):
        own = None
        if card.get("portrait_of"):            # a Stage GX: its old portrait box's picture, moved into the ring
            from . import mecompose
            own = lambda: mecompose.portrait_sprite(card)
        stage.draw(canvas, card, stage.EX, own=own, era="sv")
    if card.get("mega_rule"):
        megarule.draw(canvas, card)
    if card.get("tag_team"):
        tag_team_rule(canvas)

    name_xscale = name_bar_text(canvas, card, prof)
    white_text = hybrid or prof["light_text"]
    fill = WHITE if white_text else prof["ink"]
    edge = ART_EDGE if hybrid else None
    shrink = (text_block(canvas, card, fill, edge, min_tracking=EX_MIN_TRACK if min_tracking is None
                         else min_tracking) if opts.attacks else None)
    weakness_row(canvas, card, fill, edge)
    footer(canvas, card, white_text, rarity=card.get("rarity_mark", "double"))
    return canvas, {"card": card, "name_xscale": round(name_xscale, 3), "body_scale": shrink,
                    "art_detection": clean_report}


def mega_card(card_id, card, opts):
    """A GX on the Mega ex frame (megaex.compose_card): its art as the GX printed it (that frame's name bar ends where
    the GX's name does), no "Mega-Evolved form of" badge, the rule box re-lettered as the Pokemon ex rule (a TAG
    TEAM's: three Prize cards). -> (RGBA, report)."""
    from . import megaex
    art, clean_report = clean_art(card_id)
    if card.get("tag_team"):            # its banner tucked under this frame's (lower) under-bar
        art = gx.put_banner(art.copy(), tcg.scan(card_id), gx.MEGA_BANNER_DY)
    shown = card if opts.attacks else {**card, "abilities": [], "attacks": []}
    pic = None
    if card.get("stage") and card.get("portrait_of") and not card.get("portrait"):
        # the modern portrait of what it evolves from; with none (a fossil Item), the GX's own old portrait
        from . import mecompose
        pic = stage.find(card["evolves_from"], art_fallback=False) or mecompose.portrait_sprite(card)
    img = megaex.compose_card(shown, art, printed=MEGA_PRINTING, badge=False,
                              rule=("ex", 3 if card.get("tag_team") else 2), portrait=pic, clean=True)
    if card.get("dual"):                # a dual-type card's render on one of its types (dual.renders): both icons
        img = dual.bare(img)            # the frame's icon sits where the Mega Evolution frames have theirs
        dual.draw_pair(img, card["dual"])
    return img, {"card": card, "style": "mega", "art_detection": clean_report}
