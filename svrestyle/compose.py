"""Compose a Sword & Shield Basic V as a Scarlet & Violet ex card.

Card text comes from TCGdex. Layout constants were measured at 733x1024 on real SV scans: Absol ex (name bar,
attacks, weakness row), Paldean Clodsire ex (regional-form name), Mew ex and Chien-Pao ex (ability rows),
Wo-Chien ex (four-cost attacks, damage), Alakazam ex (footer, resistance).
"""
import re
import warnings
from dataclasses import dataclass

import cv2
import numpy as np

from . import cache, frame, layers, lifted, megarule, meframe, refs, stage, swsh, tcg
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
            "Fusion Strike", "Ice Rider", "Shadow Rider", "Dusk Mane", "Dawn Wings")

NAME_BASE, NAME_X, PREFIX_RATIO, NAME_SIZE, NAME_MAX_XSCALE, NAME_MIN_XSCALE = 78, 141, 0.62, 49.5, 0.89, 0.6
EX_LOGO_GAP, EX_LOGO_RIGHT_LIMIT = 5, 462
HP_SIZE, HP_XSCALE, HP_RIGHT, HP_BASE = 64.0, 0.86, 635, 85

ATK_FACE, ATK_SIZE, ATK_XSCALE, ATK_X = ts.COND_BOLD, 41.0, 0.885, 237
ABILITY_SIZE, ABILITY_XSCALE, ABILITY_X, BADGE_X = 39.5, 0.90, 238, 55
DMG_SIZE, DMG_XSCALE, DMG_RIGHT = 41.0, 0.80, 672
COST_X0, COST_PITCH, COST_R = 71, 44, 18.8
BODY_FACE, BODY_SIZE, BODY_X, BODY_FULL_W, BODY_TRACK = ts.MEDIUM, 24.9, 60, 615, 0.6
BODY_PITCH, NAME_TO_BODY, BLOCK_GAP, NAME_ROW_H = 29, 45, 51, 30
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
    style: str = "hybrid"        # "hybrid": no panel over the art; "panel": the SV translucent type panel
    attacks: bool = True         # False: no ability/attack block (names, text, costs, damage)


# ---------------------------------------------------------------- card data
def read_card(card_id):
    c = tcg.card(card_id)
    name = c.get("name", "")
    if c.get("category") != "Pokemon" or c.get("stage") != "Basic" or not name.endswith(" V"):
        raise SystemExit(f"{card_id} is {name!r} ({c.get('stage')}): only Sword & Shield Basic Pokemon V are supported")
    types = c.get("types") or []
    if not types or types[0] not in refs.TYPES:
        raise SystemExit(f"{card_id}: no Scarlet & Violet frame for type {types[:1]}")
    s = tcg.set_info(c["set"]["id"])
    official = (s.get("cardCount") or {}).get("official") or (c["set"].get("cardCount") or {}).get("official")
    local = c.get("localId", "")
    number = f"{int(local):0{len(str(official))}d}/{official}" if local.isdigit() and official else local
    base = name[:-2]
    prefix = next((p for p in PREFIXES if base.startswith(p + " ")), "")
    printed = lambda s: (s or "").replace("'", "’")      # TCGdex uses straight apostrophes; cards print ’
    for b in (c.get("abilities") or []) + (c.get("attacks") or []):
        b["effect"] = printed(b.get("effect"))
        b["name"] = printed(b.get("name"))
    return {
        "id": card_id, "type": types[0], "prefix": prefix, "name": base[len(prefix):].strip(), "hp": str(c.get("hp", "")),
        "abilities": c.get("abilities") or [], "attacks": c.get("attacks") or [],
        "weakness": (c.get("weaknesses") or [None])[0], "resistance": (c.get("resistances") or [None])[0],
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "reg_mark": c.get("regulationMark") or "", "set_code": ((s.get("abbreviation") or {}).get("official")
                                                              or s.get("tcgOnline") or "").upper(),
        "number": number, "year": (s.get("releaseDate") or "")[:4],
        "stage": 0, "evolves_from": "", "portrait": "",         # V cards are Basic; the editor can make them Stage
        "retype": True,                 # set on its type's frame: the editor can change the type (edit.retypes)
    }


def clean_art(card_id):
    """The card's art with the SWSH frame and text rebuilt; cached (LaMa takes ~15 s)."""
    out = cache.path("art", f"{card_id}.png")
    if out.exists():
        return load_rgba(out), None
    art, mask, report = swsh.clean(tcg.scan(card_id))
    save_rgba(art, out)
    return art, report


# ---------------------------------------------------------------- layers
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


def name_bar_text(canvas, card, prof, ex=True, name_right_limit=EX_LOGO_RIGHT_LIMIT, logo=None):
    """Name (regional prefix smaller), ex logo when ex, and HP. -> horizontal squeeze applied to the name.
    logo: (sprite, left x, right x) like frame.ex_logo(), which is the default."""
    ink = prof["ink"]
    edge = NAME_EDGE if prof["light_text"] else None
    logo, logo_left, logo_right = logo or frame.ex_logo()
    logo_room = (logo_right - logo_left) + EX_LOGO_GAP if ex else 0
    small = NAME_SIZE * PREFIX_RATIO
    gap = 8 if card["prefix"] else 0
    words = ts.text_width(card["prefix"], ts.BOLD, small) + ts.text_width(card["name"], ts.BOLD, NAME_SIZE)
    room = name_right_limit - logo_room - NAME_X - gap
    xscale = min(NAME_MAX_XSCALE, room / words)
    if xscale < NAME_MIN_XSCALE:
        warnings.warn(f"name {card['prefix']} {card['name']!r} squeezed to {xscale:.2f} width to fit the bar")
    x_big = NAME_X + ts.text_width(card["prefix"], ts.BOLD, small, xscale) + gap
    name_right = x_big + ts.text_width(card["name"], ts.BOLD, NAME_SIZE, xscale)
    with layers.kind("name"):
        ts.stamp(canvas, ts.coverage([
            dict(text=card["prefix"], face=ts.BOLD, size=small, x=NAME_X, base=NAME_BASE, xscale=xscale),
            dict(text=card["name"], face=ts.BOLD, size=NAME_SIZE, x=x_big, base=NAME_BASE, xscale=xscale),
        ]), ink, edge)
    if ex:
        ox, oy = logo[4]
        with layers.kind("logo"):
            put_sprite(canvas, logo, ox + name_right + EX_LOGO_GAP - logo_left, oy)   # same height as on Absol
    with layers.kind("hp"):
        ts.stamp(canvas, hp_coverage(card["hp"]), ink, edge)
    return xscale


def hp_coverage(hp):
    """The HP and its label: in the print's own figures, or Gill Sans when they could not be lifted."""
    figures = lifted.coverage("hp", hp)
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


def energy(type_name, cx, cy, r, canvas, kind="cost"):
    """A Mega Evolution energy icon ('cost' or 'name' style) of radius r, rim included, centred on (cx, cy)."""
    sprite, base_r = meframe.icon(type_name, kind)
    scale = r / base_r
    if abs(scale - 1) < 0.03:            # cost icons are drawn at their scanned size: paste them unresampled
        put_sprite(canvas, sprite, cx, cy, snap=True)
    else:
        put_sprite(canvas, sprite, cx, cy, scale=scale)


def energy_symbol(type_name, cx, base, size):
    """Coverage of an energy symbol in effect text, its gap centred on cx in a line of body text at size: the print's
    own symbol (lifted.py), else inline_energy."""
    printed = lifted.symbol(type_name, cx, base, size / BODY_SIZE)
    if printed is None and type_name in meframe.DERIVED and lifted.load("energy") is not None:
        from . import fairy                     # never printed: its symbol where the lifted ones sit
        shape, x, y = fairy.glyph(lifted.UP, size / BODY_SIZE)
        printed = lifted.render([(shape, cx * lifted.UP + x, base * lifted.UP + y)])
    if printed is not None:
        return printed
    return inline_energy(type_name, cx, base - ts.cap_height(BODY_FACE, size) / 2, size * INLINE_R)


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
    figures = lifted.coverage("damage", dmg, base=base)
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


def held_left(coverage, limit):
    """coverage moved left as far as its ink runs past x limit."""
    cols = np.nonzero(coverage.max(0) > 0.05)[0]
    over = int(np.ceil(cols[-1] + 1 - limit)) if len(cols) else 0
    if over <= 0:
        return coverage
    out = np.zeros_like(coverage)
    out[:, :-over] = coverage[:, over:]
    return out


def text_block(canvas, card, fill, edge, layout=sv_ex_layout, name_to_body=NAME_TO_BODY, fit_tracking=None,
               red_edge=None, cost_r=COST_R, cost_dy=COST_DY, symbol=None, body_size=BODY_SIZE, dmg_limit=None,
               min_tracking=None, dx=0, width=BODY_FULL_W):
    """Abilities then attacks, placed by layout(laid, pitch); body text shrinks until the layout fits.
    dx, width: the block moved right by dx and its text set width wide (an ACE SPEC panel, between its banners).
    min_tracking: break each text as a paragraph (typeset.compose_paragraph, no line tighter than this), a number
    staying with the word after it; default: line by line (typeset.justify, words joining while they fit_tracking).
    red_edge: keyline under the red Ability names (default: a white one when the text has an edge).
    symbol(type, centre x, baseline, body size): coverage of an energy symbol in effect text (energy_symbol).
    dmg_limit: x a damage's ink may not pass (a Trainer's narrower panel: "30+" moves left)."""
    symbol = symbol or energy_symbol
    blocks = [("ability", a) for a in card["abilities"]] + [("attack", a) for a in card["attacks"]]
    if not blocks:
        return None
    glued = ts.glue_numbers if min_tracking is not None else (lambda t: t)
    effects = [ts.energy_text(glued(b.get("effect") or "")) for _, b in blocks]   # (text with marks, symbol types)
    for k in SHRINK_STEPS:
        size, pitch = body_size * k, round(BODY_PITCH * k)
        laid = [(kind, b, (ts.justify(text, size, width, BODY_TRACK, fit_tracking) if min_tracking is None else
                           ts.compose_paragraph(text, size, width, BODY_TRACK, min_tracking)) if text else [])
                for (kind, b), (text, _) in zip(blocks, effects)]
        tops, fits = layout(laid, pitch)
        if fits:
            break
    else:
        warnings.warn(f"{card['id']}: abilities and attacks run taller than the panel holds")
    atk_cap = ts.cap_height(ATK_FACE, ATK_SIZE)
    body_cap = ts.cap_height(BODY_FACE, size)
    items, red_items, icons = [], [], []
    drawn = np.zeros((H, W), np.float32)            # set outside typeset: energy symbols, damage in lifted figures
    for (kind, b, lines), top, (_, types) in zip(laid, tops, effects):
        if kind == "ability":
            badge, (bw, bh) = frame.ability_badge()
            with layers.kind("badge"):
                put_sprite(canvas, badge, BADGE_X, top - 5)     # Chien-Pao: badge rim top 551, name cap top 556
            red_items.append(dict(text=b["name"], face=ATK_FACE, size=ABILITY_SIZE, x=ABILITY_X,
                                  base=top + ts.cap_height(ATK_FACE, ABILITY_SIZE), xscale=ABILITY_XSCALE))
        else:
            cost = b.get("cost") or []
            for i, t in enumerate(cost):
                icons.append((t, COST_X0 + dx + COST_PITCH * i, top + cost_dy))
            name_x = dx + (max(ATK_X, COST_X0 + COST_PITCH * (len(cost) - 1) + cost_r + 14) if cost else ATK_X)
            items.append(dict(text=b["name"], face=ATK_FACE, size=ATK_SIZE, x=name_x, base=top + atk_cap,
                              xscale=ATK_XSCALE))
            figures = damage_figures(b.get("damage"), top + atk_cap)
            if figures is not None:
                np.maximum(drawn, held_left(figures, dmg_limit) if dmg_limit else figures, out=drawn)
        body_top = top + name_to_body
        marked = iter(types)
        for i, (runs, tracking) in enumerate(lines):
            base, marks = body_top + i * pitch + body_cap, []
            items += ts.line_items(runs, tracking, size, BODY_X + dx, base, marks)
            for cx in marks:
                np.maximum(drawn, symbol(next(marked), cx, base, size), out=drawn)
    with layers.kind("text"):
        ts.stamp(canvas, np.maximum(ts.coverage(items), drawn), fill, edge)
    if red_items:
        with layers.kind("ability_name"):
            ts.stamp(canvas, ts.coverage(red_items), ABILITY_RED, red_edge or (LIGHT_KEYLINE if edge else None))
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
        weakness = lifted.coverage("weakness", value)
        if weakness is not None:
            printed.append(weakness)
        elif value.startswith("+"):                  # older cards: +20
            items.append(dict(text=value, **ROW_DIGITS, x=146))
        else:
            items += [dict(ROW_TIMES), dict(text=value.lstrip("×"), **ROW_DIGITS, x=163.5)]
    if card["resistance"]:
        value = card["resistance"].get("value", "-30").replace("−", "-")
        resistance = lifted.coverage("resistance", value)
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
    stars = ts.star(x + 7 * k, y, 7.6 * k, 3.1 * k)
    if symbol == "double":
        stars = np.maximum(stars, ts.star(x + 24 * k, y, 7.6 * k, 3.1 * k))
    return stars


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
    style: FOOTER's parts, as another layout prints them (a rarity entry's "ink" and the "copyright_ink" colour those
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
                                       face=ts.REGULAR, size=12.6, x=367 + cx, base=1011 + cy, anchor="c")]),
             style.get("copyright_ink", COPYRIGHT_GREY))


def compose(card_id, opts, card=None, art=None, panel_contrast=None, min_tracking=None, popout=None):
    """-> (RGBA float32 733x1024, report dict). card: read_card's dict, possibly edited (default: read it).
    art: the card's art with its own frame and print taken off (default: the Sword & Shield V's, clean_art; an XY
    Pokemon-EX passes its own, xyex.clean_art). panel_contrast: see panel (default: rank for rank). min_tracking:
    break effect text as a paragraph (see text_block; default: line by line). popout: (RGB, alpha) HxW of art set over
    the border, window bar and panel (not the rule box, the name bar or any words), as the art of an XY Pokemon-EX ran
    over its own frame, with the water a print of its type splashes round the panel and what lies behind the panel,
    at the share it shows through (xyex.compose_card)."""
    card = card or read_card(card_id)
    art, clean_report = (art, None) if art is not None else clean_art(card_id)
    printed = (tcg.card(card_id).get("types") or [card["type"]])[0]
    if card["type"] != printed:                  # the V frame's gradient behind the text, in the new type's colour
        art = swsh.retint(art, printed, card["type"])
    prof = frame.profile(card["type"])
    hybrid = opts.style == "hybrid"
    canvas = art.copy() if hybrid else panel(art, prof["gradient"], panel_contrast)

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
    name_icon(canvas, card["type"])
    if card.get("stage"):
        stage.draw(canvas, card, stage.EX)
    if card.get("mega_rule"):
        megarule.draw(canvas, card)

    name_xscale = name_bar_text(canvas, card, prof)
    white_text = hybrid or prof["light_text"]
    fill = WHITE if white_text else prof["ink"]
    edge = ART_EDGE if hybrid else None
    shrink = text_block(canvas, card, fill, edge, min_tracking=min_tracking) if opts.attacks else None
    weakness_row(canvas, card, fill, edge)
    footer(canvas, card, white_text, rarity=card.get("rarity_mark", "double"))
    return canvas, {"card": card, "name_xscale": round(name_xscale, 3), "body_scale": shrink,
                    "art_detection": clean_report}
