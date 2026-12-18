"""An XY Mega Evolution Pokemon-EX ("M Charizard-EX", TCGdex stage MEGA) restyled as the Mega Evolution era's Mega ex.

Every XY "M ... EX" print is a 5ban Graphics illustration over the whole card with the frame laid on it (measured as
the per-pixel spread of the 77 prints of XY Flashfire to Steam Siege, Generations and the XY promos): the name bar,
MEGA tab, the gold portrait disc in its silver piece and the "Evolves from" strip on top; the Mega Evolution rule
under a silver window bar across the middle; the attacks on a translucent panel of the type's colour below it; the
weakness row, the Pokemon-EX rule box and the footer at the bottom. The Mega Evolution era's Mega ex Double Rare is
the same kind of card (an illustration over the whole card, megaex.py), so the print's illustration is set on that
frame whole, in its place: what XY lays on it is taken off and rebuilt by LaMa.
- The top: the rows down to the strip's end (TOP_ROWS) and the tab, disc and its silver piece (DISC_BOX). A card with
  an Ancient Trait (Roaring Skies, Ancient Origins) prints it in a band under the strip, to TRAIT_ROWS.
- The Mega Evolution rule: its window bar and box (RULE_ROWS) sit at one place on most prints and 22 px lower on the
  Ancient Trait cards; found by matching the box every print shows alike (rule_template, from TEMPLATE_SOURCES).
- The attacks between that box and the bottom: their letters (dark ones; white on Darkness and Dragon, whose panels
  are dark), the strokes alone, so the panel between them stays for LaMa to go on from; the cost icons as circles on
  their slots.
- The bottom from BOTTOM down.
The art over the frame's pieces (5ban's illustrations reach over the name bar and the rule box here and there) goes
with them; the glow of the type's colour XY sets behind the attacks stays (no print shows the art under it). In the
hybrid style (the default, STYLES) XY's window bar is put back over it and the attacks set in XY's attack window
between the Mega ex frame's top and bottom; under the Mega ex panel ("panel") that glow leaves the lower half a flat
wash.

The card: "Mega <Name> ex" (Mega Charizard and Mega Mewtwo with their X or Y, FORMS), at the custom MEGA stage
(stage.MEGA: the simulator's homebrew Mega, which evolves from its named Pokemon, ends the turn and gives two Prize
cards), evolving from the Pokemon-EX the print names; the XY Mega Evolution rule set the Gen 9 way (megarule.py,
"mega_rule"), its rule box saying two Prize cards (exrule "mega"). A card made Stage 1 or 2 in the editor is a
Mega ex as Gen 9 prints it: three Prize cards, no rule panel unless asked. Ancient Traits stay as they print (TCGdex
lists them as abilities; Ancient Origins' with their names lost, TRAIT_NAMES), set by compose.text_block in the
trait's own colour, without the Ability badge.
Refused: Primal Reversion (Primal Kyogre and Groudon), Evolutions' retro-layout prints (xy12) and Classic Collection.
"""
import functools
import re
import warnings

import cv2
import numpy as np

from . import cache, inpaint, tcg
from .imaging import dilate, fill_holes, load_rgba, luminance, save_rgba

W, H = 733, 1024
ART_VERSION = 1                   # cleaned art is cached under this: bump when what is masked changes
NAME = re.compile(r"^M\s+(.+?)[\s-]+EX$")                 # "M Charizard EX", "M Manectric-EX"
PRIMAL = re.compile(r"^Primal\s+(.+?)[\s-]+EX$")
RETRO_SETS = ("xy12",)            # Evolutions: its M Pokemon-EX print a retro layout of their own
# The two Megas of Charizard and Mewtwo: XY names both "M Charizard-EX"; Gen 9 names them X and Y (the art tells:
# Wild Blaze and Heat Typhoon's black Charizard is X, Crimson Dive's orange one Y; Vanishing Strike's Mewtwo X,
# Psychic Infinity's Y).
FORMS = {"xy2-13": "Y", "xy2-107": "Y", "xy2-69": "X", "xy2-108": "X", "g1-12": "X",
         "xy8-63": "X", "xy8-159": "X", "xy8-64": "Y", "xy8-160": "Y"}
# Ancient Origins' Ancient Traits come from TCGdex as "{title}:" (the trait's name lost; its text starts "{title}: ").
TRAIT_NAMES = {"xy7-8": "θ Stop", "xy7-85": "θ Stop", "xy7-43": "θ Double", "xy7-92": "θ Double", "xy7-98": "θ Max"}

# ---------------------------------------------------------------- the XY frame (733x1024)
TOP_ROWS, TRAIT_ROWS = 123, 176   # the name bar, HP, strip (to 118); an Ancient Trait's band (to 171)
DISC_BOX = (0, 0, 150, 210)       # x0, y0, x1, y1: the MEGA tab, the gold disc and the silver piece round it
RULE_ROWS = (548, 703)            # the Mega Evolution rule's window bar (from 552) and box (to 692, its shadow 698)
TRAIT_DY = 22                     # px an Ancient Trait card sets it lower (22-23 on the 8 prints)
BOTTOM = 855                      # the weakness row's rule (866), the Pokemon-EX rule box (862) and all below
TEXT_X = (30, 705)
# The rule box as every print shows it: rows RULE_TEMPLATE of TEMPLATE_SOURCES (median luminance, weight where they
# agree within RULE_AGREE), matched from RULE_SEARCH px off its usual place; RMS over RULE_MATCH: not found (the 72
# prints of this layout: 2-53, art reaching over the box the most; Evolutions' retro layout: 91 and more).
RULE_TEMPLATE, RULE_TEMPLATE_X = (600, 692), (30, 704)
RULE_SEARCH, RULE_MATCH, RULE_AGREE = (-20, 50), 70.0, 20.0
RULE_VERSION = 1
TEMPLATE_SOURCES = ("xy1-2", "xy1-30", "xy2-13", "xy2-69", "xy3-55", "xy4-24", "xy5-156", "xy6-102", "xy7-88",
                    "xy8-64", "xy8-154", "xy8-156", "xy8-160", "xy9-115", "xy9-120", "xy10-118", "xy10-121",
                    "xy11-79", "xy11-109", "xy11-112", "xyp-XY86")
# Attack text: letters (core under DARK_CORE, or over LIGHT_CORE on the dark panels of LIGHT_TEXT types) standing
# CONTRAST levels off their surroundings (STROKE_BOX px), no thicker than STROKE_MAX px; a row with ROW_MIN of them is
# text, rows of it STROKE_GAP apart a line (BAND_MIN_H rows, BAND_MIN_PX letter px at least). The letters are grown
# GLYPH_GROW px (anti-aliasing; a white letter's dark edge), their counters closed up to COUNTER_PX.
LIGHT_TEXT = ("Darkness", "Dragon")
DARK_CORE, LIGHT_CORE, CONTRAST, STROKE_BOX, STROKE_MAX = 80, 185, 70, 15, 9
ROW_MIN, STROKE_GAP, BAND_MIN_H, BAND_MIN_PX = 6, 3, 6, 60
GLYPH_GROW = {False: 2, True: 3}
COUNTER_PX = 60
# A line of dark text is masked as its box (LINE_PAD px round its letters): the light glow round XY's letters is
# lighter than further off, and LaMa carried that on into rows of letter-shaped smudges where only the letters were
# masked. White text on the dark panels keeps to its strokes: their stars run its lines together, and a box over
# them all left LaMa a hole it filled grey. Lines are the bands from the top: as many as the card's text runs to (1 for an attack's name and cost, a
# line per LINE_CHARS of its text, rounded up), then any further band with LINE_LETTERS letter-sized marks (LETTER_H
# tall, LETTER_W wide at most) in it; the rest are the art's own lines (outlined shapes, a panel's stars).
LINE_PAD, LINE_CHARS, LINE_LETTERS, LETTER_H, LETTER_W = 3, 58, 15, (4, 34), 40
# A line's words: inside TEXT_MARGIN (XY sets its text from x 58-66 to 697), marks no more than WORD_GAP apart (a
# word space is about 9 px), their tops and bottoms gathered within ROW_WINDOW px (DESCENDER more below); a name
# line NAME_HALF px either side of its icons' centres (the bold name runs 714-744 round icons at 728.5).
TEXT_MARGIN, WORD_GAP, ROW_WINDOW, DESCENDER, NAME_HALF = (55, 700), 60, 10, 8, 20
# Cost icons: circles on fixed slots left of the attack's name (fitted on 6 prints: x 76.5 + 40.5 i, r 18.5).
SLOT_X0, SLOT_PITCH, SLOTS, SLOT_TOL = 76.5, 40.5, 5, 6
ICON_R, ICON_GROW, ICON_ROWS = (13, 24), 4, 14
# The Mega ex frame's rendering the card takes (megaex.printing: me02 / me02.5 / me05's, the later sets').
PRINTING = "b"
# Where the attacks go: "hybrid" (the default) is the two frames together: the Mega ex frame's top and bottom with
# XY's own attack window between them, its silver window bar (WINDOW_BAR: the capsule and the silver base under it,
# put back as printed over the cleaned art) and the glow of the type's colour under it, the Mega Evolution rule box
# gone from it (LaMa) and the attacks set in it (window_layout), in XY's own ink for that glow: dark (the frame's
# DARK_INK) on the light glows, white with a dark keyline on the dark ones (LIGHT_TEXT: Darkness, Dragon). "panel":
# the Mega ex Double Rare's own window bar and translucent panel over the art (over XY's glow the lower half reads
# a flat wash). (The user's calls, 2026-11-17: the panel "way too empty"; the window taken off as well, "the attack
# window is just getting erased".)
STYLES = ("hybrid", "panel")
WINDOW_BAR = (548, 600)           # rows put back as printed: art, then the bar from 556 to 599 (an Ancient Trait
#                                   card's from dy lower, put here: its trait goes to the attacks, its band is gone)
WINDOW_TEXT = (608, 862)          # rows the attacks are centred in: under the bar, to the Mega ex frame's band
MIN_GAP = 36                      # px the blocks' gap (megaex.BLOCK_GAP) may close to before the text is set smaller


# ---------------------------------------------------------------- card data
def takes_name(name):
    """Whether a card named so is for this layout (or refused by it with its reason): "M ... EX", "Primal ... EX"."""
    name = str(name or "").strip()
    return bool(NAME.match(name) or PRIMAL.match(name))


def is_xy_mega(record):
    """Whether a TCGdex record is an XY Mega Evolution Pokemon-EX (stage MEGA, "M <Name> EX")."""
    return record.get("category") == "Pokemon" and record.get("stage") == "MEGA" \
        and bool(NAME.match((record.get("name") or "").strip()))


def species(name):
    """'M Charizard EX' / 'M Manectric-EX' -> 'Charizard' / 'Manectric'."""
    m = NAME.match(str(name or "").strip())
    return m.group(1).strip() if m else str(name or "").strip()


def _printed(text):
    return (text or "").replace("'", "’")      # TCGdex's straight apostrophe; cards print ’


def _abilities(card_id, record):
    """The card's abilities as printed: Ancient Traits with the names TCGdex lost put back (TRAIT_NAMES)."""
    out = []
    for a in record.get("abilities") or []:
        a = dict(a)
        if "{title}" in (a.get("name") or "") or "{title}" in (a.get("effect") or ""):
            name = TRAIT_NAMES.get(card_id)
            if not name:
                warnings.warn(f"{card_id}: TCGdex gives this card's Ancient Trait without its name (set it in the "
                              "editor)")
            a["name"] = name or ""
            a["effect"] = re.sub(r"^\s*\{title\}:?\s*", "", a.get("effect") or "")
        a["name"], a["effect"] = _printed(a.get("name")), _printed(a.get("effect"))
        out.append(a)
    return out


def refusal(card_id, record):
    """Why this layout does not take the card, or None."""
    name = (record.get("name") or "").strip()
    if PRIMAL.match(name):
        return (f"{card_id} is {name!r}, a Primal Reversion: Gen 9 prints no Primal Pokemon (only Mega Evolution "
                f"Pokemon-EX are restyled as Mega ex)")
    if not is_xy_mega(record):
        return f"{card_id} is {name!r} ({record.get('stage')}): only XY Mega Evolution Pokemon-EX (M ... EX)"
    set_id = (record.get("set") or {}).get("id", "")
    if set_id in tcg.CLASSIC_SETS:
        return f"{card_id} is {name!r}, a Classic Collection reprint: restyle the card it reprints"
    if set_id in RETRO_SETS:
        return (f"{card_id} is {name!r} in Evolutions' retro layout, which is not read yet: restyle its XY print "
                f"(M Charizard-EX xy2-13, M Venusaur-EX xy1-2, M Blastoise-EX xy1-30)")
    return None


def read_card(card_id):
    from . import fairy, mecompose, megaretype, stage
    c = tcg.card(card_id)
    why = refusal(card_id, c)
    if why:
        raise SystemExit(why)
    types = c.get("types") or []
    if not types or types[0] not in megaretype.TYPES:
        raise SystemExit(f"{card_id}: no Mega ex frame for type {types[:1]}")
    if types[0] in megaretype.DERIVED and not fairy.available():
        raise SystemExit(f"{card_id}: a {types[0]} card's Mega ex frame is made from the Pokemon TCG Live extract "
                         "(--tcglive DIR or SVRESTYLE_TCGLIVE)")
    s = tcg.set_info(c["set"]["id"])
    official = (s.get("cardCount") or {}).get("official") or (c["set"].get("cardCount") or {}).get("official")
    base = species(c["name"])
    form = FORMS.get(card_id)
    attacks = [dict(a, name=_printed(a.get("name")), effect=_printed(a.get("effect"))) for a in c.get("attacks") or []]
    card = {
        "id": card_id, "family": "ex", "type": types[0], "prefix": "",
        "name": f"Mega {base}" + (f" {form}" if form else ""), "hp": str(c.get("hp", "")),
        "abilities": _abilities(card_id, c), "attacks": attacks,
        "weakness": (c.get("weaknesses") or [None])[0], "resistance": (c.get("resistances") or [None])[0],
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "reg_mark": c.get("regulationMark") or "", "set_code": mecompose.set_code(c["set"]["id"], s),
        "number": mecompose.card_number(c.get("localId", ""), official, s),
        "year": (s.get("releaseDate") or "")[:4],
        "stage": stage.MEGA, "evolves_from": _printed(c.get("evolveFrom")) or f"{base}-EX", "portrait": "",
        "mega_rule": True,          # the XY Mega Evolution rule, set as Gen 9 sets a play rule (megarule.py)
        "retype": True,             # set on its type's frame: the editor can change the type (edit.retypes)
        "old_frame": "xymega",
    }
    if len(types) > 1 and types[1] in megaretype.TYPES and types[1] != types[0]:
        card["type2"] = types[1]    # Steam Siege's dual-type Megas (M Steelix-EX, M Gardevoir-EX): dual.py
    return card


def edited(card, card_id):
    """Whether card differs from the card as printed (read_card's)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return card != read_card(card_id)


# ---------------------------------------------------------------- the XY frame
def frame_mask(trait=False, dy=0):
    """What the XY frame covers whatever the card prints in it: top, Ancient Trait band, rule unit, bottom."""
    m = np.zeros((H, W), bool)
    m[:TRAIT_ROWS if trait else TOP_ROWS] = True
    x0, y0, x1, y1 = DISC_BOX
    m[y0:y1, x0:x1] = True
    m[max(0, RULE_ROWS[0] + dy):RULE_ROWS[1] + dy] = True
    m[BOTTOM:] = True
    return m


@functools.lru_cache(maxsize=1)
def rule_template():
    """(luminance, weight) over RULE_TEMPLATE x RULE_TEMPLATE_X: the Mega Evolution rule box as TEMPLATE_SOURCES
    print it (their median; weight 1 where they agree within RULE_AGREE levels). Built once, cached."""
    out = cache.path("assets", f"xymega-rule-v{RULE_VERSION}.png")
    if out.exists():
        img = load_rgba(out)
        return img[..., 0], img[..., 3] / 255
    (y0, y1), (x0, x1) = RULE_TEMPLATE, RULE_TEMPLATE_X
    stack = []
    for cid in TEMPLATE_SOURCES:
        try:
            stack.append(luminance(np.clip(tcg.scan(cid)[y0:y1, x0:x1, :3], 0, 255)))
        except (cache.DownloadError, ValueError, OSError):        # a missing scan is skipped
            continue
    if len(stack) < 5:
        raise SystemExit("too few XY Mega prints for the Mega Evolution rule's template: check the network or the "
                         "TCG Live extract")
    st = np.stack(stack)
    med = np.median(st, 0)
    agree = (np.median(np.abs(st - med), 0) < RULE_AGREE).astype(np.float32)
    save_rgba(np.dstack([med, med, med, agree * 255]), out)
    return med.astype(np.float32), agree


def find_rule(rgb, trait=False):
    """-> (px the print's Mega Evolution rule sits below its usual place, RMS difference from the template). The
    usual place for the card's kind (an Ancient Trait card's: TRAIT_DY lower) when nothing matches, with a warning."""
    tmpl, wt = rule_template()
    (y0, y1), (x0, x1) = RULE_TEMPLATE, RULE_TEMPLATE_X
    L = luminance(np.clip(rgb, 0, 255))
    best = None
    for dy in range(RULE_SEARCH[0], RULE_SEARCH[1] + 1):
        win = L[y0 + dy:y1 + dy, x0:x1]
        if win.shape != tmpl.shape:
            continue
        d = float(np.sqrt((((win - tmpl) ** 2) * wt).sum() / wt.sum()))
        if best is None or d < best[0]:
            best = (d, dy)
    if best is None or best[0] > RULE_MATCH:
        guess = TRAIT_DY if trait else 0
        warnings.warn(f"Mega Evolution rule box not found (best match {best[0] if best else 'none'}): masked where "
                      f"{'Ancient Trait cards print' if trait else 'the XY Megas print'} it")
        return guess, best[0] if best else None
    return best[1], best[0]


def strokes(rgb, top, bottom, light):
    """bool HxW: thin letters of the given polarity (light: white letters) between rows top and bottom."""
    L = luminance(np.clip(rgb, 0, 255)).astype(np.float32)
    k = np.ones((STROKE_BOX, STROKE_BOX), np.uint8)
    if light:
        core = (L > LIGHT_CORE) & (L - cv2.erode(L, k) > CONTRAST)
    else:
        core = (L < DARK_CORE) & (cv2.dilate(L, k) - L > CONTRAST)
    zone = np.zeros_like(core)
    zone[top:bottom, TEXT_X[0]:TEXT_X[1]] = True
    core &= zone
    blob = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (STROKE_MAX, STROKE_MAX))
    thick = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, blob) > 0
    return core & ~dilate(thick, 2)          # what an opening keeps is art thicker than a stroke (and its rim)


def text_bands(letters, top, bottom):
    """[(y0, y1)] of the rows of text: rows with ROW_MIN letter px, joined across gaps up to STROKE_GAP rows."""
    rows = letters.sum(1) >= ROW_MIN
    bands, y = [], top
    while y < bottom:
        if not rows[y]:
            y += 1
            continue
        start = y
        while y < bottom and (rows[y] or rows[y:y + STROKE_GAP + 1].any()):
            y += 1
        if y - start >= BAND_MIN_H and letters[start:y].sum() >= BAND_MIN_PX:
            bands.append((start, y))
    return bands


def expected_lines(record):
    """About how many lines the attacks' text runs to on the print: a name line each, a line per LINE_CHARS of text."""
    return sum(1 + -(-len(a.get("effect") or "") // LINE_CHARS) for a in record.get("attacks") or [])


def _marks(letters, b0, b1):
    """[(x, y, w, h)] of the letter-sized marks (LETTER_H, LETTER_W) in rows b0..b1, inside TEXT_MARGIN, by x."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(letters[b0:b1].astype(np.uint8), connectivity=8)
    return sorted((int(s[0]), int(s[1]) + b0, int(s[2]), int(s[3])) for s in stats[1:]
                  if LETTER_H[0] <= s[3] <= LETTER_H[1] and s[2] <= LETTER_W
                  and TEXT_MARGIN[0] <= s[0] and s[0] + s[2] <= TEXT_MARGIN[1])


def text_kept(letters, bands, record):
    """The bands of text: the first expected_lines(record) of them, then those with LINE_LETTERS letter-sized marks
    (the rest are the art's own lines: outlined shapes, a panel's stars)."""
    return [(b0, b1) for i, (b0, b1) in enumerate(bands)
            if (n := len(_marks(letters, b0, b1))) and (i < expected_lines(record) or n >= LINE_LETTERS)]


def text_lines(letters, bands, record, names=()):
    """[(x0, y0, x1, y1)] of the lines of text in bands (text_kept's; see LINE_PAD's note). A body line is its words: its rows where most marks' tops
    and bottoms gather (ROW_WINDOW px windows; descenders DESCENDER px lower), only the marks inside those rows and the
    text's margins (TEXT_MARGIN: the art at the card's edges left out), from the first on as long as each lies within
    WORD_GAP of the one before (art further along the row, or crossing it, is not the line's). An attack's name line (a
    band holding one of names: the cost icons' centres) is NAME_HALF rows either side of its icons, from its first mark
    to its last (its damage)."""
    lines = []
    for b0, b1 in bands:
        marks = _marks(letters, b0, b1)
        if not marks:
            continue
        icon = next((y for y in names if b0 - ICON_ROWS <= y <= b1 + ICON_ROWS), None)
        if icon is not None:
            lines.append((marks[0][0], round(icon - NAME_HALF), max(m[0] + m[2] for m in marks), round(icon + NAME_HALF)))
            continue
        top = _gathered([m[1] for m in marks])
        base = _gathered([m[1] + m[3] for m in marks], last=True)
        if base <= top:
            continue
        aligned = [m for m in marks if m[1] >= top - 3 and m[1] + m[3] <= base + DESCENDER]
        if not aligned:
            continue
        run = aligned[:1]
        for m in aligned[1:]:
            if m[0] - (run[-1][0] + run[-1][2]) > WORD_GAP:
                break
            run.append(m)
        lines.append((run[0][0], top, max(m[0] + m[2] for m in run),
                      max(m[1] + m[3] for m in run)))
    return lines


def _gathered(values, last=False):
    """The low end (last: the high end) of the ROW_WINDOW px window holding most of values."""
    v = np.sort(np.asarray(values))
    counts = [np.sum((v >= x) & (v < x + ROW_WINDOW)) for x in v]
    x = v[int(np.argmax(counts))]
    inside = v[(v >= x) & (v < x + ROW_WINDOW)]
    return int(inside.max() if last else inside.min())


def find_icons(rgb, bands, top, bottom):
    """[(x, y, r)]: the cost icons, circles on their slots on a text band's rows."""
    gray = cv2.GaussianBlur(cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), (5, 5), 1)
    x0, x1 = 35, int(SLOT_X0 + SLOT_PITCH * SLOTS)
    found = cv2.HoughCircles(gray[top:bottom, x0:x1], cv2.HOUGH_GRADIENT, dp=1, minDist=30, param1=80, param2=18,
                             minRadius=ICON_R[0], maxRadius=ICON_R[1])
    icons = []
    for cx, cy, r in ([] if found is None else found[0]):
        cx, cy = float(cx) + x0, float(cy) + top
        slot = round((cx - SLOT_X0) / SLOT_PITCH)
        on_slot = 0 <= slot < SLOTS and abs(cx - (SLOT_X0 + slot * SLOT_PITCH)) <= SLOT_TOL
        if on_slot and any(b0 - ICON_ROWS <= cy <= b1 + ICON_ROWS for b0, b1 in bands):
            icons.append((cx, cy, float(r)))
    return icons


def is_trait_card(record):
    """Whether the print sets an Ancient Trait under its strip (TCGdex lists it as an ability)."""
    return any((a.get("type") or "") != "Ability" or "{title}" in (a.get("name") or "")
               for a in record.get("abilities") or [])


def text_mask(rgba, record):
    """Everything to rebuild on an XY Mega print (record: its TCGdex record): the frame, the rule unit where it is,
    the attacks' letters and cost icons. -> (mask, report)."""
    rgb = rgba[..., :3]
    trait = is_trait_card(record)
    dy, match = find_rule(rgb, trait)
    light = ((record.get("types") or [""])[0]) in LIGHT_TEXT
    top, bottom = RULE_ROWS[1] + dy, BOTTOM
    letters = strokes(rgb, top, bottom, light)
    bands = text_bands(letters, top, bottom)
    icons = find_icons(rgb, bands, top, bottom)
    kept = text_kept(letters, bands, record)
    lines = [] if light else text_lines(letters, kept, record, [y for _, y, _ in icons])
    glyphs = np.zeros((H, W), bool)
    for b0, b1 in kept:                 # every letter of the text's bands, whatever its line's box takes
        glyphs[b0 - 2:b1 + 2] |= letters[b0 - 2:b1 + 2]
    for x0, y0, x1, y1 in lines:        # dark text: its lines' boxes too (white letters on the dark panels: their
        glyphs[max(top, y0 - LINE_PAD):y1 + LINE_PAD, max(0, x0 - LINE_PAD):x1 + LINE_PAD] = True   # strokes alone)
    glyphs = fill_holes(dilate(glyphs, GLYPH_GROW[light]), COUNTER_PX)
    mask = frame_mask(trait, dy) | glyphs
    yy, xx = np.mgrid[0:H, 0:W]
    for cx, cy, r in icons:
        mask |= np.hypot(xx - cx, yy - cy) <= r + ICON_GROW          # the icon and its rim
    report = {"rule_dy": dy, "rule_match": None if match is None else round(match, 1), "trait": trait,
              "light_text": light, "bands": kept, "lines": lines,
              "icons": [tuple(round(v, 1) for v in i) for i in icons]}
    return mask, report


def clean(rgba, record):
    """XY Mega scan (733x1024 RGBA float) and its TCGdex record -> (the illustration with the XY frame and text
    rebuilt by LaMa, the mask, a report of what was found)."""
    mask, report = text_mask(rgba, record)
    return inpaint.inpaint(rgba, mask), mask, report


def clean_art(card_id):
    """The card's illustration, cleaned (cached: LaMa takes ~15 s). -> (RGBA, report or None when cached)."""
    out = cache.path("art", f"xymega-v{ART_VERSION}-{card_id}.png")
    if out.exists():
        return load_rgba(out), None
    art, _, report = clean(tcg.scan(card_id), tcg.card(card_id))
    save_rgba(art, out)
    return art, report


# ---------------------------------------------------------------- the art graded toward the Gen 9 prints
# 5ban's XY Mega art against its Mega Evolution era Mega ex art (the art windows, GRADE_BOX, of TEMPLATE_SOURCES and of
# the me01-me05 Mega ex Double Rares): about as bright in the middle (median L 135 against 142) but deeper in the
# shadows (5th percentile 11 against 21) and its colours about a fifth weaker. The user found the art "doesn't fit
# with the brighter style of the modern cards" (2026-11-17): its lightness and chroma (LAB) are mapped onto the Gen 9
# prints' by their quantiles, the shadows then lifted (GRADE_LIFT, a gamma) and the colour raised (GRADE_SAT).
GRADE_VERSION = 1
GRADE_BOX = (40, 130, 690, 470)             # x0, y0, x1, y1: the art window below the strip, above the panel
GRADE_LIFT, GRADE_SAT = 0.12, 1.15
GRADE_QS = np.linspace(0, 100, 101)


def _lab_samples(ids):
    """(lightness, chroma) samples of the cards' art windows (GRADE_BOX), LAB 0-255."""
    x0, y0, x1, y1 = GRADE_BOX
    ls, cs = [], []
    for cid in ids:
        try:
            u8 = np.clip(tcg.scan(cid)[y0:y1, x0:x1, :3], 0, 255).astype(np.uint8)
        except (cache.DownloadError, ValueError, OSError):           # a missing scan is skipped
            continue
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        ls.append(lab[..., 0].ravel()[::5])
        cs.append(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128).ravel()[::5])
    if len(ls) < 5:
        raise SystemExit("too few prints to grade the XY art by: check the network or the TCG Live extract")
    return np.concatenate(ls), np.concatenate(cs)


@functools.lru_cache(maxsize=1)
def grade_maps():
    """(XY lightness, Gen 9 lightness, XY chroma, Gen 9 chroma) quantiles (GRADE_QS), built once and cached."""
    out = cache.path("assets", f"xymega-grade-v{GRADE_VERSION}.npz")
    if not out.exists():
        from . import megaretype
        gen9 = [c for ids in megaretype.SOURCES.values() for c in ids if c.startswith("me0")]
        (xl, xc), (gl, gc) = _lab_samples(TEMPLATE_SOURCES), _lab_samples(gen9)
        np.savez(out, **{k: np.percentile(v, GRADE_QS) for k, v in (("xl", xl), ("gl", gl), ("xc", xc), ("gc", gc))})
    d = np.load(out)
    return d["xl"], d["gl"], d["xc"], d["gc"]


def grade(rgb):
    """rgb (HxWx3, 0-255) graded toward the Gen 9 prints (see GRADE_VERSION's note): float32."""
    xl, gl, xc, gc = grade_maps()
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    light = 255 * (np.interp(lab[..., 0], xl, gl) / 255) ** (1 - GRADE_LIFT)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    chroma = np.hypot(a, b)
    k = np.where(chroma > 1e-3, np.interp(chroma, xc, gc) * GRADE_SAT / np.maximum(chroma, 1e-3), 1.0)
    out = np.dstack([light, 128 + a * k, 128 + b * k])
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)


# ---------------------------------------------------------------- the card
def rule_of(card):
    """The rule box: a MEGA-stage card's (the simulator's homebrew Mega: two Prize cards) says 2, re-lettered
    (exrule "mega"); else as the Mega ex prints it (three)."""
    from . import stage
    return ("mega", 2) if card.get("stage") == stage.MEGA else None


def hybrid_ink(card):
    """(fill, keyline) of the hybrid's abilities and attacks: XY's ink for the print's glow (STYLES' note). The glow
    is the print's: it follows the printed type, not an edited one."""
    from . import compose, frame
    if ((tcg.card(card["id"]).get("types") or [""])[0]) in LIGHT_TEXT:
        return compose.WHITE.copy(), compose.ART_EDGE
    return np.array(frame.DARK_INK, np.float32), None


def with_window(art, scan, dy):
    """art (the cleaned illustration) with XY's window bar put back as printed: the print's WINDOW_BAR rows (dy
    lower on it) at WINDOW_BAR."""
    out = art.copy()
    y0, y1 = WINDOW_BAR
    out[y0:y1, :, :3] = scan[y0 + dy:y1 + dy, :, :3]
    return out


def window_layout():
    """layout(laid, pitch) -> (each block's name cap top, whether it fits) for compose.text_block: the blocks stacked
    as the Mega ex prints stack them (megaex.BLOCK_GAP; down to MIN_GAP where the window is short of room), centred in
    XY's attack window (WINDOW_TEXT), their last line counted to its descenders (LAST_LINE)."""
    from . import compose, megaex
    top, bottom = WINDOW_TEXT

    def layout(laid, pitch):
        heights = [(compose.NAME_TO_BODY + pitch * (len(lines) - 1)) if lines else compose.NAME_ROW_H
                   for _, _, lines in laid]
        gaps = len(laid) - 1
        room = bottom - top - sum(heights) - LAST_LINE
        gap = megaex.BLOCK_GAP if not gaps else max(MIN_GAP, min(megaex.BLOCK_GAP, room / gaps))
        span = sum(heights) + gap * gaps + LAST_LINE
        y = (top + bottom - span) / 2
        tops = []
        for h in heights:
            tops.append(round(y))
            y += h + gap
        return tops, top <= tops[0] and tops[0] + span <= bottom + 0.5

    return layout


LAST_LINE = 24                    # px from a block's last line's top to its descenders (body text, 24.9 px)


def compose_card(card_id, card=None, attacks=True, style="hybrid"):
    """-> (RGBA float32 733x1024, report). card: read_card's dict, possibly edited (default: read it); style: STYLES."""
    from . import dual, megaex, megarule, stage
    if style not in STYLES:
        raise SystemExit(f"{card_id}: an XY Mega takes the style {' or '.join(STYLES)}, not {style!r}")
    card = card or read_card(card_id)
    art, clean_report = clean_art(card_id)
    art = art.copy()
    art[..., :3] = grade(art[..., :3])                    # the Gen 9 prints' brighter look (XY's bar stays as printed)
    shown = card if attacks else {**card, "abilities": [], "attacks": []}
    hybrid, layout = style == "hybrid", None
    if hybrid:                          # XY's own attack window: its bar as printed, the attacks set under it
        scan, record = tcg.scan(card_id), tcg.card(card_id)
        dy, _ = find_rule(scan[..., :3], is_trait_card(record))
        art, layout = with_window(art, scan, dy), window_layout()
    img = megaex.compose_card(shown, art, printed=PRINTING, badge=True, rule=rule_of(card), clean=True,
                              hybrid=hybrid, text_ink=hybrid_ink(card) if hybrid else None, layout=layout)
    if card.get("stage") in stage.TAB_WORDS:              # the frame's STAGE 1 tab made MEGA (or TERA)
        stage.set_mega(img, stage.TAB_WORDS[card["stage"]])
    if card.get("mega_rule"):                             # under the badge megaex set, which stays on top
        megarule.draw(img, card, printed_badge=True)
    if card.get("dual"):                # a dual-type card's render on one of its types (dual.renders): both icons
        img = dual.bare(img)            # the frame's icon sits where the Mega Evolution frames have theirs
        dual.draw_pair(img, card["dual"])
    return img, {"card": card, "style": style, "art_detection": clean_report}


def render(card_id, card=None, attacks=True, style="hybrid"):
    """compose_card, a dual-type card (card["type2"]: Steam Siege's M Steelix-EX and M Gardevoir-EX as printed) set
    on each of its types and the two put together along XY's slant (dual.py). -> (RGBA, report)."""
    from . import dual
    card = card or read_card(card_id)
    if not dual.types(card):
        return compose_card(card_id, card, attacks, style)
    (first, report), (second, _) = (compose_card(card_id, c, attacks, style) for c in dual.renders(card))
    return dual.blend(first, second), {**report, "card": card}
