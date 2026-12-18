"""A Sword & Shield Pokemon V kept as printed and edited in place. The editor restyles a Pokemon V as a Scarlet &
Violet ex (compose.py) unless its "Keep it a Pokémon V" switch is on ("keep_v": edit.apply hands the card to this
module), which edits it on its own print the way vmaxedit.py edits a VMAX: its name and HP, type, abilities and
attacks (cost, name, damage, text), weakness, resistance and retreat. Only what an edit changes is taken off and set
again; an unedited V is its scan. It stays a Pokemon V: its V logo, V rule box and footer are the print's; its tab
reads BASIC as printed, or STAGE1 / STAGE2 with the pre-evolution's portrait and an "Evolves from" strip (vstage.py).

Every V prints its text on the VMAX's template (the regular Holo Rare V of swsh1 to swsh12.5, SOURCES, their TCG Live
scans; the full arts, alternate arts, promos, Shining Fates' Shiny Vault and the Secret Rares alike): the abilities
and attacks, the weakness row, the HP's place and the type icon are vmaxedit's, the blocks spaced as the V prints
space them (GAPS, BOTTOM: 189 blocks of 76 prints; a VMAX's first text line lies 0.2 px further down, its last
baseline 1 px lower, a text-less attack 3 px closer to the next). What is a V's own, measured on SOURCES:
- The name bar: on a regular print an opaque band of its type's colour (band_templates: each type's the median of its
  prints, their letters and logo left out, the holes filled with the grain the bands of every type share), its words
  set on it without a keyline: the name black (INK), on a Darkness band white. On a full art, alternate art, Shiny
  Vault or Secret Rare the band shows the art or a foil and the name is black in a white keyline.
- Name: Gill Sans Bold 48.5 px at 0.915 width, pen at x 139 on baseline 77.5 (F1 0.87 on 30 prints); a name too long
  for the bar is set narrower to end by NAME_END (the longest prints', Galarian Perrserker's); a regional or form
  prefix ("Galarian", "Hisuian", "Origin Forme") at PREFIX_RATIO the size and PREFIX_XSCALE width, PREFIX_GAP before
  it (21 prefixed prints).
- The V logo (logo: the prints' median where they agree, its shape their grey and black pixels) on row 30, its box
  LOGO_GAP px after the name's pen end (median of 434 prints; the letters' side bearings spread it +-2).
- HP: white figures and label on the bar's black end, the prints' own (hp_glyphs: every figure, lifted off SOURCES
  and HP_EXTRA, where the rarer ones are printed).
- Type icon: where a VMAX's is (to the half px on 57 prints), each type's the median of its V prints' icons.

A type change on a regular print recolours its band (band_set): the band's pixels move by the difference of the two
types' bands, which keeps the print's own grain and shading; its letters and the logo's rim are unmixed from the old
band and set on the new one (a name turns white on Darkness, black from it). It recolours its foot too (foot_set): the
type's colour under the weakness row's top, round its bars, the rule box and the footer's print, and over the art
above it, ramping in from row 721 (swsh.gradient_share). Under the row each pixel moves by the difference of the two
types' foot templates (foot_templates: each type's texture, Darkness's mottle, Metal's sparkle, as its prints share
it), the print's shading kept and its grain brought to the new type's; the illustrator's and the number's letters are
unmixed from the old foot and set on the new one (white on Darkness, black from it), the set symbol, regulation mark
and rarity star stay as every type prints them. Over the art the ramp's colour moves by its share; the blocks' letters,
keylines and cost icons over it keep their own. A print whose band carries no type colour (Printed.band is None:
full arts and the rest) swaps its type icon alone; a foot its type's template does not fit (Printed.foot is None:
the same prints, their art there) stays as printed. A new name on a regular print comes off its
band, which is filled with the band again (the type's, plus the print's own shading); on the other prints the name
comes off as a VMAX's does (keyed in white, LaMa). Cached per print and edit (cleaned).
"""
import copy
import functools
import hashlib
import json
import threading
import warnings

import cv2
import numpy as np

from . import cache, compose, gxedit, inpaint, layers, lifted, swsh, tcg, vstage
from . import typeset as ts
from . import vmaxedit as vm
from .imaging import dilate, fill_holes, hsv, load_rgba, luminance, put_sprite, save_rgba

W, H = 733, 1024
ASSET_VERSION = "1"       # lifted sprites, glyphs and band templates: bump when what they hold changes
CLEAN_VERSION = 1         # cleaned prints: bump when what is taken off changes

GROUPS = vm.GROUPS        # what the editor changes, by group (changed): name bar, type icon, blocks, weakness row
TYPES = vm.TYPES
SUFFIX = " V"
LAYOUT = "v"              # the layout a kept V renders and exports as (gui.py, export.py)

# The regular Holo Rare V prints of the main sets in the TCG Live extract, measured on and lifted from.
SOURCES = (
    "swsh1-1", "swsh1-104", "swsh1-115", "swsh1-120", "swsh1-138", "swsh1-139", "swsh1-141", "swsh1-155", "swsh1-24",
    "swsh1-25", "swsh1-49", "swsh1-53", "swsh1-72", "swsh1-79", "swsh1-86", "swsh1-9", "swsh1-91", "swsh10-001",
    "swsh10-017", "swsh10-025", "swsh10-039", "swsh10-049", "swsh10-050", "swsh10-053", "swsh10-072", "swsh10-078",
    "swsh10-083", "swsh10-087", "swsh10-094", "swsh10-098", "swsh10-101", "swsh10-113", "swsh10-117", "swsh10-133",
    "swsh10-134", "swsh10.5-005", "swsh10.5-030", "swsh10.5-040", "swsh10.5-047", "swsh10.5-049", "swsh10.5-058",
    "swsh11-027", "swsh11-048", "swsh11-082", "swsh11-092", "swsh11-118", "swsh11-129", "swsh11-130", "swsh11-135",
    "swsh11-137", "swsh11-146", "swsh12-007", "swsh12-015", "swsh12-024", "swsh12-033", "swsh12-035", "swsh12-057",
    "swsh12-065", "swsh12-070", "swsh12-090", "swsh12-102", "swsh12-108", "swsh12-128", "swsh12-135", "swsh12-138",
    "swsh12-140", "swsh12.5-013", "swsh12.5-018", "swsh12.5-022", "swsh12.5-037", "swsh12.5-038", "swsh12.5-045",
    "swsh12.5-053", "swsh12.5-060", "swsh12.5-065", "swsh12.5-095", "swsh12.5-098", "swsh12.5-100", "swsh12.5-103",
    "swsh12.5-108", "swsh12.5-113", "swsh12.5-116", "swsh12.5-120", "swsh2-108", "swsh2-110", "swsh2-121",
    "swsh2-136", "swsh2-153", "swsh2-17", "swsh2-19", "swsh2-26", "swsh2-35", "swsh2-43", "swsh2-49", "swsh2-55",
    "swsh2-67", "swsh2-70", "swsh2-72", "swsh2-92", "swsh3-1", "swsh3-104", "swsh3-114", "swsh3-116", "swsh3-118",
    "swsh3-128", "swsh3-143", "swsh3-19", "swsh3-21", "swsh3-33", "swsh3-60", "swsh3-69", "swsh3-95", "swsh3-99",
    "swsh3.5-1", "swsh3.5-13", "swsh3.5-14", "swsh3.5-16", "swsh3.5-21", "swsh3.5-22", "swsh3.5-27", "swsh3.5-32",
    "swsh3.5-47", "swsh3.5-5", "swsh3.5-8", "swsh4-106", "swsh4-115", "swsh4-126", "swsh4-140", "swsh4-20",
    "swsh4-22", "swsh4-29", "swsh4-36", "swsh4-43", "swsh4-49", "swsh4-98", "swsh4.5-18", "swsh4.5-37", "swsh4.5-39",
    "swsh4.5-44", "swsh4.5-50", "swsh4.5-53", "swsh4.5-54", "swsh5-109", "swsh5-117", "swsh5-18", "swsh5-21",
    "swsh5-40", "swsh5-50", "swsh5-6", "swsh5-62", "swsh5-63", "swsh5-85", "swsh5-87", "swsh5-97", "swsh6-104",
    "swsh6-112", "swsh6-119", "swsh6-124", "swsh6-20", "swsh6-25", "swsh6-45", "swsh6-53", "swsh6-58", "swsh6-7",
    "swsh6-74", "swsh6-80", "swsh6-89", "swsh6-97", "swsh6-99", "swsh7-100", "swsh7-110", "swsh7-117", "swsh7-122",
    "swsh7-13", "swsh7-21", "swsh7-28", "swsh7-31", "swsh7-40", "swsh7-48", "swsh7-58", "swsh7-64", "swsh7-7",
    "swsh7-70", "swsh7-74", "swsh7-83", "swsh7-91", "swsh7-94", "swsh8-103", "swsh8-113", "swsh8-146", "swsh8-156",
    "swsh8-158", "swsh8-185", "swsh8-201", "swsh8-21", "swsh8-217", "swsh8-22", "swsh8-26", "swsh8-39", "swsh8-43",
    "swsh8-44", "swsh8-6", "swsh8-73", "swsh8-76", "swsh8-78", "swsh8-86", "swsh9-013", "swsh9-016", "swsh9-017",
    "swsh9-022", "swsh9-027", "swsh9-028", "swsh9-040", "swsh9-045", "swsh9-048", "swsh9-057", "swsh9-064",
    "swsh9-068", "swsh9-088", "swsh9-095", "swsh9-096", "swsh9-105", "swsh9-106", "swsh9-114", "swsh9-122",
    "swsh9-128",
)
# Other V prints whose HP lends figures the regular ones print seldom (4, 5, 6, 7), its letters set as theirs.
HP_EXTRA = (
    "swsh1-190", "swsh1-194", "swsh10.5-071", "swsh2-185", "swsh4-176", "swsh4.5-64", "swsh4.5sv-SV115",
    "swsh4.5sv-SV118", "swsh5-148", "swsh6-182", "swsh6-183", "swsh9-155", "swsh9-156", "swshp-SWSH021",
    "swshp-SWSH056", "swshp-SWSH225", "swshp-SWSH250",
)

# What a V shares with a VMAX (one Sword & Shield template), named as vmaxedit names it: foil.build_vmax reads these of
# the module it is given.
TYPE_ICON, TYPE_ICON_R, TYPE_ICON_COVER = vm.TYPE_ICON, vm.TYPE_ICON_R, vm.TYPE_ICON_COVER
COST_X0, COST_PITCH, COST_R = vm.COST_X0, vm.COST_PITCH, vm.COST_R
ROW_ICONS, ROW_Y, ROW_R = vm.ROW_ICONS, vm.ROW_Y, vm.ROW_R
RETREAT_X0, RETREAT_PITCH, KEPT_MARGIN = vm.RETREAT_X0, vm.RETREAT_PITCH, vm.KEPT_MARGIN
ROW_TOP = vm.ROW_TOP
_side_view = vm._side_view
FOIL_CUT = ("stage", "stage_text")      # the Stage pieces (vstage.py): no foil on them, black on the etch


def changed(original, card):
    """Which groups the edits change: vmaxedit's (name, type, moves, row) and "stage": its Stage, what it evolves from
    or its portrait (vstage.py)."""
    out = vm.changed(original, card)
    view = lambda c: (int(c.get("stage") or 0), " ".join(str(c.get("evolves_from") or "").split()) if c.get("stage") else "",
                      str(c.get("portrait") or "").strip() if c.get("stage") else "")
    return out + ("stage",) if view(original) != view(card) else out

# ---------------------------------------------------------------- inks
INK = np.array([33, 28, 33], np.float32)          # a name's black (the cores of 179 regular and 176 full-art names)
WHITE = vm.WHITE                                  # ... on a Darkness band (21 prints), the HP
KEYLINE = vm.KEYLINE                              # the white keyline round a name over the art (full arts)
LIGHT_TYPES = ("Darkness",)                       # bands whose words are white

# ---------------------------------------------------------------- name bar
NAME_FACE, NAME_SIZE, NAME_X, NAME_BASE, NAME_XSCALE = ts.BOLD, 48.5, 139.0, 77.5, 0.915
NAME_MIN_XSCALE = 0.6
PREFIX_RATIO, PREFIX_XSCALE, PREFIX_GAP = 0.62, 0.81, 6.0
# A two-word prefix is printed narrower, each its own way (its width on the prints over Gill Sans Bold's at the size)
PREFIX_XSCALES = {"Origin Forme": 0.76, "Single Strike": 0.653, "Rapid Strike": 0.694, "Ice Rider": 0.753,
                  "Shadow Rider": 0.653}
PREFIX_XSCALE_LONG = 0.70              # another two-word prefix
NAME_END = 444.0                       # x a name ends by, its logo after it (the longest prints': Galarian Perrserker)
LOGO_REF = ("swsh3.5-13", (305, 30, 390, 96))     # a print and the box round its V logo
LOGO_GAP = -4.0                        # px from the name's pen end to the logo's box
LOGO_SEARCH = (150, 16, 560, 104)      # where a print's logo is looked for
LOGO_SCORE = 0.75                      # (lifting it: the reference's grey patch matched this well)
LOGO_TOL = 48.0                        # a print's logo: its own pixels within this of the lifted one's (rms levels;
#                                        its prints 18-41, a VMAX's "V" 18-31, a print without one 97 and more)
LOGO_RIM = 2                           # px of the logo's white rim that is mixed with what is round it
LOGO_GROW = 3                          # px round the logo LaMa rebuilds over a full art (its rim's soft glow, left in,
#                                        guides LaMa into a ghost of it)
NAME_ZONE = (128, 28, 525, 96)         # the name and its logo (the band, right of the BASIC tab)
LETTER_ZONE = (132, 34, int(NAME_END) + 8, 93)   # the name's letters: caps from row 42, descenders to 88 (no logo)
NAME_SHIFT = vm.NAME_SHIFT
NEAR = vm.NEAR

# ---------------------------------------------------------------- the band (a regular print's name bar)
BAND_H = 110                           # the rows the band templates hold (the band lies in rows 28-94)
BAND_ROWS = (24, 97)                   # ... its rim with them (the art under it differs from print to print)
BAND_SPREAD = 12.0                     # the band: where the types' templates differ more than this
BAND_REACH = 4                         # px round it a recolour moves too (where it fades into the frame)
REGISTER, REGISTER_GAIN = 2, 1.0       # px a print's band may lie off its template; levels a shift must gain
RIM_CLIP = 12.0                        # levels a rim pixel may lie off its template and carry over to another type
UNMIX_EDGE = (0.08, 0.85)              # a pixel's share of ink under the first is none of it, over the second all
BAND_BARE = 0.25                       # a template's pixel: the median of the prints that leave it bare, this many
LETTER_CONTRAST = 30.0                 # a letter's pixel stands out this much from the band round it (luminance)
LETTER_DIFF = 28.0                     # ... from the band as its template and the print's shading give it
ART_DIFF = 45.0                        # a band pixel this far off its template is the art reaching over it
BAND_FITS = 9.0                        # a print's band within this of its type's (median levels): recoloured
BAND_ART_SHARE = 0.04                  # ... with no more of it than this off (art over the band)
SPECK = 25.0                           # a template's pixel this far off the band round it (luminance) is a letter's
SPECK_MAD = 6.0                        # speck, and this many times the grain's median spread
SPECK_SIDE = 15                        # px: the square the band round a speck is the median of
SPECK_MOST = 0.02                      # (a pass that would find more than this share of the band finds grain: none)
GRAIN_CLIP = 3.5                       # the shared grain, in each type's spreads, is no further out than this

# ---------------------------------------------------------------- the foot (a regular print's type colour, below)
# Under the weakness row's top the type's colour is solid (FOOT_ROWS: round the row's bars, the rule box and the
# footer's print, down to the black strip); above it, over the art, it ramps in as swsh.gradient_share gives it
# (RAMP_ROWS: none at row 721, all of it at 876; the prints' own spread from print to print follows that line).
FOOT_ROWS = (vm.ROW_TOP, 996)
RAMP_ROWS = (swsh.GRADIENT_TOP, vm.ROW_TOP)
FOOT_H = FOOT_ROWS[1] - FOOT_ROWS[0]
FOOT_SHARE = 0.5                       # the colour's zone: where the types' medians differ by this share of their
FOOT_SHARE_OFF = 40.0                  # colours' (swsh.GRADIENT) differences, and lie no further off that (rms)
FRAME_SPREAD = 10.0                    # the ramp's frame (the black sides, the silver flourish): every print alike
FRAME_NEAR = 4                         # px round it whose share of the colour is read off the types' medians
FOOT_PRINT = (24, 930, 330, 996)       # where the foot's own print lies: illustrator, set symbol, mark, number, star
ILLUS_ROWS = (930, 959)                # the illustrator's line (its letters' middles; on 226 prints 945-948)
NUMBER_ROWS = (959, 995)               # the symbol's, the mark's, the number's and the star's (970-982)
FOOT_SYMBOL = (40, 84)                 # columns of the set symbol: black in a white outline on every type
FOOT_MARK = (85, 114)                  # ... of the regulation mark: a white box in black lines on every type
SYMBOL_OUTLINE = 4                     # px of white round the symbol's black (a light foot hides it:
LIGHT_FOOT = 200.0                     # one this light, luminance)
FOOT_ROUGH = 40.0                      # a pixel this far off the foot round it (luminance) is print, surely
FOOT_BUILD = 28.0                      # the templates: one this far off it is print (a white star on a light foot),
FOOT_BUILD_GRAIN = 5.0                 # ... or this many times the grain's median spread (Darkness's mottle)
FOOT_LIGHT, FOOT_DARK = 25.0, 50.0     # a print's own pixel: this much lighter or darker than the foot as its
FOOT_ITEM_GRAIN = 6.0                  # template gives it (black print stands 100 off a light foot, Darkness's mottle
#                                        45), or this many times the grain left
FOOT_ITEM_AREA, FOOT_ITEM_JOIN = 10, 4     # px: its pieces at least this big; smaller ones as near them (an i's dot)
WORD_H = (6, 18)                       # px: the illustrator's and the number's letters are this tall (the symbol and
#                                        the mark 22 and more)
STAR_RATIO = (0.85, 1.35)              # the rarity star after the number: as wide as tall (a figure is narrower),
STAR_GAP, STAR_REACH = 4, 26           # px past the number; on a light foot (its white faint there) looked for so far
STAR_FAINT, STAR_AREA = 10.0, 40      # ... its biggest piece so much lighter than the window (smoothed: not
#                                        the grain), of this many px
FOOT_UNMIX = (0.05, 0.95)              # the footer's print over the foot: a blend of the two (grain: none of it)
MARK_PURE = 40.0                       # RGB: a mark's edge px this near black or white is its own (on a light foot
#                                        its white cannot be told from the foot's), the rest blend with the colour
WORD_BLACK = np.array([16, 12, 24], np.float32)    # the footer's words (illustrator, number): their cores on 70 prints
WORD_WHITE = np.array([250, 250, 250], np.float32)  # ... on a Darkness foot
FOOT_FITS = 12.0                       # a print's foot within this of its type's (median levels, past its shading;
#                                        the regular prints 11 at most)
FOOT_SHADE = 12.0                      # ... and its shading no more than this off it (226 regular prints 7 at most,
#                                        regular-frame promos 1; a full art's foot is its art: 19 and more)
INK_APART = 60.0                       # RGB: black or white this near the colour is no ink to read a blend with
FOOT_MIX_OFF = 30.0                    # RGB a pixel by the print may lie off a blend of black and white with the
#                                        colour round it and be read as one (else it is the art under the colour)

# ---------------------------------------------------------------- HP
HP_BOX = (516, 30, 639, 95)            # the HP and its label (the band's end, which a light band shows, left out)
HP_FIGURE_H = vm.HP_FIGURE_H
HP_GROW = vm.HP_GROW
HP_FALLBACK = vm.HP_FALLBACK
HP_LABEL_GAP = vm.HP_LABEL_GAP

# ---------------------------------------------------------------- abilities and attacks
GAPS = (34.6, 65.0, 70.0)              # first text line under its name; last baseline to the next name (text, alone)
BOTTOM = 862.0                         # the stack's foot: its last baseline 12 px over it (850 on 56 prints)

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
    return cache.path("assets", f"vedit-v{ASSET_VERSION}", name)


def _scan_rgb(card_id):
    return tcg.scan(card_id)[..., :3].astype(np.float32)


# ================================================================ card data
def is_v(record):
    """A TCGdex record of a Sword & Shield Basic Pokemon V."""
    return compose.is_v(record)


def takes_name(name):
    return str(name).endswith(SUFFIX)


def base_name(name):
    name = str(name)
    return name[:-len(SUFFIX)] if name.endswith(SUFFIX) else name


def read_card(card_id):
    """A Pokemon V as printed, in the shape the editor and the export take: its name (without V; a regional or form
    prefix apart, as the bar sets it smaller) and HP, type, abilities and attacks, weakness, resistance and retreat
    are edited on its print. Its texts as the cards print them (curly apostrophes, "Pokémon"), as edit.apply sets
    them, so an unedited card reads unedited. "keep_v": the switch that made it (on)."""
    from . import edit
    c = copy.deepcopy(tcg.card(card_id))
    name = c.get("name", "")
    if not is_v(c):
        raise SystemExit(f"{card_id} is {name!r}: not a Sword & Shield Basic Pokemon V")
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
        "id": card_id, "v_print": True, "keep_v": True, "type": types[0], "prefix": prefix,
        "name": base[len(prefix):].strip(), "hp": str(c.get("hp", "")), "stage": 0,
        "abilities": blocks[:n_ab], "attacks": blocks[n_ab:],
        "weakness": vm._side((c.get("weaknesses") or [None])[0]),
        "resistance": vm._side((c.get("resistances") or [None])[0]),
        "evolves_from": "", "portrait": "",       # a V is Basic; the editor can set it at Stage 1 or 2 (vstage.py)
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "reg_mark": c.get("regulationMark") or "", "rarity_name": c.get("rarity") or "",
        "retype": True,                 # its band recoloured, or its icon swapped: any type can take its place
    }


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


@_locked
def name_icons():
    """{type: sprite}: the name bar's type icons as the V prints set them, each the median of up to 40 of its
    prints' icons aligned on one another (a cost or weakness-row icon is vmaxedit's: the same Sword & Shield icons)."""
    got = _load("icons-name.npz")
    if got is None:
        r_alpha, inner = TYPE_ICON_COVER, TYPE_ICON_R - 6
        half = int(np.ceil(r_alpha)) + 3
        by = {}
        for card_id in SOURCES:
            by.setdefault((tcg.card(card_id).get("types") or ["Colorless"])[0], []).append(card_id)
        got = {}
        for t, ids in by.items():
            crops = [gxedit._crop4(_scan_rgb(cid), *TYPE_ICON, half) for cid in ids[:40]]
            if len(crops) >= 2:
                got[t] = gxedit._disc_sprite4(gxedit._aligned_median(crops, inner * 4), r_alpha)
        _save("icons-name.npz", got)
    return got


def icon(type_name, kind="cost"):
    """The sprite of a type's icon of a kind ("cost", "row", "name"; gxedit.EMPTY: an attack costing nothing)."""
    if kind == "name":
        own = name_icons()
        if type_name in own:
            return own[type_name]
    return vm.icon(type_name, kind)


def draw_type(canvas, type_name):
    with layers.kind("icon"):
        put_sprite(canvas, icon(type_name, "name"), *TYPE_ICON)


# ---------------------------------------------------------------- the V logo
@_locked
def logo():
    """(RGB patch, bool: the logo's own pixels in it): the V logo as the prints show it, the median of the prints'
    logos (each found by matching LOGO_REF's grey patch), its shape the median's grey and black pixels (the band round
    it is coloured, a different colour on every type: the median's is a mixed yellow)."""
    path = _asset("logo.npz")
    if not path.exists():
        ref_id, (x0, y0, x1, y1) = LOGO_REF
        patch = _scan_rgb(ref_id).mean(-1)[y0:y1, x0:x1].astype(np.float32)
        sx0, sy0, sx1, sy1 = LOGO_SEARCH
        crops = []
        for card_id in SOURCES:
            rgb = _scan_rgb(card_id)
            res = cv2.matchTemplate(rgb.mean(-1)[sy0:sy1, sx0:sx1].astype(np.float32), patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(res)
            if score >= LOGO_SCORE:
                crops.append(rgb[sy0 + y:sy0 + y + y1 - y0, sx0 + x:sx0 + x + x1 - x0])
        if len(crops) < 5:
            raise SystemExit("too few V prints to lift the V logo from")
        med = np.median(np.stack(crops), 0).astype(np.float32)
        _, sat, _ = hsv(med)
        shape = (sat < 0.3) | (luminance(med) < 90)
        shape = cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        shape = fill_holes(gxedit._main_parts(shape, 0.5))
        np.savez_compressed(path, patch=med, shape=shape)
    with np.load(path) as data:
        return data["patch"], data["shape"]


def _logo_core():
    """bool: the logo's pixels that are its own on every print (its rim's outer px mix with what is round it)."""
    _, shape = logo()
    return cv2.erode(shape.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=LOGO_RIM) > 0


def logo_at(rgb):
    """(x, y) of the logo's box on the print (its own pixels within LOGO_TOL of the lifted logo's), or None."""
    patch, _ = logo()
    core = _logo_core()
    sx0, sy0, sx1, sy1 = LOGO_SEARCH
    zone = np.ascontiguousarray(np.clip(rgb[sy0:sy1, sx0:sx1], 0, 255), np.float32)
    mask = np.ascontiguousarray(np.repeat(core[..., None], 3, -1), np.float32)
    res = cv2.matchTemplate(zone, np.ascontiguousarray(patch, np.float32), cv2.TM_SQDIFF, mask=mask)
    res = np.where(np.isfinite(res), res, np.inf)
    low, _, (x, y), _ = cv2.minMaxLoc(res)
    rms = float(np.sqrt(max(low, 0.0) / max(1.0, 3.0 * core.sum())))
    return (sx0 + x, sy0 + y) if rms <= LOGO_TOL else None


def logo_shape(scan, at=None):
    """bool HxW: the name bar's V logo on the print (none found: all False)."""
    _, shape = logo()
    out = np.zeros(scan.shape[:2], bool)
    at = at or logo_at(scan[..., :3])
    if at:
        h, w = shape.shape
        out[at[1]:at[1] + h, at[0]:at[0] + w] = shape
    return out


def _logo_sprite(scan, at=None, band=None):
    """(the print's own V logo as a sprite, its reference point its box's left edge on row 0; its width), or None.
    On a regular print (band: Printed.band) the logo's rim is unmixed from the band (its white over the band's
    colour), so it is set again on another band without the old one's colour round it."""
    at = at or logo_at(scan[..., :3])
    if not at:
        return None
    _, shape = logo()
    h, w = shape.shape
    x, y = at
    rgb = scan[y:y + h, x:x + w, :3].astype(np.float32).copy()
    if band is None:
        alpha = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 0.6)
    else:
        core = _logo_core()
        bg = band["bg"][y:y + h, x:x + w]
        a = _unmix(rgb, bg, WHITE)
        alpha = np.where(core, 1.0, np.where(shape | dilate(shape, 1), a, 0.0)).astype(np.float32)
        rgb = np.where(core[..., None], rgb, WHITE)
    cols = np.flatnonzero(shape.any(0))
    return (rgb, alpha, float(x), 0.0, (int(x), int(y))), float(cols[-1] + 1)


# ---------------------------------------------------------------- the band
def _smooth_fill(values, known, sigmas=(3.0, 8.0, 20.0, 50.0)):
    """values (HxWxC) where known (bool HxW) is False filled from round them (normalized convolution, from the
    smallest sigma that reaches each pixel); known pixels smoothed at the smallest sigma."""
    w = known.astype(np.float32)
    v = np.where(known[..., None], values, 0).astype(np.float32)
    out = np.full(values.shape, np.nan, np.float32)
    for s in sigmas:
        num = cv2.GaussianBlur(v, (0, 0), s)
        den = cv2.GaussianBlur(w, (0, 0), s)[..., None]
        est = num / np.maximum(den, 1e-6)
        out = np.where(np.isnan(out) & (den > 0.02), est, out)
    return np.nan_to_num(out, nan=0.0)


def _rough_letters(rgb):
    """bool (BAND_H x W): what stands out of the band round it where names are set (LETTER_ZONE: letters, art), away
    from the band's rim (its own shading, the same on every print)."""
    lum = luminance(rgb[:BAND_H])
    bg = cv2.medianBlur(np.clip(lum, 0, 255).astype(np.uint8), 31).astype(np.float32)
    out = np.abs(lum - bg) > LETTER_CONTRAST
    x0, y0, x1, y1 = LETTER_ZONE
    zone = np.zeros_like(out)
    zone[y0:y1, x0:x1] = True
    return out & zone


@_locked
def band_templates():
    """({type: BAND_H x W x 3 float32}, bool BAND_H x W: the band): every type's regular band as its SOURCES print it,
    the per-pixel median of its prints with their letters and logo left out. Where every print of a type has a letter
    (the first letters of the names) the template is filled from round it, with the grain the bands share: the same
    texture on every type, scaled to each type's (its high-pass, median over the types, each divided by its
    amplitude). The band is where the types differ (BAND_SPREAD); its rim mixes the band and the frame as the prints
    mix them."""
    path = _asset("bands.npz")
    if not path.exists():
        patch, shape = logo()
        by = {}
        for card_id in SOURCES:
            by.setdefault((tcg.card(card_id).get("types") or ["Colorless"])[0], []).append(card_id)
        meds, holes, plains = {}, {}, {}
        for t, ids in by.items():
            stack, masks = [], []
            for cid in ids:
                rgb = _scan_rgb(cid)
                off = dilate(np.pad(_rough_letters(rgb), ((0, H - BAND_H), (0, 0))), 2)[:BAND_H]
                at = logo_at(rgb)
                if at is None:
                    continue
                m = np.zeros((H, W), bool)
                m[at[1]:at[1] + shape.shape[0], at[0]:at[0] + shape.shape[1]] = shape
                off |= dilate(m, 2)[:BAND_H]
                stack.append(rgb[:BAND_H])
                masks.append(off)
            if len(stack) < 2:
                continue
            masks = np.stack(masks)
            a = np.where(masks[..., None], np.nan, np.stack(stack))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(a, 0)
            # a pixel few prints leave bare is not trusted (a letter's edge the mask missed is its median there)
            hole = np.isnan(med).any(-1) | ((~masks).sum(0) < max(3, BAND_BARE * len(stack)))
            meds[t], holes[t] = np.nan_to_num(med).astype(np.float32), hole
            # the band's rim and the frame round it, which no letter reaches: every print's median there
            plains[t] = np.median(np.stack(stack), 0).astype(np.float32)
        rough = {t: _smooth_fill(meds[t], ~holes[t]) for t in meds}
        spread = np.stack(list(rough.values())).std(0).max(-1)
        band = spread > BAND_SPREAD
        y0, y1, x1 = BAND_ROWS[0], BAND_ROWS[1], NAME_ZONE[2]
        band[:y0], band[y1:], band[:, x1:] = False, False, False   # (the art under it differs print to print too)
        band = fill_holes(cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0)
        band = dilate(gxedit._main_parts(band, 0.5), 1)
        inside = band & ~dilate(~band, 2)       # the band's own pixels (its rim mixes it with the frame round it)
        deep = band & ~dilate(~band, 5)         # ... away from the shading along its rim
        smooth = {}
        for t in meds:
            for _ in range(3):                  # specks a letter left where most prints have one: from round them
                smooth[t] = _smooth_fill(meds[t], ~holes[t] & inside)
                # (against the band's median round them: a speck darkens a smooth reference round it as well)
                ref = cv2.medianBlur(np.clip(np.where(holes[t][..., None], smooth[t], meds[t]), 0, 255)
                                     .astype(np.uint8), SPECK_SIDE).astype(np.float32)
                off = luminance(meds[t]) - luminance(ref)
                ok = deep & ~holes[t]
                # (the grain's own spread: a Water band's red varies by 30 levels and more from pixel to pixel)
                mad = float(np.median(np.abs(off[ok]))) if ok.any() else 0.0
                speck = (np.abs(off) > max(SPECK, SPECK_MAD * mad)) & ok
                if not speck.any() or speck.sum() > SPECK_MOST * ok.sum():
                    break
                holes[t] |= dilate(speck, 2)
            smooth[t] = _smooth_fill(meds[t], ~holes[t] & inside)
        grains, amps = [], {}
        core = band & ~dilate(~band, 3)
        for t in meds:
            g = meds[t] - cv2.GaussianBlur(smooth[t], (0, 0), 2.5)
            ok = core & ~holes[t]
            amps[t] = float(np.std(g[ok])) if ok.any() else 1.0
            # (clipped: a speck one type's median kept is no grain the others share)
            grains.append(np.where((~holes[t])[..., None], np.clip(g / max(amps[t], 1e-3), -GRAIN_CLIP, GRAIN_CLIP),
                                   np.nan))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shared = np.nan_to_num(np.nanmedian(np.stack(grains), 0))
        out = {}
        for t in meds:
            filled = cv2.GaussianBlur(smooth[t], (0, 0), 2.5) + amps[t] * shared
            out[t] = np.where((holes[t] & inside)[..., None], filled,
                              np.where(holes[t][..., None], plains[t], meds[t])).astype(np.float32)
        np.savez_compressed(path, band=band, **{f"t_{t}": v for t, v in out.items()})
    key = cache.file_key(path)
    held = _bands.get(key)
    if held is None:
        with np.load(path) as d:
            templates, band = {k[2:]: d[k] for k in d.files if k.startswith("t_")}, d["band"]
        if "Psychic" in templates and "Fairy" not in templates:
            # no Sword & Shield V is Fairy: its band is Psychic's in Fairy's colours, as fairy.py turns Psychic frames
            from . import fairy
            if fairy.available():
                templates["Fairy"] = fairy.colour(np.clip(templates["Psychic"], 0, 255))
        held = (templates, band)
        if cache.settled(key):
            _bands.put(key, held, sum(v.nbytes for v in templates.values()))
    return {k: v.copy() for k, v in held[0].items()}, held[1].copy()


_bands = cache.Recent(16 << 20)           # band_templates' answer, by file


def _unmix(rgb, bg, ink):
    """HxW 0..1: how much of ink each pixel holds over bg (the pixel as a mix of the two, along their difference); a
    pixel within UNMIX_EDGE of either is that one (a letter's core printed a little lighter than its median ink is
    ink, the band's grain round it is band)."""
    d = np.asarray(ink, np.float32) - bg
    a = ((rgb - bg) * d).sum(-1) / np.maximum((d * d).sum(-1), 1.0)
    low, high = UNMIX_EDGE
    return np.clip((a - low) / (high - low), 0, 1)


def _registration(rgb, tpl, band, off):
    """(dy, dx): how far the print's band lies off its template (a print may be printed a px or two off another): the
    shift (within REGISTER px) that best lays the template's rim, where the band fades into the frame, on the print's
    (off: the letters and logo, left out)."""
    rim = dilate(band, 3) & ~(cv2.erode(band.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    rim[:BAND_ROWS[0]], rim[BAND_ROWS[1]:], rim[:, NAME_ZONE[2] - 2:] = False, False, False
    rim &= ~off[:BAND_H]
    if not rim.any():
        return 0, 0
    part = rgb[:BAND_H]
    scores = {}
    for dy in range(-REGISTER, REGISTER + 1):
        for dx in range(-REGISTER, REGISTER + 1):
            scores[dy, dx] = float(np.mean(np.abs(part - np.roll(tpl, (dy, dx), (0, 1))).max(-1)[rim]))
    best = min(scores, key=scores.get)
    return best if scores[best] < scores[0, 0] - REGISTER_GAIN else (0, 0)


def band_state(scan, original, name_cover=None):
    """The print's band, if it is a regular one its type's template fits (BAND_FITS, BAND_ART_SHARE), else None:
    {"type", "template" (its type's), "shade" (BAND_H x W x 3: how the print's band lies off the template, smooth),
    "bg" (template + shade: the band under the words), "letters" (bool HxW: the name's), "logo" (its box (x, y) or
    None), "logo_mask" (bool HxW), "art" (bool HxW: art over the band, left as it is), "zone" (bool HxW: the band),
    "ink" (the letters' colour as printed)}. name_cover: bool HxW where the composers set the name (letters are found
    near it; default: set again from the original)."""
    templates, band = band_templates()
    t = original.get("type")
    if t not in templates:
        return None
    rgb = scan[..., :3].astype(np.float32)
    at = logo_at(rgb)
    logo_mask = logo_shape(scan, at) if at else np.zeros((H, W), bool)
    rough = np.zeros((H, W), bool)
    rough[:BAND_H] = _rough_letters(rgb)
    off = dilate(rough | logo_mask, 3)
    shift = _registration(rgb, templates[t], band, off)
    tpl = np.roll(templates[t], shift, (0, 1))
    band = np.roll(band, shift, (0, 1))
    zone = np.zeros((H, W), bool)
    zone[:BAND_H] = band
    diff0 = rgb[:BAND_H] - tpl
    known = zone[:BAND_H] & ~off[:BAND_H]
    if known.sum() < 0.3 * band.sum():
        return None
    shade = _smooth_fill(diff0, known)
    bg = tpl + shade
    dev = np.abs(rgb[:BAND_H] - bg).max(-1)
    inner = known & ~dilate(~zone[:BAND_H], 2)
    if not inner.any() or float(np.median(dev[inner])) > BAND_FITS:
        return None
    art = np.zeros((H, W), bool)
    art[:BAND_H] = (dev > ART_DIFF) & zone[:BAND_H] & ~off[:BAND_H]
    if art[:BAND_H][inner].mean() > BAND_ART_SHARE:
        return None
    if name_cover is None:
        items, _ = name_items(original, NAME_END)
        name_cover = ts.coverage(items) > 0.3
    near = dilate(name_cover, NEAR) & ~logo_mask
    letters = np.zeros((H, W), bool)
    letters[:BAND_H] = (dev > LETTER_DIFF) & zone[:BAND_H]
    letters &= near
    n, labels = cv2.connectedComponents(letters.astype(np.uint8))
    hit = np.unique(labels[letters & dilate(name_cover, 2)])
    letters = np.isin(labels, hit[hit > 0])
    core = cv2.erode(letters.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ink = np.median(rgb[core], 0) if core.sum() > 20 else (WHITE if t in LIGHT_TYPES else INK)
    full_bg = np.zeros((H, W, 3), np.float32)
    full_bg[:BAND_H] = bg
    # what a recolour moves: the band and round it, where it fades into the frame (the frame is the same on every
    # type's template, so it does not move), not the art under it nor the HP at its end
    reach = dilate(zone, BAND_REACH)
    reach[:BAND_ROWS[0]], reach[BAND_ROWS[1]:], reach[:, NAME_ZONE[2] - 2:] = False, False, False
    return {"type": t, "template": tpl, "shift": shift, "shade": shade, "bg": full_bg, "letters": letters,
            "logo": at, "logo_mask": logo_mask, "art": art, "zone": zone, "reach": reach,
            "ink": np.asarray(ink, np.float32)}


def ink_of(type_name, band):
    """The name's ink on a regular band of a type: white on Darkness, else black (the print's own when its band is
    that type's: its letters keep their colour)."""
    if band is not None and type_name == band["type"]:
        return band["ink"]
    return WHITE if type_name in LIGHT_TYPES else INK


def band_set(canvas, scan, band, new_type, keep_letters):
    """The print's band made new_type's (the same type: the print's band, its words taken off) in canvas (in place):
    each band pixel moved by the difference of the two types' templates (the print's grain and shading kept); with
    keep_letters, the name's letters and the logo's rim unmixed from the old band and set on the new one (the
    letters in new_type's ink: ink_of); else the letters and the logo give way to the new band (its template and the
    print's shading). Art reaching over the band stays as it is."""
    templates, _ = band_templates()
    new = templates.get(new_type)
    if new is None:
        warnings.warn(f"no Sword & Shield band of type {new_type}: the name bar keeps its colour")
        new = band["template"]
    else:
        new = np.roll(new, band["shift"], (0, 1))      # laid as the print's own band lies
    rgb = scan[:BAND_H, :, :3].astype(np.float32)
    old_bg = band["bg"][:BAND_H]
    new_bg = new + band["shade"]
    out = rgb + (new - band["template"])
    # along the rim the print's own px-wide highlight (a Grass band's yellow top edge) lies sharper than the
    # templates' (medians of prints a fraction of a px apart): what is left of it over its template is grain at most
    zone = band["zone"][:BAND_H]
    rim = band["reach"][:BAND_H] & ~(cv2.erode(zone.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    out = np.where(rim[..., None], new_bg + np.clip(rgb - old_bg, -RIM_CLIP, RIM_CLIP), out)
    letters, logo_mask = band["letters"][:BAND_H], band["logo_mask"][:BAND_H]
    if keep_letters:
        zone = dilate(letters, 2)
        a = _unmix(rgb, old_bg, band["ink"])[..., None]
        ink = ink_of(new_type, band)
        shifted = rgb + (1 - a) * (new_bg - old_bg) + a * (ink - band["ink"])
        out = np.where(zone[..., None], shifted, out)
        rim = dilate(logo_mask, 1) & ~(_core_on(band, logo_mask))
        a = _unmix(rgb, old_bg, WHITE)[..., None]
        out = np.where(rim[..., None], rgb + (1 - a) * (new_bg - old_bg), out)
        out = np.where(_core_on(band, logo_mask)[..., None], rgb, out)
    else:
        hole = dilate(letters, 2) | dilate(logo_mask, 2)
        out = np.where(hole[..., None], new_bg, out)
    out = np.where(band["art"][:BAND_H, :, None], rgb, out)
    z = band["reach"][:BAND_H]
    canvas[:BAND_H, :, :3] = np.where(z[..., None], out, canvas[:BAND_H, :, :3])
    return canvas


def _core_on(band, logo_mask):
    """bool BAND_H x W: the logo's own pixels (_logo_core) where the print has it."""
    out = np.zeros(logo_mask.shape, bool)
    if band["logo"]:
        core = _logo_core()
        x, y = band["logo"]
        h, w = core.shape
        out[y:y + h, x:x + w] = core[:max(0, min(h, out.shape[0] - y)), :max(0, min(w, out.shape[1] - x))]
    return out


# ---------------------------------------------------------------- the foot
def _in_foot(box):
    """bool FOOT_H x W: box (x0, y0, x1, y1 on the card) in the foot's rows."""
    x0, y0, x1, y1 = box
    out = np.zeros((FOOT_H, W), bool)
    out[max(0, y0 - FOOT_ROWS[0]):max(0, y1 - FOOT_ROWS[0]), x0:x1] = True
    return out


def _foot_rough(f, zone):
    """bool FOOT_H x W: the print on a foot (f: its rows), for the templates: what lies off the zone's own smooth
    colour (found again without what lies FOOT_ROUGH off it) by FOOT_BUILD or FOOT_BUILD_GRAIN times the grain's
    median spread, with what it encloses; the set symbol's and the mark's boxes (every print has them) whole."""
    lum = luminance(f)
    bg = _smooth_fill(f, zone, (6.0, 20.0))
    first = dilate((np.abs(lum - luminance(bg)) > FOOT_ROUGH) & zone, 4)
    bg = _smooth_fill(f, zone & ~first, (6.0, 20.0, 50.0))
    dev = np.abs(lum - luminance(bg))
    plain = zone & ~first
    grain = float(np.median(dev[plain])) if plain.any() else 0.0
    out = fill_holes(dilate((dev > max(FOOT_BUILD, FOOT_BUILD_GRAIN * grain)) & zone, 2), 600)
    boxes = _in_foot((FOOT_SYMBOL[0], 950, FOOT_SYMBOL[1], 995)) | _in_foot((FOOT_MARK[0], 950, FOOT_MARK[1], 995))
    return (out | boxes) & zone


def _foot_fit(f, tpl, zone):
    """How a foot (f) lies off a template laid on it: (shade: FOOT_H x W x 3, smooth; bg: the template plus it, the
    foot under the print; grain: the median luminance spread left; dev: the median RGB distance left; off: the
    shade's median size), or None where the print hides too much of the zone (half)."""
    lum = luminance(f)
    known = zone & ~dilate((np.abs(lum - luminance(tpl)) > FOOT_ROUGH) & zone, 3)
    inner = known & ~dilate(~zone, 2)
    if known.sum() < 0.5 * zone.sum() or not inner.any():
        return None
    shade = _smooth_fill(f - tpl, known, (8.0, 20.0, 50.0))
    bg = tpl + shade
    grain = float(np.median(np.abs(lum - luminance(bg))[inner]))
    dev = float(np.median(np.abs(f - bg).max(-1)[inner]))
    off = float(np.median(np.abs(shade).max(-1)[inner]))
    return shade, bg, grain, dev, off


def _foot_registration(f, tpl, zone):
    """(dy, dx): how far a print's foot lies off its template (within REGISTER px): the shift that best lays the
    template's rim, where the colour meets the weakness row's bars, the rule box and the strip, on the print's."""
    rim = dilate(zone, 3) & ~(cv2.erode(zone.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    rim[:4] = False
    scores = {}
    for dy in range(-REGISTER, REGISTER + 1):
        for dx in range(-REGISTER, REGISTER + 1):
            scores[dy, dx] = float(np.mean(np.abs(f - np.roll(tpl, (dy, dx), (0, 1))).max(-1)[rim]))
    best = min(scores, key=scores.get)
    return best if scores[best] < scores[0, 0] - REGISTER_GAIN else (0, 0)


@_locked
def foot_templates():
    """({type: FOOT_H x W x 3 float32}, zone: bool FOOT_H x W, ramp: float32 (RAMP_ROWS) x W, {type: grain}): each
    type's foot as its SOURCES print it (the per-pixel median of its prints with their own print left out: the
    texture a type's prints share, Darkness's mottle, Metal's sparkle; where most prints have print, filled from round
    it), the zone its colour lies in (where the types' medians differ as their colours do: swsh.GRADIENT), how much
    of the ramp's colour each pixel above it holds of what swsh.gradient_share lays there (none on its frame, every
    type's prints alike there: the black sides, the silver flourish; round it, as the types' medians differ there,
    the flourish's rim showing the colour through) and the grain a type's prints leave off its foot (median)."""
    path = _asset("foot.npz")
    if not path.exists():
        by = {}
        for card_id in SOURCES:
            by.setdefault((tcg.card(card_id).get("types") or ["Colorless"])[0], []).append(card_id)
        types = sorted(t for t in by if t in swsh.GRADIENT and len(by[t]) >= 3)
        y0, y1 = FOOT_ROWS
        plains, ramp_meds, ramp_mads = {}, [], []
        for t in types:
            scans = [_scan_rgb(cid) for cid in by[t]]
            plains[t] = np.median(np.stack([s[y0:y1] for s in scans]), 0).astype(np.float32)
            ramp = np.stack([s[RAMP_ROWS[0]:RAMP_ROWS[1]] for s in scans])
            ramp_meds.append(np.median(ramp, 0))
            ramp_mads.append(np.median(np.abs(ramp - ramp_meds[-1]).max(-1), 0))
            del scans, ramp
        # the zone: each pixel's types' medians as a share of their colours' differences
        plain = np.stack([plains[t] for t in types])
        colour = np.stack([np.array(swsh.GRADIENT[t], np.float32) for t in types])
        dp, dc = plain - plain.mean(0), colour - colour.mean(0)
        share = (dp * dc[:, None, None, :]).sum((0, 3)) / (dc ** 2).sum()
        off = np.sqrt(((dp - share[None, ..., None] * dc[:, None, None, :]) ** 2).mean((0, 3)))
        zone = (share > FOOT_SHARE) & (off < FOOT_SHARE_OFF)
        zone = cv2.morphologyEx(zone.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        zone = gxedit._main_parts(fill_holes(zone), 0.05)          # (not the weakness row's icons)
        inside = zone & ~dilate(~zone, 2)
        agree = (np.stack(ramp_mads).max(0) < FRAME_SPREAD) & (np.stack(ramp_meds).std(0).max(-1) < FRAME_SPREAD)
        frame = cv2.morphologyEx(agree.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        out, grains = {}, {}
        for t in types:
            feet = np.stack([_scan_rgb(cid)[y0:y1] for cid in by[t]])
            masks = np.stack([_foot_rough(f, zone) for f in feet])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(np.where(masks[..., None], np.nan, feet), 0)
            hole = np.isnan(med).any(-1) | ((~masks).sum(0) < max(3, BAND_BARE * len(feet)))
            med = np.nan_to_num(med).astype(np.float32)
            filled = _smooth_fill(med, ~hole & inside, (2.0, 6.0, 20.0, 50.0))
            out[t] = np.where((hole & inside)[..., None], filled,
                              np.where(hole[..., None], plains[t], med)).astype(np.float32)
            fits = [_foot_fit(f, out[t], zone) for f in feet]
            grains[t] = float(np.median([g[2] for g in fits if g is not None]))
        # round the frame each pixel's share of the colour: its types' medians against the colours, per its row's
        dm = np.stack(ramp_meds)
        dm -= dm.mean(0)
        dg = np.stack([_foot_colour(out[t], zone) for t in types])[:, None]     # (types, 1, W, 3)
        dg = dg - dg.mean(0)
        held = (dm * dg).sum((0, 3)) / np.maximum((dg * dg).sum((0, 3)), 1.0)
        laid = np.maximum(swsh.gradient_share(0)[RAMP_ROWS[0]:RAMP_ROWS[1], None], 0.05)
        near = dilate(frame, FRAME_NEAR) & ~frame
        ramp = np.where(frame, 0.0, np.where(near, np.clip(held / laid, 0, 1), 1.0)).astype(np.float32)
        np.savez_compressed(path, zone=zone, ramp=ramp, **{f"t_{t}": v for t, v in out.items()},
                            **{f"g_{t}": np.float32(v) for t, v in grains.items()})
    key = cache.file_key(path)
    held = _feet.get(key)
    if held is None:
        with np.load(path) as d:
            templates = {k[2:]: d[k] for k in d.files if k.startswith("t_")}
            grains = {k[2:]: float(d[k]) for k in d.files if k.startswith("g_")}
            zone, ramp = d["zone"], d["ramp"]
        if "Psychic" in templates and "Fairy" not in templates:
            from . import fairy                       # Fairy's foot is Psychic's in its colours (as its band)
            if fairy.available():
                templates["Fairy"] = fairy.colour(np.clip(templates["Psychic"], 0, 255))
                grains["Fairy"] = grains["Psychic"]
        held = (templates, zone, ramp, grains)
        if cache.settled(key):
            _feet.put(key, held, sum(v.nbytes for v in templates.values()))
    return {k: v.copy() for k, v in held[0].items()}, held[1].copy(), held[2].copy(), dict(held[3])


_feet = cache.Recent(16 << 20)            # foot_templates' answer, by file


def _foot_print(f, bg, zone, grain, type_name):
    """(words, marks, ink): the print on a regular foot (f; the foot under it bg): what lies FOOT_LIGHT lighter or
    FOOT_DARK darker than it (or FOOT_ITEM_GRAIN times its grain) in FOOT_PRINT, in pieces of FOOT_ITEM_AREA px and
    what is near them, read by its line and place. words (bool FOOT_H x W): the illustrator's letters and the number's
    figures in the type's word ink (white on Darkness, else black), and their ink as printed (ink); marks: what every
    type prints alike: the set symbol (black in a white outline: its black grown by the outline, its white with what
    it encloses), the regulation mark (its box whole: a light foot hides its white) and the rarity star after the
    number (white; on a light foot looked for, faint, past the number)."""
    lum, under = luminance(f), luminance(bg)
    light = (lum - under > max(FOOT_LIGHT, FOOT_ITEM_GRAIN * grain)) & zone
    dark = (under - lum > max(FOOT_DARK, FOOT_ITEM_GRAIN * grain)) & zone
    found = (light | dark) & _in_foot(FOOT_PRINT)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(found.astype(np.uint8))
    keep = np.zeros(n, bool)
    keep[1:] = ((stats[1:, cv2.CC_STAT_AREA] >= FOOT_ITEM_AREA) & (stats[1:, cv2.CC_STAT_HEIGHT] >= 4)
                & (stats[1:, cv2.CC_STAT_WIDTH] >= 3))
    whole = keep.copy()
    hit = np.unique(labels[found & dilate(keep[labels], FOOT_ITEM_JOIN)])
    keep[hit[hit > 0]] = True                  # (an i's dot, a full stop)
    white_ink = type_name in LIGHT_TYPES
    cx = stats[:, 0] + stats[:, 2] / 2
    cy = stats[:, 1] + stats[:, 3] / 2 + FOOT_ROWS[0]
    pieces = [i for i in range(1, n) if keep[i]]
    illus = [i for i in pieces if ILLUS_ROWS[0] <= cy[i] < ILLUS_ROWS[1]]
    line = [i for i in pieces if NUMBER_ROWS[0] <= cy[i] < NUMBER_ROWS[1]]
    symbol_ids = [i for i in line if whole[i] and FOOT_SYMBOL[0] <= cx[i] < FOOT_SYMBOL[1]]
    mark_ids = [i for i in line if whole[i] and FOOT_MARK[0] <= cx[i] < FOOT_MARK[1]]    # (not grain beside them)
    figures = sorted((i for i in line if cx[i] >= FOOT_MARK[1] and stats[i, cv2.CC_STAT_HEIGHT] >= WORD_H[0]),
                     key=lambda i: stats[i, 0])

    def inked(i):                              # in the word ink, as tall as a letter at most
        piece = labels == i
        return (light[piece].sum() > dark[piece].sum()) == white_ink and stats[i, cv2.CC_STAT_HEIGHT] <= WORD_H[1]

    star = np.zeros(found.shape, bool)
    if white_ink:                              # (white, as the figures: the last piece, as wide as tall, apart)
        if figures:
            i = figures[-1]
            x, _, w, h = stats[i, :4]
            before = [stats[j, 0] + stats[j, 2] for j in figures[:-1]]
            if (12 <= h <= WORD_H[1] and STAR_RATIO[0] <= w / h <= STAR_RATIO[1]
                    and (not before or x - max(before) >= STAR_GAP)):
                star = labels == i
    else:                                      # (white past the black figures: faint on a light foot, where its
        black = [i for i in figures if inked(i)]                            # template may hold one too)
        if black:
            x0 = int(max(stats[i, 0] + stats[i, 2] for i in black)) + STAR_GAP - 2
            y0 = max(0, int(min(stats[i, 1] for i in black)) - 3)
            y1 = int(max(stats[i, 1] + stats[i, 3] for i in black)) + 3
            star = np.isin(labels, [i for i in figures if not inked(i) and stats[i, 0] >= x0])
            win = (slice(y0, y1), slice(x0, x0 + STAR_REACH))
            free = zone[win] & ~dilate(found, 2)[win]
            if free.sum() > 20:
                lift = cv2.GaussianBlur(lum[win], (0, 0), 1.2) - float(np.median(lum[win][free]))
                faint = ((lift > STAR_FAINT) & zone[win]).astype(np.uint8)
                k, blobs, sizes, _ = cv2.connectedComponentsWithStats(faint)
                if k > 1 and sizes[1:, cv2.CC_STAT_AREA].max() >= STAR_AREA:
                    star[win] |= blobs == 1 + int(np.argmax(sizes[1:, cv2.CC_STAT_AREA]))
            star = fill_holes(dilate(star, 1) & zone)
    words = np.isin(labels, [i for i in illus + figures if inked(i) and stats[i, cv2.CC_STAT_HEIGHT] >= WORD_H[0]])
    dots = [i for i in illus + line if inked(i) and stats[i, cv2.CC_STAT_HEIGHT] < WORD_H[0]]
    words |= np.isin(labels, dots) & dilate(words, FOOT_ITEM_JOIN)     # (an i's dot, a full stop: by a letter)
    words &= ~star
    parts = np.isin(labels, symbol_ids)
    hidden = dilate(dark & parts, SYMBOL_OUTLINE) & (under > LIGHT_FOOT)     # its white outline, the foot hiding it
    symbol = fill_holes((light & parts) | (dark & parts) | hidden) & fill_holes(dilate(parts, SYMBOL_OUTLINE))
    mark = np.zeros(found.shape, np.uint8)
    pts = np.argwhere(np.isin(labels, mark_ids))
    if len(pts) >= 3:
        cv2.fillConvexPoly(mark, cv2.convexHull(pts[:, ::-1].astype(np.int32)), 1)
    marks = symbol | (mark > 0) | star
    ink = WORD_WHITE if white_ink else WORD_BLACK
    core = cv2.erode(words.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    sure = core & (_unmix(f, bg, ink) >= 1.0)
    if sure.sum() > 20:
        ink = np.median(f[sure], 0)
    words = fill_holes(dilate(words, 1), 200) & ~marks
    return words, marks, np.asarray(ink, np.float32)


def foot_state(scan, original):
    """The print's foot, if it is a regular one its type's template fits (FOOT_FITS past its shading, FOOT_SHADE),
    else None (a full art, an alternate art, a Secret or Shiny Vault print: their art or foil there): {"type",
    "shift" (as _foot_registration finds it), "template" (its type's, laid as the print lies), "zone", "ramp" (as
    foot_templates gives it), "shade", "bg" (the template plus the print's shading), "grain", "words", "marks", "ink"
    (_foot_print)}; arrays in FOOT_ROWS (ramp: RAMP_ROWS)."""
    templates, zone, ramp, _ = foot_templates()
    t = original.get("type")
    if t not in templates:
        return None
    f = scan[FOOT_ROWS[0]:FOOT_ROWS[1], :, :3].astype(np.float32)
    shift = _foot_registration(f, templates[t], zone)
    tpl, zone = np.roll(templates[t], shift, (0, 1)), np.roll(zone, shift, (0, 1))
    fit = _foot_fit(f, tpl, zone)
    if fit is None or fit[3] > FOOT_FITS or fit[4] > FOOT_SHADE:
        return None
    shade, bg, grain, _, _ = fit
    words, marks, ink = _foot_print(f, bg, zone, grain, t)
    return {"type": t, "shift": shift, "template": tpl, "zone": zone, "ramp": np.roll(ramp, shift, (0, 1)),
            "shade": shade, "bg": bg, "grain": grain, "words": words, "marks": marks, "ink": ink}


def _blend(rgb, bg, ink):
    """(HxW 0..1: each pixel's share of ink over bg, read as a blend of the two (under FOOT_UNMIX's first none of it,
    over its second all), HxW: how far the pixel lies off that blend)."""
    d = np.asarray(ink, np.float32) - bg
    a = np.clip(((rgb - bg) * d).sum(-1) / np.maximum((d * d).sum(-1), 1.0), 0, 1)
    off = np.linalg.norm(rgb - (bg + a[..., None] * d), axis=-1)
    low, high = FOOT_UNMIX
    return np.clip((a - low) / (high - low), 0, 1), off


def _ink_share(rgb, bg):
    """HxW 0..1: each pixel's share of black and white print over bg, read as a blend of the three (least squares;
    a letter's edge between its black and its keyline is all print; under FOOT_UNMIX's first none of it, over its
    second all); a pixel the blend does not explain within FOOT_MIX_OFF is none (the art under the colour: the
    letters' soft shadow, darker but not black)."""
    k, w = np.asarray(INK, np.float32) - bg, np.asarray(WHITE, np.float32) - bg
    b = rgb - bg
    kk, ww, kw = (k * k).sum(-1), (w * w).sum(-1), (k * w).sum(-1)
    kb, wb = (k * b).sum(-1), (w * b).sum(-1)
    # an ink as dark (Darkness) or light (Colorless) as the colour says nothing; on a grey foot black, the colour
    # and white lie on one line: either ink alone, the one the pixel lies toward
    use_k, use_w = kk > INK_APART ** 2, ww > INK_APART ** 2
    det = kk * ww - kw * kw
    both = use_k & use_w & (kw * kw < 0.9 * kk * ww)
    one_k = np.where(use_k, kb / np.maximum(kk, 1.0), 0.0)
    one_w = np.where(use_w, wb / np.maximum(ww, 1.0), 0.0)
    toward_w = one_w > one_k
    ak = np.where(both, (ww * kb - kw * wb) / np.where(both, det, 1.0), np.where(toward_w, 0.0, one_k))
    aw = np.where(both, (kk * wb - kw * kb) / np.where(both, det, 1.0), np.where(toward_w, one_w, 0.0))
    ak, aw = np.clip(ak, 0, 1), np.clip(aw, 0, 1)
    total = ak + aw
    scale = np.where(total > 1, 1 / np.maximum(total, 1e-6), 1.0)
    ak, aw = ak * scale, aw * scale
    off = np.linalg.norm(b - ak[..., None] * k - aw[..., None] * w, axis=-1)
    low, high = FOOT_UNMIX
    share = np.clip((ak + aw - low) / (high - low), 0, 1)
    return np.where(off > FOOT_MIX_OFF, 0.0, share)


def _foot_colour(tpl, zone):
    """W x 3: a foot template's colour along its top rows (all colour), smooth along them: the colour the ramp
    lays over the art."""
    rows = zone[:2].all(0).astype(np.float32)
    top = tpl[:2].mean(0) * rows[:, None]
    num = cv2.GaussianBlur(top[None], (0, 0), sigmaX=6.0, sigmaY=0.1)[0]
    den = cv2.GaussianBlur(rows[None], (0, 0), sigmaX=6.0, sigmaY=0.1)[0][:, None]
    mean = top.sum(0) / max(rows.sum(), 1.0)
    return np.where(den > 0.05, num / np.maximum(den, 1e-3), mean).astype(np.float32)


def foot_set(canvas, foot, new_type, protect=None, own=None):
    """The print's foot (foot_state) made new_type's in canvas (in place), its words and marks kept: under the
    weakness row's top each pixel moved by the difference of the two types' templates (the print's shading kept, its
    grain to new_type's as its prints have it); the footer's words unmixed from the old foot and set on the new one
    (white on Darkness, black from it), the symbol, mark and star as printed (their rims unmixed). Over the art the
    ramp's colour moves by its share of the two types' colours, but where the print lies over it (protect: bool
    HxW, the blocks' letters with their keylines) as much as each pixel is the colour under it (_ink_share; own:
    bool HxW, what keeps every px: Printed.ramp_own). The black sides and the flourish stay (foot_templates'
    ramp)."""
    templates, _, _, grains = foot_templates()
    new = templates.get(new_type)
    if new is None:
        warnings.warn(f"no Sword & Shield V foot of type {new_type}: the bottom keeps its colour")
        return canvas
    y0, y1 = FOOT_ROWS
    f = canvas[y0:y1, :, :3].astype(np.float32)
    tpl = np.roll(new, foot["shift"], (0, 1))
    old_bg, new_bg = foot["bg"], tpl + foot["shade"]
    move = new_bg - old_bg
    k = min(1.0, grains.get(new_type, foot["grain"]) / max(foot["grain"], 1e-3))
    out = new_bg + k * (f - old_bg)
    words, marks = foot["words"], foot["marks"]
    if words.any():
        a = _blend(f, old_bg, foot["ink"])[0][..., None]
        flip = (new_type in LIGHT_TYPES) != (foot["type"] in LIGHT_TYPES)
        ink = (WORD_WHITE if new_type in LIGHT_TYPES else WORD_BLACK) if flip else foot["ink"]
        out = np.where(words[..., None], f + (1 - a) * move + a * (ink - foot["ink"]), out)
    pure = np.minimum(np.linalg.norm(f - INK, axis=-1), np.linalg.norm(f - WHITE, axis=-1)) < MARK_PURE
    inside = cv2.erode(marks.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    core = (cv2.erode(marks.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (pure | inside)
    rim = dilate(marks, 1) & ~core & ~words      # (its edge's px blend it with the old colour)
    out = np.where(rim[..., None], f + (1 - _ink_share(f, old_bg)[..., None]) * move, out)
    out = np.where(core[..., None], f, out)
    reach = dilate(foot["zone"], 2)
    canvas[y0:y1, :, :3] = np.where(reach[..., None], np.clip(out, 0, 255), f)
    r0, r1 = RAMP_ROWS
    zone = foot["zone"]
    share = swsh.gradient_share(0)[r0:r1, None, None]
    delta = share * (_foot_colour(tpl, zone) - _foot_colour(foot["template"], zone))[None] * foot["ramp"][..., None]
    over = canvas[r0:r1, :, :3].astype(np.float32)
    kept = np.zeros(over.shape[:2], np.float32)
    if protect is not None and protect[r0:r1].any():
        prot = protect[r0:r1]
        under = _smooth_fill(over, ~prot & (foot["ramp"] > 0.5), (3.0, 8.0, 20.0))
        kept = np.where(prot, _ink_share(over, under), 0.0)
        if own is not None:
            kept = np.where(own[r0:r1], 1.0, kept)
    canvas[r0:r1, :, :3] = np.clip(over + (1 - kept[..., None]) * delta, 0, 255)
    return canvas


# ---------------------------------------------------------------- HP
def _hp_cover_print(rgb):
    """HxW coverage of the HP's white figures and label (keyed by the dark round them: the print turned negative),
    the band's end (a light band's) left out."""
    cov = gxedit.keyed_cover(255.0 - rgb, HP_BOX, ink_max=110, white_min=170)
    _, band = band_templates()
    cov[:BAND_H][dilate(band, 2)] = 0
    return cov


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
    """The V prints' own HP figures and label (lifted.Glyphs, right-aligned as printed)."""
    shapes_file, model_file = _asset("hp.npz"), _asset("hp.json")
    if not model_file.exists():
        samples = []
        for card_id in SOURCES + HP_EXTRA:
            samples += _hp_samples(_scan_rgb(card_id), str(tcg.card(card_id).get("hp") or ""))
        gxedit._save_glyphs(lifted.fit(lifted.average(samples)), shapes_file, model_file)
    return gxedit._load_glyphs(shapes_file, model_file)


def hp_cover(hp):
    """The HP and its label as the V prints set them (their own lifted figures); a figure they never print in
    HP_FALLBACK, the print's label HP_LABEL_GAP before it."""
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


# ================================================================ typesetting
def name_items(card, end=NAME_END):
    """typeset items of the name (a prefix smaller) ending by x end; -> (items, pen end)."""
    prefix, name = compose.name_parts(card)
    small = NAME_SIZE * PREFIX_RATIO
    gap = PREFIX_GAP if prefix else 0.0
    pre_xs = PREFIX_XSCALES.get(prefix, PREFIX_XSCALE_LONG if " " in prefix.strip() else PREFIX_XSCALE)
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


def draw_name(canvas, card, logo_sprite, ink, keyline):
    """The name in ink (keyline: a white keyline under it, as over a full art's art) and the V logo after it
    (logo_sprite: (sprite, its width) as the print has it)."""
    items, end = name_items(card)
    with layers.kind("name"):
        ts.stamp(canvas, ts.coverage(items), ink, KEYLINE if keyline else None)
    if logo_sprite:
        sprite, _ = logo_sprite
        with layers.kind("logo"):
            put_sprite(canvas, sprite, end + LOGO_GAP, 0)      # (the sprite keeps the print's row)


def draw_hp(canvas, hp):
    with layers.kind("hp"):
        ts.stamp(canvas, hp_cover(hp), WHITE)


# ================================================================ finding what is printed
_printed = cache.Recent(2)                # printed_of's last two (counted, not weighed)


def printed_of(scan, original):
    """Printed(scan, original), the last two kept (as vmaxedit.printed_of)."""
    key = cache.digest(scan, json.dumps(original, sort_keys=True, ensure_ascii=False, default=repr))
    held = _printed.get(key)
    if held is None:
        held = Printed(scan.copy(), copy.deepcopy(original))
        _printed.put(key, held, 1)
    return held


class Printed(vm.Printed):
    """vmaxedit.Printed on a V print: the blocks and the weakness row found as on a VMAX (stacked as V prints stack
    them: BOTTOM, GAPS); the name bar a V's: its band (band_state, None but on a regular print), the name's letters,
    the V logo and the HP."""
    BOTTOM = BOTTOM
    GAPS = GAPS

    @staticmethod
    def pick_break(scored, n):
        """The squeeze a V print breaks a paragraph as: of the ways in its n lines not BREAK_MARGIN worse than
        SQUEEZE's, the best fit (the loosest of those as good); else as vmaxedit picks. A V print squeezes a line to
        keep a word on it even where that saves no line (Celebi V's "reveal them, and", Crobat V's Dark Asset), which
        the loosest way in n lines would break before."""
        default = scored[gxedit.SQUEEZE][0]
        fair = [q for q in sorted(scored, reverse=True) if scored[q][0] >= default - gxedit.BREAK_MARGIN]
        counted = [q for q in fair if scored[q][1] == n]
        if counted:
            best = max(scored[q][0] for q in counted)
            return next(q for q in counted if scored[q][0] >= best - gxedit.BREAK_MARGIN)
        return vm.Printed.pick_break(scored, n)

    @functools.cached_property
    def logo_at(self):
        return logo_at(self.rgb)

    @functools.cached_property
    def band(self):
        items, _ = name_items(self.original)
        cover = ts.coverage(items) > 0.3
        letters = gxedit.keyed(self.rgb, NAME_ZONE)
        dy, _ = gxedit._best_dy(letters, cover, NAME_SHIFT) if letters.any() else (0, 0)
        return band_state(self.scan, self.original, np.roll(cover, dy, 0))

    @functools.cached_property
    def foot(self):
        """The print's foot (foot_state): None but on a regular print."""
        return foot_state(self.scan, self.original)

    @functools.cached_property
    def ramp_own(self):
        """bool HxW: what keeps every px over the ramp: the cost icons' discs inside their white rings, the Ability
        badges (their red is no blend of black and white with the colour). An icon is a circle on a cost slot where
        the composers set one of the card's costs (circles on the slots are as often art)."""
        icons = vm._slot_icons(self.rgb, 330, ROW_TOP - 2)
        placed = np.zeros(icons.shape, bool)
        for _, _, drawn, dy in self.moves[1]:
            if drawn.get("icon") is not None:
                placed |= np.roll(drawn["icon"] > 0.5, dy, 0)
        _, pieces = cv2.connectedComponents(icons.astype(np.uint8))
        hit = np.unique(pieces[icons & dilate(placed, NEAR)])
        icons = np.isin(pieces, hit[hit > 0])
        badges = vm.badge_pills(self.rgb, 330, ROW_TOP - 2)
        return (cv2.erode(icons.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) | badges

    @functools.cached_property
    def keyline(self):
        """Whether the name is keyed in white (a print without a regular band)."""
        return self.band is None

    @functools.cached_property
    def name(self):
        """bool HxW: the name's letters: on a regular band what stands off it near the name (band_state); else keyed in
        white, the shapes where the composers' name lies, left of the logo (as vmaxedit finds a VMAX's)."""
        if self.band is not None:
            return self.band["letters"]
        items, _ = name_items(self.original)
        cover = ts.coverage(items) > 0.3
        x0, y0, x1, y1 = NAME_ZONE
        logo_cols = np.flatnonzero(logo_shape(self.scan, self.logo_at).any(0))
        right = int(logo_cols[0]) + 2 if len(logo_cols) else x1
        letters = gxedit.keyed(self.rgb, (x0, y0, right, y1))
        dy, _ = gxedit._best_dy(letters, cover, NAME_SHIFT)
        near = dilate(np.roll(cover, dy, 0), NEAR)
        n, labels = cv2.connectedComponents(letters.astype(np.uint8))
        hit = np.unique(labels[letters & near])
        return np.isin(labels, hit[hit > 0]) & near

    def logo_mask(self):
        return logo_shape(self.scan, self.logo_at)

    def hp(self):
        """bool HxW: the HP's white figures and label with the dark round them."""
        return dilate(_hp_cover_print(self.rgb) > 0.05, HP_GROW)


# ================================================================ editing
def _taken(scan, original, card, groups, printed, grow=vm.KEYLINE_GROW):
    """(mask for LaMa, mask filled along its rows (the weakness row), mask the band fills (a regular print's name and
    logo)) of what the edited groups take off the print."""
    p = printed
    lama, row, band = np.zeros((H, W), bool), np.zeros((H, W), bool), np.zeros((H, W), bool)
    if "name" in groups:
        if _name_changed(original, card):
            if p.band is not None:
                band |= dilate(p.name, 2) | dilate(p.logo_mask(), 2)
            else:
                lama |= dilate(p.name, grow) | dilate(p.logo_mask(), LOGO_GROW)
        if _hp_changed(original, card):
            lama |= p.hp()
    if "moves" in groups:
        lama |= dilate(p.moves_off(), grow)
    if "row" in groups:
        sides = [s for s in ("weakness", "resistance") if _side_view(original.get(s)) != _side_view(card.get(s))]
        a, b = int(original.get("retreat") or 0), int(card.get("retreat") or 0)
        row |= p.row_off(sides, (min(a, b), a))
    return lama, row, band


def taken_off(scan, original, card, groups, printed=None, grow=vm.KEYLINE_GROW):
    """(what the edited groups take off the print and rebuild: LaMa's and the band's, mask filled along its rows (the
    weakness row)), as vmaxedit.taken_off gives them (foil.build_vmax rebuilds the same on the holofoil)."""
    p = printed or Printed(scan, original)
    lama, row, band = _taken(scan, original, card, groups, p, grow)
    return lama | band, row


def cleaned(card_id, scan, original, card, groups, printed=None):
    """The print with what the edited groups set taken off (LaMa; the weakness row along its rows; a regular band's
    name not here: band_set), cached by the print and what is taken off. -> RGBA float32"""
    p = printed or Printed(scan, original)
    lama, row, _ = _taken(scan, original, card, groups, p)
    if not lama.any() and not row.any():
        return scan.copy()
    key = hashlib.sha256(np.ascontiguousarray(scan, np.float32).tobytes() + lama.tobytes()
                         + row.tobytes()).hexdigest()[:12]
    out = cache.path("art", f"vedit-v{CLEAN_VERSION}-{card_id}-{'-'.join(groups)}-{key}.png")
    if out.exists():
        return load_rgba(out)
    art = inpaint.inpaint(scan, lama) if lama.any() else scan.copy()
    if row.any():
        art = vm.fill_rows(art, row)
    save_rgba(art, out)
    return art


def compose_edits(card_id, scan, original, card, groups=None):
    """The V print with the edits set in place (groups: what to set again, default what the edits change).
    -> RGBA float32"""
    groups = changed(original, card) if groups is None else tuple(groups)
    if not groups:
        return scan
    printed = printed_of(scan, original)
    band = printed.band
    new_name = "name" in groups and _name_changed(original, card)
    recolour = "type" in groups and band is not None
    taking = tuple(g for g in groups if g not in ("type", "stage"))    # (the Stage's pieces are laid over the print)
    canvas = cleaned(card_id, scan, original, card, taking, printed).copy() if taking else scan.copy()
    if band is not None and (new_name or recolour):
        band_set(canvas, scan, band, card["type"] if recolour else band["type"], keep_letters=not new_name)
    if "type" in groups and printed.foot is not None:
        # (blocks set again were taken off: nothing of theirs is left over the ramp to keep)
        moves = "moves" in groups
        foot_set(canvas, printed.foot, card["type"], None if moves else dilate(printed.moves_off(), vm.KEYLINE_GROW),
                 None if moves else printed.ramp_own)
    if "type" in groups:
        draw_type(canvas, card["type"])
    if new_name:
        sprite = _logo_sprite(scan, printed.logo_at, band)
        if band is not None:
            draw_name(canvas, card, sprite, ink_of(card["type"], band), keyline=False)
        else:
            draw_name(canvas, card, sprite, INK, keyline=True)
    if "name" in groups and _hp_changed(original, card):
        draw_hp(canvas, card["hp"])
    if "stage" in groups:
        vstage.draw(canvas, card)
    if "moves" in groups:
        size, _, _ = printed.moves
        vm.draw_moves(canvas, card, printed.moves_bottom, size, printed_lines=printed.lines, gaps=GAPS)
    if "row" in groups:
        sides = tuple(s for s in ("weakness", "resistance") if _side_view(original.get(s)) != _side_view(card.get(s)))
        a, b = int(original.get("retreat") or 0), int(card.get("retreat") or 0)
        vm.draw_row(canvas, card, sides, (min(a, b), b))
    canvas[..., 3] = scan[..., 3]
    return canvas


def compose_card(card_id, card, original=None):
    """(RGBA float, info): the V scan with the edits to its name, HP, type, abilities, attacks and weakness row set
    in place."""
    scan = tcg.scan(card_id)
    original = original or read_card(card_id)
    return compose_edits(card_id, scan, original, card), {"card": card}
