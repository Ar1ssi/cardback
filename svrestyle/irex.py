"""An Illustration Rare (a one-Prize full art: Paradox Rift's Groudon, sv04-199; Delta Reign's, me06-111) made a Pokemon
ex in the look of the Special Illustration Rare ex: its art kept, the ex frame set over it. Scarlet & Violet's and the
Mega Evolution era's (its non-Mega ex: Ultra Rare and Special Illustration Rare, ME_SOURCES) each from their own prints
(ERAS); a Japanese Art Rare made English (japanese.py, japrint.py) by its set's era.

Ultra Rare and Special Illustration Rare ex print the same frame over their art: the name bar's slash and silver
under-bar, a weakness row and the Pokemon ex rule box, in a silver a little darker than the Illustration Rares'. The
frame is read off the prints themselves: the per-pixel median of SOURCES' ex full arts, where they agree (their median
absolute spread under AGREE) the frame, elsewhere the art (assets()). The Illustration Rares are read the same way
(IR_SOURCES), so what they alone print (lines of their weakness row the ex row does not have) is known and taken off.

make() takes a card already set as the Illustration Rare it is (modern.compose_card: every other edit done) and
  - takes off its name and HP (set again in the ex layout, with the ex logo as the ex full arts print it: ex_logo, in
    their inks: INKS), what its frame prints that the ex frame does not, its flavour text and its rarity star (LaMa);
  - lays the ex frame over it (Basic, Stage 1 and Stage 2 each have their own), moved onto the card's own print
    (offset), but for its name bar (NAME_BAR): the ex frame's swoosh, under-bar and slash are not laid, so the card's
    own Stage tab (a Stage card's ring, "Evolves from" strip and line too) stays;
  - sets the two stars of a Special Illustration Rare in the print's gold (its star's own colour).
An Illustration Rare's type change (made ex or not) changes only its icon (retyped). The type icon (a dual-type pair
too), the Stage tab's portrait, the weakness row's icons and values, the footer and
the abilities and attacks stay as they are. Edit "make_ex" (edit.apply) turns it on; the export names the card "... ex"
and gives it the ex rules (two Prize cards).

The Mega Evolution era's full-art ex (not its Mega ex, whose bar and badge are another frame) print the Scarlet &
Violet ones' frame and rule box (its silver-pill variant is the Double Rare's); its frame is still read off its own
prints, fewer (ME_SOURCES: 20, 9 and 7 by stage; the bottom pooled over all 36). Their name is set as Scarlet &
Violet's, their HP's keyline wider (ME_INKS); the ex logo is the same.

Its holofoil (build_foil) is the Illustration Rare's own plate, edited as the card is, with the ex frame's plate (the
median of the ex full arts' plates) laid where the frame is, the name and HP cut out, the ex logo and the two stars set
as those plates print them; its shader stays the Illustration Rare's (SunPillar, no etch).
"""
import functools
import hashlib
import threading
import warnings

import cv2
import numpy as np

from . import cache, compose, dual, inpaint, layers, stage, tcg
from . import typeset as ts
from .imaging import dilate, fill_holes, hsv, largest_filled, load_rgba, save_rgba

W, H = 733, 1024
ASSET_VERSION = 7
ERAS = ("sv", "me")                 # card ids whose Illustration Rares are made ex (not sv-: TCG Pocket)
RARITY = "illustration rare"        # TCGdex's (lowercased)

# Ultra Rare and Special Illustration Rare ex (EX) and Illustration Rares (IR) by stage, spread over the Scarlet &
# Violet sets (TCG Live fronts when there is an extract).
SOURCES = {
    0: ("sv01-227", "sv01-231", "sv01-246", "sv02-232", "sv02-239", "sv02-257", "sv02-261", "sv03-210", "sv03.5-190",
        "sv03.5-193", "sv04-223", "sv04-226", "sv04-234", "sv04-249", "sv04.5-232", "sv05-189", "sv05-192", "sv05-204",
        "sv05-207", "sv06-192", "sv06-197", "sv06-202", "sv06-213", "sv06.5-082", "sv06.5-085", "sv06.5-092",
        "sv07-158", "sv08-215", "sv08-220", "sv08-236", "sv08.5-145", "sv08.5-152", "sv08.5-158", "sv08.5-162",
        "sv08.5-167", "sv09-171", "sv09-176", "sv09-186", "sv10-211", "sv10-229", "sv10.5b-157", "sv10.5b-159",
        "sv10.5b-166", "sv10.5w-158", "sv10.5w-166"),
    1: ("sv01-223", "sv01-224", "sv01-229", "sv01-234", "sv02-230", "sv02-238", "sv02-244", "sv02-245", "sv03-212",
        "sv03-216", "sv03.5-185", "sv03.5-187", "sv04-218", "sv04-221", "sv04-227", "sv04-232", "sv04-246", "sv04-253",
        "sv05-194", "sv06-189", "sv06-191", "sv06-201", "sv06.5-081", "sv07-160", "sv07-168", "sv08-216", "sv08-217",
        "sv08-224", "sv08-237", "sv08-242", "sv08.5-146", "sv08.5-149", "sv08.5-151", "sv08.5-153", "sv08.5-156",
        "sv08.5-164", "sv09-175", "sv09-183", "sv10-206", "sv10-210", "sv10-218", "sv10-228", "sv10.5b-160",
        "sv10.5w-157", "sv10.5w-165"),
    2: ("sv01-226", "sv01-228", "sv01-245", "sv02-233", "sv02-235", "sv02-240", "sv02-256", "sv02-258", "sv02-262",
        "sv03-211", "sv03-215", "sv03-223", "sv03-225", "sv03.5-182", "sv03.5-184", "sv03.5-188", "sv03.5-198",
        "sv03.5-199", "sv03.5-200", "sv04-219", "sv04-220", "sv04-230", "sv04.5-233", "sv04.5-234", "sv05-187",
        "sv05-193", "sv06-195", "sv06-200", "sv06-214", "sv06.5-080", "sv07-157", "sv07-167", "sv08-223", "sv08-227",
        "sv08-240", "sv09-174", "sv09-177", "sv09-187", "sv10-215", "sv10-216", "sv10-232", "sv10-233", "sv10-234",
        "sv10.5b-164", "sv10.5w-161"),
}
IR_SOURCES = {
    0: ("sv01-199", "sv01-206", "sv01-213", "sv01-219", "sv02-196", "sv02-205", "sv02-216", "sv02-224", "sv03-204",
        "sv03.5-168", "sv03.5-178", "sv04-188", "sv04-194", "sv04-201", "sv04-211", "sv05-165", "sv05-172", "sv05-181",
        "sv06-172", "sv06-180", "sv06-187", "sv06.5-068", "sv06.5-075", "sv07-150", "sv08-192", "sv08-200", "sv08-205",
        "sv09-160", "sv09-170", "sv10-195", "sv10-203", "sv10.5b-091", "sv10.5b-099", "sv10.5b-111", "sv10.5b-120",
        "sv10.5b-129", "sv10.5b-139", "sv10.5b-151", "sv10.5w-091", "sv10.5w-101", "sv10.5w-111", "sv10.5w-119",
        "sv10.5w-127", "sv10.5w-138", "sv10.5w-148"),
    1: ("sv01-200", "sv01-212", "sv02-199", "sv02-207", "sv02-212", "sv02-217", "sv02-228", "sv03-199", "sv03-208",
        "sv03.5-171", "sv03.5-180", "sv04-184", "sv04-197", "sv04-208", "sv04.5-224", "sv05-169", "sv05-176",
        "sv06-170", "sv06-182", "sv06.5-069", "sv06.5-079", "sv07-147", "sv08-194", "sv08-208", "sv08-214", "sv09-164",
        "sv10-184", "sv10-189", "sv10-202", "sv10.5b-090", "sv10.5b-100", "sv10.5b-106", "sv10.5b-117", "sv10.5b-123",
        "sv10.5b-133", "sv10.5b-140", "sv10.5b-149", "sv10.5w-088", "sv10.5w-100", "sv10.5w-110", "sv10.5w-117",
        "sv10.5w-125", "sv10.5w-134", "sv10.5w-141", "sv10.5w-147"),
    2: ("sv01-209", "sv01-220", "sv02-210", "sv02-222", "sv03.5-174", "sv04-202", "sv04-210", "sv04-214", "sv05-163",
        "sv05-171", "sv05-178", "sv06-173", "sv06.5-070", "sv08-193", "sv10-188", "sv10-190", "sv10-192", "sv10-198",
        "sv10.5b-105", "sv10.5b-107", "sv10.5b-115", "sv10.5b-127", "sv10.5b-134", "sv10.5b-137", "sv10.5b-141",
        "sv10.5b-147", "sv10.5b-150", "sv10.5w-089", "sv10.5w-098", "sv10.5w-103", "sv10.5w-107", "sv10.5w-113",
        "sv10.5w-129", "sv10.5w-132", "sv10.5w-156"),
}
# The Mega Evolution era's: its non-Mega ex full arts (Ultra Rare and Special Illustration Rare of me01 to me06; Mega ex
# print another frame) and its Illustration Rares, by stage, every one TCG Live prints.
ME_SOURCES = {
    0: ("me02-110", "me02-111", "me02-126", "me02.5-251", "me02.5-252", "me02.5-276", "me02.5-277", "me02.5-280",
        "me02.5-281", "me02.5-288", "me03-105", "me03-107", "me03-121", "me04-103", "me05-102", "me05-117", "me06-119",
        "me06-120", "me06-121", "me06-136"),
    1: ("me02-112", "me02.5-279", "me02.5-286", "me03-101", "me04-102", "me04-105", "me04-119", "me05-096", "me05-097"),
    2: ("me02-114", "me02.5-287", "me02.5-289", "me03-100", "me04-098", "me05-100", "me06-124"),
}
ME_IR_SOURCES = {
    0: ("me01-133", "me01-136", "me01-138", "me01-139", "me01-140", "me01-143", "me01-146", "me01-148", "me01-149",
        "me01-151", "me01-152", "me01-154", "me02-096", "me02-098", "me02-099", "me02-100", "me02-102", "me02-104",
        "me02-106", "me02.5-218", "me02.5-221", "me02.5-223", "me02.5-225", "me02.5-226", "me02.5-227", "me02.5-231",
        "me02.5-232", "me02.5-233", "me02.5-238", "me02.5-240", "me02.5-242", "me02.5-244", "me02.5-246",
        "me02.5-247", "me02.5-250", "me03-090", "me03-093", "me03-094", "me03-095", "me04-087", "me04-088",
        "me04-091", "me04-096", "me05-085", "me05-087", "me05-091", "me06-105", "me06-106", "me06-109", "me06-110",
        "me06-111", "me06-112", "me06-113", "me06-114", "me06-115", "me06-117"),
    1: ("me01-134", "me01-135", "me01-137", "me01-141", "me01-144", "me01-145", "me01-150", "me01-153", "me02-097",
        "me02-103", "me02-105", "me02-107", "me02.5-222", "me02.5-224", "me02.5-228", "me02.5-229", "me02.5-234",
        "me02.5-236", "me02.5-237", "me02.5-239", "me02.5-241", "me02.5-243", "me02.5-248", "me03-089", "me03-096",
        "me03-097", "me03-098", "me03-099", "me04-089", "me04-092", "me04-094", "me04-095", "me04-097", "me05-086",
        "me05-089", "me05-090", "me05-092", "me05-095", "me06-104", "me06-107", "me06-108", "me06-116"),
    2: ("me01-142", "me01-147", "me02-095", "me02-101", "me02.5-219", "me02.5-220", "me02.5-230", "me02.5-235",
        "me02.5-245", "me02.5-249", "me03-091", "me03-092", "me04-090", "me04-093", "me05-088", "me05-093",
        "me05-094"),
}
AGREE = (4.0, 10.0)                 # median absolute spread (levels, worst channel): frame under, art over, ramp between
TOP_Y1, BOTTOM_Y0 = 132, 858        # the name bar's zone (above), the weakness row's and rule box's (below)
BORDER = (28, 704, 22)              # x under, x from, y under: the plain silver border (the bottom's is in BOTTOM)
INNER = (28, 28, 704, 996)          # x0, y0, x1, y1 inside the border (its inner edge: japanese.EDGES, 27.7 to 28.1)
# Kept as the card has them (set again, or the card's own): x0, y0, x1, y1
NAME_BOX = (134, 24, 462, 96)       # the name and ex logo (set again)
HP_BOX = (500, 24, 640, 97)         # the HP and its label (set again; where it starts depends on its digits): only the
                                    # slash, which runs into it from the under-bar, is laid there
ICON_BOX = (638, 20, 708, 106)      # the type icon (a dual-type pair: dual.py)
FOOTER_BOX = (28, 926, 250, 996)    # the illustrator, regulation mark, set code, number and rarity: the card's
COPYRIGHT_BOX = (190, 998, 545, 1024)   # the copyright line: the ex border, plain, with the card's own line (its
                                        # year) set on it (copyright())
COPYRIGHT_SIDE = 4                  # px of border either side of the box each row's fill blends between
COPYRIGHT_INK = 1                   # percentile of the box's luminance: the line's ink
COPYRIGHT_CLOSE = (7, 15)           # px (rows, columns): closing them takes the line's letters off its border
COPYRIGHT_FLOOR = 0.08              # ink coverage under which a pixel is the border
# The weakness row's labels, icons and values (y0, y1 and the x spans either side of its slash): the card's own (its
# retreat cost, its weakness), only the row's lines and slash are the ex print's
ROW_BAND, ROW_SPANS = (882, 911), ((28, 385), (452, 704))
HOLE = 150                          # px: enclosed holes up to this size in the frame are its lettering's spread edges
PORTRAIT = (80.5, 109.5, 46.0)      # centre x, y and radius of a Stage card's portrait (inside its ring): the card's
LETTER_BOX = stage.LETTER_BOX       # the Stage tab's lettering: a custom stage (MEGA, TERA) prints its own word
# The "Evolves from" strip: rows of it with this share of their span agreeing are the strip; the gaps the line leaves
# in the median are filled along the row from the strip either side.
STRIP_ROWS, STRIP_X, STRIP_SHARE = (88, 126), (128, 520), 0.45
STRIP_FROM = ("sv", 1)              # the frame whose strip every other Stage frame takes (_put_strip)
LETTER_DARK = 30                    # levels under the strip's row median: its line's letters
FLAVOR = (282, 912, 704, 1006)      # the flavour text's zone, under the rule box (its last line may reach the border)
STAR_ZONE = (150, 962, 300, 996)    # the rarity star after the number
GOLD = ((34, 56), 0.45, 0.6)        # hue range (degrees), least saturation and value of the star's gold
STAR_AREA, STAR_SIZE = (40, 400), (9, 26)   # px: the star's gold, its bounding box's sides (art of its gold is not)
STAR_GROW = 3                       # px round the star taken off (its white keyline and soft rim)
STAR_EDGE = (1.6, 1.0)              # the pair's white keyline: radius (px), opacity (as on sv04-250)
WHITE = np.array([255, 255, 255], np.float32)
DARK = np.array([32, 28, 28], np.float32)
# The name and HP as the ex full arts print them (read off sv04-250, sv04-249, sv04-247, sv03.5-199, sv01-245, sv04-228,
# sv06-213 by modern.name_inks): dark, in a white keyline (the HP's 2.0 px on four of them, 2.75 on three).
INKS = {"name": (DARK, (WHITE, 2.75, 1.0)), "hp": (DARK, (WHITE, 2.0, 1.0))}
# The Mega Evolution era's ex full arts (modern.name_inks on 14 of ME_SOURCES): the name the same, the HP's keyline
# 2.75 px on 11 of them (2.0 on three of Ascended Heroes' Trainer's Pokemon).
ME_INKS = {"name": (DARK, (WHITE, 2.75, 1.0)), "hp": (DARK, (WHITE, 2.75, 1.0))}
LOZENGE = 0.2                       # coverage over which a Stage tab lozenge pixel is the ex print's
OWN_DIFF = 12                       # levels an Illustration Rare's frame pixel differs from the ex frame's to be its own
OFF_GROW = 2                        # px round the Illustration Rare's own frame pieces taken off
REACH = 5                           # px: the name and HP may sit this far from where the composers set them
RULE = (245, 900, 726, 996)         # x0, y0, x1, y1 round the rule box
# Prints are registered on their frame before they are put together, and a card on the Illustration Rares' median
# before the ex frame is laid on it: a set's prints may lie a pixel off another's (sv03.5 and sv06 by +0.6, +0.8 px).
# Zones (x0, y0, x1, y1): the ex prints' weakness row and rule box; the Illustration Rares' weakness row. The two
# references are prints of one set (Paradox Rift), whose frames lie together.
REG = {"ex": (30, 862, 703, 996), "ir": (30, 862, 703, 926)}
REF = {"ex": "sv04-250", "ir": "sv04-199"}
ME_REF = {"ex": "me06-136", "ir": "me06-111"}      # Delta Reign's Raikou ex and Groudon: one set's frames
# Per era: (ex full arts, Illustration Rares, references, inks, the prefix of its assets' files: Scarlet & Violet's
# keep the names they were built under)
ERA = {"sv": (SOURCES, IR_SOURCES, REF, INKS, ""), "me": (ME_SOURCES, ME_IR_SOURCES, ME_REF, ME_INKS, "me-")}
MIN_RESPONSE, MAX_SHIFT, SHIFT_MIN = 0.3, 2.5, 0.15
REFINE, REFINE_MARGIN = ((1.0, 0.25), (0.25, 0.05)), 4       # px: (reach, step) of each grid; edge left out
_lock = threading.RLock()


def era_of(card_id):
    """The era (ERAS) whose frames the card is printed in: by its id ("sv04-199", "me06-111"; not "sv-": TCG Pocket),
    a Japanese card by its set's (japanese.era: ja-SV9-..., ja-M6-...); None for any other."""
    from . import japanese
    if japanese.is_japanese(card_id):
        era = japanese.era(card_id)
        return era if era in ERAS else None
    if not isinstance(card_id, str) or card_id.startswith("sv-"):
        return None
    return next((era for era in ERAS if card_id.startswith(era)), None)


def carries(card_id, record=None):
    """Whether the card is an Illustration Rare Pokemon (not an ex) of one of ERAS, which make_ex can turn: Scarlet &
    Violet's, the Mega Evolution era's, a Japanese Art Rare of either made English."""
    if era_of(card_id) is None:
        return False
    try:
        c = record or tcg.card(card_id)
    except (ValueError, cache.DownloadError):
        return False
    return (c.get("category") == "Pokemon" and (c.get("rarity") or "").lower() == RARITY
            and not (c.get("name") or "").endswith(" ex"))


def makes(card):
    """Whether the edited card is to be made ex."""
    return bool(card.get("make_ex"))


def _kind(card):
    """The stage whose frame the card takes: Basic 0, Stage 1, Stage 2 (a custom MEGA / TERA stage: Stage 2's)."""
    return min(int(card.get("stage") or 0), 2)


def _asset(name):
    return cache.path("assets", f"irex-v{ASSET_VERSION}", name)       # cache.path keeps TCG Live's apart


def _lum(img):
    return cv2.cvtColor(np.ascontiguousarray(img[..., :3], np.float32), cv2.COLOR_RGB2GRAY)


def offset(ref, img, zone):
    """(dx, dy) img's print lies off ref's in zone (x0, y0, x1, y1), or (0, 0) when the match is poor or the shift
    implausible. Phase correlation of their luminance finds it near; its sub-pixel part is biased (by half a pixel on
    these prints), so the shift is refined by the least squared difference over REFINE's grids."""
    x0, y0, x1, y1 = zone
    a, b = _lum(ref)[y0:y1, x0:x1], _lum(img)[y0:y1, x0:x1]
    (dx, dy), response = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    if response < MIN_RESPONSE or max(abs(dx), abs(dy)) > MAX_SHIFT:
        return 0.0, 0.0
    m = REFINE_MARGIN
    inner = a[m:-m, m:-m]

    def miss(sx, sy):
        back = cv2.warpAffine(b, np.float32([[1, 0, -sx], [0, 1, -sy]]), b.shape[::-1], flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        return float(np.mean((back[m:-m, m:-m] - inner) ** 2))

    for reach, step in REFINE:
        steps = np.arange(-reach, reach + step / 2, step)
        dx, dy = min(((dx + sx, dy + sy) for sx in steps for sy in steps), key=lambda d: miss(*d))
    if max(abs(dx), abs(dy)) > MAX_SHIFT:
        return 0.0, 0.0
    return float(dx), float(dy)


def shifted(img, dx, dy):
    """img moved by (dx, dy) px (bilinear; edges repeated); unmoved under SHIFT_MIN."""
    if max(abs(dx), abs(dy)) < SHIFT_MIN:
        return img
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(np.ascontiguousarray(img, np.float32), m, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _aligned(ids, ref_id, zone, rows=slice(None)):
    """The prints' RGB (uint8, `rows` of each), each moved onto ref_id's print by its frame in zone."""
    ref = tcg.scan(ref_id)
    out = []
    for i in ids:
        scan = tcg.scan(i)
        dx, dy = offset(ref, scan, zone)
        out.append(np.clip(shifted(scan[..., :3], -dx, -dy)[rows], 0, 255).astype(np.uint8))
    return out


def _agreement(stack):
    """(median RGB, median absolute spread, worst channel) of the prints, per pixel."""
    a = np.stack(stack).astype(np.float32)
    med = np.median(a, axis=0)
    mad = np.median(np.abs(a - med), axis=0).max(axis=-1)
    return med.astype(np.float32), mad.astype(np.float32)


@functools.lru_cache(maxsize=2)
def _bottom(era="sv"):
    """(median, spread) of the weakness row, rule box and bottom border over every stage's ex prints of the era (one
    frame)."""
    sources, _, ref, _, _ = ERA[era]
    rows = slice(BOTTOM_Y0, H)
    return _agreement([p for kind in sources for p in _aligned(sources[kind], ref["ex"], REG["ex"], rows)])


def _zone(kind):
    """bool HxW: where the ex frame may be laid (name bar, weakness row and rule box, border), less what the card
    keeps (name, HP, icon, the Stage portrait and, on a Stage card, the tab's word)."""
    zone = np.zeros((H, W), bool)
    zone[:TOP_Y1] = True
    zone[BOTTOM_Y0:] = True
    x0, x1, y1 = BORDER
    zone[:, :x0] = zone[:, x1:] = True
    zone[:y1] = True
    # the boxes keep the card's own print inside the border only: the border is the ex print's darker silver all round
    # (an Illustration Rare's lighter border showed through where the boxes reached onto it: a light strip over the
    # name, a light block over the icon and on the right border)
    ix0, iy0, ix1, iy1 = INNER
    for bx0, by0, bx1, by1 in (NAME_BOX, ICON_BOX, FOOTER_BOX):
        zone[max(by0, iy0):min(by1, iy1), max(bx0, ix0):min(bx1, ix1)] = False
    y0, y1 = ROW_BAND
    for x0, x1 in ROW_SPANS:
        zone[y0:y1, x0:x1] = False
    if kind:
        cx, cy, r = PORTRAIT
        yy, xx = np.mgrid[:H, :W]
        zone &= np.hypot(xx - cx, yy - cy) > r
    return zone


def _alpha(mad, zone):
    """The frame's coverage: agreeing pixels (AGREE's ramp) in the zone, the holes they enclose (lettering, whose
    edges the prints' grain spreads) filled."""
    lo, hi = AGREE
    a = np.clip((hi - mad) / (hi - lo), 0, 1) * zone
    solid = fill_holes(a > 0.5, HOLE) & zone
    a[solid] = 1
    return a


def _strip(med, a):
    """The "Evolves from" strip without its line: on each of its rows, the line's letters ("Evolves from" itself agrees
    on every print, the name does not) are filled along the row from the strip either side."""
    y0, y1 = STRIP_ROWS
    nx0, x1 = NAME_BOX[0], STRIP_X[1]
    lum = _lum(med)
    for y in range(y0, y1):
        on = a[y, nx0:x1] > 0.9
        if on.mean() < STRIP_SHARE:
            continue
        body = float(np.median(lum[y, nx0:x1][on]))
        letters = on & (lum[y, nx0:x1] < body - LETTER_DARK)
        clean = on & ~(dilate(letters[None], 1)[0])
        xs = np.flatnonzero(clean) + nx0
        if len(xs) < 2:
            continue
        gap = np.arange(xs[0], xs[-1] + 1)
        gap = gap[~clean[gap - nx0]]
        for c in range(3):
            med[y, gap, c] = np.interp(gap, xs, med[y, xs, c])
        a[y, gap] = 1


def _put_strip(med, a):
    """The "Evolves from" strip of STRIP_FROM's frame (_strip: every one of its rows agrees on 45 prints, its line
    taken off clean), moved onto this frame and laid there, its rows whole. The strip box holds the same pieces on the
    Stage 1 and Stage 2 frames of both eras (their frames lie 2 levels apart): from fewer prints the rows the names
    cross disagree and were left half laid, so the old line showed through (the Mega Evolution era's 9 and 7 Stage ex;
    Scarlet & Violet's Stage 2 frame's top rows)."""
    era, kind = STRIP_FROM
    piece = _assets(kind, era)[0]
    y0, y1 = STRIP_ROWS
    x0, x1 = NAME_BOX[0], STRIP_X[1]
    dx, dy = offset(med, piece[..., :3], (x0, y0, x1, y1))
    piece = shifted(piece, -dx, -dy)
    pa = piece[..., 3] / 255
    for y in range(y0, y1):
        if (pa[y, x0:x1] > 0.9).mean() >= STRIP_SHARE:
            med[y, x0:x1] = piece[y, x0:x1, :3]
            a[y, x0:x1] = pa[y, x0:x1]


def _plain_copyright(med, a):
    """The bottom border under the copyright line without it (the prints' years differ): each row blended from the
    border either side of COPYRIGHT_BOX."""
    x0, y0, x1, y1 = COPYRIGHT_BOX
    s = COPYRIGHT_SIDE
    t = ((np.arange(x0, x1) - x0 + 0.5) / (x1 - x0))[:, None]
    for y in range(y0, y1):
        left, right = med[y, x0 - s:x0].mean(axis=0), med[y, x1:x1 + s].mean(axis=0)
        med[y, x0:x1] = left * (1 - t) + right * t
    a[y0:y1, x0:x1] = 1


def copyright(out, canvas):
    """The card's own copyright line (canvas's) set on the ex border (out): its ink read as how far each pixel is from
    the old border towards the line's darkest."""
    x0, y0, x1, y1 = COPYRIGHT_BOX
    lum = _lum(canvas[y0:y1, x0:x1])
    # the border under the line, pixel by pixel (it shades both ways): the thin dark letters closed over
    bg = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, np.ones(COPYRIGHT_CLOSE, np.uint8))
    ink = float(np.percentile(lum, COPYRIGHT_INK))
    if float(bg.mean()) - ink < 30:                 # no line there
        return
    c = np.clip((bg - lum) / np.maximum(bg - ink, 1), 0, 1)
    c[c < COPYRIGHT_FLOOR] = 0                      # the border's grain
    rgb = np.median(canvas[y0:y1, x0:x1, :3][c > 0.8], axis=0)
    with layers.kind("copyright"):
        out[y0:y1, x0:x1, :3] = out[y0:y1, x0:x1, :3] * (1 - c[..., None]) + rgb * c[..., None]


def _slash_only(a):
    """In HP_BOX, only the slash: what of the frame there joins the frame outside it (the HP label, which ex prints set
    where their digits leave it, does not)."""
    x0, y0, x1, y1 = HP_BOX
    on = (a > 0.5).astype(np.uint8)
    n, labels = cv2.connectedComponents(on, connectivity=8)
    box = np.zeros(a.shape, bool)
    box[y0:y1, x0:x1] = True
    joined = np.unique(labels[(labels > 0) & ~box])
    slash = dilate(np.isin(labels, joined) & (labels > 0), 1)        # with its soft rim
    a[box & ~slash] = 0


def assets(kind, era="sv"):
    """(ex frame RGBA float32 733x1024: the median of the ex prints, alpha where it is laid; bool HxW: what the
    Illustration Rares alone print there, taken off; RGB: the Illustration Rares' median, which a card is registered
    on) for stage kind 0, 1 or 2 of the era (ERA). Built once (a minute or two)."""
    sources, ir_sources, ref, _, tag = ERA[era]
    frame_path, off_path, ir_path = (_asset(f"{tag}{n}-{kind}.png") for n in ("frame", "off", "ir"))
    with _lock:
        if frame_path.exists() and off_path.exists() and ir_path.exists():
            return load_rgba(frame_path), load_rgba(off_path)[..., 3] > 127, load_rgba(ir_path)
        med, mad = _agreement(_aligned(sources[kind], ref["ex"], REG["ex"]))
        med[BOTTOM_Y0:], mad[BOTTOM_Y0:] = _bottom(era)
        ir_med, ir_mad = _agreement(_aligned(ir_sources[kind], ref["ir"], REG["ir"]))
        zone = _zone(kind)
        a = _alpha(mad, zone)
        x0, y0, x1, y1 = RULE                   # the rule box is solid: everything its outline encloses
        a[y0:y1, x0:x1][fill_holes(a[y0:y1, x0:x1] > 0.5)] = 1
        if kind and (era, kind) == STRIP_FROM:
            _strip(med, a)
        elif kind:
            _put_strip(med, a)
        _slash_only(a)
        _plain_copyright(med, a)
        lo, _ = AGREE
        x0, y0, x1, y1 = LETTER_BOX             # the Stage tab's lozenge: the ex print's whole (its word too)
        a[y0:y1, x0:x1][a[y0:y1, x0:x1] > LOZENGE] = 1
        # what the Illustration Rares print that the ex frame does not cover whole (their weakness row lies 0.7 px
        # lower: its labels' rims would show round the ex ones)
        own = (ir_mad < lo) & zone & (a < 0.98) & (np.abs(ir_med - med).max(-1) > OWN_DIFF)
        off = dilate(own, OFF_GROW) & zone
        frame = np.dstack([med, a * 255]).astype(np.float32)
        ir = np.dstack([ir_med, np.full((H, W), 255, np.float32)])
        save_rgba(frame, frame_path)
        save_rgba(np.dstack([np.zeros((H, W, 3), np.float32), off * 255.0]), off_path)
        save_rgba(ir, ir_path)
        return frame, off, ir


@functools.lru_cache(maxsize=6)
def _assets(kind, era="sv"):
    return assets(kind, era)


def star_off(canvas):
    """(bool HxW: the rarity star and its rim, its gold as RGB, its centre x) or None when no gold star is found."""
    x0, y0, x1, y1 = STAR_ZONE
    hue, sat, val = hsv(canvas[y0:y1, x0:x1, :3])
    (h0, h1), s, v = GOLD
    gold = (hue >= h0) & (hue <= h1) & (sat >= s) & (val >= v)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(gold.astype(np.uint8))
    (a0, a1), (s0, s1) = STAR_AREA, STAR_SIZE
    fits = [i for i in range(1, n) if a0 <= stats[i, cv2.CC_STAT_AREA] <= a1
            and s0 <= stats[i, cv2.CC_STAT_WIDTH] <= s1 and s0 <= stats[i, cv2.CC_STAT_HEIGHT] <= s1]
    if not fits:
        return None
    i = max(fits, key=lambda j: stats[j, cv2.CC_STAT_AREA])
    star = np.zeros((H, W), bool)
    star[y0:y1, x0:x1] = labels == i
    fill = np.median(canvas[star, :3], axis=0)
    ys, xs = np.nonzero(star)
    return dilate(star, STAR_GROW), fill.astype(np.float32), float(xs.min() + xs.max()) / 2


def retyped(canvas, type_name):
    """An Illustration Rare on another type: its frame carries no type colour (as an Ultra Rare's or a Special
    Illustration Rare's does not), so only the name-bar icon changes, set in the white ring the print sets it in."""
    ring = dual.white_ring(canvas)
    out = dual.bare(canvas, radius=dual.RING_OFF if ring else dual.ICON_OFF)
    (x, y), r = dual.ICON_AT, dual.ICON_R
    with layers.kind("type_icon"):
        if ring:
            yy, xx = np.mgrid[:H, :W]
            ts.stamp(out, np.clip(r * dual.RING_SHARE + 0.5 - np.hypot(xx - x, yy - y), 0, 1).astype(np.float32), WHITE)
        compose.energy(type_name, x, y, r, out, kind="name")
    return out


def name_off(canvas, card):
    """bool HxW: the card's name and HP as the card prints them (set in the regular layout, found near there)."""
    from . import modern
    regular = dict(card, family="regular")
    return dilate(modern.ink_near(canvas, modern._cover(modern._drawn(modern._name, regular), ("name", "hp", "logo")),
                                  REACH), modern.MARK_GROW)


def _inpainted(canvas, mask):
    key = hashlib.sha256(np.ascontiguousarray(canvas, np.float32).tobytes() + mask.tobytes()).hexdigest()[:16]
    out = cache.path("art", f"irex-v{ASSET_VERSION}-{key}.png")
    if out.exists():
        return load_rgba(out)
    art = inpaint.inpaint(canvas, mask)
    save_rgba(art, out)
    return art


def make(canvas, card):
    """The card (set as the Illustration Rare it is, edits and all) made ex. -> RGBA float32 733x1024"""
    from . import frame
    kind = _kind(card)
    era = era_of(card.get("id")) or "sv"
    ex_frame, _, ir = _assets(kind, era)
    dx, dy = offset(ir, canvas, REG["ir"])          # the card's print, off the Illustration Rares' median
    ex_frame = shifted(ex_frame, dx, dy)
    a, own = _laid(kind, era, dx, dy)               # the name bar (Stage tab, strip, line) the card's own
    star = star_off(canvas)
    mask = own | name_off(canvas, card)
    fx0, fy0, fx1, fy1 = FLAVOR
    flavour = np.zeros((H, W), bool)
    flavour[fy0:fy1, fx0:fx1] = True
    mask |= flavour                             # whole: LaMa would carry on letters the mask cut through
    if star is not None:
        mask |= star[0]
    art = _inpainted(canvas, mask) if mask.any() else canvas.copy()
    out = art.copy()
    with layers.kind("ex_frame"):
        out[..., :3] = art[..., :3] * (1 - a[..., None]) + ex_frame[..., :3] * a[..., None]
        layers.record(a)
    copyright(out, canvas)
    ex = dict(card, family="ex")
    compose.name_bar_text(out, ex, frame.profile(card["type"]), ex=True, logo=ex_logo(era), inks=ERA[era][3])
    if star is not None:
        _, gold, cx = star
        cover = compose.rarity_mark("double", cx - 7, compose.FOOTER["rarity"]["*"]["base"])
        with layers.kind("rarity"):
            ts.stamp(out, cover, gold, (WHITE, *STAR_EDGE))
    out[..., 3] = canvas[..., 3]
    return out


def build_all():
    """Every era's and stage's frame, and its plate when there is a TCG Live extract (prepare). -> [(era, stage)]"""
    for era in ERAS:
        for kind in ERA[era][0]:
            _assets(kind, era)
            if tcg.TCGLIVE:
                _plate_assets(kind, era)
        _logo_assets(era)
    return [(era, kind) for era in ERAS for kind in ERA[era][0]]


# ---------------------------------------------------------------- the name bar and the ex logo
# The card keeps its own name bar (the user's call, 2026-11-21: the ex frame's swoosh, under-bar and slash taken off):
# inside the border above TOP_Y1 nothing of the ex frame is laid and nothing the Illustration Rare alone prints is taken
# off, so its Stage tab (a Stage card's portrait ring, "Evolves from" strip and line, the slash at the strip's end too)
# stays as printed (or as edited: modern.compose_card set it); only its name and HP are set again, the ex logo after
# the name.
NAME_BAR = (INNER[0], INNER[1], INNER[2], TOP_Y1)      # x0, y0, x1, y1
# The ex logo as the era's ex full arts print it, in its white keyline (frame.ex_logo is Absol ex's, on a dark name bar,
# and took bits of the bar along): each print's logo in a box LOGO_MARGIN px round where the composers set the Absol
# sprite, matched to the prints' median on Absol's logo shape (LOGO_SHIFT px at most: names end where their letters do),
# their median the logo. Its alpha is what its near-black outline (LOGO_DARK, agreeing) encloses (its silver differs from
# print to print: some let the art show through) and, LOGO_KEYLINE px round it, where the prints agree (AGREE): its
# white keyline. Its plate from the same boxes (logo_assets).
LOGO_MARGIN = 4
LOGO_SHIFT = 14                     # px a print's logo may lie off where the composers set it
LOGO_PASSES = 3                     # median, each print matched to it, again
LOGO_KEYLINE = 2                    # px: the white keyline round the shape (above and beside it)
LOGO_DARK, LOGO_ROW = 80, 5           # levels under which the outline is ink; px of it a row of the logo prints


def _laid(kind, era, dx, dy):
    """(alpha 0..1 HxW of the ex frame laid on the card, bool HxW of what the Illustration Rare alone prints, taken
    off), moved onto the card's print by (dx, dy); the name bar left the card's (NAME_BAR)."""
    ex_frame, own, _ = _assets(kind, era)
    a = np.clip(shifted(ex_frame, dx, dy)[..., 3] / 255, 0, 1)
    own = shifted(own.astype(np.float32), dx, dy) > 0.5
    x0, y0, x1, y1 = NAME_BAR
    a[y0:y1, x0:x1] = 0
    own[y0:y1, x0:x1] = False
    return a, own


def _source_drawn(card_id):
    """What the composers set on the ex print's name bar (name, Absol's ex logo, HP) and Stage strip ("Evolves from"
    line)."""
    from . import frame, modern
    card = modern.read_card(card_id)
    era = era_of(card_id) or "sv"
    blank = np.zeros((H, W, 4), np.float32)
    with layers.recording() as drawn:
        compose.name_bar_text(blank, dict(card, family="ex"), frame.profile(card["type"]), ex=True, inks=ERA[era][3])
        if card.get("stage") and card.get("evolves_from"):
            stage.evolves_line(blank, card["evolves_from"], stage.evolves_right(dict(card, family="ex")))
    return drawn


def _logo_box():
    """((x, y) of the logo's box off the Absol sprite's top-left, (h, w)): its shape's bounding box, LOGO_MARGIN px
    round."""
    from . import frame
    (_, alpha, *_), _, _ = frame.ex_logo()
    ys, xs = np.nonzero(alpha > 0.05)
    m = LOGO_MARGIN
    return (int(xs.min()) - m, int(ys.min()) - m), (int(ys.max() - ys.min()) + 1 + 2 * m,
                                                    int(xs.max() - xs.min()) + 1 + 2 * m)


def _logo_shape():
    """float32 h x w: the Absol sprite's logo shape in _logo_box's box (the logo's outline is the same on every print)."""
    from . import frame
    (_, alpha, *_), _, _ = frame.ex_logo()
    (bx, by), (h, w) = _logo_box()
    m = LOGO_MARGIN
    padded = np.pad(alpha, m)
    return np.ascontiguousarray(padded[by + m:by + m + h, bx + m:bx + m + w], np.float32)


def _logo_at(patch, template, shape):
    """(x, y): where in patch (RGB, LOGO_SHIFT px round the box) the template (RGB, the box) matches best, on the
    logo's shape only (the art round it differs from print to print)."""
    res = cv2.matchTemplate(_lum(patch), _lum(template), cv2.TM_SQDIFF, mask=(shape > 0.5).astype(np.float32))
    _, _, (x, y), _ = cv2.minMaxLoc(res)
    return int(x), int(y)


def logo_assets(era="sv"):
    """(RGBA float32 h x w: the ex logo as the era's ex full arts print it, alpha where they agree; its plate float32
    h x w, or None without a TCG Live extract) in _logo_box's box. Built once."""
    from . import foil
    sources, _, _, _, tag = ERA[era]
    front_path, plate_path = _asset(f"{tag}logo.png"), _asset(f"{tag}logo-plate.png")
    plates = bool(tcg.TCGLIVE)
    with _lock:
        if not front_path.exists() or (plates and not plate_path.exists()):
            (_, (h, w)), s, m = _logo_box(), LOGO_SHIFT, LOGO_MARGIN
            fronts, plate_patches = [], []
            for i in (i for k in sources for i in sources[k]):
                drawn = _source_drawn(i)
                if "logo" not in drawn:
                    continue
                ys, xs = np.nonzero(drawn["logo"] > 0.05)
                y0, x0 = int(ys.min()) - m - s, int(xs.min()) - m - s
                box = (slice(y0, y0 + h + 2 * s), slice(x0, x0 + w + 2 * s))
                fronts.append(tcg.scan(i)[box][..., :3].astype(np.float32))
                if plates:
                    plate_patches.append(foil.plate(foil.printings(i)["base"])[box].astype(np.float32))
            shape = _logo_shape()
            at = [(s, s)] * len(fronts)                 # each patch's logo box's top-left (x, y)
            for _ in range(LOGO_PASSES):
                med = np.median(np.stack([f[y:y + h, x:x + w] for f, (x, y) in zip(fronts, at)]), axis=0)
                at = [_logo_at(f, med, shape) for f in fronts]
            med, mad = _agreement([f[y:y + h, x:x + w] for f, (x, y) in zip(fronts, at)])
            lo, hi = AGREE
            # the logo: Absol's shape opened (specks off), down to the last row its near-black outline prints in (Absol's
            # shape took thin strips of its bar along under it)
            outline = (_lum(med) < LOGO_DARK) & (mad < hi)
            bottom = int(np.flatnonzero(outline.sum(axis=1) >= LOGO_ROW)[-1])
            opened = cv2.morphologyEx((shape > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            inside = largest_filled(opened)
            inside[bottom + 1:] = False
            ring = dilate(inside, LOGO_KEYLINE)
            ring[bottom + 1:] = False                        # under it: the prints' under-bar, half agreeing
            agree = np.clip((hi - mad) / (hi - lo), 0, 1) * ring
            a = np.maximum(inside, np.where(largest_filled((agree > 0.5) | inside), agree, 0)).astype(np.float32)
            save_rgba(np.dstack([med, a * 255]), front_path)
            if plates:
                p = np.median(np.stack([q[y:y + h, x:x + w] for q, (x, y) in zip(plate_patches, at)]), axis=0)
                save_rgba(np.dstack([p, p, p, np.full(p.shape, 255, np.float32)]), plate_path)
        front = load_rgba(front_path)
        front[..., 3] /= 255
        return front, (load_rgba(plate_path)[..., 0] if plate_path.exists() else None)


@functools.lru_cache(maxsize=2)
def _logo_assets(era="sv"):
    return logo_assets(era)


def ex_logo(era="sv"):
    """The era's ex logo as a sprite for compose.name_bar_text (frame.ex_logo's shape: (sprite, left x, right x)),
    set where Absol's would be."""
    from . import frame
    (_, _, _, _, (ox, oy)), left, right = frame.ex_logo()
    (bx, by), _ = _logo_box()
    front, _ = _logo_assets(era)
    x, y = ox + bx, oy + by
    return (front[..., :3].copy(), front[..., 3].copy(), x, y, (x, y)), left, right


# ---------------------------------------------------------------- holofoil
# An Illustration Rare's foil (TCG Live: SunPillar, no etch, on all 240 of IR_SOURCES and ME_IR_SOURCES) made ex: its
# own plate, edited as the card is (foil.build_modern on the card set as the Illustration Rare it is), with the ex
# frame's plate laid over it as the ex frame is laid over its print. The ex full arts' plates (Ultra Rare: SunPillar;
# Special Illustration Rare: SvUltra; the same frame on both) print the weakness row's lines, the rule box (its words
# cut out) and the border the same on every print: their per-pixel median (each print's name, logo, HP and "Evolves
# from" line left out, as the composers set them) is the frame's plate (plate_assets), laid where the frame is laid on
# the print (_laid). The name and HP are cut out, the ex logo set grey in its lit keyline, as those plates print them.
# The card keeps its shader: a Special Illustration Rare's etch follows its own art, which an Illustration Rare's art
# has none of.
PLATE_LEAVE = 5                     # px round each source's name, logo, HP and line left out of the median (REACH)
CUT_KINDS = ("name", "hp")          # set again by make(): cut out of the plate, as the ex prints cut them


def _source_plate(card_id, ref):
    """The print's plate (float32 HxW) with its name bar's and strip's print as NaN, moved onto ref's print by its
    frame (as _aligned)."""
    from . import foil
    dx, dy = offset(ref, tcg.scan(card_id), REG["ex"])
    p = shifted(foil.plate(foil.printings(card_id)["base"]), -dx, -dy).astype(np.float32)
    drawn = _source_drawn(card_id)
    leave = np.zeros((H, W), bool)
    for k in ("name", "logo", "hp", "evolves"):
        if k in drawn:
            leave |= drawn[k] > 0.05
    p[dilate(leave, PLATE_LEAVE)] = np.nan
    return p


def _nan_agreement(stack):
    """(median, median absolute spread) per pixel over the prints that show it; pixels none shows: the median filled
    from round them (cv2.inpaint), spread 0."""
    from . import foil
    a = np.stack(stack)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN pixels
        med = np.nanmedian(a, axis=0)
        mad = np.nanmedian(np.abs(a - med), axis=0)
    none = np.isnan(med)
    if none.any():
        med = foil.fill(np.nan_to_num(med), none)
        mad[none] = 0
    return med.astype(np.float32), mad.astype(np.float32)


def plate_assets(kind, era="sv"):
    """The ex frame's plate (float32 HxW 0..255) for stage kind 0, 1 or 2 of the era, in the frame's place (assets());
    the bottom (weakness row, rule box) every stage's prints' of the era, as _bottom. Every stage's built at once."""
    sources, _, ref, _, tag = ERA[era]
    paths = {k: _asset(f"{tag}plate-{k}.png") for k in sources}
    with _lock:
        if not all(path.exists() for path in paths.values()):
            ref_scan = tcg.scan(ref["ex"])
            every = {k: [_source_plate(i, ref_scan) for i in sources[k]] for k in sources}
            bottom = _nan_agreement([p for k in every for p in every[k]])[0][BOTTOM_Y0:]
            for k, path in paths.items():
                med, _ = _nan_agreement(every[k])
                med[BOTTOM_Y0:] = bottom
                save_rgba(np.dstack([med, med, med, np.full((H, W), 255, np.float32)]), path)
        return load_rgba(paths[kind])[..., 0]


@functools.lru_cache(maxsize=6)
def _plate_assets(kind, era="sv"):
    return plate_assets(kind, era)


def build_foil(card_id, card, canvas, original):
    """The holofoil of the card made ex (canvas: make()'s), in foil.build's shape: the card set as the Illustration Rare
    it is and its foil built as any card edited in place (foil.build_modern, which a Japanese Art Rare made English
    hands to japrint); on each plate what make() takes off is filled from round it, the ex frame's plate laid where
    the frame is, the name and HP cut out, the ex logo set as the ex prints' plates print it and the two stars as the
    card's plate printed its one. None when the print has no foil."""
    from . import foil, modern
    ir_card = dict(card, make_ex=False)
    with layers.recording() as ir_drawn:
        ir_canvas, _ = modern.compose_card(card_id, ir_card, original)
    built = foil.build_modern(card_id, ir_card, ir_canvas, ir_drawn, original)
    if built is None or (built.get("base") is None and built.get("reverse") is None):
        return None
    with layers.recording() as drawn:                       # what make() sets, on its own
        make(ir_canvas, card)
    kind, era = _kind(card), era_of(card.get("id") or card_id) or "sv"
    _, _, ir = _assets(kind, era)
    dx, dy = offset(ir, ir_canvas, REG["ir"])               # as make() lays the frame
    a, own = _laid(kind, era, dx, dy)
    frame_plate = shifted(_plate_assets(kind, era), dx, dy)
    logo_sprite = ex_logo(era)[0]
    _, logo_plate = _logo_assets(era)
    star = star_off(ir_canvas)
    off = own | name_off(ir_canvas, card)
    fx0, fy0, fx1, fy1 = FLAVOR
    off[fy0:fy1, fx0:fx1] = True
    if star is not None:
        off |= star[0]
    alpha = canvas[..., 3] / 255
    for key in ("base", "reverse"):
        if built.get(key) is None:
            continue
        spec, tex, *more = built[key]
        img = foil.card_space(tex).astype(np.float32)
        star_value = None
        if star is not None:                                # the old star's plate, inside its rim
            core = cv2.erode(star[0].astype(np.uint8), np.ones((2 * STAR_GROW + 1,) * 2, np.uint8)) > 0
            star_value = float(np.median(img[core])) if core.any() else None
        img = foil.fill(img, off & (a < 0.98))              # under the frame its plate is laid whole
        img = img * (1 - a) + frame_plate * a
        if "logo" in drawn and logo_plate is not None:      # where the sprite was set: its shape's box off the drawn
            ys, xs = np.nonzero(drawn["logo"] > 0.05)
            sy, sx = np.nonzero(logo_sprite[1] > 0.05)
            y0, x0 = int(ys.min() - sy.min()), int(xs.min() - sx.min())
            region = img[y0:y0 + logo_plate.shape[0], x0:x0 + logo_plate.shape[1]]
            c = logo_sprite[1][:region.shape[0], :region.shape[1]]
            region[:] = region * (1 - c) + logo_plate[:region.shape[0], :region.shape[1]] * c
        img = foil.cut(img, drawn, CUT_KINDS)
        if star_value is not None and "rarity" in drawn:
            img = img * (1 - drawn["rarity"]) + star_value * drawn["rarity"]
        built[key] = (spec, foil.plate_texture(img * alpha), *more)
    built["front"] = foil.front_texture(canvas)
    return built
