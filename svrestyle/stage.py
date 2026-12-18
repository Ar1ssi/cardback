"""The Stage pieces top left, as Scarlet & Violet and Mega Evolution print them: the STAGE tab, the silver ring with
the evolution portrait, the "Evolves from" strip, and on regular cards a silver swoosh in the name bar.

The pieces are meframe.stage_sprite's (lifted from me1 Kadabra and Alakazam). They sit at the same place on SV and
ME cards, regular and ex: checked on Kadabra and Alakazam (sv3.5, me1), Alakazam ex and Mega Venusaur ex. Every one
of those prints the same picture of the pre-evolution on the same light disc, so a portrait is lifted whole from a
card TCGdex lists as evolving from that Pokemon. A card id can be named instead: an SV / ME Stage card gives its
portrait, any other card the middle of its art window.

Besides Basic, Stage 1 and Stage 2 there are two custom stages, Mega (MEGA) and Tera (TERA): the Stage 1 pieces with
the tab reading MEGA or TERA.

When no SV / ME card evolves from the Pokemon (nothing does from a Stage 2: Mega Charizard ex made to evolve from
Charizard), the portrait is the Pokemon's Pokemon HOME render (PokeAPI): the prints' portraits are those renders, in
the same poses (Charmeleon, Ivysaur, Riolu, Clefairy; Kadabra mirrored), inked: a dark line round the figure and
where its shading turns sharply, colours a little richer and deeper (home_sprite). After it come the XY "M ... EX"
cards, which print the Pokemon they evolve from on a gold disc (the figure keyed off the gold and set on the modern
silver disc), then the Pokemon's official artwork (PokeAPI).
"""
import functools
import os
import re
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import cache, forms, frame, layers, meframe, tcg
from . import typeset as ts
from .imaging import dilate, fill_holes, hsv, load_rgba, luminance, save_rgba

W, H = 733, 1024
PORTRAIT_ERAS = ("sv", "me")      # card ids whose Stage cards print the portrait disc
ART_ERAS = PORTRAIT_ERAS + ("swsh", "sm")    # card ids whose art window is meframe.ART
MAX_TRIES = 3                     # candidate cards tried for a portrait before giving up
XY_ERAS = ("xy", "g1")            # XY and Generations: their "M ... EX" cards (TCGdex stage MEGA)
XY_DISC = (80.7, 112.9, 47.4)     # the gold portrait disc on those cards: centre x, y, radius (same on all measured)
XY_GOLD = (30, 62, 0.35, 0.5)     # the disc's gold: hue range (degrees), least saturation and value
XY_FLOOD = 14                     # per-channel step the gold background is flood-filled across (it shades radially)
XY_RIM = 4                        # px inside the disc's edge kept off the figure (the disc's own rim line)
ARTWORK_FILL = 0.8                # an official artwork's longer side, as a share of the disc's width
# A HOME render set as the prints set theirs (fitted on Charmeleon me02-013, Riolu me01-077, Clefairy me03-031 and
# Kadabra me01-056: each at 0.1625-0.17 of its render's size, its figure centred): the render's square canvas
# HOME_CANVAS of the disc's width, its figure centred; inked INK_UP times finer: the figure's edge INK_OUTLINE px in,
# and inner lines where the shading's slope (RGB levels per fine px, the render softened INK_SOFT fine px) runs from
# INK_LINES[0] to [1], at most INK_LINE_MAX; ink is the colour under it times INK_DARK. Then saturation times INK_SAT
# and the levels to the power INK_GAMMA (the prints' deeper shading).
HOME_CANVAS = 0.9
INK_UP, INK_OUTLINE, INK_SOFT, INK_LINES, INK_LINE_MAX, INK_DARK = 4, 1.0, 1.4, (3.0, 9.0), 0.8, 0.25
INK_SAT, INK_GAMMA = 1.2, 1.12
DISC_RIM, DISC_SMOOTH = 2.5, 6.0  # px: the disc's own rim, kept; blur the light disc is evened out with

# Parts of the stage sprite, by box (x0, y0, x1, y1); the ring is what is left. The strip's right end curls up
# into the regular cards' swoosh; ex cards keep their own bar swoosh. The tab is only its lettering (BASIC, STAGE1,
# STAGE2 sit on the same silver tab), so a card keeps its own tab and border (darker on ex cards).
TAB = meframe.STAGE_TAB
SWOOSH = (470, 0, 600, 94)
STRIP = (128, 86, 520, 126)
RING_UNDER_TAB = 62               # y: the ring's top runs under the tab from here; rows above stay the card's tab
# The ring is an annulus round the portrait disc: its pixels end ~72 px from the disc's centre. The sprite's cut-out
# also carries strays of the Mega Evolution border beyond it (a faint rectangle along the top edge, a bar left of the
# ring, 76-100 px out), invisible on that border but read as "a grey rectangle over the corner" and "a strip of bar
# past the card's left edge" on a Scarlet & Violet ex frame (blind card judges, 2026-11-06).
RING_OUT = 75
# Scarlet & Violet prints' ring is not the Mega Evolution sprite's: its outer rim is darker and it ends at r 62-63
# (radial profile measured on six SV Stage 1 / 2 regular ex prints: within 4 levels of each other to r 62, art and
# border beyond). An SV ex card gets the ring lifted off those prints: their per-pixel median over the annulus, which
# leaves out the art behind (it differs card to card) and the cut-out's stair-stepped fringe judges saw
# (2026-11-06: "stair-stepped compositing fringe", "doubled, smudged silver edges").
SV_RING_SOURCES = ("sv03-066", "sv04.5-054", "sv08.5-064", "sv02-086", "sv06-106", "sv07-028", "sv04-038",
                   "sv08-086")
SV_RING_R = (45.0, 62.5, 1.5)     # inner, outer radius, outer soft edge (px)
SV_RING_AGREE = (5.0, 10.0)     # median absolute spread across the prints (levels): frame below, art above
SV_RING_ART_SIDE = (-20.0, 110.0)  # degrees (0 right, 90 down): where art meets the ring; agreement decides there
SV_RING_VERSION = 4
SPECK = 40                        # px: smaller bits of a sprite are strays of its cut-out (one left of the ring)
REGULAR = ("tab", "ring", "strip", "disc", "swoosh")
EX = ("tab", "ring", "strip", "disc")
LETTER_BOX = (20, 32, 122, 58)    # x0, y0, x1, y1: the tab's lettering, inside its silver lozenge
TAB_LETTERS = 0.5                 # HSV value under which a lozenge pixel is lettering (dark grey on light silver)
LETTER_GROW = 2                   # px around the letters: their light rim

MEGA = 3                          # the custom Mega stage
TERA = 4                          # the custom Tera stage
TAB_WORDS = {MEGA: "MEGA", TERA: "TERA"}   # custom stages: the word their tab reads
# No print has a MEGA tab. Verdana Bold, widened and slanted forward, matches the STAGE lettering best of 25 bold
# faces (Tahoma Bold next; squared G, pointed A): fitted letter by letter on the S, T, A, G and E of the me1 STAGE 1
# and STAGE 2 tabs. Set like them: dark fill, white rim, thin dark edge, the word centred where all three tabs
# centre theirs. Without Verdana, Tahoma Bold, then Gill Sans Bold.
MEGA_FONTS = ("verdanab.ttf", "tahomabd.ttf")
MEGA_CAP, MEGA_XSCALE, MEGA_SHEAR = 10.625, 1.4, 0.18   # px, width factor, slant (x per y, tops to the right)
LETTER_SHIFT = 3                  # px a scan's tab lettering may sit off the me1 tabs'
LETTER_COVER = LETTER_GROW + 1    # px wiped round the letters' fill: their rim, edge and a scan's blur
TAB_SILVER = (0.16, 0.25)         # saturation under, HSV value over: a tab pixel, not art showing by it
MIN_CLEAN = 6                     # tab px of a row free of letters that give the row's shade
MIN_CLEAN_COLUMN = 3              # same for a column
SHADE_SMOOTH = 5                  # px the column shading is averaged over
STRAY = 25                        # RGB levels off the rebuilt tab at which a px by the letters is left-over rim
TAB_SHOWN = 0.6                   # share of the lozenge in tab silver for a canvas to have a tab of its own
MEGA_CENTRE, MEGA_BOTTOM = 69, 50                        # ink box's middle x and last row, as BASIC and STAGE
MEGA_RIM, MEGA_EDGE = 2.2, 0.8                           # px: white rim, then the thin dark edge round it
MEGA_SOFT = 0.3                                          # px blur: the scans' lettering is a touch soft
MEGA_GAP = 2                                             # px between letters at their closest (STAGE / BASIC: 2-3)
MEGA_INK = {"fill": (70, 70, 74), "rim": (255, 252, 255), "edge": (110, 110, 114)}  # sampled on me1 tabs and scans
MEGA_VERSION = 6                                         # bump when the MEGA tab sprite changes (cached)
WORD_SS = 8                                              # supersampling for the tab lettering

# The "Evolves from" line is not Gill Sans but a Frutiger-style italic ('f' without a descender), its strokes 2 px
# wide: Segoe UI Semibold Italic, widened and tightened, matches it (fitted on the TCG Live prints of Kadabra and
# Alakazam ex of sv3.5, Kadabra me1, Breloom and Yanma ex sv10, Steven's Metang and Metagross ex, Cynthia's Garchomp
# ex, Team Rocket's Spidops me2.5: 15% closer than Segoe UI Bold Italic, whose 3 px strokes read bolder than the
# print). Without it, Segoe UI Bold Italic as first fitted; without Segoe UI, Gill Sans Bold Italic as first measured.
EVOLVES_FACES = (("seguisbi.ttf", dict(size=16.5, xscale=1.085, tracking=-0.3, base=110.75)),
                 ("segoeuiz.ttf", dict(size=19.6, xscale=0.9, tracking=-0.6, base=112)))
EVOLVES_FALLBACK = dict(face=ts.BOLD_ITALIC, size=17.5, xscale=1.0, tracking=0.0, base=111)
EVOLVES_X, EVOLVES_RIGHT = 143, 490
STRIP_PAD = 8                     # px the "Evolves from" line keeps from the strip's end
# Mega Evolution ex cards (me1 Mega Venusaur, me3 Mega Clefable) end the strip under the "Mega-Evolved form of"
# badge, which starts here.
MEGA_STRIP_END = 408
# Another ex card's strip is lit as far as its slanted end (x 390-416): the prints squeeze a long line to end by here
# (Team Rocket's Nidoking ex sv10-119, Crobat ex sv10-122, Persian ex sv10-150: 395-396).
EX_EVOLVES_RIGHT = 396
# The strip itself on a card: the rows about the Stage sprite strip's (STRIP_PLAY px either way: Mega Evolution prints
# it on rows 95-115, Scarlet & Violet a row lower and a row taller) whose pixels are silver (RGB spread under
# STRIP_SILVER; its letters too) for at least STRIP_SILVER_SHARE of the way to MEGA_STRIP_END. The name bar above and
# the art below are coloured; a grey stretch of art is not silver all along. A row past the sprite strip's is the
# strip's only where it runs flat along it as the strip's rows do (STRIP_FLAT: within [0] levels of the row's median
# for [1] of the way): a Metal card's name bar (sv10-145) and grey art below it (sv10-144) are silver but grained.
STRIP_PLAY, STRIP_SILVER, STRIP_SILVER_SHARE, STRIP_FLAT = 3, 24, 0.9, (6, 0.6)


# ---------------------------------------------------------------- pieces
@functools.lru_cache(maxsize=1)
def _boxes():
    def box(b):
        m = np.zeros((H, W), bool)
        x0, y0, x1, y1 = b
        m[y0:y1, x0:x1] = True
        return m
    cx, cy, r = meframe.PORTRAIT_DISC
    yy, xx = np.mgrid[:H, :W]
    disc = np.hypot(xx - cx, yy - cy) < r
    swoosh = box(SWOOSH)
    strip = box(STRIP) & ~swoosh & ~disc
    tab = letters(basic_tab()) | letters(meframe.stage_sprite(1)) | letters(meframe.stage_sprite(2))
    for word in TAB_WORDS.values():
        tab |= letters(word_tab(word))
    tab = dilate(tab, LETTER_GROW)
    annulus = np.hypot(xx - cx, yy - cy) < RING_OUT
    return {"tab": tab, "swoosh": swoosh, "strip": strip, "disc": disc,
            "ring": annulus & ~(box((TAB[0], TAB[1], TAB[2], RING_UNDER_TAB)) | swoosh | strip | disc)}


def strip_shape(image):
    """bool HxW: the "Evolves from" strip itself, in the strip box (its own rows on this card: not the name bar above
    it or the art below)."""
    x0, y0, x1, y1 = STRIP
    # the sprite strip's rows: those it runs along (the ring's rim reaches into the box above and below them)
    rows = y0 + np.flatnonzero((meframe.stage_sprite(1)[y0:y1, x0:MEGA_STRIP_END, 3] > 128).mean(axis=1) > 0.5)
    lo, hi = rows.min() - STRIP_PLAY, rows.max() + 1 + STRIP_PLAY
    rgb = image[lo:hi, x0:MEGA_STRIP_END, :3].astype(np.float32)
    silver = (rgb.max(axis=-1) - rgb.min(axis=-1) < STRIP_SILVER).mean(axis=1) >= STRIP_SILVER_SHARE
    flat = ((np.abs(rgb - np.median(rgb, axis=1, keepdims=True)).max(axis=-1) <= STRIP_FLAT[0]).mean(axis=1)
            >= STRIP_FLAT[1])
    silver &= flat | ((np.arange(lo, hi) >= rows.min()) & (np.arange(lo, hi) <= rows.max()))
    out = np.zeros(image.shape[:2], bool)
    middle = (rows.min() + rows.max()) // 2 - lo
    if not silver[middle]:
        return out
    top, bottom = middle, middle + 1             # the run of silver rows through the sprite strip's middle
    while top > 0 and silver[top - 1]:
        top -= 1
    while bottom < len(silver) and silver[bottom]:
        bottom += 1
    out[lo + top:lo + bottom, x0:x1] = True
    return out


def under_tab(sprite):
    """bool HxW: what a stage sprite has in the tab box besides the BASIC tab itself (the ring's top)."""
    out = np.zeros((H, W), bool)
    x0, y0, x1, y1 = TAB
    out[y0:y1, x0:x1] = ((sprite[..., 3] > 25) & ~(basic_tab()[..., 3] > 128))[y0:y1, x0:x1]
    return out


def letters(sprite):
    """bool HxW: the tab lettering of a stage sprite or the BASIC tab."""
    _, _, val = hsv(sprite[..., :3])
    out = np.zeros((H, W), bool)
    x0, y0, x1, y1 = LETTER_BOX
    out[y0:y1, x0:x1] = ((val < TAB_LETTERS) & (sprite[..., 3] > 128))[y0:y1, x0:x1]
    return out


def part_mask(parts):
    """bool HxW: where the named parts of a stage sprite lie."""
    out = np.zeros((H, W), bool)
    for p in parts:
        out |= _boxes()[p]
    return out


def basic_tab():
    """RGBA 733x1024: the BASIC tab of me1 Abra (type-independent, like the STAGE tabs)."""
    out = cache.path("assets", f"me-v{meframe.ASSET_VERSION}", "basic-tab.png")
    if out.exists():
        return load_rgba(out)
    card = tcg.scan(meframe.BASIC_PSYCHIC)
    _, sat, val = hsv(card[..., :3])
    alpha = np.zeros((H, W), np.float32)
    x0, y0, x1, y1 = TAB
    alpha[y0:y1, x0:x1] = (((sat < 0.16) & (val > 0.25)) | (val < TAB_LETTERS))[y0:y1, x0:x1]
    sprite = card.copy()
    sprite[..., 3] = cv2.GaussianBlur(alpha, (3, 3), 0.6) * 255
    save_rgba(sprite, out)
    return sprite


def sprite_of(stage):
    """RGBA 733x1024: the Stage pieces of stage 1, 2, MEGA or TERA."""
    if stage == MEGA:
        return mega_tab()
    if stage == TERA:
        return tera_tab()
    return meframe.stage_sprite(stage)


def _font_file(name):
    """Path of a font file in the fonts folder or the system font folders, or None."""
    dirs = [ts._font_dir, Path(os.environ.get("WINDIR", "C:/Windows"), "Fonts"),
            Path(os.environ.get("LOCALAPPDATA", "~"), "Microsoft", "Windows", "Fonts"),
            "/usr/share/fonts/truetype/msttcorefonts", "/Library/Fonts"]
    return next((str(Path(d, name)) for d in dirs if d and Path(d, name).exists()), None)


def _glyph(font, ch, xscale, shear, strokes):
    """One letter's coverage (h x w, 1x) grown by each stroke width, slanted and widened."""
    w, h, base = int(font.getlength(ch)) + 30 * WORD_SS, 40 * WORD_SS, 30 * WORD_SS
    out = []
    for stroke in strokes:
        img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(img).text((8 * WORD_SS, base), ch, font=font, fill=255, anchor="ls",
                                 stroke_width=round(stroke * WORD_SS), stroke_fill=255)
        img = img.transform(img.size, Image.AFFINE, (1, shear, -shear * base, 0, 1, 0), Image.BICUBIC)
        out.append(np.asarray(img.resize((max(1, round(w * xscale / WORD_SS)), h // WORD_SS), Image.BOX),
                              np.float32) / 255)
    return out


def _word(path, text, cap, xscale, shear, strokes, gap):
    """Coverage (h x w, 1x) of text grown by each stroke width, and the fill's ink left, right and bottom. Letters are
    set one by one, each `gap` px from the last at their closest row, as the printed tabs space them (a font's own
    spacing is wider at this weight and width)."""
    size = 4.0
    while True:                          # font size whose E is `cap` px tall
        box = ImageFont.truetype(path, round(size * WORD_SS)).getbbox("E")
        if (box[3] - box[1]) / WORD_SS >= cap or size > 60:
            break
        size += 0.25
    font = ImageFont.truetype(path, round(size * WORD_SS))
    glyphs = [_glyph(font, ch, xscale, shear, strokes) for ch in text]
    h = glyphs[0][0].shape[0]
    out = [np.zeros((h, sum(g[0].shape[1] for g in glyphs)), np.float32) for _ in strokes]
    right = np.full(h, -1)               # per row, the last column the word's fill reaches so far
    for g in glyphs:
        ink = g[0] > 0.5
        left = np.where(ink.any(axis=1), ink.argmax(axis=1), -1)
        rows = (left >= 0) & (right >= 0)
        if rows.any():
            x = int(np.max(right[rows] - left[rows])) + 1 + gap
        else:                            # first letter, or no row shared with the last: by ink boxes
            x = int(right.max() - left[left >= 0].min()) + 1 + gap if (right >= 0).any() else 0
        for layer, src in zip(out, g):
            region = layer[:, x:x + src.shape[1]]
            np.maximum(region, src[:, :region.shape[1]], out=region)
        cols = np.where(ink.any(axis=1), ink.shape[1] - 1 - ink[:, ::-1].argmax(axis=1), -1)
        right = np.where(cols >= 0, np.maximum(right, x + cols), right)
    ys, xs = np.nonzero(out[0] > 0.5)
    return out, (xs.min(), xs.max(), ys.max())


@functools.lru_cache(maxsize=1)
def _lozenge():
    """bool HxW: the tab's silver lozenge in the letter box (the BASIC tab's), a px short of its outline."""
    inside = fill_holes(basic_tab()[..., 3] > 128) & _letter_box()
    return cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


_letterings = cache.Recent(4 << 20)       # _lettering's last answers, by the image's tab


def _lettering(image):
    """bool HxW: the tab lettering image prints, with its rim and edge: BASIC, STAGE 1 or STAGE 2 as the me1 tabs
    set them, up to LETTER_SHIFT px off, whichever has its fill darkest against its rim there. A sprite's see-through
    px in the tab count too (Kadabra's cut-out 1).
    Only the image's pixels in the tab's lozenge count, and a card set again after an edit shows the same tab (asked
    for twice at each render, four times on a dual-type card): the last answers are kept by those pixels."""
    ys, xs = np.nonzero(_lozenge())
    if not ys.size:
        return _find_lettering(image)
    key = cache.digest(image[ys.min():ys.max() + 1, xs.min():xs.max() + 1], LETTER_SHIFT, LETTER_GROW, LETTER_COVER)
    held = _letterings.get(key)
    if held is None:
        held = _find_lettering(image)
        _letterings.put(key, held, held.nbytes)
    return held.copy()


def _find_lettering(image):
    _, _, val = hsv(image[..., :3])
    inner = _lozenge()
    best, found = -np.inf, None
    for sprite in (basic_tab(), meframe.stage_sprite(1), meframe.stage_sprite(2)):
        fill = letters(sprite)
        for dy in range(-LETTER_SHIFT, LETTER_SHIFT + 1):
            for dx in range(-LETTER_SHIFT, LETTER_SHIFT + 1):
                at = np.roll(fill, (dy, dx), (0, 1)) & inner
                rim = dilate(at, LETTER_GROW) & ~at & inner
                if not at.any() or not rim.any():
                    continue
                contrast = val[rim].mean() - val[at].mean()
                if contrast > best:
                    best, found = contrast, at
    if image.shape[2] == 4:
        found = found | (inner & (image[..., 3] < 128))
    return dilate(found, LETTER_COVER) & inner


def fill_gaps(shade, known):
    """shade (n x 3) with its unknown entries taken along from the known ones."""
    if not known.any():
        return np.nan_to_num(shade)
    at = np.arange(len(shade))
    for c in range(3):
        shade[~known, c] = np.interp(at[~known], at[known], shade[known, c])
    return shade


def blank_tab(image):
    """RGB 733x1024: image with its tab lettering taken off. The silver shades by row (light top, darker band
    below) plus by column (towards its rounded ends); both are read off the tab pixels clear of the letters, and
    the letters take their sum, as do left-over specks of rim beside them."""
    lettered = _lettering(image)
    _, sat, val = hsv(image[..., :3])
    x0, y0, x1, y1 = LETTER_BOX
    tab = image[y0:y1, x0:x1, :3].astype(np.float32)
    clean = (_lozenge() & ~lettered & (sat < TAB_SILVER[0]) & (val > TAB_SILVER[1]))[y0:y1, x0:x1]
    seen = np.where(clean[..., None], tab, np.nan)
    by_column = np.zeros((x1 - x0, 3), np.float32)
    with warnings.catch_warnings():                       # rows / columns with no clean px: filled after
        warnings.simplefilter("ignore", RuntimeWarning)
        for _ in range(5):
            by_row = fill_gaps(np.nanmedian(seen - by_column[None], axis=1), clean.sum(1) >= MIN_CLEAN)
            by_column = fill_gaps(np.nanmedian(seen - by_row[:, None], axis=0), clean.sum(0) >= MIN_CLEAN_COLUMN)
            by_column = cv2.blur(by_column[None], (SHADE_SMOOTH, 1))[0]
    shade = by_row[:, None] + by_column[None]
    stray = (dilate(lettered, LETTER_GROW) & _lozenge())[y0:y1, x0:x1] \
        & (np.abs(tab - shade).max(axis=2) > STRAY)
    wipe = lettered[y0:y1, x0:x1] | stray
    out = image[..., :3].copy()
    out[y0:y1, x0:x1][wipe] = shade[wipe]
    return out


def _letter_box():
    box = np.zeros((H, W), bool)
    x0, y0, x1, y1 = LETTER_BOX
    box[y0:y1, x0:x1] = True
    return box


def _mega_font():
    """Path of the tab lettering's face: the first of MEGA_FONTS found, else Gill Sans Bold."""
    path = next(filter(None, map(_font_file, MEGA_FONTS)), None)
    if path is None:
        warnings.warn(f"{' / '.join(MEGA_FONTS)} not found: the MEGA tab is set in Gill Sans Bold")
        path = f"{ts._font_dir}/{ts.BOLD}.otf"
    return path


@functools.lru_cache(maxsize=4)
def _tab_word(text):
    """[(coverage HxW, RGB)]: text lettered as the tabs letter theirs, its edge, rim and fill in the order they are
    laid."""
    (fill, rim, edge), (left, right, bottom) = _word(
        _mega_font(), text, MEGA_CAP, MEGA_XSCALE, MEGA_SHEAR,
        (0, MEGA_RIM, MEGA_RIM + MEGA_EDGE), MEGA_GAP)
    dx, dy = MEGA_CENTRE - round((left + right) / 2), MEGA_BOTTOM - bottom
    out = []
    for layer, ink in ((edge, "edge"), (rim, "rim"), (fill, "fill")):
        a = np.zeros((H, W), np.float32)
        lh, lw = layer.shape
        a[dy:dy + lh, dx:dx + lw] = layer[:H - dy, :W - dx]
        out.append((cv2.GaussianBlur(a, (0, 0), MEGA_SOFT) * _letter_box(), np.array(MEGA_INK[ink], np.float32)))
    return out


def mega_letters(image, word="MEGA"):
    """RGB 733x1024: image's tab with its lettering taken off and word (MEGA, TERA) set on it."""
    out = blank_tab(image)
    for a, ink in _tab_word(word):
        out = out * (1 - a[..., None]) + ink * a[..., None]
    return out


def mega_tab():
    """RGBA 733x1024: the Stage 1 pieces with the tab reading MEGA (cached)."""
    return word_tab("MEGA")


def tera_tab():
    """RGBA 733x1024: the Stage 1 pieces with the tab reading TERA (cached)."""
    return word_tab("TERA")


def word_tab(word):
    """RGBA 733x1024: the Stage 1 pieces with the tab reading word, lettered as MEGA is (cached)."""
    out = cache.path("assets", f"me-v{meframe.ASSET_VERSION}", f"{word.lower()}-tab-v{MEGA_VERSION}.png")
    if out.exists():
        return load_rgba(out)
    sprite = meframe.stage_sprite(1).copy()
    # the tab is opaque all over its lozenge (Kadabra's cut-out lets parts of the 1 through); holes are filled
    # inside the letter box only, where the notch between the tab and the ring is open to the box's edge
    lozenge = fill_holes((sprite[..., 3] > 128) & _letter_box()) & _letter_box()
    sprite[lozenge, 3] = 255
    sprite[..., :3] = np.where(lozenge[..., None], mega_letters(sprite, word), sprite[..., :3])
    save_rgba(sprite, out)
    return sprite


def shows_tab(canvas):
    """Whether canvas has a silver BASIC / STAGE tab of its own (a scan or a template), for set_mega."""
    _, sat, val = hsv(canvas[..., :3])
    return float(((sat < TAB_SILVER[0]) & (val > TAB_SILVER[1]))[_lozenge()].mean()) > TAB_SHOWN


def set_mega(canvas, word="MEGA"):
    """The canvas's own tab made MEGA (or TERA): it keeps its shading (a scan's print, softness and all), its own
    letters (wherever this scan has them) are taken off and the word set. The word's sprite tab is only for a canvas
    without one; Kadabra's cut-out 1 leaves that sprite's right end rebuilt. Recorded as paste records a pasted tab."""
    old = _lettering(canvas)
    canvas[..., :3] = mega_letters(canvas, word)
    new = _tab_word(word)[0][0]
    with layers.kind("stage_tab"):
        layers.record(np.maximum(old.astype(np.float32), new))
    with layers.kind("stage_text"):
        layers.record(new)


def paste(canvas, sprite, where):
    """Paste sprite (RGBA) where `where` (bool HxW) allows; recorded as 'stage', what it pastes on the tab as
    'stage_tab', the letters there as 'stage_text'."""
    a = sprite[..., 3] / 255 * where
    n, labels, stats, _ = cv2.connectedComponentsWithStats((a > 0.1).astype(np.uint8))
    a[np.isin(labels, np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < SPECK)) & (labels > 0)] = 0
    canvas[..., :3] = canvas[..., :3] * (1 - a[..., None]) + sprite[..., :3] * a[..., None]
    tab = a * _boxes()["tab"]
    with layers.kind("stage"):
        layers.record((a - tab).astype(np.float32))
    with layers.kind("stage_tab"):
        layers.record(tab.astype(np.float32))
    with layers.kind("stage_text"):
        layers.record((a * letters(sprite)).astype(np.float32))


# ---------------------------------------------------------------- portrait
def _disc_alpha(size, r):
    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2
    return np.clip(r - 0.5 - np.hypot(xx - c, yy - c), 0, 1).astype(np.float32)


def disc_sprite(card_id):
    """(rgb, alpha) of an SV / ME Stage card's portrait disc."""
    cx, cy, r = meframe.PORTRAIT_DISC
    x0, y0, size = round(cx - r), round(cy - r), round(2 * r)
    crop = tcg.scan(card_id)[y0:y0 + size, x0:x0 + size, :3]
    return crop, _disc_alpha(size, r)


def art_sprite(card_id):
    """(rgb, alpha): the middle of a card's art window as a disc (the Pokemon is usually there)."""
    x0, y0, x1, y1 = meframe.ART
    side = y1 - y0
    left = (x0 + x1 - side) // 2
    crop = tcg.scan(card_id)[y0:y1, left:left + side, :3]
    r = meframe.PORTRAIT_DISC[2]
    size = round(2 * r)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), _disc_alpha(size, r)


def _search(field, name):
    return tcg.search(field, name)


def _official(card_id):
    set_id = card_id.rsplit("-", 1)[0]
    return (tcg.set_info(set_id).get("cardCount") or {}).get("official") or 0


def rank(briefs, eras):
    """Card ids of briefs from these eras, best portrait source first: main-set cards before secret rares (other
    art round the disc), regular before ex, Mega Evolution before Scarlet & Violet, newest set first."""
    def key(b):
        local = re.sub(r"\D", "", b["localId"])
        secret = not local or int(local) > _official(b["id"])
        return (secret, b["name"].endswith(" ex"), not b["id"].startswith("me"), _reverse(b["id"]))
    return [b["id"] for b in sorted((b for b in briefs if b.get("id", "").startswith(eras)), key=key)]


def _reverse(card_id):
    """Sort key that puts later sets first: sv10 before sv09 before sv03.5."""
    m = re.match(r"[a-z]+0*(\d+)(\.5)?", card_id)
    return -(int(m.group(1)) + (0.5 if m.group(2) else 0)) if m else 0


def xy_sprite(card_id):
    """(rgb, alpha) of an XY "M ... EX" card's portrait: the figure on its gold disc, the gold keyed off (flood-filled
    from the disc's edge: the figures are outlined, so the fill stops at them)."""
    cx, cy, r = XY_DISC
    x0, y0, size = round(cx - r), round(cy - r), round(2 * r)
    rgb = tcg.scan(card_id)[y0:y0 + size, x0:x0 + size, :3]
    hue, sat, val = hsv(rgb)
    lo, hi, min_sat, min_val = XY_GOLD
    gold = (hue > lo) & (hue < hi) & (sat > min_sat) & (val > min_val)
    yy, xx = np.mgrid[:size, :size]
    d = np.hypot(xx - (cx - x0), yy - (cy - y0))
    u8 = np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8))
    flood = np.zeros((size + 2, size + 2), np.uint8)
    step = (XY_FLOOD,) * 3
    for y, x in zip(*np.nonzero(gold & (d > r - XY_RIM - 3) & (d < r - XY_RIM))):
        if not flood[y + 1, x + 1]:
            cv2.floodFill(u8, flood, (int(x), int(y)), 0, step, step, 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
    background = flood[1:-1, 1:-1] > 0
    background |= dilate(background, 2) & gold          # the gold fringe the anti-aliasing leaves round the figure
    figure = (d < r - XY_RIM) & ~background
    if figure.sum() < 0.05 * size * size:
        raise ValueError(f"{card_id}: no portrait figure found on the gold disc")
    return rgb, cv2.GaussianBlur(figure.astype(np.float32), (3, 3), 0.7)


def _base_name(name):
    """Latias-EX, M Latias EX, Latias ex -> latias."""
    name = re.sub(r"^M\s+", "", name.strip())
    return re.sub(r"[\s-]+(EX|ex|GX|V)$", "", name).strip().casefold()


def find_xy_mega(name):
    """(rgb, alpha) from the XY "M ... EX" card of the Pokemon called name, or None."""
    base = _base_name(name)
    briefs = [b for b in _search("stage", "MEGA") if _base_name(b.get("name", "")) == base]
    return _first(rank(briefs, XY_ERAS), xy_sprite)[1]


ARTWORKS = {"official-artwork": "artwork", "home": "home"}     # PokeAPI's artworks used: their cached files' prefix


def _slug(name):
    """PokeAPI's name for the Pokemon called name (Alolan Vulpix -> vulpix-alola)."""
    from . import mecompose                      # mecompose imports this module
    words = name.strip().split(" ", 1)
    region = mecompose.REGIONAL.get(words[0]) if len(words) == 2 else None
    species = _base_name(words[1] if region else name)
    slug = re.sub(r"[^a-z0-9-]+", "", species.replace("♀", "-f").replace("♂", "-m").replace(" ", "-"))
    return f"{slug}-{region}" if region else slug


def _pokemon(slug):
    """PokeAPI's Pokemon record called slug; else, when slug names a species whose default form is called otherwise
    (zygarde: zygarde-50), that form's."""
    from . import mecompose                      # mecompose imports this module
    try:
        return cache.fetch_json(f"{mecompose.POKEAPI}/pokemon/{slug}", cache.path("pokeapi", f"pokemon-{slug}.json"))
    except cache.DownloadError:
        sp = cache.fetch_json(f"{mecompose.POKEAPI}/pokemon-species/{slug}",
                              cache.path("pokeapi", f"species-{slug}.json"))
        default = next((v["pokemon"]["name"] for v in sp.get("varieties", []) if v.get("is_default")), None)
        if not default or default == slug:
            raise
        return cache.fetch_json(f"{mecompose.POKEAPI}/pokemon/{default}",
                                cache.path("pokeapi", f"pokemon-{default}.json"))


def _artwork(name, kind, slug=None):
    """RGBA float32 of the Pokemon's PokeAPI artwork of kind (ARTWORKS), its canvas whole; None if PokeAPI has no such
    Pokemon or artwork, or the artwork is empty. slug: PokeAPI's name of the form wanted (forms.Form.slug)."""
    slug = slug or _slug(name)
    try:
        mon = _pokemon(slug)
        url = (((mon.get("sprites") or {}).get("other") or {}).get(kind) or {}).get("front_default")
        if not url:
            return None
        art = np.asarray(Image.open(cache.fetch(url, cache.path("pokeapi", f"{ARTWORKS[kind]}-{slug}.png")))
                         .convert("RGBA"), np.float32)
    except cache.DownloadError:
        return None
    return art if (art[..., 3] > 8).any() else None


def _figure(art, scale, up=1):
    """art cropped to its figure and resized by scale, up times that; and the size at scale (w, h)."""
    ys, xs = np.nonzero(art[..., 3] > 8)
    art = art[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    size = (max(1, round(art.shape[1] * scale)), max(1, round(art.shape[0] * scale)))
    return cv2.resize(art, (size[0] * up, size[1] * up), interpolation=cv2.INTER_AREA), size


def pokeapi_sprite(name, slug=None):
    """(rgb, alpha) of the Pokemon's official artwork (PokeAPI), fitted inside the disc, or None if PokeAPI has no
    such Pokemon."""
    art = _artwork(name, "official-artwork", slug)
    if art is None:
        return None
    ys, xs = np.nonzero(art[..., 3] > 8)
    longer = max(np.ptp(ys), np.ptp(xs)) + 1
    art, _ = _figure(art, 2 * meframe.PORTRAIT_DISC[2] * ARTWORK_FILL / longer)
    return art[..., :3], art[..., 3] / 255


def home_sprite(name, slug=None):
    """(rgb, alpha) of the Pokemon's Pokemon HOME render (PokeAPI) set as the prints set their portraits (HOME_CANVAS,
    inked), or None if PokeAPI has no such Pokemon or render."""
    art = _artwork(name, "home", slug)
    if art is None:
        return None
    big, size = _figure(art, 2 * meframe.PORTRAIT_DISC[2] * HOME_CANVAS / art.shape[1], INK_UP)
    alpha = big[..., 3] / 255
    rgb = big[..., :3]
    inside = cv2.distanceTransform(np.pad((alpha > 0.5).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1] / INK_UP
    outline = np.clip(INK_OUTLINE + 0.5 - inside, 0, 1) * (alpha > 0.01)
    lum = cv2.GaussianBlur(luminance(rgb).astype(np.float32), (0, 0), INK_SOFT)
    slope = np.hypot(cv2.Sobel(lum, cv2.CV_32F, 1, 0), cv2.Sobel(lum, cv2.CV_32F, 0, 1)) / 8
    lo, hi = INK_LINES
    ink = np.maximum(outline, np.clip((slope - lo) / (hi - lo), 0, 1) * INK_LINE_MAX)[..., None]
    rgb = rgb * (1 - ink * (1 - INK_DARK))
    small = cv2.resize(np.dstack([rgb * alpha[..., None], alpha]), size, interpolation=cv2.INTER_AREA)
    alpha = small[..., 3]
    rgb = small[..., :3] / np.maximum(alpha, 1e-4)[..., None]
    grey = rgb.mean(axis=-1, keepdims=True)
    rgb = 255 * (np.clip(grey + (rgb - grey) * INK_SAT, 0, 255) / 255) ** INK_GAMMA
    return rgb.astype(np.float32), alpha.astype(np.float32)


def from_card(card_id):
    """(rgb, alpha) from a card the user named: its portrait if it is an SV / ME Stage card or an XY Mega, else its
    art."""
    c = tcg.card(card_id)
    if card_id.startswith(PORTRAIT_ERAS) and c.get("stage") in ("Stage1", "Stage2"):
        return disc_sprite(card_id)
    if card_id.startswith(XY_ERAS) and c.get("stage") == "MEGA":
        return xy_sprite(card_id)
    return art_sprite(card_id)


def _first(ids, sprite):
    """(card id, sprite(card id)) of the first card id that gives one, or (None, None)."""
    for card_id in ids[:MAX_TRIES]:
        try:
            return card_id, sprite(card_id)
        except (cache.DownloadError, ValueError):
            continue
    return None, None


def find(name, art_fallback=True):
    """(rgb, alpha) of the Pokemon called name, or None (with a warning): the SV / ME portrait of a card evolving from
    it, else its HOME render, else its XY Mega portrait, else its official artwork (PokeAPI), else the middle of one
    of its cards' art (art_fallback=False: None, no warning, for a caller with a portrait of its own)."""
    try:
        sources = [lambda: _first(rank(_search("evolveFrom", name), PORTRAIT_ERAS), disc_sprite)[1],
                   lambda: home_sprite(name), lambda: find_xy_mega(name), lambda: pokeapi_sprite(name)]
        for source in sources:
            pic = source()
            if pic is not None:
                return pic
        if not art_fallback:
            return None
        used, pic = _first(rank(_search("name", name), ART_ERAS), art_sprite)
    except cache.DownloadError as e:
        warnings.warn(f"portrait of {name}: TCGdex not reachable ({e})")
        return None
    if pic is None:
        warnings.warn(f"no card of {name!r} found for the evolution portrait; name a card in 'Portrait from card'")
        return None
    warnings.warn(f"no card portrait or artwork of {name} found: the portrait is the middle of {used}'s art")
    return pic


def find_form(name, form):
    """(rgb, alpha) of one form (forms.Form) of the Pokemon called name: its HOME render, else its official artwork;
    else whatever find(name) gives (with a warning)."""
    try:
        for source in (home_sprite, pokeapi_sprite):
            pic = source(name, form.slug)
            if pic is not None:
                return pic
    except cache.DownloadError as e:
        warnings.warn(f"portrait of {name} {form.label}: PokeAPI not reachable ({e})")
    else:
        warnings.warn(f"no artwork of {name} {form.label} ({form.slug}) on PokeAPI: the portrait is found by name")
    return find(name)


def _entry(card):
    """The card's Pokedex entry: its flavour text, or (records without one) its TCGdex description."""
    if "flavor" in card:
        return card["flavor"]
    try:
        return tcg.card(card["id"]).get("description") if card.get("id") else None
    except Exception:                            # noqa: BLE001 - no entry: the stage tells the form
        return None


def smooth_disc(canvas):
    """The light disc evened out (the empty Stage sprite disc keeps faint lines of the figure taken off it), for a
    portrait that leaves some of it showing."""
    cx, cy, r = meframe.PORTRAIT_DISC
    x0, y0, size = round(cx - r) - 2, round(cy - r) - 2, round(2 * r) + 4
    region = canvas[y0:y0 + size, x0:x0 + size, :3]
    yy, xx = np.mgrid[y0:y0 + size, x0:x0 + size]
    inside = (np.hypot(xx - cx, yy - cy) < r - DISC_RIM).astype(np.float32)
    num = cv2.GaussianBlur(region * inside[..., None], (0, 0), DISC_SMOOTH)
    den = cv2.GaussianBlur(inside, (0, 0), DISC_SMOOTH)[..., None]
    region[:] = np.where(inside[..., None] > 0, num / np.maximum(den, 1e-3), region)


def put_portrait(canvas, rgb, alpha):
    """Centre a portrait sprite on the ring's disc (evened out first); recorded as 'portrait'."""
    smooth_disc(canvas)
    h, w = alpha.shape
    cx, cy, r = meframe.PORTRAIT_DISC
    x0, y0 = round(cx - w / 2), round(cy - h / 2)
    yy, xx = np.mgrid[y0:y0 + h, x0:x0 + w]
    a = (alpha * np.clip(r - 0.5 - np.hypot(xx - cx, yy - cy), 0, 1))[..., None]
    region = canvas[y0:y0 + h, x0:x0 + w, :3]
    region[:] = region * (1 - a) + rgb * a
    with layers.kind("portrait"):
        layers.record(a[..., 0], x0, y0)


def portrait(card, own=None):
    """The portrait for card: the named card's, else the card's own (own(): (rgb, alpha)) while it still evolves
    from what its own portrait shows, else the form below its own when it evolves from its own Pokemon (forms),
    else found by name."""
    if card.get("portrait"):
        return from_card(card["portrait"])
    if own and card["evolves_from"] == card.get("portrait_of"):
        return own()
    form = forms.pre_form(card, _entry(card))
    if form:                                     # Zygarde Stage 1 evolves from Zygarde: the 10% Forme
        return find_form(card["evolves_from"], form)
    return find(card["evolves_from"])


# ---------------------------------------------------------------- text
@functools.lru_cache(maxsize=1)
def evolves_style():
    """dict(face, size, xscale, tracking, base) of the "Evolves from" line: the first of EVOLVES_FACES to be had."""
    for name, fit in EVOLVES_FACES:
        path = _font_file(name)
        if path:
            return dict(face=path, **fit)
    warnings.warn(f"{EVOLVES_FACES[0][0]} (Segoe UI Semibold Italic) not found: the \"Evolves from\" line is set in "
                  f"Gill Sans, which looks wider than the print; copy the font into the fonts folder to fix")
    return EVOLVES_FALLBACK


def evolves_line(canvas, name, right=EVOLVES_RIGHT):
    """The "Evolves from" line, squeezed further to end left of `right`."""
    style = evolves_style()
    text = f"Evolves from {name}"
    width = ts.text_width(text, style["face"], style["size"], style["xscale"], style["tracking"])
    xscale = style["xscale"] * min(1.0, (right - EVOLVES_X) / width)
    with layers.kind("evolves"):
        ts.stamp(canvas, ts.coverage([dict(text=text, face=style["face"], size=style["size"], x=EVOLVES_X,
                                           base=style["base"], xscale=xscale, tracking=style["tracking"])]),
                 np.array(frame.DARK_INK, np.float32))


# ---------------------------------------------------------------- all together
def strip_end(card):
    """x where the card's "Evolves from" strip ends."""
    mega = card.get("family") == "ex" and card["name"].startswith("Mega ")
    return MEGA_STRIP_END if mega else STRIP[2]


def evolves_right(card):
    """x the card's "Evolves from" line ends left of (squeezed to): STRIP_PAD short of its strip's end, an ex card's
    by EX_EVOLVES_RIGHT (its strip's slanted end)."""
    right = min(EVOLVES_RIGHT, strip_end(card) - STRIP_PAD)
    return min(right, EX_EVOLVES_RIGHT) if card.get("family") == "ex" else right


@functools.lru_cache(maxsize=1)
def sv_ring():
    """RGBA 733x1024: the Stage ring as Scarlet & Violet prints it (SV_RING_SOURCES' median), alpha on the annulus."""
    out = cache.path("assets", f"sv-ring-v{SV_RING_VERSION}.png")
    if out.exists():
        return load_rgba(out)
    stack = []
    for cid in SV_RING_SOURCES:
        try:
            s = tcg.scan(cid)
        except Exception:  # noqa: BLE001 - a missing scan is skipped
            continue
        rgb = np.clip(s[..., :3], 0, 255).astype(np.uint8)
        if rgb.shape[:2] != (H, W):
            rgb = np.asarray(Image.fromarray(rgb).resize((W, H), Image.LANCZOS))
        stack.append(rgb.astype(np.float32))
    if len(stack) < 3:
        return None
    st = np.stack(stack)
    med = np.median(st, 0)
    # frame where the prints agree: the ring is printed the same on all, the art behind it is not (the ring runs
    # narrower at the lower right, where the disc meets the art)
    spread = np.median(np.abs(st - med), 0).max(-1)
    agree = np.clip((SV_RING_AGREE[1] - cv2.GaussianBlur(spread, (0, 0), 1.0)) / (SV_RING_AGREE[1] - SV_RING_AGREE[0]), 0, 1)
    cx, cy, _ = meframe.PORTRAIT_DISC
    yy, xx = np.mgrid[:H, :W]
    d = np.hypot(xx - cx, yy - cy)
    r0, r1, soft = SV_RING_R
    ang = np.degrees(np.arctan2(yy - cy, xx - cx))           # 0 right, 90 down
    art_side = (ang > SV_RING_ART_SIDE[0]) & (ang < SV_RING_ART_SIDE[1])
    alpha = np.clip((r1 - d) / soft + 0.5, 0, 1) * (d >= r0) * np.where(art_side, agree, 1.0)
    sprite = np.zeros((H, W, 4), np.float32)
    sprite[..., :3] = med
    sprite[..., 3] = alpha * 255
    save_rgba(sprite, out)
    return sprite


def draw(canvas, card, parts, own=None, printed=False, era=None):
    """card["stage"]'s pieces `parts` (REGULAR, EX or a few of them); the disc gets the portrait and the strip the
    "Evolves from" line. Stage 0: the BASIC tab, when parts has the tab. printed: the card prints its own Stage
    pieces already (an SV / ME Stage card edited in place): its strip and disc stay (the caller clears the old line),
    only the line and the portrait are set again."""
    if not card["stage"]:
        if "tab" in parts:
            paste(canvas, basic_tab(), part_mask(("tab",)))
        return
    sprite = sprite_of(card["stage"])
    end = strip_end(card)
    where = part_mask(parts)
    if printed:
        where &= ~part_mask(("strip", "disc"))
    mega_in_place = card["stage"] in TAB_WORDS and "tab" in parts and shows_tab(canvas)
    if mega_in_place:
        where &= ~part_mask(("tab",))
    where[:, end:] &= ~_boxes()["strip"][:, end:]
    if era == "sv":                 # the ME sprite's ring reaches past the SV ring (its own border's remnants)
        cx, cy, _ = meframe.PORTRAIT_DISC
        yy, xx = np.mgrid[:H, :W]
        where &= ~(_boxes()["ring"] & (np.hypot(xx - cx, yy - cy) >= SV_RING_R[1]))
    paste(canvas, sprite, where)
    if mega_in_place:
        set_mega(canvas, TAB_WORDS[card["stage"]])
    if era == "sv" and "ring" in parts and not printed:
        ring = sv_ring()
        if ring is not None:
            ra = ring[..., 3:4] / 255 * ~part_mask(("strip", "tab"))[..., None]
            canvas[..., :3] = canvas[..., :3] * (1 - ra) + ring[..., :3] * ra
    if "disc" in parts:
        pic = portrait(card, own)
        if printed:                   # the old picture off first: a cut-out figure would not cover it
            paste(canvas, sprite, part_mask(("disc",)))
        if pic is not None:
            put_portrait(canvas, *pic)
    if "strip" in parts:
        evolves_line(canvas, card["evolves_from"], evolves_right(card))
