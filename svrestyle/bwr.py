"""Black White Rares: Black Bolt's and White Flare's monochrome prints (sv10.5b, sv10.5w), edited in place.

Four prints: Victini in red (sv10.5b-171 and sv10.5w-172, the same card but for its set code), Zekrom ex in black
(sv10.5b-172) and Reshiram ex in white (sv10.5w-173); TCGdex gives them their own rarity, "Black White Rare"
(carries). Each is one design in one palette: the art an engraving in the card's shades over a woven ground, the frame
the Scarlet & Violet full art's in the same shades, the type nowhere but in the name-bar icon. Everything the print
sets on it is set in one ink with a keyline of the contrasting shade (look, measured on the print):
- words: white on the black and the red card, grey on the white; their keyline about 2 px, black, white, deep red;
- energy icons: a disc in that ink with the type's symbol knocked out in the keyline's colour, ringed by the keyline
  (Zekrom: white discs, black symbols; Reshiram: grey discs, white symbols; Victini: white discs, red symbols). The
  symbols are the Scarlet & Violet icons' own (their black, lifted from the ex Double Rares' name-bar icons:
  symbol_art; Fairy's from its TCG Live coin, fairy.py), which lie on these prints' within a pixel.
An edit keeps that palette:
- Taking print off: the engraving runs under every word, and LaMa smears a hole as wide as the text zone (a block taken
  off whole, as modern.py takes it off a panel) into a blur. Here only the print's own shapes go (glyphs: the pixels in
  its ink's colour near where the composers set the card as printed, each shape whole, and the icons' discs), group by
  group (name, moves, row, icon), grown by the keyline. Holes that thin LaMa fills with the engraving and the weave run
  on, each from its own side of the art's edge (the white plate's silhouette, completed under the text: a hole across
  Zekrom's foot no longer gets a square-cut foot), the edge's outline set along it, and the woven ground copied from
  the weave itself one repeat over (LaMa's fill there is a darker blur in the shape of each line). The print with
  every group off is made once (blank, cached; prepare / warm make all four ahead, the GUI on start); an edit takes
  its groups' pixels from it.
- Setting: the composers set the new words in the print's ink and keyline; inside compose.styled(Style), their energy
  icons are this print's, so is the Ability badge (no Black White Rare prints one: the Scarlet & Violet badge as the
  icons are, a pill in the ink with its word knocked out) and the Ability name (in the ink, not red).
- Type: the frame carries no type colour, so a type change sets the new type's icon where the old one was, and a second
  type (dual.py) the pair, over the blank's bar.
- TCGdex leaves the printed weakness out (Water, Fighting, Water): weakness() reads it off the print, its row icon
  matched with each type's icon in the print's style.
- Stage pieces and the Mega Evolution rule (no Black White Rare prints them) are set as on any Scarlet & Violet card
  and taken into the card's shades (Look.shade: each pixel the print's own colour at its luminance); the tab keeps its
  own lettering's colours, its word changed (retab).
- Holofoil (build_foil): the print's own Rainbow foil, its white plate and etch edited as the front is (see the
  holofoil section below). No lettering flips with a type change.
"""
import functools
import hashlib
import os
import threading
import warnings

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import cache, compose, dual, fairy, frame, inpaint, layers, megaretype, meframe, stage, tcg
from . import typeset as ts
from .imaging import dilate, fill_holes, hsv, load_rgba, luminance, put_sprite, save_rgba

W, H = 733, 1024
RARITY = "Black White Rare"
VERSION = "9"            # bump when glyphs() or blank() change what they make, so cached blanks are made again
ICON_AT, ICON_R = dual.ICON_AT, dual.ICON_R       # the name-bar icon, as the Scarlet & Violet prints set it
ICON_FIT = (1.5, 0.25)   # px: the print's own icon is looked for this far off ICON_AT, in these steps
# The symbols: the black of a Scarlet & Violet ex Double Rare's name-bar icon (centre and radius: megaretype's, 35
# prints), the median of up to SYMBOL_PRINTS of the type's (megaretype.SV_SOURCES), set SYMBOL_UP times finer. A
# pixel is all symbol at luminance SYMBOL_DARK[0], none at [1] (the glossy discs never get that dark), and only inside
# SYMBOL_IN of the radius (past it a disc's own dark rim: Fire's, Darkness's).
SYMBOL_ICON = (669.5, 60.5, 26.6)
SYMBOL_DARK = (45.0, 100.0)
SYMBOL_IN = 0.86
SYMBOL_UP = 4
SYMBOL_PRINTS = 6
# The words' ink is the weakness row's labels' (modern.print_ink: every print sets them); its keyline is read round
# the attack text's letters' cores (pixels within CORE_NEAR RGB of the ink; the labels sit on plain ground, where the
# keyline is the ground's colour): its colour KEYLINE_AT px out, its width the rings out to KEYLINE_MAX that hold more
# of that colour (within KEYLINE_NEAR RGB) than the ground past them does (measured: 1.6 px on Victini, 2.0 on
# Zekrom, 2.1 on Reshiram).
CORE_NEAR = 40
KEYLINE_AT, KEYLINE_MAX, KEYLINE_NEAR = 2, 8, 25
KEYLINE_BASE = 3         # rings at the end of the KEYLINE_MAX that read the ground
KEYLINE_RANGE = (1.0, 4.0)
KEYLINE_CORES = 500      # px of letter cores the keyline is read round, at least
# What the print sets, found on it (glyphs): its pixels within GLYPH_NEAR RGB (largest channel) of the ink, up to
# GLYPH_REACH px from where the composers set the printed card (TCGdex breaks a line or two elsewhere than the print),
# each shape whole that touches their letters; grown by the keyline and HALO_PAD px of anti-aliasing.
GLYPH_NEAR, GLYPH_REACH, HALO_PAD = 70, 6, 1.5
# Weakness: the row's icon matched with each type's in the print's style, within ROW_FIT px of where the composers set
# it; a type whose icon lies within ROW_MATCH RGB (rms inside the disc) and ROW_APART under the next best, its disc
# and symbol ROW_CONTRAST RGB apart at least (plain ground fits any type), is the print's. The value is the Scarlet &
# Violet one.
ROW_FIT = (1.5, 0.5)
ROW_MATCH, ROW_APART, ROW_CONTRAST = 40.0, 10.0, 80.0
WEAKNESS_VALUE = "×2"
# The Ability badge (frame.ability_badge, red with a silver rim) in the print's style: its word is what the red
# (red over green by BADGE_RED) encloses, all word at green BADGE_WORD[1], none at [0]; set BADGE_UP times finer and
# sharpened BADGE_SHARP times about its half.
BADGE_WORD, BADGE_RED, BADGE_UP, BADGE_SHARP = (40.0, 220.0), 60.0, 4, 3.0
FIGURE_GAIN = 2.5        # lifted figures' coverage stretched this much about its half (Style.figures)
RAMP_MIN = 30            # pixels a luminance level needs for the print's colour at it (others from their neighbours)
RAMP_SMOOTH = 4.0        # levels the colour ramp is smoothed over
_lock = threading.RLock()


# ---------------------------------------------------------------- which cards
@functools.lru_cache(maxsize=512)
def _rarity(card_id):
    """The card's TCGdex rarity (a failed read raises and is not kept)."""
    return tcg.card(card_id).get("rarity") or ""


def carries(card_id):
    """Whether the card is a Black White Rare print (its TCGdex rarity); a card that will not load is not one, until
    it does."""
    if not isinstance(card_id, str) or not card_id.startswith("sv"):
        return False
    try:
        return _rarity(card_id) == RARITY
    except (ValueError, cache.DownloadError):
        return False


# ---------------------------------------------------------------- the symbols
def _symbol_cover(rgb):
    """Coverage of the black symbol in a Scarlet & Violet icon (RGB crop at SYMBOL_UP x, its centre in the middle)."""
    lum = luminance(rgb)
    size = rgb.shape[0]
    yy, xx = np.mgrid[:size, :size]
    inside = np.hypot(xx - (size - 1) / 2, yy - (size - 1) / 2) < SYMBOL_ICON[2] * SYMBOL_UP * SYMBOL_IN
    return np.clip((SYMBOL_DARK[1] - lum) / (SYMBOL_DARK[1] - SYMBOL_DARK[0]), 0, 1) * inside


@functools.lru_cache(maxsize=None)
def symbol_art(type_name):
    """The type's symbol as the Scarlet & Violet icons print it: coverage (float32, square, SYMBOL_UP times the
    name-bar icon's scale, the icon's centre in its middle), the median of the type's ex Double Rares' name-bar
    icons."""
    cx, cy, r = SYMBOL_ICON
    half = int(np.ceil(r + 2)) * SYMBOL_UP
    size = 2 * half
    covers = []
    for card_id in megaretype.SV_SOURCES.get(type_name, [])[:SYMBOL_PRINTS]:
        with _lock:                     # a scan's first read writes it to the cache (the GUI reads cards on threads)
            rgb = tcg.scan(card_id)[..., :3].astype(np.float32)
        # pixel centres: card px x lands on (x - cx) * UP + (size - 1) / 2
        m = np.float32([[SYMBOL_UP, 0, (size - 1) / 2 - cx * SYMBOL_UP],
                        [0, SYMBOL_UP, (size - 1) / 2 - cy * SYMBOL_UP]])
        covers.append(_symbol_cover(cv2.warpAffine(rgb, m, (size, size), flags=cv2.INTER_CUBIC)))
    if not covers:
        raise ValueError(f"no Scarlet & Violet icon to take the {type_name} symbol from")
    return np.median(covers, axis=0).astype(np.float32)


def symbol(type_name, shape, cx, cy, r):
    """Coverage (shape (h, w)) of the type's symbol in an icon of radius r centred on (cx, cy); none for an attack
    costing nothing (meframe.FREE: the disc alone)."""
    if type_name == meframe.FREE:
        return np.zeros(shape, np.float32)
    if type_name in megaretype.DERIVED:                 # Fairy: no card prints it; its coin's symbol (fairy.py)
        return fairy.symbol(shape, cx, cy, r, type_name.lower(), solid=False)
    art = symbol_art(type_name)
    half = (art.shape[0] - 1) / 2
    k = r / SYMBOL_ICON[2] / SYMBOL_UP                  # card px per art px
    up = SYMBOL_UP                                      # set this many times finer, then averaged down
    m = np.float32([[k * up, 0, (cx + 0.5) * up - 0.5 - half * k * up],
                    [0, k * up, (cy + 0.5) * up - 0.5 - half * k * up]])
    big = cv2.warpAffine(art, m, (shape[1] * up, shape[0] * up), flags=cv2.INTER_LINEAR)
    return cv2.resize(big, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- the print's palette
class Look:
    """A Black White Rare's palette, measured on its print: the words' ink (RGB) and keyline ((RGB, px, opacity)),
    the icons' disc and symbol colours, the name-bar icon's centre, and the print's colour at each luminance (ramp,
    256 x RGB)."""

    def __init__(self, ink, keyline, disc, symbol_rgb, icon_at, ramp):
        self.ink, self.keyline = ink, keyline
        self.disc, self.symbol = disc, symbol_rgb
        self.icon_at, self.ramp = icon_at, ramp

    @property
    def halo(self):
        """px round what the print sets that is its keyline and anti-aliasing."""
        return int(np.ceil(self.keyline[1] + HALO_PAD))

    def shade(self, rgb):
        """rgb (... x 3) in the print's shades: each pixel the print's colour at its luminance."""
        lum = np.clip(luminance(np.asarray(rgb, np.float32)), 0, 255)
        lo = np.floor(lum).astype(int)
        hi = np.minimum(lo + 1, 255)
        t = (lum - lo)[..., None]
        return self.ramp[lo] * (1 - t) + self.ramp[hi] * t


def _cores(rgb, ink, box):
    """bool HxW: the cores of the letters printed in ink inside box (lined up as glyphs)."""
    from . import modern
    x0, y0, x1, y1 = box
    like = np.zeros((H, W), bool)
    like[y0:y1, x0:x1] = (np.abs(rgb[y0:y1, x0:x1] - ink).max(-1) < CORE_NEAR)
    return modern._glyphs(like)


def _keyline(rgb, cores):
    """(RGB, width px, opacity) of the keyline round the letters' cores: its colour KEYLINE_AT px out, its width half
    the anti-aliased ring next to the cores and, past it, each ring's share of the colour over the ground's (the
    rings at the end, as share of what is not ground already)."""
    rings = [dilate(cores, r) & ~dilate(cores, r - 1) for r in range(1, KEYLINE_MAX + 1)]
    colour = np.median(rgb[rings[KEYLINE_AT - 1]], axis=0)
    shares = np.array([float((np.abs(rgb[ring] - colour).max(-1) < KEYLINE_NEAR).mean()) for ring in rings])
    base = float(np.median(shares[-KEYLINE_BASE:]))
    excess = np.clip((shares[1:-KEYLINE_BASE] - base) / max(1e-6, 1 - base), 0, 1)
    width = float(np.clip(0.5 + excess.sum(), *KEYLINE_RANGE))
    return colour.astype(np.float32), width, 1.0


def _icon_fit(rgb, type_name, at, r, step_range):
    """((cx, cy), rms) of the type's icon in the print's style nearest the print round `at` (its disc and symbol
    colours read off the print at each place tried)."""
    reach, step = step_range
    pad = int(np.ceil(r + reach + 2))
    x0, y0 = int(round(at[0])) - pad, int(round(at[1])) - pad
    crop = rgb[y0:y0 + 2 * pad + 1, x0:x0 + 2 * pad + 1]
    yy, xx = np.mgrid[:crop.shape[0], :crop.shape[1]]
    best = None
    for dy in np.arange(-reach, reach + 1e-6, step):
        for dx in np.arange(-reach, reach + 1e-6, step):
            cx, cy = at[0] + dx - x0, at[1] + dy - y0
            cov = symbol(type_name, crop.shape[:2], cx, cy, r)
            inside = np.hypot(xx - cx, yy - cy) < r - 1.5
            disc, sym = inside & (cov < 0.05), inside & (cov > 0.95)
            if disc.sum() < 20 or sym.sum() < 20:
                continue
            d, s = np.median(crop[disc], axis=0), np.median(crop[sym], axis=0)
            made = d * (1 - cov[..., None]) + s * cov[..., None]
            rms = float(np.sqrt(((made - crop)[inside] ** 2).mean()))
            if best is None or rms < best[1]:
                best = ((at[0] + dx, at[1] + dy), rms, d, s)
    return best


def _ramp(rgb):
    """256 x RGB: the print's mean colour at each luminance level (levels with few pixels from their neighbours)."""
    lum = np.clip(np.round(luminance(rgb)), 0, 255).astype(int).ravel()
    count = np.bincount(lum, minlength=256).astype(np.float64)
    sums = np.stack([np.bincount(lum, weights=rgb[..., c].ravel(), minlength=256) for c in range(3)], axis=1)
    known = count >= RAMP_MIN
    ramp = np.zeros((256, 3), np.float64)
    ramp[known] = sums[known] / count[known, None]
    levels = np.arange(256)
    for c in range(3):
        ramp[:, c] = np.interp(levels, levels[known], ramp[known, c])
    return np.clip(_smooth_rows(ramp, RAMP_SMOOTH), 0, 255).astype(np.float32)


def _smooth_rows(a, sigma):
    """a (n x c) smoothed along n (Gaussian, edges held)."""
    radius = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(a, ((radius, radius), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, c], k, mode="valid") for c in range(a.shape[1])], axis=1)


@functools.lru_cache(maxsize=8)
def look(card_id):
    """The print's Look."""
    from . import modern
    scan = tcg.scan(card_id)
    rgb = scan[..., :3].astype(np.float32)
    found = modern.print_ink(scan, modern.ROW_LABELS)
    if found is None:
        raise ValueError(f"{card_id}: no weakness-row labels found to read the ink from")
    ink = found[0].astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = modern.moves_as_printed(scan, modern.read_card(card_id)).get("text")
    cores = (_shapes(rgb, ink, text) if text is not None else np.zeros((H, W), bool)) \
        & (np.abs(rgb - ink).max(-1) < CORE_NEAR)
    if cores.sum() < KEYLINE_CORES:             # no attack text to read it round: the row's labels (on plain ground)
        cores = _cores(rgb, ink, modern.ROW_LABELS)
    keyline = _keyline(rgb, cores)
    type_name = (tcg.card(card_id).get("types") or ["Colorless"])[0]
    fit = _icon_fit(rgb, type_name, ICON_AT, ICON_R, ICON_FIT)
    if fit is None:
        raise ValueError(f"{card_id}: its {type_name} icon was not found in the name bar")
    icon_at, _, disc, sym = fit
    return Look(ink, keyline, disc.astype(np.float32), sym.astype(np.float32), icon_at, _ramp(rgb))


# ---------------------------------------------------------------- icons and badge in the print's style
@functools.lru_cache(maxsize=128)
def _icon_sprite(card_id, type_name, r):
    """(sprite, r): the type's icon in the print's style, radius r, its keyline ring inside the sprite's alpha."""
    lk = look(card_id)
    key, k, opacity = lk.keyline
    half = int(np.ceil(r + k + 2))
    size = 2 * half + 1
    yy, xx = np.mgrid[:size, :size]
    d = np.hypot(xx - half, yy - half)
    a_disc = np.clip(r + 0.5 - d, 0, 1)
    a_key = np.maximum(a_disc, np.clip(r + k + 0.5 - d, 0, 1) * opacity)
    cov = symbol(type_name, (size, size), half, half, r)[..., None]
    inner = lk.disc * (1 - cov) + lk.symbol * cov
    premul = inner * a_disc[..., None] + key * (a_key - a_disc)[..., None]
    rgb = premul / np.maximum(a_key, 1e-6)[..., None]
    return (rgb.astype(np.float32), a_key.astype(np.float32), float(half), float(half), (0, 0)), float(r)


def _capsule(w, h, grow=0.0, up=8):
    """HxW coverage (h + 2 * pad by w + 2 * pad, pad = ceil(grow) + 1) of a capsule w x h px (ends round, radius h /
    2) grown by `grow` px, anti-aliased (drawn `up` times finer, averaged down)."""
    pad = int(np.ceil(grow)) + 1
    W2, H2 = w + 2 * pad, h + 2 * pad
    img = Image.new("L", (W2 * up, H2 * up), 0)
    r = (h / 2 + grow) * up
    x0, y0 = (pad - grow) * up, (pad - grow) * up
    x1, y1 = (pad + w + grow) * up - 1, (pad + h + grow) * up - 1
    ImageDraw.Draw(img).rounded_rectangle([x0, y0, x1, y1], radius=r, fill=255)
    return cv2.resize(np.asarray(img, np.float32) / 255, (W2, H2), interpolation=cv2.INTER_AREA), pad


@functools.lru_cache(maxsize=1)
def badge_word():
    """(coverage, (x, y) of its top-left in the badge's box): the word "Ability" of the Scarlet & Violet badge
    (frame.ability_badge), white on its red: read off the red's lack of green (the silver rim, grey, left out), set
    BADGE_UP times finer, its edge made crisp (the sprite's letters are soft and blotched by the print's grain)."""
    (crop, alpha, _, _, _), _ = frame.ability_badge()
    ys, xs = np.nonzero(alpha > 0.5)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    rgb = crop[y0:y1, x0:x1].astype(np.float32)
    red = (rgb[..., 0] - rgb[..., 1]) > BADGE_RED
    inner = fill_holes(red) & ~red                                          # what the red encloses: the word
    inner = dilate(inner, 1) & fill_holes(red)
    green = np.clip((rgb[..., 1] - BADGE_WORD[0]) / (BADGE_WORD[1] - BADGE_WORD[0]), 0, 1) * inner
    big = cv2.resize(green, None, fx=BADGE_UP, fy=BADGE_UP, interpolation=cv2.INTER_CUBIC)
    big = np.clip((big - 0.5) * BADGE_SHARP + 0.5, 0, 1)
    word = cv2.resize(big, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32)
    return word, (0, 0)


@functools.lru_cache(maxsize=8)
def _badge(card_id):
    """The Ability badge in the print's style: the Scarlet & Violet badge's capsule (its size and place) in the ink,
    its word knocked out in the icons' symbol colour, ringed by the keyline as the icons are; drawn, not traced off the
    red sprite, so its outline is clean."""
    lk = look(card_id)
    (crop, alpha, sx, sy, (ox, oy)), size = frame.ability_badge()
    ys, xs = np.nonzero(alpha > 0.5)
    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    w, h = bx1 - bx0, by1 - by0
    key, k, opacity = lk.keyline
    a_pill, pad = _capsule(w, h, 0.0)
    a_key, _ = _capsule(w, h, k)
    pad_k = int(np.ceil(k)) + 1
    a_pill = np.pad(a_pill, pad_k - pad)                                    # both on the keyline's canvas
    a_key = a_key * opacity
    a_key = np.maximum(a_key, a_pill)
    word_cov, _ = badge_word()
    word = np.zeros_like(a_pill)
    word[pad_k:pad_k + h, pad_k:pad_k + w] = word_cov
    word = (word * a_pill)[..., None]
    inner = lk.disc * (1 - word) + lk.symbol * word
    premul = inner * a_pill[..., None] + key * (a_key - a_pill)[..., None]
    rgb = premul / np.maximum(a_key, 1e-6)[..., None]
    origin = (ox + bx0 - pad_k, oy + by0 - pad_k)
    return (rgb.astype(np.float32), a_key.astype(np.float32), sx, sy, origin), size


class Style:
    """What compose draws in a Black White Rare's style (compose.styled): its icons, Ability badge and name ink."""

    def __init__(self, card_id):
        self.card_id = card_id
        self.look = look(card_id)

    def icon(self, type_name, kind="cost"):
        if type_name not in megaretype.TYPES and type_name != meframe.FREE:
            raise ValueError(f"no energy icon for type {type_name!r}")
        return _icon_sprite(self.card_id, type_name, ICON_R if kind == "name" else compose.COST_R)

    def ability_badge(self):
        return _badge(self.card_id)

    @property
    def ability_ink(self):
        return self.look.ink, self.look.keyline

    @staticmethod
    def figures(cover):
        """Lifted figures as these prints set theirs: full ink inside, a pixel of anti-aliasing (lifted.py's are soft
        inside, median coverage 0.85: light ink over the dark keyline reads grey)."""
        return np.clip(0.5 + (cover - 0.5) * FIGURE_GAIN, 0, 1).astype(np.float32)


# ---------------------------------------------------------------- the weakness TCGdex leaves out
def weakness(card_id, family):
    """{"type", "value"} of the weakness the print shows, or None: its row icon matched with each type's in the
    print's style (a disc and a symbol at least ROW_CONTRAST apart: plain ground fits any type with its own grain)."""
    found = _weakness(card_id, family)
    return None if found is None else {"type": found, "value": WEAKNESS_VALUE}


@functools.lru_cache(maxsize=64)
def _weakness(card_id, family):
    from . import mecompose
    cx, cy, r = (compose.SV_ROW_ICONS if family == "ex" else mecompose.ROW_ICONS)["weakness"][:3]
    with _lock:
        rgb = tcg.scan(card_id)[..., :3].astype(np.float32)
    fits = []
    for type_name in megaretype.TYPES:
        fit = _icon_fit(rgb, type_name, (cx, cy), r, ROW_FIT)
        if fit is not None and float(np.abs(fit[2] - fit[3]).max()) >= ROW_CONTRAST:
            fits.append((fit[1], type_name))
    fits.sort()
    if not fits or fits[0][0] > ROW_MATCH or (len(fits) > 1 and fits[1][0] - fits[0][0] < ROW_APART):
        return None
    return fits[0][1]


# ---------------------------------------------------------------- what the print sets, and the print without it
def _shapes(rgb, ink, cover):
    """bool HxW: the print's shapes in ink near cover (what the composers set there), whole where they touch its
    letters."""
    near = dilate(cover > 0.05, GLYPH_REACH)
    like = near & (np.abs(rgb - np.asarray(ink, np.float32)).max(-1) < GLYPH_NEAR)
    _, labels = cv2.connectedComponents(like.astype(np.uint8))
    hit = np.unique(labels[like & (cover > 0.4)])
    return np.isin(labels, hit[hit > 0])


@functools.lru_cache(maxsize=8)
def glyphs(card_id):
    """{"name" | "moves" | "row" | "icon": bool HxW}: what the print sets in each group, keyline and all: the name, ex
    logo and HP; the abilities and attacks with their icons; the weakness row's values and icons (not its labels);
    the name-bar icon."""
    from . import modern
    scan = tcg.scan(card_id)
    rgb = scan[..., :3].astype(np.float32)
    card = modern.read_card(card_id)
    lk = look(card_id)
    halo = lk.halo
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # the printed card's fit was reported when it was set
        name = modern._drawn(modern._name, card)
        moved = modern.moves_as_printed(scan, card)
        row = modern._drawn(modern._row, card, compose.WHITE)
    inks = [lk.ink] + [ink[0] for ink in modern.name_inks(scan, card).values()]
    cover = modern._cover(name, tuple(name))
    shapes = np.zeros((H, W), bool)
    for ink in inks:
        shapes |= _shapes(rgb, ink, cover)
    out["name"] = dilate(shapes | (cover > 0.05), halo)
    for group, drawn, icon_kinds in (("moves", moved, ("icon",)), ("row", row, ("row_icon",))):
        text = modern._cover(drawn, tuple(k for k in drawn if k not in icon_kinds))
        icons = modern._cover(drawn, icon_kinds)
        out[group] = dilate(_shapes(rgb, lk.ink, text) | (text > 0.05) | (icons > 0.05), halo)
    yy, xx = np.mgrid[:H, :W]
    out["icon"] = np.hypot(xx - lk.icon_at[0], yy - lk.icon_at[1]) < ICON_R + lk.keyline[1] + HALO_PAD
    return out


def _digest(rgba):
    return hashlib.sha256(np.ascontiguousarray(rgba, np.float32).tobytes()).hexdigest()[:12]


def _all_glyphs(card_id):
    hole = np.zeros((H, W), bool)
    for mask in glyphs(card_id).values():
        hole |= mask
    return hole


def _cached(png, make):
    """The RGBA image cached at png, made by make() and written whole (a temporary file renamed over it: a reader on
    another thread, or a run stopped half way, never sees half a file)."""
    if png.exists():
        return load_rgba(png)
    with _lock:
        if png.exists():
            return load_rgba(png)
        out = make()
        tmp = png.with_name(png.stem + ".tmp.png")
        save_rgba(out, tmp)
        os.replace(tmp, png)
        return np.clip(out, 0, 255).astype(np.uint8).astype(np.float32)      # as save_rgba writes it


def blank(card_id):
    """RGBA float32: the print with everything glyphs finds taken off, cached per print and holes. LaMa fills the
    holes with the weakness row's labels hidden from it too (it copies them into the row's holes as letters:
    modern.fill_band); the labels stay as printed. Where the art's silhouette is known (the white plate:
    silhouette), the holes over the art window are filled per side of its edge, the edge's own look set along it
    (_by_side, _edge_look)."""
    scan = tcg.scan(card_id)
    hole = _all_glyphs(card_id)

    def make():
        from . import modern
        lk = look(card_id)
        labels = dilate(_cores(scan[..., :3].astype(np.float32), lk.ink, modern.ROW_LABELS), lk.halo)
        share = silhouette(card_id)
        if share is None:
            filled = inpaint.inpaint(scan, hole | labels)
        else:
            filled = _by_side(inpaint.inpaint, scan, hole, share, hidden=labels)
            filled[..., :3] = _edge_look(filled[..., :3], scan[..., :3], hole, share)
            filled[..., :3] = _weave(filled[..., :3], scan[..., :3], hole, share, labels)
        out = scan.copy()
        out[hole] = filled[hole]
        return out

    return _cached(cache.path("assets", f"bwr-v{VERSION}", f"blank-{card_id}-{_digest(scan)}-{_digest(hole)}.png"),
                   make)


# ---------------------------------------------------------------- the art's edge under the text
# A hole that straddles the art's edge (a paragraph over Zekrom's foot) is filled by LaMa with a guess that follows
# the hole: a block of art cut square along it, claws hanging under it. The white plate knows the art's silhouette (no
# foil there) all round the text and between its words, so: the silhouette is read off the plate where its own
# letters are not (EDGE_GROW px past the front's holes: its letters are softer), smoothed (EDGE_SIGMA px: Reshiram's
# ground prints grey stripes on it), split at Otsu's level, its dark shapes that join a big one (EDGE_BIG px, through
# the holes too: the art seen between letters) the art; LaMa completes that black-on-white shape under the holes
# (silhouette). Inside EDGE_ZONE (the art window), each hole is then filled from its own side only (LaMa with the other
# side hidden), the two put together along the edge (EDGE_SOFT px), and the edge's look (Zekrom's navy outline,
# Victini's deep red one) set along it: the print's mean colour by signed px across its known edge (EDGE_PROFILE),
# added to the fills as its departure from the two sides' colours (EDGE_INSIDE / EDGE_OUTSIDE px in), weighted
# EDGE_BAND (rising, held, falling).
EDGE_ZONE = (30, 100, 703, 880)         # x0, y0, x1, y1: inside the frame's side borders (dark, not the weave)
EDGE_GROW, EDGE_SIGMA, EDGE_BIG = 2, 2.0, 4000
EDGE_SHARP = 3.0                        # the completed shape's grey sharpened this much about its half
EDGE_SOFT = 0.7
EDGE_PROFILE = (-3.0, 6.0, 0.5)         # signed px (+ inside the art): from, to, step
EDGE_INSIDE, EDGE_OUTSIDE = 4.0, -2.0
EDGE_BAND = (-1.0, 0.0, 3.0, 4.5)
EDGE_SAMPLES = 30                       # px a profile step needs
EDGE_FAR = 4                            # px from the holes the profile is read
EDGE_MARGIN = 48                        # px of the print round the holes the fills see


def _zone():
    x0, y0, x1, y1 = EDGE_ZONE
    out = np.zeros((H, W), bool)
    out[y0:y1, x0:x1] = True
    return out


def _soft(plane, known, sigma):
    """plane smoothed over its known pixels only (normalised: what is unknown does not darken or lighten it)."""
    w = known.astype(np.float32)
    num = cv2.GaussianBlur(plane.astype(np.float32) * w, (0, 0), sigma)
    return num / np.maximum(cv2.GaussianBlur(w, (0, 0), sigma), 1e-3)


@functools.lru_cache(maxsize=8)
def silhouette(card_id):
    """HxW float32 0..1: how much each pixel is the art (the plate's silhouette, completed under the holes), or None
    without the print's plate (no TCG Live extract, no foil)."""
    from . import foil
    if not tcg.TCGLIVE:
        return None
    try:
        record = foil.printings(card_id)["base"]
        if not foil.is_foil(record) or not record.get("_w"):
            return None
        plate = foil.plate(record)
    except (ValueError, KeyError, OSError, StopIteration):
        return None
    unknown = dilate(_all_glyphs(card_id), EDGE_GROW)
    known = ~unknown
    smooth = _soft(plate, known, EDGE_SIGMA)
    levels = np.clip(smooth[known & _zone()], 0, 255).astype(np.uint8).reshape(-1, 1)
    level, _ = cv2.threshold(levels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (smooth < level) & known
    n, labels = cv2.connectedComponents((dark | unknown).astype(np.uint8))
    art = dark & (np.bincount(labels[dark], minlength=n) >= EDGE_BIG)[labels]
    shape = np.where(art, 0.0, 255.0).astype(np.float32)
    done = inpaint.inpaint(np.dstack([shape, shape, shape, np.full((H, W), 255, np.float32)]), unknown)[..., 0]
    share = np.where(unknown, 1 - done / 255, art.astype(np.float32))
    out = np.clip((share - 0.5) * EDGE_SHARP + 0.5, 0, 1).astype(np.float32)
    out.setflags(write=False)
    return out


def _by_side(fill, img, hole, share, hidden=None):
    """img with its holes filled by fill(img, gap) -> img: inside EDGE_ZONE from each hole's own side of the art's
    edge (the other side hidden too), the two put together along the edge; elsewhere as fill makes them. hidden:
    what fill is never shown either (bool HxW)."""
    hidden = np.zeros((H, W), bool) if hidden is None else hidden
    out = fill(img, hole | hidden)
    todo = hole & _zone()
    if not todo.any():
        return out
    art = share > 0.5
    ys, xs = np.nonzero(todo)
    m = EDGE_MARGIN
    y0, y1 = max(0, ys.min() - m), min(H, ys.max() + 1 + m)
    x0, x1 = max(0, xs.min() - m), min(W, xs.max() + 1 + m)
    crop, a, gap = img[y0:y1, x0:x1], art[y0:y1, x0:x1], (hole | hidden)[y0:y1, x0:x1]
    soft = cv2.GaussianBlur(a.astype(np.float32), (0, 0), EDGE_SOFT)
    soft = soft[..., None] if img.ndim == 3 else soft
    both = fill(crop, gap | ~a) * soft + fill(crop, gap | a) * (1 - soft)
    region, t = out[y0:y1, x0:x1], todo[y0:y1, x0:x1]
    region[t] = both[t]
    return out


# The woven ground under the text: LaMa fills it with the weave smoothed, a darker blur where each line of text was
# (Victini's red weave shows it most). The weave repeats, so a hole on the ground (WEAVE_CLEAR px off the art) takes
# the ground's own pixels from the nearest shift at which the weave matches itself, read where the text lies
# (WEAVE_TOP down): windows of known ground (WEAVE_WINDOW px, WEAVE_WINDOWS of them) matched round themselves within
# WEAVE_REACH px, a shift where their mean normalised correlation peaks at WEAVE_MATCH or more. Each copied pixel takes the
# ground's brightness at it over its source's (the known ground smoothed WEAVE_SHADE px: finer, it follows the holes'
# shapes deep in a paragraph, and the copies show them). A pixel no shift reaches the ground from (deep in a paragraph)
# keeps LaMa's fill (copies of copies drift into speckle), as does a weave too faint to match itself (Reshiram's grey
# lines on white).
WEAVE_TOP, WEAVE_CLEAR, WEAVE_WINDOW, WEAVE_WINDOWS = 500, 2, 48, 5
WEAVE_REACH, WEAVE_MATCH, WEAVE_SHADE = 40, 0.6, 16.0


def weave_shifts(grey, ground):
    """[(dy, dx)]: the shifts at which the ground's texture repeats (see above), nearest first."""
    t, reach = WEAVE_WINDOW, WEAVE_REACH
    ok = cv2.erode(ground.astype(np.uint8), np.ones((t, t), np.uint8)) > 0
    ok[:max(WEAVE_TOP, reach + t)] = False
    ok[H - reach - t:] = False
    ok[:, :reach + t] = False
    ok[:, W - reach - t:] = False
    ys, xs = np.nonzero(ok)
    if not len(ys):
        return []
    picks = np.linspace(0, len(ys) - 1, min(WEAVE_WINDOWS, len(ys))).round().astype(int)
    g = grey.astype(np.float32)
    score = np.zeros((2 * reach + 1, 2 * reach + 1), np.float32)
    for i in picks:
        cy, cx = ys[i], xs[i]
        tmpl = g[cy - t // 2:cy + t // 2, cx - t // 2:cx + t // 2]
        area = g[cy - t // 2 - reach:cy + t // 2 + reach, cx - t // 2 - reach:cx + t // 2 + reach]
        score += cv2.matchTemplate(area, tmpl, cv2.TM_CCOEFF_NORMED)
    score /= len(picks)
    dy, dx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    d2 = dy ** 2 + dx ** 2
    # a repeat is a peak of the match (a smooth texture also matches itself a little way off, half a stripe out of step)
    peak = score >= cv2.dilate(score, np.ones((3, 3), np.uint8))
    good = peak & (score >= WEAVE_MATCH) & (d2 >= 9) & (d2 <= reach * reach)
    order = np.argsort(d2[good], kind="stable")
    return list(zip(dy[good][order].tolist(), dx[good][order].tolist()))


def _known_smooth(rgb, known, sigma, rounds=4, reached=0.05):
    """rgb smoothed over its known pixels only (normalised), sigma px; a pixel the known ones hardly reach (deep in a
    paragraph's hole) from twice as far, and so on, rounds times."""
    out = np.zeros_like(rgb, dtype=np.float32)
    missing = np.ones(known.shape, bool)
    w = known.astype(np.float32)
    for k in range(rounds):
        s = sigma * 2 ** k
        den = cv2.GaussianBlur(w, (0, 0), s)
        take = missing & (den > reached) if k < rounds - 1 else missing
        if take.any():
            num = cv2.GaussianBlur(rgb * w[..., None], (0, 0), s)
            out[take] = num[take] / np.maximum(den[take], 1e-6)[:, None]
            missing &= ~take
        if not missing.any():
            break
    return out


def _weave(rgb, scan_rgb, hole, share, hidden):
    """rgb with the holes on the woven ground (inside EDGE_ZONE) copied from the weave one repeat over (see above)."""
    ground = share < 0.5
    near_art = dilate(~ground, WEAVE_CLEAR)
    todo = hole & _zone() & ground & ~near_art
    known = ground & _zone() & ~dilate(hole | hidden, WEAVE_CLEAR) & ~dilate(~ground, WEAVE_CLEAR + 1)
    if not todo.any() or not known.any():
        return rgb
    shifts = weave_shifts(scan_rgb.mean(-1), known)
    if not shifts:
        return rgb
    bright = _known_smooth(scan_rgb, known, WEAVE_SHADE)
    ys, xs = np.nonzero(todo)
    left = np.ones(len(ys), bool)
    out = rgb.copy()
    for dy, dx in shifts:
        sy, sx = ys + dy, xs + dx
        idx = np.flatnonzero(left & (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W))
        take = idx[known[sy[idx], sx[idx]]]
        if len(take):
            ty, tx, fy, fx = ys[take], xs[take], sy[take], sx[take]
            out[ty, tx] = scan_rgb[fy, fx] + bright[ty, tx] - bright[fy, fx]
            left[take] = False
        if not left.any():
            break
    return np.clip(out, 0, 255)


def _signed(art):
    """HxW float32: px from art's edge, + inside it."""
    a = art.astype(np.uint8)
    return (cv2.distanceTransform(a, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - a, cv2.DIST_L2, 5)).astype(np.float32)


def _edge_weight(s):
    a, b, c, d = EDGE_BAND
    return np.clip(np.minimum((s - a) / (b - a), (d - s) / (d - c)), 0, 1).astype(np.float32)


def _edge_look(rgb, scan_rgb, hole, share):
    """rgb with the art's edge's look added along the edge under the holes in EDGE_ZONE (see above)."""
    art = share > 0.5
    s = _signed(art)
    usable = _zone() & ~dilate(hole, EDGE_GROW + EDGE_FAR)
    lo, hi, step = EDGE_PROFILE
    centres = np.arange(lo, hi, step) + step / 2
    rows, have = [], []
    for c in centres:
        sel = usable & (np.abs(s - c) <= step / 2)
        if sel.sum() >= EDGE_SAMPLES:
            rows.append(np.median(scan_rgb[sel], axis=0))
            have.append(c)
    if len(have) < 4:
        return rgb
    have, rows = np.array(have), np.array(rows, np.float32)
    inside, outside = rows[have > EDGE_INSIDE], rows[have < EDGE_OUTSIDE]
    if not len(inside) or not len(outside):
        return rgb
    todo = hole & _zone() & (np.abs(s) <= max(abs(EDGE_BAND[0]), EDGE_BAND[3]))
    if not todo.any():
        return rgb
    st = s[todo]
    look_at = np.stack([np.interp(st, have, rows[:, c]) for c in range(3)], axis=-1)
    soft = cv2.GaussianBlur(art.astype(np.float32), (0, 0), EDGE_SOFT)[todo][:, None]
    base = inside.mean(0) * soft + outside.mean(0) * (1 - soft)
    out = rgb.copy()
    out[todo] = rgb[todo] + (look_at - base) * _edge_weight(st)[:, None]
    return out


def taken_off(card_id, original, parts, card, scan):
    """bool HxW: what the edited groups take off the print: each group's glyphs where modern.taken_off takes print
    off (all of the name and moves; in the weakness row only what changes)."""
    from . import modern
    found = glyphs(card_id)
    off = np.zeros((H, W), bool)
    for group in ("name", "moves"):
        if group in parts:
            off |= found[group]
    if "row" in parts:
        _, row = modern.taken_off(card_id, original, ("row",), card, scan)
        off |= found["row"] & dilate(row, 1)
    return off


# ---------------------------------------------------------------- setting the edits
def _icons(canvas, card, lk):
    """The name-bar icon of the card's type, or a dual type's pair (dual.draw_pair), where the print's was."""
    pair = card.get("dual") or dual.types(card)
    with layers.kind("type_icon"):
        if pair:
            dual.draw_pair(canvas, pair)
        else:
            compose.energy(card["type"], lk.icon_at[0], lk.icon_at[1], ICON_R, canvas, kind="name")


class Edit:
    """What an edit does to a Black White Rare print, as compose_card makes it: the groups it changes
    (modern.changed), a dual type's pair, the in-place plan (inplace.find: Energy and damage alone changing keep the
    print) and what is taken off the print for the rest (off: the edited groups' glyphs, the name-bar icon when the
    type changes)."""

    def __init__(self, card_id, card, original):
        from . import inplace, modern
        self.scan = tcg.scan(card_id)
        self.look = look(card_id)
        self.groups = modern.changed(original, card)
        self.pair = card.get("dual") or dual.types(card)
        self.retyped = "type" in self.groups or bool(self.pair)
        with compose.styled(Style(card_id)):        # its icons are the print's: the cost column is matched with them
            self.plan = (inplace.find(self.scan, original, card, ink=self.words) if "moves" in self.groups
                         else None)
        self.parts = tuple(g for g in self.groups if g not in ("type", "rule") and not (g == "moves" and self.plan))
        self.off = taken_off(card_id, original, self.parts, card, self.scan) if self.parts else np.zeros((H, W), bool)
        if self.retyped:
            self.off = self.off | glyphs(card_id)["icon"]

    @property
    def words(self):
        """(fill, keyline): what the print sets its words in."""
        return self.look.ink, self.look.keyline

    @property
    def any(self):
        return bool(self.groups) or bool(self.pair)


def compose_card(card_id, card, original):
    """-> (RGBA float32 733x1024, report) as modern.compose_card: the print with the edits made in its palette."""
    from . import inplace, modern
    e = Edit(card_id, card, original)
    scan, lk = e.scan, e.look
    if not e.any:
        return scan.copy(), {"card": card, "edited": [], "taken_off": None}
    empty = blank(card_id)
    take = lambda img, hole: np.where(hole[..., None], empty, img)     # noqa: E731 - the print without its print
    with compose.styled(Style(card_id)):
        canvas = take(scan, e.off)
        if "stage" in e.groups:
            canvas = staged(canvas, card, original, lk)
        if e.retyped:
            _icons(canvas, card, lk)
        if "name" in e.groups:
            logo = modern.card_logo(scan, original) if card["family"] == "ex" else None
            inks = {kind: (fill, edge or lk.keyline) for kind, (fill, edge) in modern.name_inks(scan, original).items()}
            modern._name(canvas, card, logo, {"name": e.words, "hp": e.words, **inks})
        if "rule" in e.groups and card.get("mega_rule"):
            canvas = ruled(canvas, card, original, lk)
        if e.plan:
            canvas = inplace.apply(canvas, e.plan, original, ink=e.words, fill=take)
        elif "moves" in e.groups:
            shrink = modern._moves(canvas, card, *e.words)
            if shrink is not None and shrink < 1:
                warnings.warn(f"{card_id}: ability/attack text set at {shrink:.0%} to fit")
        if "row" in e.groups:
            modern._row(canvas, modern.row_on(original, card), *e.words)
    canvas[..., 3] = scan[..., 3]
    edited = list(e.groups) + (["type"] if e.pair and "type" not in e.groups else [])
    return canvas, {"card": card, "edited": edited, "taken_off": e.off}


# ---------------------------------------------------------------- the holofoil
# A Black White Rare's printing is TCG Live's Rainbow foil over its own white plate and etch, which print what the card
# prints by role, whatever its palette: on the plate the words light and their keyline dark (a little darker where
# the art's silhouette keeps the foil off: about 200 and 60 over the foil, 180 and 50 over the art), an icon's disc
# light and its symbol and ring dark (250, 30); on the etch the other way round (words about 10, keylines 250; discs 0,
# symbols 255). So an edit is made on them as on the front (build_foil): what it takes off comes off (their blanks,
# made as the front's is), and what it sets is set at the plate's and etch's values for its role, read off the front
# (where between the print's ink and its keyline a pixel lies). Stage pieces and the Mega Evolution rule are cut out
# of the plate, as on the Scarlet & Violet ex plates (foil.STAGE_CUT).
WORD_KINDS = ("name", "hp", "logo", "text", "row_text", "ability_name", "swap_ink")
ICON_KINDS = ("icon", "row_icon", "type_icon", "badge", "swap_icon")
OPEN_PLATE = (90.0, 160.0)     # blank plate value: the art's silhouette under it / the foil
PLANE_GROW = 2                 # px a plane's holes are grown past the front's (the plate prints them softer)


def _etch_card(etch):
    """The etch's card part (L float32, card space) and how to put an edited one back, or (None, None) for an etch
    that is not 1024 x 1024 in TCG Live's layout."""
    if etch is None or etch.shape[:2] != (1024, 1024):
        return None, None
    plane = (etch[..., 0] if etch.ndim == 3 else etch).astype(np.float32)
    x0 = tcg.BLEED_X

    def put_back(card_plane):
        out = np.array(etch, copy=True)
        value = np.clip(np.round(card_plane), 0, 255).astype(np.uint8)
        if out.ndim == 3:
            for c in range(min(3, out.shape[2])):
                out[:, x0:x0 + W, c] = value
        else:
            out[:, x0:x0 + W] = value
        return out

    return plane[:, x0:x0 + W].copy(), put_back


def _plane_holes(card_id):
    """bool HxW: every glyph the print sets, grown by PLANE_GROW (the plate, a 512 px mask, prints them softer)."""
    return dilate(_all_glyphs(card_id), PLANE_GROW)


def _plane_blank(card_id, plane, name):
    """A plate or etch plane (card space) with the print's glyphs taken off, cached per plane and holes: LaMa, each hole
    from its own side of the art's edge (_by_side) where the silhouette is known, so it continues what that side
    prints (the etch's lines, Reshiram's plate's stripes, a flat plate's foil or none) and makes up no letters or
    discs (shown both sides of an edge at once, it drew blobs of the one in the other)."""
    hole = _plane_holes(card_id)

    def lama(img, gap):
        return inpaint.inpaint(np.dstack([img, img, img, np.full(img.shape, 255, np.float32)]), gap)[..., 0]

    def make():
        share = silhouette(card_id)
        filled = lama(plane, hole) if share is None else _by_side(lama, plane, hole, share)
        out = np.where(hole, filled, plane)
        return np.dstack([out, out, out, np.full((H, W), 255, np.float32)])

    png = cache.path("assets", f"bwr-v{VERSION}", f"{name}-{card_id}-{_digest(plane)}-{_digest(hole)}.png")
    return _cached(png, make)[..., 0]


def _roles(card_id, plane, blank_plane):
    """{"word": (ink over the art, ink over the foil, keyline over the art, keyline over the foil), "icon": (disc,
    symbol)}: the values a plane prints the print's words and icons at (medians over the printed ones)."""
    from . import modern
    scan = tcg.scan(card_id)
    rgb = scan[..., :3].astype(np.float32)
    lk = look(card_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = modern.moves_as_printed(scan, modern.read_card(card_id)).get("text")
    cores = (_shapes(rgb, lk.ink, text) if text is not None else np.zeros((H, W), bool))         & (np.abs(rgb - lk.ink).max(-1) < CORE_NEAR)
    ring = dilate(cores, 2) & ~dilate(cores, 1)
    under = cv2.blur(blank_plane, (15, 15))
    art, foil = under < OPEN_PLATE[0], under > OPEN_PLATE[1]
    pick = lambda where, fallback: float(np.median(plane[where])) if where.sum() > 30 else fallback  # noqa: E731
    ink, key = pick(cores, 128.0), pick(ring, 128.0)
    words = (pick(cores & art, ink), pick(cores & foil, ink), pick(ring & art, key), pick(ring & foil, key))
    yy, xx = np.mgrid[:H, :W]
    cx, cy = lk.icon_at
    type_name = (tcg.card(card_id).get("types") or ["Colorless"])[0]
    cov = symbol(type_name, (H, W), cx, cy, ICON_R)
    inside = np.hypot(xx - cx, yy - cy) < ICON_R - 1.5
    icons = (pick(inside & (cov < 0.05), 255.0), pick(inside & (cov > 0.95), 0.0))
    return {"word": words, "icon": icons}


def _role(canvas, lk):
    """HxW float32: where each pixel of the front lies between the print's keyline (0) and its ink (1)."""
    ink, key = lk.ink.astype(np.float32), lk.keyline[0].astype(np.float32)
    d = ink - key
    return np.clip(((canvas[..., :3] - key) * d).sum(-1) / max(float((d * d).sum()), 1.0), 0, 1)


def _edited_plane(plane, blank_plane, holes, drawn, role, roles):
    """A plane (card space) with an edit made on it: the holes from its blank, then what was drawn by kind at its
    values for the role each pixel of the front plays."""
    out = np.where(holes, blank_plane, plane)
    cover = lambda kinds: np.max([drawn[k] for k in kinds if k in drawn] or [np.zeros((H, W), np.float32)],  # noqa: E731
                                 axis=0)
    open_share = np.clip((cv2.blur(blank_plane, (15, 15)) - OPEN_PLATE[0]) / (OPEN_PLATE[1] - OPEN_PLATE[0]), 0, 1)
    ink_art, ink_foil, key_art, key_foil = roles["word"]
    ink = ink_art + (ink_foil - ink_art) * open_share
    key = key_art + (key_foil - key_art) * open_share
    words = np.clip(cover(WORD_KINDS), 0, 1)
    out = out * (1 - words) + (key + (ink - key) * role) * words
    disc, sym = roles["icon"]
    icons = np.clip(cover(ICON_KINDS), 0, 1)
    out = out * (1 - icons) + (sym + (disc - sym) * role) * icons
    return out


def _holes(card_id, card, original, drawn):
    """bool HxW: what the edit takes off the print (Edit.off) and, made in place, the printed symbols, damages and
    cost icons it swaps."""
    from . import inplace
    e = Edit(card_id, card, original)
    holes = e.off.copy()
    if inplace.OFF in drawn:
        holes |= dilate(drawn[inplace.OFF] > 0.05, inplace.SYMBOL_GROW + int(np.ceil(e.look.keyline[1])))
    if e.plan:
        yy, xx = np.mgrid[:H, :W]
        r = inplace.cost_r(original) + inplace.ICON_CLEAR
        for _, _, cx, cy in e.plan["icons"]:
            holes |= np.hypot(xx - cx, yy - cy) <= r
    return holes


def build_foil(card_id, card, canvas, drawn, original):
    """foil.build_modern for a Black White Rare: its own printing (TCG Live's Rainbow over its white plate and etch),
    the plate and etch edited as the front was (see above). Same shape as foil.build."""
    from . import foil
    record = foil.printings(card_id)["base"]
    out = {"front": foil.modern_front(card_id, canvas), "base": None, "reverse": None}
    if not foil.is_foil(record):
        return out
    lk = look(card_id)
    # grown: the plate prints its glyphs softer; kept to the print's glyphs (every hole an edit makes is one of them)
    holes = dilate(_holes(card_id, card, original, drawn), PLANE_GROW) & _plane_holes(card_id)
    role = _role(canvas, lk)
    plate = foil.plate(record)
    blank_plate = _plane_blank(card_id, plate, "plate")
    img = _edited_plane(plate, blank_plate, holes, drawn, role, _cached_roles(card_id, "plate", plate, blank_plate))
    cut = np.clip(np.max([drawn[k] for k in foil.STAGE_CUT + ("stage_tab",) if k in drawn]
                         or [np.zeros((H, W), np.float32)], axis=0), 0, 1)
    img = img * (1 - cut)
    etch = foil.texture(record, record.get("_e"))
    plane, put_back = _etch_card(etch)
    if plane is None and etch is not None:
        warnings.warn(f"{card_id}: its etch is not 1024 x 1024 in TCG Live's layout: kept as printed, not edited")
    if plane is not None:
        blank_etch = _plane_blank(card_id, plane, "etch")
        etch = put_back(_edited_plane(plane, blank_etch, holes, drawn, role,
                                      _cached_roles(card_id, "etch", plane, blank_etch)))
    spec = (foil.legacy_shader(record.get("_s") or ""), foil.material_name(record.get("_f") or ""),
            record.get("_cc") or None)
    alpha = canvas[..., 3]
    out["base"] = (spec, foil.plate_texture(img * (alpha / 255)),
                   {"etch": etch, "cf": foil.texture(record, record.get("_cf"))})
    return out


_roles_cache = {}
ROLES_KEEP = 16          # planes whose values are kept (four prints, a plate and an etch each)


def _cached_roles(card_id, name, plane, blank_plane):
    """_roles, kept per plane (a plane's own digest: the extract's files can change under a running GUI)."""
    key = (card_id, name, _digest(plane))
    with _lock:
        if key not in _roles_cache:
            while len(_roles_cache) >= ROLES_KEEP:
                _roles_cache.pop(next(iter(_roles_cache)))
            _roles_cache[key] = _roles(card_id, plane, blank_plane)
        return _roles_cache[key]


def _in_shades(canvas, draw, lk):
    """canvas with what draw(canvas) sets taken into the print's shades: each pixel's drawn colour (unmixed from what
    was under it by its recorded coverage) through Look.shade. What draw records stays recorded."""
    before = canvas.copy()
    with layers.recording() as drawn:
        draw(canvas)
    for kind, cover in drawn.items():                 # into the caller's record too (the holofoil cuts by it)
        with layers.kind(kind):
            layers.record(cover)
    a = np.zeros((H, W), np.float32)
    for cover in drawn.values():
        np.maximum(a, cover, out=a)
    a = np.clip(a, 0, 1)[..., None]
    set_rgb = (canvas[..., :3] - before[..., :3] * (1 - a)) / np.maximum(a, 1e-3)
    shaded = lk.shade(np.clip(set_rgb, 0, 255))
    canvas[..., :3] = np.where(a > 0.01, before[..., :3] * (1 - a) + shaded * a, before[..., :3])
    return canvas


def staged(canvas, card, original, lk):
    """canvas with the edited Stage set: the pieces stage.draw sets on a Scarlet & Violet card (ring, strip, portrait,
    a regular card's swoosh) in the print's shades, and the tab's own lettering changed to the stage's word (retab)."""
    from . import modern
    parts = modern.stage_parts(original, card)
    pieces = tuple(p for p in parts if p != "tab")
    if pieces:                  # era "sv": the Scarlet & Violet ring, not the sprite's with its silver border's remnant
        canvas = _in_shades(canvas, lambda c: stage.draw(c, card, pieces, era="sv"), lk)
    if "tab" in parts:
        canvas = retab(canvas, card["stage"])
    return canvas


def ruled(canvas, card, original, lk):
    """canvas with the Mega Evolution rule set (megarule.draw) in the print's shades."""
    from . import megarule
    return _in_shades(canvas, lambda c: megarule.draw(c, card, printed_badge=megarule.prints_badge(original)), lk)


# The tab's lettering: the Mega Evolution tabs' letters (stage.letters: they lie on these prints' within a pixel), not
# the tab's dark lower band that reading takes in with them (a shape wider than TAB_LETTER_W px). A word sprite's pixel
# is all letter at HSV value TAB_FILL[0], none at [1]. The print's letters are those of its pixels near them within
# TAB_NEAR RGB of their median, set again with a keyline TAB_EDGE px wide in the colour just round them.
TAB_LETTER_W = 40
TAB_FILL = (0.45, 0.70)
TAB_NEAR, TAB_EDGE = 60, 1.0


def _letters(sprite):
    """bool HxW: a tab sprite's letters (stage.letters without the band under them)."""
    hard = stage.letters(sprite)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(hard.astype(np.uint8))
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_WIDTH] <= TAB_LETTER_W
    return keep[labels]


def word_cover(stage_number):
    """HxW float32: the lettering of a stage's tab (STAGE 1, STAGE 2, MEGA, TERA) as the Mega Evolution tabs print it
    (dark on silver), its anti-aliased edge kept."""
    sprite = stage.sprite_of(stage_number)
    _, _, val = hsv(sprite[..., :3])
    soft = np.clip((TAB_FILL[1] - val) / (TAB_FILL[1] - TAB_FILL[0]), 0, 1) * (sprite[..., 3] > 128)
    return (soft * dilate(_letters(sprite), 1)).astype(np.float32)


def retab(canvas, stage_number):
    """The tab's BASIC changed to the stage's word: the print's letters (and their keyline) taken off the tab and
    filled from the tab round them, the word's (word_cover) set where they were, in their fill and keyline."""
    rgb = canvas[..., :3]
    prior = _letters(stage.basic_tab())
    core = cv2.erode(prior.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    fill = np.median(rgb[core if core.any() else prior], axis=0)
    old = dilate(prior, 1) & (np.abs(rgb - fill).max(-1) < TAB_NEAR) | prior
    edge = np.median(rgb[dilate(old, 1) & ~old], axis=0)
    gone = dilate(old, 2)
    out = canvas.copy()
    patched = cv2.inpaint(np.clip(rgb, 0, 255).astype(np.uint8), gone.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    out[..., :3] = np.where(gone[..., None], patched.astype(np.float32), rgb)
    word = word_cover(stage_number)
    with layers.kind("stage_tab"):
        layers.record(np.maximum(gone.astype(np.float32), word))
        ts.stamp(out, word, fill, (edge, TAB_EDGE, 1.0))
    with layers.kind("stage_text"):
        layers.record(word)
    return out


def put_icon(canvas, card_id, type_name, cx, cy, r, kind="cost"):
    """The type's icon in the print's style on canvas (for tests and checks)."""
    sprite, base_r = Style(card_id).icon(type_name, kind)
    put_sprite(canvas, sprite, cx, cy, scale=r / base_r)


# ---------------------------------------------------------------- made ahead
PRINTS = ("sv10.5b-171", "sv10.5b-172", "sv10.5w-172", "sv10.5w-173")     # every Black White Rare (TCGdex)


def prepare(card_id):
    """Make what a Black White Rare's first edit would wait for (about 10 s a print, cached): its palette, glyphs,
    weakness, the print without its print, every type's icon symbol and, with the TCG Live extract, the white plate
    and etch without it too."""
    from . import foil, modern
    look(card_id)
    modern.read_card(card_id)                 # its weakness read off the print
    blank(card_id)
    for type_name in megaretype.TYPES:
        try:
            symbol(type_name, (8, 8), 4.0, 4.0, 3.0)
        except (LookupError, OSError, ValueError):      # Fairy's coin wants the TCG Live extract: made when used
            pass
    if not tcg.TCGLIVE:
        return
    record = foil.printings(card_id)["base"]
    if not foil.is_foil(record):
        return
    plate = foil.plate(record)
    _cached_roles(card_id, "plate", plate, _plane_blank(card_id, plate, "plate"))
    plane, _ = _etch_card(foil.texture(record, record.get("_e")))
    if plane is not None:
        _cached_roles(card_id, "etch", plane, _plane_blank(card_id, plane, "etch"))


def warm(lock=None, card_ids=PRINTS):
    """prepare every print, one at a time under lock (the GUI's render lock: LaMa and the builders are not
    thread-safe), so a first edit does not wait; a print that fails is skipped with a warning. -> ids prepared."""
    import contextlib
    done = []
    for card_id in card_ids:
        try:
            with lock if lock is not None else contextlib.nullcontext():
                prepare(card_id)
            done.append(card_id)
        except Exception as e:                       # noqa: BLE001 - made ahead only: the first edit tries again
            warnings.warn(f"{card_id}: not prepared ahead ({type(e).__name__}: {e})")
    return done
