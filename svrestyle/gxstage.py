"""A Pokemon-GX print's Stage set again on its print (gxedit's "stage" group): its BASIC / STAGE 1 / STAGE 2 tab, the
"Evolves from" strip and the octagon with the evolution portrait, as Sun & Moon prints them.

Every Sun & Moon print (GX or not, regular, full art, rainbow, Shiny Vault) sets the same pieces in the same place
(measured on gxprint.SOURCES' 128 regular GX prints, by stage: SOURCES; and on the 209 Stage GX prints of the sm sets:
every one within a level or two of their median, none shifted): the tab (its lettering the stage), and on a Stage card
the octagon (a silver bevel round a light, vertically striped disc the pre-evolution stands on) and the strip, its end
cut by one slanted stripe on a Stage 1, two on a Stage 2. The pieces are lifted from those prints (pieces: what they
agree on, its edge as soft as their spread says; the octagon's disc as most of them show it round their portraits, the
strip's ground under its words as the prints whose letters leave it bare show it; their drop shadow, down and right). Gold prints (Ultra Prism's Lunala and Solgaleo, Hidden Fates' gold) print
them gold: the silver pieces are recoloured by what the print's own tab makes of the silver one (tint).

The "Evolves from" line is Segoe UI Semibold Italic, as Scarlet & Violet's (stage.py) but smaller: fitted on 10 prints'
whole lines (Eevee to Unidentified Fossil), ending where theirs do; black (the prints' letter cores).

A portrait is lifted whole from a Sun & Moon card evolving from the Pokemon (any print of the era, its octagon checked
against the pieces: the same disc, the same figures), or a named card's (Portrait from card: an SM-era Stage card's
octagon, any other card's portrait or art as stage.from_card gives it); else the Pokemon's figure (stage.home_sprite,
pokeapi_sprite: the renders the prints' figures are) set on the disc as the prints set theirs (FIGURE).

What changes: a Stage card made Basic loses its octagon, strip and shadow (taken_off, erase: LaMa at half size rebuilds
the art and name bar under them, the card's own frame they covered set as the Basic prints show it) and takes the
BASIC tab; a Basic made a Stage card takes the pieces whole and their shadow; a Stage 1 made Stage 2 (or back) its tab and the strip's end. A new "Evolves from" name
clears the strip's words and sets the line again; a new Pokemon to evolve from (or a named card) a new portrait. What
does not change keeps the print's pixels. Recorded as "gx_stage" (the pieces pasted), "evolves", "portrait" and
"figure" (foil.build_gx sets the pieces' plate and etch as their foil's prints do: foil_pieces).
"""
import functools
import re
import threading
import warnings

import cv2
import numpy as np

from . import cache, layers, tcg
from . import typeset as ts
from .imaging import dilate, drop_small, hsv, luminance

W, H = 733, 1024
ASSET_VERSION = "1"
STAGES = (0, 1, 2)

# The regular GX prints of gxprint.SOURCES by stage (TCGdex's, gx.stage_of; the prints' tabs read the same).
SOURCES = {
    0: ["sm1-100", "sm1-35", "sm10-163", "sm10-57", "sm11-141", "sm11-25", "sm11-47", "sm11-78", "sm11-79",
        "sm115-31", "sm115-36", "sm115-6", "sm12-63", "sm12-95", "sm2-115", "sm2-18", "sm2-38", "sm2-47", "sm2-60",
        "sm3-21", "sm3-39", "sm3-63", "sm3-80", "sm3-88", "sm3.5-10", "sm3.5-39", "sm4-49", "sm4-57", "sm4-63",
        "sm4-70", "sm5-100", "sm5-101", "sm5-63", "sm5-90", "sm6-20", "sm6-73", "sm6-79", "sm6-82", "sm6-90",
        "sm6-95", "sm7-102", "sm7-109", "sm7-31", "sm7-56", "sm7.5-11", "sm7.5-48", "sm8-130", "sm8-149", "sm8-159",
        "sm8-17", "sm8-34", "sm8-52", "sm8-60", "sm8-86", "sm8-98", "sm9-106", "sm9-67", "sm9-96"],
    1: ["sm1-110", "sm1-15", "sm1-61", "sm1-80", "sm10-109", "sm10-12", "sm10-140", "sm10-149", "sm11-106",
        "sm11-132", "sm11-160", "sm115-14", "sm115-16", "sm115-20", "sm115-42", "sm12-129", "sm12-184", "sm12-35",
        "sm2-22", "sm2-57", "sm2-74", "sm2-92", "sm3-17", "sm3-25", "sm3-84", "sm3-99", "sm3.5-53", "sm4-18",
        "sm4-74", "sm4-90", "sm5-116", "sm5-13", "sm5-39", "sm6-56", "sm7-48", "sm7-66", "sm7-82", "sm7-85",
        "sm7-90", "sm7.5-41", "sm8-132", "sm8-44", "sm9-82"],
    2: ["sm1-12", "sm1-27", "sm1-42", "sm1-66", "sm1-89", "sm10-35", "sm11-152", "sm115-9", "sm12-110", "sm12-4",
        "sm2-100", "sm2-45", "sm2-85", "sm3-20", "sm3-64", "sm3-93", "sm4-34", "sm6-24", "sm7-14", "sm7-28",
        "sm7.5-18", "sm7.5-37", "sm7.5-44", "sm8-121", "sm8-22", "sm9-43", "sm9-97"],
}

REGION = (0, 20, 470, 190)               # x0, y0, x1, y1: the tab, octagon and strip, with the art round them
OCTAGON_BOX = (12, 60, 119, 180)         # the octagon (its bevel x 19 to 116; the strip joins it from x ~108)
STRIP_BOX = (119, 89, 452, 119)          # the strip (rows 93 to 115, its slanted end at x ~432)
AGREE = 12.0                             # spread (levels, robust) under which the prints show the same pixel
UNLIKE = 25.0                            # ... and how far from what the Basic prints show there a piece lies
EDGE = 1                                 # px each side of a piece's edge whose alpha is read from the spread
ART_SPREAD = 45.0                        # the art's spread through a piece's edge (Basic prints' round the pieces)
SAME_PORTRAIT = 8.0                      # levels (mean) under which two prints' octagons hold the same portrait
DISC_INSET = 7                           # px from the octagon's edge to its disc (bevel and inner line; the right
#                                          side lit, no dark line between bevel and disc)
LINE_ROWS = (98, 113)                    # the strip's inside (between its outlines, rows 97 and 113): its words
LINE_LIGHT = 150.0                       # ... a strip pixel lighter than this is its ground, not a letter
LETTER_GROW = 1                          # px round a print's letters (their soft edge) not taken for the ground
LINE_GROUND, LINE_SHOWN = 170.0, 3       # the strip's ground is lighter than this; prints that must show a pixel
LINE_FILL_SIGMAS = (1.0, 2.0, 4.0, 12.0, 40.0)   # px: what no print shows filled along the rows, narrow to wide
STRIPES_DIFF = 20.0                      # the strip's end: where the Stage 1 and Stage 2 pieces differ by this
STRIPES_PAD = 6                          # px the line keeps from the stripes
STRIPES_REACH = 70                       # px from the strip's end the stripes lie within
SHADOW_REACH, SHADOW_FLOOR, SHADOW_SPECK = 8, 0.94, 12   # px down and right; light left counted; px of a speck
ERASE_GROW = 3                           # px round a Stage card's pieces LaMa rebuilds when it is made Basic
ERASE_SCALE = 0.5                        # ... at this scale: full size, LaMa fills a hole this big with a grey smear
ERASE_VERSION = 1                        # erased canvases kept: bump when how they are made changes

# The "Evolves from" line: Segoe UI Semibold Italic as fitted on whole printed lines; without it Gill Sans Bold
# Italic (fitted on the words "Evolves from" alone: a little wider and heavier than the print).
LINE_FACES = (("seguisbi.ttf", dict(size=14.25, xscale=1.085, tracking=0.0, x=128.1, base=111.0)),)
LINE_FALLBACK = dict(face=ts.BOLD_ITALIC, size=14.5, xscale=1.108, tracking=0.0, x=127.5, base=110.75)
LINE_INK = np.array([10, 8, 8], np.float32)          # the letters' cores

# A portrait lifted from another Sun & Moon print: its octagon's ring must lie within RING_MATCH levels (mean) of the
# pieces', tried RING_SHIFT px either way.
RING_MATCH, RING_SHIFT, MAX_TRIES = 18.0, 2, 4
SM_ERA = ("sm",)                          # card ids of the Sun & Moon era (sm1 ... sm12, sm115, sma, smp)
# A figure set on the disc (no Sun & Moon card evolves from it): its longer side this share of the disc's, its
# middle this far below the disc's (the prints stand their figures a little low).
FIGURE_FILL, FIGURE_DROP = 0.82, 2.0
FIGURE_DIFF, FIGURE_SPECK = (10.0, 34.0), 6      # levels off the empty disc: none to all figure; px of a speck
# Gold prints: the print's own tab against the silver one, by luminance (TINT_BINS bins), recolours the pieces.
GOLD_SAT, TINT_BINS = 0.15, 32

_lock = threading.RLock()


def _locked(build):
    @functools.wraps(build)
    def run(*a, **k):
        with _lock:
            return build(*a, **k)
    return run


def _asset(name):
    return cache.path("assets", f"gxstage-v{ASSET_VERSION}", name)


# ================================================================ the pieces (built once from the prints)
def _crops(ids):
    x0, y0, x1, y1 = REGION
    return np.stack([tcg.scan(i)[y0:y1, x0:x1, :3].astype(np.float32) for i in ids])


def _spread(stack, centre):
    """Robust spread per pixel: 1.4826 x the median absolute deviation, averaged over R, G and B."""
    return 1.4826 * np.median(np.abs(stack - centre), 0).mean(-1)


def _full(region_img, fill=0):
    """A REGION-sized array set in a card-sized one."""
    x0, y0, x1, y1 = REGION
    out = np.full((H, W) + region_img.shape[2:], fill, region_img.dtype)
    out[y0:y1, x0:x1] = region_img
    return out


def _mode(stack, agree=AGREE):
    """The colour the most prints show at each pixel (the biggest group within `agree` of each other), row by row."""
    from . import gxprint
    out = np.zeros(stack.shape[1:], np.float32)
    valid = np.ones(stack.shape[:3], bool)
    for y in range(0, stack.shape[1], 8):
        out[y:y + 8] = gxprint._mode(stack[:, y:y + 8], valid[:, y:y + 8], agree)[0]
    return out


def _soft(mask, spread):
    """Alpha of a piece: 1 inside mask, its edge (EDGE px either way) as much as the spread there says it hides the
    art under it."""
    inside = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=EDGE) > 0
    band = dilate(mask, EDGE) & ~inside
    alpha = inside.astype(np.float32)
    alpha[band] = np.clip(1 - spread[band] / ART_SPREAD, 0, 1)
    return alpha


def _nearest_inside(rgb, inside):
    """rgb with every pixel outside `inside` given its nearest inside pixel's colour (a piece's edge colour)."""
    _, labels = cv2.distanceTransformWithLabels((~inside).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(inside)
    lut = np.zeros((labels.max() + 1, 3), np.float32)
    lut[labels[inside]] = rgb[ys, xs]
    return lut[labels]


def _hull(own, box):
    """REGION-sized bool: the convex hull of own's biggest piece inside box (x0, y0, x1, y1, card px)."""
    x0, y0, _, _ = REGION
    bx0, by0, bx1, by1 = box
    sub = drop_small(own[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0], 20)
    out = np.zeros(own.shape, np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8))
    if n < 2:
        return out > 0
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = np.argwhere(labels == big)[:, ::-1] + (bx0 - x0, by0 - y0)
    cv2.fillConvexPoly(out, cv2.convexHull(pts.astype(np.int32)), 1)
    return out > 0


def _shadow(stacks, shape, every):
    """REGION float: the octagon and strip's drop shadow on the art below and right of them (SHADOW_REACH px), as a
    share of light left: the Stage prints' median luminance over the Basic prints', over its own average round about
    (the two sets' art differs in brightness); what lies within SHADOW_FLOOR of 1 or in specks is noise."""
    lum = lambda st: np.median(luminance(st), 0)
    ratio = lum(np.concatenate([stacks[1], stacks[2]])) / np.maximum(lum(stacks[0]), 1)
    far = (~dilate(every, 10)).astype(np.float32)
    local = cv2.GaussianBlur(ratio * far, (0, 0), 12) / np.maximum(cv2.GaussianBlur(far, (0, 0), 12), 1e-3)
    zone = np.zeros_like(shape)
    for dx in range(SHADOW_REACH):
        for dy in range(SHADOW_REACH):
            zone |= np.roll(np.roll(shape, dy, 0), dx, 1)
    zone &= ~every
    out = np.where(zone, np.clip(ratio / np.maximum(local, 1e-3), 0, 1), 1).astype(np.float32)
    out[~drop_small(out < SHADOW_FLOOR, SHADOW_SPECK)] = 1
    return out


def _strip_ground(stack, line):
    """(REGION rgb, bool) the strip's ground where its words go: per pixel, the median of the prints whose own letters
    leave it bare (lighter than LINE_GROUND, LETTER_GROW px from any of their dark letter pixels), where LINE_SHOWN
    prints at least do; and where that is."""
    lum = luminance(stack)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * LETTER_GROW + 1, 2 * LETTER_GROW + 1))
    bare = np.stack([(lm > LINE_GROUND) & ~(cv2.dilate((lm <= LINE_LIGHT).astype(np.uint8), kernel) > 0)
                     for lm in lum]) & line
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # pixels no print leaves bare: NaN, not known
        ground = np.nanmedian(np.where(bare[..., None], stack, np.nan), axis=0)
    known = bare.sum(0) >= LINE_SHOWN
    return np.nan_to_num(ground).astype(np.float32), known


def _distinct(stack, rows, cols):
    """The prints of stack whose octagons (rows, cols) differ from every earlier one's (one print of each portrait)."""
    keep = []
    for k in range(len(stack)):
        a = stack[k, rows, cols]
        if all(np.abs(a - stack[j, rows, cols]).mean() > SAME_PORTRAIT for j in keep):
            keep.append(k)
    return stack[keep]


def _fill_rows(rgb, known, where):
    """rgb with the `where` pixels not known filled along their rows from the known ones round them (normalised
    convolution, narrow first: the strip's sheen comes through the gaps between letters)."""
    out = rgb.copy()
    for sx in LINE_FILL_SIGMAS:
        w = known.astype(np.float32)
        num = cv2.GaussianBlur(out * w[..., None], (0, 0), sigmaX=sx, sigmaY=0.4)
        den = cv2.GaussianBlur(w, (0, 0), sigmaX=sx, sigmaY=0.4)
        fill = where & ~known & (den > 0.02)
        out[fill] = (num / np.maximum(den, 1e-6)[..., None])[fill]
        known = known | fill
    return out


def _fill_columns(rgb, known, where):
    """rgb with the `where` pixels not known filled down each column from its known ones (the disc's stripes run down
    it), what a column lacks from its neighbours' (normalised convolution, wide)."""
    out = rgb.copy()
    w = known.astype(np.float32)
    for sx in (0.6, 2.0, 6.0):
        num = cv2.GaussianBlur(rgb * w[..., None], (0, 0), sigmaX=sx, sigmaY=12.0)
        den = cv2.GaussianBlur(w, (0, 0), sigmaX=sx, sigmaY=12.0)
        fill = where & ~known & (den > 0.05)
        out[fill] = (num / np.maximum(den, 1e-6)[..., None])[fill]
        known = known | fill
        w = known.astype(np.float32)
        rgb = out
    return out


@_locked
def _built():
    """{"pieces-0/1/2": RGBA, "tab", "octagon", "disc", "strip", "line", "stripes", "frame": bool, "shadow": float},
    lifted from SOURCES once and kept."""
    path = _asset("pieces.npz")
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    from . import gxprint
    x0, y0, x1, y1 = REGION
    stacks = {s: _crops(SOURCES[s]) for s in STAGES}
    med = {s: np.median(stacks[s], 0) for s in STAGES}
    spread = {s: _spread(stacks[s], med[s]) for s in STAGES}
    tab = gxprint.tab()[y0:y1, x0:x1]
    # the octagon and the strip (each convex): the hull of what the Stage prints agree on there and the Basic ones do
    # not show; per stage (the strip's stripes), the two together
    ox0, oy0, ox1, oy1 = OCTAGON_BOX
    oct_rows, oct_cols = slice(oy0 - y0, oy1 - y0), slice(ox0 - x0, ox1 - x0)
    octagon = np.zeros(tab.shape, bool)
    strip = np.zeros(tab.shape, bool)
    for s in (1, 2):
        own = (spread[s] < AGREE) & ((np.abs(med[s] - med[0]).max(-1) > UNLIKE) | (spread[0] > AGREE)) & ~tab
        octagon |= _hull(own, OCTAGON_BOX)
        strip |= _hull(own, STRIP_BOX)
    strip &= ~octagon
    shape = octagon | strip
    # the disc: what most Stage prints show round their portraits (one print of each portrait: the many Eevee would
    # outvote it), inside the octagon's dark inner line
    both = _distinct(np.concatenate([stacks[1], stacks[2]]), oct_rows, oct_cols)
    mode = med[1].copy()
    mode[oct_rows, oct_cols] = _mode(both[:, oct_rows, oct_cols])
    disc = cv2.erode(octagon.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * DISC_INSET + 1, 2 * DISC_INSET + 1))) > 0
    disc_known = disc & (_spread(both, mode) < 2 * AGREE)
    ground = _fill_columns(mode, disc_known, disc)
    # the strip's ground under its words: its rows filled along them from where it shows (light, the same on all)
    line = np.zeros_like(shape)
    line[LINE_ROWS[0] - y0:LINE_ROWS[1] - y0] = True
    line &= strip
    stripes = ((np.abs(med[1] - med[2]).max(-1) > STRIPES_DIFF) & (spread[1] < AGREE) & (spread[2] < AGREE)
               & strip)
    stripes[:, :int(np.flatnonzero(strip.any(0)).max()) - STRIPES_REACH] = False     # not the words' first letters
    stripes_x = int(np.flatnonzero(stripes.any(0)).min()) if stripes.any() else STRIP_BOX[2]
    line[:, stripes_x - 2:] = False
    out = {"tab": tab, "octagon": octagon, "disc": disc, "strip": strip, "line": line}
    strip_ground, known = _strip_ground(np.concatenate([stacks[1], stacks[2]]), line)
    for s in (1, 2):
        rgb = np.where(line[..., None], strip_ground, med[s])
        rgb = _fill_rows(rgb, line & known, line)          # under "Evolves from", which every print sets
        rgb = np.where(disc[..., None], ground, rgb)
        alpha = _soft(shape | tab, spread[s])
        rgb = np.where((alpha >= 0.999)[..., None], rgb, _nearest_inside(rgb, alpha >= 0.999))
        out[f"pieces-{s}"] = np.dstack([rgb, alpha * 255]).astype(np.float32)
    out["stripes"] = np.zeros_like(shape)
    out["stripes"][:, stripes_x - 2:] = strip[:, stripes_x - 2:]
    # Basic: its tab, and the card's own frame where a Stage card's octagon covers it (as the Basic prints agree)
    frame = (spread[0] < AGREE) & dilate(shape, ERASE_GROW + 1) & ~tab
    out["frame"] = frame
    out["shadow"] = _shadow(stacks, shape, shape | tab | frame)
    alpha0 = np.maximum(_soft(tab, spread[0]), frame.astype(np.float32))
    rgb0 = np.where((alpha0 >= 0.999)[..., None], med[0], _nearest_inside(med[0], alpha0 >= 0.999))
    out["pieces-0"] = np.dstack([rgb0, alpha0 * 255]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def shadow():
    """Card-sized float32: the share of light the octagon and strip's drop shadow leaves the art (1: none)."""
    return _full(_built()["shadow"].astype(np.float32), 1.0)


def part(name):
    """A card-sized bool mask of one of the pieces: "tab", "octagon", "disc" (the portrait's), "strip", "line" (where
    the "Evolves from" words go), "stripes" (the strip's end), "frame" (the card's own frame by the octagon)."""
    return _full(_built()[name].astype(bool), False)


def pieces(stage):
    """The pieces of a stage (0: the BASIC tab and the frame by it; 1, 2: tab, octagon with its empty disc, strip
    without words): card-sized RGBA float32."""
    return _full(_built()[f"pieces-{stage}"], 0.0)


def strip_right():
    """x the "Evolves from" line ends left of: STRIPES_PAD short of the strip's stripes."""
    line = part("line")
    return float(np.flatnonzero(line.any(0)).max() + 1 - STRIPES_PAD)


# ================================================================ card data
def _same_name(a, b):
    norm = lambda s: " ".join(str(s or "").replace("’", "'").split()).casefold()
    return norm(a) == norm(b)


def changes(original, card):
    """What of the Stage pieces the edits change: a subset of ("tab", "pieces", "line", "portrait")."""
    s0, s1 = int(original.get("stage") or 0), int(card.get("stage") or 0)
    out = set()
    if s0 != s1:
        out.add("tab")
    if bool(s0) != bool(s1):
        out.add("pieces")
    if s1:
        if not s0 or not _same_name(original.get("evolves_from"), card.get("evolves_from")):
            out |= {"line", "portrait"}
        if (card.get("portrait") or "") != (original.get("portrait") or ""):
            out.add("portrait")
    return out


def taken_off(original, card):
    """HxW bool: what LaMa rebuilds when a Stage card is made Basic (its octagon and strip, ERASE_GROW px round
    them, not the card's frame the BASIC pieces set back); nothing otherwise."""
    if not (int(original.get("stage") or 0) and not int(card.get("stage") or 0)):
        return np.zeros((H, W), bool)
    shape = part("octagon") | part("strip")
    return (dilate(shape, ERASE_GROW) | dilate(shadow() < 1, 1)) & ~part("frame") & ~part("tab")


def erase(card_id, canvas, original, card):
    """canvas with what taken_off takes off rebuilt by LaMa at ERASE_SCALE (its fill brought back up), kept by the
    canvas and the mask; canvas itself when nothing is taken off."""
    import hashlib
    from . import inpaint
    from .imaging import load_rgba, save_rgba
    off = taken_off(original, card)
    if not off.any():
        return canvas
    key = hashlib.sha256(np.ascontiguousarray(canvas, np.float32).tobytes() + off.tobytes()).hexdigest()[:12]
    out = cache.path("art", f"gxstage-v{ERASE_VERSION}-{card_id}-{key}.png")
    if out.exists():
        return load_rgba(out)
    h, w = off.shape
    size = (round(w * ERASE_SCALE), round(h * ERASE_SCALE))
    small = cv2.resize(canvas, size, interpolation=cv2.INTER_AREA)
    hole = dilate(cv2.resize(off.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0, 1)
    fill = cv2.resize(inpaint.inpaint(small, hole), (w, h), interpolation=cv2.INTER_CUBIC)
    res = canvas.copy()
    res[off, :3] = np.clip(fill[off, :3], 0, 255)
    save_rgba(res, out)
    return res


# ================================================================ gold prints
def tint(scan, stage):
    """A function recolouring silver pieces as the print's own (a gold print: its tab against the silver tab of its
    stage, by luminance), or None for a silver print."""
    tab = cv2.erode(part("tab").astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    rgb = scan[..., :3].astype(np.float32)
    _, sat, _ = hsv(rgb)
    if np.median(sat[tab]) <= GOLD_SAT:
        return None
    silver = pieces(stage)[..., :3]
    lum = luminance(silver)[tab]
    bins = np.clip((lum / 256 * TINT_BINS).astype(int), 0, TINT_BINS - 1)
    centres, colours = [], []
    for b in range(TINT_BINS):
        sel = bins == b
        if sel.sum() >= 3:
            centres.append(float(np.median(lum[sel])))
            colours.append(np.median(rgb[tab][sel], 0))
    if len(centres) < 2:
        return None
    centres, colours = np.array(centres), np.array(colours)

    def recolour(img):
        lum_img = luminance(img)
        return np.stack([np.interp(lum_img, centres, colours[:, c]) for c in range(3)], -1).astype(np.float32)
    return recolour


# ================================================================ the "Evolves from" line
@functools.lru_cache(maxsize=1)
def line_style():
    """dict(face, size, xscale, tracking, x, base) of the "Evolves from" line: the first of LINE_FACES to be had."""
    from . import stage
    for name, fit in LINE_FACES:
        path = stage._font_file(name)
        if path:
            return dict(face=path, **fit)
    warnings.warn(f"{LINE_FACES[0][0]} (Segoe UI Semibold Italic) not found: the \"Evolves from\" line is set in "
                  f"Gill Sans Bold Italic, a little wider than the print; copy the font into the fonts folder to fix")
    return LINE_FALLBACK


def line_cover(name):
    """HxW coverage of "Evolves from <name>", squeezed to end left of strip_right()."""
    style = line_style()
    text = f"Evolves from {name}"
    width = ts.text_width(text, style["face"], style["size"], style["xscale"], style["tracking"])
    xscale = style["xscale"] * min(1.0, (strip_right() - style["x"]) / max(width, 1e-6))
    return ts.coverage([dict(text=text, face=style["face"], size=style["size"], x=style["x"], base=style["base"],
                             xscale=xscale, tracking=style["tracking"])])


# ================================================================ the portrait
def _disc_box():
    ys, xs = np.nonzero(part("disc"))
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def octagon_of(card_id):
    """(rgb HxW, where it holds the disc) of a Sun & Moon print's octagon (its portrait on its disc), when the print
    has one where the pieces have theirs (its ring within RING_MATCH, RING_SHIFT px either way); else None."""
    scan = tcg.scan(card_id)
    if scan.shape[:2] != (H, W):
        return None
    rgb = scan[..., :3].astype(np.float32)
    ring = part("octagon") & ~dilate(part("disc"), 1)
    ref = pieces(1)[..., :3]
    ys, xs = np.nonzero(ring)
    best = None
    for dy in range(-RING_SHIFT, RING_SHIFT + 1):
        for dx in range(-RING_SHIFT, RING_SHIFT + 1):
            err = float(np.abs(rgb[ys + dy, xs + dx] - ref[ys, xs]).mean())
            if best is None or err < best[0]:
                best = (err, dx, dy)
    err, dx, dy = best
    if err > RING_MATCH:
        return None
    out = np.roll(np.roll(rgb, -dy, 0), -dx, 1)
    return out, part("disc")


def _sm_sources(name):
    """Card ids of Sun & Moon prints evolving from name, best first: main sets before promos and the subsets, regular
    before secret rares."""
    hits = [b for b in tcg.search("evolveFrom", name) if b.get("id", "").startswith(SM_ERA)]

    def key(b):
        set_id, _, local = b["id"].rpartition("-")
        promo = set_id in ("smp", "sma")
        digits = re.sub(r"\D", "", local)
        return (promo, not digits, int(digits) if digits else 0)
    return [b["id"] for b in sorted(hits, key=key)]


def _figure_on_disc(rgb, alpha):
    """A figure (rgb, alpha: any size) set on the empty disc as the prints set theirs: (rgb HxW, where it goes)."""
    x0, y0, x1, y1 = _disc_box()
    ys, xs = np.nonzero(alpha > 0.05)
    if not len(ys):
        return None
    fig_rgb = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    fig_a = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    k = FIGURE_FILL * min(x1 - x0, y1 - y0) / max(fig_a.shape)
    size = (max(1, round(fig_a.shape[1] * k)), max(1, round(fig_a.shape[0] * k)))
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    premul = cv2.resize(fig_rgb * fig_a[..., None], size, interpolation=interp)
    a = np.clip(cv2.resize(fig_a, size, interpolation=interp), 0, 1)
    fig = premul / np.maximum(a, 1e-4)[..., None]
    canvas = pieces(1)[..., :3].copy()
    a_full = np.zeros((H, W), np.float32)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + FIGURE_DROP
    fx, fy = round(cx - size[0] / 2), round(cy - size[1] / 2)
    canvas[fy:fy + size[1], fx:fx + size[0]] = fig
    a_full[fy:fy + size[1], fx:fx + size[0]] = a
    a_full *= part("disc")
    disc = pieces(1)[..., :3]
    out = disc * (1 - a_full[..., None]) + canvas * a_full[..., None]
    return out, part("disc")


def _figure_of(name):
    """(rgb, alpha) of the Pokemon's figure: its Pokemon HOME render, else its official artwork (PokeAPI); None."""
    from . import stage
    for source in (stage.home_sprite, stage.pokeapi_sprite):
        try:
            pic = source(name)
        except cache.DownloadError as e:
            warnings.warn(f"portrait of {name}: PokeAPI not reachable ({e})")
            return None
        if pic is not None:
            return pic
    return None


def portrait(card):
    """(rgb HxW, where it goes) of the card's portrait: the named card's (an SM-era octagon whole, else
    stage.from_card's picture on the disc), else a Sun & Moon print's evolving from the Pokemon, else its figure on the
    disc, else whatever stage.find gives on the disc; None (with a warning) when nothing is found."""
    from . import stage
    named = (card.get("portrait") or "").strip()
    if named:
        got = octagon_of(named) if named.startswith(SM_ERA) else None
        return got or _figure_on_disc(*stage.from_card(named))
    name = card.get("evolves_from") or ""
    try:
        for card_id in _sm_sources(name)[:MAX_TRIES]:
            try:
                got = octagon_of(card_id)
            except (cache.DownloadError, ValueError):
                continue
            if got is not None:
                return got
    except cache.DownloadError as e:
        warnings.warn(f"portrait of {name}: TCGdex not reachable ({e})")
    pic = _figure_of(name)
    if pic is None:
        pic = stage.find(name)
    if pic is None:
        return None
    return _figure_on_disc(*pic)


def figure_alpha(rgb):
    """HxW float: where a portrait (rgb HxW, on the silver disc) is its figure, not the disc: how far it lies from the
    empty disc (FIGURE_DIFF levels: none to all), specks dropped. For a gold print, whose disc is gold under the
    figure's own colours."""
    ground = pieces(1)[..., :3]
    d = np.abs(rgb - ground).max(-1) * part("disc")
    lo, hi = FIGURE_DIFF
    a = np.clip((d - lo) / (hi - lo), 0, 1).astype(np.float32)
    a[~drop_small(a > 0.5, FIGURE_SPECK) & (a > 0)] *= 0
    return a


# ================================================================ the holofoil (foil.build_gx)
# A GX print's own plate and etch set its pieces the same way on every print of a foil (measured on 8 prints of each
# foil and stage: within a level or two but for the portraits and names): SunLava (regular) leaves them dark, their
# outlines and the tab's letters lit; SunPillar (full art) and Rainbow (rainbow, Shiny Vault) light them, outlines grey,
# the figure cut out; their etches black out the octagon and hatch the strip their own way. So where the pieces are set
# again, the foil is the one its prints give them (foil_pieces: the median of FOIL_REFS, the disc as lit as they light
# it round their figures), the new figure cut out.
FOIL_REFS = {
    "HoloFoil_SunLava_J": {0: ["sm12-63", "sm12-95", "sm115-6", "sm115-31", "sm115-36", "sm11-25"],
                           1: ["sm12-35", "sm12-129", "sm12-184", "sm115-14", "sm115-16", "sm115-20"],
                           2: ["sm12-4", "sm12-110", "sm115-9", "sm11-152", "sm10-35", "sm9-43"]},
    "HoloFoil_SunPillar_Amplify_J": {0: ["sm12-217", "sm11-216", "sm11-219", "sm11-223", "sm11-227", "sm10-195"],
                                     1: ["sm12-213", "sm12-219", "sm12-227", "sm11-224", "sm11-230", "sm10-193"],
                                     2: ["sm12-211", "sm12-218", "sm11-229", "sm9-163", "sm9-167", "sm8-196"]},
    "HoloFoil_Rainbow_Amplify_J": {0: ["sm12-255", "sm11-238", "sm11-240", "sm11-243", "sm11-246", "sm10-219"],
                                   1: ["sm12-252", "sm12-257", "sm12-262", "sm11-244", "sm11-249", "sm10-216"],
                                   2: ["sm12-250", "sm12-256", "sm11-248", "sm10-218", "sm9-185", "sm9-188"]},
}
DISC_LIT = 90                            # percentile of the refs' plates on the disc: lit round their figures


def _etch_card(record):
    """A print's etch in card space (H x W, its texture brought to TEX px), or None."""
    from . import foil
    if not record.get("_e"):
        return None
    e = foil._planes(foil.texture(record, record.get("_e")))[..., 0].astype(np.float32)
    if e.shape[0] != foil.TEX:
        e = cv2.resize(e, (foil.TEX, foil.TEX), interpolation=cv2.INTER_LINEAR)
    return e[:, tcg.BLEED_X:tcg.BLEED_X + W]


@_locked
def foil_pieces(material, kind):
    """{stage: card-sized float32} of the plate ("plate") or etch ("etch", card space) the prints of this foil
    (FOIL_REFS) give the pieces; {} for a foil not measured (or, for "etch", without one)."""
    from . import foil
    refs = FOIL_REFS.get(material)
    if not refs:
        return {}
    path = _asset(f"foil-{kind}-{material}.npz")
    if not path.exists():
        x0, y0, x1, y1 = REGION
        disc = part("disc")[y0:y1, x0:x1]
        out = {}
        for stage, ids in refs.items():
            got = []
            for card_id in ids:
                record = foil.printings(card_id)["base"]
                img = foil.plate(record) if kind == "plate" else _etch_card(record)
                if img is not None:
                    got.append(img[y0:y1, x0:x1])
            if not got:
                continue
            got = np.stack(got)
            pattern = np.median(got, 0)
            pattern[disc] = np.percentile(got[:, disc], DISC_LIT, axis=0)
            out[str(stage)] = pattern.astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
    with np.load(path) as z:
        return {int(k): _full(z[k], 0.0) for k in z.files}


# ================================================================ setting them
def _paste(canvas, rgb, alpha, kind):
    canvas[..., :3] = canvas[..., :3] * (1 - alpha[..., None]) + rgb * alpha[..., None]
    with layers.kind(kind):
        layers.record(alpha.astype(np.float32))


def draw(canvas, scan, original, card):
    """Set the card's Stage on canvas (the print, what taken_off took off rebuilt): the tab, the octagon and strip, the
    "Evolves from" line and portrait, each only where the edits change it (changes)."""
    what = changes(original, card)
    if not what:
        return canvas
    s1 = int(card.get("stage") or 0)
    recolour = tint(scan, int(original.get("stage") or 0))     # the print's own tab against the silver one
    look = (lambda img: recolour(img)) if recolour else (lambda img: img)
    sprite = pieces(s1)
    rgb, alpha = look(sprite[..., :3]), sprite[..., 3] / 255
    if not s1:                                # made Basic: the BASIC tab and the frame by it
        _paste(canvas, rgb, alpha, "gx_stage")
        return canvas
    where = np.zeros((H, W), np.float32)
    if "pieces" in what:                      # made a Stage card: the pieces whole, their shadow on the art
        canvas[..., :3] *= shadow()[..., None]
        where = alpha
    else:
        if "tab" in what:                     # Stage 1 <-> Stage 2: the tab and the strip's end
            where = np.maximum(where, alpha * (part("tab") | part("stripes")))
        if "line" in what:
            where = np.maximum(where, alpha * part("line"))
        if "portrait" in what:
            where = np.maximum(where, alpha * part("disc"))
    _paste(canvas, rgb, where, "gx_stage")
    if "line" in what:
        cover = line_cover(card.get("evolves_from") or "")
        with layers.kind("evolves"):              # black on gold prints too
            ts.stamp(canvas, cover, LINE_INK)
    if "portrait" in what:
        got = portrait(card)
        if got is None:
            warnings.warn(f"no portrait of {card.get('evolves_from')!r} found: the octagon is left empty; name a card "
                          f"in 'Portrait from card'")
        else:
            pic, disc = got
            a = cv2.GaussianBlur(disc.astype(np.float32), (0, 0), 0.5) * disc    # its edge soft, inside the line
            figure = figure_alpha(pic) * a
            if recolour:                          # a gold print: its own gold disc under the figure's colours
                a = figure
            _paste(canvas, pic, a, "portrait")
            with layers.kind("figure"):            # what the plate cuts out (foil_pieces)
                layers.record(figure)
    return canvas
