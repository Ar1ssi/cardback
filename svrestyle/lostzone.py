"""The Lost Zone ribbons: the blue, pink and purple ribbons Lost Origin's Lost Zone cards (and two of Crown Zenith's)
print round their art window, laid round the art of any card that asks for them ("lost_zone": True, edit.py).

Seventeen prints carry them (CARRIES): eleven Pokemon and six Trainers. The ribbons run down the frame either side of
the art window and along it below, behind the window: its rim, and on a Pokemon the Pokedex strip, hide them where they
pass under. Every print sets the same ribbons in the same place (the Trainers the Pokemon's moved TRAINER_DROP px
down), only the frame behind them is the card's type's.

ribbon()   the ribbons as the Pokemon prints set them (SOURCE): their colour and how much of the frame they cover,
           read off the eleven Pokemon prints against each type's plain frame (the median of POOL's regular prints of
           the same sets: triangulation matting, the one ribbon over seven types' frames). A pixel the frame prints
           the same on every type (rim, strip, border) says nothing of the ribbon and has none. Cached as an asset.
laid(...)  the ribbons moved onto another frame (FRAMES): its art window takes the place of SOURCE's (the frame
           beside it and the band below keep their size: the ribbons are not stretched across a window of the same
           width), clipped to its frame's body and kept off its window and what its frame sets over them.
lay        sets them on a card being composed, over its frame and under everything set after it (the restyles: the
           Mega Evolution regular frame, the Scarlet & Violet Trainer frame).
on_print   sets them on a Scarlet & Violet / Mega Evolution regular print kept as printed: under what the print sets
           over its frame (words, icons, Stage pieces), read as what stands out from its type's blank frame.

A card made from a Lost Zone print keeps its ribbons by default (carries); any other card the editor offers them to
(offered) starts without.
"""
import functools

import cv2
import numpy as np

from . import cache, tcg
from .imaging import load_rgba, save_rgba

W, H = 733, 1024
VERSION = "1"            # bump when what ribbon() reads changes: the asset is made again

# The prints that carry the ribbons. The Pokemon are the matte's sources; the Trainers set the same ribbons
# TRAINER_DROP px lower (their art window starts lower).
POKEMON = ("swsh11-013", "swsh11-022", "swsh11-050", "swsh11-070", "swsh11-073", "swsh11-079", "swsh11-107",
           "swsh11-111", "swsh11-141", "swsh11-148", "swsh12.5-076")
TRAINERS = ("swsh11-155", "swsh11-157", "swsh11-161", "swsh11-162", "swsh11-163", "swsh12.5-135")
CARRIES = frozenset(POKEMON + TRAINERS)
# Each type's plain frame, as the Lost Zone Pokemon print it: Basic regular cards of the same sets (no Stage portrait
# over the frame's corner); a pixel's median over them is the frame, their words falling in different places.
POOL = {
    "Grass": ("swsh11-001", "swsh11-004", "swsh11-006", "swsh11-011", "swsh11-014", "swsh11-016", "swsh11-018",
              "swsh12-001", "swsh12-003"),
    "Fire": ("swsh11-021", "swsh11-023", "swsh11-024", "swsh11-028", "swsh12-017", "swsh12-019", "swsh12-021",
             "swsh12-023", "swsh12-025"),
    "Water": ("swsh11-030", "swsh11-033", "swsh11-035", "swsh11-038", "swsh11-039", "swsh11-040", "swsh11-042",
              "swsh11-044", "swsh11-046"),
    "Psychic": ("swsh11-062", "swsh11-064", "swsh11-067", "swsh11-068", "swsh11-071", "swsh11-072", "swsh11-074",
                "swsh11-075", "swsh11-077"),
    "Fighting": ("swsh11-083", "swsh11-086", "swsh11-089", "swsh11-094", "swsh11-095", "swsh11-097", "swsh11-099",
                 "swsh11-101", "swsh11-103"),
    "Colorless": ("swsh11-138", "swsh11-140", "swsh11-143", "swsh11-144", "swsh11-149", "swsh11-150", "swsh12-137",
                  "swsh12-141", "swsh12-142"),
    "Darkness": ("swsh11-112", "swsh11-114", "swsh11-116", "swsh11-117", "swsh11-120", "swsh11-121", "swsh11-122",
                 "swsh12-103", "swsh12-106"),
}
# What a source print sets over the ribbons, left out of the matte there: a Stage card's portrait (x0, y0, x1, y1) and
# an Ability's badge and first lines, which start this far down (the band's lower part).
PORTRAIT = (0, 0, 125, 170)
ABILITY_FROM = 525
ROWS = (94, 584)          # y0, y1: the ribbons lie within these rows on the source prints (cost icons below)
RESIDUAL = 0.06           # a print a pixel does not fit this well (0..1) sets something else there: left out
MIN_FIT = 4               # prints that must fit a pixel for the rest to be left out
SPREAD = (0.01, 0.04)     # per-print variance of the types' frames at a pixel: below the first, the frame is the same
                          # on every type (nothing to read), ramping to full trust at the second
FLOOR = 0.04              # coverage below this is the matte's noise
GAP_ROWS = (470, 530)     # rows where the frame's own (the strip's ends and edge) is a gap in the ribbons, filled
FILL_RADIUS = 6           # px round a gap pixel the fill reads


class Frame(tuple):
    """Where the ribbons go on a frame: body (x0, x1), the frame between its borders; anchor (x0, y0, x1, y1), what
    SOURCE's art window maps onto; hide (x0, y0, x1, y1), the art window, where the ribbons pass under; feather, px
    outside hide over which they fade in (a frame whose art runs to its border has no rim for them to pass under)."""
    def __new__(cls, body, anchor, hide, feather=0):
        return super().__new__(cls, (body, anchor, hide, feather))

    body = property(lambda self: self[0])
    anchor = property(lambda self: self[1])
    hide = property(lambda self: self[2])
    feather = property(lambda self: self[3])


# The Lost Zone Pokemon prints: the art window's outer rim with the Pokedex strip under it (anchor); the ribbons show
# from the strip's lower edge (hide: the rows of that edge are filled, _matte).
SOURCE = Frame(body=(30, 702), anchor=(52, 94, 682, 517), hide=(52, 94, 682, 511))
TRAINER_DROP = 22
FRAMES = {
    # the Mega Evolution regular frame (meframe.template; Scarlet & Violet regular prints share it): what it sets over
    # the ribbons (rim, strip, border) is found by type (_regular_keep)
    "regular": Frame(body=(28, 703), anchor=(52, 95, 682, 518), hide=(52, 95, 682, 518)),
    # the Scarlet & Violet Trainer frame (trainerframe.template), the Sword & Shield Trainers' window: the ribbons as
    # Lost Origin's Trainers set them
    "trainer": Frame(body=(29, 703), anchor=(51, 94 + TRAINER_DROP, 682, 517 + TRAINER_DROP),
                     hide=(51, 138, 682, 536)),
    # the Scarlet & Violet ex frame (frame.common_frame, the ex restyle): the art runs to the border, under the name
    # bar's under-bar and down to the window bar (rows 490-516), which the composer sets over the ribbons; beside the
    # art they lie over it as wide as on the source and fade in towards its middle
    "ex": Frame(body=(28, 704), anchor=(50, 103, 684, 516), hide=(50, 103, 684, 510), feather=8),
}
KEEP_SPREAD = (8.0, 20.0)  # spread across the types' regular frames (0..255): below the first, the frame's own


# ---------------------------------------------------------------- which cards
def carries(card_id):
    """Whether the card's print sets the ribbons (a card made from it keeps them unless edited off)."""
    return card_id in CARRIES


def keeps(card):
    return bool(card.get("lost_zone"))


# ---------------------------------------------------------------- the ribbons, read off the prints
def _prints(ids):
    return np.stack([tcg.printed(i)[ROWS[0]:ROWS[1], :, :3] / 255 for i in ids]).astype(np.float32)


def _fit(D, B, w):
    """Least squares over the prints weighted w (N x h x w) of D = C - B = G - a B. -> (G, a, residual per print (the
    channel furthest), the weighted spread of the frames)."""
    n = w.sum(0)[..., None] + 1e-6
    mD, mB = (w[..., None] * D).sum(0) / n, (w[..., None] * B).sum(0) / n
    Bt = B - mB
    num = (w[..., None] * (D - mD) * Bt).sum((0, 3))
    den = (w[..., None] * Bt * Bt).sum((0, 3))
    a = np.clip(-num / (den + 1e-6), 0, 1)
    G = mD + a[..., None] * mB
    return G, a, np.abs(D - G + a[..., None] * B).max(-1), den


def _solve(C, B, use):
    """Per pixel, the colour G (premultiplied) and coverage a with C = G + (1 - a) B over the prints that fit: from
    the fit leaving out the one print the others agree best without (a word one print sets there), then those
    within RESIDUAL of the fit (use: the prints that may count). -> (G, a, spread: the types' frames' per-print
    variance there)."""
    D = C - B
    best = None
    for k in range(len(C)):
        w = use.copy()
        w[k] = False
        G, a, r, _ = _fit(D, B, w.astype(np.float32))
        err = (r * w).sum(0) / (w.sum(0) + 1e-6)
        if best is None:
            best = [err, G, a]
        else:
            better = err < best[0]
            best[0] = np.where(better, err, best[0])
            best[1] = np.where(better[..., None], G, best[1])
            best[2] = np.where(better, a, best[2])
    G, a = best[1], best[2]
    r = np.abs(D - G + a[..., None] * B).max(-1)
    for _ in range(3):
        fit = use & (r < RESIDUAL)
        w = np.where(fit.sum(0) >= MIN_FIT, fit, use).astype(np.float32)
        G, a, r, den = _fit(D, B, w)
    return G, a, den / (w.sum(0) + 1e-6)


def _matte():
    """-> (colour HxWx3 0..1, coverage HxW 0..1) in SOURCE's coordinates."""
    cards = [tcg.card(i) for i in POKEMON]
    types = [c["types"][0] for c in cards]
    frames = {t: np.median(_prints(POOL[t]), 0) for t in set(types)}
    C = _prints(POKEMON)
    B = np.stack([frames[t] for t in types])
    use = np.ones(C.shape[:3], bool)
    x0, y0, x1, y1 = PORTRAIT
    for i, c in enumerate(cards):
        if c.get("stage") != "Basic":
            use[i, max(0, y0 - ROWS[0]):max(0, y1 - ROWS[0]), x0:x1] = False
        if c.get("abilities"):
            use[i, ABILITY_FROM - ROWS[0]:] = False
    G, a, spread = _solve(C, B, use)
    colour = np.clip(G / np.maximum(a, 1e-3)[..., None], 0, 1)
    trust = np.clip((spread - SPREAD[0]) / (SPREAD[1] - SPREAD[0]), 0, 1)
    a = a * trust
    a[a < FLOOR] = 0
    full_c, full_a = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    full_c[ROWS[0]:ROWS[1]], full_a[ROWS[0]:ROWS[1]] = colour, a
    # what the frame sets over the ribbons beside and under the window (the Pokedex strip's ends and lower edge): the
    # ribbons go on under it, as they show on a frame without the strip (the Trainers')
    gap = np.zeros((H, W), bool)
    gap[ROWS[0]:ROWS[1]] = trust < 0.5
    bx0, bx1 = SOURCE.body
    hx0, hy0, hx1, hy1 = SOURCE.hide
    gap[:, :bx0] = gap[:, bx1:] = False
    gap[hy0:hy1, hx0:hx1] = False
    gap[:GAP_ROWS[0]] = gap[GAP_ROWS[1]:] = False
    full_c, full_a = _fill(full_c, full_a, gap)
    full_a[:, :bx0] = full_a[:, bx1:] = 0
    full_a[hy0:hy1, hx0:hx1] = 0
    return full_c, full_a


def _fill(colour, a, gap):
    """colour (0..1) and coverage rebuilt where gap from round it (cv2's Telea inpainting, premultiplied)."""
    m = gap.astype(np.uint8)
    pre = cv2.inpaint(np.clip(colour * a[..., None] * 255, 0, 255).astype(np.uint8), m, FILL_RADIUS, cv2.INPAINT_TELEA)
    cov = cv2.inpaint(np.clip(a * 255, 0, 255).astype(np.uint8), m, FILL_RADIUS, cv2.INPAINT_TELEA)
    a = np.where(gap, cov / 255, a).astype(np.float32)
    filled = np.clip(pre / 255 / np.maximum(a, 1e-3)[..., None], 0, 1)
    return np.where(gap[..., None], filled, colour).astype(np.float32), a


@functools.lru_cache(maxsize=1)
def ribbon():
    """-> (premultiplied colour HxWx3 float32 0..255, coverage HxW float32 0..1): the ribbons in SOURCE's place."""
    out = cache.path("assets", f"lostzone-v{VERSION}.png")
    if not out.exists():
        colour, a = _matte()
        save_rgba(np.dstack([colour * 255, a[..., None] * 255]), out)
    rgba = load_rgba(out)
    a = rgba[..., 3] / 255
    return rgba[..., :3] * a[..., None], a


# ---------------------------------------------------------------- onto another frame
def _axis(n, src, dst):
    """Each target pixel's source coordinate along one axis: the knots dst map onto src, linearly between them and
    unscaled beyond."""
    t = np.arange(n, dtype=np.float32)
    out = np.interp(t, dst, src).astype(np.float32)
    out[t < dst[0]] = src[0] + (t[t < dst[0]] - dst[0])
    out[t > dst[-1]] = src[-1] + (t[t > dst[-1]] - dst[-1])
    return out


def moved(frame):
    """-> (premultiplied colour, coverage) of the ribbons moved onto frame: SOURCE's art window onto its anchor, the
    frame beside it and the band below it at their own size; clipped to its body, off its window."""
    colour, a = ribbon()
    (sx0, sx1), (ax0, ay0, ax1, ay1) = SOURCE.body, SOURCE.anchor
    (bx0, bx1), (tx0, ty0, tx1, ty1) = frame.body, frame.anchor
    mx = _axis(W, (sx0, ax0, ax1, sx1), (bx0, tx0, tx1, bx1))
    my = _axis(H, (ay0, ay1), (ty0, ty1))
    map_x, map_y = np.broadcast_to(mx, (H, W)).copy(), np.broadcast_to(my[:, None], (H, W)).copy()
    rgba = np.dstack([colour, a[..., None]]).astype(np.float32)
    out = cv2.remap(rgba, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    colour, a = out[..., :3], out[..., 3].copy()
    hx0, hy0, hx1, hy1 = frame.hide
    if frame.feather:                   # fading in over feather px out from the window, none inside it
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        out_x = np.maximum(hx0 - xx, xx - (hx1 - 1))
        out_y = np.maximum(hy0 - yy, yy - (hy1 - 1))
        clip = np.clip(np.maximum(out_x, out_y) / frame.feather, 0, 1).astype(np.float32)
    else:
        clip = np.ones((H, W), np.float32)
        clip[hy0:hy1, hx0:hx1] = 0
    clip[:, :bx0] = clip[:, bx1:] = 0
    return colour * clip[..., None], a * clip


@functools.lru_cache(maxsize=1)
def _regular_keep():
    """HxW 0..1: where the Mega Evolution regular frame shows its type (its body) rather than what it sets the same
    on every type (border, art window rim, Pokedex strip, rules), the ribbons passing under those."""
    from . import meframe
    frames = np.stack([meframe.template(t)[..., :3] for t in meframe.POOL])
    spread = frames.std(0).max(-1)
    return np.clip((spread - KEEP_SPREAD[0]) / (KEEP_SPREAD[1] - KEEP_SPREAD[0]), 0, 1).astype(np.float32)


@functools.lru_cache(maxsize=None)
def laid(family):
    """(premultiplied colour, coverage) of the ribbons on a frame of FRAMES, kept off what that frame sets over them."""
    colour, a = moved(FRAMES[family])
    if family == "regular":
        keep = _regular_keep()
        colour, a = colour * keep[..., None], a * keep
    return colour, a


def lay(canvas, family):
    """Set the ribbons on canvas (RGBA float32 0..255, a card being composed on a FRAMES frame), in place: over what is
    on it, under what is set after."""
    colour, a = laid(family)
    canvas[..., :3] = canvas[..., :3] * (1 - a[..., None]) + colour
    return canvas


# ---------------------------------------------------------------- on a print kept as printed
PRINT_STANDOUT = (22.0, 48.0)   # how far (0..255, the channel furthest) a pixel stands out from the blank frame: from
                                # the first it is partly the print's own (words, icons), at the second wholly
PRINT_GROW = 1                  # px round what stands out that is its anti-aliasing
PRINT_SIDES = 0.6               # share of the ribbons' place beside the window that must be the blank frame's, or the
                                # print's frame is another (a textured or full-art print): no ribbons set
# Scarlet & Violet / Mega Evolution rarities printed in the regular frame (the full arts, Shiny rares and the 30th
# Celebration's Futuristic / RGB Rares are not)
REGULAR_RARITIES = ("Common", "Uncommon", "Rare", "Holo Rare", "Rare Holo", "Promo", "Pikachu Rare", "None")


def prints_regular(card_id, data, card):
    """Whether a Scarlet & Violet / Mega Evolution Pokemon (modern.read_card's card, data its TCGdex record) prints the
    regular frame the ribbons go round (on_print)."""
    from . import bwr, irex, japrint
    return (card.get("family") == "regular" and (data.get("rarity") or "None") in REGULAR_RARITIES
            and not bwr.carries(card_id) and not irex.carries(card_id, data) and not japrint.full_art(card_id))


def on_print(img, card_id, types):
    """A Scarlet & Violet / Mega Evolution regular print (RGBA float32 0..255) with the ribbons set under what it
    prints over its frame: what stands out from its type's blank frame (meframe.template, registered onto the print;
    a dual-type card's either type's) keeps over them. A print whose frame beside the window is not that frame (a
    textured Ancient / Future print, a promo in a frame of its own) is given none, with a warning. -> new RGBA."""
    import warnings
    from . import meframe, retype
    from .imaging import grow
    rgb = img[..., :3]
    standout, shift = None, (0, 0)
    for t in types:
        tpl = meframe.template(t)[..., :3]
        dx, dy = retype.offset(rgb, tpl)
        diff = np.abs(rgb - np.roll(tpl, (dy, dx), (0, 1))).max(-1)
        if standout is None:
            standout, shift = diff, (dy, dx)
        else:
            standout = np.minimum(standout, diff)
    colour, a = (np.roll(v, shift, (0, 1)) for v in laid("regular"))
    sides = a > 0.2
    wx0, _, wx1, _ = FRAMES["regular"].hide
    sides[:, wx0:wx1] = False
    if sides.any() and (standout[sides] < PRINT_STANDOUT[0]).mean() < PRINT_SIDES:
        warnings.warn(f"{card_id}: its frame round the art is not the regular frame; Lost Zone ribbons left off")
        return img
    own = np.clip((standout - PRINT_STANDOUT[0]) / (PRINT_STANDOUT[1] - PRINT_STANDOUT[0]), 0, 1).astype(np.float32)
    own = grow(own, PRINT_GROW)
    a = a * (1 - own)
    out = img.copy()
    out[..., :3] = rgb * (1 - a[..., None]) + colour * (1 - own)[..., None]
    return out
