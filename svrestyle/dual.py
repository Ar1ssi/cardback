"""Dual type: a Pokemon of two types, set in the current look the way XY set the last dual-type cards.

No Scarlet & Violet or Mega Evolution card is dual-type. XY's Steam Siege era printed them (Volcanion-EX, Fire and
Water: xy11-26, xyp-XY173): both type icons at the right of the name bar, the second a quarter hidden behind the
first, and the card's type colour split along a slant, the first type's left of it, the second's right (on XY's EX
frame only the text panel carries the colour: from x 434 at y 540 to x 251 at y 920 on xyp-XY173, 0.483 px left per px
down). The editor's second type (card["type2"], edit.py) sets a card that way on the new frames:

- Frame: every part the type colours (name bar, panel, glitter or band, weakness row, footer, a V's gradient) splits
  along XY's slant, the first type left of the line, the second right of it. The line runs through the first icon's
  centre, so the name and HP lie on the first type's side and the second icon on its own. Each side is the card as
  its type prints it, words included: Darkness prints them white, so where the line crosses words on a Darkness
  card, they change ink with the panel under them. The card is set once on each type (renders) and the two are put
  together along the line (blend; the holofoil's front, plates and etch too: blend_built).
- Icons: the pair takes the single icon's place right of the HP, which stays where it is printed (an ex card's HP
  sits 18 px from the bar's silver swoosh, and a Stage card's too: there is no room to move it). Each icon is a little
  smaller than an attack cost icon; the second sits 2.5 px inside the bar's right end, the first in front of it with a
  quarter of the second behind it, as on XY. The single icon is taken off first (LaMa, on the bar's end only: bare);
  on Ultra Rare and Special Illustration Rare prints, whose icon sits in a white ring, each icon of the pair gets
  that ring (draw_pair).
- Foil: plates and etches take the single icon off the same way and set the pair in its pattern, scaled: the disc
  the plate cuts out (and the dark ring round a full-art icon), the etch's rings (a Mega Hyper Rare's: each type's
  symbol in its ring): pair_plate, pair_etch.
The simulator takes both types (export.py: types); its attack engine applies Weakness and Resistance for either.
"""
import functools
import math

import cv2
import numpy as np

from . import inpaint, layers, tcg
from . import typeset as ts

W, H = 733, 1024
TEX = 1024                     # TCG Live's textures: the card from tcg.BLEED_X, 1024 rows (at their own size)

SLOPE = -0.483                 # px along x per px down: XY Volcanion EX's split (xyp-XY173)
PAIR_R = 17.5                  # each icon's radius, rim included (attack cost icons: 18.2-18.9, meframe.COST_ICONS)
STEP = 0.74 * 2 * PAIR_R       # centre to centre: XY's pair, 38.8 px at radius 26.2 (xyp-XY173)
PAIR_Y = 60.8                  # the single icon's centre height (meframe.ICON, megaretype.ICON_C)
BAR_END = 703.5                # x: the name bar's right end (every layout's: 703-704 down its height)
BACK_X = BAR_END - 2.5 - PAIR_R           # the second icon
FRONT_X = BACK_X - STEP                   # the first, 5 px clear of the HP (its figures end at x 635)
ICON_AT = (669.4, 60.8)        # the single icon's centre on the prints and the Mega Evolution frames
ICON_R = 26.3                  # its radius, rim included
ICON_OFF = 28.8                # px round its centre taken off: the icon and its anti-aliased rim
RING_OFF = 33.0                # ... with the white ring Ultra Rare and Special Illustration Rare prints set round it
RING_SHARE = 30.8 / ICON_R     # that ring's outer radius over the icon's (me01-161, me02-125, sv03.5-199: 30.5-31)
RING_BAND, RING_WHITE = (27.0, 30.0), 225   # px from the icon's centre the ring is read in; its darkest channel's
                                            # median past this, it is white (a Double Rare's bar: under 200)
# A plate or etch rings the icon when what lies just past its rim (RING_IN, px from its centre at radius ICON_R) is
# RING_APART levels off what lies round that (RING_OUT): Ultra Rare plates 17-39 against 229-250, a Mega Hyper Rare's
# 36-99 against 246-255; a Double Rare's bar the same on both (180-200).
RING_IN, RING_OUT, RING_APART = (27.0, 29.5), (32.5, 35.0), 40
WHITE = np.array([255, 255, 255], np.float32)
CROP = (560, 0, W, 140)        # x0, y0, x1, y1: LaMa takes the icon off this part of the card only


def types(card):
    """(first, second) of a dual-type card (card["type2"] set, edit.apply), else None."""
    second = card.get("type2")
    return (card["type"], second) if second and second != card.get("type") else None


def renders(card):
    """The dual-type card as each of its types prints it, [first, second]: its type that one, the pair under "dual"
    (the composers set the icons from it), no "type2" (each render is a card of one type)."""
    pair = types(card)
    base = {k: v for k, v in card.items() if k != "type2"}
    return [dict(base, type=t, dual=pair) for t in pair]


# ---------------------------------------------------------------- geometry
def _grid(shape, scale=1.0, x0=0.0):
    """Card coordinates (x, y) of each pixel's centre of an image of this shape whose column 0 is the card's x0,
    scale px per card px (a TCG Live texture: x0 -tcg.BLEED_X, scale its size / 1024). The last few are kept (a
    render asks for the card's and its textures' some thirty times): arrays to read, not to write to."""
    return _grid_of(tuple(int(n) for n in shape[:2]), float(scale), float(x0))


@functools.lru_cache(maxsize=4)
def _grid_of(shape, scale, x0):
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    x, y = (xx + 0.5) / scale - 0.5 + x0, (yy + 0.5) / scale - 0.5
    x.setflags(write=False)
    y.setflags(write=False)
    return x, y


def _dist(cx, cy, shape=(H, W), scale=1.0, x0=0.0):
    """Card px from (cx, cy) of each pixel of such an image."""
    x, y = _grid(shape, scale, x0)
    return np.hypot(x - cx, y - cy)


def _texture_frame(shape):
    """(scale, x0) of a texture in TCG Live's layout."""
    return shape[0] / TEX, -float(tcg.BLEED_X)


@functools.lru_cache(maxsize=8)
def _split(shape, scale, x0, ss=4):
    """The second type's share of each pixel of such an image (float32): right of the line through the first icon's
    centre at XY's slant, anti-aliased."""
    h, w = shape
    sub = np.arange(ss, dtype=np.float32)[:, None]
    x, y = _grid((h, w), scale, x0)
    xs = (x[0][None, :] + (sub - (ss - 1) / 2) / ss / scale)          # ss sub-columns x w
    ys = (y[:, 0][None, :] + (sub - (ss - 1) / 2) / ss / scale)       # ss sub-rows x h
    line = FRONT_X + SLOPE * (ys - PAIR_Y)                             # ss x h
    right = xs.T[None, None, :, :] > line.T[:, :, None, None]          # h x ss x w x ss
    return right.mean(axis=(1, 3)).astype(np.float32)


def split():
    """The second type's share of each card pixel (HxW)."""
    return _split((H, W), 1.0, 0.0)


def texture_split(shape):
    """The same for a texture in TCG Live's layout of this shape."""
    return _split(tuple(shape[:2]), *_texture_frame(shape))


def blend(first, second, share=None):
    """first left of the line, second right of it (images of one shape; share: the second's, default the card's
    split). uint8 images stay uint8."""
    share = split() if share is None else share
    a = share[..., None] if first.ndim == 3 else share
    out = first.astype(np.float32) * (1 - a) + second.astype(np.float32) * a
    if first.dtype == np.uint8:
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    return out.astype(first.dtype)


def _blend_texture(first, second):
    if first is None or second is None:
        return first if second is None else second
    if first.shape != second.shape:
        return first
    return blend(first, second, texture_split(first.shape))


def blend_built(first, second):
    """Two renders' holofoil (foil.build / build_modern's shape) put together along the line: the front, each
    printing's plate and its etch and cold foil. The shaders are the print's, the same on both."""
    if first is None or second is None:
        return first if second is None else second
    out = {"front": _blend_texture(first["front"], second["front"])}
    for key in ("base", "reverse"):
        a, b = first.get(key), second.get(key)
        if a is None or b is None:
            out[key] = a if b is None else b
            continue
        img = _blend_texture(a[1], b[1])
        if len(a) > 2:
            extra = {k: _blend_texture(a[2].get(k), b[2].get(k)) for k in a[2]}
            out[key] = (a[0], img, extra)
        else:
            out[key] = (a[0], img)
    return out


# ---------------------------------------------------------------- the icons
def white_ring(img, centre=ICON_AT):
    """Whether the print sets its name-bar icon in a white ring (Ultra Rare, Special Illustration Rare)."""
    d = _dist(*centre, img.shape[:2])
    band = (d >= RING_BAND[0]) & (d < RING_BAND[1])
    return bool(np.median(img[band][:, :3].min(axis=1)) >= RING_WHITE)


def bare(canvas, centre=ICON_AT, radius=ICON_OFF):
    """canvas (RGBA float32) with the name-bar icon round centre taken off (LaMa, on the bar's right end only)."""
    mask = _dist(*centre) < radius
    x0, y0, x1, y1 = CROP
    out = canvas.copy()
    out[y0:y1, x0:x1] = inpaint.inpaint(canvas[y0:y1, x0:x1], mask[y0:y1, x0:x1])
    return out


@functools.lru_cache(maxsize=12)
def _bare_template(type_name):
    from . import meframe
    return bare(meframe.template(type_name))


def bare_template(type_name):
    """The type's Mega Evolution regular frame (meframe.template) without its icon."""
    return _bare_template(type_name).copy()


def draw_pair(canvas, pair, ring=False):
    """The two type icons in the single icon's place: the second behind, the first in front (layers kind
    "type_icon"). ring: each in the white ring full-art prints set round their icon."""
    from . import compose
    first, second = pair
    with layers.kind("type_icon"):
        for t, x in ((second, BACK_X), (first, FRONT_X)):
            if ring:
                ts.stamp(canvas, np.clip(PAIR_R * RING_SHARE + 0.5 - _dist(x, PAIR_Y), 0, 1), WHITE)
            compose.energy(t, x, PAIR_Y, PAIR_R, canvas, kind="name")


def pair_cover(ring=False):
    """HxW coverage of the pair (with its rings)."""
    r = PAIR_R * (RING_SHARE if ring else 1.0)
    return np.maximum(*(np.clip(r + 0.5 - _dist(x, PAIR_Y), 0, 1) for x in (BACK_X, FRONT_X)))


# ---------------------------------------------------------------- the icons on the holofoil
def _ringed(plane, centre, icon_r, scale=1.0, x0=0.0):
    """Whether a plate or etch (one plane) sets the icon in a ring of its own: what lies just past the icon's rim
    (RING_IN) unlike what lies round that (RING_OUT). Ultra Rare and Special Illustration Rare plates cut their white
    ring out, a Mega Hyper Rare's (gold, no white ring on the card) its rim; their etches ring the icon."""
    d = _dist(*centre, plane.shape[:2], scale, x0) * (ICON_R / icon_r)
    band = lambda r0, r1: float(np.median(plane[(d >= r0) & (d < r1)]))
    return abs(band(*RING_IN) - band(*RING_OUT)) > RING_APART


def _extents(ringed, icon_r):
    """(px round the icon taken off, px its pattern reaches) for an icon of radius icon_r, ringed or not."""
    k = icon_r / ICON_R
    return (RING_OFF if ringed else ICON_OFF) * k, icon_r * (RING_SHARE if ringed else 1.0) + 0.5


def _scaled_from(x, shape, scale, x0, centre, icon_r):
    """For each pixel of an image (shape, scale, x0): the image px (x, y) where the single icon (centre, radius
    icon_r) has the place it has in the pair's icon at x."""
    gx, gy = _grid(shape, scale, x0)
    k = icon_r / PAIR_R
    sx = centre[0] + (gx - x) * k
    sy = centre[1] + (gy - PAIR_Y) * k
    return (sx - x0 + 0.5) * scale - 0.5, (sy + 0.5) * scale - 0.5


def _cover(x, shape, scale, x0, reach, icon_r):
    """Coverage of the pattern of the pair's icon at x, reach px of the single icon (radius icon_r) scaled to it."""
    k = icon_r / PAIR_R
    return np.clip((reach / k - _dist(x, PAIR_Y, shape, scale, x0)) * scale + 0.5, 0, 1)


def pair_plate(img, centre=ICON_AT, icon_r=ICON_R, off=None, ringed=None):
    """A white plate (card space, 0..255) with its name-bar icon (round centre, radius icon_r) taken off, filled from
    the plate round it, and the pair set as the plate prints that icon, scaled: its rings (a disc it cuts out, a
    full-art icon's dark ring), not its symbol, which is the printed type's. off: px taken off (default: the icon,
    with its ring when the plate prints one); ringed: whether it does (default: read off the plate)."""
    from . import foil
    taken, reach = _extents(_ringed(img, centre, icon_r) if ringed is None else ringed, icon_r)
    taken = off or taken
    d = _dist(*centre, img.shape)
    rings = [((d >= r) & (d < r + 0.5), r + 0.25) for r in np.arange(0, reach, 0.5)]
    radii = np.array([r for ring, r in rings if ring.any()], np.float32)        # the middle one may hold no pixel
    values = np.array([np.median(img[ring]) for ring, _ in rings if ring.any()], np.float32)
    out = foil.fill(img, d < taken)
    for x in (BACK_X, FRONT_X):
        a = _cover(x, img.shape, 1.0, 0.0, reach, icon_r)
        out = out * (1 - a) + np.interp(_dist(x, PAIR_Y, img.shape) * (icon_r / PAIR_R), radii, values) * a
    return out


def pair_etch(etch, pattern=None, centre=ICON_AT, icon_r=ICON_R):
    """An etch texture (TCG Live's layout, its own size) with its name-bar icon taken off (LaMa: the art's etch round
    it runs on) and the pair etched as it etches that icon (its rings, its ring round it), scaled. pattern: (first
    type, second type, function(type) -> the etch with that type's icon in it), when the icon etches its type's symbol
    (a Mega Hyper Rare): each icon of the pair takes its own type's; None: the same for both."""
    if etch is None:
        return None
    scale, x0 = _texture_frame(etch.shape)
    shape = etch.shape[:2]
    planes = etch.astype(np.float32) if etch.ndim == 3 else etch.astype(np.float32)[..., None]
    taken, reach = _extents(_ringed(planes[..., 0], centre, icon_r, scale, x0), icon_r)
    # the icon off: LaMa on the bar's end, in RGB
    cx0, cy0, cx1, cy1 = CROP
    tx0, ty0 = max(0, int((cx0 - x0) * scale)), max(0, int(cy0 * scale))
    tx1, ty1 = min(shape[1], math.ceil((cx1 - x0) * scale)), min(shape[0], math.ceil(cy1 * scale))
    mask = _dist(*centre, shape, scale, x0) < taken
    rgb = planes[..., :3] if planes.shape[2] >= 3 else np.repeat(planes[..., :1], 3, axis=2)
    crop = np.dstack([rgb[ty0:ty1, tx0:tx1], np.full((ty1 - ty0, tx1 - tx0), 255, np.float32)])
    filled = inpaint.inpaint(crop, mask[ty0:ty1, tx0:tx1])[..., :3]
    out = planes.copy()
    n = min(3, out.shape[2])
    out[ty0:ty1, tx0:tx1, :n] = filled[..., :n]
    # the pair, the second first, each from its type's etch
    sources = {None: planes}
    for x, i in ((BACK_X, 1), (FRONT_X, 0)):
        t = None if pattern is None else pattern[i]
        if t not in sources:
            src = pattern[2](t).astype(np.float32)
            sources[t] = src if src.ndim == 3 else src[..., None]
        src = sources[t]
        a = _cover(x, shape, scale, x0, reach, icon_r)
        sx, sy = _scaled_from(x, shape, scale, x0, centre, icon_r)
        for c in range(n):
            v = cv2.remap(src[..., c], sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out[..., c] = out[..., c] * (1 - a) + v * a
    out = np.clip(np.round(out), 0, 255).astype(etch.dtype)
    return out if etch.ndim == 3 else out[..., 0]
