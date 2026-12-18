"""Hybrid energy cost: one attack cost symbol that either of two types pays, written "Fire|Water" (the simulator's
spelling for an Energy of either of two types, Holon Research Tower's). It is drawn as one cost icon cut along a 45°
line from its top-right to its bottom-left: the first type's icon shows in the top-left half, the second type's in
the bottom-right half, each half as that type's own icon prints it (rim included). The halves meet edge to edge, with
no line drawn between them (the user's call, 2026-12-03).

A renderer's icon function (type_name, kind) -> (sprite, radius), sprite as imaging.disc_sprite, draws hybrids through
`icon(fn, type_name, kind)`: the two icons are fetched with fn and put on one disc."""
import functools

import cv2
import numpy as np

SEP = "|"
COLORLESS = "Colorless"


def parts(type_name):
    """(first, second) of a hybrid symbol "A|B", else None."""
    if not isinstance(type_name, str) or SEP not in type_name:
        return None
    a, _, b = type_name.partition(SEP)
    return a, b


def is_hybrid(type_name):
    return parts(type_name) is not None


def join(a, b):
    return f"{a}{SEP}{b}"


def check(type_name, types, where="cost"):
    """The hybrid symbol type_name if both its halves are in types, differ and neither is Colorless (any Energy pays
    a Colorless symbol, so a Colorless half would make it a Colorless symbol); raises ValueError otherwise."""
    a, b = parts(type_name)
    for t in (a, b):
        if t not in types:
            raise ValueError(f"{where}: unknown energy type {t!r} in hybrid {type_name!r}")
    if COLORLESS in (a, b):
        raise ValueError(f"{where}: a hybrid cost cannot be half Colorless ({type_name!r}): any Energy pays Colorless")
    if a == b:
        raise ValueError(f"{where}: a hybrid cost needs two different types ({type_name!r})")
    return type_name


def halves(type_name):
    """The types a cost symbol names: both halves of a hybrid, else the symbol itself (for type checks)."""
    p = parts(type_name)
    return list(p) if p else [type_name]


def types_in(cost):
    """Every type named in a cost list, hybrids split."""
    return [t for s in cost for t in halves(s)]


def swap(type_name, mapping):
    """type_name with mapping (old type -> new type) applied to each half of a hybrid; a hybrid whose halves become
    one type is that type."""
    p = parts(type_name)
    if p is None:
        return mapping.get(type_name, type_name)
    a, b = (mapping.get(t, t) for t in p)
    return a if a == b else join(a, b)


def letters(type_name, letter):
    """The effect-text spelling of a cost symbol: {R} for Fire, {R/W} for a Fire|Water hybrid. letter: type -> one
    letter."""
    return "{" + "/".join(letter.get(t, "?") for t in halves(type_name)) + "}"


# ---------------------------------------------------------------- drawing
def blend(first, r1, second, r2):
    """One sprite (on first's grid, radius r1) showing first's top-left half and second's bottom-right half, second
    moved and scaled so its centre and rim meet first's."""
    crop1, alpha1, cx1, cy1, (ox1, oy1) = first
    crop2, alpha2, cx2, cy2, (ox2, oy2) = second
    h, w = alpha1.shape
    ax, ay = cx1 - ox1, cy1 - oy1                     # first's centre in its crop
    bx, by = cx2 - ox2, cy2 - oy2
    k = r2 / r1                                       # first's grid -> second's crop
    m = np.float32([[k, 0, bx - k * ax], [0, k, by - k * ay]])
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    crop2 = cv2.warpAffine(np.float32(crop2), m, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    alpha2 = cv2.warpAffine(np.float32(alpha2), m, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = ((xx - ax) + (yy - ay)) / np.sqrt(2)          # signed distance from the line, + toward the bottom-right
    w2 = np.clip(0.5 + d, 0, 1)[..., None]            # anti-aliased: the pixel's share right of the line
    crop = np.float32(crop1) * (1 - w2) + crop2 * w2
    alpha = alpha1 * (1 - w2[..., 0]) + alpha2 * w2[..., 0]
    return crop.astype(np.float32), alpha.astype(np.float32), cx1, cy1, (ox1, oy1)


def icon(fn, type_name, kind="cost"):
    """(sprite, radius) of a hybrid symbol drawn with a renderer's icon function fn(type_name, kind) -> (sprite, r)."""
    return _icon(fn, type_name, kind)


@functools.lru_cache(maxsize=256)
def _icon(fn, type_name, kind):
    a, b = parts(type_name)
    (s1, r1), (s2, r2) = fn(a, kind), fn(b, kind)
    return blend(s1, r1, s2, r2), r1


def radius(sprite):
    """A sprite's disc radius from its coverage (the icon functions that hand back a sprite alone: gxedit, vmaxedit)."""
    return float(np.sqrt(float(np.sum(sprite[1])) / np.pi))


def sprite(fn, type_name, kind="cost"):
    """The sprite of a hybrid symbol drawn with an icon function fn(type_name, kind) -> sprite (no radius)."""
    return _sprite(fn, type_name, kind)


@functools.lru_cache(maxsize=256)
def _sprite(fn, type_name, kind):
    a, b = parts(type_name)
    s1, s2 = fn(a, kind), fn(b, kind)
    return blend(s1, radius(s1), s2, radius(s2))
