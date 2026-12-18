"""A Sun & Moon Pokemon-GX kept as printed, its type changeable on its own print (its other edits, name, HP, attacks and
the weakness row, are set on its print too: gxedit.py).

The GUI no longer restyles a GX as an ex card (compose.py, megaex.py and gx.py still can, from the command line): the
card is its scan, and the one thing the editor changes is its type. A regular GX (and TAG TEAM) prints its type in
three places, measured on the 128 regular GX prints of sm1 to sm12, Shining Legends, Dragon Majesty and Hidden Fates
(SOURCES, their TCG Live scans):
- The name bar (y 29 to about 95): the type's colour and grain laid over the art, which shows through a little
  (opacity, row by row), fading out below it. The name, GX logo and HP are black with a white outline on every type.
- The type icon at its right end, over the bar: the same artwork on each of the type's cards.
- The band under the weakness row (y 910 to 1000), round the rule box and the footer: opaque, the type's own texture
  (each set grains it a little its own way). Its words (illustrator, number, copyright) are dark on every type but
  Darkness, which prints them white; the set symbol (a white disc) and the rarity star (white) are alike on every type.
Each type's bar and band are put together from its prints (template): per pixel, what most of its prints show; where
the name, HP or footer words cover it on most of them, what the others show next to what was found round it; what no
print shows (the first letters of every name, the HP's digits) is filled by LaMa; the bar's core is then smoothed
along its rows (the art reaching over it on many prints). The frame's pieces (weakness row, rule box, borders) come out
the same on every type, so they do not change.

A card's type change (retype) moves what its old type's template explains to the new type's: each pixel of the bar or
band is split into what is printed over it (letters, the GX logo, the art reaching over the frame: far from the
template) and the template under it, by how far it lies from the template towards the colour of the nearest such
print; the template part becomes the new type's (the band: the new type's texture). A colour of the old type's bar or
band (palette) is the bar or band. The icon is replaced. Where Darkness is the old or the new type, the footer's words
take the other ink. The BASIC / STAGE tab, a Stage card's "Evolves from" strip and evolution portrait, and a TAG
TEAM's yellow frame pieces and rule box are the same on every card that prints them (tab, stage_pieces, tag_pieces):
they are kept (a Stage change sets them again afterwards: gxstage.py).

Prints in another frame (full art, rainbow, gold, Shiny Vault, Ultra Beasts' flat band) carry no type colour but the
name bar's icon: fits() tells them apart by how far their band lies from their type's template, and their type change
swaps that icon alone (swap_icon: the icon is the same artwork on every print), as on the prints of ICON_ONLY. The rest
of the print is kept as it is.
"""
import copy
import functools
import threading
import warnings

import cv2
import numpy as np
from PIL import Image

from . import cache, gx, inpaint, tcg
from .imaging import drop_small, fill_holes

W, H = gx.W, gx.H
ASSET_VERSION = "1"
TYPES = ("Grass", "Fire", "Water", "Lightning", "Psychic", "Fighting", "Darkness", "Metal", "Fairy", "Dragon",
         "Colorless")
# Every regular GX print of the main sets, by type: not TAG TEAM, full art, rainbow or gold, nor the few on a flat band
# (Ultra Beasts' red rule box among them: sm3-136, sm3.5-29, sm5-142, sm5-144, sm6-122), which keep their type.
SOURCES = {
    "Colorless": ["sm1-100", "sm1-110", "sm10-149", "sm10-163", "sm12-184", "sm2-115", "sm4-90", "sm5-116", "sm8-159"],
    "Darkness": ["sm1-80", "sm10-109", "sm11-132", "sm12-129", "sm3-84", "sm3-88", "sm3.5-53", "sm4-63", "sm6-79",
                 "sm7-85", "sm8-121", "sm9-96", "sm9-97"],
    "Dragon": ["sm11-152", "sm11-160", "sm2-100", "sm3-99", "sm4-74", "sm5-100", "sm5-101", "sm6-95", "sm7-109",
               "sm7.5-37", "sm7.5-41", "sm7.5-44", "sm7.5-48"],
    "Fairy": ["sm10-140", "sm115-42", "sm2-92", "sm3-93", "sm6-90", "sm8-132", "sm8-149"],
    "Fighting": ["sm11-106", "sm115-36", "sm12-110", "sm2-74", "sm3-64", "sm3-80", "sm4-57", "sm6-73", "sm7-82",
                 "sm9-82"],
    "Fire": ["sm1-27", "sm11-25", "sm115-9", "sm12-35", "sm2-18", "sm3-20", "sm3-21", "sm3-25", "sm3.5-10", "sm7-28",
             "sm7.5-11", "sm8-44", "sm8-52"],
    "Grass": ["sm1-12", "sm1-15", "sm10-12", "sm115-6", "sm12-4", "sm3-17", "sm5-13", "sm7-14", "sm8-17", "sm8-22",
              "sm8-34"],
    "Lightning": ["sm10-57", "sm115-20", "sm2-45", "sm2-47", "sm4-34", "sm7-48", "sm8-86", "sm9-43"],
    "Metal": ["sm1-89", "sm11-141", "sm2-85", "sm4-70", "sm5-90", "sm6-82", "sm7-102", "sm7-90", "sm8-130", "sm9-106"],
    "Psychic": ["sm1-61", "sm1-66", "sm11-78", "sm11-79", "sm115-31", "sm12-95", "sm2-57", "sm2-60", "sm3-63",
                "sm3.5-39", "sm4-49", "sm5-63", "sm6-56", "sm7-56", "sm7-66", "sm8-98", "sm9-67"],
    "Water": ["sm1-35", "sm1-42", "sm10-35", "sm11-47", "sm115-14", "sm115-16", "sm12-63", "sm2-22", "sm2-38", "sm3-39",
              "sm4-18", "sm5-39", "sm6-20", "sm6-24", "sm7-31", "sm7.5-18", "sm8-60"],
}
# Every TAG TEAM print of sm9 to sm12 and Hidden Fates: what they all print alike is the TAG TEAM frame (tag_pieces).
TAG_SOURCES = ["sm10-1", "sm10-107", "sm10-120", "sm10-130", "sm10-20", "sm10-61", "sm10-82", "sm11-1", "sm11-125",
               "sm11-126", "sm11-146", "sm11-35", "sm11-54", "sm11-71", "sm11-72", "sm115-44", "sm12-1", "sm12-143",
               "sm12-156", "sm12-157", "sm12-158", "sm12-165", "sm12-22", "sm12-38", "sm12-75", "sm9-1", "sm9-113",
               "sm9-120", "sm9-160", "sm9-33", "sm9-53"]

TOP, BAND = (20, 132), (884, 1012)       # rows holding the name bar and the band (and frame and art round them)
BAR_TOP = 29                             # the name bar's first row; it fades into the art from about y 95 down
BAND_ROWS = (910, 1001)                   # the band: under the weakness row, to the bottom border
TAB_BOX = (14, 40, 124, 88)              # the BASIC / STAGE tab, on every card
# The GX logo after the name: where it is depends on the name. Matched on the bar; LOGO_BOX holds it on LOGO_REF.
LOGO_REF, LOGO_BOX, LOGO_SEARCH, LOGO_SCORE = "sm1-100", (280, 38, 392, 92), (120, 24, 600, 104), 0.6
# Where the words are on most prints, so what most prints show there is not the template: the name and GX logo, the
# HP, the footer (illustrator, set symbol, number and star, copyright).
NAME_ZONE, HP_ZONE, FOOT_ZONE = (128, 30, 500, 92), (500, 30, 650, 100), (36, 920, 260, 1004)
AGREE = 12.0                             # RGB distance within which prints show the same pixel (the band's texture)
MOST = 0.6                               # share of a type's prints that must agree for a pixel outside the zones
SHOWN = 0.3                              # the name bar outside the zones: share of prints in its biggest group
BAR_AGREE = 30.0                         # ... of prints within this of each other (the art shows through the bar)
NEAR = {"top": 35.0, "band": 18.0}       # in the zones: prints within this of the template found round them
GROW_SIGMA, GROW_STEPS = 4.0, 16
# The name bar's ink and its outline, excluded from its template in the zones (the bar itself is never this neutral
# and dark, nor this white: Colorless's lightest is ~240).
INK_MAX, INK_CHROMA, OUTLINE_MIN = 90, 25, 244
REGION_DIFF, BAND_MIN = 8.0, 2000        # the band: where the types' templates differ (one piece, the rule box's
#                                          letters' edges dropped)
# The bar's opacity: 1 - the spread of a type's prints (median absolute deviation, their letters left out) over the
# art's own (below the bar). Where it is at least CORE, the templates' difference is the change; below that row, the
# fade, the difference at that row is taken down with the opacity (the templates hold the type's art there).
ART_MAD, CORE, FADE_ROWS = 75.0, 0.8, (80, 112)
OPACITY_COLS = (520, 640)                # past every name and GX logo, left of the icon (the HP digits: left out)
FIT_BOX = (24, 913, 228, 926)            # the band above the illustrator, on GX and TAG TEAM prints
FIT_MAX, FIT_BLUR = 30.0, 3.0            # how far from the type's band (blurred) a regular GX print stays
# Unmixing (retype): a pixel within TOL + TOL_SPREAD x the art's spread through the frame of the template is the
# template; SOLID beyond that it is all print over it.
TOL, TOL_SPREAD, SOLID = 12.0, 1.5, 60.0
BAR_MEDIAN, GRAIN_SIGMA, GRAIN_MAX = 41, 1.2, 20.0     # the bar's core in the templates (_smooth_bar)
# The footer's words: dark on every type but Darkness (white). Measured on the prints' letter cores.
INK_FLOOR = 0.1                          # a share of ink below this is the band's own texture
LIGHTER = 40.0                           # a footer pixel this much lighter than the band is the star (dark words)
DARK_INK, WHITE_INK = np.array([35, 31, 33], np.float32), np.array([250, 250, 250], np.float32)
ICON, ICON_R, ICON_SEARCH = (669, 62), 24, 4     # the type icon's disc (its dark rim in), at the bar's right end
# Prints whose type change sets the name bar's icon alone, every other pixel kept (user, 2026-11-21): Guardians Rising's
# shiny Metagross-GX, 157a (tcg.ALT_PRINTS).
ICON_ONLY = ("sm2-157a",)
OUTLINE_SOLID, OUTLINE_W = 242, 4        # the bar letters' white outline, as a print shows it; px it reaches
SYMBOL_BOX = (40, 946, 84, 990)          # the set symbol: a white disc, its glyph black, on every type
SYMBOL_WHITE, SYMBOL_MIN = 200, 150      # its disc's white; the fewest px of it
BAND_SIGMA = 6.0                         # px: the scale of the card's own band shading kept
PALETTE_STEP, PALETTE_NEAR = 8, 90.0     # the band's colours (palette): LUT bin; how far from the template they lie
NUMBER_ROWS = (955, 980)                 # the card number and the rarity star after it
STAR_X1 = 225                            # ... left of the rule box's silver edge
STAR_GAP, STAR_W = 8, (10, 26)           # px of band before the star; its width


def _asset(name):
    return cache.path("assets", f"gxprint-v{ASSET_VERSION}", name)


_lock = threading.RLock()


def _locked(build):
    @functools.wraps(build)
    def run(*a, **k):
        with _lock:
            return build(*a, **k)
    return run


def _rgb(card_id):
    return tcg.scan(card_id)[..., :3]


def _is_stage(card_id):
    return bool((tcg.card(card_id).get("evolveFrom") or "").strip())


def _stage_boxes(mask):
    for x0, y0, x1, y1 in gx.STAGE_PIECES:
        mask[y0:y1, x0:x1] = True
    return mask


# ---------------------------------------------------------------- templates
def _nconv(val, weight, sigma):
    """Normalised convolution: val (HxWx3) averaged round each pixel over where weight is set; and that weight."""
    w = weight.astype(np.float32)
    num = cv2.GaussianBlur(val.astype(np.float32) * w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)[..., None], den


def _zones(shape, y0):
    m = np.zeros(shape, bool)
    for x0, zy0, x1, zy1 in (NAME_ZONE, HP_ZONE, FOOT_ZONE):
        m[max(zy0 - y0, 0):max(zy1 - y0, 0), x0:x1] = True
    return m


def _mode(s, valid, agree=AGREE):
    """s: n x h x w x 3 prints, valid: n x h x w. -> (the centre of the biggest group of prints within `agree` of
    each other, its share of the valid prints, n x h x w: how many prints each print agrees with)."""
    n = len(s)
    within = np.zeros((n, n) + s.shape[1:3], bool)
    for i in range(n):
        within[i] = (np.sqrt(((s - s[i]) ** 2).sum(-1)) < agree) & valid & valid[i]
    count = within.sum(1)
    best = count.argmax(0)
    member = np.take_along_axis(within, np.broadcast_to(best[None, None], (1, n) + best.shape), 0)[0]   # n x h x w
    centre = (s * member[..., None]).sum(0) / np.maximum(member.sum(0), 1)[..., None]
    return centre, member.sum(0) / np.maximum(valid.sum(0), 1), count


def _ink(s):
    """n x h x w: the name bar's black letters and their white outline, grown 2 px (their soft edge)."""
    mx, mn = s.max(-1), s.min(-1)
    m = ((mx < INK_MAX) & (mx - mn < INK_CHROMA)) | (mn >= OUTLINE_MIN)
    k = np.ones((5, 5), np.uint8)
    return np.stack([cv2.dilate(x.astype(np.uint8), k) > 0 for x in m])


def _grow(s, usable, est, have, near):
    """Fill what the prints leave open from its edge inwards: a pixel takes the median of the prints that lie within
    `near` of the template found round it."""
    for _ in range(GROW_STEPS):
        local, den = _nconv(est, have, GROW_SIGMA)
        close = usable & (np.sqrt(((s - local) ** 2).sum(-1)) < near)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN pixels: not filled this step
            value = np.nanmedian(np.where(close[..., None], s, np.nan), 0)
        fill = ~have & (close.sum(0) >= 1) & (den > 0.05)
        if not fill.any():
            break
        est = np.where(fill[..., None], value, est)
        have = have | fill
    return est, have


def _rows(s, valid, y0, kind):
    """The template of TOP or BAND rows (s: n x h x w x 3 prints) -> (h x w x 3, h x w bool: found)."""
    centre, share, count = _mode(s, valid)
    zones = _zones(share.shape, y0)
    have = (share >= MOST) & ~zones & (valid.sum(0) >= 2)     # the frame, the icon, the band's texture
    est = np.where(have[..., None], centre, 0)
    usable = valid & (~_ink(s) if kind == "top" else count >= 2)   # the band: a print some other print agrees with
    if kind == "top":
        # the bar with the art showing through: the biggest group of the prints without letters there (not the art
        # reaching over the bar)
        loose, share2, _ = _mode(s, usable, BAR_AGREE)
        many = ~have & (share2 * usable.sum(0) >= max(2, SHOWN * len(s)))    # the zones too: letters left out
        est = np.where(many[..., None], loose, est)
        have = have | many
    else:
        # the footer's words (dark, white on Darkness), the set symbol (black on a white disc) and the star (white): by
        # colour, as the bar's letters
        mx, mn = s.max(-1), s.min(-1)
        usable &= ~(((mx < INK_MAX) & (mx - mn < INK_CHROMA)) | (mn >= OUTLINE_SOLID))
    return _grow(s, usable, est, have, NEAR[kind])


@_locked
def template(type_name):
    """HxWx3 float32: the type's name bar and band without words. Rows outside TOP and BAND are the type's median print
    (LaMa's context)."""
    if type_name not in SOURCES:
        raise ValueError(f"no Pokemon-GX prints of type {type_name}")
    path = _asset(f"template-{type_name}.png")
    if not path.exists():
        ids = SOURCES[type_name]
        stack = np.stack([_rgb(i) for i in ids])
        valid = np.ones(stack.shape[:3], bool)
        for k, card_id in enumerate(ids):           # a Stage card's strip and portrait are not the bar, nor the logo
            if _is_stage(card_id):
                valid[k] = ~_stage_boxes(np.zeros((H, W), bool))
            valid[k] &= ~logo_mask(stack[k])
        out = np.median(stack, 0)
        hole = np.zeros((H, W), bool)
        for (y0, y1), kind in ((TOP, "top"), (BAND, "band")):
            est, have = _rows(stack[:, y0:y1], valid[:, y0:y1], y0, kind)
            out[y0:y1] = np.where(have[..., None], est, out[y0:y1])
            hole[y0:y1] = ~have
        rgba = np.concatenate([out, np.full((H, W, 1), 255, np.float32)], -1)
        if hole.any():
            rgba = inpaint.inpaint(rgba, hole)
        out = _smooth_bar(rgba[..., :3])
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)).save(path)
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


def _smooth_bar(img):
    """The bar's core of a template without the art its prints leave in it (bits of Pokemon reaching over the bar on
    many of them): along each row, the median over BAR_MEDIAN px of the core (the bar's colour runs across it), with
    the template's own grain (what it has finer than GRAIN_SIGMA) put back."""
    core = _bar_core()
    out = img.copy()
    grain = np.clip(img - cv2.GaussianBlur(img, (0, 0), GRAIN_SIGMA), -GRAIN_MAX, GRAIN_MAX)
    half = BAR_MEDIAN // 2
    for y in np.flatnonzero(core.any(1)):
        row = np.where(core[y][:, None], img[y], np.nan)
        padded = np.pad(row, ((half, half), (0, 0)), constant_values=np.nan)
        windows = np.lib.stride_tricks.sliding_window_view(padded, BAR_MEDIAN, axis=0)   # W x 3 x BAR_MEDIAN
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(windows, -1)
        out[y] = np.where(core[y][:, None], med + grain[y], img[y])
    return out


@_locked
def logo():
    """(the GX logo as LOGO_REF prints it: grey patch for matching, bool patch: the logo's own pixels, its rim in):
    where the regular prints' logos, each found by matching, agree."""
    path = _asset("logo.npz")
    if not path.exists():
        x0, y0, x1, y1 = LOGO_BOX
        patch = _grey(_rgb(LOGO_REF))[y0:y1, x0:x1]
        crops = []
        for card_id in [i for t in SOURCES for i in SOURCES[t]]:
            rgb = _rgb(card_id)
            at = _find_logo(rgb, patch)
            if at:
                crops.append(rgb[at[1]:at[1] + y1 - y0, at[0]:at[0] + x1 - x0])
        crops = np.stack(crops)
        _, share, _ = _mode(crops, np.ones(crops.shape[:3], bool))
        shape = np.zeros(share.shape, np.uint8)   # its white inside differs with the art behind: the hull of it
        pts = np.argwhere(share >= 0.8)[:, ::-1].astype(np.int32)
        cv2.fillConvexPoly(shape, cv2.convexHull(pts), 1)
        shape = cv2.dilate(shape, np.ones((3, 3), np.uint8)) > 0
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, patch=patch, shape=shape)
    data = np.load(path)
    return data["patch"], data["shape"]


def _grey(rgb):
    return rgb[..., :3].astype(np.float32).mean(-1)


def _find_logo(rgb, patch):
    """(x, y) of the logo's box on the print: the best match in the bar, if a good one (a TAG TEAM's logo is smaller:
    none)."""
    x0, y0, x1, y1 = LOGO_SEARCH
    res = cv2.matchTemplate(_grey(rgb)[y0:y1, x0:x1], patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return (x0 + x, y0 + y) if score >= LOGO_SCORE else None


def logo_mask(rgb):
    """HxW bool: the GX logo on this print (none found: all False)."""
    patch, shape = logo()
    out = np.zeros(rgb.shape[:2], bool)
    at = _find_logo(rgb, patch)
    if at:
        h, w = shape.shape
        out[at[1]:at[1] + h, at[0]:at[0] + w] = shape
    return out


def _agreed(ids, boxes=None):
    """HxW bool: where the prints all show the same (their frame), within boxes (x0, y0, x1, y1) or the TOP and BAND
    rows."""
    stack = np.stack([_rgb(i) for i in ids])
    out = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in boxes or [(0, TOP[0], W, TOP[1]), (0, BAND[0], W, BAND[1])]:
        s = stack[:, y0:y1, x0:x1]
        _, share, _ = _mode(s, np.ones(s.shape[:3], bool))
        out[y0:y1, x0:x1] = share >= 0.8
    return out


def _hulls(mask, boxes):
    """HxW bool: per box, the convex hull of mask's biggest piece in it (the pieces are convex; their insides differ
    from card to card)."""
    out = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in boxes:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask[y0:y1, x0:x1].astype(np.uint8))
        if n < 2:
            continue
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        pts = np.argwhere(labels == big)[:, ::-1] + (x0, y0)
        cv2.fillConvexPoly(out, cv2.convexHull(pts.astype(np.int32)), 1)
    return out > 0


@_locked
def stage_pieces():
    """HxW bool: a Stage GX's "Evolves from" strip and evolution portrait box (the same on every type), with what
    each card prints inside them."""
    path = _asset("stage-pieces.png")
    if not path.exists():
        ids = [i for t in SOURCES for i in SOURCES[t] if _is_stage(i)]
        m = _hulls(_agreed(ids, gx.STAGE_PIECES), gx.STAGE_PIECES)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m.astype(np.uint8) * 255).save(path)
    return np.asarray(Image.open(path)) > 127


@_locked
def tag_pieces():
    """HxW bool: what every TAG TEAM prints alike in the bar and band rows (its yellow frame pieces, TAG TEAM banner
    and rule box), with the rule box's inside."""
    path = _asset("tag-pieces.png")
    if not path.exists():
        m = fill_holes(_agreed(TAG_SOURCES))
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m.astype(np.uint8) * 255).save(path)
    return np.asarray(Image.open(path)) > 127


@_locked
def tab():
    """HxW bool: the BASIC / STAGE tab (the same on every card), with its label."""
    path = _asset("tab.png")
    if not path.exists():
        ids = [i for t in SOURCES for i in SOURCES[t]]
        m = _hulls(_agreed(ids, [TAB_BOX]), [TAB_BOX])
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m.astype(np.uint8) * 255).save(path)
    return np.asarray(Image.open(path)) > 127


@_locked
def opacity():
    """HxW float 0..1: how much the name bar covers the art, row by row (the same across the bar: measured on its
    right half, past the names), 0 outside TOP."""
    path = _asset("opacity.npy")
    if not path.exists():
        y0, y1 = TOP
        x0, x1 = OPACITY_COLS
        devs = []
        for t in TYPES:
            s = np.stack([_rgb(i)[y0:y1, x0:x1] for i in SOURCES[t]])
            usable = ~_ink(s)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(np.where(usable[..., None], s, np.nan), 0)
            devs.append(np.where(usable, np.abs(s - med).mean(-1), np.nan))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mad = np.nanmedian(np.concatenate(devs), 0) * 1.4826           # rows x cols
            row = np.nanmedian(mad, 1)
        profile = np.zeros(H, np.float32)
        profile[y0:y1] = np.clip(1 - row / ART_MAD, 0, 1)
        profile[:BAR_TOP] = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, profile)
    return np.broadcast_to(np.load(path)[:, None], (H, W))


@_locked
def band():
    """HxW float 0..1: the band (where the types' templates differ under the weakness row), its edge softened."""
    path = _asset("band.png")
    if not path.exists():
        diff = np.stack([template(t) for t in TYPES]).std(0).max(-1)
        m = np.zeros((H, W), bool)
        y0, y1 = BAND_ROWS
        m[y0:y1] = diff[y0:y1] > REGION_DIFF
        # not the rule box's letters, whose edges differ from template to template (prints a fraction of a pixel apart)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        m = cv2.dilate(drop_small(m > 0, BAND_MIN).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m.astype(np.uint8) * 255).save(path)
    return cv2.GaussianBlur((np.asarray(Image.open(path)) > 127).astype(np.float32), (0, 0), 0.6)


def shift(old, new):
    """HxWx3: what the old type's frame becomes the new type's by, where nothing is printed over it."""
    t_old, t_new = template(old), template(new)
    delta = t_new - t_old
    out = delta * band()[..., None]
    a = opacity()
    y0, y1 = FADE_ROWS
    core = a[y0:y1] >= CORE
    # per column the last row of the bar's core; below it the fade takes that row's change times its opacity
    last = np.where(core.any(0), y0 + y1 - y0 - 1 - np.argmax(core[::-1], 0), y0)
    top = np.zeros_like(delta)
    top[BAR_TOP:y0] = delta[BAR_TOP:y0]
    cols = np.arange(W)
    for y in range(y0, TOP[1]):
        under = y > last
        ref = delta[last, cols]
        ratio = (a[y] / np.maximum(a[last, cols], 1e-3))[:, None]
        top[y] = np.where(under[:, None], ref * np.clip(ratio, 0, 1), delta[y])
    return out + top


# ---------------------------------------------------------------- one card
def fits(scan, type_name):
    """Whether the print is a regular GX (or TAG TEAM) frame of its type: its band above the footer's words, blurred
    (prints of different sets grain and shade it a little differently), is the template's. Full art, rainbow and
    gold prints lie 70 and more from it, the flat bands 35 and more."""
    if type_name not in SOURCES:
        return False
    x0, y0, x1, y1 = FIT_BOX
    blur = lambda img: cv2.GaussianBlur(img[y0:y1, x0:x1, :3].astype(np.float32), (0, 0), FIT_BLUR)
    d = np.sqrt(((blur(scan) - blur(template(type_name))) ** 2).sum(-1))
    return float(np.median(d)) < FIT_MAX


def _nearest(solid, colours):
    """HxWx3: each pixel's nearest solid pixel's colour."""
    if not solid.any():
        return colours
    _, labels = cv2.distanceTransformWithLabels((~solid).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(solid)
    lut = np.zeros((labels.max() + 1, 3), np.float32)
    # DIST_LABEL_PIXEL numbers the zero pixels of the input (the solid ones) in row-major order, from 1
    lut[1:len(ys) + 1] = colours[ys, xs]
    return lut[labels]


def _star(ink_mask):
    """The rarity star's columns on the number line (the last run of ink after a gap), or None."""
    y0, y1 = NUMBER_ROWS
    cols = ink_mask[y0:y1, SYMBOL_BOX[2]:STAR_X1].any(0)
    xs = np.flatnonzero(cols)
    if xs.size == 0:
        return None
    runs, start = [], xs[0]
    for a, b in zip(xs[:-1], xs[1:]):
        if b - a > STAR_GAP:
            runs.append((start, a + 1))
            start = b
    runs.append((start, xs[-1] + 1))
    if len(runs) < 2:
        return None
    s, e = runs[-1]
    return (s + SYMBOL_BOX[2], e + SYMBOL_BOX[2]) if STAR_W[0] <= e - s <= STAR_W[1] else None


def retype(scan, old, new, stage=False, tag=False):
    """The GX print (RGBA float) with its type changed from old to new."""
    if old == new:
        return scan
    t_old = template(old)
    move = shift(old, new)
    rgb = scan[..., :3].astype(np.float32)
    fixed = tab().copy()
    if stage:
        fixed |= stage_pieces()
    if tag:
        fixed |= tag_pieces()
    d = rgb - t_old
    dev = np.sqrt((d ** 2).sum(-1))
    see = np.zeros((H, W), np.float32)             # how much of the art the frame lets through: the bar's fade
    see[TOP[0]:TOP[1]] = 1 - opacity()[TOP[0]:TOP[1]]
    tol = TOL + TOL_SPREAD * see * ART_MAD
    solid = fixed | (dev > tol + SOLID) | _symbol(rgb) | logo_mask(rgb)
    # the bar's letters: black, outlined white, on every type (dark on a Darkness bar too, which is never this grey)
    mx, mn = rgb.max(-1), rgb.min(-1)
    black = (mx < INK_MAX) & (mx - mn < INK_CHROMA)
    near = cv2.dilate(black.astype(np.uint8), np.ones((2 * OUTLINE_W + 1,) * 2, np.uint8)) > 0
    letters = black | ((mn >= OUTLINE_SOLID) & (dev > TOL) & near)     # the outline round them, not a light bar
    letters[:TOP[0]] = letters[TOP[1]:] = False
    solid |= letters
    f = _nearest(solid, rgb)
    fd = f - t_old
    a = np.clip((d * fd).sum(-1) / np.maximum((fd ** 2).sum(-1), 1.0), 0, 1)
    a = np.where(dev <= tol, 0.0, a)
    a = np.where(solid, 1.0, a)
    # the band's texture differs a little from print to print (Darkness's most): a colour of the old type's band is
    # the band
    lut = palette(old)
    q = np.clip(rgb // PALETTE_STEP, 0, 255 // PALETTE_STEP).astype(int)
    plain = lut[q[..., 0], q[..., 1], q[..., 2]] & (band() > 0) & (dev < PALETTE_NEAR) & ~solid
    a = np.where(plain, 0.0, a)
    # the same in the bar's core: a colour of the old type's bar is the bar, though the template differs there
    bar = palette(old, "bar")
    a = np.where(bar[q[..., 0], q[..., 1], q[..., 2]] & _bar_core() & (dev < PALETTE_NEAR) & ~solid, 0.0, a)
    out = rgb + (1 - a)[..., None] * move
    # where it is the band, it takes the new type's texture (prints grain it each their own way), keeping how the
    # card's band differs from the template's in the large
    own, _ = _nconv(rgb - t_old, plain, BAND_SIGMA)
    out = np.where(plain[..., None], template(new) + own, out)
    if (old == "Darkness") != (new == "Darkness"):
        out = _reink(out, rgb, t_old, template(new), old)
    out = _put_icon(out, rgb, t_old, template(new))
    res = scan.copy()
    res[..., :3] = np.clip(out, 0, 255)
    return res


@_locked
def palette(type_name, part="band"):
    """bool LUT (RGB // PALETTE_STEP): the colours of the type's band on its prints, away from the footer's words; or
    of its name bar's core, where the prints lie near the template (not their letters, nor the art over the bar)."""
    path = _asset(f"palette-{part}-{type_name}.npy")
    if not path.exists():
        n = 256 // PALETTE_STEP
        lut = np.zeros((n, n, n), bool)
        if part == "band":
            where = band() > 0.99
            where[:, FOOT_ZONE[0]:FOOT_ZONE[2]] = False
        else:
            where = _bar_core()
        t = template(type_name)
        for card_id in SOURCES[type_name]:
            rgb = _rgb(card_id)
            take = where & (np.sqrt(((rgb - t) ** 2).sum(-1)) < BAR_AGREE) if part == "bar" else where
            if part == "bar" and _is_stage(card_id):
                take &= ~_stage_boxes(np.zeros((H, W), bool))
            q = (rgb[take] // PALETTE_STEP).astype(int)
            lut[q[:, 0], q[:, 1], q[:, 2]] = True
        lut = _grow_lut(lut)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, lut)
    return np.load(path)


def _bar_core():
    """HxW bool: the name bar where it hides most of the art (opacity CORE and up), the tab and icon left out."""
    core = opacity() >= CORE
    core = core & ~tab()
    yy, xx = np.mgrid[:H, :W]
    core &= np.hypot(xx - ICON[0], yy - ICON[1]) > ICON_R + 2
    return core


def _grow_lut(lut):
    """The LUT one bin wider in each of R, G and B."""
    out = lut.copy()
    for axis in range(3):
        for step in (-1, 1):
            out |= np.roll(lut, step, axis)
    return out


def _symbol(rgb):
    """HxW bool: the set symbol, a white disc (its glyph and dark rim in) in SYMBOL_BOX."""
    x0, y0, x1, y1 = SYMBOL_BOX
    white = rgb[y0:y1, x0:x1].min(-1) >= SYMBOL_WHITE
    out = np.zeros(rgb.shape[:2], bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8))
    if n < 2:
        return out
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < SYMBOL_MIN:
        return out
    disc = _hulls(labels == big, [(0, 0, x1 - x0, y1 - y0)])[:y1 - y0, :x1 - x0]
    out[y0:y1, x0:x1] = disc
    return out


def swap_icon(scan, old, new):
    """The GX print (RGBA float) with only its name bar's type icon changed from old to new (ICON_ONLY)."""
    if old == new:
        return scan
    rgb = scan[..., :3].astype(np.float32)
    res = scan.copy()
    res[..., :3] = np.clip(_put_icon(rgb.copy(), rgb, template(old), template(new)), 0, 255)
    return res


def _put_icon(out, rgb, t_old, t_new):
    """The new type's icon (the template's) over the old one, where the print has it (found within ICON_SEARCH px)."""
    cx, cy = ICON
    r = ICON_R + 2
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = np.hypot(xx, yy) <= ICON_R
    ref = t_old[cy - r:cy + r + 1, cx - r:cx + r + 1]
    best, at = None, (0, 0)
    for dy in range(-ICON_SEARCH, ICON_SEARCH + 1):
        for dx in range(-ICON_SEARCH, ICON_SEARCH + 1):
            patch = rgb[cy + dy - r:cy + dy + r + 1, cx + dx - r:cx + dx + r + 1]
            err = float((((patch - ref) ** 2).sum(-1))[disc].mean())
            if best is None or err < best:
                best, at = err, (dx, dy)
    dx, dy = at
    alpha = np.clip(ICON_R + 0.5 - np.hypot(xx, yy), 0, 1)[..., None]
    rows, cols = slice(cy + dy - r, cy + dy + r + 1), slice(cx + dx - r, cx + dx + r + 1)
    new = t_new[cy - r:cy + r + 1, cx - r:cx + r + 1]
    out[rows, cols] = out[rows, cols] * (1 - alpha) + new * alpha
    return out


def _reink(out, rgb, t_old, t_new, old):
    """The footer's words in the other ink (white on Darkness, dark elsewhere): each pixel's share of ink is read
    from its luminance between the old band's and the old ink's, and set again between the new band and the new ink.
    The set symbol and the rarity star (white on every type) stay."""
    ink_old, ink_new = (WHITE_INK, DARK_INK) if old == "Darkness" else (DARK_INK, WHITE_INK)
    lum = lambda c: c @ np.array([0.299, 0.587, 0.114], np.float32)
    bg = lum(t_old)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.nan_to_num(np.clip((lum(rgb) - bg) / (lum(ink_old) - bg), 0, 1))
    k = np.clip((k - INK_FLOOR) / (1 - INK_FLOOR), 0, 1)
    x0, y0, x1, y1 = FOOT_ZONE
    words = np.zeros(k.shape, bool)
    words[y0:y1, x0:x1] = True
    words &= (band() > 0) & ~_symbol(rgb)
    if old == "Darkness":
        star = _star(words & (k > 0.5))
        if star:
            words[NUMBER_ROWS[0]:NUMBER_ROWS[1], star[0] - 2:star[1] + 2] = False
    else:                                   # the star, and anything else lighter than the band, stays
        light = lum(rgb) > bg + LIGHTER
        words &= ~(cv2.dilate(light.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    new = k[..., None] * ink_new + (1 - k[..., None]) * t_new
    return np.where(words[..., None], new, out)

# ---------------------------------------------------------------- the GUI's card
def read_card(card_id):
    """A Pokemon-GX (TAG TEAM too) as printed, in the shape the editor and the export take: its type can change
    ("retype"), its frame recoloured ("recolour") when the print is a regular GX frame (fits), its name-bar icon alone
    otherwise; its name and HP, abilities and attacks (its GX attack too), weakness, resistance and retreat are edited
    on its print (gxedit.py), and its Stage, what it evolves from and its portrait (gxstage.py: a TAG TEAM stays
    Basic). Its texts as the cards print them (curly apostrophes, "Pokémon"), as edit.apply sets them, so an unedited
    card reads unedited; a regional prefix ("Alolan") apart, as the bar sets it smaller."""
    from . import compose, edit
    c = copy.deepcopy(tcg.card(card_id))
    name = c.get("name", "")
    if not gx.is_gx(c):
        raise SystemExit(f"{card_id} is {name!r}: not a Pokemon-GX")
    if c["set"]["id"] in tcg.CLASSIC_SETS:
        raise SystemExit(f"{card_id} is {name!r}, a Classic Collection reprint: restyle the card it reprints")
    types = c.get("types") or []
    if not types:
        raise SystemExit(f"{card_id}: TCGdex gives {name!r} no type")
    tag = gx.is_tag_team(c)
    retype = types[0] in SOURCES                  # every type has its icon (and a regular frame to recolour)
    from . import fancards                    # a fan's frame is its own colours: no real frame to recolour
    recolour = retype and card_id not in ICON_ONLY and not fancards.is_card(card_id) and fits(tcg.scan(card_id), types[0])
    base = edit.printed(gx.base_name(name))
    prefix = next((p for p in compose.PREFIXES if base.startswith(p + " ")), "")
    stage_no = gx.stage_of({**c, "id": card_id})
    blocks = [dict(b) for b in (c.get("abilities") or []) + (c.get("attacks") or [])]
    for b in blocks:
        b["name"] = edit.printed(b.get("name"))
        b["effect"] = edit.printed(b.get("effect"))
    n_ab = len(c.get("abilities") or [])
    return {
        "id": card_id, "gx_print": True, "type": types[0], "prefix": prefix, "name": base[len(prefix):].strip(),
        "hp": str(c.get("hp", "")), "stage": stage_no, "evolves_from": (c.get("evolveFrom") or "") if stage_no else "",
        "portrait": "",                       # a card named to take the portrait from (gxstage.portrait); "": by name
        "abilities": blocks[:n_ab], "attacks": blocks[n_ab:],                # the GX attack too, as printed
        "weakness": (c.get("weaknesses") or [None])[0], "resistance": (c.get("resistances") or [None])[0],
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "reg_mark": c.get("regulationMark") or "", "tag_team": tag, "retype": retype, "recolour": recolour,
    }


def compose_card(card_id, card, original=None):
    """(RGBA float, info): the GX scan, its type changed to card["type"] if it differs from the print's (a print whose
    frame is not recoloured: the icon alone), and the edits to its name, HP, abilities, attacks, weakness row and Stage
    set in place (gxedit.compose_edits)."""
    from . import gxedit
    scan = tcg.scan(card_id)
    original = original or read_card(card_id)
    printed = (tcg.card(card_id).get("types") or [card["type"]])[0]
    if card["type"] != printed:
        if not card.get("retype"):
            raise SystemExit(f"{card_id}: no GX print shows a {printed} frame or icon to take; it keeps its type")
        if not card.get("recolour"):
            scan = swap_icon(scan, printed, card["type"])
        else:                                 # the print's own Stage pieces kept (a new Stage is set on it afterwards)
            scan = retype(scan, printed, card["type"], stage=bool(original.get("stage")),
                          tag=bool(card.get("tag_team")))
    return gxedit.compose_edits(card_id, scan, original, card), {"card": card}
