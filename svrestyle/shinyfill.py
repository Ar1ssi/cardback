"""Filling what an edit takes off a shiny full-art print: Hidden Fates' Shiny Vault Pokemon-GX (SV46-SV80) and
Guardians Rising's shiny Metagross-GX (157a), TCGdex rarity "Shiny rare". Their art lies under the words: a white
ground, the Pokemon outlined in one flat cyan, and sparkles (a four-point star with a soft yellow glow, some ringed).

What the hole takes is the words alone: Sun & Moon's letter finder takes as ink whatever is darker than luminance 130
next to a white keyline, and this flat cyan (129) on the white ground passed for letters, so stretches of outline the
print shows went with the words to be guessed again; they stay as printed (shown_outlines, gxedit.keep_shown).

LaMa alone smears those outlines (a soft cyan haze, broken strokes), leaves colours the print never shows (a green
blot where cyan and yellow meet) and rebuilds a half-hidden sparkle as a white smudge. So, first, what the Japanese
print of the same art shows under the English words (shinytwin.py: a third of the hole, the gaps that split each line
of words into letter-sized holes) is set from it (guide), LaMa filling the rest round it; then, after LaMa:
1. the strokes it draws in the outline's cyan are snapped flat and crisp (strokes): what is cyan enough and shaped like
   a stroke becomes the print's own outline colour, with half a pixel of edge;
2. what it leaves half-cyan (haze, where the Pokemon itself is not light blue: haze_ok) and colours the print paints
   nowhere (alien) are filled by LaMa again, the snapped strokes now fixed round them; a blot it paints again is
   filled from round it;
3. every sparkle whose glow crosses the hole (a fading glow piece, not a pale body: _glows; its centre found by point
   symmetry, find_centre) takes back its hidden ground from itself: its half turn, a quarter turn, else its ring and
   glow at that distance all round (complete_sparkles);
4. a sparkle mostly hidden (its middle under a line of words) is matched against the print's own whole ones and one
   is set there, fading into white ground (matched, paste_matched);
5. the outlines are laid apart from the art under them (outline_layer) and every stroke that runs on inside the hole
   is drawn again (reink): along its middle line, smoothed, at one width (the print's own where it leaves the print's
   line), anti-aliased, the art beside it filled again from clean art past LaMa's soft edge - LaMa's swell and thin,
   blobs and halo go;
6. a body painted near the outline's own colour (Gardevoir's blue arm, tint_inside) is no outline: LaMa's colour in
   its letter-sized holes is not snapped to flat cyan, and the few levels it is off by (the words' ghost, which shock
   would sharpen into letters) are filled smooth from round it (deghost).

Measured on 72 holes made by moving each print's own text mask up onto its art, where the truth is known
(svrestyle-work/shinyfill: evalfill.py, ablate.py; with the Japanese print, its words moved with the English:
jpref/evalprod.py), and on the user's 157a edit. What every print hides (under the GX banner, which the Japanese
print sets only 17 px lower, and under lines both languages set) is LaMa's guess still."""
import cv2
import numpy as np

from . import inpaint

RARITY = "Shiny rare"
CYAN = np.array([0, 174, 239], np.float32)   # the outline's flat cyan (measured on 157a; each print's own is read)
TOL = 70.0                                    # RGB distance within which a pixel is the outline's colour
SNAP = 0.8                                    # ... of TOL: LaMa's pixels this near it are a stroke
STROKE_MIN = 40                               # px: a smaller snapped piece is a wisp, unless it continues an outline
HAZE_MAX = 0.006                              # share of the print's own half-cyan pixels (off its outlines' edges)
                                              # above which the Pokemon itself is light blue: haze is not refilled
Q, SOLID_SPREAD = 16, 36                      # alien: colour bin size; a solid patch's widest channel spread
# crisp edges
KEEP_TOL = 60.0                               # shown_outlines: RGB distance to the outline colour
KEEP_MIN = 6                                  # ... px a kept piece has at least
SS = 4                                        # strokes drawn at this many times the size, then shrunk
SMOOTH = 1.0                                  # px: the stroke contour's smoothing
FRINGE, FRINGE_TINT = 2, 0.15                 # px outside an outline taken as halo; the tint of a halo pixel
HAZE_TINT = 0.1                               # resolve_haze: the outline's tint a pixel must carry to be decided
GROUND_MIN, GROUND_SPREAD = 232, 10           # clean_ground: a near-white neutral pixel (min channel, spread)
BODY_PX = 30                                  # ... px of a tinted colour the print paints solid for it to be the art's
REINK_BAND = 12                               # reink: px round the hole whose print outlines anchor the strokes
REINK_SMOOTH = 2.5                            # ... px: a stroke's path smoothed along itself (sigma)
REINK_BODY = 8.5                              # ... px half-width past which a piece is a body painted in the outline's
                                              #     colour, not a stroke: left as it is
REINK_SPECK = 30                              # ... px: a piece this small touching no outline the print shows: dropped
REINK_RUN = 16                                # ... px a stroke runs inside the hole at least to be drawn again (a
                                              #     letter's width across the print's own outline is left as it is)
REINK_EASE = 10                               # ... px over which its width eases from the print's line it leaves
REINK_TWIG = 8                                # ... px: a skeleton's twig shorter than this is pruned before tracing
REINK_PIN = 12                                # ... px: a hole in a line smaller than this is filled first
REINK_HALO = 3                                # ... px each side of a stroke filled again from clean art beyond
REINK_SPUR = 6                                # ... px: a branch this short ending inside the hole: dropped
INSIDE_AREA = 60                              # ... px such a body shows at least, deep in it
INSIDE_REACH = 5                              # tint_inside: px to art not of the outline's tint past which a hole pixel
                                              #     in a body of that tint is body (no outline runs there)
GHOST_REACH = 8                               # deghost: px into the hole from the shown art it fills smooth from it
GHOST_MAX = 20.0                              # ... RGB distance: LaMa's colour this near the smooth one is a ghost of
                                              #     the words; further, it is something LaMa draws (kept)
GHOST_LINES = 4                               # ... px kept clear of outlines (the print's and the hole's)
SHOCK_SIGMA = 1.5                             # shock filter: the luminance's smoothing (px)
SHOCK_EDGE, SHOCK_CONTRAST = 6.0, 30.0        # ... weighed in from a gradient of this per px, a 5x5 light-dark of this
# sparkles
GLOW = 18.0                                   # a glow pixel's yellow excess (min(R, G) - B)
GLOW_MIN = 60                                 # px of glow a sparkle shows at least
R_MAX = 70                                    # px: the largest sparkle's reach (a ringed one)
SYM_MAX = 0.3                                 # mean |glow difference| of point-symmetric pairs, over their mean glow:
                                              # the sparkles measured lie under 0.21, wrong centres near 1
GLOW_MAX_PX = 9000                            # px of glow a sparkle shows at most (a ringed one reaches ~6000)
GLOW_FADE = 0.25                              # its glow's spread over its mean at least (a pale body is flat)
GLOW_ALONG = 0.25                             # share of its glow along the outline at most (a body is outlined)
RING_MIN = 8                                  # visible pixels at one distance from its centre to use their median
# a sparkle mostly hidden (its middle under a line of words) is matched against the print's own whole ones
TEMPLATE_R, TEMPLATE_SYM, TEMPLATES = 45, 0.2, 4  # their largest reach, their symmetry, how many are tried
TEMPLATE_MARGIN = 1.5                         # the patch pasted: this much past the glow's reach
MATCH_SCALES = (0.8, 1.0, 1.25)
MATCH_COVER = 0.2                             # share of a template's glow the print must show where it is matched
MATCH_MAX = 0.35                              # masked squared difference over that of no sparkle at all


def shown_outlines(rgb, mask, col, exclude=None):
    """bool HxW: the hole's pixels that are the print's own outline, not words: its outline colour (within KEEP_TOL;
    no letter, keyline or the GX text's blue comes near it), in pieces of KEEP_MIN px or more, off `exclude` (the
    cost icons, the GX banner and logo, which can run cyan). Sun & Moon's letter finder takes ink as darker than
    luminance 130, and the flat cyan (129) next to the white ground reads as a letter: these go back in, as printed."""
    keep = mask & (_dist(rgb, col) < KEEP_TOL)
    if exclude is not None:
        keep &= ~exclude
    if not keep.any():
        return keep
    n, lab, stats, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
    big = stats[:, cv2.CC_STAT_AREA] >= KEEP_MIN
    big[0] = False
    return big[lab]


def applies(record):
    """Whether a card (its TCGdex record) is one of the shiny full-art prints this fill is for."""
    return (record or {}).get("rarity") == RARITY


def _k(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def _dist(rgb, col):
    return np.sqrt(((rgb - col) ** 2).sum(-1))


def outline_colour(rgb, known):
    sel = (_dist(rgb, CYAN) < TOL) & known
    return np.median(rgb[sel], 0).astype(np.float32) if sel.sum() > 200 else CYAN


def strokes(rgb, mask, col, known_outline):
    """bool HxW: the strokes LaMa drew in the outline colour, opened and closed into crisp ones; small pieces dropped
    unless they touch an outline the print shows"""
    raw = (_dist(rgb, col) < TOL * SNAP) & mask
    s = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, _k(3))
    s = (cv2.morphologyEx(s, cv2.MORPH_CLOSE, _k(5)) > 0) & (cv2.dilate(mask.astype(np.uint8), _k(3)) > 0)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(s.astype(np.uint8), connectivity=8)
    touch = cv2.dilate(known_outline.astype(np.uint8), _k(5)) > 0
    touching = np.bincount(lab[touch & s], minlength=n) > 0
    keep = (stats[:, cv2.CC_STAT_AREA] >= STROKE_MIN) | touching
    keep[0] = False
    return keep[lab] & mask


def tint_inside(rgb, mask, col):
    """bool HxW: the hole's pixels deep in a body painted near the outline's colour (Gardevoir's blue arm): no art of
    another tint (the white ground, a grey body) within INSIDE_REACH px, and such a body's own deep pixels (tinted,
    no other tint within INSIDE_REACH px either) within 3 x INSIDE_REACH. The print's outlines always have other art
    beside them, so they are never such a body, nor is a wide hole an outline runs into: what LaMa paints in the
    body's holes is body, not outline (strokes and outline_layer would make each letter-sized hole a flat cyan
    letter)."""
    tint = np.clip(1 - _dist(rgb, col) / 120.0, 0, 1)
    other, tinted = ~mask & (tint <= HAZE_TINT), ~mask & (tint > HAZE_TINT)
    if not other.any() or not tinted.any():
        return np.zeros_like(mask)
    far = cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 5) > INSIDE_REACH
    deep = tinted & far
    n, lab, stats, _ = cv2.connectedComponentsWithStats(deep.astype(np.uint8), connectivity=8)
    big = stats[:, cv2.CC_STAT_AREA] >= INSIDE_AREA         # a body, not where two outlines fork
    big[0] = False
    deep = big[lab]
    if not deep.any():
        return np.zeros_like(mask)
    near = cv2.distanceTransform((~deep).astype(np.uint8), cv2.DIST_L2, 5) <= 3 * INSIDE_REACH
    return mask & near & far


def half_cyan(rgb, col):
    d = _dist(rgb, col)
    return (d > 45) & (d < 150) & (rgb[..., 2] > rgb[..., 0] + 40)


def haze_ok(rgb, known, col):
    """Whether half-cyan can be told from the Pokemon's own colours: the print shows little of it off its outlines"""
    edge = cv2.dilate((_dist(rgb, col) < TOL).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    free = known & ~edge
    return (half_cyan(rgb, col) & free).sum() / max(free.sum(), 1) < HAZE_MAX


def alien(rgb, known, filled):
    """bool: filled pixels whose colour (Q bins, +-1 bin each way) the print shows nowhere in a solid patch (3x3 of
    one colour): the 1 px edges where cyan meets yellow glow mix a green no part of the art is painted in"""
    u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    solid = (cv2.dilate(u8, k3).astype(int) - cv2.erode(u8, k3)).max(-1) < SOLID_SPREAD
    n = 256 // Q
    q = np.clip(rgb // Q, 0, n - 1).astype(int)
    seen = np.zeros((n, n, n), bool)
    t = q[known & solid]
    seen[t[:, 0], t[:, 1], t[:, 2]] = True
    grown = seen.copy()
    for a in range(3):
        for sh in (-1, 1):
            grown |= np.roll(seen, sh, a)
    return filled & ~grown[q[..., 0], q[..., 1], q[..., 2]]


# ---------------------------------------------------------------- sparkles
def glow(rgb):
    """a sparkle's pale yellow glow: red and green high together, blue below them but not gone (a gold mask, orange
    claws and green bodies are not glow)"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    ok = (np.minimum(r, g) > 170) & (b > 90) & (r >= g - 8)
    return np.where(ok, np.clip(np.minimum(r, g) - b, 0, 255), 0.0)


def kind(rgb):
    """0 the ground: white, a pale glow over it, a pale tint LaMa mixed there (bright, no channel low: a yellow or
    orange body is not ground; not bluish: a light blue one is not); 1 anything else the art paints; 2 the outline"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    ground = (rgb.max(-1) > 228) & (rgb.min(-1) > 110) & (b <= np.maximum(r, g) + 10)
    return np.where((b > r + 90) & (g > r + 50), 2, np.where(ground, 0, 1))


def _offsets(r, step):
    v = np.arange(-r, r + 1, step)
    yy, xx = np.meshgrid(v, v, indexing="ij")
    keep = (np.hypot(xx, yy) <= r) & ((yy > 0) | ((yy == 0) & (xx > 0)))      # half the disc: each pair once
    return xx[keep], yy[keep]


def find_centre(Y, known, box, r):
    """(cx, cy, score) of the most point-symmetric centre of the glow in box, or None: score is the mean glow
    difference of the pairs the print shows, over their mean glow (coarse 3 px grid, then 1 px round the best)"""
    h, w = Y.shape
    x0, y0, x1, y1 = box
    ox, oy = _offsets(r, 2)
    best = None
    grids = [(range(x0, x1, 3), range(y0, y1, 3))]
    for pass_no in range(2):
        if pass_no == 1:
            if best is None:
                return None
            grids = [(range(best[0] - 3, best[0] + 4), range(best[1] - 3, best[1] + 4))]
        for xs, ys in grids:
            for cy in ys:
                for cx in xs:
                    ax, ay, bx, by = cx + ox, cy + oy, cx - ox, cy - oy
                    ok = (ax >= 0) & (ax < w) & (ay >= 0) & (ay < h) & (bx >= 0) & (bx < w) & (by >= 0) & (by < h)
                    ax, ay, bx, by = ax[ok], ay[ok], bx[ok], by[ok]
                    both = known[ay, ax] & known[by, bx]
                    if both.sum() < 150:
                        continue
                    ya, yb = Y[ay, ax][both], Y[by, bx][both]
                    energy = float((ya + yb).mean())
                    if energy < GLOW * 0.6:
                        continue
                    score = float(np.abs(ya - yb).mean()) / max(energy, 1.0)
                    if best is None or score < best[2]:
                        best = (cx, cy, score)
    return best


def _glows(rgb, mask):
    """The print's glow and its pieces (dilated 5 px): (Y, lab, stats, touches the hole, glow px, sparkle-like). A
    piece is a sparkle's glow, not a pale body (Silvally's cream reads as glow), when it is not too big, it fades
    (its glow varies: a body is flat), and little of it lies along the outline (a body is drawn round with it)."""
    known = ~mask
    Y = glow(rgb) * known
    lit = (Y > GLOW) & known
    near = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(lit.astype(np.uint8), np.ones((5, 5), np.uint8)))
    touches = np.bincount(lab[near], minlength=n) > 0
    size = np.bincount(lab[lit], minlength=n)
    s1 = np.bincount(lab[lit], weights=Y[lit], minlength=n)
    s2 = np.bincount(lab[lit], weights=Y[lit] ** 2, minlength=n)
    mean = s1 / np.maximum(size, 1)
    cv = np.sqrt(np.maximum(s2 / np.maximum(size, 1) - mean ** 2, 0)) / np.maximum(mean, 1e-6)
    ol = cv2.dilate((_dist(rgb, outline_colour(rgb, known)) < TOL).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    along = np.bincount(lab[lit & ol], minlength=n) / np.maximum(size, 1)
    sparkly = (size <= GLOW_MAX_PX) & (cv >= GLOW_FADE) & (along < GLOW_ALONG)
    return Y, lab, stats, touches, size, sparkly


def sparkles(rgb, mask):
    """[(cx, cy, reach, score)]: the sparkles whose glow touches the hole, one each"""
    h, w = mask.shape
    known = ~mask
    Y, lab, stats, touches, size, sparkly = _glows(rgb, mask)
    found = []
    for i in range(1, len(size)):
        if not touches[i] or size[i] < GLOW_MIN or not sparkly[i]:
            continue
        x, y, bw, bh = stats[i, :4]
        r = int(min(R_MAX, max(bw, bh) * 0.75 + 10))
        best = find_centre(Y, known, (max(x - 10, 0), max(y - 10, 0), min(x + bw + 10, w), min(y + bh + 10, h)), r)
        if best is not None and best[2] <= SYM_MAX:
            found.append((best[0], best[1], r, best[2]))
    kept = []
    for f in sorted(found, key=lambda f: f[3]):         # one sparkle read twice (its glow in two pieces): once
        if all(np.hypot(f[0] - k[0], f[1] - k[1]) > 8 for k in kept):
            kept.append(f)
    return kept


def templates(rgb, mask):
    """[(RGB patch, glow patch, reach)]: the print's own small sparkles that show whole, away from the hole, the most
    symmetric first"""
    h, w = mask.shape
    known = ~mask
    Y, lab, stats, touches, size, sparkly = _glows(rgb, mask)
    out = []
    for i in range(1, len(size)):
        x, y, bw, bh = stats[i, :4]
        r = int(max(bw, bh) * 0.6 + 6)
        if touches[i] or size[i] < GLOW_MIN or r > TEMPLATE_R or not sparkly[i]:
            continue
        best = find_centre(Y, known, (max(x - 6, 0), max(y - 6, 0), min(x + bw + 6, w), min(y + bh + 6, h)), r)
        if best is None or best[2] > TEMPLATE_SYM:
            continue
        cx, cy = best[0], best[1]
        box = lambda q: np.s_[cy - q:cy + q + 1, cx - q:cx + q + 1]
        inside = lambda q: cx - q >= 0 and cy - q >= 0 and cx + q < w and cy + q < h and known[box(q)].all()
        if not inside(r):
            continue
        # the patch pasted reaches past the glow to the plain ground round it, when the print shows that clear
        big = int(r * TEMPLATE_MARGIN)
        q = big if inside(big) and (kind(rgb[box(big)]) == 0).mean() > 0.97 else r
        out.append((best[2], rgb[box(q)].copy(), Y[box(r)].copy(), r))
    return [t[1:] for t in sorted(out, key=lambda t: t[0])[:TEMPLATES]]


def matched(rgb, mask, placed, kinds=None):
    """[(cx, cy, RGB patch)]: glow at the hole that symmetry did not place (most of the sparkle hidden: a line of words
    over its middle), matched against the print's own whole sparkles (templates) at a few sizes, on the glow the print
    shows: the masked squared difference, over what no sparkle there would leave, must be small"""
    h, w = mask.shape
    known = ~mask
    kinds = templates(rgb, mask) if kinds is None else kinds
    if not kinds:
        return []
    Y, lab, stats, touches, size, sparkly = _glows(rgb, mask)
    K = known.astype(np.float32)
    KY, KY2 = K * Y, K * Y * Y
    found = []
    for i in range(1, len(size)):
        if not touches[i] or size[i] < GLOW_MIN // 3 or not sparkly[i]:
            continue
        x, y, bw, bh = stats[i, :4]
        if any(x - 8 <= p[0] <= x + bw + 8 and y - 8 <= p[1] <= y + bh + 8 for p in placed):
            continue
        best = None
        for patch, gp, r in kinds:
            for s in MATCH_SCALES:
                k = max(int(round(r * s)), 4)
                T = cv2.resize(gp, (2 * k + 1, 2 * k + 1), interpolation=cv2.INTER_AREA)
                kp = int(round(k * patch.shape[0] / gp.shape[0]))
                P = cv2.resize(patch, (2 * kp + 1, 2 * kp + 1), interpolation=cv2.INTER_AREA)
                x0, y0 = max(x - k, 0), max(y - k, 0)
                x1, y1 = min(x + bw + k, w), min(y + bh + k, h)
                sl = np.s_[max(y0 - k, 0):min(y1 + k, h), max(x0 - k, 0):min(x1 + k, w)]
                ox, oy = sl[1].start, sl[0].start
                corr = lambda img, ker: cv2.filter2D(img[sl], -1, ker, borderType=cv2.BORDER_CONSTANT)
                A = corr(KY2, np.ones_like(T))
                ssd = A - 2 * corr(KY, T) + corr(K, T * T)
                cover = corr(K, T * T) / max(float((T * T).sum()), 1.0)
                ratio = ssd / np.maximum(A, 1.0)
                ratio[cover < MATCH_COVER] = np.inf
                ratio[:max(y0 - oy, 0)] = np.inf
                ratio[y1 - oy:] = np.inf
                ratio[:, :max(x0 - ox, 0)] = np.inf
                ratio[:, x1 - ox:] = np.inf
                j = int(np.argmin(ratio))
                v = float(ratio.flat[j])
                if best is None or v < best[0]:
                    cy, cx = np.unravel_index(j, ratio.shape)
                    best = (v, cx + ox, cy + oy, P)
        if best is not None and best[0] <= MATCH_MAX:
            found.append(best)
    kept = []
    for f in sorted(found, key=lambda f: f[0]):
        if all(np.hypot(f[1] - k[1], f[2] - k[2]) > 8 for k in kept):
            kept.append(f)
    return [(int(cx), int(cy), P) for _, cx, cy, P in kept]


def paste_matched(out, mask, found):
    """each matched sparkle's patch over the hidden ground round it (what LaMa smudged there as pale glow goes; bodies
    and outlines stay), padded with the white ground its glow fades into and blended in radially (no square edge)"""
    out = out.copy()
    h, w = mask.shape
    for cx, cy, P in found:
        p = P.shape[0] // 2
        k = int(round(p * TEMPLATE_MARGIN))
        if k > p:                                    # past the patch: the white ground a sparkle's glow fades into
            yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
            wide = np.full((2 * k + 1, 2 * k + 1, 3), 255.0, np.float32)
            inner = np.clip((p - np.hypot(xx, yy)) / (0.3 * p), 0, 1)[k - p:k + p + 1, k - p:k + p + 1, None]
            wide[k - p:k + p + 1, k - p:k + p + 1] = P * inner + 255.0 * (1 - inner)
            P = wide
        y0, y1, x0, x1 = cy - k, cy + k + 1, cx - k, cx + k + 1
        py0, px0 = max(-y0, 0), max(-x0, 0)
        y0, x0, y1, x1 = max(y0, 0), max(x0, 0), min(y1, h), min(x1, w)
        patch = P[py0:py0 + y1 - y0, px0:px0 + x1 - x0]
        region = out[y0:y1, x0:x1, :3]
        put = mask[y0:y1, x0:x1] & (kind(region) == 0)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        radial = np.clip((k - np.hypot(xx - cx, yy - cy)) / (0.35 * k), 0, 1)
        soft = (np.clip(cv2.GaussianBlur(put.astype(np.float32), (0, 0), 1.2) * 1.6, 0, 1) * put * radial)[..., None]
        out[y0:y1, x0:x1, :3] = region * (1 - soft) + patch * soft
    return out


def complete_sparkles(out, scan, mask, found=None, loose=None):
    """out with the hidden ground of each sparkle that crosses the hole rebuilt from the sparkle itself: from its half
    turn (exact for a four-point star whose arms differ in length, its ring and glow), else a quarter turn (its arms
    still fall on arms, its ring and glow on themselves), else what the print shows at the same distance from its
    centre (its ring and glow, all round). Only ground for ground: what LaMa made a body or outline stays (a leg
    crossing it), and so does a sparkle over a body (its shading differs side to side). loose: pixels whose fill is
    nobody's guess (a blot filled from round it) taken as ground whatever their colour. Feathered into LaMa's fill."""
    rgb = scan[..., :3]
    out = out.copy()
    h, w = mask.shape
    known = ~mask
    ground = kind(rgb) == 0
    for cx, cy, r, _ in (sparkles(rgb, mask) if found is None else found):
        y0, y1, x0, x1 = max(cy - r, 0), min(cy + r + 1, h), max(cx - r, 0), min(cx + r + 1, w)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - cx, yy - cy)
        k = kind(out[y0:y1, x0:x1, :3])
        free = (k == 0) | ((k == 1) & (loose[y0:y1, x0:x1] if loose is not None else False))
        hidden = mask[y0:y1, x0:x1] & (d <= r) & free
        py, px = np.nonzero(hidden)
        if not len(py):
            continue
        py, px = py + y0, px + x0
        vx, vy = px - cx, py - cy
        src = np.zeros((len(py), 3), np.float32)
        have = np.zeros(len(py), bool)
        for rx, ry in ((-vx, -vy), (-vy, vx), (vy, -vx)):           # half turn, then the quarter turns
            qx, qy = cx + rx, cy + ry
            ok = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
            qx, qy = np.clip(qx, 0, w - 1), np.clip(qy, 0, h - 1)
            good = ok & known[qy, qx] & ground[qy, qx] & ~have
            src[good] = rgb[qy[good], qx[good]]
            have |= good
        if not have.all():                                          # all round: the median at that distance
            ring = known[y0:y1, x0:x1] & ground[y0:y1, x0:x1] & (d <= r)
            ri = np.round(d[ring]).astype(int)
            vals = rgb[y0:y1, x0:x1][ring]
            want = np.round(np.hypot(vx, vy)).astype(int)
            for rad in np.unique(want[~have]):
                at = ri == rad
                if at.sum() >= RING_MIN:
                    sel = ~have & (want == rad)
                    src[sel] = np.median(vals[at], 0)
                    have |= sel
        if not have.any():
            continue
        img = np.zeros((h, w, 3), np.float32)
        wgt = np.zeros((h, w), np.float32)
        img[py[have], px[have]] = src[have]
        wgt[py[have], px[have]] = 1.0
        soft = np.where(wgt > 0, np.clip(cv2.GaussianBlur(wgt, (0, 0), 1.2) * 1.6, 0, 1), 0)[..., None]
        out[..., :3] = out[..., :3] * (1 - soft) + img * soft
    return out


# ---------------------------------------------------------------- crisp edges
def stroke_alpha(st, mask, smooth=SMOOTH):
    """0..1: the snapped strokes as the print draws its outlines: their contour smoothed (wobbles and jaggies under
    about `smooth` px taken out), drawn at SS times the size and shrunk, so their edges are one clean anti-aliased px"""
    if not st.any():
        return np.zeros(st.shape, np.float32)
    h, w = st.shape
    soft = cv2.GaussianBlur(st.astype(np.float32), (0, 0), smooth) if smooth else st.astype(np.float32)
    big = cv2.resize(soft, (w * SS, h * SS), interpolation=cv2.INTER_LINEAR) >= 0.5
    a = cv2.resize(big.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    return a * mask


def clean_fringe(out, mask, a, col, known_outline, reach=FRINGE):
    """the hole's pixels within reach px outside an outline (the strokes drawn, and the print's own beside the hole):
    LaMa's soft halo round it; each takes the colour of the nearest pixel past that band, so the outline meets its
    ground in one step"""
    core = ((a >= 0.5) | known_outline).astype(np.uint8)
    if not core.any():
        return out
    d = cv2.distanceTransform(1 - core, cv2.DIST_L2, 3)
    band = mask & (d > 0) & (d <= reach) & (a < 0.5)
    if not band.any():
        return out
    rgb = out[..., :3]
    tinted = mask & (np.clip(1 - _dist(rgb, col) / 120.0, 0, 1) > FRINGE_TINT)
    far = (d > reach + 1) & ~tinted
    _, labels = cv2.distanceTransformWithLabels((~far).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(far)
    lut = np.zeros((labels.max() + 1, 3), np.float32)
    lut[1:len(ys) + 1] = rgb[ys, xs]
    out = out.copy()
    out[band, :3] = lut[labels[band]]
    return out


def _tinted_body(rgb, known, col, known_outline):
    """bool: pixels whose colour (Q bins, exact) the print paints in a tinted solid area of its own, off its outlines
    (a light blue body, Lucario's chest): at least BODY_PX of it"""
    u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    solid = (cv2.dilate(u8, k3).astype(int) - cv2.erode(u8, k3)).max(-1) < SOLID_SPREAD
    off = ~(cv2.dilate(known_outline.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    tint = np.clip(1 - _dist(rgb, col) / 120.0, 0, 1)
    body = known & solid & off & (tint > HAZE_TINT)
    n = 256 // Q
    q = np.clip(rgb // Q, 0, n - 1).astype(int)
    idx = (q[..., 0] * n + q[..., 1]) * n + q[..., 2]
    count = np.bincount(idx[body], minlength=n ** 3)
    return count[idx] >= BODY_PX


def resolve_haze(out, mask, st, col, known_outline):
    """(out, strokes): every pixel of the hole that carries the outline's tint (LaMa's soft halo round a stroke, a
    stroke painted at half strength), the strokes and colours the print paints solid apart (a light blue body), made
    one or the other: outline when its colour lies nearer the outline's than the clean colour beside it (the nearest
    untinted pixel off the outlines), else that clean colour"""
    rgb = out[..., :3]
    tint = np.clip(1 - _dist(rgb, col) / 120.0, 0, 1)
    lines = st | known_outline
    near_line = cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cand = mask & (tint > HAZE_TINT) & ~st & ~_tinted_body(out[..., :3], ~mask, col, known_outline)
    clean = (tint <= HAZE_TINT) & ~near_line
    if not cand.any() or not clean.any():
        return out, st
    _, labels = cv2.distanceTransformWithLabels((~clean).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(clean)
    lut = np.zeros((labels.max() + 1, 3), np.float32)
    lut[1:len(ys) + 1] = rgb[ys, xs]
    ground = lut[labels]
    line = cand & (_dist(rgb, col) < _dist(rgb, ground))
    out = out.copy()
    back = cand & ~line
    out[back, :3] = ground[back]
    return out, st | line


def clean_ground(out, mask, rgb):
    """LaMa's faint ghost of the words taken off (a few levels under white, in their shapes) taken out: a near-white
    neutral pixel of the hole whose nearest shown pixel is the print's white ground takes that white"""
    known = ~mask
    neutral = lambda a: (a.max(-1) - a.min(-1) < GROUND_SPREAD) & (a.min(-1) > GROUND_MIN)
    white = known & neutral(rgb) & (rgb.min(-1) >= 250)
    if not white.any():
        return out
    _, labels = cv2.distanceTransformWithLabels(known.astype(np.uint8) ^ 1, cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(known)
    lut_rgb = np.zeros((labels.max() + 1, 3), np.float32)
    lut_rgb[1:len(ys) + 1] = rgb[ys, xs]
    lut_white = np.zeros(labels.max() + 1, bool)
    lut_white[1:len(ys) + 1] = white[ys, xs]
    go = mask & neutral(out[..., :3]) & lut_white[labels]
    out = out.copy()
    out[go, :3] = lut_rgb[labels[go]]
    return out


def outline_layer(out, mask, st, col, known_outline, body=None):
    """(the fill with its outlines taken off, their alpha): each pixel of the hole that carries the outline's tint
    (a stroke, LaMa's halo round one, a stroke it painted at half strength; the print's own tinted solid colours
    apart) unmixed into the clean colour beside it (the nearest untinted pixel off the outlines) and how much outline
    it holds; that coverage, lightly smoothed, cut at a half at SS times the size and shrunk again: the outlines'
    shape with one anti-aliased px of edge, laid over clean ground (no hard step, no halo)"""
    rgb = out[..., :3]
    tint = np.clip(1 - _dist(rgb, col) / 120.0, 0, 1)
    near_line = cv2.dilate((st | known_outline).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    clean = (tint <= HAZE_TINT) & ~near_line
    cand = mask & (st | ((tint > HAZE_TINT) & ~_tinted_body(rgb, ~mask, col, known_outline)))
    if body is not None:
        cand &= ~body
    if not cand.any() or not clean.any():
        return out, stroke_alpha(st, mask)
    _, labels = cv2.distanceTransformWithLabels((~clean).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(clean)
    lut = np.zeros((labels.max() + 1, 3), np.float32)
    lut[1:len(ys) + 1] = rgb[ys, xs]
    ground = lut[labels]
    span = col - ground
    cov = np.clip(((rgb - ground) * span).sum(-1) / np.maximum((span * span).sum(-1), 1.0), 0, 1)
    cov = np.where(st, 1.0, cov) * cand
    cov = np.where(known_outline, 1.0, cov)                  # the print's own outline goes on into the hole
    h, w = mask.shape
    field = cv2.GaussianBlur(cov.astype(np.float32), (0, 0), SMOOTH * 0.7)
    big = cv2.resize(field, (w * SS, h * SS), interpolation=cv2.INTER_CUBIC) >= 0.5
    alpha = cv2.resize(big.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) * mask
    if body is not None:                     # a body of the outline's tint is no outline going on into the hole
        alpha *= ~body
    out = out.copy()
    under = cand | (alpha > 0)
    out[under, :3] = ground[under]
    return out, alpha


def _thin(img):
    """bool: the one-pixel middle lines of img's shapes (Zhang-Suen thinning)."""
    im = np.pad(img.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            P = im
            p2, p3, p4 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:]
            p5, p6, p7 = P[2:, 2:], P[2:, 1:-1], P[2:, :-2]
            p8, p9 = P[1:-1, :-2], P[:-2, :-2]
            ring = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
            b = sum(q.astype(np.int16) for q in ring[:8])
            a = sum(((ring[i] == 0) & (ring[i + 1] == 1)).astype(np.int16) for i in range(8))
            if step == 0:
                c = ((p2 & p4 & p6) == 0) & ((p4 & p6 & p8) == 0)
            else:
                c = ((p2 & p4 & p8) == 0) & ((p2 & p6 & p8) == 0)
            rm = (P[1:-1, 1:-1] == 1) & (b >= 2) & (b <= 6) & (a == 1) & c
            if rm.any():
                im[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            return im[1:-1, 1:-1].astype(bool)


_N8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _paths(skel):
    """The skeleton as paths between its ends and forks (and its closed loops): [N x 2 int arrays of (y, x)]."""
    k = np.ones((3, 3), np.float32)
    k[1, 1] = 0
    deg = cv2.filter2D(skel.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT).round().astype(int) * skel
    node = skel & (deg != 2)
    H, W = skel.shape
    seen = np.zeros_like(skel)
    out = []

    def nbrs(y, x):
        for dy, dx in _N8:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and skel[ny, nx]:
                yield ny, nx

    for y, x in zip(*np.nonzero(node)):
        for ny, nx in nbrs(y, x):
            if node[ny, nx]:
                if (ny, nx) > (y, x):
                    out.append(np.array([(y, x), (ny, nx)]))
                continue
            if seen[ny, nx]:
                continue
            path, prev, cur = [(y, x)], (y, x), (ny, nx)
            while True:
                path.append(cur)
                if node[cur]:
                    break
                seen[cur] = True
                nxt = None
                for q in nbrs(*cur):
                    if q != prev and (node[q] or not seen[q]):
                        nxt = q
                        if node[q]:
                            break
                if nxt is None:
                    break
                prev, cur = cur, nxt
            out.append(np.array(path))
    for y, x in zip(*np.nonzero(skel & ~node)):                  # loops without a fork
        if seen[y, x]:
            continue
        seen[y, x] = True
        path, cur = [(y, x)], (y, x)
        while True:
            nxt = next((q for q in nbrs(*cur) if not seen[q] and not node[q]), None)
            if nxt is None:
                break
            seen[nxt] = True
            path.append(nxt)
            cur = nxt
        if len(path) > 2:
            out.append(np.array(path + [path[0]]))
    return out


def _pruned(skel, spur):
    """the skeleton without its spurs (branches shorter than spur px from a fork to a free end): a ragged edge's
    twigs, which would split one line into short pieces."""
    skel = skel.copy()
    k = np.ones((3, 3), np.float32)
    k[1, 1] = 0
    for _ in range(2):
        deg = cv2.filter2D(skel.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT).round().astype(int)
        cut = False
        for path in _paths(skel):
            if len(path) > spur:
                continue
            d0, d1 = deg[tuple(path[0])], deg[tuple(path[-1])]
            if (d0 <= 1) != (d1 <= 1) and max(d0, d1) >= 3:
                tip = path[1:] if d1 <= 1 else path[:-1]
                skel[tip[:, 0], tip[:, 1]] = False
                cut = True
        if not cut:
            break
    return skel


def _smooth(path, sigma):
    """a path's points smoothed along it, its two ends kept where they meet the rest."""
    if len(path) < 5:
        return path.astype(np.float64)
    r = int(3 * sigma)
    t = np.arange(-r, r + 1)
    g = np.exp(-t ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    pad = np.vstack([np.repeat(path[:1], r, 0), path, np.repeat(path[-1:], r, 0)]).astype(np.float64)
    sm = np.column_stack([np.convolve(pad[:, i], g, mode="valid") for i in range(2)])
    ends = np.minimum(np.arange(len(path)), np.arange(len(path))[::-1])
    keep = np.clip(1 - ends / max(r, 1), 0, 1)[:, None]
    return sm * (1 - keep) + path * keep


def reink(out, a, mask, known_outline, col, body=None):
    """The hole's outlines drawn again (alpha HxW): each stroke of `a` (outline_layer's) followed along its middle
    line, the path smoothed (REINK_SMOOTH) and drawn at one width - the print's own where the stroke runs on out of
    the hole (each end's, eased between two), else its own median, within the print's usual widths - at SS times the
    size and shrunk: even and crisp, as the print draws them. Pieces too wide to be strokes (a body in the outline's
    colour) keep their alpha; LaMa's specks touching no outline of the print, and spurs off a stroke, go. Under the
    strokes old and new, the art is filled again smooth from beside them (outline_layer's nearest clean colour shows
    as beads once a stroke is thinner than LaMa's). -> (out, alpha)"""
    H, W = mask.shape
    band = cv2.dilate(mask.astype(np.uint8), np.ones((2 * REINK_BAND + 1,) * 2, np.uint8)) > 0
    shown = known_outline & band & ~mask
    lines = ((a >= 0.5) & mask) | shown
    if not (lines & mask).any():
        return out, a
    ys, xs = np.nonzero(band)
    y0, y1, x0, x1 = max(0, ys.min() - 2), min(H, ys.max() + 3), max(0, xs.min() - 2), min(W, xs.max() + 3)
    L, M, S = lines[y0:y1, x0:x1], mask[y0:y1, x0:x1], shown[y0:y1, x0:x1]
    n, lab, stats, _ = cv2.connectedComponentsWithStats((~L).astype(np.uint8), connectivity=4)
    pin = stats[:, cv2.CC_STAT_AREA] < REINK_PIN                 # pinholes in a line (its anti-aliased speckle):
    pin[0] = False                                               # filled, or its middle line runs in loops
    L = L | (pin[lab] & (lab > 0))
    S = S | (pin[lab] & (lab > 0) & ~M)
    dt = cv2.distanceTransform(L.astype(np.uint8), cv2.DIST_L2, 5)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(L.astype(np.uint8), connectivity=8)
    anchored = np.zeros(n, bool)
    anchored[np.unique(lab[S])] = True
    thick = np.zeros(n, bool)
    np.logical_or.at(thick, lab.ravel(), (dt > REINK_BODY).ravel())
    thick[0] = False
    speck = (lab > 0) & ~anchored[lab] & (stats[lab, cv2.CC_STAT_AREA] < REINK_SPECK)
    skel = _pruned(_thin(L & ~thick[lab]), REINK_TWIG)
    width = 2 * dt                                   # across the stroke, its edges' part-covered pixels counted
    k8 = np.ones((3, 3), np.float32)
    k8[1, 1] = 0
    deg = cv2.filter2D(skel.astype(np.float32), -1, k8, borderType=cv2.BORDER_CONSTANT).round().astype(int)
    sw = width[skel & S]
    lo, hi = (np.percentile(sw, 10), np.percentile(sw, 90)) if len(sw) > 20 else (3.0, 8.0)
    canvas = np.zeros(((y1 - y0) * SS, (x1 - x0) * SS), np.uint8)
    ns, slab = cv2.connectedComponents(skel.astype(np.uint8), connectivity=8)
    held = np.bincount(slab[skel & M], minlength=ns)         # a stroke's length inside the hole, all its paths
    taken = np.zeros(n, bool)                                # the line pieces drawn again
    for path in _paths(skel):
        py, px = path[:, 0], path[:, 1]
        inside = M[py, px]
        if not inside.any() or speck[py, px].all():
            continue
        if held[slab[py[0], px[0]]] < REINK_RUN:
            continue                                 # short: a letter across an outline, LaMa's own is near enough
        free = [deg[py[i], px[i]] <= 1 and inside[i] for i in (0, -1)]
        if any(free) and not all(free) and not S[py, px].any() and len(path) < REINK_SPUR:
            continue                                 # a spur: a short branch off a stroke ending in the hole
        wid = width[py, px]
        w = np.full(len(path), float(np.clip(np.median(wid[inside]), lo, hi)))
        ends = []
        for i in (0, len(path) - 1):
            near = ~inside & (np.abs(np.arange(len(path)) - i) <= 20)
            if not inside[i] and near.any():
                ends.append(float(np.mean(wid[near])))
        if len(ends) == 1:
            w[:] = ends[0]
        elif len(ends) == 2:
            t = np.linspace(0, 1, len(path))
            w = ends[0] + (ends[1] - ends[0]) * (t * t * (3 - 2 * t))
        j = np.arange(len(path))
        for cross in np.nonzero(np.diff(inside.astype(int)))[0]:       # where it leaves the print's own line
            o = cross if not inside[cross] else cross + 1
            there = ~inside & (np.abs(j - o) <= 3)
            local = float(np.mean(wid[there]))
            ease = np.clip(1 - np.abs(j - o) / REINK_EASE, 0, 1)
            ease = ease * ease * (3 - 2 * ease)
            w = w * (1 - ease) + local * ease
        taken[lab[py, px]] = True
        sm = _smooth(path, REINK_SMOOTH)
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(sm, axis=0).T))]
        k = max(2, int(run[-1] / 0.25) + 1)
        tt = np.linspace(0, run[-1], k)
        yy, xx, ww = np.interp(tt, run, sm[:, 0]), np.interp(tt, run, sm[:, 1]), np.interp(tt, run, w)
        for y, x, r in zip(yy, xx, ww / 2):
            if r > 0.3:
                cv2.circle(canvas, (int(round(((x + 0.5) * SS - 0.5) * 4)), int(round(((y + 0.5) * SS - 0.5) * 4))),
                           int(round(r * SS * 4)), 255, -1, cv2.LINE_8, shift=2)
    drawn = cv2.resize(canvas.astype(np.float32) / 255, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    taken[0] = False
    redo = taken[lab] & ~thick[lab] & M
    zone = cv2.dilate(redo.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    sub = a[y0:y1, x0:x1]
    new = np.where(M, np.where(zone, drawn, np.maximum(sub, drawn)), sub)
    under = M & ((sub > 0.02) | (new > 0.02))
    halo = np.ones((2 * REINK_HALO + 1,) * 2, np.uint8)
    under |= M & (cv2.dilate(under.astype(np.uint8), halo) > 0)   # LaMa's soft edge beside them, a few px out
    near = cv2.dilate(under.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    hazy = M & near & (np.clip(1 - _dist(out[y0:y1, x0:x1, :3], col) / 120.0, 0, 1) > HAZE_TINT)
    if body is not None:
        hazy &= ~body[y0:y1, x0:x1]
    under |= hazy                            # LaMa's haze beside them is no colour to fill from either
    if under.any():
        u8 = np.clip(out[y0:y1, x0:x1, :3], 0, 255).astype(np.uint8)
        smooth = cv2.inpaint(u8, under.astype(np.uint8), 3, cv2.INPAINT_TELEA).astype(np.float32)
        out = out.copy()
        out[y0:y1, x0:x1, :3][under] = smooth[under]
    alpha = a.copy()
    alpha[y0:y1, x0:x1] = new
    return out, alpha


def deghost(out, mask, a, known_outline):
    """The words' ghost taken out: LaMa fills a letter-sized hole in a coloured body a few levels off the colour round
    it, in the letter's shape (and shock would sharpen that into the letter). Where the hole is thin (within
    GHOST_REACH px of shown art), off the outlines, and LaMa's colour differs from a smooth fill from round it
    (Telea) by less than GHOST_MAX, the smooth fill stands; what LaMa draws (an edge, a sparkle) differs more and
    stays."""
    hole = mask.astype(np.uint8)
    u8 = np.clip(out[..., :3], 0, 255).astype(np.uint8)
    smooth = cv2.inpaint(u8, hole, 3, cv2.INPAINT_TELEA).astype(np.float32)
    thin = cv2.distanceTransform(hole, cv2.DIST_L2, 3) <= GHOST_REACH
    k = np.ones((2 * GHOST_LINES + 1,) * 2, np.uint8)
    shown = known_outline.astype(np.uint8)              # its outlines, not a body in their colour (Gardevoir's arm)
    wide = cv2.dilate(cv2.erode(shown, k), k) > 0
    lines = cv2.dilate(((a > 0.02) | (known_outline & ~wide)).astype(np.uint8), k) > 0
    go = mask & thin & ~lines & (_dist(out[..., :3], smooth) < GHOST_MAX)
    out = out.copy()
    out[go, :3] = smooth[go]
    return out


def shock(out, mask, keep):
    """Edges LaMa blurs made steps again (a shock filter, anti-aliased): across an edge (where the luminance,
    smoothed SHOCK_SIGMA, changes fast) each pixel takes the light or the dark colour round it (the lightest and
    darkest of a median-filtered 5x5), by which side of the edge's line it lies on (the smoothed luminance's
    Laplacian over its gradient: about the px to the line), half and half on it. Weighed in by the edge's strength,
    so shading stays; only in the hole off `keep`. Colours come from the fill's own, next to them."""
    out = out.copy()
    rgb = out[..., :3]
    w8 = np.array([0.299, 0.587, 0.114], np.float32)
    lum = rgb @ w8
    g = cv2.GaussianBlur(lum, (0, 0), SHOCK_SIGMA)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=1)
    lx, ly = cv2.Sobel(lap, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(lap, cv2.CV_32F, 0, 1) / 8
    side = lap / np.maximum(np.hypot(lx, ly), 1e-3)              # signed px to the edge's line (light side < 0)
    t = np.clip(0.5 - side, 0, 1)[..., None]                    # 1 on the light side, 0 on the dark
    med = cv2.medianBlur(np.clip(rgb, 0, 255).astype(np.uint8), 3).astype(np.float32)
    mlum = med @ w8
    h, w = lum.shape
    r = 2
    pad, lpad = np.pad(med, ((r, r), (r, r), (0, 0)), mode="edge"), np.pad(mlum, r, mode="edge")
    shifts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    lums = np.stack([lpad[r + dy:r + dy + h, r + dx:r + dx + w] for dy, dx in shifts])
    cols = np.stack([pad[r + dy:r + dy + h, r + dx:r + dx + w] for dy, dx in shifts])
    take = lambda idx: np.take_along_axis(cols, idx[None, ..., None].repeat(3, -1), 0)[0]
    hi, lo = take(lums.argmax(0)), take(lums.argmin(0))
    new = lo + (hi - lo) * t
    edge = np.hypot(gx, gy)
    contrast = lums.max(0) - lums.min(0)
    s_ = np.clip((edge - SHOCK_EDGE) / SHOCK_EDGE, 0, 1) * np.clip((contrast - SHOCK_CONTRAST) / SHOCK_CONTRAST, 0, 1)
    s_ = (s_ * (mask & ~keep))[..., None]
    out[..., :3] = rgb * (1 - s_) + new * s_
    return out


# ---------------------------------------------------------------- the fill
CRISP = ("smooth", "haze", "body", "reink", "deghost", "shock", "ground")


def fill(rgba, mask, lama=inpaint.inpaint, crisp=CRISP, guide=None):
    """rgba (HxWx4 float) with the mask's pixels filled (only those change). crisp: the edge steps taken (stroke_alpha's
    smoothing, outline_layer, tint_inside, reink, deghost, shock, clean_ground; clean_fringe is an older halo step,
    off by default). guide: (RGB
    HxWx3, bool HxW) the art a reference print shows under part of the hole (shinytwin.guide): those pixels are set
    from it before LaMa fills the rest round them. -> float32 RGBA"""
    rgba = np.asarray(rgba, np.float32)
    mask = np.asarray(mask, bool)
    if not mask.any():
        return rgba.copy()
    rgb, known = rgba[..., :3], ~mask
    col = outline_colour(rgb, known)
    if guide is not None and (guide[1] & mask).any():
        prior, sure = guide[0], guide[1] & mask
        base = rgba.copy()
        base[sure, :3] = prior[sure]
        out = lama(base, mask & ~sure) if (mask & ~sure).any() else base
    else:
        out = lama(rgba, mask)
    st = strokes(out[..., :3], mask, col, (_dist(rgb, col) < TOL) & known)
    body = tint_inside(rgb, mask, col) if "body" in crisp else None
    if body is not None:
        st &= ~body
    a = stroke_alpha(st, mask, SMOOTH if "smooth" in crisp else 0)
    lay = lambda img: img[..., :3] * (1 - a[..., None]) + col * a[..., None]
    out[..., :3] = lay(out)
    redo = alien(out[..., :3], known, mask)
    if haze_ok(rgb, known, col):
        redo |= half_cyan(out[..., :3], col)
    redo &= mask & ~(cv2.dilate(st.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if body is not None:
        redo &= ~body
    redo = cv2.morphologyEx(redo.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    redo = (cv2.dilate(redo.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & mask & (a < 0.5)
    left = np.zeros_like(mask)
    if redo.any():
        out = lama(out, redo)
        left = alien(out[..., :3], known, redo)        # LaMa paints the same blot again from the same context:
        if left.any():                                 # filled from round it instead
            left = (cv2.dilate(left.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & redo
            u8 = np.clip(out[..., :3], 0, 255).astype(np.uint8)
            out[left, :3] = cv2.inpaint(u8, left.astype(np.uint8), 4, cv2.INPAINT_TELEA)[left]
    found = sparkles(rgb, mask)
    out = complete_sparkles(out, rgba, mask, found, loose=left)
    out = paste_matched(out, mask, matched(rgb, mask, [(f[0], f[1]) for f in found]))
    if "haze" in crisp:
        out, a = outline_layer(out, mask, st, col, (_dist(rgb, col) < TOL) & known, body)
    if "reink" in crisp:
        out, a = reink(out, a, mask, (_dist(rgb, col) < TOL) & known, col, body)
    if "deghost" in crisp:
        out = deghost(out, mask, a, (_dist(rgb, col) < TOL) & known)
    if "shock" in crisp:
        out = shock(out, mask, cv2.dilate((a > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if "ground" in crisp:
        out = clean_ground(out, mask, rgb)
    if "fringe" in crisp:
        out = clean_fringe(out, mask, a, col, (_dist(rgb, col) < TOL) & known)
    out[..., :3] = lay(out)
    out[~mask] = rgba[~mask]
    return out
