"""The Mega ex frame (megaex.frame_of) with its typed parts rebuilt clean: for a card set on it whole (a GX made ex).

megaex.frame_of reads the frame off the Mega ex Double Rares per pixel, where they agree. Their splashes and their own
words cover much of the name bar and the glitter band on every print, so there it is filled from round about, which
leaves smears where the names were, blotches in the HP area, splash colours in the band and holes where a type has
few prints (Lightning). Here those parts are made again from what the prints show of them:
- where each part lies, as a share of the pixel (soft at the frame pieces' anti-aliased edges): the glitter band (the
  weakness row's and the footer's, and the strip left of the panel) is the part the prints' white plates leave dark
  (it prints no foil; the pieces over it do): the median plate over every print, between BAND_PLATE and
  PIECE_PLATE; the name bar is megaretype.bar_alpha's (the slope of the prints' colours on their bar fits), its
  holes closed;
- what colour it is: for each type and part, a smooth field (a tensor-product spline, penalised: PSPLINE) fitted to
  every pixel of the type's prints that shows the part (no print of their own over it: name, HP, logo, the weakness
  row's words, values and icons, the footer; no splash: fitted twice, what lies far off the first fit left out);
- its grain: the prints' own (the fit's residual) is not the same from print to print, so it is made: white noise
  blurred to the prints' fine grain (GRAIN_FINE) and a softer mottling (GRAIN_COARSE), each scaled to what the
  type's prints show (robust spread of the residual), the same seed for a type every time;
- the border (and the tab's corner of it) from the median over every print: it is the same dark silver on all, and
  the few prints a layout has leave splash colours in the per-layout read; where the Mega badge lies over it, from the
  border just above and below.
The frame pieces (tab, swoosh, under-bar, window bar, the weakness row's rules, the rule box) stay megaex.frame_of's.
Fairy is Psychic's made Fairy's (fairy.colour), as megaex does.
"""
import functools
import warnings
import zlib

import cv2
import numpy as np

from . import cache, megaex, megaretype
from .imaging import dilate, drop_small, fill_holes, load_rgba, save_rgba

W, H = 733, 1024
VERSION = 44
BAND_PLATE = 34.0                            # white plate: the glitter band's (no foil; the pieces': foil)
PLATE_Q, PIECE_REACH = 10, 4                 # the plates' percentile read; px round a pixel its piece's plate is read
ICON_BOX = 17                                # half side of a weakness-row icon slot's box
RULE_RECT = (240, 900, 727, 1000)            # x0, y0, x1, y1 round the rule box
ALIKE = 24                                   # RGB levels: a pixel every type's frame has within this is the frame's
ALIKE_PRINTS = 25                            # ... where the prints' own spread is under this
BAND_ZONE = (28, 500, 705, 1000)             # x0, y0, x1, y1: the band and the strip left of the panel lie in here
BAR_ZONE = (0, 0, W, 100)
BAR_INTERIOR = 3                             # px in from a bar part's edge where it is all bar
REGIONS = {                                  # x0, y0, x1, y1 boxes of the parts' fits; the strip's runs on into the
    "bar": (28, 20, 520, 100), "hp": (480, 20, 705, 100),    # band (JOIN: the two are blended there, one glitter)
    "band": (28, 872, 705, 1000), "strip": (28, 500, 46, 900)}
JOIN = (872, 892)                            # rows the strip's colour gives way to the band's over
# px between knots, x and y. The HP area: wide (its prints show their art faintly through it; the area is even).
KNOTS = {"bar": (32, 10), "hp": (90, 40), "band": (32, 10), "strip": (8, 40)}
PSPLINE = 3.0                                # second-difference penalty weight
TRIM = 3.0                                   # a pixel past this many robust spreads off the first fit is left out
GRAIN_FINE, GRAIN_COARSE = 0.65, 4.0         # px: the blur of the noise for the grain and for the mottling
COARSE_SHARE = 0.6                           # the mottling's share of the residual's coarse spread
PRINT_GROW = 4                               # px round a print's own words and icons left out of the fit
ROW_SLOTS = (megaex.ROW_VALUES + megaex.ROW_LABELS)
BADGE_ROWS = (92, 143)                       # the badge over the border, right: rows filled from above and below
TAB_ROWS, TAB_OFF, TAB_SAT = (14, 72), 20, 0.15   # the tab's rows over the border; how far off the border, how grey
BORDER_SAT = 0.12                            # HSV saturation under which a print's border pixel is the border
BORDER_GREY = (50, 170)                      # ... and the levels its grey lies within (it prints 80-140)
BORDER_SMOOTH = 2.5                          # px
BAR_TOP = 29                                 # the name bar's first row: above it, the border (and pieces over it)


def _asset(name):
    return cache.path(f"megaclean-v{VERSION}", name)


# ---------------------------------------------------------------- the prints
@functools.lru_cache(maxsize=1)
def _prints():
    """((card_id, type, layout name, rgb uint8, plate uint8), ...) of the Mega ex Double Rares."""
    out = []
    for c, t, st in megaex.sources():
        try:
            rgb, plate, _ = megaretype.layers(c)
        except Exception:                        # noqa: BLE001 - a print without its plate is left out
            continue
        lay = "basic" if st == 0 else "staged"
        out.append((c, t, lay, np.clip(rgb, 0, 255).astype(np.uint8), np.clip(plate, 0, 255).astype(np.uint8)))
    return tuple(out)


def _median(what, q=50):
    """The per-pixel median (q: another percentile) over every print of "rgb" or "plate" (cached)."""
    path = _asset(f"median-{what}" + ("" if q == 50 else f"-p{q}") + ".png")
    if path.exists():
        img = load_rgba(path)
        return img[..., :3] if what == "rgb" else img[..., 0]
    stack = np.stack([p[3] if what == "rgb" else p[4] for p in _prints()])
    med = np.percentile(stack, q, axis=0).astype(np.float32)
    save_rgba(np.dstack([med, np.full(med.shape[:2], 255.0)]) if what == "rgb"
              else np.dstack([med, med, med, np.full(med.shape, 255.0)]), path)
    return med


# ---------------------------------------------------------------- where the parts lie
@functools.lru_cache(maxsize=1)
def band_share():
    """HxW 0..1: how much of each pixel is the glitter band (or the strip left of the panel): where the prints' plates
    are dark (a low percentile, PLATE_Q: a print's own foil words, icons and splashes lie on the band only on some
    prints), between the band's plate and the piece's beside it (the pieces' plates differ: the rule box's pill 137,
    the rules 185). In the boxes where every print sets its own (the weakness row's words, values and icons, the
    footer), what the band encloses is band (they are set again over it)."""
    plate = _median("plate", PLATE_Q)
    piece = np.maximum(cv2.dilate(plate, np.ones((2 * PIECE_REACH + 1,) * 2, np.uint8)), BAND_PLATE + 40)
    share = np.clip((piece - plate) / (piece - BAND_PLATE), 0, 1)
    x0, y0, x1, y1 = BAND_ZONE
    out = np.zeros((H, W), np.float32)
    out[y0:y1, x0:x1] = share[y0:y1, x0:x1]
    out[:, :x0] = 0
    yy, xx = np.mgrid[:H, :W]
    slots = [(round(x - ICON_BOX), round(megaex.compose.ROW_Y - ICON_BOX), round(x + ICON_BOX),
              round(megaex.compose.ROW_Y + ICON_BOX))
             for x in [megaex.compose.WEAK_ICON_X, megaex.compose.RES_ICON_X] + list(megaex.RETREAT_XS)]
    for bx0, by0, bx1, by1 in ROW_SLOTS + [megaex.FOOT_PRINT] + slots:
        crop = out[by0:by1, bx0:bx1]
        band = crop > 0.5
        filled = fill_holes(band)
        crop[filled & ~band] = 1.0
    # the rule box's black label prints no foil either: it is the dark parts the box's (foil) rim encloses
    n, labels, stats, _ = cv2.connectedComponentsWithStats((out > 0.3).astype(np.uint8), connectivity=4)
    rx0, ry0, rx1, ry1 = RULE_RECT
    inside = [i for i in range(1, n) if stats[i, 0] >= rx0 and stats[i, 1] >= ry0
              and stats[i, 0] + stats[i, 2] <= rx1 and stats[i, 1] + stats[i, 3] <= ry1]
    dropped = np.isin(labels, inside)
    kept = (labels > 0) & ~dropped
    out[dilate(dropped, 2) & ~dilate(kept, 1)] = 0
    out[type_alike()] = 0                # what every type prints alike is the frame's, never band
    return out


@functools.lru_cache(maxsize=1)
def print_spread():
    """HxW: the median absolute spread (max over channels) of every Mega ex print about their median (cached)."""
    path = _asset("spread.png")
    if path.exists():
        return load_rgba(path)[..., 0]
    stack = np.stack([p[3] for p in _prints()]).astype(np.float32)
    med = np.median(stack, 0)
    spread = np.median(np.abs(stack - med), 0).max(-1).astype(np.float32)
    v = np.clip(spread, 0, 255)
    save_rgba(np.dstack([v, v, v, np.full_like(v, 255)]), path)
    return spread


@functools.lru_cache(maxsize=1)
def type_alike():
    """bool HxW: the pixels megaex.frame_of has the same on every printed type (each channel within ALIKE of the
    others): the frame's own pieces (the rule box, its label and pill, the rules, the band's swoosh). The band's
    colour is its type's; a pixel the types share is not band (the plates alone leave the rule box's label, dark on
    them like the band, half band)."""
    path = _asset("alike.png")
    if path.exists():
        return load_rgba(path)[..., 0] > 127
    frames = np.stack([megaex.frame_of(t, 0, (), "b")[0] for t in megaex.TYPES])
    alike = (frames.max(0) - frames.min(0)).max(-1) < ALIKE
    # ... and the prints agree on it: frame_of's reading of a pixel the prints do not agree on (their splashes) is the
    # same on every type too, and is no frame (red junk where the band wraps round the weakness row's rule's end)
    alike &= print_spread() < ALIKE_PRINTS
    v = alike.astype(np.float32) * 255
    save_rgba(np.dstack([v, v, v, np.full_like(v, 255)]), path)
    return alike


@functools.lru_cache(maxsize=2)
def bar_share(layout):
    """HxW 0..1: how much of each pixel is the name bar (layout "basic" or "staged"): bar_alpha, its holes closed (the
    references' print and its rim): all bar BAR_INTERIOR px in from its edge."""
    a = megaretype.bar_alpha(layout).astype(np.float32)
    region = fill_holes(a > 0.5)
    interior = cv2.erode(region.astype(np.uint8), np.ones((2 * BAR_INTERIOR + 1,) * 2, np.uint8)) > 0
    out = np.where(interior, 1.0, a).astype(np.float32)
    out[BAR_ZONE[3]:] = 0
    return out


def region_of(name):
    m = np.zeros((H, W), bool)
    x0, y0, x1, y1 = REGIONS[name]
    m[y0:y1, x0:x1] = True
    return m


HP_SPLIT = 480                               # x: a name-bar part whose middle lies right of this is the HP area's
EDGE_SMOOTH, EDGE_AA = 1.0, 0.5              # px


@functools.lru_cache(maxsize=2)
def parts(layout):
    """{part: HxW 0..1 share} for a layout ("basic" / "staged"): the name bar left of the swoosh ("bar", the bit
    under the tab's sweep too), the HP area right of it ("hp"), the glitter band ("band") and the strip left of the
    panel ("strip"). The bar's parts are told apart by their pieces (bar_share's components): the swoosh runs
    slanted between them."""
    share = bar_share(layout)
    n, labels, stats, cents = cv2.connectedComponentsWithStats((share > 0.5).astype(np.uint8), connectivity=4)
    bar, hp = np.zeros((H, W), bool), np.zeros((H, W), bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 40:
            continue
        (hp if cents[i][0] > HP_SPLIT else bar)[labels == i] = True
    near_bar, near_hp = dilate(bar, 2), dilate(hp, 2)
    band = band_share()
    x0, y0, x1, _ = REGIONS["strip"]
    strip = np.zeros((H, W), np.float32)
    strip[y0:, x0:x1] = np.clip((JOIN[1] - np.arange(y0, H)) / (JOIN[1] - JOIN[0]), 0, 1)[:, None]
    either = region_of("band") | (strip > 0)
    yy, xx = np.mgrid[:H, :W]
    icon = np.clip(megaex.ICON[2] + 0.5 - np.hypot(xx - megaex.ICON[0], yy - megaex.ICON[1]), 0, 1)
    return {"bar": _even(share * (near_bar & ~near_hp)), "hp": _even(share * near_hp) * (1 - icon),   # the icon: the
            "band": band * either * (1 - strip), "strip": band * strip}                        # prints' own


def _even(share):
    """A part's share with even edges: bar_alpha is a fit, its edge pixels scatter (a row half in, half out, holes):
    the share smoothed EDGE_SMOOTH px, held at 0.5, closed and opened, then anti-aliased EDGE_AA px."""
    region = cv2.GaussianBlur(share.astype(np.float32), (0, 0), EDGE_SMOOTH) > 0.5
    k = np.ones((3, 3), np.uint8)
    region = fill_holes(cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0)
    region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    return cv2.GaussianBlur(region.astype(np.float32), (0, 0), EDGE_AA)


# ---------------------------------------------------------------- the fields
def _basis(v, lo, hi, step):
    """Uniform cubic B-spline basis (len(v) x k), knots step apart from lo - step to hi + step."""
    n = int(np.ceil((hi - lo) / step))
    centres = lo + step * np.arange(-1, n + 2)
    u = np.abs((np.asarray(v, np.float64)[:, None] - centres[None, :]) / step)
    return np.where(u < 1, (4 - 6 * u ** 2 + 3 * u ** 3) / 6, np.where(u < 2, (2 - u) ** 3 / 6, 0.0))


def _design(xs, ys, name):
    x0, y0, x1, y1 = REGIONS[name]
    sx, sy = KNOTS[name]
    bx, by = _basis(xs, x0, x1, sx), _basis(ys, y0, y1, sy)
    return (bx[:, :, None] * by[:, None, :]).reshape(len(xs), -1), bx.shape[1], by.shape[1]


def _penalty(kx, ky):
    def d2(k):
        d = np.zeros((max(k - 2, 0), k))
        for i in range(k - 2):
            d[i, i:i + 3] = (1, -2, 1)
        return d.T @ d
    return np.kron(d2(kx), np.eye(ky)) + np.kron(np.eye(kx), d2(ky))


def _solve(a, p, v, keep):
    lhs = a[keep].T @ a[keep] + PSPLINE * len(np.nonzero(keep)[0]) / a.shape[1] * 1e-3 * p
    return np.linalg.solve(lhs + 1e-6 * np.eye(lhs.shape[0]), a[keep].T @ v[keep])


def _free(c, t, lay, rgb, plate, name):
    """bool HxW: the print's pixels that show the part (none of its own print, its icons or the frame's pieces)."""
    from . import modern
    if name in ("bar", "hp"):
        share = parts(lay)[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cover = megaretype._source_cover(c) > 0.05
        icon = megaretype._icon_cover(megaretype.ICON_DISC[2] + 3) > 0
        own = dilate(cover, PRINT_GROW + modern.REACH) | icon
        return (share > 0.98) & ~own
    share = band_share()
    own = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in ROW_SLOTS + [megaex.FOOT_PRINT, megaex.COPYRIGHT]:
        own[y0:y1, x0:x1] = True
    yy, xx = np.mgrid[:H, :W]
    for x in [megaex.compose.WEAK_ICON_X, megaex.compose.RES_ICON_X] + list(megaex.RETREAT_XS):
        own |= np.hypot(xx - x, yy - megaex.compose.ROW_Y) < megaex.ROW_ICON_R + megaex.ROW_ICON_CLEAR + 2
    return (share > 0.98) & (plate < BAND_PLATE + 30) & ~own & region_of(name)


def rebuild():
    """Take the cached fits and frames off (after a change to this module's reading of the prints)."""
    import shutil
    shutil.rmtree(_asset("x").parent, ignore_errors=True)


def fit(type_name, name):
    """(coefficients 3 x k, (kx, ky), robust residual spread per channel (fine, coarse)) of the part's field for a
    printed type (cached)."""
    path = _asset(f"field-{type_name}-{name}.npz")
    if path.exists():
        d = np.load(path)
        return d["coef"], tuple(d["shape"]), d["spread"]
    xs, ys, vs = [], [], []
    for c, t, lay, rgb, plate in _prints():
        if t != type_name:
            continue
        free = _free(c, t, lay, rgb, plate, name)
        yy, xx = np.nonzero(free)
        xs.append(xx), ys.append(yy), vs.append(rgb[yy, xx].astype(np.float64))
    xs, ys, vs = np.concatenate(xs), np.concatenate(ys), np.concatenate(vs)
    if len(xs) < 200:
        raise SystemExit(f"{type_name} {name}: too few pixels of its prints show it ({len(xs)})")
    a, kx, ky = _design(xs, ys, name)
    p = _penalty(kx, ky)
    keep = np.ones(len(xs), bool)
    for _ in range(3):
        coef = _solve(a, p, vs, keep)
        res = vs - a @ coef
        spread = 1.4826 * np.median(np.abs(res[keep]), axis=0) + 0.5
        keep = (np.abs(res) < TRIM * spread).all(1)
    coef = _solve(a, p, vs, keep)
    res = vs - a @ coef
    fine = 1.4826 * np.median(np.abs(res[keep]), axis=0)
    # the mottling: the residual averaged over a few px (prints differ there too)
    img = np.zeros((H, W, 3), np.float64)
    cnt = np.zeros((H, W), np.float64)
    np.add.at(img, (ys[keep], xs[keep]), res[keep])
    np.add.at(cnt, (ys[keep], xs[keep]), 1)
    num = cv2.GaussianBlur(img.astype(np.float32), (0, 0), GRAIN_COARSE)
    den = cv2.GaussianBlur(cnt.astype(np.float32), (0, 0), GRAIN_COARSE)
    seen = den > 0.5
    coarse = np.std((num / np.maximum(den, 1e-6)[..., None])[seen], axis=0) if seen.any() else np.zeros(3)
    spread = np.stack([fine, coarse]).astype(np.float32)
    np.savez(path, coef=coef.T.astype(np.float32), shape=np.array([kx, ky]), spread=spread)
    return coef.T.astype(np.float32), (kx, ky), spread


def field(type_name, name):
    """HxWx3 of the part's smooth field over its region (zero elsewhere), for any type (Fairy: Psychic's made
    Fairy's)."""
    base = megaretype.DERIVED.get(type_name, type_name)
    coef, _, _ = fit(base, name)
    out = np.zeros((H, W, 3), np.float32)
    x0, y0, x1, y1 = REGIONS[name]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    a, _, _ = _design(xx.ravel(), yy.ravel(), name)
    out[y0:y1, x0:x1] = (a @ coef.T).reshape(y1 - y0, x1 - x0, 3)
    if type_name in megaretype.DERIVED:
        from . import fairy
        out[y0:y1, x0:x1] = fairy.colour(out[y0:y1, x0:x1])
    return out


def grain(type_name, name):
    """HxWx3 of made grain over the part's region: fine noise and mottling at the type's prints' spreads."""
    if name == "hp":                # the prints' HP area is a smooth tint (their art faintly through it): no grain
        return np.zeros((H, W, 3), np.float32)
    base = megaretype.DERIVED.get(type_name, type_name)
    _, _, spread = fit(base, name)
    seed = zlib.crc32(f"{base}/{name}/{VERSION}".encode())
    rng = np.random.default_rng(seed)
    out = np.zeros((H, W, 3), np.float32)
    for sigma, amount in ((GRAIN_FINE, spread[0]), (GRAIN_COARSE, spread[1] * COARSE_SHARE)):
        noise = rng.standard_normal((H, W)).astype(np.float32)        # one noise for the three channels: grain
        noise = cv2.GaussianBlur(noise, (0, 0), sigma)                  # brightens and darkens all of them together
        noise /= max(float(noise.std()), 1e-6)
        out += noise[..., None] * amount[None, None, :]
    return out * region_of(name)[..., None]


# ---------------------------------------------------------------- the border
@functools.lru_cache(maxsize=2)
def neutral_border(layout):
    """HxWx3: the border as the layout's prints ("basic" / "staged") show it where they show it grey (saturation under
    BORDER_SAT: a splash over it is coloured), their median; where none does, from the grey round it (normalised blur).
    Per layout: the Stage ring reaches into the left border, and a Basic's prints show it nowhere (a median over all
    printed the ring's arc down a Basic's border)."""
    path = _asset(f"border-{layout}.png")
    if path.exists():
        return load_rgba(path)[..., :3]
    from .imaging import hsv
    stack = np.stack([p[3] for p in _prints() if p[2] == layout]).astype(np.float32)
    grey = np.stack([(hsv(c)[1] < BORDER_SAT) & (c.mean(-1) > BORDER_GREY[0]) & (c.mean(-1) < BORDER_GREY[1])
                     for c in stack])                # white or black art is grey too: not the border's dark grey
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(grey[..., None], stack, np.nan), 0)
    known = ~np.isnan(med[..., 0])
    med = _spread(np.nan_to_num(med).astype(np.float32), known, 3.0)
    # the border prints a smooth grey (lit down its middle): what few prints show it at a pixel leaves steps of a level
    # or two; it is smoothed within the border (the art window's side of it apart)
    zone = np.zeros((H, W), np.float32)
    zone[:, :megaex.BORDER_L] = 1
    zone[:, megaex.BORDER_R:] = 1
    zone[:BAR_TOP] = 1
    zone[megaex.COPYRIGHT[1] - 3:] = 1
    x0, y0, x1, y1 = megaex.COPYRIGHT                # each print's own copyright line: not the border
    zone[y0 - 2:y1 + 2, x0 - 4:x1 + 4] = 0
    num = cv2.GaussianBlur(med * zone[..., None], (0, 0), BORDER_SMOOTH)
    den = cv2.GaussianBlur(zone, (0, 0), BORDER_SMOOTH)[..., None]
    med = np.where(zone[..., None] > 0, num / np.maximum(den, 1e-6), med).astype(np.float32)
    save_rgba(np.dstack([med, np.full(med.shape[:2], 255.0)]), path)
    return med


def border(rgb_frame, layout):
    """The frame's border from the prints' grey (neutral_border); where the badge lies over it (right, BADGE_ROWS)
    the rows above and below it, blended."""
    from .imaging import hsv
    med = neutral_border(layout)
    out = rgb_frame.copy()
    edge = np.zeros((H, W), bool)
    edge[:, :megaex.BORDER_L] = True
    edge[:, megaex.BORDER_R:] = True
    edge[:BAR_TOP] = True                            # over the name bar too (a print's splash or name left a tick)
    edge[megaex.COPYRIGHT[1] - 3:] = True
    x0, y0, x1, y1 = megaex.COPYRIGHT                # the prints' copyright line: frame_of's border, filled
    edge[y0 - 2:y1 + 2, x0 - 4:x1 + 4] = False
    # the pieces that lie over the border (the Stage tab's left end, the tops of the tab and the swoosh): kept where
    # the frame shows silver off the border (not a splash)
    tab = np.zeros((H, W), bool)
    tab[TAB_ROWS[0]:TAB_ROWS[1], :megaex.BORDER_L] = True
    tab[TAB_ROWS[0]:BAR_TOP] = True
    _, sat, _ = hsv(rgb_frame)
    tab &= (np.abs(rgb_frame - med).max(-1) > TAB_OFF) & (sat < TAB_SAT)
    use = edge & ~dilate(tab, 1)
    out[use] = med[use]
    y0, y1 = BADGE_ROWS
    t = ((np.arange(y0, y1) - (y0 - 1)) / (y1 - y0 + 1))[:, None, None]
    out[y0:y1, megaex.BORDER_R:] = med[y0 - 1, megaex.BORDER_R:] * (1 - t) + med[y1, megaex.BORDER_R:] * t
    return out


# ---------------------------------------------------------------- the under-bar of an ex that is no Mega
UNDERBAR = (375, 95, 705, 125)               # x0, y0, x1, y1: where it is taken from those prints
UNDERBAR_FADE = (375, 390)                   # x: it takes over from the Mega frame's own under-bar over these (the
#                                              two match there, within 5 levels, before the badge's rim begins)
BADGE_OFF = (400, 92, 704, 150)              # x0, y0, x1, y1: the badge's place (its shadow to 146), the art's without it
BAR_DOWN = (400, 92, 704, 95)                # ... save these rows (its rim): the bar, swoosh and HP area run down
UNDERBAR_AGREE, UNDERBAR_SAT = 10.0, 0.15    # RGB spread across the prints, HSV saturation: the frame's silver
HAIRLINE_ROWS, HAIRLINE_X, HAIRLINE_READ = (95, 97), (470, 704), (520, 700)   # rows; x it runs; x its colour is read


def underbar(layout):
    """(rgb HxWx3, alpha HxW) of the under-bar the Mega Evolution sets' ex that are no Mega print where a Mega ex has its
    badge (exrule.REGULAR_EX, of the layout: "basic" or "staged"): the silver under-bar running on under the swoosh to
    a rounded end, then a hairline to the card's right edge. Per pixel the prints' median, where they agree and it is
    silver (cached)."""
    from . import exrule
    from .imaging import hsv
    path = _asset(f"underbar-{layout}.png")
    if path.exists():
        rgba = load_rgba(path)
        return rgba[..., :3], rgba[..., 3] / 255
    ids = [c for p in ("b", "a") for c in exrule.REGULAR_EX[p]
           if (megaex.stage_of(c) == 0) == (layout == "basic")]
    stack = np.stack([megaex._scan(c) for c in ids]).astype(np.float32)
    med = np.median(stack, 0)
    spread = np.median(np.abs(stack - med), 0).max(-1)
    _, sat, _ = hsv(med)
    x0, y0, x1, y1 = UNDERBAR
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    silver = m & (spread < UNDERBAR_AGREE) & (sat < UNDERBAR_SAT)
    # the hairline: the same along its length (where a print's art crosses it the median strays): each row its
    # median colour, whole from the under-bar's end to the border
    (h0, h1), (hx0, hx1) = HAIRLINE_ROWS, HAIRLINE_X
    for y in range(h0, h1):
        med[y, hx0:hx1] = np.median(med[y, HAIRLINE_READ[0]:HAIRLINE_READ[1]], axis=0)
    silver[h0:h1, x0:hx1] = True                 # whole from the under-bar's top on (its own top rows: the median)
    silver = drop_small(silver, 6)                # specks (an even kernel's opening shifted it a pixel down)
    alpha = cv2.GaussianBlur(silver.astype(np.float32), (0, 0), 0.5) * m
    alpha[h0:h1, hx0:hx1] = 1                     # the hairline: solid, as printed (rows 95-96 lie within 8 levels)
    f0, f1 = UNDERBAR_FADE
    alpha *= np.clip((np.arange(W) - f0) / (f1 - f0), 0, 1)[None, :]
    save_rgba(np.dstack([med, alpha * 255]), path)
    return med.astype(np.float32), alpha.astype(np.float32)


# ---------------------------------------------------------------- pieces under the prints' names
PIECE_ZONE = (136, 20, 660, 99)              # x0, y0, x1, y1: the name and HP boxes (megaex.NAME_BOX, HP_BOX)
PIECE_COVER_GROW, PIECE_MIN, PIECE_OFF = 3, 3, 20


@functools.lru_cache(maxsize=2)
def pieces_seen(layout):
    """(rgb HxWx3, count HxW): per pixel of PIECE_ZONE, the median over the layout's prints (every type: the pieces are
    silver, the swoosh's stripe yellow, on all) that do not print their name, logo or HP over it, and how many do.
    megaex.frame_of fills what most prints cover (the swoosh's foot, under long names' ex logos) with the bar's colour."""
    path = _asset(f"pieces-{layout}.png")
    if path.exists():
        rgba = load_rgba(path)
        return rgba[..., :3], rgba[..., 3]
    stack, masks = [], []
    x0, y0, x1, y1 = PIECE_ZONE
    for c, t, lay, rgb, plate in _prints():
        if lay != layout:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cover = megaretype._source_cover(c) > 0.05
        stack.append(rgb[y0:y1, x0:x1].astype(np.float32))
        masks.append(~dilate(cover, PIECE_COVER_GROW)[y0:y1, x0:x1])
    st, ms = np.stack(stack), np.stack(masks)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(ms[..., None], st, np.nan), 0)
    count = ms.sum(0).astype(np.float32)
    rgb = np.zeros((H, W, 3), np.float32)
    cnt = np.zeros((H, W), np.float32)
    rgb[y0:y1, x0:x1], cnt[y0:y1, x0:x1] = np.nan_to_num(med), count
    save_rgba(np.dstack([rgb, cnt]), path)
    return rgb, cnt


# ---------------------------------------------------------------- the window bar
# The window bar under the art window: a silver bar with two grooves, from a rounded left end (x 40) to a slanted right
# end (x 694), art either side. The Mega ex prints' splashes cover most of it on most prints, so megaex.frame_of read
# it noisy (dark blotches along the grooves, coloured specks on its edge) and box-shaped (to the border). Here: its body
# (WBAR_BODY) where the prints that show it grey there (HSV saturation under WBAR_SAT) number WBAR_MIN or more, each
# row one colour along it (the median of those grey pixels near the row's own); its two ends as one real print each
# has them (window_bar); rows WBAR_TOP to WBAR_BOTTOM, with the grooves it encloses.
WBAR_ROWS, WBAR_X, WBAR_BODY = (478, 524), (28, 704), (100, 640)
WBAR_SAT, WBAR_MIN, WBAR_NEAR = 0.12, 5, 20
WBAR_TOP = 487                               # its first row (anti-aliased; 488 on full)
WBAR_BLEND = 20                              # px over which its ends' colour gives way to its body's
WBAR_BOTTOM = 518                            # its last row
WBAR_AGREE = 8                               # prints agreeing on a pixel of its ends (art: 4-5 do, by chance)
WBAR_LIKE = 30                               # RGB a print's pixel lies within the agreed value to be the bar's
WBAR_SNAP = (1, 2)                           # rows from its straight top / bottom edge an end's column is taken to them
# Under it the panel starts (PANEL_TOP: megaex.PANEL starts a row lower) in the bar's drop shadow: the share of black
# over the panel each row from PANEL_TOP down (1 - the prints' panel there over the panel 22-29 rows lower, median of
# 1564 columns on 57 prints where the bar and a flat panel show), under the bar's bottom row, softened along x.
PANEL_TOP = 519
WBAR_SHADOW = (0.38, 0.32, 0.25, 0.18, 0.11, 0.06, 0.03, 0.02)
WBAR_SHADOW_X = 1.5                          # px (Gaussian along x: the shadow's ends under the bar's ends)


def window_bar_shadow():
    """HxW: the share of black the window bar's drop shadow lays over the panel (WBAR_SHADOW)."""
    _, wa = window_bar()
    under = cv2.GaussianBlur(np.clip(wa[WBAR_BOTTOM], 0, 1)[None, :].astype(np.float32), (0, 0), WBAR_SHADOW_X,
                             sigmaY=0.01)[0]
    out = np.zeros((H, W), np.float32)
    for k, share in enumerate(WBAR_SHADOW):
        out[PANEL_TOP + k] = share * under
    return out


def window_bar():
    """(rgb HxWx3, alpha HxW) of the window bar (see WBAR_*), cached."""
    from .imaging import hsv
    path = _asset("window-bar.png")
    if path.exists():
        rgba = load_rgba(path)
        return rgba[..., :3], rgba[..., 3] / 255
    y0, y1 = WBAR_ROWS
    scans = [pr[3][y0:y1] for pr in _prints()]
    stack = np.stack([sc.astype(np.float32) for sc in scans])
    grey = np.stack([hsv(sc)[1] < WBAR_SAT for sc in scans])
    count = grey.sum(0)
    x0, x1 = WBAR_X
    bx0, bx1 = WBAR_BODY
    top, last = WBAR_TOP - y0, WBAR_BOTTOM - y0
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    # its body: the largest piece of enough grey prints, with the grooves it encloses, its edges evened
    shown = np.zeros(count.shape, bool)
    shown[top:, x0:x1] = count[top:, x0:x1] >= WBAR_MIN          # (above it: white splashes)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(shown.astype(np.uint8), connectivity=4)
    bar = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bar = cv2.morphologyEx(bar.astype(np.uint8), cv2.MORPH_CLOSE, cross)
    bar = fill_holes(cv2.morphologyEx(bar, cv2.MORPH_OPEN, cross) > 0)
    # its colour along the body: each row's own (the median of the prints' grey pixels near the row's median)
    profile = np.zeros((y1 - y0, 3), np.float32)
    for r in range(y1 - y0):
        g = grey[:, r, bx0:bx1]
        vals = stack[:, r, bx0:bx1][g]
        if len(vals) < 50:
            continue
        lum = vals.mean(-1)
        near = np.abs(lum - np.median(lum)) < WBAR_NEAR
        profile[r] = np.median(vals[near], 0)
    rgb = np.repeat(profile[:, None], W, 1)
    # its ends (the rounded left one, the slanted right one), each as one real print has it, shape and colour: the
    # sharp print whose pixels there lie near the value most prints agree on (megaex.mode: a splash is one print's,
    # the bar many's) in the shape those agreeing prints give, its pixels within WBAR_LIKE of that value (its art
    # beside the end is not); the rim's colour from the bar inside it (the print's rim is half its art)
    raw = np.stack(scans).astype(np.uint8)
    soft = np.stack([cv2.GaussianBlur(sc, (0, 0), megaex.MODE_BLUR) for sc in raw])
    moded, agreeing, _ = megaex.mode(soft, raw=raw)
    sharp = [i for i, pr in enumerate(_prints()) if megaex.sharp(pr[0])]
    capped = rgb.copy()
    zones = []
    for ex0, ex1 in ((x0, bx0 + WBAR_BLEND), (bx1 - WBAR_BLEND, x1)):
        zone = np.zeros(count.shape, bool)
        zone[top:last + 1, ex0:ex1] = True
        ref = (agreeing >= WBAR_AGREE) & zone
        best, score, like = None, -1.0, None
        for i in sharp:
            m = (np.abs(raw[i].astype(np.float32) - moded).max(-1) < WBAR_LIKE) & zone
            k = (m & ref).sum() / max((m | ref).sum(), 1)
            if k > score:
                best, score, like = i, k, m
        if best is None:
            continue
        near = like.copy()                               # its pixels that are the bar's (not its art's)
        like = cv2.morphologyEx(like.astype(np.uint8), cv2.MORPH_CLOSE, cross)
        like = cv2.morphologyEx(like, cv2.MORPH_OPEN, cross) > 0
        bar = np.where(zone, like, bar)
        zones.append((zone, best, near))
    # its outline is convex: a slit a pixel or two wide is a print's art (closed), and so are the grooves it encloses
    bar = cv2.morphologyEx(bar.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    bar = fill_holes(bar)
    bar[last + 1:] = False                               # (nothing under its bottom row, over its top)
    bar[:top] = False
    # the print's edge rows at its ends are half its art (anti-aliasing): a column whose top or bottom lies within a
    # row or two of the bar's straight edges takes them (no notches there); a curve's columns end farther in
    for zone, _, _ in zones:
        for x in np.nonzero(zone.any(0))[0]:
            rows = np.nonzero(bar[:, x])[0]
            if not len(rows):
                continue
            if rows.min() - (top + 1) <= WBAR_SNAP[0]:
                bar[top + 1:rows.min(), x] = True
            if last - rows.max() <= WBAR_SNAP[1]:
                bar[rows.max() + 1:last + 1, x] = True
    # its bottom row WBAR_BOTTOM, straight (the prints: few show grey under it, the panel's shadow there): the row
    # above it, run down; nothing under it. Its top row: straight, half lit (anti-aliased)
    bar[last + 1:] = False
    bar[last] = bar[last - 1]
    bar[:top] = False
    bar[top] = bar[top + 1]
    inner = cv2.erode(bar.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for zone, best, near in zones:
        own = zone & inner & near                        # the print's own, where it is the bar's
        capped[own] = raw[best][own]
        rest = zone & bar & ~own                         # the rim, and where its art lies in its edge rows: from the
        if rest.any():                                   # bar beside them
            known = own | (bar & ~zone)
            capped = np.where(rest[..., None], _spread(np.where(known[..., None], capped, 0).astype(np.float32),
                                                        known, 1.0), capped)
    # the ends give way to the body over WBAR_BLEND px
    xs = np.arange(W)
    end = np.clip(np.maximum((bx0 + WBAR_BLEND / 2 - xs) / WBAR_BLEND, (xs - bx1 + WBAR_BLEND / 2) / WBAR_BLEND),
                  0, 1)
    share = bar * end[None, :]
    rgb = rgb * (1 - share[..., None]) + capped * share[..., None]
    alpha = cv2.GaussianBlur(bar.astype(np.float32), (0, 0), 0.5) * (np.arange(y1 - y0) <= last)[:, None]
    alpha[:top] = 0
    alpha[top] = np.minimum(alpha[top], 0.5)
    full_rgb, full_a = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    full_rgb[y0:y1], full_a[y0:y1] = rgb, alpha
    save_rgba(np.dstack([full_rgb, full_a * 255]), path)
    return full_rgb, full_a


# ---------------------------------------------------------------- the weakness row's upper rule
RULE_ROWS = (872, 873)                       # its top row (half over the panel's art) and its first full row
RULE_X = (36, 704)
RULE_FULL = 15                               # the prints' spread under which a column has the rule ...
RULE_TEST = 876                              # ... on this row (its middle: spread 0 along it, 58 and up past its end)
POCKET = (600, 866, 704, 880)                # x0, y0, x1, y1: where right of the rule's end the band wraps round it


def rule_top(out, fa):
    """The weakness row's upper rule's top row as the prints have it: the panel's (its tint over the art runs down to
    the rule's sharp edge: megaex.PANEL ends on it), where the rule is (RULE_TEST); megaex.frame_of had that row
    opaque, in the colours of the prints' splashes (red dashes along the rule)."""
    spread = print_spread()
    top = RULE_ROWS[0]
    out, fa = out.copy(), fa.copy()
    x0 = max(RULE_X[0], megaex.PANEL[0])
    rule = spread[RULE_TEST, x0:RULE_X[1]] < RULE_FULL
    fa[top, x0:RULE_X[1]] = np.where(rule, 0, fa[top, x0:RULE_X[1]])
    return out, fa


# ---------------------------------------------------------------- the frame
EDGE_X0 = {"basic": 28, "staged": 140}       # x from which lower_edge reads the edge (right of the Stage ring)


RING_ZONE = (28, 95, 140, 200)               # the Stage ring's lower part (left of EDGE_X0["staged"])


def _straight(fa, layout):
    """The frame's alpha with the Stage ring's curve evened (staged layouts): its stair-steps, as megaex.frame_of reads
    the ring where the prints agree, closed and opened over a disc and anti-aliased. The lower edge right of the ring
    is lower_edge's."""
    if layout != "staged":
        return fa
    out = fa.copy()
    x0, y0, x1, y1 = RING_ZONE
    sub = out[y0:y1, x0:x1] > 0.5
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sub = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_CLOSE, disc)
    sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, disc).astype(np.float32)
    sub = cv2.GaussianBlur(np.pad(sub, 4, mode="edge"), (0, 0), 0.8)[4:-4, 4:-4]
    out[y0:y1, x0:x1] = np.clip((sub - 0.5) * 1.6 + 0.5, 0, 1)
    return out


# The lower edge under the name bar (the under-bar's, the Basic tab's sweep's, the "Evolves from" strip's; without
# the badge the other ex's under-bar end and hairline): as the prints have it, column by column: the frame down to its
# last row the prints agree on (median spread under EDGE_AGREE), with art below it (spread over EDGE_AGREE for at least
# EDGE_ART rows); then a soft drop shadow, black at the share that darkens the prints' art by as much (its rows as
# dark against the art's median EDGE_ART_FROM to EDGE_ART_TO rows below the edge), at most EDGE_SHADOW rows, smoothed
# along the edge over EDGE_SMOOTH_X columns; then the art. megaex.frame_of kept a pixel or two below that edge, light
# or dark, where several prints' art is alike there (a ragged, light fringe on the art's top).
EDGE_ROWS, EDGE_AGREE, EDGE_ART = (92, 165), 25.0, 4
EDGE_ART_FROM, EDGE_ART_TO, EDGE_SHADOW, EDGE_SMOOTH_X, EDGE_MIN_SHADE = 6, 20, 3, 15, 0.06
EDGE_STRAIGHT = 20                           # columns from which an edge a row either way is one straight edge
EDGE_FILL_FROM = 95                          # the row the frame is filled down to the edge from
EDGE_BELOW = 2                               # rows an edge may lie under the frame's own and be the prints' edge


def _runs(edge):
    """[(start, end)] of the runs of equal values in edge."""
    out, start = [], 0
    for i in range(1, len(edge) + 1):
        if i == len(edge) or edge[i] != edge[start]:
            out.append((start, i))
            start = i
    return out


def _edge_model(ids, x0, x1):
    """(edge row (median over the prints' rows y0.., -1 where none), median luminance (rows x columns), rows' first y)
    over columns x0..x1 from the prints ids, cached. The edge: per column the last row the prints agree on with art
    below (EDGE_ART rows they do not), median-filtered along x (EDGE_SMOOTH_X columns: a step stays a step), then where
    it wanders a row either way along EDGE_STRAIGHT columns, made that stretch's commonest row (a straight edge)."""
    path = _asset(f"edge-{zlib.crc32(','.join(ids).encode())}-{x0}-{x1}.npz")
    if path.exists():
        d = np.load(path)
        return d["edge"], d["lum"], int(d["y0"])
    y0, y1 = EDGE_ROWS
    st = np.stack([megaex._scan(c)[y0:y1, x0:x1] for c in ids]).astype(np.float32)
    med = np.median(st, 0)
    spread = np.median(np.abs(st - med), 0).max(-1)
    lum = (med @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.float32)
    n = x1 - x0
    raw = np.full(n, -1, np.int32)
    agree = spread < EDGE_AGREE
    for i in range(n):
        for r in range(len(agree) - EDGE_ART - 1, -1, -1):
            if agree[r, i] and not agree[r + 1:r + 1 + EDGE_ART, i].any():
                raw[i] = r
                break
    edge = raw.copy()
    half = EDGE_SMOOTH_X // 2
    for i in range(n):
        near = raw[max(0, i - half):i + half + 1]
        near = near[near >= 0]
        if raw[i] >= 0 and len(near):
            edge[i] = int(np.median(near))
    # a straight stretch (the edge within a row either way for EDGE_STRAIGHT columns or more) is one row: its
    # commonest; a curve (short such stretches) keeps its rows
    i = 0
    while i < n:
        if edge[i] < 0:
            i += 1
            continue
        j, lo, hi = i, edge[i], edge[i]
        while j + 1 < n and edge[j + 1] >= 0 and max(hi, edge[j + 1]) - min(lo, edge[j + 1]) <= 1:
            j += 1
            lo, hi = min(lo, edge[j]), max(hi, edge[j])
        if j + 1 - i >= EDGE_STRAIGHT:
            values, counts = np.unique(edge[i:j + 1], return_counts=True)
            edge[i:j + 1] = values[np.argmax(counts)]
        i = j + 1
    edge = np.where(edge >= 0, edge + y0, -1).astype(np.int32)
    np.savez(path, edge=edge, lum=lum, med=med.astype(np.float32), y0=np.array(y0))
    return edge, lum, y0


def _edge_median(ids, x0, x1):
    """The prints' median RGB over EDGE_ROWS x (x0..x1) (_edge_model's, cached with it)."""
    _edge_model(ids, x0, x1)
    return np.load(_asset(f"edge-{zlib.crc32(','.join(ids).encode())}-{x0}-{x1}.npz"))["med"]


def lower_edge(out, fa, layout, badge):
    """out, fa with the lower edge under the name bar as the prints have it (see EDGE_*): the frame to the edge (where
    megaex.frame_of left a gap, the prints' median), the drop shadow, then the art."""
    from . import exrule
    mega = tuple(c for c, t, lay, *_ in _prints() if lay == layout)
    other = tuple(c for p in ("b", "a") for c in exrule.REGULAR_EX[p] if (megaex.stage_of(c) == 0) == (layout == "basic"))
    spans = [(EDGE_X0[layout], BADGE_OFF[0], mega)] + ([] if badge else [(BADGE_OFF[0], megaex.BORDER_R, other)])
    out, fa = out.copy(), fa.copy()
    y1 = EDGE_ROWS[1]
    for x0, x1, ids in spans:
        edge, lum, ly0 = _edge_model(ids, x0, x1)
        med = _edge_median(ids, x0, x1)
        # an edge more than EDGE_BELOW rows under the frame's own (its opaque rows from EDGE_FILL_FROM down) is the
        # prints' art agreeing by chance (several light tops): that column takes its nearest trusted neighbour's edge
        own = np.array([EDGE_FILL_FROM - 1 + int(np.argmin(np.r_[fa[EDGE_FILL_FROM:y1, x] > 0.5, False]))
                        for x in range(x0, x1)])
        trusted = (edge >= 0) & (edge <= own + EDGE_BELOW)
        if trusted.any():
            idx = np.nonzero(trusted)[0]
            nearest = idx[np.clip(np.searchsorted(idx, np.arange(x1 - x0)), 0, len(idx) - 1)]
            left = idx[np.clip(np.searchsorted(idx, np.arange(x1 - x0)) - 1, 0, len(idx) - 1)]
            pick = np.where(np.abs(left - np.arange(x1 - x0)) < np.abs(nearest - np.arange(x1 - x0)), left, nearest)
            edge = np.where(trusted | (edge < 0), edge, edge[pick])
        for i, x in enumerate(range(x0, x1)):          # the frame down to the edge: where frame_of left a gap, the
            r = int(edge[i])                            # prints' median there
            if r < 0:
                continue
            gap = np.nonzero(fa[EDGE_FILL_FROM:r + 1, x] < 0.5)[0] + EDGE_FILL_FROM
            if len(gap):
                out[gap, x] = med[gap - ly0, i]
                fa[gap, x] = 1
        shadow = np.zeros((EDGE_SHADOW, x1 - x0), np.float32)
        for i in range(x1 - x0):
            r = edge[i] - ly0
            if edge[i] < 0 or r + EDGE_ART_TO > lum.shape[0]:
                continue
            art = max(float(np.median(lum[r + EDGE_ART_FROM:r + EDGE_ART_TO, i])), 1.0)
            for k in range(EDGE_SHADOW):
                shadow[k, i] = np.clip(1 - lum[r + 1 + k, i] / art, 0, 0.95)
        for a, b in _runs(edge):                        # the shadow is the same along a stretch of one edge row
            if edge[a] >= 0:
                k = min(EDGE_SMOOTH_X, b - a)
                shadow[:, a:b] = cv2.blur(shadow[:, a:b], (k, 1), borderType=cv2.BORDER_REPLICATE)
        shadow[shadow < EDGE_MIN_SHADE] = 0
        for i, x in enumerate(range(x0, x1)):
            r = int(edge[i])
            if r < 0:
                continue
            fa[r + 1:y1, x] = 0
            for k in range(EDGE_SHADOW):
                a = float(shadow[k, i])
                if r + 1 + k < y1 and a > 0:
                    fa[r + 1 + k, x] = a
                    out[r + 1 + k, x] = 0
    return out, fa


def _spread(rgb, known, sigma=2.0):
    """rgb with each pixel off known taken from the known pixels round it (normalised blur), for the pieces' colour
    under the band's soft edge."""
    k = known.astype(np.float32)
    num = cv2.GaussianBlur(rgb * k[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(k, (0, 0), sigma)
    wide = cv2.GaussianBlur(rgb * k[..., None], (0, 0), 4 * sigma), cv2.GaussianBlur(k, (0, 0), 4 * sigma)
    near = num / np.maximum(den, 1e-6)[..., None]
    far = wide[0] / np.maximum(wide[1], 1e-6)[..., None]
    return np.where(known[..., None], rgb, np.where((den > 0.05)[..., None], near, far))


def frame(type_name, layout, printed="b", badge=True):
    """(rgb HxWx3, alpha HxW): megaex.frame_of's with the name bar, the HP area, the glitter band and strip and the
    border made again, and the pieces under the prints' names from the prints that show them (cached). badge=False:
    for a card that is no Mega, no badge: the art in its place, the under-bar the Mega Evolution sets' other ex print
    there (underbar), the bar, swoosh and HP area run down over the badge's rim to it."""
    path = _asset(f"frame-{printed}-{type_name}-{layout}" + ("" if badge else "-nobadge") + ".png")
    if path.exists():
        rgba = load_rgba(path)
        return rgba[..., :3], rgba[..., 3] / 255
    rgb, fa = megaex.frame_of(type_name, layout, (), printed)
    rgb = border(rgb, "basic" if layout == 0 else "staged")
    lay = "basic" if layout == 0 else "staged"
    shares = parts(lay)
    total = np.clip(sum(shares.values()), 0, 1)
    seen, count = pieces_seen(lay)
    yy, xx = np.mgrid[:H, :W]
    icon = np.hypot(xx - megaex.ICON[0], yy - megaex.ICON[1]) < megaex.ICON[2] + 2
    fix = (total < 0.05) & (count >= PIECE_MIN) & ~icon & (np.abs(seen - rgb).max(-1) > PIECE_OFF)
    rgb = np.where(fix[..., None], seen, rgb)
    pieces = _spread(rgb, total < 0.05)
    typed = np.zeros_like(pieces)
    for name, share in shares.items():
        typed += share[..., None] * np.clip(field(type_name, name) + grain(type_name, name), 0, 255)
    out = np.where((total > 0)[..., None], pieces * (1 - total[..., None]) + typed, rgb)
    fa = fa.astype(np.float32).copy()
    out, fa = rule_top(out, fa)
    # the window bar: made again (window_bar); round it, in its rows, the art, save the glitter strip's share
    wrgb, wa = window_bar()
    y0, y1 = WBAR_ROWS
    zone = np.zeros((H, W), bool)
    zone[y0:megaex.PANEL[1], WBAR_X[0]:WBAR_X[1]] = True       # (to frame_of's window bar's end: the bar's rows)
    strip = shares["strip"]
    fa = np.where(zone, np.maximum(wa, strip), fa)
    out = np.where(zone[..., None], wrgb * wa[..., None] + out * (1 - wa[..., None]), out)
    # its drop shadow on the panel, beneath the frame (the frame over a black layer of the shadow's share)
    shadow = window_bar_shadow()
    both = fa + shadow * (1 - fa)
    out = np.where((both > 1e-6)[..., None], out * (fa / np.maximum(both, 1e-6))[..., None], out)
    fa = both
    # right of the rule's end the band wraps round it: there the frame is the band, at its share, and the art
    pocket = np.zeros((H, W), bool)
    x0, y0, x1, y1 = POCKET
    pocket[y0:y1, x0:x1] = True
    pocket &= (print_spread()[RULE_TEST] >= RULE_FULL)[None, :]
    out = np.where(pocket[..., None], typed / np.maximum(total, 1e-6)[..., None], out)
    fa = np.where(pocket, total, fa)
    if not badge:
        x0, y0, x1, y1 = BAR_DOWN
        out[y0:y1, x0:x1] = out[y0 - 1, x0:x1][None]        # the rows above the rim, run down
        x0, _, x1, y1 = BADGE_OFF
        fa[BAR_DOWN[3]:y1, x0:x1] = 0
        urgb, ua = underbar(lay)
        out = out * (1 - ua[..., None]) + urgb * ua[..., None]
        fa = np.maximum(fa, ua)
    out, fa = lower_edge(out, fa, lay, badge)
    fa = _straight(fa, lay)
    save_rgba(np.dstack([out, fa * 255]), path)
    return out.astype(np.float32), fa
