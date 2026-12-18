"""The Mega Evolution ex frame (Mega ex Double Rare, me01 to me05) for a card made from a full-bleed illustration.

Assets are built once from the Mega ex Double Rares (megaretype.SOURCES) and cached (build()). Those prints lay
splashes, sparks and the Pokemon over much of their frame (border, window bar, weakness row), each card elsewhere, so
a frame pixel is read as the per-pixel mode of the prints: the value the most prints agree on within MODE_NEAR levels
(compared MODE_BLUR px soft), the mean of those prints, the sharp scans' where they agree. Art and splashes scatter;
the frame does not. The frame prints in two renderings (printing(): me01 / me03 / me04 against me02 / me02.5 / me05,
told by the rule box's shading; their words differ in weight), read apart.
- chrome: what every type prints alike (silver border, window bar, rule box with its words, the weakness row's
  rules and swoosh, the Stage tab, ring and strip): the mode over every print of a rendering, kept where its prints
  span CHROME_TYPES types. The top of the card (y < LAYOUT_ROWS) is read per layout (Basic, Stage 1, Stage 2).
- typed: what each type prints alike: the name bar's colour and icon (their mode), and below it the glitter band (the
  strip left of the panel, the weakness row's band, the footer's): per pixel, the median of the type's prints that
  show it. With the TCG Live extract their white plates tell the band (dark) from what lies over it; without, a
  print shows the band where it lies near the type's smooth field (TYPED_OFF), which a heavily splashed type misses.
What each card prints for itself (name, HP, ex logo, "Evolves from" line, portrait, the weakness row's words, values
and icons, footer, copyright) is taken off and set again; a pixel no print shows as frame is filled from the frame
round it, the band with its own grain. Nothing is copied from the art.
- the ex logo: the sharp prints' logos aligned to a fraction of a pixel (phase correlation of their yellow), their
  median; set LOGO_GAP px past the name's yellow, as the prints set it.
- the weakness row's words and icons: lifted off the sharp prints (row_pieces); the Mega ex row's icons are not the
  regular cards' artwork, and its words are lighter than Gill Sans Medium in DARK_INK.
- the panel: the art under it mapped per channel, a + b * art (tint and opacity), fitted per type on the quantiles
  of each print's plain panel against its art window (the art above it), the median over the type's prints.

Layout as measured on the prints: name and HP where compose sets them (they match the Mega ex prints, see
megaretype.print_cover), "Mega" full size, the name yellow with a dark outline, HP dark (white on Darkness); the badge
rebuilt by megarule.rebuilt_badge; abilities and attacks stacked as mega_layout measures them; the footer by
compose.footer, the copyright line darker and heavier.
"""
import functools
import warnings

import cv2
import numpy as np

from . import cache, compose, frame, layers, megarule, megaretype, meframe, stage, tcg
from . import typeset as ts
from .imaging import dilate, load_rgba, luminance, put_sprite, save_rgba

W, H = 733, 1024
VERSION = 1
MODE_NEAR = 14            # RGB levels (max over channels) within which prints agree on a pixel
MODE_ROWS = 32            # rows per chunk of the mode
MODE_BLUR = 1.4           # px: prints are compared this soft (TCGdex's 600x825 scans of me02.5 on are softer)
SOFT_WEIGHT = 0.02        # a soft scan's say in the value beside a sharp one that agrees
SHARP_ENOUGH = 3          # sharp prints enough to read a mode from them alone (soft ones blur its edges)
RULE_SHADE, RULE_SPLIT = (311, 948, 321, 953), 214    # where the two printings' rule boxes differ most, red split
CHROME_TYPES = 3          # a chrome pixel's agreeing prints span this many types at least
CHROME_MIN = 4            # ... and number at least this many
TYPED_MIN = 2             # prints of a type agreeing on a typed pixel
PLATE_DARK = 60           # white plate under this: the glitter band itself (megaretype.GLIT_PLATE)
TYPED_OFF = 60            # RGB a print may lie off its type's smooth band field and still show the band
LAYOUT_ROWS = 200         # rows read per layout (the Stage tab, ring, strip, the bar under a Basic's tab)
TYPES = tuple(megaretype.SOURCES)

# Zones (x0, y0, x1, y1), read off the chrome: the silver border runs to x 28 and from x 704, the name bar to y 95,
# the window bar over rows 484-520, the weakness row's upper rule from y 872; the glitter strip lies left of the panel.
BORDER_L, BORDER_R, BAR_BOTTOM = 28, 704, 95
WINDOW_BAR = (28, 484, 704, 520)
PANEL = (43, 520, 704, 873)              # to the weakness row's rule's top (row 872 is the panel's)
STRIP_L = (28, 520, 43, 872)
OPEN_ROWS = (478, 528)                   # the window bar (megaclean.WBAR_ROWS from 478) and its shadow (to 526)
BOTTOM = 872
# What each print sets for itself, taken off the assets and set again.
NAME_BOX, HP_BOX = (136, 24, 476, 97), (512, 20, 642, 98)
TAB_BOX = (0, 14, 142, 200)                 # the Stage tab and ring: the layout's
WORDY = 35                                  # RGB off its 15 px median: a word or rule, kept out of the fills
STEADY_SAT = 0.3                            # HSV saturation past which the border's or window bar's mode is a splash
ROW_MARK = 30                               # RGB off the row's 21 px median: a word, value or icon in it
ROW_ICON_CLEAR = 2.5                        # px past a row icon's rim taken off with it (its shadow)
ROW_BAND = (880, 913)                       # rows of the weakness row's band, between its rules
BAND_RANGE, BAND_SLACK = (5, 95), 25         # percentiles of the row's band colours, RGB past them still band
BAND_OFF = 45                               # RGB off the band's smooth field: a splash, not the band
ICON = (669.6, 60.8, 28.5)                  # the name-bar icon (typed: each type's own), kept
EVOLVES_ROWS, EVOLVES_X, EVOLVES_FREE = (95, 125), (128, 408), (340, 400)
ROW_VALUES = [(112, 880, 205, 911), (300, 880, 405, 911), (518, 880, 702, 911)]
ROW_LABELS = [(36, 881, 113, 911), (222, 881, 300, 911), (450, 881, 518, 911)]   # set again as words (compose)
FOOT_PRINT = (38, 934, 256, 996)
COPYRIGHT = (150, 999, 590, 1020)
NAME_LIKE, DARK_LIKE, DARK_BELOW = 48, 75, 30               # a typed name-box pixel this near the name's yellow / this dark: lettering
NAME_FILL = np.array([233, 231, 16], np.float32)      # every print, every type (16 sharp prints: 231-239, 227-231, 16)
NAME_OUTLINE = ([24, 16, 33], 2.3, 1.0)               # dark keyline 2 px past the fill (ring 2 at 24, 16, 33)
HP_INK = np.array([33, 30, 33], np.float32)           # HP and its label; white on Darkness
COPYRIGHT_INK = np.array([41, 34, 33], np.float32)    # the copyright line's (16 sharp prints; compose's grey is lighter)
COPYRIGHT_TEXT = dict(face=ts.MEDIUM, size=12.8, x=366, base=1011, anchor="c")    # its ink box 218-513 on the prints
LOGO_PAD = (12, 30, 100, 100)                         # logo crop: px left of its left edge, y0, width, y1
LOGO_GAP, LOGO_LIMIT = 3.5, 478                       # px from the name's yellow to the logo's (prints: 2-5); x the name ends by
LOGO_SEARCH = 8                                       # px a print's logo is looked for round where it is set
# Pop: frame pieces that stay whole where the art crosses (name bar right of the tab, badge, weakness row to the foot)
KEEP = [(120, 20, 703, 96), (400, 92, 733, 142), (30, 872, 703, 1024), (0, 14, 142, 190),
        (120, 92, 412, 126)]           # and the Stage tab, ring and "Evolves from" strip
PANEL_QS = np.arange(5, 96, 5)
FIRST_TOP = {"ability": 558, "attack": 598}       # name cap top of the first block
BLOCK_GAP = 50                                    # after a block's last line band (compose: 51)
LONE_CENTRE = 689.5                               # a lone attack's middle (me02-013: 3 lines at 638)
STACK_BOTTOM = 813                                # a stack ends by here (me01-036 moved up 41 to end at 813)
ROW_ICON_SHIFT = (0.0, 0.5)                       # px the prints' weakness / resistance icons sit off compose's
RETREAT_XS = (540.2, 569.7, 598.2, 627.95, 657.5)  # the Retreat icons' centres (fitted on 12 prints: pitch ~29.25)
ROW_ICON_R, ICON_CROP = 12.9, 36                  # their radius (fitted), the square they are lifted in


def _asset(name, exclude=()):
    """The assets lie apart from the scan source's (cache.BY_SOURCE): pokemontcg.io's me01 / me02 scans are TCG Live's
    fronts, its later ones TCGdex's softer copies of them, and the white plates that tell the glitter band from the
    splashes over it come with the TCG Live extract only. Built with the extract (SVRESTYLE_TCGLIVE), they serve
    without it too."""
    tag = "" if not exclude else "-x" + "_".join(sorted(exclude))
    return cache.path(f"megaex-v{VERSION}{tag}", name)


def _scan(card_id):
    return np.clip(tcg.scan(card_id)[..., :3], 0, 255).astype(np.uint8)


def box(b, shape=(H, W)):
    m = np.zeros(shape, bool)
    x0, y0, x1, y1 = b
    m[y0:y1, x0:x1] = True
    return m


@functools.lru_cache(maxsize=None)
def stage_of(card_id):
    return {"Basic": 0, "Stage1": 1, "Stage2": 2}.get(tcg.card(card_id).get("stage"), 0)


@functools.lru_cache(maxsize=8)
def sources(exclude=(), printed=None):
    """((card_id, type, stage), ...) of the Mega ex Double Rares with a scan, less exclude; printed: of that printing
    only (printing())."""
    out = []
    for t, ids in megaretype.SOURCES.items():
        for c in ids:
            if c in exclude:
                continue
            try:
                tcg.scan(c)
            except cache.DownloadError:           # promos pokemontcg.io lacks
                continue
            if printed is None or printing(c) == printed:
                out.append((c, t, stage_of(c)))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def printing(card_id):
    """"a" or "b": the two renderings of the frame. me01, me03 and me04 (and me02-013) print the rule box's lower line
    on an olive-shaded yellow, its words lighter; me02, me02.5 and me05 on a plain bright yellow, bolder (RULE_SHADE:
    median red there 174-194 against 235-247)."""
    x0, y0, x1, y1 = RULE_SHADE
    red = float(np.median(tcg.scan(card_id)[y0:y1, x0:x1, 0]))
    return "a" if red < RULE_SPLIT else "b"


def set_printing(set_id):
    """The printing most of a set's Mega ex Double Rares have ("b" for a set without one)."""
    votes = [printing(c) for t, ids in megaretype.SOURCES.items() for c in ids if c.rsplit("-", 1)[0] == set_id
             and c in {s[0] for s in sources()}]
    return max(set(votes), key=votes.count) if votes else "b"


# ---------------------------------------------------------------- the mode of the prints
def sharp(card_id):
    """Whether the card's scan is a full-size print (pokemontcg.io, TCG Live), not TCGdex's 600x825 made larger."""
    from PIL import Image
    tcg.scan(card_id)
    with Image.open(cache.path("scans", f"{card_id}.png")) as im:
        return im.size[0] >= W


def sharp_first(items, key=lambda c: c):
    """items whose scan is sharp, when there are SHARP_ENOUGH of them; else all."""
    keen = [i for i in items if sharp(key(i))]
    return keen if len(keen) >= SHARP_ENOUGH else list(items)


def stack_of(ids):
    """(prints N x H x W x 3 uint8, the same MODE_BLUR px soft, weights N: a print's say in the value)."""
    raw = np.stack([_scan(c) for c in ids])
    soft = np.stack([cv2.GaussianBlur(r, (0, 0), MODE_BLUR) for r in raw])
    return raw, soft, np.array([1.0 if sharp(c) else SOFT_WEIGHT for c in ids], np.float32)


@functools.lru_cache(maxsize=None)
def art_of(card_id):
    """What tells a print's artwork: its name (me02.5 reprints me01 / me02 Mega ex with their art; two prints of one
    artwork agree on its splashes, so they count once)."""
    return tcg.card(card_id).get("name", card_id)


def mode(stack, near=MODE_NEAR, groups=None, raw=None, weights=None, arts=None):
    """Per-pixel mode of stack (N x H x W x 3 uint8): (value HxWx3 float32, prints agreeing HxW, distinct groups among
    them HxW when groups (N ints) is given). raw, weights: the prints the value is read from (stack: what agreement is
    judged on, softened so a soft scan can agree with a sharp one) and each one's say in it. arts (N): the prints'
    artworks; agreeing prints are then counted by artwork."""
    n, h, w, _ = stack.shape
    raw = stack if raw is None else raw
    weights = np.ones(n, np.float32) if weights is None else np.asarray(weights, np.float32)
    value = np.zeros((h, w, 3), np.float32)
    count = np.zeros((h, w), np.int16)
    spread = np.zeros((h, w), np.int16)
    groups = None if groups is None else np.asarray(groups)
    for y0 in range(0, h, MODE_ROWS):
        s = stack[:, y0:y0 + MODE_ROWS].astype(np.int16)
        best = np.full(s.shape[1:3], -1, np.int16)
        pick = np.zeros(s.shape[1:3], np.intp)
        for i in range(n):
            cnt = (np.abs(s - s[i]).max(-1) < near).sum(0).astype(np.int16)
            better = cnt > best
            best[better] = cnt[better]
            pick[better] = i
        centre = np.take_along_axis(s, pick[None, ..., None].repeat(3, -1), 0)[0]
        agree = np.abs(s - centre).max(-1) < near
        if arts is None:
            k = agree.sum(0)
        else:
            a = np.asarray(arts)
            k = sum((agree & (a == u)[:, None, None]).any(0).astype(np.int16) for u in np.unique(a))
        wa = agree * weights[:, None, None]
        r = raw[:, y0:y0 + MODE_ROWS].astype(np.float32)
        value[y0:y0 + MODE_ROWS] = (r * wa[..., None]).sum(0) / np.maximum(wa.sum(0), 1e-6)[..., None]
        count[y0:y0 + MODE_ROWS] = k
        if groups is not None:
            spread[y0:y0 + MODE_ROWS] = sum((agree & (groups == g)[:, None, None]).any(0).astype(np.int16)
                                            for g in np.unique(groups))
    return value, count, spread


def _rgba(path):
    rgba = load_rgba(path)
    return rgba[..., :3], rgba[..., 3] > 127


@functools.lru_cache(maxsize=8)
def chrome(exclude=(), printed="a"):
    """{layout 0/1/2: (rgb HxWx3, have HxW)}: what every type of a printing prints alike; the top rows per layout.
    Its sharp prints give the value where they agree with the rest (SOFT_WEIGHT)."""
    out = {L: _asset(f"chrome-{printed or 'all'}-{L}.png", exclude) for L in (0, 1, 2)}
    if not all(p.exists() for p in out.values()):
        src = sources(exclude, printed)
        tix = [TYPES.index(t) for _, t, _ in src]
        raw, soft, wts = stack_of([c for c, _, _ in src])
        arts = [art_of(c) for c, _, _ in src]
        v, k, g = mode(soft, groups=tix, raw=raw, weights=wts, arts=arts)
        whole = (k >= CHROME_MIN) & (g >= CHROME_TYPES)
        for L in (0, 1, 2):
            pick = [i for i, (_, _, s) in enumerate(src) if s == L]
            vl, kl, gl = mode(soft[pick, :LAYOUT_ROWS], groups=[tix[i] for i in pick], raw=raw[pick, :LAYOUT_ROWS],
                              weights=wts[pick], arts=[arts[i] for i in pick])
            rgb, a = v.copy(), whole.copy()
            rgb[:LAYOUT_ROWS] = vl
            a[:LAYOUT_ROWS] = (kl >= max(2, CHROME_MIN - 1)) & (gl >= CHROME_TYPES - 1)
            save_rgba(np.dstack([rgb, a * 255.0]), out[L])
    return {L: _rgba(p) for L, p in out.items()}


@functools.lru_cache(maxsize=32)
def typed(type_name, exclude=()):
    """(rgb HxWx3, have HxW): what the type's prints show alike. The name bar and its icon: their mode (TYPED_MIN
    prints agreeing). Below it (the glitter band, which a type has few prints of and they splash over): each print's
    pixels near the type's smooth band field (TYPED_OFF; the field the 31 px median of their per-pixel median), the
    median of the sharp ones that show it, else of all that do."""
    out = _asset(f"typed-{type_name}.png", exclude)
    if not out.exists():
        ids = [c for c, t, _ in sources(exclude) if t == type_name]
        raw, soft, wts = stack_of(ids)
        arts = [art_of(c) for c in ids]
        v, k, _ = mode(soft, raw=raw, weights=wts, arts=arts)
        have = k >= min(TYPED_MIN, len(set(arts)))
        # one print of each artwork for the band (its sharpest)
        first = {}
        for i, c in sorted(enumerate(ids), key=lambda p: not sharp(p[1])):
            first.setdefault(arts[i], i)
        keep_i = sorted(first.values())
        ids, raw = [ids[i] for i in keep_i], raw[keep_i]
        r = raw.astype(np.float32)
        ok = _band_plates(ids)
        if ok is None:                    # no TCG Live extract: the prints near the type's smooth field
            field = cv2.medianBlur(np.clip(np.median(r, 0), 0, 255).astype(np.uint8), 31).astype(np.float32)
            ok = np.abs(r - field).max(-1) < TYPED_OFF
        keen = np.array([sharp(c) for c in ids])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # pixels no print shows: nan
            med_sharp = np.nanmedian(np.where((ok & keen[:, None, None])[..., None], r, np.nan), 0)
            med_all = np.nanmedian(np.where(ok[..., None], r, np.nan), 0)
        band = np.where(np.isnan(med_sharp), med_all, med_sharp)
        below = box((0, BAR_BOTTOM + 3, W, H))
        v[below] = np.nan_to_num(band)[below]
        have[below] = ~np.isnan(band[..., 0])[below]
        save_rgba(np.dstack([v, have * 255.0]), out)
    return _rgba(out)


def _band_plates(ids):
    """bool N x H x W: where each print shows its glitter band, its white plate dark (a splash, spark or the Pokemon
    over the frame carries a white plate: megaretype); None without the TCG Live extract."""
    if not tcg.TCGLIVE:
        return None
    try:
        return np.stack([megaretype.layers(c)[1] < PLATE_DARK for c in ids])
    except (ValueError, SystemExit, OSError):
        return None


# ---------------------------------------------------------------- the frame of a type and layout
def frame_zone(chrome_have):
    """bool HxW: the frame (not the art window, not the panel): border, bar, window bar, glitter strip, the bottom,
    and the chrome pieces hanging from the bar (a Stage card's ring and strip, the silver line under a Basic's bar)."""
    fz = np.zeros((H, W), bool)
    fz[:, :BORDER_L] = fz[:, BORDER_R:] = True
    fz[:BAR_BOTTOM] = True
    fz |= box(WINDOW_BAR) | box(STRIP_L)
    fz[BOTTOM:] = True
    top = (chrome_have & box((0, 0, W, LAYOUT_ROWS))) | box((0, 0, W, BAR_BOTTOM))
    n, labels = cv2.connectedComponents(top.astype(np.uint8), connectivity=4)
    fz |= labels == labels[10, 300]
    return fz


def _fill(rgb, known, hole, steps):
    """hole pixels from the known ones round them: normalized Gaussian blur, each wider step (sx, sy) only where the
    closer one has little to go on."""
    out = rgb.copy()
    left = hole.copy()
    k = known.astype(np.float32)
    for sx, sy in steps:
        num = cv2.GaussianBlur(rgb * k[..., None], (0, 0), sigmaX=sx, sigmaY=sy)
        den = cv2.GaussianBlur(k, (0, 0), sigmaX=sx, sigmaY=sy)
        ok = left & (den > 0.05)
        out[ok] = (num / np.maximum(den, 1e-6)[..., None])[ok]
        left &= ~ok
    if left.any():
        u8 = np.clip(out, 0, 255).astype(np.uint8)
        out[left] = cv2.inpaint(u8, left.astype(np.uint8), 5, cv2.INPAINT_TELEA)[left].astype(np.float32)
    return out


def _grain(rgb, known, hole, shift=90):
    """The band's grain (what a 1.2 px blur takes off) laid over filled holes from known band further along x."""
    grain = rgb - cv2.GaussianBlur(rgb, (0, 0), 1.2)
    for dx in (shift, -shift, 2 * shift, -2 * shift):
        src = np.roll(grain * known[..., None], dx, axis=1)
        ok = hole & np.roll(known, dx, axis=1)
        rgb[ok] += src[ok]
        hole = hole & ~ok
    return rgb


@functools.lru_cache(maxsize=40)
def frame_of(type_name, layout, exclude=(), printed="a"):
    """(rgb HxWx3, alpha HxW) of the frame for a type and layout (0 Basic, 1 Stage 1, 2 Stage 2), the art window and
    the panel left open; built from chrome and typed, each print's own words taken off and filled."""
    out = _asset(f"frame-{printed}-{type_name}-{layout}.png", exclude)
    if out.exists():
        rgba = load_rgba(out)
        return rgba[..., :3], rgba[..., 3] / 255
    from . import fairy
    base = megaretype.DERIVED.get(type_name, type_name)
    crgb, chave = chrome(exclude, printed)[min(layout, 2)]
    argb, ahave = chrome(exclude, None)[min(layout, 2)]      # both renderings: where this one's prints say nothing
    crgb = np.where((~chave & ahave)[..., None], argb, crgb)
    chave = chave | ahave
    trgb, thave = typed(base, exclude)
    # the border and the window bar print alike on every type: no type's prints are read there
    steady = box((0, 0, BORDER_L, H)) | box((BORDER_R, 0, W, H)) | box((0, COPYRIGHT[1] - 3, W, H)) | box(WINDOW_BAR)
    steady &= ~box((0, 0, W, LAYOUT_ROWS))
    thave = thave & ~steady
    # they are silver: a saturated mode there is a splash colour enough prints share (5ban's pure yellows and reds)
    from .imaging import hsv
    chave = chave & ~(steady & (hsv(crgb)[1] > STEADY_SAT))
    fz = frame_zone(chave)
    # chrome where the type's prints agree with it (more prints) or show nothing; the type's own where they differ
    # (Darkness's white row labels), save in the top rows, where the type's prints mix layouts: there the layout's
    same = thave & chave & (np.abs(trgb - crgb).max(-1) < 2 * MODE_NEAR)
    top = box((0, 0, W, LAYOUT_ROWS)) & ~box((0, 0, W, BAR_BOTTOM)) | box(TAB_BOX)
    use_chrome = chave & (same | ~thave | top)
    rgb = np.where(use_chrome[..., None], crgb, trgb)
    have = (chave | thave) & fz
    # what each print sets for itself
    yy, xx = np.mgrid[:H, :W]
    icon = np.hypot(xx - ICON[0], yy - ICON[1]) < ICON[2]
    lum = luminance(rgb)
    bar_lum = float(np.median(lum[box(NAME_BOX) & thave & ~use_chrome]))     # the bar's own (Darkness: dark)
    dark = lum < min(DARK_LIKE, bar_lum - DARK_BELOW)
    words = box(NAME_BOX) & ((np.abs(rgb - NAME_FILL).max(-1) < NAME_LIKE) | dark)
    hole = dilate(words, 2) & box(NAME_BOX)
    # HP dark, white on Darkness (its first figure is chrome: most Mega ex print 3xx)
    figures = box(HP_BOX) & ~icon & (dark | (lum > 215))
    hole |= dilate(figures, 2) & box(HP_BOX) & ~icon
    for b in [FOOT_PRINT, COPYRIGHT]:
        hole |= box(b)
    # the weakness row: the icons' places and what stands out of the band in its words' and values' boxes (the type's
    # prints may all print the same weakness); the band between shows in the type's prints
    u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    marks = np.abs(rgb - cv2.medianBlur(u8, 21).astype(np.float32)).max(-1) > ROW_MARK
    slots = np.zeros((H, W), bool)
    for x in [compose.WEAK_ICON_X, compose.RES_ICON_X] + list(RETREAT_XS):
        slots |= np.hypot(xx - x, yy - compose.ROW_Y) < ROW_ICON_R + ROW_ICON_CLEAR
    for b in ROW_VALUES + ROW_LABELS:
        hole |= dilate(marks & box(b), 2) & box(b)
    hole |= slots
    hole |= fz & ~have
    hole &= fz
    if layout:                           # the "Evolves from" strip: each row its own silver, read right of the words
        (y0, y1), (x0, x1), (f0, f1) = EVOLVES_ROWS, EVOLVES_X, EVOLVES_FREE
        for y in range(y0, y1):
            free = chave[y, f0:f1]
            if free.mean() > 0.6:
                rgb[y, x0:x1] = np.median(crgb[y, f0:f1][free], axis=0)
                hole[y, x0:x1] = False
    bar = fz & box((0, 0, W, BAR_BOTTOM + 3))
    rgb = _fill(rgb, bar & ~hole & thave & ~use_chrome & ~icon, hole & bar, ((10, 2), (30, 5), (90, 15)))
    # the border's holes from the border; the type's band (weakness row, footer, glitter strip) from its own band,
    # its words and the chrome on it left out
    u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    wordy = dilate(np.abs(rgb - cv2.medianBlur(u8, 15).astype(np.float32)).max(-1) > WORDY, 1)
    edge = box((0, 0, BORDER_L, H)) | box((BORDER_R, 0, W, H)) | box((0, COPYRIGHT[1] - 3, W, H))
    zone = hole & ~bar & edge
    if zone.any():
        known = fz & ~hole & edge & ~wordy
        rgb = np.where(zone[..., None], _fill(rgb, known, zone, ((3, 3), (10, 4), (30, 8), (90, 20))), rgb)
    # the band: a smooth field of the type's colour through its agreed pixels, those far off it left out (splashes two
    # prints share), then the holes and those from the field with the band's grain; the weakness row's band along
    # its rows (its rules above and below are chrome)
    band = fz & ~edge & ~bar & (~use_chrome | hole)
    known = band & ~hole & ~wordy & ~chave
    # the band's own colours: those of its weakness row (BAND_RANGE percentiles); a pixel well outside them is a splash
    # its prints share (no white plate under it), not band
    ref = rgb[known & box((0, ROW_BAND[0], W, ROW_BAND[1]))]
    stray = np.zeros((H, W), bool)
    if len(ref) > 500:
        lo, hi = np.percentile(ref, BAND_RANGE, axis=0)
        stray = known & ((rgb < lo - BAND_SLACK) | (rgb > hi + BAND_SLACK)).any(-1)
        known &= ~stray
    hole = hole | stray
    # the row's band from its own rows; the rest (footer, strip) from the whole band, the row's (filled) included: a
    # heavily splashed type's prints show next to none of its footer's band
    for rows, steps in ((ROW_BAND, ((20, 0.8), (60, 1.5), (180, 3))), (None, ((8, 4), (25, 8), (80, 20)))):
        part = box((0, rows[0], W, rows[1])) if rows else ~box((0, ROW_BAND[0], W, ROW_BAND[1]))
        k = known & part if rows else (known | (band & box((0, ROW_BAND[0], W, ROW_BAND[1])))) & ~wordy
        smooth = _fill(rgb, k, band & part, steps)
        off = k & part & (np.abs(rgb - smooth).max(-1) > BAND_OFF)
        k &= ~off
        smooth = _fill(rgb, k, band & part, steps)
        zone = band & part & (hole | off)
        rgb = np.where(zone[..., None], _grain(smooth, k, zone), rgb)
    alpha = fz.astype(np.float32)
    if type_name in megaretype.DERIVED:      # Fairy: its base type's frame in its colours (fairy.colour)
        typed_px = fz & ~chave
        rgb = np.where(typed_px[..., None], fairy.colour(rgb), rgb)
    save_rgba(np.dstack([rgb, alpha * 255]), out)
    return rgb, alpha


# ---------------------------------------------------------------- the ex logo
@functools.lru_cache(maxsize=4)
def logo(exclude=()):
    """((crop, alpha, x0, y0, (x0, y0)), left x, right x) like frame.ex_logo: the Mega ex logo."""
    out = _asset("logo.png", exclude)
    pad, y0, width, y1 = LOGO_PAD
    if not out.exists():
        from . import modern
        crops, groups, yellow = [], [], []
        m = LOGO_SEARCH
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for c, t, _ in sharp_first(sources(exclude), key=lambda s: s[0]):
                cover = modern._drawn(modern._name, modern.read_card(c))["logo"]
                cols = np.flatnonzero((cover > 0.5).any(axis=0))
                x0 = int(cols[0]) - pad
                crop = tcg.scan(c)[y0 - m:y1 + m, x0 - m:x0 + width + m, :3].astype(np.float32)
                crops.append(crop)
                yellow.append((np.abs(crop - NAME_FILL).max(-1) < NAME_LIKE).astype(np.float32))
                groups.append(TYPES.index(t))
        # each print's logo lies a pixel or two off where the composers set it: its yellow aligned on the first
        # print's to a fraction of a pixel, the sprite then set at the median of those offsets
        win = cv2.createHanningWindow(yellow[0].shape[::-1], cv2.CV_32F)
        shifts = [cv2.phaseCorrelate(yellow[0], yel, win)[0] for yel in yellow]
        mdx, mdy = np.median([s[0] for s in shifts]), np.median([s[1] for s in shifts])
        h2, w2 = y1 - y0, width
        aligned = []
        for crop, (dx, dy) in zip(crops, shifts):
            move = np.float32([[1, 0, -(dx - mdx) - m], [0, 1, -(dy - mdy) - m]])
            aligned.append(cv2.warpAffine(crop, move, (w2, h2), flags=cv2.INTER_CUBIC))
        aligned = np.clip(np.stack(aligned), 0, 255)
        _, k, g = mode(aligned.astype(np.uint8), groups=groups)
        v = np.median(aligned, 0)
        shape = (k >= max(4, len(crops) // 3)) & (g >= CHROME_TYPES)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(shape.astype(np.uint8))
        shape = labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        from .imaging import fill_holes
        shape = fill_holes(shape)
        alpha = cv2.GaussianBlur(shape.astype(np.float32), (3, 3), 0.6)
        save_rgba(np.dstack([v, alpha * 255]), out)
    rgba = load_rgba(out)
    crop, alpha = rgba[..., :3], rgba[..., 3] / 255
    cols = np.flatnonzero((alpha > 0.5).any(axis=0))
    return (crop, alpha, 0, y0, (0, y0)), int(cols[0]), int(cols[-1]) + 1


# ---------------------------------------------------------------- the panel
@functools.lru_cache(maxsize=32)
def panel_params(type_name, exclude=()):
    """(a, b) per channel: the panel over art x is a + b * x (the type's tint and how much art shows)."""
    base = megaretype.DERIVED.get(type_name, type_name)
    out = _asset(f"panel-{base}.npz", exclude)
    if not out.exists():
        fits = []
        for c, t, _ in sources(exclude):
            if t != base:
                continue
            s = tcg.scan(c)[..., :3]
            med = cv2.medianBlur(np.clip(s, 0, 255).astype(np.uint8), 15).astype(np.float32)
            plain = np.abs(s - med).max(-1) < 18
            x0, y0, x1, y1 = PANEL[0] + 20, 600, PANEL[2] - 15, PANEL[3] - 8
            p = s[y0:y1, x0:x1][plain[y0:y1, x0:x1]]
            a = s[150:470, 60:680].reshape(-1, 3)
            qp, qa = np.percentile(p, PANEL_QS, axis=0), np.percentile(a, PANEL_QS, axis=0)
            fit = []
            for ch in range(3):
                bb, aa = np.polyfit(qa[:, ch], qp[:, ch], 1)
                fit.append((aa, max(bb, 0.0)))
            fits.append(fit)
        fits = np.median(np.array(fits), 0)            # channels x (a, b)
        np.savez(out, a=fits[:, 0], b=fits[:, 1])
    d = np.load(out)
    a, b = d["a"].astype(np.float32), d["b"].astype(np.float32)
    if type_name in megaretype.DERIVED:
        from . import fairy
        a = fairy.colour((a + 127.5 * b)[None])[0] - 127.5 * b
    return a, b


def panel(art, type_name, exclude=()):
    """The panel over art (HxWx3): a + b * art."""
    a, b = panel_params(type_name, exclude)
    return np.clip(a + b * art, 0, 255)


def unpanel(img, type_name, exclude=()):
    """The art under a print's panel, the panel's map undone (a channel the panel keeps none of stays as printed)."""
    a, b = panel_params(type_name, exclude)
    return np.where(b > 0.05, (img - a) / np.maximum(b, 0.05), img)


# ---------------------------------------------------------------- the weakness row as the prints set it
def _row_slots(card_id):
    """[(energy type, centre x, centre y)] of the row icons a print sets (from its data; ROW_ICON_SHIFT measured)."""
    from . import modern
    c = modern.read_card(card_id)
    dx, dy = ROW_ICON_SHIFT
    out = []
    for side, x in (("weakness", compose.WEAK_ICON_X), ("resistance", compose.RES_ICON_X)):
        if c[side]:
            out.append((c[side]["type"], x + dx, compose.ROW_Y + dy))
    out += [("Colorless", RETREAT_XS[i], compose.ROW_Y + dy) for i in range(min(c["retreat"], len(RETREAT_XS)))]
    return out


@functools.lru_cache(maxsize=4)
def row_pieces(exclude=()):
    """{"labels": coverage HxW of "weakness", "resistance", "retreat"; "ink": their ink (light bands' prints);
    "icons": {type: (rgb, alpha) ICON_CROP square, centred}}: lifted off the sharp prints (median), since the Mega ex
    row's words are lighter than Gill Sans Medium set in DARK_INK, and its icons are not the regular cards' artwork."""
    out = _asset("row.npz", exclude)
    n = ICON_CROP
    if not out.exists():
        src = [(c, t) for c, t, _ in sources(exclude) if sharp(c)]
        labels, inks, crops = [], [], {}
        for c, t in src:
            s = tcg.scan(c)[..., :3]
            if t != "Darkness":
                lum = luminance(s)
                bg = cv2.medianBlur(np.clip(lum, 0, 255).astype(np.uint8), 21).astype(np.float32)
                cov = np.zeros((H, W), np.float32)
                for b in ROW_LABELS:
                    x0, y0, x1, y1 = b
                    core = np.percentile(lum[y0:y1, x0:x1], 3)
                    cov[y0:y1, x0:x1] = np.clip((bg[y0:y1, x0:x1] - lum[y0:y1, x0:x1])
                                                / max(float(np.median(bg[y0:y1, x0:x1]) - core), 30), 0, 1)
                labels.append(cov)
                inks.append(np.median(s[cov > 0.9], axis=0))
            for typ, cx, cy in _row_slots(c):
                m = np.float32([[1, 0, n / 2 - cx], [0, 1, n / 2 - cy]])
                crops.setdefault(typ, []).append(cv2.warpAffine(s, m, (n, n), flags=cv2.INTER_LINEAR))
        icons = {t: np.median(np.stack(v), 0) for t, v in crops.items()}
        np.savez_compressed(out, labels=np.median(np.stack(labels), 0), ink=np.median(np.stack(inks), 0),
                            **{f"icon_{t}": v for t, v in icons.items()})
    d = np.load(out)
    yy, xx = np.mgrid[:n, :n]
    alpha = np.clip(ROW_ICON_R + 0.5 - np.hypot(xx - n / 2, yy - n / 2), 0, 1).astype(np.float32)
    icons = {k[5:]: (d[k].astype(np.float32), alpha) for k in d.files if k.startswith("icon_")}
    return {"labels": d["labels"].astype(np.float32), "ink": d["ink"].astype(np.float32), "icons": icons}


def row(canvas, card, fill, exclude=()):
    """The weakness row: its words lifted off the prints (white on Darkness), the values as compose sets them, the
    energy icons the prints' own (a type no Mega ex prints there: the Mega Evolution icon)."""
    pieces = row_pieces(exclude)
    label_ink = compose.WHITE if white_text(card["type"]) else pieces["ink"]
    with layers.kind("row_text"):
        ts.stamp(canvas, pieces["labels"], label_ink)
    bare = {**card, "retreat": 0}
    with layers.recording() as drawn:
        scratch = np.zeros((H, W, 4), np.float32)
        compose.weakness_row(scratch, bare, fill, None, labels=False)
    values = drawn.get("row_text")
    if values is not None:
        with layers.kind("row_text"):
            ts.stamp(canvas, values, fill)
    dx, dy = ROW_ICON_SHIFT
    slots = [(card[s]["type"], x) for s, x in (("weakness", compose.WEAK_ICON_X), ("resistance", compose.RES_ICON_X))
             if card[s]]
    slots += [("Colorless", x - dx) for x in RETREAT_XS[:card["retreat"]]]
    n = ICON_CROP
    with layers.kind("row_icon"):
        for typ, x in slots:
            base = megaretype.DERIVED.get(typ, typ)
            if base in pieces["icons"] and typ == base:
                rgb, alpha = pieces["icons"][base]
                put_sprite(canvas, (rgb, alpha, n / 2, n / 2, (0, 0)), x + dx, compose.ROW_Y + dy)
            else:
                compose.energy(typ, x + dx, compose.ROW_Y + dy, compose.ROW_ICON_R, canvas)


# ---------------------------------------------------------------- the card
def white_text(type_name):
    return type_name == "Darkness"


def ink(type_name):
    return compose.WHITE.copy() if white_text(type_name) else np.array(frame.DARK_INK, np.float32)


def keep_mask():
    m = np.zeros((H, W), np.float32)
    for b in KEEP:
        m[box(b)] = 1
    return m


def name_card(card):
    """The card as the name bar sets it: "Mega <Name>" at the name's full size, no small prefix; another prefix (a
    regional form's, Dawn Wings) stays small, as the ex prints set it."""
    if card.get("prefix", "") not in ("", "Mega"):
        return {**card, "family": "ex"}
    full = f"{card.get('prefix', '')} {card['name']}".strip()
    return {**card, "prefix": "", "name": full, "family": "ex"}


def compose_card(card, art, panel_mix=1.0, panel_pop=None, pop=None, exclude=(), layout=None, keep=True, printed="b",
                 badge=True, rule=None, portrait=None, clean=False, hybrid=False, text_ink=None):
    """-> RGBA float32 733x1024. card: compose's card dict (type, prefix "Mega", name, hp, abilities, attacks,
    weakness, resistance, retreat, illustrator, reg_mark, set_code, number, year, stage, evolves_from); art: full-bleed
    RGB(A) 733x1024. panel_mix: the panel's share over the art (1: as printed); panel_pop (HxW 0..1): where the panel
    thins; pop (HxW 0..1): where the frame thins and the art shows; keep: the KEEP pieces (name bar, badge, weakness
    row to the foot) stay whole there. layout: the text block's layout (default mega_layout). printed: the frame's
    rendering, "a" or "b" (printing; set_printing of the card's set). Words are set after the frame, so they stay
    on top of what pops. badge: the "Mega-Evolved form of" badge (False: a card that is no Mega, a GX set in this
    frame, shows the art there; a Stage card's "Evolves from" strip then runs on to where the ex cards end theirs).
    rule: None (as printed: the Mega Evolution ex rule) or ("ex", prizes): the rule box re-lettered as the Pokemon ex
    rule (exrule.py). portrait: (rgb, alpha) for the evolution portrait (default: stage.portrait's). clean: the frame
    with its typed parts made again (megaclean.frame: no smears where the prints' names were, no splash colours);
    without the badge, the under-bar of the Mega Evolution sets' ex that are no Mega (megaclean.underbar).
    hybrid: the hybrid look (compose's "hybrid", made for an XY Mega's illustration): no panel, no window bar
    or its shadow (OPEN_ROWS) and no glitter strip beside the panel (STRIP_L): the art runs behind the abilities and
    attacks to the border, set white with a dark keyline (compose.ART_EDGE), their red names with a white one; or in
    text_ink: (fill RGB, keyline or None), as the illustration was made for (an XY Mega's: XY's own ink)."""
    t = card["type"]
    st = min(int(card.get("stage") or 0), 2) if card.get("stage") != stage.MEGA else 1
    named = name_card(card)
    canvas = np.zeros((H, W, 4), np.float32)
    canvas[..., :3] = art[..., :3]
    # panel (clean: from the row under the window bar, as the prints have it: megaclean.PANEL_TOP)
    m = box(PANEL).astype(np.float32) * (0.0 if hybrid else panel_mix)
    if clean and not hybrid:
        from . import megaclean
        m[megaclean.PANEL_TOP:PANEL[1], PANEL[0]:PANEL[2]] = panel_mix
    if panel_pop is not None:
        m = m * (1 - panel_pop)
    canvas[..., :3] = canvas[..., :3] * (1 - m[..., None]) + panel(art[..., :3], t, exclude) * m[..., None]
    # frame
    if clean:                           # without the badge: the under-bar the ex that are no Mega print there
        from . import megaclean
        rgb, fa = megaclean.frame(t, st, printed, badge=badge)
    else:
        rgb, fa = frame_of(t, st, exclude, printed)
    rgb, fa = rgb.copy(), fa.copy()
    if not badge and not clean:         # no Mega: its badge band off, the art there; the border where it overhangs
        x0, y0, x1, y1 = megarule.BADGE  # it: the border's own rows from under the badge, mirrored up
        fa[BAR_BOTTOM + 1:y1, x0:BORDER_R] = 0
        rows = np.arange(BAR_BOTTOM + 1, y1)
        rgb[rows, BORDER_R:] = rgb[2 * y1 - rows, BORDER_R:]
    if hybrid:                          # no panel: the window bar, its shadow and the strip beside the panel off
        y0, y1 = OPEN_ROWS
        fa[y0:y1, BORDER_L:BORDER_R] = 0
        fa[box(STRIP_L)] = 0
    if rule is not None:
        from . import exrule
        rgb = exrule.reletter(rgb, printed, *rule)
    if pop is not None:
        fa *= 1 - pop * ((1 - keep_mask()) if keep else 1)
    canvas[..., :3] = canvas[..., :3] * (1 - fa[..., None]) + rgb * fa[..., None]
    with layers.kind("frame"):
        layers.record(fa)
    canvas[..., 3] = tcg.scan(sources()[0][0])[..., 3]                # rounded corners
    if t in megaretype.DERIVED:          # Fairy: its base type's frame in its colours, its own name-bar icon
        with layers.kind("type_icon"):
            compose.energy(t, ICON[0], ICON[1], meframe.ICON[2] + 0.5, canvas, kind="name")
    if st:
        sprite = meframe.stage_sprite(st)
        stage.paste(canvas, sprite, stage.part_mask(("disc",)))
        pic = portrait if portrait is not None else stage.portrait(named)
        if pic is not None:
            stage.put_portrait(canvas, *pic)
        stage.evolves_line(canvas, card["evolves_from"], min(stage.EVOLVES_RIGHT, stage.MEGA_STRIP_END - stage.STRIP_PAD))
    if badge:
        brgb, ba = megarule.rebuilt_badge(named)
        x0, y0, x1, y1 = megarule.BADGE
        with layers.kind("badge"):
            canvas[y0:y1, x0:x1, :3] = canvas[y0:y1, x0:x1, :3] * (1 - ba[..., None]) + brgb * ba[..., None]
            layers.record(np.pad(ba, ((y0, H - y1), (x0, W - x1))))
    hp_ink = compose.WHITE if white_text(t) else HP_INK
    # the name as the composers set it (their room for the logo), then the logo LOGO_GAP px past the name's yellow, as
    # the prints set it
    sprite, left, right = logo(exclude)
    blank = (sprite[0], np.zeros_like(sprite[1]), *sprite[2:])
    before = canvas[..., :3].copy()
    compose.name_bar_text(canvas, named, frame.profile(t), ex=True, logo=(blank, left, right),
                          inks={"name": (NAME_FILL, NAME_OUTLINE), "hp": (hp_ink, None)})
    inked = (np.abs(canvas[..., :3] - before).max(-1) > 1) & (np.abs(canvas[..., :3] - NAME_FILL).max(-1) < NAME_LIKE)
    cols = np.flatnonzero(inked[44:88, :LOGO_LIMIT].sum(0) >= 2)
    crop, alpha = sprite[0], sprite[1]
    own = np.flatnonzero(((np.abs(crop - NAME_FILL).max(-1) < NAME_LIKE) & (alpha > 0.5)).sum(0) >= 2)
    x = (cols[-1] + 1 + LOGO_GAP - own[0]) if len(cols) and len(own) else None
    with layers.kind("logo"):
        if x is not None:
            put_sprite(canvas, sprite, x, sprite[3])
    fill, edge = text_ink or ((compose.WHITE.copy(), compose.ART_EDGE) if hybrid else (ink(t), None))
    compose.text_block(canvas, card, fill, edge, layout=layout or mega_layout, min_tracking=compose.EX_MIN_TRACK)
    fill = ink(t)                                         # the weakness row lies on the band, as printed
    row(canvas, card, fill, exclude)
    # compose's copyright line is set off the card; the prints' is heavier and darker (Gill Sans Medium, COPYRIGHT)
    compose.footer(canvas, card, white_text(t), shift={"copyright": (0, H)})
    with layers.kind("footer"):
        ts.stamp(canvas, ts.coverage([dict(text=f"©{card['year']} Pokémon / Nintendo / Creatures / GAME FREAK",
                                           **COPYRIGHT_TEXT)]), COPYRIGHT_INK)
    return canvas


def mega_layout(laid, pitch):
    """Abilities then attacks as the Mega ex prints stack them (measured on the 16 sharp prints: each block of compose's
    layout moved onto the print's ink): from a fixed top (name cap 558 under an Ability, 598 over an attack), BLOCK_GAP
    after each block's last line band; a lone attack centred on LONE_CENTRE; a stack running past STACK_BOTTOM moved
    up. laid: [(kind, block, lines)] -> (each block's name cap top, whether it fits)."""
    heights = [(compose.NAME_TO_BODY + pitch * (len(lines) - 1)) if lines else compose.NAME_ROW_H
               for _, _, lines in laid]
    if len(laid) == 1 and laid[0][0] == "attack":
        top = round(LONE_CENTRE - heights[0] / 2)
    else:
        top = FIRST_TOP[laid[0][0]]
    tops = []
    for h in heights:
        tops.append(top)
        top += h + BLOCK_GAP
    bottom = tops[-1] + heights[-1]
    if bottom > STACK_BOTTOM:
        shift = min(bottom - STACK_BOTTOM, tops[0] - compose.BLOCK_TOP_MIN)
        tops = [t - shift for t in tops]
        bottom -= shift
    return tops, compose.BLOCK_TOP_MIN <= tops[0] and bottom <= compose.BLOCK_BOTTOM_MAX - pitch


def build(exclude=()):
    """Every asset, for every type, layout and printing (the logo needs typeset configured: it lays the prints' names
    out to find their logos)."""
    for t in TYPES + ("Fairy",):
        panel_params(t, exclude)
        for L in (0, 1, 2):
            for p in ("a", "b"):
                frame_of(t, L, exclude, p)
    logo(exclude)
