"""XY (Generation 6) Pokemon-EX frame assets, built once from XY-era Pokemon-EX scans and cached.

An XY Pokemon-EX prints its illustration over the whole card. Over the illustration lie the name bar, the art
window's bottom bar and, under it, a panel in the type's colour (x 30-702, down to y 995) that holds the attacks, the
weakness row, the "Pokemon-EX rule" box and the footer; the Pokemon and its effects pop out over all of it. Every print
of a type shares those pieces pixel for pixel, so they are read off the type's prints: at each pixel, the value most
prints agree on (consensus), each print's own words, numbers and icons masked out first; what every print covers is
rebuilt by LaMa.

panel(type)        RGBA 733x1024: the panel with the window's bottom bar, the weakness row's lines and the rule box;
                   its words, numbers and icons taken off (xycompose sets them again)
rule_box(type)     the rule box alone, set again over the art popping out over the panel
bar(type, stage)   RGBA 733x1024: the name bar: a Basic EX's (stage False), or a Mega EX's with its "Evolves from"
                   strip and portrait ring (stage True), its lettering, name, ex logo and HP taken off
consensus(...)     the value most prints agree on at each pixel; own_print(scan) what a print has of its own

Positions are at 733x1024 on the pokemontcg.io scans (734 px wide, resized like every scan by tcg.scan).
"""
import functools

import cv2
import numpy as np

from . import cache, inpaint, tcg
from .imaging import dilate, fill_holes, hsv, load_rgba, luminance, save_rgba

W, H = 733, 1024
ASSET_VERSION = "1"

# Regular (not full art) Pokemon-EX of XY, Generations and the XY Black Star Promos, per type. Basic EX for the
# panel and the Basic name bar; Mega EX ("M ... EX", TCGdex stage MEGA) for the Stage name bar.
REFS = {
    "Water": {
        "basic": ["xy1-29", "xy3-20", "xy5-38", "xy5-54", "xy7-25", "xy8-34", "xy10-20", "xyp-XY20", "xyp-XY30",
                  "xyp-XY102", "xyp-XY106"],
        "mega": ["xy1-30", "xy8-35", "xyp-XY87"],
        # the name bar's references: the prints whose bar is the same picture pixel for pixel (its plates' frosting
        # included; XY20's, XY30's and Kyurem-EX's differ by 10-30 levels)
        "bar": ["xy5-54", "xy10-20", "xyp-XY102", "xyp-XY106", "xyp-XY133", "xy3-20"],
    },
}
# pokemontcg.io scans come in two colourings of the same frame, some 15-20 RGB levels apart (the rule box's gold is
# 233,203,43 on one, 233,195,60 on the other: BREAKpoint, Generations and some promos, e.g. xy9-26, g1-17,
# xyp-XY41): every reference of a type is of the first, or their consensus mixes the two.
GRENINJA_EX = "xyp-XY20"         # the XY Greninja-EX: layout, icons, ex logo, promo star (xycompose)

TOL = 14.0                       # RGB levels (max channel) within which two prints agree on a pixel
BAR_AGREE = 2                    # prints that must agree on a bar pixel (they print the same picture; art popping out
                                 # over it differs print to print): fewer, and LaMa rebuilds it
PANEL = (30, 703, 995)           # x0, x1, y1 of the type's panel
PANEL_TOP = 528                  # its top, under the window's bottom bar
WINDOW_BAR = (506, 535)          # rows of the window's bottom bar (black tube, gold line, silver sleeve)
RING = (80.5, 113.5, 56.5)       # a Mega EX's portrait ring: centre x, y, outer radius (xy1-30; stage.XY_DISC: its disc)
RING_DISC_R = 50.0               # the portrait disc inside it (the ring's silver from here out)

# What each print has of its own, masked before the consensus: x0, y0, x1, y1.
NAME_ZONE = (150, 28, 525, 102)          # name, "M", EX logo (dark or gold on the name plate)
HP_ZONE = (536, 32, 648, 98)             # "HP" and its figures
TAB_ZONE = (24, 28, 150, 76)             # BASIC / MEGA lettering
STRIP_ZONE = (140, 99, 470, 115)         # a Mega EX's "Evolves from ..." line (dark on the strip's gold; the strip's
                                         # own edge rows above and below it are dark too)
TEXT_ZONE = (30, 536, 703, 864)          # abilities and attacks
ROW_BOXES = [(58, 888, 160, 926), (188, 888, 300, 926), (138, 934, 330, 976)]   # weakness, resistance, retreat
LABEL_BOXES = [(58, 869, 144, 894), (186, 869, 280, 894), (58, 940, 126, 965)]   # their labels (xycompose lifts them)
FOOTER_BOXES = [(34, 970, 210, 996), (370, 962, 572, 996), (560, 962, 702, 996)]  # (c) line, Illus., number


def _asset(name):
    return cache.path("assets", f"xy-v{ASSET_VERSION}", name)


def dark_ink(rgb, box, diff=34, median=45, holes=True):
    """bool HxW: pixels inside box darker than the median around them by `diff` (print on a light panel)."""
    x0, y0, x1, y1 = box
    lum = np.clip(luminance(rgb), 0, 255).astype(np.uint8)
    crop = cv2.copyMakeBorder(lum[y0:y1, x0:x1], median, median, median, median, cv2.BORDER_REFLECT)
    bg = cv2.medianBlur(crop, median)
    ink = (bg.astype(np.int16) - crop.astype(np.int16)) > diff
    if holes:
        ink = fill_holes(ink, max_area=300)
    out = np.zeros(rgb.shape[:2], bool)
    out[y0:y1, x0:x1] = ink[median:-median, median:-median]
    return out


def _box(mask, box):
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = True


def tab_letters(rgb):
    """bool HxW: the BASIC / MEGA lettering on the tab (dark outline, light fill) against the tab's silver."""
    x0, y0, x1, y1 = TAB_ZONE
    lum = np.clip(luminance(rgb), 0, 255).astype(np.uint8)
    crop = cv2.copyMakeBorder(lum[y0:y1, x0:x1], 31, 31, 31, 31, cv2.BORDER_REFLECT)
    bg = cv2.medianBlur(crop, 31).astype(np.int16)
    letters = np.abs(crop.astype(np.int16) - bg) > 26
    letters = fill_holes(letters, max_area=200)[31:-31, 31:-31]
    out = np.zeros(rgb.shape[:2], bool)
    out[y0:y1, x0:x1] = letters
    return out


def own_print(scan, mega=False):
    """bool HxW: what an XY EX print has of its own over the shared frame: name, ex logo, HP, lettering, abilities and
    attacks, the weakness row's values and icons, the footer's words."""
    rgb = scan[..., :3]
    hue, sat, val = hsv(rgb)
    out = np.zeros((H, W), bool)
    lum = luminance(rgb)
    zone = np.zeros((H, W), bool)
    _box(zone, NAME_ZONE)
    gold = (hue > 30) & (hue < 62) & (sat > 0.45) & (val > 0.45)
    out |= zone & ((lum < 150) | gold)             # the letters and their soft edges (the plate is lighter)
    zone[:] = False
    _box(zone, HP_ZONE)
    out |= zone & (lum < 150)
    if mega:
        zone[:] = False
        _box(zone, STRIP_ZONE)
        out |= zone & (lum < 100)
    text = dark_ink(rgb, TEXT_ZONE)
    red = (((hue < 15) | (hue > 340)) & (sat > 0.45) & (val > 0.4))
    zone[:] = False
    _box(zone, TEXT_ZONE)
    text |= zone & red                              # Ability badge and Ability names
    n, lab, st, cen = cv2.connectedComponentsWithStats(text[:, :210].astype(np.uint8))
    yy, xx = np.mgrid[:H, :W]
    for i in range(1, n):                           # cost icons: a disc round each blob of the cost column
        x, y, w, h, a = st[i]
        if x >= 40 and 8 <= w <= 44 and 8 <= h <= 44 and a > 25:
            cx, cy = cen[i]
            out |= np.hypot(xx - cx, yy - cy) < 21
    out |= text | tab_letters(rgb)
    out = dilate(out, 3)
    for b in ROW_BOXES + FOOTER_BOXES + LABEL_BOXES:
        _box(out, b)
    if mega:                                        # the portrait inside the ring
        out |= np.hypot(xx - RING[0], yy - RING[1]) < 49
    return out


def consensus(stack, masked, tol=TOL, chunk=8):
    """stack: N,H,W,3; masked: N,H,W bool (a print's own pixels, left out). Per pixel the value most prints agree on:
    the print value with the most others within tol, averaged with them. -> (value H,W,3; support H,W: the share of
    the prints that show the pixel which agree; shown H,W: how many show it)."""
    val = np.zeros(stack.shape[1:], np.float32)
    sup = np.zeros(stack.shape[1:3], np.float32)
    shown = (~masked).sum(0).astype(np.float32)
    for y0 in range(0, stack.shape[1], chunk):
        b = stack[:, y0:y0 + chunk]
        ok = ~masked[:, y0:y0 + chunk]
        agree = (np.abs(b[:, None] - b[None, :]).max(-1) <= tol) & ok[:, None] & ok[None, :]
        best = agree.sum(1).argmax(0)
        w = np.take_along_axis(agree, best[None, None], 0)[0].astype(np.float32)
        total = w.sum(0)
        val[y0:y0 + chunk] = (b * w[..., None]).sum(0) / np.maximum(total, 1)[..., None]
        sup[y0:y0 + chunk] = total / np.maximum(shown[y0:y0 + chunk], 1)
    return val, sup, shown


def _stack(ids, mega=False):
    scans = [tcg.scan(i) for i in ids]
    return (np.stack([s[..., :3] for s in scans]), np.stack([own_print(s, mega) for s in scans]))


@functools.lru_cache(maxsize=8)
def _built(type_name, kind):
    """(consensus RGB, support, shown) of a type's Basic ("basic") or Mega ("mega") prints, cached on disk."""
    f = _asset(f"{type_name.lower()}-{kind}-consensus.npz")
    if f.exists():
        d = np.load(f)
        return d["val"], d["sup"], d["shown"]
    ids = REFS[type_name][kind]
    stack, masked = _stack(ids, kind == "mega")
    val, sup, shown = consensus(stack, masked)
    np.savez_compressed(f, val=val, sup=sup, shown=shown)
    return val, sup, shown


# ---------------------------------------------------------------- shapes
# The name bar's outline, traced on Greninja-EX (XY20) and the consensus of the Basic prints: the BASIC tab, the name
# plate's round left end and the black rail under it, the HP plate. A Mega EX's bar ends its tab above the portrait
# ring and hangs the "Evolves from" strip under the name plate.
BASIC_BAR = [(22, 38), (24, 32), (29, 29), (702, 29), (702, 107), (452, 107), (447, 109), (80, 109), (73, 106),
             (69, 99), (68, 88), (69, 79), (72, 73), (66, 70), (29, 70), (24, 67), (22, 62)]
MEGA_BAR = [(22, 38), (24, 32), (29, 29), (702, 29), (702, 107), (478, 107), (468, 115), (140, 115), (140, 74),
            (29, 74), (24, 70), (22, 64)]
# The Pokemon-EX rule box (silver bevel, black header, gold body), traced on the panel: the art does not run over it.
RULE_BOX = [(352, 861), (688, 861), (693, 866), (643, 958), (333, 958), (331, 905), (337, 877)]
MEGA_SPLIT = 470                 # a Stage bar takes the Mega prints' strip left of this,
MEGA_PLATE_X, MEGA_STRIP_Y = 188, 96   # and everything left of where the Basic bar's tab meets its plate, and under it
STRIP_START, STRIP_END, STRIP_BOTTOM = 137, 468, 116   # the strip from the ring's rim to its slanted right end
STRIP_SAMPLE = (400, 446)                # columns every Mega print shows the bare strip in (its line ends sooner)
# The window's bottom bar (a black tube with a gold line, a silver sleeve on its right end): rows 506-534, each row
# the colour most of 19 Water prints show along it (between their Pokemon popping out over it).
TUBE = {506: (95, 92, 89), 507: (100, 97, 94), 508: (111, 108, 106), 509: (32, 30, 28), 510: (8, 6, 5),
        515: (8, 6, 7), 516: (225, 226, 224), 517: (210, 182, 63), 518: (246, 219, 88), 519: (248, 219, 87),
        520: (224, 222, 216), 521: (225, 227, 225), 522: (68, 58, 20), 523: (5, 4, 6), 531: (8, 6, 5),
        532: (59, 60, 58), 533: (59, 60, 58), 534: (43, 29, 20)}
SLEEVE = {506: (245, 248, 251), 508: (247, 249, 250), 509: (179, 183, 182), 510: (164, 163, 162),
          511: (186, 187, 187), 513: (182, 181, 179), 514: (192, 191, 191), 515: (201, 200, 200),
          516: (246, 247, 247), 520: (246, 247, 248), 521: (198, 195, 192), 522: (181, 181, 179),
          523: (166, 165, 161), 524: (161, 157, 153), 525: (139, 136, 132)}
TUBE_X = (44, 548)               # the tube's round left end to where the sleeve starts
SLEEVE_X = (540, 690)            # the sleeve, its right end round
SLEEVE_BOTTOM = 526              # the sleeve is narrower than the tube: rows 506-525
SS = 4


def poly_alpha(points, ss=SS):
    """Anti-aliased coverage HxW of a polygon (733x1024 coordinates)."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (W * ss, H * ss), 0)
    ImageDraw.Draw(img).polygon([(x * ss, y * ss) for x, y in points], fill=255)
    return cv2.resize(np.asarray(img, np.float32) / 255, (W, H), interpolation=cv2.INTER_AREA)


def disc_alpha(cx, cy, r):
    yy, xx = np.mgrid[:H, :W]
    return np.clip(r + 0.5 - np.hypot(xx - cx, yy - cy), 0, 1).astype(np.float32)


def _rows(profile, y0, y1):
    """Per-row colours y0..y1-1 from a sparse {row: rgb} profile, filled between its rows."""
    keys = sorted(profile)
    out = np.zeros((y1 - y0, 3), np.float32)
    for c in range(3):
        out[:, c] = np.interp(np.arange(y0, y1), keys, [profile[k][c] for k in keys])
    return out


def window_bar():
    """RGBA HxW: the window's bottom bar: the tube (round left end, silver inside a dark rim) and the sleeve over its
    right end (round right end)."""
    rgba = np.zeros((H, W, 4), np.float32)
    y0, y1 = WINDOW_BAR
    x0, x1 = TUBE_X
    rgba[y0:y1, x0:x1, :3] = _rows(TUBE, y0, y1)[:, None]
    r, cy = (y1 - y0) / 2, (y0 + y1) / 2 - 0.5
    tube_a = np.maximum(poly_alpha([(x0 + r, y0), (x1, y0), (x1, y1), (x0 + r, y1)]), disc_alpha(x0 + r, cy, r))
    tube_a[:, x1:] = 0
    cap = disc_alpha(x0 + r, cy, r - 3)[..., None]
    cap[:, int(x0 + r + 2):] = 0
    rows = slice(y0 + 3, y1 - 3)
    rgba[rows, :, :3] = rgba[rows, :, :3] * (1 - cap[rows]) + _rows(SLEEVE, y0 + 3, y1 - 3)[:, None] * cap[rows]
    s0, s1 = y0, SLEEVE_BOTTOM
    sx0, sx1 = SLEEVE_X
    rs = (s1 - s0) / 2
    rgba[s0:s1, sx0 - 10:sx1 + 1, :3] = _rows(SLEEVE, s0, s1)[:, None]
    sleeve_a = np.maximum(poly_alpha([(sx0, s0), (sx1 - rs, s0), (sx1 - rs, s1), (sx0 - 8, s1)]),
                          disc_alpha(sx1 - rs, (s0 + s1) / 2 - 0.5, rs))
    rgba[..., 3] = np.maximum(tube_a, sleeve_a) * 255
    return rgba


def _fill(rgb, holes):
    rgba = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.float32)], -1)
    return inpaint.inpaint(rgba, holes)[..., :3]


def bar(type_name, stage=False):
    """RGBA HxW: a type's name bar, lettering, name, ex logo and HP taken off (stage: the Mega EX bar, with the
    "Evolves from" strip and the portrait ring, its disc left for the portrait)."""
    f = _asset(f"{type_name.lower()}-bar-{'stage' if stage else 'basic'}.png")
    if f.exists():
        return load_rgba(f)
    val, sup, shown = _built(type_name, "bar")
    rgb, agree = val.copy(), sup * shown
    if stage:
        # The Mega bar is the Basic bar with the tab cut short over the portrait ring and the "Evolves from" strip under
        # the name plate: the plate and everything right of it are the Basic bar's picture (more prints show it).
        mval, msup, mshown = _built(type_name, "mega")
        own = np.zeros((H, W), bool)
        own[:, :MEGA_PLATE_X] = True
        own[MEGA_STRIP_Y:, :MEGA_SPLIT] = True
        rgb[own], agree[own] = mval[own], (msup * mshown)[own]
        alpha = np.maximum(poly_alpha(MEGA_BAR), disc_alpha(RING[0], RING[1], RING[2]))
        # the ring is silver: a coloured pixel on it is art two prints happen to share (M Blastoise and M Glalie)
        yy, xx = np.mgrid[:H, :W]
        _, sat, _ = hsv(rgb)
        r = np.hypot(xx - RING[0], yy - RING[1])
        rim = (r > RING_DISC_R) & (r <= RING[2] + 1) & (xx < STRIP_START) & (yy > MEGA_STRIP_Y)
        alpha[rim & (sat > 0.25)] = 0
    else:
        alpha = poly_alpha(BASIC_BAR)
    holes = agree < BAR_AGREE
    if stage:
        # the "Evolves from" strip is a gradient down its rows, the same all along: each row takes the median the Mega
        # prints show past their own line (x STRIP_SAMPLE)
        x0, x1 = STRIP_START, STRIP_END
        y0, y1 = MEGA_STRIP_Y, STRIP_BOTTOM
        a, b = STRIP_SAMPLE
        prints = np.stack([tcg.scan(c)[y0:y1, a:b, :3] for c in REFS[type_name]["mega"]])
        profile = np.median(prints.reshape(len(prints), y1 - y0, b - a, 3).transpose(1, 0, 2, 3).reshape(y1 - y0, -1, 3),
                            axis=1)
        rgb[y0:y1, x0:x1] = profile[:, None]
        holes[y0:y1, x0:x1] = False
    holes &= alpha > 0
    rgb = _fill(rgb, dilate(holes, 1))
    out = np.concatenate([rgb, alpha[..., None] * 255], -1)
    save_rgba(out, f)
    return out


def panel(type_name):
    """RGBA HxW: a type's panel (x 30-702, the window bar down to y 995) with the window bar, the weakness row's lines
    and labels and the Pokemon-EX rule box; what every print covers there rebuilt by LaMa."""
    f = _asset(f"{type_name.lower()}-panel.png")
    if f.exists():
        return load_rgba(f)
    val, sup, shown = _built(type_name, "basic")
    x0, x1, y1 = PANEL
    alpha = poly_alpha([(x0, PANEL_TOP), (x1, PANEL_TOP), (x1, y1), (x0, y1)])
    holes = ((shown == 0) | (sup < 0.2)) & (alpha > 0)
    rgb = _fill(val, dilate(holes, 1))
    out = np.concatenate([rgb, alpha[..., None] * 255], -1)
    bar_ = window_bar()
    a = bar_[..., 3:] / 255
    out[..., :3] = out[..., :3] * (1 - a) + bar_[..., :3] * a
    out[..., 3:] = np.maximum(out[..., 3:], bar_[..., 3:])
    save_rgba(out, f)
    return out


def rule_box(type_name):
    """RGBA HxW: the panel's Pokemon-EX rule box alone (it is set again over the art that pops out over the panel)."""
    out = panel(type_name).copy()
    out[..., 3] = np.minimum(out[..., 3], poly_alpha(RULE_BOX) * 255)
    return out


def build_all():
    """Build every type's XY assets (prepare): its Basic and Stage name bars and its panel."""
    for type_name in REFS:
        bar(type_name, False)
        bar(type_name, True)
        panel(type_name)
