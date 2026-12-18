"""The Japanese print of a shiny full-art Pokemon-GX as a reference for the art the English words hide (shinyfill).

Hidden Fates' Shiny Vault GX (SV46-SV80) and Guardians Rising's shiny Metagross-GX (157a) are GX Ultra Shiny's
(SM8b, 2018) prints 206-243 in English: the same art under other words. The Japanese lines end elsewhere, are fewer
(Metagross' GX attack takes two lines, not three) and the banner sits 17 px lower, so between and past the English
letters the Japanese print shows the art: a third to two fifths of what an edit takes off (on the user's 157a and SV48
edits), most of it the gaps that split a line of words into thin letter-sized holes.

The official card database (www.pokemon-card.com) has each as a clean 748x1044 image, but its colours are not the
English print's (greyer, an etched texture printed in, a light blue outline where the English one is flat cyan), so it
is not pasted: it says which shown pixels of the English print a hidden one is like. How (guide):
1. the image is registered onto the English print (register): SIFT matches, a RANSAC affine (0.98, under a px off);
2. what on it is not art is left out (occlusion): its words (small dark marks, GLYPH_MAX px at most, ringed by their
   white keyline: an outline is long and only half ringed) with their keyline, its GX banner (the English banner
   found on it, up or down), cost icons, Ability badges, the GX logo, and the weakness row down;
3. each hole pixel it shows art at takes the English colours of the shown pixels near it that look like it on the
   Japanese print (transfer: weights by colour likeness, the Japanese print median-filtered against its texture,
   and by distance); those with too little weight (nothing like it near) are left to LaMa.

The textless prints (textless.py) use it for the regular GX prints too (REGULAR_TWINS: their Japanese RR print, or
the SM8b reprint, of the same art), and hand Qwen the whole Japanese print, wordless, as a second picture (picture).
"""
import re
import warnings

import cv2
import numpy as np
from PIL import Image

from . import cache
from .imaging import dilate, fill_holes, hsv, luminance

W, H = 733, 1024
VERSION = 1                   # bump when guide() changes what it gives (the GX editor's fills are cached by it)
OFFICIAL = "https://www.pokemon-card.com"
DETAIL = OFFICIAL + "/card-search/details.php/card/{no}/regu/all"
# English print -> the official database's card number of its Japanese print (SM8b 206-243, in order; 231 Zoroark-GX
# and 240 Rayquaza-GX have no English shiny print, 234 Metagross-GX is 157a)
TWINS = {f"sma-SV{n}": 36095 + i for i, n in enumerate(range(46, 71))}
TWINS.update({"sma-SV71": 36121, "sma-SV72": 36122, "sm2-157a": 36123, "sma-SV73": 36124, "sma-SV74": 36125,
              "sma-SV75": 36126, "sma-SV76": 36127, "sma-SV77": 36128, "sma-SV78": 36130, "sma-SV79": 36131,
              "sma-SV80": 36132})
# The regular GX prints (textless.regular_cards) -> their Japanese print's number in the database (the same art:
# the official search's "<name>GX" prints, the one registering onto the English scan with the most RANSAC
# inliers, 173-1407 against at most 96 for another illustration; sm3-130/136, sm5-140 and sm6-122 match the SM8b
# reprint, whose foil texture leaves 114-139, checked by eye; the Necrozma forms are named "ネクロズマ
# あかつきのつばさGX", not "...ネクロズマGX"). Found 2026-11-26 (svrestyle-work/textless/jptwins.py).
REGULAR_TWINS = {"sm1-12": 33232, "sm1-15": 35038, "sm1-27": 33238, "sm1-35": 35052, "sm1-42": 33138,
                 "sm1-61": 33028, "sm1-66": 33092, "sm1-80": 33101, "sm1-89": 33044, "sm1-100": 35237,
                 "sm1-110": 33054, "sm10-1": 37205, "sm10-12": 36147, "sm10-20": 37220, "sm10-35": 36266,
                 "sm10-57": 36161, "sm10-61": 36348, "sm10-82": 36361, "sm10-107": 36170, "sm10-109": 36375,
                 "sm10-120": 36285, "sm10-130": 36176, "sm10-140": 36385, "sm10-149": 36388, "sm10-163": 36299,
                 "sm11-1": 36656, "sm11-25": 36544, "sm11-35": 36758, "sm11-47": 36674, "sm11-54": 36548,
                 "sm11-71": 37256, "sm11-72": 36842, "sm11-78": 36781, "sm11-79": 36843, "sm11-106": 36792,
                 "sm11-125": 36851, "sm11-126": 36801, "sm11-132": 36856, "sm11-141": 37293, "sm11-146": 37303,
                 "sm11-152": 36816, "sm11-160": 36689, "sm115-6": 36476, "sm115-9": 36480, "sm115-14": 36227,
                 "sm115-16": 36520, "sm115-20": 36496, "sm115-31": 36525, "sm115-36": 36234, "sm115-42": 36503,
                 "sm115-44": 36690, "sm12-1": 36905, "sm12-4": 37000, "sm12-22": 36912, "sm12-35": 37077,
                 "sm12-38": 36920, "sm12-63": 37243, "sm12-75": 37017, "sm12-95": 37099, "sm12-110": 37108,
                 "sm12-129": 36944, "sm12-143": 37298, "sm12-156": 37129, "sm12-157": 37033, "sm12-158": 37130,
                 "sm12-165": 37137, "sm12-184": 37038, "sm2-18": 33328, "sm2-22": 33332, "sm2-38": 33430,
                 "sm2-45": 33250, "sm2-47": 34260, "sm2-57": 33255, "sm2-60": 36434, "sm2-74": 35090,
                 "sm2-85": 35111, "sm2-92": 33269, "sm2-100": 33360, "sm2-115": 34315, "sm3-17": 33921,
                 "sm3-20": 35042, "sm3-21": 33875, "sm3-25": 33477, "sm3-39": 34255, "sm3-63": 34278,
                 "sm3-64": 33496, "sm3-80": 33947, "sm3-84": 33896, "sm3-88": 33507, "sm3-93": 35552,
                 "sm3-99": 33903, "sm3-130": 35640, "sm3-136": 35644, "sm3.5-10": 34007, "sm3.5-29": 35062,
                 "sm3.5-39": 35071, "sm3.5-53": 35530, "sm4-18": 34087, "sm4-34": 34147, "sm4-49": 34101,
                 "sm4-57": 34159, "sm4-63": 34112, "sm4-70": 34166, "sm4-74": 34116, "sm4-90": 35571,
                 "sm5-13": 34394, "sm5-39": 34459, "sm5-63": 34481, "sm5-90": 34426, "sm5-100": 34427,
                 "sm5-101": 34573, "sm5-116": 34314, "sm5-140": 35675, "sm5-142": 35676, "sm5-144": 35677,
                 "sm6-20": 34493, "sm6-24": 35493, "sm6-56": 34586, "sm6-73": 34724, "sm6-79": 35104,
                 "sm6-82": 34598, "sm6-90": 35120, "sm6-95": 37305, "sm6-122": 35695, "sm7-14": 34931,
                 "sm7-28": 34941, "sm7-31": 34869, "sm7-48": 34877, "sm7-56": 34880, "sm7-66": 34886,
                 "sm7-82": 34196, "sm7-85": 34545, "sm7-90": 34896, "sm7-102": 34983, "sm7-109": 37304,
                 "sm7.5-11": 34800, "sm7.5-18": 34806, "sm7.5-37": 34820, "sm7.5-41": 34984, "sm7.5-44": 34900,
                 "sm7.5-48": 34827, "sm8-17": 35305, "sm8-22": 35242, "sm8-34": 35167, "sm8-44": 35173,
                 "sm8-52": 35315, "sm8-60": 35320, "sm8-86": 37255, "sm8-98": 35255, "sm8-121": 35351,
                 "sm8-130": 35202, "sm8-132": 37299, "sm8-149": 35275, "sm8-159": 35364, "sm9-1": 35945,
                 "sm9-33": 35975, "sm9-43": 35405, "sm9-53": 35982, "sm9-67": 35023, "sm9-82": 35521,
                 "sm9-96": 35430, "sm9-97": 35431, "sm9-106": 35440, "sm9-113": 36004, "sm9-120": 36010,
                 "sm9-160": 36203}
# registration
FEATURES, RATIO, RANSAC_PX = 8000, 0.75, 1.5
INLIERS_MIN = 30
SCALE = (0.95, 1.01)          # the official image is 748x1044: about 0.98 onto the English 733x1024
# what is not art on the Japanese print
TEXT_DARK = 120               # a word's mark: darker than this
GLYPH_MAX = 44                # px wide and tall at most (a longer dark stroke is the art's outline)
RING_WHITE = 0.45             # share of the px just round it that is light: its keyline
TEXT_REACH = 4                # px round a word's mark: its keyline and soft edge
BANNER_SHIFT, BANNER_MATCH = 60, 0.4   # px the banner is looked for up or down; its correlation at least
ROW_TOP = 870                 # the weakness row and all under it
# Qwen's second picture (picture)
LINE_CLOSE = 41               # px: the Japanese words closed along their line into one block
PICTURE_GROW = 4              # px the blocks are grown before LaMa
# the transfer
REACH = 20                    # px a hole pixel takes shown pixels from
LIKE = 18.0                   # Japanese colour distance of e^-1/2 weight
LINE_LIKE = 10.0              # ... in telling the outline from the rest
NEAR = 8.0                    # px distance of e^-1/2 weight
WEIGHT_MIN = 0.3              # total weight below which a pixel is left to LaMa


def twin(card_id):
    return TWINS.get(card_id) or REGULAR_TWINS.get(card_id)


def image(card_id):
    """The Japanese print (RGB float32, the official database's image), or None when the card has none."""
    no = twin(card_id)
    if no is None:
        return None
    dest = cache.path("jp-official", f"{no}.jpg")
    if not dest.exists():
        page = cache.fetch(DETAIL.format(no=no), cache.path("jp-official", f"{no}.html")).read_text(encoding="utf-8")
        found = re.search(r'<img class="fit" src="([^"]+)"', page)
        if not found:
            raise cache.DownloadError(f"{DETAIL.format(no=no)}: no card image on the page")
        cache.fetch(OFFICIAL + found.group(1), dest)
    with Image.open(dest) as img:
        return np.asarray(img.convert("RGB"), np.float32)


def register(jp, rgb):
    """(the Japanese print warped onto the English one, bool: where it lands), or None when they do not match."""
    gray = lambda a: cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=FEATURES)
    k1, d1 = sift.detectAndCompute(gray(jp), None)
    k2, d2 = sift.detectAndCompute(gray(rgb), None)
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return None
    good = [m for m, n in (p for p in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(p) == 2)
            if m.distance < RATIO * n.distance]
    if len(good) < INLIERS_MIN:
        return None
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    A, inliers = cv2.estimateAffine2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX, maxIters=20000,
                                      confidence=0.999)
    if A is None or int(inliers.sum()) < INLIERS_MIN:
        return None
    sx, sy = np.hypot(A[0, 0], A[1, 0]), np.hypot(A[0, 1], A[1, 1])
    if not (SCALE[0] <= sx <= SCALE[1] and SCALE[0] <= sy <= SCALE[1]):
        return None
    warped = cv2.warpAffine(jp, A, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    lands = cv2.warpAffine(np.ones(jp.shape[:2], np.float32), A, (W, H), flags=cv2.INTER_NEAREST) > 0.5
    lands = cv2.erode(lands.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return warped.astype(np.float32), lands


def words(jp):
    """bool HxW: the Japanese words (each small dark mark its white keyline rings), with their keyline."""
    L = luminance(jp)
    _, sat, _ = hsv(jp)
    dark = (L < TEXT_DARK).astype(np.uint8)
    light = (L > 185) & (sat < 0.35)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    small = (st[:, cv2.CC_STAT_WIDTH] <= GLYPH_MAX) & (st[:, cv2.CC_STAT_HEIGHT] <= GLYPH_MAX)
    d, idx = cv2.distanceTransformWithLabels(1 - dark, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(dark)
    lut = np.zeros(idx.max() + 1, np.int32)
    lut[idx[ys, xs]] = lab[ys, xs]
    owner = lut[idx]
    ring = (d > 0) & (d <= 2.5)
    total = np.bincount(owner[ring], minlength=n).astype(np.float64)
    lit = np.bincount(owner[ring & light], minlength=n).astype(np.float64)
    keep = small & (lit / np.maximum(total, 1) >= RING_WHITE)
    keep[0] = False
    return dilate(fill_holes(keep[lab], 300), TEXT_REACH)


def banner(jp, rgb, top):
    """bool HxW: the GX banner's rows on the Japanese print: the English one (rows top-3 to top+60) found on it."""
    blur = lambda a: cv2.GaussianBlur(a[..., :3].astype(np.float32), (0, 0), 2).mean(-1)
    a = blur(rgb[top - 3:top + 60, 60:640])
    a = a - a.mean()
    best = None
    for dy in range(-BANNER_SHIFT, BANNER_SHIFT + 1):
        y0 = top - 3 + dy
        if y0 < 0 or y0 + a.shape[0] > H:
            continue
        b = blur(jp[y0:y0 + a.shape[0], 60:640])
        b = b - b.mean()
        score = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-6))
        if best is None or score > best[0]:
            best = (score, dy)
    out = np.zeros((H, W), bool)
    if best and best[0] >= BANNER_MATCH:
        out[max(top - 6 + best[1], 0):top + 63 + best[1], 20:W] = True
    return out


def badges(jp):
    """bool HxW: the Japanese print's Ability badges (red pills left in the text), with a rim."""
    hue, sat, val = hsv(jp)
    red = (((hue < 15) | (hue > 330)) & (sat > 0.5) & (val > 0.35)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(red)
    out = np.zeros((H, W), bool)
    for x, y, w, h, area in st[1:]:
        if 90 <= w <= 220 and 16 <= h <= 40 and x < 120 and area > 0.6 * w * h:
            out[max(y - 4, 0):y + h + 4, max(x - 4, 0):x + w + 4] = True
    return out


def occlusion(jp, rgb, top):
    """bool HxW: what the (registered) Japanese print shows that is not art."""
    from . import gxedit, gxprint
    out = words(jp) | banner(jp, rgb, top) | badges(jp)
    out |= dilate(gxedit._slot_icons(jp, 330, ROW_TOP + 10), 2) | dilate(gxprint.logo_mask(jp), 3)
    out[ROW_TOP:] = True
    return out


def transfer(rgb, known, jp, want, line=None):
    """(RGB HxWx3, weight HxW) at the `want` pixels: the mean of the known pixels within REACH, each weighed by how
    like the pixel it is on the Japanese print (LIKE) and how near (NEAR). line (bool HxW: the English outline's
    pixels): the outline apart, so that a thin line on an icy body (Articuno, Alolan Ninetales: their Japanese outline
    a light blue much like the body's) is not averaged away: how much outline a pixel is comes from a sharper
    likeness (LINE_LIKE) to shown outline pixels against shown others, and each part's colour is averaged on its own."""
    pred = np.zeros((H, W, 3), np.float32)
    total = np.zeros((H, W), np.float32)
    ys, xs = np.nonzero(want)
    if not len(ys):
        return pred, total
    line = np.zeros((H, W), bool) if line is None else line
    here = jp[ys, xs]
    num = np.zeros((2, len(ys), 3), np.float32)
    den = np.zeros((2, len(ys)), np.float32)
    sharp = np.zeros((2, len(ys)), np.float32)
    for dy in range(-REACH, REACH + 1):
        for dx in range(-REACH, REACH + 1):
            d2 = dx * dx + dy * dy
            if d2 > REACH * REACH:
                continue
            qy, qx = ys + dy, xs + dx
            inside = (qy >= 0) & (qy < H) & (qx >= 0) & (qx < W)
            qy, qx = np.clip(qy, 0, H - 1), np.clip(qx, 0, W - 1)
            ok = inside & known[qy, qx]
            if not ok.any():
                continue
            c2 = ((jp[qy, qx] - here) ** 2).sum(-1)
            near = np.exp(-d2 / (2 * NEAR * NEAR))
            w = (np.exp(-c2 / (2 * LIKE * LIKE)) * near * ok).astype(np.float32)
            ws = (np.exp(-c2 / (2 * LINE_LIKE * LINE_LIKE)) * near * ok).astype(np.float32)
            on = line[qy, qx]
            for part, sel in ((0, ~on), (1, on)):
                num[part] += (w * sel)[:, None] * rgb[qy, qx]
                den[part] += w * sel
                sharp[part] += ws * sel
    share = sharp[1] / np.maximum(sharp[0] + sharp[1], 1e-6)
    share = np.where(den[1] < 1e-4, 0.0, np.where(den[0] < 1e-4, 1.0, share))[:, None]
    mean = num / np.maximum(den, 1e-6)[..., None]
    pred[ys, xs] = mean[1] * share + mean[0] * (1 - share)
    total[ys, xs] = den.sum(0)
    return pred, total


def reference(card_id, rgb, jp=None, top=None):
    """(the Japanese print registered onto the English one (RGB), bool HxW: where it shows art), or None (no
    Japanese print, or it does not match). Raises cache.DownloadError when it cannot be fetched. top: the English
    banner's top row (gxedit.banner_top; a Pokemon-GX's when not given): a TAG TEAM's sits 29 px higher, and looked
    for from the Pokemon-GX rows the Japanese banner was not found, so taken for art (sm12-1)."""
    from . import gxedit
    jp = image(card_id) if jp is None else jp
    if jp is None:
        return None
    found = register(jp, rgb)
    if found is None:
        warnings.warn(f"{card_id}: the Japanese print does not match the English one; filled without it")
        return None
    warped, lands = found
    top = gxedit.banner_top({}) if top is None else top
    return warped, lands & ~occlusion(warped, rgb, top)


def picture(ref, rgb, rough, top=None):
    """Qwen's Picture 2 for a textless print (textless.make), RGB float32: the registered Japanese print (reference()'s)
    with nothing on it Qwen could copy in: its words, banner, Ability badges, cost icons and GX logo taken off by LaMa,
    its name bar (gxedit.NAME_ZONE) and weakness row down (ROW_TOP) the English print's own, wordless (rough). Beside
    the English print it shows the art the English words hide wherever the Japanese ones do not, and the shapes round
    it, which the guide's few hundred pixels per line gap could not: given it, Xurkitree's legs (sma-SV58), redrawn
    as smooth tubes with no outlines before, came back braided and red-lined in the print's pose. Its HP's last
    digits (the "1" and "HP" went as words) and its weakness row's icons were copied in until they were taken off too,
    and so were a line's glyphs words() missed (sm3.5-29's blue GX text): its words are closed into whole lines
    (LINE_CLOSE) and grown PICTURE_GROW px.
    rgb: the English print (its banner, from row top (reference()'s), found on the Japanese one: a TAG TEAM's was
    missed from the Pokemon-GX rows and Qwen drew a banner of made-up words into the no-GX print, sm12-1)."""
    from . import gxedit, gxprint, inpaint
    warped, _ = ref
    top = gxedit.banner_top({}) if top is None else top
    lines = cv2.morphologyEx(words(warped).astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_CLOSE, 1))) > 0
    off = lines | banner(warped, rgb, top) | badges(warped)
    off |= dilate(gxedit._slot_icons(warped, 330, ROW_TOP + 10), 2) | dilate(gxprint.logo_mask(warped), 3)
    rgba = np.concatenate([np.clip(warped, 0, 255), np.full((H, W, 1), 255, np.float32)], -1)
    out = inpaint.inpaint(rgba, dilate(off, PICTURE_GROW))[..., :3]
    x0, y0, x1, y1 = gxedit.NAME_ZONE
    own = np.asarray(rough, np.float32)[..., :3]
    out[y0:y1, x0:x1] = own[y0:y1, x0:x1]
    out[ROW_TOP:] = own[ROW_TOP:]
    return out


def guide(card_id, rgba, mask, ref=None, top=None):
    """shinyfill.fill's guide for the hole `mask` of the English print rgba: (RGB HxWx3, bool HxW: the hole pixels
    the Japanese print shows art at, set from it), or None. ref: reference()'s, made when not given; top: as
    reference()'s."""
    from . import gxedit, shinyfill
    rgb = np.asarray(rgba, np.float32)[..., :3]
    ref = reference(card_id, rgb, top=top) if ref is None else ref
    if ref is None or not mask.any():
        return None
    warped, shows = ref
    own = occlusion(rgb, rgb, gxedit.banner_top({}) if top is None else top)   # its own words etc.: no art to take
    smooth = cv2.medianBlur(np.clip(warped, 0, 255).astype(np.uint8), 5).astype(np.float32)
    want = mask & shows
    line = shinyfill._dist(rgb, shinyfill.outline_colour(rgb, ~mask)) < shinyfill.TOL
    pred, weight = transfer(rgb, ~mask & shows & ~own, smooth, want, line)
    return pred, want & (weight >= WEIGHT_MIN)
