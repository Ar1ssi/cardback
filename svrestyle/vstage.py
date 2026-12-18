"""A Pokemon V kept a V (vedit.py) set at Stage 1 or Stage 2. No Sword & Shield V prints one, so its Stage is set as
the regular Sword & Shield Stage cards set theirs, which share the V's frame round the name bar (measured on the
regular Stage 1 and Stage 2 prints of swsh1 to swsh7, STAGE1_SOURCES and STAGE2_SOURCES):
- the tab: the same silver pill as the V's BASIC one, in the same place to the px, lettered STAGE1 or STAGE2 (the
  prints' median, laid inside the V's own pill: pieces);
- the portrait: a rounded silver box under the tab with the pre-evolution drawn in it (the box: where every print
  agrees), the box of a Sword & Shield print evolving from the same Pokemon whole (portrait_box), else its HOME render
  (or official artwork) on the empty box (the prints' median box);
- the "Evolves from" strip under the name bar: silver, its words Gill Sans Bold Italic 18.5 px at 0.96 width from
  x 129 (F1 0.56 on 36 prints: the strip's slanted end and the art round it count against it), set STRIP_DY px lower
  than on a regular card: a V's band ends 3 px lower than their name bar.
The pieces are set over the print (the V's art under the box and the strip); made Basic again, the V is its print.
"""
import functools
import threading
import warnings

import cv2
import numpy as np

from . import cache, layers, tcg
from . import typeset as ts
from .imaging import dilate, fill_holes, luminance

W, H = 733, 1024
ASSET_VERSION = "1"

STAGE1_SOURCES = (
    "swsh1-103", "swsh1-106", "swsh1-109", "swsh1-110", "swsh1-113", "swsh1-118", "swsh1-12", "swsh1-122",
    "swsh1-124", "swsh1-126", "swsh1-128", "swsh1-13", "swsh1-131", "swsh1-134", "swsh1-137", "swsh1-144",
    "swsh1-147", "swsh1-151", "swsh1-154", "swsh1-18", "swsh1-21", "swsh1-23", "swsh1-28", "swsh1-32", "swsh1-33",
    "swsh1-39", "swsh1-4", "swsh1-41", "swsh1-44", "swsh1-47", "swsh1-56", "swsh1-57", "swsh1-6", "swsh1-61",
    "swsh1-64", "swsh1-66", "swsh1-69", "swsh1-71", "swsh1-75", "swsh1-76", "swsh1-82", "swsh1-84", "swsh1-88",
    "swsh1-90", "swsh1-93", "swsh1-98", "swsh2-100", "swsh2-102", "swsh2-11", "swsh2-13", "swsh2-15", "swsh2-2",
    "swsh2-22", "swsh2-23", "swsh2-25", "swsh2-28", "swsh2-30", "swsh2-32", "swsh2-38", "swsh2-40", "swsh2-42",
    "swsh2-45", "swsh2-48", "swsh2-53", "swsh2-57", "swsh2-59", "swsh2-61", "swsh2-64", "swsh2-65", "swsh2-69",
    "swsh2-75", "swsh2-77", "swsh2-79", "swsh2-8", "swsh2-82", "swsh2-84", "swsh2-87", "swsh2-90", "swsh2-95",
    "swsh2-98",
)
STAGE2_SOURCES = (
    "swsh1-119", "swsh1-135", "swsh1-14", "swsh1-15", "swsh1-19", "swsh1-36", "swsh1-58", "swsh1-59", "swsh1-85",
    "swsh1-99", "swsh2-107", "swsh2-125", "swsh2-135", "swsh2-145", "swsh2-3", "swsh2-33", "swsh2-46", "swsh2-62",
    "swsh2-66", "swsh2-85", "swsh2-9", "swsh2-91", "swsh3-110", "swsh3-123", "swsh3-127", "swsh3-13", "swsh3-147",
    "swsh3-156", "swsh3-16", "swsh3-24", "swsh3-32", "swsh3-47", "swsh3-57", "swsh3-75", "swsh3-88", "swsh3-91",
    "swsh4-109", "swsh4-118", "swsh4-12", "swsh4-137", "swsh4-145", "swsh4-25", "swsh4-3", "swsh4-35", "swsh4-59",
    "swsh4-71", "swsh5-107", "swsh5-108", "swsh5-13", "swsh5-25", "swsh5-3", "swsh5-33", "swsh5-48", "swsh5-65",
    "swsh5-75", "swsh5-80", "swsh5-91", "swsh6-107", "swsh6-111", "swsh6-118", "swsh6-15", "swsh6-18", "swsh6-28",
    "swsh6-3", "swsh6-39", "swsh6-43", "swsh6-49", "swsh6-57", "swsh6-61", "swsh6-73", "swsh6-81", "swsh7-109",
    "swsh7-115", "swsh7-34", "swsh7-4", "swsh7-56", "swsh7-73", "swsh7-88", "swsh7-90", "swsh7-97",
)
STAGES = (1, 2)

TAB_BOX = (10, 30, 140, 80)            # where the tab lies (x0, y0, x1, y1)
TAB_PILL = 150.0                       # the pill: its silver lighter than this on the V prints' median
TAB_RIM = 2                            # px of the V's own pill rim kept round the new lettering
BOX_REGION = (18, 64, 128, 170)        # where the portrait box lies
BOX_LEFT = 27                          # its left edge lies right of this (the card's yellow border left of it)
STRIP_REGION = (104, 88, 470, 128)     # where the strip lies (on a regular card)
STRIP_DY = 3                           # px a V's strip lies lower than a regular card's
AGREE = 14.0                           # levels the prints' pieces agree within (median absolute deviation)
TEXT_DARK = 110.0                      # the strip's words: darker than this
EVOLVES = dict(face=ts.BOLD_ITALIC, size=18.5, xscale=0.96, x=129.0, base=114.0 + STRIP_DY)
EVOLVES_END = 395.0                    # x the words end by (the strip's slanted end)
FIGURE_FILL = 0.86                     # a figure set on the empty box fills this much of its inside
SOURCE_RARITIES = ("Common", "Uncommon", "Rare", "Holo Rare")
MAX_TRIES = 4

_lock = threading.RLock()


def _locked(build):
    @functools.wraps(build)
    def run(*a, **k):
        with _lock, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return build(*a, **k)
    return run


def _asset(name):
    return cache.path("assets", f"vstage-v{ASSET_VERSION}", name)


def _scan_rgb(card_id):
    return tcg.scan(card_id)[..., :3].astype(np.float32)


def _crop(img, box):
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def _largest(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n > 1 else mask


@_locked
def pieces():
    """{"tab1", "tab2": (RGB crop of TAB_BOX, alpha: inside the V's pill); "box": (RGB crop of BOX_REGION: the empty
    box, alpha: the box); "strip": (RGB crop of STRIP_REGION, alpha: the strip); "ink": the strip's words' colour}.
    Built once from the prints."""
    path = _asset("pieces.npz")
    if not path.exists():
        from . import vedit
        out = {}
        v_tab = np.median(np.stack([_crop(_scan_rgb(c), TAB_BOX) for c in vedit.SOURCES[:60]]), 0)
        pill = _largest(fill_holes(luminance(v_tab) > TAB_PILL))
        inside = cv2.erode(pill.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=TAB_RIM) > 0
        tab_alpha = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 0.6)
        every = []
        for stage, ids in ((1, STAGE1_SOURCES), (2, STAGE2_SOURCES)):
            scans = [_scan_rgb(c) for c in ids]
            every += scans
            out[f"tab{stage}"] = (np.median(np.stack([_crop(s, TAB_BOX) for s in scans]), 0), tab_alpha)
        boxes = np.stack([_crop(s, BOX_REGION) for s in every])
        med = np.median(boxes, 0)
        ring = np.median(np.abs(boxes - med).max(-1), 0) < AGREE
        ring[:, :BOX_LEFT - BOX_REGION[0]] = False       # (the card's yellow border, every regular print's too)
        shape = fill_holes(cv2.morphologyEx(ring.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0)
        n, labels, _, _ = cv2.connectedComponentsWithStats(shape.astype(np.uint8))
        cy, cx = shape.shape[0] // 2, shape.shape[1] // 2      # the box: the piece round the region's middle
        shape = labels == labels[cy, cx] if labels[cy, cx] > 0 else _largest(shape)
        shape = cv2.erode(shape.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0    # (its rim mixed with the border)
        out["box"] = (med, cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 0.6))
        strips = np.stack([_crop(s, STRIP_REGION) for s in every])
        text = np.stack([dilate(t, 2) for t in luminance(strips) < TEXT_DARK])
        bare = np.where(text[..., None], np.nan, strips)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            smed = np.nanmedian(bare, 0)
            smad = np.nanmedian(np.abs(bare - smed).max(-1), 0)
        agree = np.nan_to_num(smad, nan=99.0) < AGREE
        sshape = _largest(fill_holes(cv2.morphologyEx(agree.astype(np.uint8), cv2.MORPH_OPEN,
                                                      np.ones((3, 3), np.uint8)) > 0))
        hole = np.isnan(smed).any(-1)
        smed = np.nan_to_num(smed)
        xs = np.arange(smed.shape[1])
        for y in np.flatnonzero(hole.any(1)):          # the words' rows: along each row (the strip is a gradient across)
            ok = ~hole[y]
            if ok.sum() >= 2:
                for ch in range(3):
                    smed[y, hole[y], ch] = np.interp(xs[hole[y]], xs[ok], smed[y, ok, ch])
        # the words' ink: their strokes' darkest third (the strokes are 2-3 px wide, their edges mixed with the strip)
        dark = luminance(strips) < TEXT_DARK
        cores = strips[dark]
        lum = luminance(cores)
        ink = np.median(cores[lum <= np.percentile(lum, 33)], 0) if len(cores) else np.array([40, 40, 45])
        out["strip"] = (smed.astype(np.float32), cv2.GaussianBlur(sshape.astype(np.float32), (0, 0), 0.6))
        arrays = {}
        for k, (rgb, a) in out.items():
            arrays[f"{k}__rgb"], arrays[f"{k}__a"] = rgb.astype(np.float32), a.astype(np.float32)
        np.savez_compressed(path, ink=np.asarray(ink, np.float32), **arrays)
    with np.load(path) as d:
        got = {k[:-5]: (d[k].copy(), d[k[:-5] + "__a"].copy()) for k in d.files if k.endswith("__rgb")}
        got["ink"] = d["ink"].copy()
    return got


# ---------------------------------------------------------------- the portrait
def _sources(name):
    """Card ids of regular Sword & Shield prints in the TCG Live extract evolving from name, newest set first."""
    try:
        briefs = tcg.search("evolveFrom", name)
    except cache.DownloadError as e:
        warnings.warn(f"portrait of {name}: TCGdex not reachable ({e})")
        return []
    out = []
    for b in briefs:
        card_id = b.get("id", "")
        if not card_id.startswith("swsh") or b.get("name", "").endswith(("V", "VMAX", "VSTAR")):
            continue
        try:
            if tcg.card(card_id).get("rarity") in SOURCE_RARITIES and tcg._in_extract(card_id):
                out.append(card_id)
        except (ValueError, cache.DownloadError):
            continue
    return out[::-1]


def _box_of(card_id):
    """The portrait box of a regular Sword & Shield Stage print (RGB crop of BOX_REGION), or None if it has none."""
    if not card_id.startswith("swsh") or tcg.card(card_id).get("stage") not in ("Stage1", "Stage2"):
        return None
    return _crop(_scan_rgb(card_id), BOX_REGION).copy()


def _figure_in_box(rgb, alpha):
    """The empty box with a figure (rgb, alpha) set in it, as large as FIGURE_FILL of the box's inside lets it."""
    got = pieces()
    empty, shape = got["box"]
    ys, xs = np.nonzero(shape > 0.5)
    y0, y1, x0, x1 = ys.min() + 6, ys.max() - 6, xs.min() + 6, xs.max() - 6
    fy, fx = np.nonzero(alpha > 0.05)
    out = empty.copy()
    if not len(fy):
        return out
    rgb = rgb[fy.min():fy.max() + 1, fx.min():fx.max() + 1]
    alpha = alpha[fy.min():fy.max() + 1, fx.min():fx.max() + 1]
    k = FIGURE_FILL * min((x1 - x0) / rgb.shape[1], (y1 - y0) / rgb.shape[0])
    size = (max(1, round(rgb.shape[1] * k)), max(1, round(rgb.shape[0] * k)))
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    a = np.clip(cv2.resize(alpha.astype(np.float32), size, interpolation=interp), 0, 1)
    premul = cv2.resize((rgb * alpha[..., None]).astype(np.float32), size, interpolation=interp)
    fig = premul / np.maximum(a, 1e-4)[..., None]
    oy, ox = round((y0 + y1) / 2 - size[1] / 2), round((x0 + x1) / 2 - size[0] / 2)
    region = out[oy:oy + size[1], ox:ox + size[0]]
    region[...] = region * (1 - a[..., None]) + fig * a[..., None]
    return out


_boxes = cache.Recent(8 << 20)            # portrait_box's last answers


def portrait_box(card):
    """RGB crop of BOX_REGION: the box the card's portrait is set in: the named card's ("portrait": a Sword & Shield
    Stage print's box whole, else stage.from_card's picture in the empty box), else a Sword & Shield print's evolving
    from the Pokemon, else its HOME render (or official artwork) in the empty box, else the empty box (a warning)."""
    key = ((card.get("portrait") or "").strip(), card.get("evolves_from") or "")
    held = _boxes.get(key)
    if held is not None:
        return held.copy()
    got = _portrait_box(*key)
    _boxes.put(key, got, got.nbytes)
    return got.copy()


def _portrait_box(named, name):
    from . import stage
    try:
        if named:
            got = _box_of(named)
            return got if got is not None else _figure_in_box(*stage.from_card(named))
        for card_id in _sources(name)[:MAX_TRIES]:
            try:
                got = _box_of(card_id)
            except (ValueError, cache.DownloadError):
                continue
            if got is not None:
                return got
        for source in (stage.home_sprite, stage.pokeapi_sprite):
            pic = source(name)
            if pic is not None:
                return _figure_in_box(*pic)
    except cache.DownloadError as e:
        warnings.warn(f"portrait of {name}: not reachable ({e})")
    warnings.warn(f"no portrait of {name!r} found: the box is left empty; name a card in 'Portrait from card'")
    return pieces()["box"][0].copy()


# ---------------------------------------------------------------- setting them
def _lay(canvas, rgb, alpha, box, dy=0):
    x0, y0, x1, y1 = box
    region = canvas[y0 + dy:y1 + dy, x0:x1, :3]
    a = alpha[..., None]
    region[...] = region * (1 - a) + rgb * a
    layers.record(alpha, x0, y0 + dy)


def evolves_items(name):
    """typeset items of "Evolves from <name>" on the strip, narrower to end by EVOLVES_END."""
    text = f"Evolves from {name}"
    natural = ts.text_width(text, EVOLVES["face"], EVOLVES["size"], EVOLVES["xscale"])
    xscale = EVOLVES["xscale"] * min(1.0, (EVOLVES_END - EVOLVES["x"]) / max(natural, 1.0))
    return [dict(EVOLVES, text=text, xscale=xscale)]


def draw(canvas, card):
    """The card's Stage (1 or 2) set on the V print in canvas (in place): the strip and its words, the portrait box,
    the tab's lettering."""
    stage_no = int(card.get("stage") or 0)
    if stage_no not in STAGES:
        return canvas
    got = pieces()
    with layers.kind("stage"):
        _lay(canvas, *got["strip"], STRIP_REGION, STRIP_DY)
    with layers.kind("stage_text"):
        ts.stamp(canvas, ts.coverage(evolves_items(card.get("evolves_from") or "")), got["ink"])
    with layers.kind("stage"):
        _lay(canvas, portrait_box(card), got["box"][1], BOX_REGION)
        _lay(canvas, *got[f"tab{stage_no}"], TAB_BOX)
    return canvas
