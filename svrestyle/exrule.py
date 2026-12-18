"""The Mega ex frame's rule box (megaex) re-lettered as the Pokemon ex rule, for a card made ex that is no Mega (a GX).

The Mega ex prints' rule box reads "Mega Evolution ex rule" on its black label and "When your Mega Evolution / Pokemon
ex is Knocked Out, your opponent takes 3 Prize cards." on its yellow pill. The Mega Evolution sets' own ex that are no
Mega (me02-018 Oricorio ex, me03-022 Lapras ex, ...: REGULAR_EX) print "Pokemon ex rule" / "When your Pokemon ex / is
Knocked Out, your opponent takes 2 Prize cards." in the same type, at the same size and places, on a Scarlet & Violet
style silver box. So:
- the lettering is lifted off those prints, per printing (megaex.printing: me02 / me05 against me03 / me04, their words'
  weights differ): in each run (label, line 1, line 2) a print's words are read as coverage against its own shade, and
  the prints' per-pixel median taken (they print it alike: spread 0.00-0.04); what is not a word (the pill's rims, a
  divider line) is left out (_words_only);
- the Mega box's words are taken off: in each run the word pixels are filled along their row from the box's own shade
  either side of them (the pill's yellow, the label's black), and the lifted words set in its own inks (the label's
  yellow, the text's dark ink, each the median of its words' solid pixels), where those prints set them (the two
  boxes' pills coincide), the label only moved, by whole pixels (no resampling), to centre where the Mega label is;
- a TAG TEAM's three Prize cards: its "2" taken out and the Mega box's own "3" set there (same type, same printing).
An XY Mega restyled as Mega ex at the simulator's homebrew MEGA stage (two Prize cards) keeps the Mega box with its "3"
made "2" (mega_two: kind "mega"), the Pokemon ex rule's "2" lifted with the rest of its lettering.
"""

import cv2
import numpy as np

from . import cache, tcg
from .imaging import dilate, fill_holes, hsv, load_rgba, luminance, save_rgba

W, H = 733, 1024
VERSION = 6
# Each run's box (x0, y0, x1, y1), inside the box's rims, the same on both boxes (their pills coincide); where the new
# run goes: None, where the Mega Evolution sets' ex print it (line 1 ends and line 2 starts where the Mega box's do), or
# "centre": centred where the Mega run's ink is (the label: the Mega tab runs longer for "Mega Evolution ex rule");
# dark words (else light: the label).
RUNS = {"label": ((288, 917, 461, 943), "centre", False),
        "line1": ((505, 925, 687, 950), None, True),
        "line2": ((278, 949, 677, 975), None, True)}
# The Mega Evolution sets' ex that are no Mega (Double Rares, all sharp TCG Live fronts), by printing.
REGULAR_EX = {"b": ("me02-018", "me02-029", "me02-036", "me02-070", "me05-004", "me05-016", "me05-045", "me05-055"),
              "a": ("me03-012", "me03-016", "me03-022", "me03-053", "me03-062", "me04-003", "me04-041", "me04-055",
                    "me04-064", "me04-073")}
ROUGH = 0.12                     # coverage over which a pixel is taken for a word's, before the shade is known
HOLE_GROW = 2                    # px round a word's pixels filled from the shade beside them
SOLID = 0.85                     # coverage over which a word pixel gives the ink
BASE_SHARE = 0.25                # a run's baseline: its last row with this share of the fullest row's ink
WORD_PX = 0.15                   # coverage a word's pixel has (its components are read at it)
LINE_W, LINE_H = 25, 3           # a component this wide and no taller is a rule or rim line, not a word
# A run's ground: what its words lie on, its box's rims left out (a rim taken for a word was rubbed out of the Mega box
# and the lifted one's set again as a yellow line): see ground().
GROUND_DARK, GROUND_OFF, RIM_ROW = 70, 1, 0.8
DIGIT_X = (536, 556)             # line 2's columns the "2" of "takes 2 Prize cards" lies in
MEGA_DIGIT_X = (588, 601)        # and the Mega box's "3" (its line 2 runs longer: "Pokemon ex is Knocked Out, ...")


def _rough(L, dark):
    """Coverage of a run's words against each row's shade, read as the row's 90th (dark words) / 10th percentile."""
    if dark:
        bg, ink = np.percentile(L, 90, axis=1, keepdims=True), np.percentile(L, 1)
        return np.clip((bg - L) / np.maximum(bg - ink, 1), 0, 1)
    bg, ink = np.percentile(L, 10, axis=1, keepdims=True), np.percentile(L, 99)
    return np.clip((L - bg) / np.maximum(ink - bg, 1), 0, 1)


def _fill_rows(rgb, hole, known=None):
    """rgb (h x w x 3) with the hole's pixels filled along each row from the known pixels either side of them
    (default: all that are not hole)."""
    out = rgb.copy()
    xs = np.arange(rgb.shape[1])
    for y in range(rgb.shape[0]):
        k = ~hole[y] if known is None else known[y] & ~hole[y]
        if hole[y].any() and k.sum() >= 2:
            for c in range(3):
                out[y, hole[y], c] = np.interp(xs[hole[y]], xs[k], rgb[y, k, c])
    return out


def ground(sub, dark):
    """bool (h x w): the run's ground in its box: the label's black (light words; by its darkness alone, HSV saturation
    says little that dark: the other ex print it a teal black) or the pill's yellow or silver (dark words), with the
    words it holds (its holes: the run goes on past its box's ends, so the box's sides count as ground), off its rims
    (they touch the box's top or bottom: no hole) by GROUND_OFF px."""
    hue, sat, val = hsv(sub)
    if dark:                                         # a pill: yellow (Mega ex) or silver (the other ex)
        yellow = (hue > 35) & (hue < 75) & (sat > 0.45) & (val > 0.45)
        silver = (sat < 0.2) & (luminance(sub) > 120)
        g = yellow if yellow.mean() > silver.mean() else silver
    else:
        g = luminance(sub) < GROUND_DARK
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))     # odd: an even kernel shifts the mask a pixel
    g = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_OPEN, cross) > 0
    # a rim row (mostly not ground) is taken for ground while the holes are found: a letter that runs into the rim
    # (their anti-aliasing meet) is a hole still; then the rim is not ground
    mostly = (~g).mean(1) > RIM_ROW                  # the rims are the box's first or last rows, not its middle
    rim = np.zeros_like(mostly)
    for rows in (range(len(mostly)), range(len(mostly) - 1, -1, -1)):
        for r in rows:
            if not mostly[r]:
                break
            rim[r] = True
    held = g.copy()
    held[rim] = True
    g = fill_holes(np.pad(held, ((0, 0), (1, 1)), constant_values=True))[:, 1:-1]
    g[rim] = False
    return cv2.erode(g.astype(np.uint8), np.ones((2 * GROUND_OFF + 1,) * 2, np.uint8)) > 0


def _run(rgb, box, dark):
    """(the run's shade with its words taken off, the words' coverage against it, their ink RGB, its ground) over box:
    all within its ground (the rims stay as they are)."""
    x0, y0, x1, y1 = box
    sub = rgb[y0:y1, x0:x1, :3].astype(np.float32)
    g = ground(sub, dark)
    rough = _rough(luminance(sub), dark) * g
    hole = dilate(rough > ROUGH, HOLE_GROW) & g
    shade = np.where(g[..., None], _fill_rows(sub, hole, known=g), sub)
    L, Ls = luminance(sub), luminance(shade)
    solid = rough > SOLID
    ink = np.median(sub[solid], axis=0) if solid.any() else (np.zeros(3) if dark else np.full(3, 255.0))
    Li = float(luminance(ink[None, None])[0, 0])
    cov = (Ls - L) / np.maximum(Ls - Li, 1) if dark else (L - Ls) / np.maximum(Li - Ls, 1)
    return shade, (np.clip(cov, 0, 1) * g).astype(np.float32), ink.astype(np.float32), g


def _words_only(cov):
    """cov with what is not a word taken out: rule and rim lines (long and flat) and what touches the box's ends."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((cov > WORD_PX).astype(np.uint8), connectivity=8)
    drop = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        drop[i] = (w >= LINE_W and h <= LINE_H) or x == 0 or x + w >= cov.shape[1]
    grown = cv2.dilate(drop[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0     # their soft edges too
    keep = cv2.dilate((~drop[labels] & (labels > 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.where(grown & ~keep, 0, cov).astype(np.float32)


def _asset(printed, name):
    return cache.path("assets", f"exrule-v{VERSION}-{printed}-{name}.png")


def lettering(printed):
    """{run: coverage of "Pokemon ex rule" as the Mega Evolution sets' ex print it, over the run's box} (cached)."""
    out = {}
    for name, (box, _, dark) in RUNS.items():
        path = _asset(printed, name)
        if path.exists():
            out[name] = load_rgba(path)[..., 0] / 255
            continue
        covs = []
        for cid in REGULAR_EX[printed]:
            try:
                covs.append(_run(tcg.scan(cid)[..., :3], box, dark)[1])     # (within that print's ground)
            except Exception:                    # noqa: BLE001 - a print that will not load is left out
                continue
        if len(covs) < 3:
            raise SystemExit("too few Mega Evolution ex prints for the Pokemon ex rule's lettering: check the network "
                             "or the TCG Live extract")
        cov = _words_only(np.median(np.stack(covs), 0))
        v = np.clip(cov * 255, 0, 255)
        save_rgba(np.dstack([v, v, v, np.full_like(v, 255)]), path)
        out[name] = cov
    return out


def _extent(cov):
    """(first column, last column + 1, baseline row) of a run's ink."""
    cols = np.nonzero((cov > 0.25).any(0))[0]
    rows = (cov > 0.5).sum(1)
    base = np.nonzero(rows >= BASE_SHARE * rows.max())[0][-1]
    return int(cols[0]), int(cols[-1]) + 1, int(base)


def _moved(cov, dx, dy):
    """cov moved by whole pixels (what leaves the box is dropped)."""
    out = np.zeros_like(cov)
    h, w = cov.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = cov[ys, xs]
    return out


def _digit(cov, x0, span=DIGIT_X):
    """(mask of the digit's pixels in line 2's coverage, its ink extent (first col, last col + 1)) in span."""
    lo, hi = span[0] - x0, span[1] - x0
    n, labels, stats, _ = cv2.connectedComponentsWithStats((cov > WORD_PX).astype(np.uint8), connectivity=8)
    mask = np.zeros(cov.shape, bool)
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if x >= lo and x + w <= hi:
            mask |= labels == i
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cols = np.nonzero(mask.any(0))[0]
    return mask, (int(cols[0]), int(cols[-1]) + 1)


def mega_two(rgb, printed):
    """The Mega ex frame's own rule box with "takes 3 Prize cards" made "takes 2 Prize cards" (an XY Mega restyled at
    the simulator's homebrew MEGA stage, which gives two): only the "3" is taken out (filled along its rows from the
    pill's shade beside it) and the Pokemon ex rule's "2" (lettering's, same printing) set centred where it stood, on
    its baseline, in the line's own ink. The rest of the box stays as it is."""
    out = rgb.copy()
    box = RUNS["line2"][0]
    x0, y0, x1, y1 = box
    shade, own, ink, g = _run(rgb, box, True)
    three, (h0, h1) = _digit(own, x0, MEGA_DIGIT_X)
    words = lettering(printed)["line2"]
    two, (t0, t1) = _digit(words, x0)
    _, _, three_base = _extent(np.where(three, own, 0))
    _, _, two_base = _extent(np.where(two, words, 0))
    piece = _moved(np.where(two, words, 0), round((h0 + h1 - t0 - t1) / 2), three_base - two_base) * g
    sub = out[y0:y1, x0:x1]
    gone = three & g
    base = np.where(gone[..., None], shade, sub)
    out[y0:y1, x0:x1] = np.where((gone | (piece > 0))[..., None],
                                 base * (1 - piece[..., None]) + ink * piece[..., None], sub)
    return out


def reletter(rgb, printed, kind="ex", prizes=2):
    """The Mega ex frame (rgb HxWx3, megaex.frame_of's) with its rule box re-lettered as the Pokemon ex rule: kind "ex",
    prizes 2 or 3 (a TAG TEAM's). printed: the frame's rendering ("a" / "b"), whose own words are taken off and whose
    sets' lettering is set. Kind "mega", prizes 2: the Mega Evolution ex rule kept, its "3" made "2" (mega_two)."""
    if kind == "mega":
        if prizes != 2:
            raise ValueError(f"rule {kind!r} with {prizes} Prize cards: the Mega box prints 3; re-lettered, 2")
        return mega_two(rgb, printed)
    if kind != "ex" or prizes not in (2, 3):
        raise ValueError(f"rule {kind!r} with {prizes} Prize cards: the Pokemon ex rule takes 2 or 3")
    out = rgb.copy()
    words = lettering(printed)
    for name, (box, place, dark) in RUNS.items():
        x0, y0, x1, y1 = box
        shade, own, ink, g = _run(rgb, box, dark)
        cov = words[name].copy()
        a0, a1, abase = _extent(own)
        b0, b1, bbase = _extent(cov)
        if name == "line2" and prizes == 3:          # the Mega box's own "3" where the "2" stood
            two, (t0, t1) = _digit(cov, x0)
            three, (h0, h1) = _digit(own, x0, MEGA_DIGIT_X)
            cov = np.where(two, 0, cov)
            _, _, three_base = _extent(np.where(three, own, 0))
            piece = _moved(np.where(three, own, 0), round((t0 + t1 - h0 - h1) / 2), bbase - three_base)
            cov = np.maximum(cov, piece)
        if place == "centre":
            cov = _moved(cov, round((a0 + a1 - b0 - b1) / 2), abase - bbase)
        cov = cov * g
        out[y0:y1, x0:x1] = np.where(g[..., None], shade * (1 - cov[..., None]) + ink * cov[..., None],
                                     out[y0:y1, x0:x1])
    return out
