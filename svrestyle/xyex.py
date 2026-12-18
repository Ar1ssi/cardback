"""XY (Generation 6) Pokemon-EX -> Scarlet & Violet ex: the other way from xycompose.py.

An XY Pokemon-EX print's own frame is taken off its art, and the card is then set by compose.py the way a Sword &
Shield V is (`python -m svrestyle card xyp-XY133`).

- The XY frame is known pixel for pixel (xyframe.py: the name bar, and the type's panel with the window's bottom bar,
  the weakness row and the rule box): what on the print matches it is frame, what differs is art popping out over it
  (the Pokemon's legs, its bubbles), which stays. The print's own words, numbers and icons (xyframe.own_print) and the
  rule box go whole. LaMa rebuilds what was taken off; most of it is the lower card, which the SV panel covers again.
- The XY art window is laid over the SV one (ART_ZOOM, 8.5%): the XY window's own frame (its side strips, the bars)
  goes under the SV border and bars, and what the XY art shows outside its window with it.
- What runs over the XY frame runs over the SV one (popout_layer): the Pokemon reaching out over the window's side
  strips and bar and over the panel's edge left of its words, bubbles in from the card's edge, set over the SV border, window bar and panel as svp-054's splash
  is, under the name bar, rule box and words. Nothing that lies alone on the panel (the art seen through it). The
  border round the panel carries the water a Scarlet & Violet Water print splashes over its own (frame.border_splash):
  the XY print's own lies past the SV card's edge. In the panel style, that print's water shows faintly through the
  panel too (panel_water): the XY panel came off over LaMa's near-flat fill.
- The SV panel is mapped from the art's brightness as it is, and the effect text broken as a paragraph
  (PANEL_CONTRAST, MIN_TRACKING): the way a V is set would blotch the rebuilt lower card and space lines out.
- The card: TCGdex's record read as compose.read_card reads a V. "EX" becomes "ex", and so does "Pokémon-EX" in effect
  text; the name as the card prints it (PRINTED_NAMES: TCGdex writes Ash-Greninja without its hyphen); no regulation
  mark (XY printed none); a promo's copyright year read off its print (printed_year: the XY promos span 2013-2016). A promo prints its set box and number as Scarlet & Violet promos do ("XYP EN" 133), with the
  Scarlet & Violet Black Star promo mark for its rarity; a set card its number over the set's count and two stars.
"""
import functools
import re

import cv2
import numpy as np

from . import cache, compose, inpaint, tcg, xyframe
from .imaging import dilate, drop_small, fill_holes, hsv, load_rgba, luminance, save_rgba

W, H = 733, 1024
CLEAN_VERSION = 5
FRAME_TOL = 16             # RGB levels (max channel) within which a print's pixel is the frame's (58% of XY133's panel)
PRINTED_NAMES = {"Ash Greninja": "Ash-Greninja"}
XY_SETS = re.compile(r"(xy\d+|xyp|g1|dc1)-")
# The XY art window (x 53-678 inside its frame's side strips, which end at 52 and start at 679 on XY133; y 110-506)
# laid over the SV one (x 27-705, a pixel under the border either side; y 94-523, under the name bar to under the
# window bar): the art zoomed this much about this point, so the XY window's frame goes under the SV border and bars.
ART_ZOOM, ZOOM_CENTRE = (705 - 27) / (678 - 53), (W / 2, 300.0)
# The SV panel over art that is mostly LaMa's (what lay under the XY panel): its brightness mapped as it is
# (compose.panel's contrast), not rank for rank, which stretches the near-flat fill into blotches; and the effect text
# broken as a paragraph (compose.text_block's min_tracking), not line by line, which spaces lines out by 2-3 px a
# letter where a long word just misses (XY133: 0.4-1.0 px).
PANEL_CONTRAST, MIN_TRACKING = 0.8, -0.6
# XY promos span years TCGdex's one set date does not: the copyright year's last figure ("©2016 Pokémon") is matched
# against prints of known years (©2014, ©2015, ©2016) and taken when it stands out by YEAR_MARGIN.
YEAR_FIGURES = {"4": ("xy3-20", "xyp-XY20"), "5": ("xy5-54",), "6": ("xy10-20", "g1-24")}
YEAR_BOX = (62, 976, 82, 993)
YEAR_MARGIN = 0.03


def is_xy_ex(card_id):
    return bool(XY_SETS.match(card_id)) and tcg.card(card_id).get("name", "").endswith(" EX")


def sv_wording(text):
    """Effect text as Scarlet & Violet prints it: a Pokemon-EX is a Pokemon ex."""
    return re.sub(r"Pok[eé]mon-EX\b", "Pokémon ex", text)


def read_card(card_id):
    """TCGdex's XY Pokemon-EX as compose.read_card's dict."""
    c = tcg.card(card_id)
    name = c.get("name", "")
    if c.get("category") != "Pokemon" or not name.endswith(" EX") or not XY_SETS.match(card_id):
        raise SystemExit(f"{card_id} is {name!r}: only XY Pokemon-EX convert from the XY frame")
    if name.startswith(("M ", "Primal ")) or c.get("stage") == "MEGA":
        raise SystemExit(f"{card_id}: Mega and Primal EX are not converted (their bar is not taken off yet)")
    types = c.get("types") or []
    if not types or types[0] not in xyframe.REFS:
        raise SystemExit(f"{card_id}: no XY frame for type {types[:1]} yet (have: {', '.join(xyframe.REFS)}); "
                         "the frame is matched off the print to take it off")
    s = tcg.set_info(c["set"]["id"])
    local = c.get("localId", "")
    promo = c["set"]["id"] == "xyp"
    official = (s.get("cardCount") or {}).get("official") or (c["set"].get("cardCount") or {}).get("official")
    digits = re.sub(r"\D", "", local)
    if promo:
        number = f"{int(digits):03d}" if digits else local          # XY133 -> 133, as Scarlet & Violet promos print
    else:
        number = f"{int(local):0{len(str(official))}d}/{official}" if local.isdigit() and official else local
    base = name[:-3].strip()
    printed = lambda t: sv_wording((t or "").replace("'", "’"))
    for b in (c.get("abilities") or []) + (c.get("attacks") or []):
        b["effect"] = printed(b.get("effect"))
        b["name"] = printed(b.get("name"))
    prefix = next((p for p in compose.PREFIXES if base.startswith(p + " ")), "")
    year = (s.get("releaseDate") or "")[:4]
    if promo:
        year = printed_year(tcg.scan(card_id), year)
    return {
        "id": card_id, "type": types[0], "prefix": prefix,
        "name": PRINTED_NAMES.get(base, base)[len(prefix):].strip(), "hp": str(c.get("hp", "")),
        "abilities": c.get("abilities") or [], "attacks": c.get("attacks") or [],
        "weakness": (c.get("weaknesses") or [None])[0], "resistance": (c.get("resistances") or [None])[0],
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "reg_mark": "", "set_code": ((s.get("abbreviation") or {}).get("official") or "").upper(),
        "number": number, "year": year,
        "stage": 0, "evolves_from": "", "portrait": "", "retype": False,
        "rarity_mark": "promo" if promo else "double",
    }


def _year_ink(scan):
    """How dark each pixel of the copyright year's last figure prints against the panel round it."""
    x0, y0, x1, y1 = YEAR_BOX
    lum = np.clip(luminance(scan[y0 - 12:y1 + 12, x0 - 12:x1 + 12, :3]), 0, 255).astype(np.uint8)
    bg = cv2.medianBlur(lum, 15).astype(np.float32)
    return np.clip((bg - lum) / np.maximum(bg - 40, 1), 0, 1)[12:-12, 12:-12]


def _ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


@functools.lru_cache(maxsize=1)
def _year_templates():
    return {d: [_year_ink(tcg.scan(c)) for c in ids] for d, ids in YEAR_FIGURES.items()}


def printed_year(scan, fallback):
    """The copyright year an XY print prints, or fallback when no figure stands out (XY133: 2016; its set: 2013)."""
    ink = _year_ink(scan)
    scores = []
    for figure, templates in _year_templates().items():
        best = -1.0
        for t in templates:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    moved = cv2.warpAffine(ink, np.float32([[1, 0, dx], [0, 1, dy]]), (t.shape[1], t.shape[0]))
                    best = max(best, _ncc(moved, t))
        scores.append((best, figure))
    scores.sort(reverse=True)
    return f"201{scores[0][1]}" if scores[0][0] - scores[1][0] >= YEAR_MARGIN else fallback


OWN_MARGIN = 56            # px: left of this the XY text zone's rows print nothing of their own (cost icons from 57,
                           # words from 62): what own_print finds there is the Pokemon's (XY133's toe, Kyogre's fin)


def _own_print(scan):
    """xyframe.own_print, less what it finds left of OWN_MARGIN in the text zone's rows: the art crossing the panel's
    edge there is dark against the panel as words are, and the cleaning took it."""
    out = xyframe.own_print(scan)
    _, y0, _, y1 = xyframe.TEXT_ZONE
    out[y0:y1, :OWN_MARGIN] = False
    return out


def xy_print(scan, type_name):
    """bool HxW: the XY frame and print on an XY EX scan: its name bar's and panel's pixels (as the type's clean
    layers show them, within FRAME_TOL), the rule box, and the print's own words, numbers and icons. Art popping out
    over the frame differs from it and is left."""
    rgb = scan[..., :3]
    out = _own_print(scan)
    for layer in (xyframe.bar(type_name, False), xyframe.panel(type_name)):
        on = layer[..., 3] > 127
        out |= on & (np.abs(rgb - layer[..., :3]).max(-1) <= FRAME_TOL)
    out |= xyframe.poly_alpha(xyframe.RULE_BOX) > 0.5
    # the window's bottom bar: its black, gold and silver (a print's own bar strays from the measured one), not the
    # art crossing it (the Pokemon's legs, bubbles: coloured)
    y0, y1 = xyframe.WINDOW_BAR
    band = np.zeros(out.shape, bool)
    band[y0 - 2:y1 + 2, xyframe.TUBE_X[0] - 6:xyframe.SLEEVE_X[1] + 4] = True
    out |= band & _bar_colours(rgb)
    out = fill_holes(dilate(out, 1), max_area=60)     # anti-aliased edges, single frame pixels inside the art's grain
    return out | (scan[..., 3] < 255)                 # the transparent corners: LaMa must not see their black


# Art popping out of the frame. XY133's Pokemon and bubbles run over its own frame (the window's side strips, the
# window bar, the panel): those shapes are set over the Scarlet & Violet frame again (its border, window bar and panel,
# not its name bar, rule box or words), as Scarlet & Violet prints let the art's splash run over theirs (svp-054). The
# strips go under the SV border (ART_ZOOM), so what ran over them runs over it; a leg over the XY window bar is followed
# up across the SV one, which lies higher on the art, and down to its tip.
POPOUT_DIFF = 45           # RGB levels a pixel stands out from the frame under it to be art over the frame
POPOUT_MIN = 150           # px: smaller shapes are the frame's grain or the art's faint speed lines, not objects
STRIPS, STRIP_ROWS = ((28, 53), (679, 706)), (100, 506)   # the XY window's side strips: columns, rows
EDGE_BANDS = (((28, 53), STRIP_ROWS), ((679, 706), STRIP_ROWS),   # where art reaches in over the frame's edge and
              ((30, OWN_MARGIN), (506, 864)))                   # goes on past it: the strips, and the panel's edge
                                                                # left of its words (XY133's foot, its toe)
GROW_STEPS, GROW_TOL = 60, 30   # a leg popping out under the XY bar is followed through the art, a pixel a step, ...
GROW_DOWN = 80                  # ... across the SV window bar and down to this many px under it, into colours ...
LEG_SAT, LEG_VAL = 0.5, 0.8     # ... like a leg's under the bar: saturated, not light (the water round it is lighter)
STREAK, NOTCH = 5, 7            # px: runs off a leg thinner than STREAK are the water's streaks; gaps across it narrower
                                # than NOTCH (its highlights) close
CUT_ROWS = (57, 98)             # px above the SV window bar and under it that GrabCut redraws a leg's outline in
CUT_RISE, CUT_FAR = 60, 30      # px: a leg may run on up into the window this far; art farther than CUT_FAR from it is not
                                # leg (the sky, the water)
CUT_NEAR = 20                   # px: where the print stood out from its frame this near a leg, it may be leg too (a
                                # pale sole the bar's colours were taken off with)
CUT_PAD = 30                    # px round a leg's reach its cut's box takes in, to learn what is not leg there
CUT_ITERATIONS, CUT_SEED = 8, 7
BUBBLE_R = (25, 70)             # px: the radius of a clear bubble a leg holds across the bar (XY133's: 42-48)
BUBBLE_CLEAR = (0.15, 0.8)      # a bubble's middle: saturation under, value over (clear water; XY133's 0.07, 0.92)
BUBBLE_RIM = 0.75               # its rim runs out to where the edge is this share of its strongest
HOLD_GAP = 12                   # px: a gap between a held bubble and the hand round it this wide (each side) closes
                                # (XY133's left wrist: its white cuff and the cup's rim under the bubble)
CONTINUE_TOL, CONTINUE_SHARE = 60, 0.5   # a shape on a strip goes on past its edge into the art: on this share of
                                         # its rows there, within CONTINUE_TOL RGB levels of the art 2-5 px past it
HOLE_MAX = 120             # px (SV): holes a shape's alpha closes (the grain its outline left out)
HULL_MAX = 2000             # px: shapes up to this size (bubbles, a blade's tip) are taken whole
CLOSE = 9                  # px: gaps a bigger shape's outline closes
BRIDGE = 7                 # px a shape over the SV border is carried on towards the window's art (the strip's own
                           # edge line lay between them on the XY card)
OBJECT_SAT, OBJECT_DARK = 0.3, 0.35  # an object's mean saturation at least (XY133's bubbles and legs 0.32-0.95; its
                                     # splash and speed lines under 0.1), or its mean value at most (a black blade)


def _bar_colours(rgb):
    """bool HxW: the window bar's black, gold and silver."""
    hue, sat, val = hsv(rgb)
    return (sat < 0.25) | (val < 0.2) | ((hue > 35) & (hue < 60) & (sat > 0.4))


def _over_frame(scan, type_name):
    """bool HxW, on the print: what stands out by POPOUT_DIFF from the XY frame under it (the name bar and the panel as
    the type's layers show them, the side strips as each of their columns' colour down the strip), not the print's
    own words and icons or the rule box."""
    rgb = scan[..., :3]
    diff = np.zeros(rgb.shape[:2], np.float32)
    for layer in (xyframe.bar(type_name, False), xyframe.panel(type_name)):
        on = layer[..., 3] > 127
        diff[on] = np.abs(rgb - layer[..., :3]).max(-1)[on]
    y0, y1 = STRIP_ROWS
    for x0, x1 in STRIPS:
        strip = rgb[y0:y1, x0:x1]
        diff[y0:y1, x0:x1] = np.abs(strip - np.median(strip, axis=0)).max(-1)
    return (diff > POPOUT_DIFF) & ~_own_print(scan) & ~(xyframe.poly_alpha(xyframe.RULE_BOX) > 0.5)


def popout(scan, type_name):
    """bool HxW, on the print: the solid shapes of art standing out by POPOUT_DIFF from the XY frame under them (the
    name bar and the panel as the type's layers show them, the side strips as each of their columns' colour down the
    strip), not the print's own words and icons, the rule box or the window bar's own colours; objects (OBJECT_SAT,
    OBJECT_DARK) that come out of the art beside the frame (_comes_out), a small one on a strip taken whole (a bubble's
    hull)."""
    rgb = scan[..., :3]
    out = _over_frame(scan, type_name)
    b0, b1 = xyframe.WINDOW_BAR
    out[b0 - 2:b1 + 2] &= ~_bar_colours(rgb[b0 - 2:b1 + 2])
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    out = fill_holes(drop_small(out, POPOUT_MIN), max_area=400)     # a bubble's middle lets the frame show through
    # objects (the Pokemon, bubbles: coloured; a dark blade), not the art's white splash and speed lines over the strips
    n, labels = cv2.connectedComponents(out.astype(np.uint8))
    _, sat, val = hsv(rgb)
    ids = labels.ravel()
    area = np.maximum(np.bincount(ids, minlength=n), 1)
    keep = (np.bincount(ids, sat.ravel(), n) / area >= OBJECT_SAT) | (np.bincount(ids, val.ravel(), n) / area <= OBJECT_DARK)
    keep[0] = False
    # that come out of the art beside the frame (_comes_out); not one alone on the panel (the art's light seen through
    # it, a bubble the SV text and rule box would cut into scraps) or the name bar (the SV one covers it)
    kind = {}
    for i in np.flatnonzero(keep):
        kind[i] = _comes_out(labels == i, rgb)
        keep[i] = kind[i] is not None
    out = keep[labels]
    # a bubble stands out by its rim; its pale middle matches the frame and lies open where it runs off the strip: a
    # small shape is taken whole (its hull)
    hulls = np.zeros(out.shape, np.uint8)
    for i in np.flatnonzero(keep):
        if kind[i] == "strip" and area[i] < HULL_MAX:        # a leg's hull would take the water beside it
            ys, xs = np.nonzero(labels == i)
            cv2.fillConvexPoly(hulls, cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)), 1)
    # a bigger one (a limb) keeps its outline, its gaps closed where its colour met the strip's
    closed = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE, CLOSE))) > 0
    return closed | (hulls > 0)


def _goes_on(shape, rgb, edge, outward):
    """bool: shape (HxW) meets a strip's edge and goes on past it into the art. edge: the first column past the strip,
    outward: +1 or -1 the way out. On CONTINUE_SHARE of the rows it comes within 6 px of the edge on, its own colour
    there is within CONTINUE_TOL of the art's 2-5 px past the edge."""
    inside = [edge - outward * k for k in range(1, 7)]
    past = [edge + outward * k for k in range(2, 6)]
    if min(past) < 0 or max(past) >= shape.shape[1]:
        return False
    near = shape[:, inside]
    rows = np.flatnonzero(near.any(1))
    if len(rows) < 3:
        return False
    own = (rgb[rows][:, inside] * near[rows][..., None]).sum(1) / near[rows].sum(1)[:, None]
    return (np.abs(own - rgb[rows][:, past].mean(1)).max(-1) <= CONTINUE_TOL).mean() >= CONTINUE_SHARE


def _comes_out(shape, rgb):
    """-> "strip", "bar" or None: a shape over the XY frame (on the print) is art coming out over it. Over a band at
    the frame's edge (EDGE_BANDS: a side strip, the panel's edge left of its words) it goes on past one of the band's
    edges (_goes_on: the Pokemon reaching out of the window, a foot or a bubble in from the card's edge), where art
    seen through the strip, or caught between its edges, does not; on the window bar it comes down out of the window
    (a leg)."""
    for (x0, x1), (y0, y1) in EDGE_BANDS:
        on = np.zeros_like(shape)
        on[y0:y1] = shape[y0:y1]
        if not on[:, x0:x1].any():
            continue
        edges = ((x1, 1), (x0 - 1, -1)) if x0 < W / 2 else ((x0 - 1, -1), (x1, 1))    # the window's side first
        if any(_goes_on(on, rgb, edge, outward) for edge, outward in edges):
            return "strip"
    b0 = xyframe.WINDOW_BAR[0]
    return "bar" if shape[b0:b0 + 3].any() else None


def _zoom(img, flags=cv2.INTER_CUBIC):
    cx, cy = ZOOM_CENTRE
    m = np.float32([[ART_ZOOM, 0, cx * (1 - ART_ZOOM)], [0, ART_ZOOM, cy * (1 - ART_ZOOM)]])
    return cv2.warpAffine(img, m, (W, H), flags=flags, borderMode=cv2.BORDER_REFLECT)


def grow_legs(alpha, art, band, cols):
    """alpha (HxW) grown through the art within cols (x0, x1), from the rows of the SV window bar (band: y0, y1) down
    to GROW_DOWN px under it: from a leg popping out under the XY window bar, a pixel a step (GROW_STEPS), into art
    within GROW_TOL of the leg next to it and coloured like an object: across the bar not the sky behind it (OBJECT_SAT,
    OBJECT_DARK), under it not the water round it either (LEG_SAT, LEG_VAL). The SV window bar lies higher on the art
    than the XY one: the leg crosses it, and keeps on down to its tip rather than fading into the panel. Runs thinner
    than STREAK px are dropped (the water's streaks the leg stands in), gaps across it narrower than NOTCH closed (its
    highlights)."""
    seeds = alpha > 0.5
    grown = seeds.copy()
    rgb = art[..., :3].astype(np.float32)
    region = np.zeros(grown.shape, bool)
    region[band[0]:band[1] + GROW_DOWN, cols[0]:cols[1]] = True
    kernel = np.ones((3, 3), np.float32)
    _, sat, val = hsv(rgb)
    fits = ((sat >= LEG_SAT) & (val <= LEG_VAL)) | (val <= OBJECT_DARK)
    fits[band[0]:band[1]] = ((sat >= OBJECT_SAT) | (val <= OBJECT_DARK))[band[0]:band[1]]
    for _ in range(GROW_STEPS):
        g = grown.astype(np.float32)
        count = cv2.filter2D(g, -1, kernel)
        mean = np.dstack([cv2.filter2D(rgb[..., c] * g, -1, kernel) for c in range(3)]) / np.maximum(count, 1)[..., None]
        step = region & ~grown & (count > 0) & (np.abs(rgb - mean).max(-1) <= GROW_TOL) & fits
        if not step.any():
            break
        grown |= step

    def disc(d):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    solid = (cv2.morphologyEx(grown.astype(np.uint8), cv2.MORPH_OPEN, disc(STREAK)) > 0) | seeds
    n, labels = cv2.connectedComponents(solid.astype(np.uint8))
    held = np.zeros(n, bool)
    held[np.unique(labels[seeds])] = True
    held[0] = False
    legs = held[labels]
    legs = seeds | (region & (cv2.morphologyEx(legs.astype(np.uint8), cv2.MORPH_CLOSE, disc(NOTCH)) > 0))
    out = alpha.copy()
    out[region] = np.maximum(out[region], cv2.GaussianBlur(legs.astype(np.float32), (0, 0), 0.7)[region])
    return out


def cut_legs(alpha, art, maybe=None):
    """alpha with the legs' outlines across the SV window bar and down to their tips redrawn by GrabCut on the art, a
    cut for each leg in a box round it (CUT_FAR and CUT_PAD past it; from CUT_ROWS[0] above the bar, the leg's own
    reach down and across, a foot running over the border too): its colours learned from its own surroundings, so a
    pale foot by the card's edge does not change how a leg across the card is cut. From what grow_legs found (the leg
    for sure where it is solid, maybe where it is not), and maybe (bool HxW: more that may be leg), up into the window
    (CUT_RISE), and not the art farther off (CUT_FAR). Colour alone takes a leg's pale side for the sky or the water
    round it and leaves the bar showing through its highlights; the cut follows its outline."""
    from . import frame
    top = frame.BAR_Y0 - CUT_ROWS[0]
    seeds = alpha > 0.3
    seeds[:top] = False
    seeds[frame.BAR_Y1 + CUT_ROWS[1]:] = False                   # a leg is looked for from the bar down to here
    if not seeds.any():
        return alpha

    def disc(r):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    reach = cv2.dilate(seeds.astype(np.uint8), disc(CUT_FAR)) > 0
    n, groups = cv2.connectedComponents(reach.astype(np.uint8))
    out = alpha.copy()
    img = cv2.cvtColor(np.clip(art[..., :3], 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    for g in range(1, n):
        mine = groups == g
        ys, xs = np.nonzero(mine)
        y0, y1 = max(top, ys.min() - CUT_PAD), min(H, ys.max() + 1 + CUT_PAD)
        x0, x1 = max(0, xs.min() - CUT_PAD), min(W, xs.max() + 1 + CUT_PAD)
        a = alpha[y0:y1, x0:x1] * mine[y0:y1, x0:x1]
        seed = (a > 0.3).astype(np.uint8)
        rise = cv2.dilate(seed, np.ones((CUT_RISE, 1), np.uint8), anchor=(0, CUT_RISE - 1)) > 0
        hint = maybe[y0:y1, x0:x1] & mine[y0:y1, x0:x1] if maybe is not None else np.zeros(seed.shape, bool)
        mask = np.full(seed.shape, cv2.GC_PR_BGD, np.uint8)
        near = cv2.dilate(((seed > 0) | hint).astype(np.uint8), disc(CUT_FAR)) > 0    # uint8: OpenCV 5 takes no bool
        mask[~near & ~rise] = cv2.GC_BGD
        mask[(seed > 0) | hint] = cv2.GC_PR_FGD
        mask[cv2.erode((a > 0.9).astype(np.uint8), disc(3)) > 0] = cv2.GC_FGD
        cv2.setRNGSeed(CUT_SEED)                                 # its colour models start from k-means: the same cut
        cv2.grabCut(np.ascontiguousarray(img[y0:y1, x0:x1]), mask, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    CUT_ITERATIONS, cv2.GC_INIT_WITH_MASK)
        cut = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
        k, parts = cv2.connectedComponents(cut)
        held = np.zeros(k, bool)
        held[np.unique(parts[seed > 0])] = True                    # what joins the leg, not a streak off by itself
        held[0] = False
        legs = cv2.GaussianBlur(held[parts].astype(np.float32), (0, 0), 0.8)
        own = cv2.dilate(mine[y0:y1, x0:x1].astype(np.uint8), disc(CUT_PAD // 2)) > 0
        own[:max(0, frame.BAR_Y0 - 6 - y0)] = False              # above: the window, where the art shows anyway
        out[y0:y1, x0:x1][own] = legs[own]
    return out


def held_bubbles(alpha, art):
    """alpha with the clear bubbles a leg holds across the SV window bar taken whole (Hough circles in the art,
    BUBBLE_R): clear in the middle (BUBBLE_CLEAR), out to its rim (BUBBLE_RIM), touching a leg, and the hand round it
    closed up to the leg (HOLD_GAP). Its middle is as pale as the sky round it, so no cut by colour takes it, nor the
    white cuff by it; XY133's left foot holds one over the XY bar."""
    from . import frame
    y0, y1 = frame.BAR_Y0 - CUT_ROWS[0] - BUBBLE_R[1], frame.BAR_Y1 + CUT_ROWS[1]
    x0, x1 = frame.INNER_X0, frame.INNER_X1
    rgb = np.clip(art[..., :3], 0, 255).astype(np.float32)
    grey = cv2.GaussianBlur(cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY), (0, 0), 2)
    circles = cv2.HoughCircles(grey[y0:y1, x0:x1], cv2.HOUGH_GRADIENT, dp=1, minDist=40, param1=90, param2=30,
                               minRadius=BUBBLE_R[0], maxRadius=BUBBLE_R[1])
    if circles is None:
        return alpha
    _, sat, val = hsv(rgb)
    edge = np.hypot(cv2.Sobel(grey.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(grey.astype(np.float32), cv2.CV_32F, 0, 1))
    yy, xx = np.mgrid[0:H, 0:W]
    out = alpha.copy()
    for cx, cy, r in circles[0]:
        cx, cy = cx + x0, cy + y0
        if not (cy - r < frame.BAR_Y1 and cy + r > frame.BAR_Y0):           # not across the bar
            continue
        d = np.hypot(xx - cx, yy - cy)
        middle = d < 0.8 * r
        if sat[middle].mean() >= BUBBLE_CLEAR[0] or val[middle].mean() <= BUBBLE_CLEAR[1]:
            continue                                                         # not clear water
        rings = {rr: float(edge[(d >= rr - 0.5) & (d < rr + 0.5)].mean()) for rr in range(int(r), int(r) + 15)}
        peak = max(rings.values())
        rim = max(rr for rr, e in rings.items() if e >= BUBBLE_RIM * peak)
        if not (out[(d >= rim) & (d < rim + 6)] > 0.5).any():                 # no leg holds it
            continue
        bubble = np.clip(rim + 0.5 - d, 0, 1)
        bubble[:frame.BAR_Y0 - 6] = 0
        out = np.maximum(out, bubble.astype(np.float32))
        # the hand round it: what lies between the bubble and the leg that holds it (a cuff, the cup's rim) closes
        held = cv2.morphologyEx((out > 0.5).astype(np.uint8), cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * HOLD_GAP + 1, 2 * HOLD_GAP + 1))) > 0
        hand = held & (d < rim + 2 * HOLD_GAP) & (yy >= frame.BAR_Y0 - 6)
        out = np.maximum(out, hand.astype(np.float32))
    return out


# Outlines traced by hand on a print (SV coordinates), where its shapes beat any rule. "art": shapes added to what the
# rules found; "alone": shapes that alone decide within HAND_MARGIN px round them (the rules' outline replaced: inside
# is art, the margin not), from the window bar down and inside the border; "not_art": shapes cleared. Inside "zones"
# (x0, y0, x1, y1) the pop-out takes the print's own colours, which the cleaning took off for the frame's or the
# print's (a white cuff over the bar, a blue rim among the words). "behind": shapes of the print laid back over the
# panel as seen through it, under the words (behind_by_hand; the hybrid style shows them whole).
def _ellipse(cx, cy, rx, ry, angle, n=32):
    """A traced ellipse's outline: n points round it, its rx axis turned angle degrees clockwise."""
    t, a = np.linspace(0, 2 * np.pi, n, endpoint=False), np.radians(angle)
    return [(float(cx + rx * np.cos(u) * np.cos(a) - ry * np.sin(u) * np.sin(a)),
             float(cy + rx * np.cos(u) * np.sin(a) + ry * np.sin(u) * np.cos(a))) for u in t]


XY133_BAND = [(94, 546), (80, 555), (66, 565), (52, 578), (40, 590), (33, 599), (31, 604), (30, 616), (30, 628),
              (28, 638), (22, 648), (12, 653), (0, 656)]                 # the left foot's underside, its toe's rim
XY133_RIM = [(96, 546), (104, 553), (112, 560), (120, 566), (128, 572), (136, 576), (144, 579), (152, 581),
             (160, 582), (168, 582), (176, 581), (184, 580), (192, 578), (200, 577)]   # the cup's rim under the bubble
XY133_LEAF = [(505, 495), (507, 488), (513, 484), (520, 485), (530, 491), (540, 501), (550, 511), (560, 523),
              (568, 535), (576, 545), (583, 555), (588, 565), (591, 575), (591, 582), (588, 586), (582, 588),
              (575, 587), (568, 583), (560, 578), (550, 572), (544, 566), (538, 558), (532, 552), (527, 546),
              (522, 539), (517, 532), (513, 525), (510, 516), (507, 506)]   # the middle foot, its pale side and tip
XY133_RIGHT_LEG = [(641, 470), (642, 480), (642, 500), (640, 520), (637, 540), (633, 560), (630, 576), (627, 587),
                   (633, 581), (640, 571), (650, 559), (658, 547), (666, 536), (673, 527), (679, 519), (686, 507),
                   (690, 499), (694, 490), (698, 481), (702, 473), (704, 470)]   # down to its point, by XY's bracket
XY133_HAND = [(290, 481), (505, 481), (510, 505), (500, 508), (490, 509), (470, 511), (450, 512), (440, 520),
              (420, 523), (400, 518), (390, 510), (380, 506), (370, 502), (350, 500), (336, 499), (290, 495)]   # its stem
              # and joint, its rounded foot, the arm on to the middle foot and the body over the left foot's tip, under
              # the SV bar (the XY one was lower)
HAND = {
    "xyp-XY133": dict(
        art=[[(0, 548), (60, 548), (88, 541)] + XY133_BAND,             # the left foot: sole, the band under it, toe
             [(94, 546), (100, 540), (130, 545), (170, 560), (200, 566)] + XY133_RIM[::-1],   # the cup's lower left
             XY133_HAND],
        alone=[XY133_LEAF, XY133_RIGHT_LEG],
        not_art=[XY133_RIM + [(200, 690), (0, 690)] + XY133_BAND[::-1]],  # the water under them, behind the panel
        behind=[_ellipse(421, 563.5, 10.5, 12, 10), _ellipse(471.5, 577, 24.5, 20.5, 35)],   # the drops splashing
                                                                 # under the hand, seen through the panel
        zones=[(0, 495, 205, 690), (495, 478, 600, 598), (620, 478, 704, 596)]),
}
HAND_MARGIN = 14            # px round a shape traced to decide alone, where the rules' outline is set aside
HAND_FEATHER = 3            # px the print's colours fade into the art's round a hand-traced zone


def by_hand(card_id, colour, alpha, art, scan):
    """(RGB, alpha) with the card's hand-traced outlines (HAND) laid over what the rules found, the print's own colours
    inside its zones (not over the print's own words and icons): unchanged for a card with none."""
    from . import frame
    hand = HAND.get(card_id)
    if hand is None:
        return colour, alpha

    def cover(polygons):
        out = np.zeros(alpha.shape, np.float32)
        for points in polygons:
            out = np.maximum(out, xyframe.poly_alpha(points))
        return out
    alone = cover(hand.get("alone", []))
    if alone.any():
        reach = cv2.dilate((alone > 0).astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * HAND_MARGIN + 1, 2 * HAND_MARGIN + 1))) > 0
        reach[:frame.BAR_Y0 - 6] = False                         # above: the window, where the art shows anyway
        reach[:, :frame.INNER_X0] = reach[:, frame.INNER_X1:] = False    # the border keeps what the rules found
        alpha = np.where(reach, alone, alpha)
    alpha = np.maximum(alpha, cover(hand.get("art", [])))       # after: a shape added is not cleared by one's margin
    alpha = np.minimum(alpha, 1 - cover(hand.get("not_art", [])))
    zone = np.zeros(alpha.shape, np.float32)
    for x0, y0, x1, y1 in hand.get("zones", []):
        zone[y0:y1, x0:x1] = 1
    own = np.clip(_zoom(_own_print(scan).astype(np.float32), cv2.INTER_LINEAR), 0, 1) > 0.5
    traced = np.maximum(cover(hand.get("art", [])), alone) > 0.5        # a traced shape is the art's, whatever
    zone = cv2.GaussianBlur(zone, (0, 0), HAND_FEATHER) * (~own | traced)   # the print's ink test took it for
    printed = np.clip(_zoom(scan[..., :3].astype(np.float32)), 0, 255)
    return colour * (1 - zone[..., None]) + printed * zone[..., None], alpha


BEHIND_SHOW = 0.5           # share of a "behind" shape the panel lets through: muted and tinted, its own blues and
                            # highlights kept, as svp-054's panel shows the drops behind it (mapped by brightness, as
                            # the panel maps the art, XY133's drops' blues lie on the Water panel's flat middle and only
                            # their darkest ink showed, grey specks); the hybrid style, with no panel, shows it whole


def behind_by_hand(card_id, scan, show=BEHIND_SHOW):
    """(RGB, alpha) HxW of the card's hand-traced "behind" shapes (HAND) from the print (ART_ZOOM, a soft edge), its
    alpha the share `show` the panel lets through, or None for a card with none: what the cleaning took off under the
    panel for the frame's or the print's (XY133's drops under its hand), laid over the panel as seen through it."""
    shapes = HAND.get(card_id, {}).get("behind", [])
    if not shapes:
        return None
    cover = np.zeros((H, W), np.float32)
    for points in shapes:
        cover = np.maximum(cover, xyframe.poly_alpha(points))
    cover = cv2.GaussianBlur(cover, (0, 0), 0.7)
    return np.clip(_zoom(scan[..., :3].astype(np.float32)), 0, 255), cover * show


def popout_layer(card_id, art):
    """(RGB, alpha) HxW on the Scarlet & Violet card: the art popping out of the XY frame (popout), laid as the art is
    (ART_ZOOM), carried to the window's art over the strips' own edge lines (BRIDGE), its legs followed across the SV
    window bar and down over the panel (grow_legs), their outlines cut there (cut_legs) with the bubbles they hold
    (held_bubbles); its colours the art's own. Then whatever was traced by hand for the card (by_hand)."""
    from . import frame
    scan = tcg.scan(card_id)
    type_name = (tcg.card(card_id).get("types") or ["Water"])[0]
    shape = popout(scan, type_name).astype(np.float32)
    alpha = np.clip(_zoom(shape, cv2.INTER_LINEAR), 0, 1)
    near = np.zeros(alpha.shape, bool)                   # the border's inner edge, either side
    near[:, frame.INNER_X0 - 12:frame.INNER_X0 + 6] = near[:, frame.INNER_X1 - 6:frame.INNER_X1 + 12] = True
    bridged = cv2.dilate((alpha > 0.5).astype(np.uint8), np.ones((1, 2 * BRIDGE + 1), np.uint8)) > 0
    alpha[near & bridged] = 1.0
    alpha = grow_legs(alpha, art, (frame.BAR_Y0 - 6, frame.BAR_Y1 + 4), (frame.INNER_X0, frame.INNER_X1))
    # where the print stood out from its frame next to a leg, it may be leg too (a pale sole the bar's colours went with)
    stood_out = np.clip(_zoom(_over_frame(scan, type_name).astype(np.float32), cv2.INTER_LINEAR), 0, 1) > 0.5
    near = cv2.dilate((alpha > 0.5).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CUT_NEAR + 1, 2 * CUT_NEAR + 1))) > 0
    alpha = held_bubbles(cut_legs(alpha, art, stood_out & near), art)
    alpha = np.maximum(alpha, fill_holes(alpha > 0.5, HOLE_MAX))
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    return by_hand(card_id, art[..., :3], alpha, art, scan)


def clean_art(card_id):
    """RGBA HxW: the XY print's art with its frame and print rebuilt by LaMa and its window laid onto the SV one
    (ART_ZOOM; cached), and the mask taken off (on the print)."""
    f = cache.path("art", f"{card_id}-from-xy-v{CLEAN_VERSION}.png")
    scan = tcg.scan(card_id)
    mask = xy_print(scan, (tcg.card(card_id).get("types") or ["Water"])[0])
    if f.exists():
        return load_rgba(f), mask
    art = _zoom(inpaint.inpaint(scan, mask))
    art[..., 3] = scan[..., 3]
    save_rgba(art, f)
    return art, mask


# The water a Scarlet & Violet Water print shows behind its panel (refs.SPLASH's print), under the converted card's
# panel: the XY panel came off over LaMa's near-flat fill, and it was too plain once the border round it carried water.
PANEL_WATER = (1.8, 1.0, 0.45)   # its brightness swing x1.8 (the panel maps brightness at PANEL_CONTRAST, which flattens
                                 # it); in full by the panel's edges, where the splash comes in off the border; 45% of it
                                 # behind the text
WATER_EDGE = (8, 10, 140)        # px in from the panel's edges: none (the print's own panel rim), rising to full, then
                                 # fading to the middle's share


def _water_weight():
    """HxW float32: how much of the print's water lies under the panel (PANEL_WATER, WATER_EDGE), from under the
    window bar (fading in over 30 px below it) to the panel's edges."""
    from . import frame
    skip, rise, reach = WATER_EDGE
    _, edge_share, middle = PANEL_WATER
    xx, yy = np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)

    def bump(d):                                         # d: px in from an edge
        up = np.clip((d - skip) / rise, 0, 1)
        down = np.clip(1 - (d - skip - rise) / reach, 0, 1)
        return 0.5 - 0.5 * np.cos(np.pi * np.minimum(up, down))
    near = np.maximum(np.maximum(bump(xx - frame.INNER_X0)[None, :], bump(frame.INNER_X1 - 1 - xx)[None, :]),
                      bump(frame.PANEL_Y1 - 1 - yy)[:, None])
    inside = ((xx >= frame.INNER_X0 + skip) & (xx < frame.INNER_X1 - skip))[None, :] & (yy < frame.PANEL_Y1 - skip)[:, None]
    weight = middle * inside + (edge_share - middle) * near
    return (weight * np.clip((yy - frame.BAR_Y1) / 30, 0, 1)[:, None]).astype(np.float32)


def panel_water(art, type_name):
    """art with the water a Scarlet & Violet print of the type shows behind its panel set under the SV panel
    (refs.SPLASH: svp-054's, its frame and print rebuilt by LaMa, xycompose.clean_art): its brightness only, which is
    all the panel maps, swung PANEL_WATER[0] times round our panel's own middle, as much of it as _water_weight lays
    there (past 0-255 where it is brightest: the panel maps it, nothing shows it). The art window is left as it is;
    art unchanged for a type with no such print."""
    from . import frame, refs, xycompose
    ref = refs.SPLASH.get(refs.DERIVED.get(type_name, type_name))
    if ref is None:
        return art
    water, _ = xycompose.clean_art(ref[0])
    rows, cols = slice(frame.BAR_Y0, frame.PANEL_Y1), slice(frame.INNER_X0, frame.INNER_X1)    # compose.panel's
    lum, wlum = luminance(art[..., :3]), luminance(water[..., :3])
    swing = PANEL_WATER[0]
    target = np.median(lum[rows, cols]) + swing * (wlum - np.median(wlum[rows, cols]))
    weight = _water_weight()
    out = art.copy()
    out[..., :3] = art[..., :3] + (weight * (target - lum))[..., None]
    return out


def layered(lower, upper):
    """(RGB, alpha) of one layer laid over another, each (RGB, alpha) HxW."""
    (rgb0, a0), (rgb1, a1) = lower, upper
    alpha = a1 + a0 * (1 - a1)
    rgb = (rgb1 * a1[..., None] + rgb0 * (a0 * (1 - a1))[..., None]) / np.maximum(alpha, 1e-6)[..., None]
    return rgb, alpha


def compose_card(card_id, opts, card=None):
    """-> (RGBA HxW, report): the XY Pokemon-EX set as a Scarlet & Violet ex by compose.py: its art popping out over
    the SV frame (popout_layer), over the water a Scarlet & Violet print of its type splashes over the border round
    the panel (frame.border_splash: the XY print's own lies past the SV card's edge, ART_ZOOM), and what the hand
    traced of the print behind the panel, seen through it (behind_by_hand); in the panel style, that print's water
    under the panel too (panel_water)."""
    from . import frame
    card = card or read_card(card_id)
    art, _ = clean_art(card_id)
    over = popout_layer(card_id, art)
    splash = frame.border_splash(card["type"])
    if splash is not None:
        over = layered(splash, over)
    behind = behind_by_hand(card_id, tcg.scan(card_id), BEHIND_SHOW if opts.style == "panel" else 1)
    if behind is not None:                              # under the art popping out and the splash, over the panel
        over = layered(behind, over)
    under = panel_water(art, card["type"]) if opts.style == "panel" else art      # hybrid shows the art as it is
    return compose.compose(card_id, opts, card=card, art=under, panel_contrast=PANEL_CONTRAST,
                           min_tracking=MIN_TRACKING, popout=over)
