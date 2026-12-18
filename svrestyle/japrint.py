"""The English print of a Japanese card no English card prints the art of (japanese.py): the Japanese scan with its
Japanese words taken off and the English set as the English prints set them. tcg.scan gives it for a Japanese id
(tcg.printed gives the Japanese print), so the editor edits it in place as it does any Scarlet & Violet or Mega
Evolution print (modern.py).

Scarlet & Violet and Mega Evolution print the same frames in both languages; what differs is the words. Measured on
Storm Emeralda (M6) against its English prints, Delta Reign (me06: Kyogre M6-018 / me06-026, Groudon M6-084 /
me06-111, the same art, registered by japanese.register):
- the same in both: the frame, the art, the HP and its label, the type icon, the weakness row's icons, values and
  rules, the regulation mark's box, the illustrator line ("Illus. ..." in the same face, place and ink);
- Japanese only, set again in English: the Stage tab's word (たね -> BASIC), the "Evolves from" line, the name,
  the Pokedex line, the abilities and attacks (the English blocks stack by their own rule: Mega Evolution's for a
  regular card, Absol ex's for an ex), the weakness row's labels, the set code box (the English one adds "EN"), the
  number with the rarity (letters -> the English mark), the flavour text, the copyright line.

How (english_print, cached per print and card with what it set, by kind: layers):
- a regular card (Common, Uncommon, Rare, a promo; frame_of): set again on its type's English frame (meframe.template)
  as mecompose sets an older card, the Japanese art window (and a promo's stamp over its rim) and evolution portrait
  kept: regular();
- a full art (an Art Rare): edited in place: in_place(). Every word on a Gen 9 full art is dark in a white keyline,
  in both languages, so the words are where those meet (text(): no dark far from the white; in the abilities and
  attacks, letters the white rings all round), the cost icons are circles on their slots, the Ability badge its red
  pill; LaMa rebuilds what they cover, the copyright line on the border is filled down each column. The English is
  set dark in a white keyline as wide as Delta Reign's Illustration Rares set it (KEYLINES).
- printings(): its holofoil as TCG Live would print its English one (plates.py learns the plates), for
  foil.build_modern; refusal(): what is not converted yet (full-art ex, other full-art rarities, Energy). A Double
  Rare ex is japex.py's (its frame's own inks, rule box, Mega badge).
"""
import hashlib
import warnings

import cv2
import numpy as np

from . import cache, compose, frame, inpaint, japanese, layers, mecompose, meframe, stage
from . import typeset as ts
from .imaging import dilate, fill_holes, grow, hsv, load_rgba, luminance, save_rgba

W, H = 733, 1024
VERSION = 13                # bump when english_print() makes its print differently (cached)

# Where the Japanese words lie (registered onto the English layout), by part. The weakness row: its labels only (its
# icons, values and the divider are the English print's).
# Every zone stays KEY_REACH px clear of the art's edge on the border (x 28 / 703, y 995): art against the silver
# reads as a keyline's edge.
NAME_ZONE = (126, 34, 512, 98)
MOVES_ZONE = (34, 528, 699, 872)
LABEL_BOXES = ((36, 880, 112, 912), (226, 880, 304, 912), (446, 880, 520, 912))
FOOTER_ZONE = (64, 956, 345, 992)      # set box, number, rarity letters (right of the regulation mark, under Illus.)
FLAVOR_ZONE = (268, 920, 699, 992)
COPYRIGHT_ZONE = (150, 1001, 590, 1021)   # its letters (both languages: x 218-516)

# Japanese words over art are set as letters in one shade with a keyline of the other round them (dark letters in a
# white keyline, light ones in a dark one, the zone's own way). Where the two shades meet (DARK: luminance under;
# LIGHT: over, low saturation; within KEY_REACH px of each other) is the words, a letter's fill and keyline together:
# those pixels joined (CLOSE px) into shapes, each no taller than TEXT_MAX_H (a line of letters; a word's keylines
# touch) and TEXT_MIN px at least, in lines of LINE_SHAPES shapes or more (centres LINE_DY rows and LINE_DX columns
# apart) where art could pass for words (the moves and flavour zones). The keyline is outside: the shade most of a
# shape's outer edge is in is the keyline's, the other the letters' fill (a dark keyline 1-2 px wide round light
# letters too, which a test of each letter's own ring misses: M6-084's flavour and effect text).
DARK, LIGHT, LIGHT_SAT = 110, 195, 0.3
KEY_REACH = 3
CLOSE = 3
TEXT_MIN, TEXT_MIN_H = 12, 7   # px: smaller shapes are specks of art (a ruby kana with its keyline: 9-11 tall)
WIDE = 1.5                  # a shape this much wider than tall is words (a line or two joined by their ruby)
FAR, FAR_SHARE = 5.5, 0.08  # px from the white a dark letter's stroke stays within (bold names: 4-5); share past it
LINE_DY, LINE_DX, LINE_SHAPES = 10, 120, 2
COUNTER = 40                # px: a letter's counters closed up to this size
MASK_GROW = 2               # px round what is taken off: anti-aliasing past the keyline
# Cost icons: circles of ICON_R px radius, centres in ICON_COLS; taken off with ICON_GROW px round them.
ICON_R, ICON_COLS, ICON_GROW = (15, 23), (40, 260), 3
# The copyright line on the silver border: dark grey on light silver (its letters under COPY_DARK luminance).
COPY_DARK, COPY_GROW, COPY_REACH = 35, 2, 6
# The copyright line full arts print (Illustration Rares of me02 to me06, sv04, sv06: their line's darkest 3 % median
# (41, 36, 41), darkest pixel 38): Gill Sans Medium comes nearest (43, as wide; Regular's thin strokes reach 62)
COPY_FACE, COPY_INK = ts.MEDIUM, np.array([41, 36, 41], np.float32)


# ---------------------------------------------------------------- finding the Japanese words
def _zone(box):
    m = np.zeros((H, W), bool)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = True
    return m


class Text:
    """The words found in a zone: shapes (labels HxW, {label: (x0, y0, x1, y1)}) of the letters with their keyline,
    and the print's two shades there (dark, light: bool HxW)."""

    def __init__(self, labels, boxes, dark, light):
        self.labels, self.boxes, self.dark, self.light = labels, boxes, dark, light

    def mask(self, keep=None):
        """bool HxW: the shapes (those keep(box) says, default all), their counters closed."""
        ids = [i for i, b in self.boxes.items() if keep is None or keep(b)]
        if not ids:
            return np.zeros((H, W), bool)
        return fill_holes(np.isin(self.labels, ids), COUNTER)

    def shade(self, keep=None):
        """The letters' fill shade ("dark" | "light") of those shapes: the other shade is on most of their outer edge;
        None when there are none."""
        m = self.mask(keep)
        if not m.any():
            return None
        edge = m & ~(cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        return "dark" if (edge & self.light).sum() >= (edge & self.dark).sum() else "light"


def text(scan, where, lines=False, ringed=False):
    """The words in where (Text). ringed: only shapes most of whose dark pixels are letters the white rings (the
    abilities and attacks, where art stands round the words; the other zones hold words alone, and small letters'
    thin strokes ring less cleanly)."""
    L = luminance(scan[..., :3])
    _, sat, _ = hsv(scan[..., :3])
    dark, light = L < DARK, (L > LIGHT) & (sat < LIGHT_SAT)
    letters = _letters(L, sat, dark, light, where, ringed)
    meet = (letters | (light & dilate(letters, KEY_REACH))) & where        # each letter with its white keyline
    joined = cv2.morphologyEx(meet.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((CLOSE, CLOSE), np.uint8)) > 0
    joined &= where
    n, lab, st, cen = cv2.connectedComponentsWithStats(joined.astype(np.uint8), connectivity=8)
    ok = (st[:, cv2.CC_STAT_AREA] >= TEXT_MIN) & (st[:, cv2.CC_STAT_HEIGHT] >= TEXT_MIN_H)
    ok[0] = False
    if lines:
        ids = np.flatnonzero(ok)
        cy, x0 = cen[ids, 1], st[ids, cv2.CC_STAT_LEFT]
        x1 = x0 + st[ids, cv2.CC_STAT_WIDTH]
        for j, i in enumerate(ids):
            gap = np.maximum(0, np.maximum(x0 - x1[j], x0[j] - x1))       # columns between the two shapes
            near = (np.abs(cy - cy[j]) <= LINE_DY) & (gap <= LINE_DX)
            wide = st[i, cv2.CC_STAT_WIDTH] >= WIDE * st[i, cv2.CC_STAT_HEIGHT]   # words, lines, joined
            if near.sum() < LINE_SHAPES and not wide:
                ok[i] = False
    boxes = {int(i): (int(st[i, 0]), int(st[i, 1]), int(st[i, 0] + st[i, 2]), int(st[i, 1] + st[i, 3]))
             for i in np.flatnonzero(ok)}
    return Text(lab, boxes, dark & where, light & where)


# A letter's dark piece takes in its soft edge (PIECE_DARK), so the ring just round it is its keyline's white
# (KEY_LIGHT): next to the stroke's own core the anti-aliased pixels read mid grey.
RINGED, PIECE_DARK, KEY_LIGHT = 0.6, 140, 175


def _letters(L, sat, dark, light, where, ringed):
    """bool HxW: the dark pieces in where (8-connected, their soft edge in: PIECE_DARK) that are a letter's, each judged
    on its own: FAR_SHARE of its dark pixels at most further than FAR from the light (a letter's strokes lie within its
    white keyline's reach; art's dark areas run on past it) and, ringed, RINGED of the pixels just round it light
    (KEY_LIGHT; a mouth's dark edged by white teeth on one side is not: Kyogre M6-080's by its first attack). Judged
    as whole shapes joined with their keylines, a line of letters beside dark art was one shape with the art and failed
    with it (Maractus SV9-101's bricks)."""
    pieces = (L < PIECE_DARK) & where
    n, lab = cv2.connectedComponents(pieces.astype(np.uint8), connectivity=8)
    if n < 2:
        return np.zeros(L.shape, bool)
    flat = lab.ravel()
    far = dark & (cv2.distanceTransform((~light).astype(np.uint8), cv2.DIST_L2, 3) > FAR)
    dark_n = np.bincount(flat, weights=dark.ravel().astype(np.float64), minlength=n)
    far_n = np.bincount(flat, weights=far.ravel().astype(np.float64), minlength=n)
    ok = (dark_n > 0) & (far_n <= FAR_SHARE * np.maximum(dark_n, 1))
    if ringed:
        ok &= _ring_share(lab, n, (L > KEY_LIGHT) & (sat < LIGHT_SAT + 0.05)) >= RINGED
    ok[0] = False
    return ok[lab]


def _ring_share(lab, n, light):
    """Per label of lab (n of them): the share of the pixels just round it (within 1.5 px) that are light."""
    near, idx = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 3,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(lab)
    lut = np.zeros(idx.max() + 1, np.int32)
    lut[idx[ys, xs]] = lab[ys, xs]
    owner = lut[idx]
    ring = (near > 0.5) & (near <= 1.5)
    total = np.bincount(owner[ring], minlength=n).astype(np.float64)
    lit = np.bincount(owner[ring & light], minlength=n).astype(np.float64)
    return lit / np.maximum(total, 1)


def icons(scan, box):
    """[(cx, cy, r)]: the cost icons in box: circles on the cost columns."""
    x0, y0, x1, y1 = box
    gray = cv2.GaussianBlur(cv2.cvtColor(np.clip(scan[..., :3], 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY),
                            (5, 5), 1)
    c0, c1 = ICON_COLS
    found = cv2.HoughCircles(gray[y0:y1, c0:c1], cv2.HOUGH_GRADIENT, dp=1, minDist=30, param1=80, param2=20,
                             minRadius=ICON_R[0], maxRadius=ICON_R[1])
    return [(float(cx) + c0, float(cy) + y0, float(r)) for cx, cy, r in ([] if found is None else found[0])]


def _discs(found, grow_px):
    yy, xx = np.mgrid[:H, :W]
    out = np.zeros((H, W), bool)
    for cx, cy, r in found:
        out |= np.hypot(xx - cx, yy - cy) <= r + grow_px
    return out


def badges(scan, box):
    """bool HxW: the red Ability badges in box (gx.badge_pills: the pill each prints)."""
    from . import gx
    hue, sat, val = hsv(scan[..., :3])
    return gx.badge_pills(hue, sat, val, box[1], box[3]) & _zone(box)


def words(scan):
    """{part: (bool HxW of the Japanese words there, Text)}: name, moves (with the cost icons and the Ability
    badge), labels, footer (with the set code's box), flavor."""
    out = {}
    for part, box, lines in (("name", NAME_ZONE, False), ("moves", MOVES_ZONE, False), ("labels", None, False),
                             ("footer", FOOTER_ZONE, False), ("flavor", FLAVOR_ZONE, False)):
        where = _zone(box) if box else np.logical_or.reduce([_zone(b) for b in LABEL_BOXES])
        found = text(scan, where, lines=lines, ringed=part == "moves")
        out[part] = (found.mask() & where, found)
    discs = _discs(icons(scan, MOVES_ZONE), ICON_GROW)
    moves, found = out["moves"]
    out["moves"] = (moves | discs | badges(scan, MOVES_ZONE), found)
    box = _footer_box(scan)
    if box is not None:
        out["footer"] = (out["footer"][0] | box, out["footer"][1])
    return out


# Scarlet & Violet and Mega Evolution full arts print every word dark in a white keyline, in both languages (Groudon
# M6-084 / me06-111 alike, part by part; over dark art the white halo reads as white letters at a glance): the English
# is set so, the keyline as wide as the English prints set it, read off Delta Reign's Illustration Rares
# (modern.print_ink on me06-104 to -111: name 2.45, attacks 2.3-2.45, labels 2.0-2.2, flavour 2.2-2.35 px).
KEYLINES = {"name": 2.45, "moves": 2.4, "body": 2.35, "labels": 2.1, "footer": 2.0, "flavor": 2.25}


def inks(scan=None, found=None):
    """{part: (fill, keyline)}: the ink each part is set in on a full art (KEYLINES): dark, in a white keyline."""
    dark = np.array(frame.DARK_INK, np.float32)
    return {part: (dark, (compose.WHITE, width, 1.0)) for part, width in KEYLINES.items()}


def _footer_box(scan):
    """bool HxW: the Japanese set code's box (a dark rounded box with the code in white, right of the regulation
    mark's), as wide as the print has it: the dark run along its middle row from the English box's left edge."""
    rects = compose.footer_box_rects("J", "XX")
    x0, y0, _, y1 = (round(v) for v in rects[-1][:4])
    L = luminance(scan[..., :3])
    mid = (y0 + y1) // 2
    row = L[mid - 3:mid + 4].min(axis=0)
    x = x0 + 2
    while x < W - 1 and (row[x] < 120 or L[y0 + 3:y1 - 3, x].min() < 80):
        x += 1
    if x - x0 < 20:
        return None
    m = np.zeros((H, W), bool)
    m[y0 - 1:y1 + 2, x0 - 1:x + 2] = True
    return m


def copyright_line(scan):
    """bool HxW: the copyright line's letters on the bottom border (COPY_DARK levels darker than the border's silver
    on their row), grown."""
    x0, y0, x1, y1 = COPYRIGHT_ZONE
    L = luminance(scan[..., :3])[y0:y1, x0:x1]
    silver = np.percentile(L, 80, axis=1, keepdims=True)
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = L < silver - COPY_DARK
    return dilate(m, COPY_GROW)


def fill_columns(img, where, reach=COPY_REACH):
    """Fill the where pixels down each column: from the median of the reach px clear of it above to those below."""
    out = img.copy()
    for x in np.flatnonzero(where.any(axis=0)):
        col = where[:, x]
        for a, b in _runs(col):
            top = img[max(0, a - reach):a, x, :3]
            bottom = img[b:min(H, b + reach), x, :3]
            if not len(top) or not len(bottom):
                continue
            t0, t1 = np.median(top, axis=0), np.median(bottom, axis=0)
            k = (np.arange(a, b) - a + 0.5)[:, None] / max(1, b - a)
            out[a:b, x, :3] = t0 * (1 - k) + t1 * k
    return out


def _runs(line):
    row = line.astype(np.int8)
    return zip(np.flatnonzero(np.diff(np.r_[0, row]) == 1), np.flatnonzero(np.diff(np.r_[row, 0]) == -1) + 1)


# ---------------------------------------------------------------- setting the English
def _copy_kinds(canvas, drawn_on, rec, kinds, reach):
    """Copy what was drawn on drawn_on (a copy of canvas) under the given kinds of rec, reach px round their
    coverage, back onto canvas; their coverage goes to the layers being recorded."""
    cover = np.zeros((H, W), np.float32)
    for k in kinds:
        if k in rec:
            cover = np.maximum(cover, rec[k])
            with layers.kind(k):
                layers.record(rec[k])
    where = dilate(cover > 0.01, int(np.ceil(reach)) + 1)
    canvas[where] = drawn_on[where]


def set_name(canvas, card, ink):
    """The English name where the English prints set it (the print's HP and icon stay): in the Japanese name's ink."""
    tmp = canvas.copy()
    prof = frame.profile(card["type"])
    inks = {"name": ink, "hp": ink}
    with layers.recording() as rec, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if card["family"] == "ex":
            compose.name_bar_text(tmp, card, prof, ex=True, inks=inks)
        else:
            compose.name_bar_text(tmp, card, prof, ex=False, name_right_limit=meframe.NAME_RIGHT_LIMIT, inks=inks)
    _copy_kinds(canvas, tmp, rec, ("name", "logo"), _reach(ink))


def _reach(ink):
    return (ink[1][1] if ink and ink[1] else 0) + 1


def set_moves(canvas, card, ink, body_ink=None):
    """The abilities and attacks in the English layout of the card's family (as modern._moves sets them): names and
    damage in ink, effect text in body_ink (default the same)."""
    fill, edge = ink
    body = None if body_ink is None or _same_ink(ink, body_ink) else body_ink
    if card["family"] == "ex":
        shrink = compose.text_block(canvas, card, fill, edge, min_tracking=compose.EX_MIN_TRACK, body_ink=body)
    else:
        shrink = compose.text_block(canvas, card, fill, edge, layout=mecompose.me_layout,
                                    name_to_body=mecompose.NAME_TO_BODY, fit_tracking=mecompose.BODY_FIT_TRACK,
                                    min_tracking=mecompose.BODY_MIN_TRACK, cost_r=mecompose.COST_R,
                                    cost_dy=mecompose.COST_DY, body_ink=body)
    if shrink is not None and shrink < 1:
        warnings.warn(f"{card['id']}: ability/attack text set at {shrink:.0%} to fit")


def _same_ink(a, b):
    return np.allclose(a[0], b[0], atol=24) and (a[1] is None) == (b[1] is None) and (
        a[1] is None or np.allclose(a[1][0], b[1][0], atol=24))


LABEL_ITEMS = ("weakness", "resistance", "retreat")


def set_labels(canvas, ink):
    """The weakness row's labels as compose.weakness_row sets them (the English prints' place and size)."""
    label = 22.0 * 69 / ts.text_width("weakness", ts.MEDIUM, 22.0)
    items = [dict(text=t, face=ts.MEDIUM, size=label, x=x, base=901) for t, x in zip(LABEL_ITEMS, (41, 229, 457))]
    with layers.kind("row_text"):
        ts.stamp(canvas, ts.coverage(items), *_ink_args(ink))


def _ink_args(ink):
    fill, edge = ink
    return (fill, edge) if edge else (fill, None)


def set_footer(canvas, card, ink, style):
    """The set box (the English one: code and "EN"), the number and the rarity mark, as compose.footer sets them; the
    print's illustrator line and regulation mark stay."""
    tmp = canvas.copy()
    white = bool(ink[0].mean() > 128)
    style = _mark_style(card, style)                # a gold or white mark: the style's entry for it, in that ink
    # the copyright line as full arts print it: heavier than the composers' and darker (COPY_FACE, COPY_INK)
    style.update(copyright_face=COPY_FACE, copyright_ink=COPY_INK)
    with layers.recording() as rec, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compose.footer(tmp, card, white, rarity=card["rarity"], keyline=ink[1] is not None, style=style)
    cover = rec.get("footer", np.zeros((H, W), np.float32))
    keep = np.zeros((H, W), bool)
    x0, y0, x1, y1 = FOOTER_ZONE
    keep[y0:y1, x0:x1] = True
    keep[COPYRIGHT_ZONE[1]:COPYRIGHT_ZONE[3], COPYRIGHT_ZONE[0]:COPYRIGHT_ZONE[2]] = True
    part = np.where(keep, cover, 0)
    where = dilate(part > 0.01, int(np.ceil(_reach(ink))) + 1) & keep
    canvas[where] = tmp[where]
    with layers.kind("footer"):
        layers.record(part)


FLAVOR = dict(right=mecompose.FLAVOR_RIGHT, left=mecompose.FLAVOR_LEFT, size=mecompose.FLAVOR_SIZE,
              pitch=mecompose.FLAVOR_PITCH, centre=mecompose.FLAVOR_CENTRE)


def set_flavor(canvas, card, ink):
    """The flavour text as mecompose.flavor sets it, in the Japanese flavour's ink (with its keyline over art)."""
    text = card.get("flavor") or ""
    if not text:
        return
    size = FLAVOR["size"]
    lines = mecompose.wrap(text, ts.REGULAR, size, FLAVOR["right"] - FLAVOR["left"])
    while len(lines) > 3 and size > 12:
        size -= 0.5
        lines = mecompose.wrap(text, ts.REGULAR, size, FLAVOR["right"] - FLAVOR["left"])
    pitch = FLAVOR["pitch"] * size / FLAVOR["size"]
    first = FLAVOR["centre"] - pitch * (len(lines) - 1) / 2
    with layers.kind("flavor"):
        ts.stamp(canvas, ts.coverage([dict(text=t, face=ts.REGULAR, size=size, x=FLAVOR["right"],
                                           base=first + i * pitch, anchor="r") for i, t in enumerate(lines)]),
                 *_ink_args(ink))


# ---------------------------------------------------------------- the card
def card_dict(card_id):
    """The English card in the shape the composers take (as mecompose.read_card and modern.read_card make it),
    without looking at a scan (tcg.scan of a Japanese card is this module's print)."""
    from . import edit, tcg, trainer
    c = tcg.card(card_id)
    name = c.get("name", "")
    ex = name.endswith(" ex")
    base = name[:-3] if ex else name
    prefix = next((p for p in compose.PREFIXES if base.startswith(p + " ")), "")
    for b in (c.get("abilities") or []) + (c.get("attacks") or []):
        b["effect"] = trainer.printed(b.get("effect"))         # curly quotes too: “Legendary” (me06-026)
        b["name"] = edit.printed(b.get("name"))
    s = tcg.set_info(c["set"]["id"])
    official = (s.get("cardCount") or {}).get("official")
    stage_no = {"Basic": 0, "Stage1": 1, "Stage2": 2}.get(c.get("stage"), 0)
    evolves = edit.printed(c.get("evolveFrom")) if stage_no else ""
    return {
        "id": card_id, "family": "ex" if ex else "regular", "type": (c.get("types") or ["Colorless"])[0],
        "prefix": prefix, "name": edit.printed(base[len(prefix):].strip()), "hp": str(c.get("hp", "")),
        "stage": stage_no, "evolves_from": evolves, "portrait": "", "portrait_of": evolves or None,
        "abilities": c.get("abilities") or [], "attacks": c.get("attacks") or [],
        "weakness": (c.get("weaknesses") or [None])[0], "resistance": (c.get("resistances") or [None])[0],
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "reg_mark": c.get("regulationMark") or "", "set_code": mecompose.set_code(c["set"]["id"], s),
        "number": card_number(c.get("localId", ""), official),
        "year": (s.get("releaseDate") or "")[:4], "rarity": rarity_mark(c.get("rarity")),
        "rarity_name": c.get("rarity") or "",
        "flavor": edit.printed(c.get("description")), "dex_line": mecompose.species_line(c),
    }


def card_number(local, official):
    """The footer's number as Scarlet & Violet and Mega Evolution print it: three digits each side (080/076)."""
    if local.isdigit() and official:
        return f"{int(local):03d}/{int(official):03d}"
    return local


# The English rarity -> (the mark compose.rarity_mark draws, its ink: None for the number's). Measured on Delta Reign
# (me06): Illustration Rare one gold star, Special Illustration Rare two, Ultra Rare two white (all keylined as the
# number is); Hyper Rare three gold (sv: drawn as the Special's pair, a known limit), Mega Hyper Rare its own sparkle
# (drawn as a gold star, a known limit).
GOLD = np.array([252, 184, 26], np.float32)        # the gold stars' fill (me06-104, me06-135, me06-136: 240-255,
#                                                     182-186, 21-33)
MARKS = {"common": ("common", None), "uncommon": ("uncommon", None), "rare": ("rare", None),
         "double rare": ("double", None), "illustration rare": ("rare", GOLD), "ultra rare": ("double", compose.WHITE),
         "special illustration rare": ("double", GOLD), "hyper rare": ("double", GOLD),
         "mega hyper rare": ("rare", GOLD), "shiny rare": ("rare", GOLD), "shiny ultra rare": ("double", GOLD)}


def rarity_mark(rarity):
    """The mark compose.rarity_mark draws for an English rarity name."""
    return MARKS.get((rarity or "").lower(), ("rare", None))[0]


def mark_ink(rarity):
    return MARKS.get((rarity or "").lower(), ("rare", None))[1]


def english_print(card_id):
    """(RGBA float32 733x1024, {kind: coverage} of what was set): the Japanese print in English (cached)."""
    card = card_dict(card_id)
    jp = japanese.printed(card_id)
    key = hashlib.sha256(np.ascontiguousarray(jp, np.float32).tobytes()
                         + repr(sorted((k, str(v)) for k, v in card.items())).encode()).hexdigest()[:12]
    if card["family"] == "ex":                          # japex makes it: its version in the name too
        from . import japex
        key += f"-x{japex.VERSION}"
    out = cache.path("art", f"japrint-v{VERSION}-{card_id}-{key}.png")
    layer_file = out.with_suffix(".npz")
    if out.exists() and layer_file.exists():
        data = np.load(layer_file)
        return load_rgba(out), {k: data[k].astype(np.float32) / 255 for k in data.files}
    with layers.recording() as drawn:
        if frame_of(card, jp) == "regular":
            img = regular(card_id, card, jp)
        elif card["family"] == "ex":                    # a Double Rare ex: its own frame's inks (japex.py)
            from . import japex
            img = japex.ex_print(card_id, card, jp)
        else:
            img = in_place(card_id, card, jp)
    save_rgba(img, out)
    np.savez_compressed(layer_file, **{k: np.clip(v * 255, 0, 255).astype(np.uint8) for k, v in drawn.items()})
    return img, drawn


# A regular frame (Common, Uncommon, Rare; promos): the text panel's side strips (PANEL_SIDES, where no words go) are
# the type's English frame's within FRAME_MATCH levels (the Japanese images are graded a little otherwise: 17-25 on
# M6 and SV9 regular cards; a full art's art: 100 and up).
PANEL_SIDES = ((46, 520, 60, 860), (674, 520, 688, 860))
FRAME_MATCH = 60


def frame_of(card, jp):
    """"regular" when the print is the regular frame of its type (meframe.template: the same in both languages), else
    "full" (a full art, an ex: edited in place)."""
    if card["family"] != "regular" or card["type"] not in meframe.TYPES:
        return "full"
    sides = np.logical_or.reduce([_zone(b) for b in PANEL_SIDES])
    diff = np.abs(jp[..., :3] - meframe.template(card["type"])[..., :3]).max(-1)
    return "regular" if float(np.median(diff[sides])) < FRAME_MATCH else "full"


def _disc(jp):
    """(rgb, alpha): the Japanese print's evolution portrait (stage.disc_sprite, off the print itself)."""
    cx, cy, r = meframe.PORTRAIT_DISC
    x0, y0, size = round(cx - r), round(cy - r), round(2 * r)
    return jp[y0:y0 + size, x0:x0 + size, :3].copy(), stage._disc_alpha(size, r)


# A promo's stamp (McDonald's, Pokemon Card Gym) overhangs the art window's rim: what stands out from the type's
# English frame (STAMP_DIFF levels) within STAMP_REACH px round the window, in shapes that cross its rim (STAMP_RIM px
# either side of its edge; the Pokedex line under the window does not) of STAMP_MIN px or more, comes over with the art.
STAMP_DIFF, STAMP_REACH, STAMP_RIM, STAMP_MIN = 60, 70, 3, 400


def overhang(jp, template):
    """bool HxW: what of the print reaches out of the art window over the frame (a promo's stamp)."""
    x0, y0, x1, y1 = meframe.ART
    window, near, rim = (np.zeros((H, W), bool) for _ in range(3))
    window[y0:y1, x0:x1] = True
    near[max(0, y0 - STAMP_REACH):y1 + STAMP_REACH, max(0, x0 - STAMP_REACH):x1 + STAMP_REACH] = True
    rim[y0 - STAMP_RIM:y1 + STAMP_RIM, x0 - STAMP_RIM:x1 + STAMP_RIM] = True
    rim[y0 + STAMP_RIM:y1 - STAMP_RIM, x0 + STAMP_RIM:x1 - STAMP_RIM] = False
    out = (np.abs(jp[..., :3] - template[..., :3]).max(-1) > STAMP_DIFF) & near & ~window
    n, lab, st, _ = cv2.connectedComponentsWithStats((out | (rim & dilate(out, 2))).astype(np.uint8))
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= STAMP_MIN and (rim & (lab == i)).any()]
    return dilate(fill_holes(np.isin(lab, keep), 400) & ~window, 1) if keep else np.zeros((H, W), bool)


def regular(card_id, card, jp):
    """A regular card set again on its type's English frame, as mecompose.compose_card sets an older card: the
    Japanese print's art window (and a promo's stamp over its rim) and evolution portrait, everything else the English
    print's (the frame's plain silver border too: the Japanese images of holo cards print their foil's rainbow on
    it)."""
    canvas = meframe.template(card["type"]).copy()
    x0, y0, x1, y1 = meframe.ART
    canvas[y0:y1, x0:x1, :3] = jp[y0:y1, x0:x1, :3]
    stamp = overhang(jp, canvas)
    canvas[stamp, :3] = jp[stamp, :3]
    if card["stage"]:
        with layers.kind("stage"):
            stage.draw(canvas, card, stage.REGULAR, own=lambda: _disc(jp))
    prof = frame.profile(card["type"])
    px0, py0, px1, py1 = meframe.PANEL
    white_text = float(np.median(luminance(canvas[py0:py1, px0:px1]))) < 110
    fill = compose.WHITE if white_text else np.array(frame.DARK_INK, np.float32)
    mecompose.name_and_hp(canvas, card, prof)
    mecompose.dex_line(canvas, card)
    shrink = compose.text_block(canvas, card, fill, None, layout=mecompose.me_layout,
                                name_to_body=mecompose.NAME_TO_BODY, fit_tracking=mecompose.BODY_FIT_TRACK,
                                min_tracking=mecompose.BODY_MIN_TRACK,
                                red_edge=mecompose.RED_ON_DARK if white_text else None,
                                cost_r=mecompose.COST_R, cost_dy=mecompose.COST_DY)
    if shrink is not None and shrink < 1:
        warnings.warn(f"{card_id}: ability/attack text set at {shrink:.0%} to fit")
    compose.weakness_row(canvas, card, fill, None, labels=False, icons=mecompose.ROW_ICONS)
    compose.footer(canvas, card, white_text, rarity=card["rarity"], keyline=False, style=_mark_style(card, None))
    with layers.kind("flavor"):
        mecompose.flavor(canvas, card, fill)
    return canvas


def _mark_style(card, style):
    """The footer style with the card's rarity mark in its ink (MARKS: gold, white), else as style has it."""
    style = dict(style or mecompose.FOOTER)
    marked = mark_ink(card.get("rarity_name"))
    if marked is not None:
        style["rarity"] = {**style["rarity"],
                           card["rarity"]: {**style["rarity"].get(card["rarity"], {}), "ink": marked}}
    return style


# The Japanese "Evolves from" line ("<Pokemon>から進化") is dark on the silver strip (stage.STRIP, the strip's own
# shape: stage.strip_shape): its letters (under STRIP_DARK luminance, grown STRIP_GROW px) are taken off as an
# English card's old line is (modern.fill_strip: the strip's own shading, row by row and column by column).
STRIP_DARK, STRIP_GROW = 110, 1


def evolves_again(art, card):
    """art with the Japanese "Evolves from" line taken off its strip and the English one set."""
    from . import modern
    shape = stage.strip_shape(art)
    x0, y0, x1, y1 = stage.STRIP
    letters = np.zeros((H, W), bool)
    letters[y0:y1, x0:x1] = luminance(art[y0:y1, x0:x1, :3]) < STRIP_DARK
    letters = dilate(letters & shape, STRIP_GROW)
    if letters.any():
        art = modern.fill_strip(art, letters)
    with layers.kind("evolves"):
        stage.evolves_line(art, card["evolves_from"], stage.evolves_right(card))
    return art


def in_place(card_id, card, jp):
    """The print with its Japanese words taken off (LaMa) and the English set in their inks."""
    found = words(jp)
    copy = copyright_line(jp)
    mask = np.zeros((H, W), bool)
    for part, (m, _) in found.items():
        mask |= m
    mask = dilate(mask, MASK_GROW)
    art = inpaint.inpaint(jp, mask)
    art = fill_columns(art, copy)
    ink = inks(jp, found)
    with layers.kind("stage"):
        if card["stage"]:
            stage.draw(art, card, ("tab",), printed=True)
        else:
            stage.draw(art, card, ("tab",))
    if card["stage"]:                       # a Stage card's "Evolves from" line: off its strip, set again in English
        art = evolves_again(art, card)
    set_name(art, card, ink["name"])
    set_moves(art, card, ink["moves"], ink["body"])
    set_labels(art, ink["labels"])
    style = mecompose.FOOTER if card["family"] == "regular" else None
    set_footer(art, card, ink["footer"], style)
    set_flavor(art, card, ink["flavor"])
    art[..., 3] = jp[..., 3]
    return art


# ---------------------------------------------------------------- holofoil
# A Japanese print's foil as TCG Live would print its English one (foil.build_modern takes these printings as the
# card's own; an edit then takes its old ink off them and cuts the new in, as on any English print):
# - a full art (Illustration Rare): SunPillar, its plate learnt (plates.py: the Pokemon out of the foil, the rest lit
#   by the art), everything printed on it cut out, as TPCi cuts it (IR_CUT);
# - a regular card: a holo Rare's SvHolo on its art window (learnt the same way, the Pokemon out), and on every one
#   the reverse holo of the Mega Evolution frame (foil.me_reverse_plate: the Gen 8 pattern is set on it, as on every
#   1-prize Pokemon).
# Without the learnt plates (python -m svrestyle plates) the art is foiled all over, lit by its luminance.
IR_CUT = ("name", "hp", "type_icon", "text", "icon", "badge", "ability_name", "row_icon", "row_text", "footer",
          "flavor", "stage", "stage_tab", "stage_text", "logo")
# What an Illustration Rare's plate prints besides (Groudon me06-111's): no foil on the silver border round the art
# (its inner edges: japanese.EDGES) nor on the Stage tab; a gold or white rarity mark lit (foil).
INNER = (28, 28, 703, 995)
KEYED_KINDS, KEY_CUT = ("name", "hp", "text", "row_text", "footer", "flavor"), 3.0   # words in a white keyline: cut
#                                                                                  with it (KEYLINES: 2.0-2.45 px)
SHADERS = {"ir": ("TPCi/Cards3D/HoloFoil/SunPillar", "SunPillar"), "holo": ("TPCi/Cards3D/HoloFoil/SvHolo", "SvHolo"),
           "reverse": ("TPCi/Cards3D/HoloFoil/FlatSilver", "FlatSilver"),
           "ex": ("TPCi/Cards3D/HoloFoil/SvUltra", "SvUltra")}     # a Double Rare ex (japex.plate): foil.EX_ULTRA
PLAIN_GROUND = (90.0, 0.55)     # the fallback plate: a + b * luminance (no learnt plate: the Pokemon foiled too)


def _kept(card):
    """{kind: coverage} of what the English print keeps of the Japanese one (HP, name-bar icon, the weakness row's
    icons and values), where the composers set them: cut out of the plates as the rest."""
    scratch = np.zeros((H, W, 4), np.float32)
    with layers.recording() as rec, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with layers.kind("hp"):
            ts.stamp(scratch, compose.hp_coverage(card["hp"]), compose.WHITE)
        with layers.kind("type_icon"):
            compose.energy(card["type"], *meframe.ICON, scratch, kind="name")
        compose.weakness_row(scratch, card, compose.WHITE, None, labels=False, icons=mecompose.ROW_ICONS)
        compose.footer(scratch, card, False, rarity=card["rarity"], keyline=False, style=mecompose.FOOTER)
    return rec


def merged(*drawn):
    """{kind: coverage}: layer records put together, kind by kind (the most of each pixel)."""
    out = {}
    for d in drawn:
        for k, v in d.items():
            out[k] = np.maximum(out[k], v) if k in out else v.copy()
    return out


def _learnt(front, kind):
    from . import plates
    if plates.available():
        return plates.predict(front, kind)
    warnings.warn("no learnt holofoil plates yet (python -m svrestyle plates): the art is foiled all over, "
                  "its Pokemon too")
    a, b = PLAIN_GROUND
    return np.clip(a + b * luminance(front[..., :3]), 0, 255).astype(np.float32)


def _record(card_id, manifest, kind, img):
    """A printing record (foil.printings' shape) for a plate made here, saved as its 1024x1024 texture."""
    from . import foil
    tex = foil.plate_texture(img)
    key = hashlib.sha256(tex.tobytes()).hexdigest()[:12]
    path = cache.path("assets", f"japrint-plates-v{VERSION}", f"{card_id}-{manifest}-{key}.png")
    if not path.exists():
        from PIL import Image
        Image.fromarray(tex, "L").save(path)
    shader, material = SHADERS[kind]
    return {"bundle": f"{card_id}-{key}", "manifest": manifest, "_s": shader, "_f": material, "_cc": "", "_w": "",
            "_e": "", "_cf": "", "_png": str(path)}


def printings(card_id):
    """{"base": record or None, "reverse": record or None}: the English print's printings, made here (plates()). A
    Japanese card japrint does not print (an older one, a Trainer: restyled) has none: its restyle's foil is the
    target era's."""
    from . import foil, tcg
    twin = japanese.twin_of(card_id)
    if twin:
        return foil.printings(twin)
    if not japanese.is_modern(card_id) or tcg.card(card_id).get("category") != "Pokemon":
        return {"base": None, "reverse": None}
    front, drawn = english_print(card_id)
    made = plates_of(card_id, front, drawn, card_dict(card_id))
    return {key: (_record(card_id, MANIFESTS[key], *made[key]) if made[key] else None) for key in made}


MANIFESTS = {"base": "MaterialManifest", "reverse": "MaterialManifest_ph"}


def plates_of(card_id, front, drawn, card):
    """{"base" | "reverse": (kind, plate HxW 0..255) or None}: the printings of this render of the card (front, what
    was set on it: drawn, the card as it is now: card), as TCG Live prints its English kind: a regular card's
    reverse holo (and a Rare's holo on its art window), a full art's foil."""
    from . import foil, tcg
    rarity = (tcg.card(card_id).get("rarity") or "").lower()
    every = merged(_kept(card), drawn)
    out = {"base": None, "reverse": None}
    if frame_of(card, japanese.printed(card_id)) == "regular":
        if rarity == "rare":
            art = np.zeros((H, W), np.float32)
            x0, y0, x1, y1 = meframe.ART
            art[y0:y1, x0:x1] = _learnt(front, "holo")[y0:y1, x0:x1]
            out["base"] = ("holo", foil.cut(art, every, foil.STAGE_CUT))
        out["reverse"] = ("reverse", foil.me_reverse_plate(card, every, np.full((H, W), 255, np.float32)))
    elif rarity == "illustration rare":
        # a word is cut with its white keyline (the composers' coverage is its fill: the keyline would shine)
        keyed = {k: (grow(v, KEY_CUT) if k in KEYED_KINDS else v) for k, v in every.items()}
        plate = foil.cut(_learnt(front, "ir"), keyed, IR_CUT)
        x0, y0, x1, y1 = INNER
        inner = np.zeros((H, W), np.float32)
        inner[y0:y1, x0:x1] = 1
        plate = plate * cv2.GaussianBlur(inner, (0, 0), 0.7)
        if mark_ink(card.get("rarity_name")) is not None:
            plate = np.maximum(plate, 255 * _mark_cover(card, mecompose.FOOTER))
        out["base"] = ("ir", plate * (front[..., 3] / 255))
    elif rarity == "double rare" and card["family"] == "ex":     # its frame's plate over its art's (japex.plate)
        from . import japex
        out["base"] = ("ex", japex.plate(front, every, card))
    return out


def _mark_cover(card, style):
    """Coverage of the rarity mark where compose.footer sets it (its number's end, the style's gap)."""
    style = {**compose.FOOTER, **(style or {})}
    number = style["number"]
    mark = {**style["rarity"].get("*", {}), **style["rarity"].get(card["rarity"], {})}
    if card["set_code"]:
        num_x = compose._set_box(card["set_code"])[2] + number["gap"]
    else:
        num_x = 71.0 if card["reg_mark"] else 46.0
    right = num_x + ts.text_width(card["number"], ts.HEAVY_ITALIC, number["size"], number["xscale"])
    return compose.rarity_mark(card["rarity"], right + mark["gap"], mark["base"], mark["scale"])


# ---------------------------------------------------------------- what is converted
def refusal(card_id, layout):
    """Why the editor cannot make this Japanese card English (a sentence), or None. A card printed in English with
    the same art is that card (gui.canonical). A Scarlet & Violet or Mega Evolution print is converted when it is a
    regular card, an Illustration (Art) Rare or a Double Rare ex (japex.py); its full-art ex not yet. A Trainer goes
    through the Trainer restyle (its art window on its kind's Gen 9 frame, every word set again);
    so does an older print, through its restyle: as a Mega Evolution card ("me") or a Pokemon V made ex ("ex"); one
    kept as printed (a GX) would stay Japanese. Energy is not converted yet."""
    from . import tcg
    if not japanese.is_japanese(card_id) or japanese.twin_of(card_id):
        return None
    rec = tcg.card(card_id)
    jid = japanese.tcgdex_id(card_id)
    if layout != "modern":
        if layout in ("me", "ex", "trainer"):          # every word set again (a Trainer: on its kind's Gen 9 frame)
            return None
        if layout == "energy":
            return f"{jid}: Japanese Energy cards are not converted yet (no English print of it is known)"
        return (f"{jid}: a Japanese {layout} card is restyled only as a Mega Evolution card, a Pokémon V made ex or a "
                "Scarlet & Violet Trainer; this one would stay Japanese (no English print of it is known)")
    if rec.get("category") != "Pokemon":
        return f"{jid}: Japanese Energy cards are not converted yet (no English print of it is known)"
    name, rarity = rec.get("name", ""), (rec.get("rarity") or "").lower()
    if name.endswith(" ex"):
        from . import japex
        if japex.converts(card_id):                     # a Double Rare ex: japex.py sets it in English
            return None
        return (f"{jid}: a Japanese {rec.get('rarity') or 'special'} Pokémon ex is not converted yet (its Double "
                "Rare print is); no English print of this one is known")
    card = card_dict(card_id)
    if frame_of(card, japanese.printed(card_id)) != "regular" and rarity != "illustration rare":
        return f"{jid}: a Japanese {rec.get('rarity') or 'special'} print is not converted yet (regular and Art Rare are)"
    return None


def build_foil(card_id, card, canvas, drawn, original):
    """foil.build_modern for a converted Japanese card: its plates made from this render (printings of the front as
    edited: the learnt plate follows the art as it is now, a type change too), cut where words and icons are on it
    now: what the English print set, less what the edits took off (modern.taken_off), and what they set. (Taking the
    old ink off plates made for the print, as build_modern does an English print's, leaves flat patches: these plates
    have no other printings to take their foil's grain from.)"""
    from . import foil, modern
    scan, printed_as = modern.print_of(card_id, original, card, record=False)
    _, set_on = english_print(card_id)
    groups = tuple(g for g in modern.changed(printed_as, card) if g not in ("type", "rule"))
    if groups:
        mask, row = modern.taken_off(card_id, printed_as, groups, card, scan)
        off = dilate(mask | row, 2)
        set_on = {k: np.where(off, 0, v) for k, v in set_on.items()}
    made = plates_of(card_id, canvas, merged(set_on, drawn), dict(card_dict(card_id), **card))
    alpha = canvas[..., 3]
    out = {"front": foil.front_texture(canvas), "base": None, "reverse": None}
    for key, plate in made.items():
        if plate is None:
            continue
        kind, img = plate
        shader, material = SHADERS[kind]
        spec = (foil.legacy_shader(shader), foil.material_name(material), None)
        if kind == "reverse":                       # every 1-prize Pokemon: the Gen 8 reverse holo
            img, spec = foil.gen8_plate(card["type"], img), foil.ME_REVERSE
        out[key] = (spec, foil.plate_texture(img * (alpha / 255)), {})
    return out


def full_art(card_id):
    """Whether a Japanese card's English print is a full art made here (an Art Rare, in_place): its frame carries no
    type colour, so a type change is its name-bar icon alone (irex.retyped), as on an English Illustration Rare."""
    if not japanese.is_japanese(card_id) or not japanese.is_modern(card_id):
        return False
    try:
        if japanese.twin_of(card_id):
            return False
        card = card_dict(card_id)
    except (ValueError, KeyError, cache.DownloadError):
        return False
    return card["family"] == "regular" and frame_of(card, japanese.printed(card_id)) != "regular"
