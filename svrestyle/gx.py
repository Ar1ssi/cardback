"""Strip a Sun & Moon Pokemon-GX card down to its art, for the Scarlet & Violet ex layout (compose.py): the GX frame,
name, HP, Stage pieces, abilities and attacks, the GX attack's banner, weakness bar, rule box and footer are masked
and rebuilt by LaMa. The art, and an Ultra Beast's banner on it, are kept.

Every GX card prints the same frame (measured on the 172 regular GX and TAG TEAM prints of sm1-sm12, Shining
Legends, Dragon Majesty and Hidden Fates: the per-pixel spread across them): a silver border round art at x 28-703,
y 28-877, the weakness bar from y 878, and below it a band of the card's type with the rule box and footer. The GX
attack's banner sits at a fixed height (y 722 on a GX, 693 on a TAG TEAM, whose GX text runs longer), found by
matching the banner shown by those prints. The text above it is not fixed: its dark letters with a white keyline (the
GX attack's text: blue, an Ultra Beast's: red) are found row by row as swsh.py finds a V's white letters on a dark one,
the cost icons by circle detection on their slots.

Card data: TCGdex names a GX "Tapu Lele GX" or "Guzzlord-GX" and gives most of them no stage (stage_of).
"""
import functools
import re
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import inpaint, swsh, tcg
from .imaging import dilate, drop_small, fill_holes, hsv, luminance

W, H = 733, 1024
ART_VERSION = 9                   # cleaned art is cached under this: bump when what is masked changes
SUFFIX = re.compile(r"[ -]GX$")
TAG_SUFFIX = "TAG TEAM-GX"
CLASSIC_SETS = tcg.CLASSIC_SETS   # Classic Collection reprints: the card in its first frame

ART = (29, 28, 704, 878)          # x0, y0, x1, y1 of the art the GX frame shows (x 28: its silver border's last,
#                                   half-lit column, a bright line down the art's left edge on a new frame)
TOP_MASKED = 100                  # BASIC / STAGE tab, name and GX logo, HP, type icon
SHIFT_DOWN = swsh.SHIFT_DOWN      # on the SV ex frame the art moves down as a V's does: its under-bar reaches y 117
BOTTOM_MASKED = 872               # weakness bar, the type band with rule box and footer, bottom border
STAGE_PIECES = [(18, 68, 124, 172), (108, 88, 442, 128)]   # evolution portrait octagon, "Evolves from" strip
# TAG TEAM: the frame's yellow corner pieces where they reach the art. Its TAG TEAM banner under the tab stays, as an
# Ultra Beast's banner does: it tells the card is a TAG TEAM (cards name them) and sits under the ex name bar. LaMa
# does not see it (it would carry its yellow down the masked corner piece below it): the box is rebuilt with the rest
# and then set back as printed.
TAG_PIECES = [(0, 0, 44, 88), (0, 144, 44, 266), (684, 810, W, H)]   # left: yellow to x 37, shade to 41, to y 250
TAG_BANNER = (0, 88, 312, 144)
BANNER_RIM, BANNER_LEFT = 2, 14   # px round its yellow that are its outline; x left of which is the frame's piece
# Where each frame sets the banner (its top at y 101 on the print): the Scarlet & Violet ex frame's art is moved down
# SHIFT_DOWN with it; the Mega ex frame's under-bar runs to y 115-118, so the banner goes MEGA_BANNER_DY lower, its top
# tucked under the bar as on the print.
MEGA_BANNER_DY = 12
TEXT_ZONE = (30, 360, 704, 878)   # x0, y0, x1, y1 the abilities and attacks can occupy
# The blocks above the GX banner end at its top and stack upward, so the text starts at the first block: its cost
# icons (an attack: a circle on the first cost slot) or its red Ability badge. Each is looked for and only the lowest
# as many as the card has are taken (art above the text can hold a stray circle). Text is looked for from ZONE_MARGIN
# above the first one. A block that shows neither (an attack with no cost) is allowed for by BLOCK_EST px a block and
# LINE_EST a line of its text (the prints' spacing, rounded up), counted from the lowest anchor found or the banner.
ZONE_MARGIN = 14
SLOT0 = (45, 100)                 # x range the first cost slot's circle centre is looked for in
ANCHOR_R = (16, 22)
ICON_HALF = 20                    # px from a cost icon's centre to the top of its row's ink
BADGE_RED, BADGE_LETTERS, BADGE_COLS, BADGE_H = 0.6, 0.35, (70, 200), (16, 36)   # its white lettering: 0.45-0.6 red
BLOCK_EST, LINE_EST, BADGE_TO_ICON = 72, 26, 4

# The GX attack's banner: rows y .. y + BANNER_H across the card; its place is looked for from BANNER_SEARCH[0] to [1]
# (the top of its silver outline) and taken when the banner shown by the prints matches within BANNER_MATCH (RMS
# luminance over the pixels every print shows alike); else the usual place for the card's kind, with a warning.
BANNER_AT = {"gx": 722, "tag": 693}
BANNER_H, BANNER_PAD = 57, 3
BANNER_SEARCH, BANNER_MATCH = (440, 800), 75.0
BANNER_X = (30, 726)

# Text rows: ink pixels (dark letters; the GX text's blue, an Ultra Beast's red, both darker than L 130) touching a
# white keyline. A row is text if enough of them line up across it.
KEYLINE_L, KEYLINE_S, INK_L = 200, 0.22, 130
ROW_MIN = 10
BAND_MIN_H, BAND_MIN_PX = 7, 120
COL_GAP = 40
RUN_MIN_DENSITY = 2.0
GLYPH_GROW = 4
# The letters alone (strokes): a stroke's ink within STROKE_REACH px of its keyline, closed counters up to COUNTER_PX,
# grown STROKE_GROW px for the anti-aliasing. The Ability badge: its pill, x BADGE_PILL, BADGE_RIM px round its red.
STROKE_REACH, COUNTER_PX, STROKE_GROW = 3, 40, 1
BADGE_PILL, BADGE_RIM = (52, 214), 5
ICON_GROW = 4                     # px round a cost icon's circle: its dark rim
ICON_X0, ICON_PITCH, ICON_SLOTS, ICON_TOL = 70.8, 40.75, 5, 6     # GX cost icons sit on fixed slots
ICON_R = (14, 25)


@dataclass
class Found:
    bands: list = field(default_factory=list)      # swsh.TextBand
    badges: list = field(default_factory=list)
    icons: list = field(default_factory=list)
    banner: int = None                              # top row of the GX banner
    banner_match: float = None


# ---------------------------------------------------------------- card data
def is_gx(card):
    """Whether a TCGdex card record is a Pokemon-GX (TAG TEAM too)."""
    return card.get("category") == "Pokemon" and bool(SUFFIX.search(card.get("name") or ""))


def is_tag_team(card):
    return (card.get("suffix") or "") == TAG_SUFFIX or " & " in (card.get("name") or "")


def base_name(name):
    """'Tapu Lele GX' / 'Guzzlord-GX' -> 'Tapu Lele' / 'Guzzlord'."""
    return SUFFIX.sub("", name or "").strip()


@functools.lru_cache(maxsize=256)
def _stage_named(name):
    """The TCG stage of the Pokemon called name, from its cards on TCGdex: 'Basic', 'Stage1', 'Stage2' or None."""
    stages = {}
    for hit in tcg.search("name", name)[:8]:
        try:
            c = tcg.card(hit["id"])
        except Exception:                        # noqa: BLE001 - a record that will not load is skipped
            continue
        stage = c.get("stage")
        if c.get("category") == "Trainer":
            stage = "Basic"                      # a fossil Item (Unidentified Fossil) is played as a Basic Pokemon
        elif stage not in ("Basic", "Stage1", "Stage2") and c.get("evolveFrom"):
            stage = "evolves"                    # a GX record (no stage): it evolves, at least Stage 1
        if stage:
            stages[stage] = stages.get(stage, 0) + 1
    if not stages:
        return None
    return max(stages, key=stages.get)


def stage_of(card):
    """0, 1 or 2: the card's stage. TCGdex gives most GX cards none, only what they evolve from: a GX is Stage 1 when
    that Pokemon is a Basic, Stage 2 when it evolves itself (looked up on its own cards)."""
    stage = card.get("stage")
    if stage in ("Basic", "Stage1", "Stage2"):
        return {"Basic": 0, "Stage1": 1, "Stage2": 2}[stage]
    pre = (card.get("evolveFrom") or "").strip()
    if not pre:
        return 0
    try:
        below = _stage_named(pre)
    except Exception as e:                       # noqa: BLE001 - TCGdex unreachable: say so, guess Stage 1
        warnings.warn(f"{card.get('id')}: could not look up {pre!r} on TCGdex ({e}): set as Stage 1")
        return 1
    if below is None:
        warnings.warn(f"{card.get('id')}: no TCGdex Pokemon named {pre!r}: set as Stage 1")
        return 1
    return 1 if below == "Basic" else 2


GX_REMINDER = re.compile(r"\s*\(You can.t use more than 1 GX attack in a game\.\)")


def is_gx_attack(attack):
    """A GX attack: its name ends in GX (TCGdex: "Tapu Cure GX", "Tapu Cure-GX")."""
    return bool(SUFFIX.search(attack.get("name") or ""))


# ---------------------------------------------------------------- the frame
def frame_mask(stage=False, tag=False):
    """What the GX frame covers, whatever the card prints in it."""
    m = np.ones((H, W), bool)
    x0, y0, x1, y1 = ART
    m[y0:y1, x0:x1] = False
    m[:TOP_MASKED] = True
    m[BOTTOM_MASKED:] = True
    for bx0, by0, bx1, by1 in (STAGE_PIECES if stage else []) + (TAG_PIECES if tag else []):
        m[by0:by1, bx0:bx1] = True
    return m


@functools.lru_cache(maxsize=1)
def _banner_template():
    """The GX banner as the prints show it: (luminance, weight) over its rows and BANNER_X, its silver outline's top
    at row BANNER_PAD + 3. Built from the GX prints named in BANNER_SOURCES (their per-pixel median; weight 1 where
    they agree within BANNER_AGREE levels, 0 where text and icons differ)."""
    from . import cache
    from .imaging import load_rgba, save_rgba
    out = cache.path("assets", f"gx-banner-v{BANNER_VERSION}.png")
    if out.exists():
        img = load_rgba(out)
        return img[..., 0], img[..., 3] / 255
    rows = slice(BANNER_AT["gx"] - BANNER_PAD - 3, BANNER_AT["gx"] + BANNER_H + BANNER_PAD)
    stack = []
    for cid in BANNER_SOURCES:
        try:
            stack.append(luminance(tcg.scan(cid))[rows, BANNER_X[0]:BANNER_X[1]])
        except Exception:                        # noqa: BLE001 - a missing scan is skipped
            continue
    if len(stack) < 5:
        raise SystemExit("too few GX prints for the GX banner template: check the network or the TCG Live extract")
    st = np.stack(stack)
    med = np.median(st, 0)
    agree = (np.median(np.abs(st - med), 0) < BANNER_AGREE).astype(np.float32)
    save_rgba(np.dstack([med, med, med, agree * 255]), out)
    return med.astype(np.float32), agree


BANNER_VERSION = 1
BANNER_AGREE = 12.0
# Regular GX prints the banner template is built from (sm1-sm12; several types, so its colours average out)
BANNER_SOURCES = ("sm1-100", "sm1-42", "sm10-12", "sm11-106", "sm11-47", "sm115-31", "sm2-100", "sm2-22", "sm2-74",
                  "sm3-20", "sm3-80", "sm3.5-29", "sm4-57", "sm6-20", "sm6-90", "sm7-31", "sm7-90", "sm7.5-48",
                  "sm8-60", "sm9-82")


def find_banner(rgb, kind="gx"):
    """-> (top row of the GX banner's outline, RMS difference from the template). The usual place for the kind when
    nothing matches (with a warning)."""
    tmpl, wt = _banner_template()
    L = luminance(rgb)[:, BANNER_X[0]:BANNER_X[1]]
    h = tmpl.shape[0]
    best = None
    for top in range(BANNER_SEARCH[0], BANNER_SEARCH[1] + 1):
        y = top - BANNER_PAD - 3
        win = L[y:y + h]
        if win.shape != tmpl.shape:
            break
        d = float(np.sqrt((((win - tmpl) ** 2) * wt).sum() / wt.sum()))
        if best is None or d < best[0]:
            best = (d, top)
    if best is None or best[0] > BANNER_MATCH:
        warnings.warn(f"GX attack banner not found (best match {best[0] if best else 'none'}): masked where "
                      f"{'TAG TEAM' if kind == 'tag' else 'GX'} cards print it")
        return BANNER_AT[kind], best[0] if best else None
    return best[1], best[0]


# ---------------------------------------------------------------- text
def find_text(rgb, banner=None, top=None):
    """-> (bands, badge boxes, glyph mask): rows of dark (or blue, red) letters with a white keyline in TEXT_ZONE
    from row top down, the GX banner's rows left out (it is masked whole)."""
    L = luminance(rgb)
    hue, sat, val = hsv(rgb)
    white = (L > KEYLINE_L) & (sat < KEYLINE_S)
    ink = L < INK_L
    keyed = ink & dilate(white, 2)
    x0, y0, x1, y1 = TEXT_ZONE
    y0 = max(y0, top or 0)
    zone = np.zeros_like(keyed)
    zone[y0:y1, x0:x1] = True
    if banner is not None:
        zone[banner - BANNER_PAD:banner + BANNER_H + BANNER_PAD] = False
    keyed &= zone
    rows = keyed.sum(1) >= ROW_MIN
    bands = []
    y = y0
    while y < y1:
        if not rows[y]:
            y += 1
            continue
        start = y
        while y < y1 and (rows[y] or rows[y:y + 4].any()):
            y += 1
        if y - start >= BAND_MIN_H and keyed[start:y].sum() >= BAND_MIN_PX:
            bands.append(swsh.TextBand(start, y))
    red_all = ((hue < 15) | (hue > 340)) & (sat > 0.55) & (val > 0.4)
    badges = swsh.find_badges(red_all)
    glyphs = np.zeros_like(keyed)
    for b in bands:
        cols = np.nonzero(keyed[b.y0:b.y1].any(0))[0]
        if not len(cols):
            continue
        start = prev = cols[0]
        for c in list(cols[1:]) + [None]:
            if c is None or c - prev > COL_GAP:
                if keyed[b.y0:b.y1, start:prev + 1].sum() / (prev + 1 - start) >= RUN_MIN_DENSITY:
                    b.runs.append((int(start), int(prev) + 1))
                if c is not None:
                    start = c
            if c is not None:
                prev = c
        pad = 3
        for rx0, rx1 in b.runs:
            ys, xs = slice(b.y0 - pad, b.y1 + pad), slice(rx0 - pad, rx1 + pad)
            glyphs[ys, xs] |= strokes(white[ys, xs], ink[ys, xs])
    pills = badge_pills(hue, sat, val, y0, y1)
    return bands, badges, dilate(glyphs, STROKE_GROW) | pills


def strokes(white, ink):
    """The letters in a text run and nothing between them: ink within STROKE_REACH px of the white keyline (a stroke
    is at most twice that thick: the attack names' bold), the keyline within as much of the ink, and what they close
    (a letter's counter) up to COUNTER_PX. The art between the letters and the lines stays for LaMa to go on from:
    a run's whole box, filled, came out blurred."""
    near_white, near_ink = dilate(white, STROKE_REACH), dilate(ink, STROKE_REACH)
    letters = (ink & near_white) | (white & near_ink)
    return fill_holes(letters, COUNTER_PX)


def badge_pills(hue, sat, val, y0, y1):
    """The red Ability badges, each the rounded pill it prints (BADGE_PILL across, its red rows and BADGE_RIM round):
    rows where the badge's columns run red (its white lettering lowers the share: the run goes on over it)."""
    from . import typeset as ts
    share = (((hue < 15) | (hue > 340)) & (sat > 0.55) & (val > 0.4))[:, BADGE_COLS[0]:BADGE_COLS[1]].mean(1)
    out = np.zeros(share.shape + (W,), bool)
    y = y0
    while y < y1:
        if share[y] > BADGE_RED:
            start = y
            while y < y1 and share[y] > BADGE_LETTERS:
                y += 1
            if BADGE_H[0] <= y - start <= BADGE_H[1]:
                x0, x1 = BADGE_PILL
                out |= ts.rounded_box(x0, start - BADGE_RIM, x1, y + BADGE_RIM, (y - start) / 2 + BADGE_RIM) > 0.02
        y += 1
    return out


def find_icons(rgb, bands):
    """Energy cost icons left of the attack names: circles on the cost slots near a text band's rows."""
    gray = cv2.GaussianBlur(cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), (5, 5), 1)
    x0, x1 = 35, 270
    y0, y1 = TEXT_ZONE[1], TEXT_ZONE[3]
    found = cv2.HoughCircles(gray[y0:y1, x0:x1], cv2.HOUGH_GRADIENT, dp=1, minDist=30,
                             param1=80, param2=18, minRadius=ICON_R[0], maxRadius=ICON_R[1])
    icons = []
    for cx, cy, r in ([] if found is None else found[0]):
        cx, cy = cx + x0, cy + y0
        slot = round((cx - ICON_X0) / ICON_PITCH)
        on_slot = 0 <= slot < ICON_SLOTS and abs(cx - (ICON_X0 + slot * ICON_PITCH)) <= ICON_TOL
        if on_slot and any(b.y0 - 14 <= cy <= b.y1 + 14 for b in bands):
            icons.append((float(cx), float(cy), float(r)))
    return icons


def _lines(text):
    """About how many lines a block's effect text runs to on a GX card (its text: Gill Sans, ~23 px, 622 px wide)."""
    return -(-len(text or "") // 58) if text else 0


def anchors(rgb, card, banner):
    """-> top row of the text above the GX banner: ZONE_MARGIN above its first block, found by the blocks' anchors
    (cost icons on the first slot, Ability badges), the lowest as many as the card has; blocks with no anchor found
    allowed for by estimate."""
    blocks = [("ability", a) for a in card.get("abilities") or []]
    blocks += [("attack", a) for a in card.get("attacks") or [] if not is_gx_attack(a)]
    if not blocks:
        return banner
    lo, hi = TEXT_ZONE[1], banner - 10
    gray = cv2.GaussianBlur(cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), (5, 5), 1)
    found = cv2.HoughCircles(gray[lo:hi, SLOT0[0]:SLOT0[1]], cv2.HOUGH_GRADIENT, dp=1, minDist=30,
                             param1=80, param2=16, minRadius=ANCHOR_R[0], maxRadius=ANCHOR_R[1])
    icons = sorted((float(cy) + lo for cx, cy, r in ([] if found is None else found[0])
                    if abs(cx + SLOT0[0] - ICON_X0) < 5), reverse=True)
    hue, sat, val = hsv(rgb)
    share = (((hue < 15) | (hue > 340)) & (sat > 0.55) & (val > 0.4))[:, BADGE_COLS[0]:BADGE_COLS[1]].mean(1)
    badges, y = [], lo
    while y < hi:
        if share[y] > BADGE_RED:
            start = y
            while y < hi and share[y] > BADGE_LETTERS:
                y += 1
            if BADGE_H[0] <= y - start <= BADGE_H[1]:
                badges.append(start)
        y += 1
    n_icons = sum(1 for k, b in blocks if k == "attack" and b.get("cost"))
    n_badges = sum(1 for k, _ in blocks if k == "ability")
    tops = [cy - ICON_HALF for cy in icons[:n_icons]] + [b - BADGE_TO_ICON for b in sorted(badges)[::-1][:n_badges]]
    # the anchors found are the lowest blocks' that show one: every block above the highest of them (one whose
    # anchor was not seen, an attack with no cost) is allowed for, with its text, by estimate
    anchored = [i for i, (k, b) in enumerate(blocks) if k == "ability" or b.get("cost")]
    seen = len(tops)
    first = anchored[len(anchored) - seen] if seen else len(blocks)
    top = min(tops) if tops else banner
    top -= sum(BLOCK_EST + LINE_EST * _lines(b.get("effect")) for _, b in blocks[:first])
    return max(lo, int(top) - ZONE_MARGIN)


def text_mask(rgba, card):
    """Everything to rebuild on a GX card (card: its TCGdex record): the frame, the GX banner, text glyphs, cost
    icons. -> (mask, report)."""
    rgb = rgba[..., :3]
    stage, tag = bool(card.get("evolveFrom")), is_tag_team(card)
    banner, match = find_banner(rgb, "tag" if tag else "gx")
    top = anchors(rgb, card, banner)
    bands, badges, glyphs = find_text(rgb, banner, top)
    icons = find_icons(rgb, bands)
    mask = frame_mask(stage, tag) | glyphs
    mask[banner - BANNER_PAD:banner + BANNER_H + BANNER_PAD] = True
    yy, xx = np.mgrid[0:H, 0:W]
    for cx, cy, r in icons:
        mask |= np.hypot(xx - cx, yy - cy) <= r + ICON_GROW      # icon and its rim
    report = {"bands": [(b.y0, b.y1, b.runs) for b in bands], "badges": badges,
              "icons": [tuple(round(v, 1) for v in i) for i in icons], "text_top": top,
              "banner": banner, "banner_match": None if match is None else round(match, 1)}
    return mask, report


def clean(rgba, card):
    """GX scan (733x1024 RGBA float) and its TCGdex record -> (the art where it is printed, everything but the art
    rebuilt; the mask used; a report of what was found). shifted() moves it under the Scarlet & Violet ex frame. A TAG
    TEAM's banner is taken off with the rest: each frame sets it again where its name bar leaves room (put_banner)."""
    mask, report = text_mask(rgba, card)
    if is_tag_team(card):
        mask = mask | dilate(banner_alpha(rgba) > 0.02, 2)
    return inpaint.inpaint(rgba, mask), mask, report


def banner_alpha(rgba):
    """HxW 0..1: a TAG TEAM's banner on its scan (TAG_BANNER box): its yellow, the letters and outline it holds and
    BANNER_RIM px round it (its dark outline and silver rim), the edge softened."""
    x0, y0, x1, y1 = TAG_BANNER
    hue, sat, val = hsv(rgba[y0:y1, x0:x1, :3])
    yellow = (hue > 40) & (hue < 70) & (sat > 0.5) & (val > 0.6)
    yellow = drop_small(yellow, 2000)
    shape = fill_holes(cv2.morphologyEx(yellow.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0)
    shape = dilate(shape, BANNER_RIM)
    out = np.zeros(rgba.shape[:2], np.float32)
    out[y0:y1, x0:x1] = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 0.6)
    out[:, :BANNER_LEFT] = 0                    # left of it: the frame's own yellow piece, not the banner
    return out


def put_banner(canvas, scan, dy):
    """A TAG TEAM's banner, as its scan prints it, set dy px lower on canvas (RGBA float, the art before the frame)."""
    a = banner_alpha(scan)
    rows = slice(max(0, dy), min(H, H + dy))
    src = slice(max(0, -dy), min(H, H - dy))
    a_moved, rgb_moved = np.zeros_like(a), np.zeros_like(canvas[..., :3])
    a_moved[rows], rgb_moved[rows] = a[src], scan[src, :, :3]
    canvas[..., :3] = canvas[..., :3] * (1 - a_moved[..., None]) + rgb_moved * a_moved[..., None]
    return canvas


def shifted(art):
    """clean()'s art moved down SHIFT_DOWN px, as the Scarlet & Violet ex frame takes it (its under-bar reaches y 117;
    the rows on top are the frame's)."""
    d = SHIFT_DOWN
    out = np.empty_like(art)
    out[d:], out[:d] = art[:-d], art[0]
    return out


# ---------------------------------------------------------------- border only
# The "border" style: the GX print kept as printed, only its border made the Mega Evolution card's (meframe.template's
# plain silver: the same on every type). The new border runs to the art's edge (x 28 / 704, y 28 / 996) with the
# Mega Evolution panel's rounded inner corners (radius BORDER_R); the GX frame's chamfered inner corners (a 45-degree
# silver rim, dark line beyond, x + y up to 26 px from the corner on the 172 regular prints) take the border's silver
# from the same row. The STAGE / BASIC tab's left end, which the GX prints over its border, stays.
BORDER_INNER, BORDER_R, BORDER_CHAMFER = (28, 28, 704, 996), 9, 28
TAB_KEEP = (20, 43, 28, 80)


def reborder(scan, type_name):
    """The GX scan (RGBA float) with the Mega Evolution border: no LaMa, nothing else changed."""
    from . import meframe
    from . import typeset as ts
    template = meframe.template(type_name)
    x0, y0, x1, y1 = BORDER_INNER
    border = 1 - ts.rounded_box(x0, y0, x1, y1, BORDER_R)
    yy, xx = np.mgrid[:H, :W]
    c = BORDER_CHAMFER
    dx, dy = np.minimum(xx - x0, x1 - 1 - xx), np.minimum(yy - y0, y1 - 1 - yy)
    chamfer = np.clip(c + 0.5 - (dx + dy), 0, 1) * (dx >= 0) * (dy >= 0)
    silver = template[..., :3].copy()
    left = xx < W // 2                      # a chamfer's silver: the border's, from the same row
    silver[left] = np.broadcast_to(template[:, x0 // 2, None, :3], (H, W, 3))[left]
    silver[~left] = np.broadcast_to(template[:, (x1 + W) // 2, None, :3], (H, W, 3))[~left]
    out = scan.copy()
    a = np.maximum(border, chamfer)[..., None]
    src = np.where(chamfer[..., None] > border[..., None], silver, template[..., :3])
    kx0, ky0, kx1, ky1 = TAB_KEEP
    a[ky0:ky1, kx0:kx1] = 0
    out[..., :3] = scan[..., :3] * (1 - a) + src * a
    out[..., 3] = template[..., 3]
    return out
