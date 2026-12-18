"""A Z-Crystal's GX attack (sm11-195 Flyinium Z, sm11-203 Normalium Z, sm12-190 Dragonium Z) set as a GX attack on
the Scarlet & Violet Trainer it is restyled as, in the Sun & Moon GX banner the print sets it in.

Two switches on the card (trainer.read_card, the editor's checkboxes):
- "gx" (default on): the attack is a GX attack. Its name says GX (the banner's white GX logo), its text ends with the
  one-a-game reminder (the blue GX logo), and the card's text lends "the GX attack on this card", as printed. Off: a
  plain attack, set as the Technical Machines set theirs (trainer.blocks_body), the card lending "the attack on this
  card".
- "ace_spec" (default off): the card is set on the Scarlet & Violet ACE SPEC Pokemon Tool frame (ace.convert_card),
  one to a deck, instead of the Gen 9 Pokemon Tool frame. Either frame takes either kind of attack.

The banner is the Z-Crystals' own (BANNER_TOP: all three print it on the same rows), lifted from their scans (banner):
per pixel the median of the prints that show it bare there (their white words, figures, logo and icons left out),
where none does the Pokemon-GX prints' banner (gxedit.banner_template: the same banner, its shading matching the
Z-Crystals' within a few levels); its alpha is how far each pixel lies off the panel round it, inside the dark core's
hull grown by the rim. What goes in it is set as gxedit sets a GX attack in a Pokemon-GX's banner (icons without
their white ring, the name leant, the banner's GX logo, the damage white; the text under it at GX_SIZE with the
reminder smaller), on the Trainer frame in blue, on the ACE SPEC frame in white as the rest of its text. On the ACE
SPEC frame the banner is fitted between its two side banners (fit): its ends kept, its middle (smooth shading) squeezed.

The card's effect text is laid as the Technical Machines' (trainer.lay_paragraphs from TM_FIRST_BASE); the banner's
top BANNER_GAP under its last baseline (the prints: 19 px, Sun & Moon's smaller text); everything shrinks together
until the GX attack's text ends above the panel's foot.
"""
import re

import cv2
import numpy as np

from . import cache, compose, frame, gxedit, layers, tcg, trainer
from . import typeset as ts
from .imaging import dilate, fill_holes, hsv, luminance, put_sprite

W, H = 733, 1024
ASSET_VERSION = "5"                       # the lifted banner: bump when how it is lifted changes
SOURCES = ("sm11-195", "sm11-203", "sm12-190")
BANNER_TOP = 739                          # the banner outline's top row on the three prints (gx.find_banner: 739)
PAD = 3                                   # rows lifted above it (gxedit.banner_template's 63 rows: top - 3 .. top + 60)
ROWS = 63
CORE_L = 110                              # the banner's core: luminance under this, or its cyan (CORE_SAT, CORE_HUE)
CORE_SAT, CORE_HUE = 0.45, (170, 230)
CORE_OPEN = 9                             # px: notches and bumps narrower than this come off its outline
# Its rim, by px out from the core: a grey edge, the silver line, the grey outline (prints, top / bottom / slanted end:
# 155-172, 199-240, 114-170); opaque to RIM_OUT px. Under it a soft shadow (the bottom rows: 188, 226 over the panel's
# 247) cast SHADOW_SHIFT px down and right: (px out from the moved core, alpha of black).
RIM_L = ((0.0, 160.0), (1.0, 160.0), (1.5, 232.0), (2.4, 232.0), (2.9, 145.0), (4.0, 140.0))
RIM_OUT = 3.6
SHADOW_SHIFT = (1, 2)
SHADOW = ((0.0, 0.45), (3.0, 0.42), (4.5, 0.22), (5.5, 0.08), (6.5, 0.0))
RIM_SS = 4
# where the banner's pieces lie in the sprite's columns: its rounded left end (to LEFT_END), its slanted right end
# (from RIGHT_END to the tip, TIP: the outline's last column on its top row); the middle between is plain shading
LEFT_END, RIGHT_END, TIP = 64, 600, 724
CENTRE_MAX = 40                           # px the stack moves down at most to sit in the middle of the panel
BANNER_GAP = 24                           # px from the effect's last baseline to the banner's top (outline)
GX_FIRST = gxedit.GX_FIRST                # px under the banner's top, the GX text's first baseline (full size)
GX_SIZE = gxedit.GX_SIZE
NAME_DMG_GAP = 14                         # px the GX logo keeps clear of the damage
NAME_MIN_XSCALE = 0.8                     # a long name narrower down to this, then smaller (the ACE SPEC banner)
# The two frames: the banner's left end and tip, the text's column and ink, the GX text's last baseline's limit.
FRAMES = {
    "tool": dict(left=None, tip=None, x=gxedit.BODY_X, width=trainer.BODY_FULL_W - (gxedit.BODY_X - trainer.BODY_X),
                 bottom=trainer.PANEL_BOTTOM - 4, ink=gxedit.BLUE, logo=gxedit.BLUE),
    "ace": dict(left=82, tip=664, x=88, width=558, bottom=874, ink=compose.WHITE, logo=compose.WHITE),
}
GIVEN = (r"\bthe attack on this card\b", "the GX attack on this card")
REMINDER = "(You can’t use more than 1 GX attack in a game.)"


# ---------------------------------------------------------------- card data
def carries(card):
    """Whether a Trainer card dict is a Z-Crystal (its GX switch)."""
    return "gx" in card


def worded(card):
    """The card as it reads with its switches: a GX attack's name ending in GX and its text in the reminder, the
    card lending the GX attack (or, off, the attack). Other cards as they are."""
    if not carries(card):
        return card
    out = dict(card)
    effect = card.get("effect") or ""
    if card["gx"]:
        effect = re.sub(GIVEN[0], GIVEN[1], effect)
        out["attacks"] = [dict(a, name=f"{gx_free(a.get('name'))} GX", effect=" ".join(
            p for p in (re.sub(trainer.GX_ONCE, "", a.get("effect") or "", flags=re.IGNORECASE).strip(), REMINDER)
            if p)) for a in card.get("attacks") or []]
    else:
        effect = re.sub(trainer.GX_GIVEN[0], trainer.GX_GIVEN[1], effect)
    out["effect"] = effect
    return out


def gx_free(name):
    return re.sub(r"\s*\bGX$", "", (name or "").strip())


# ---------------------------------------------------------------- the banner
def _asset():
    return cache.path("assets", f"zgx-v{ASSET_VERSION}", "banner.npz")


def banner():
    """(RGB float32 ROWS x W, alpha float32 ROWS x W): the Z-Crystals' GX banner, bare, rows from BANNER_TOP - PAD."""
    path = _asset()
    if not path.exists():
        np.savez_compressed(path, **dict(zip(("rgb", "alpha"), _lift())))
    with np.load(path) as d:
        return d["rgb"].astype(np.float32), d["alpha"].astype(np.float32)


def _lift():
    y0 = BANNER_TOP - PAD
    stack, valid = [], []
    for card_id in SOURCES:
        rgb = tcg.scan(card_id)[..., :3].astype(np.float32)
        rows = rgb[y0:y0 + ROWS]
        _, sat, _ = hsv(rows)
        content = (luminance(rows) > 150) & (sat < 0.3)        # white words, figures, logo
        content[:PAD + 7] = content[-(PAD + 7):] = False       # the rims are the banner
        content[:, :LEFT_END - 20] = content[:, RIGHT_END + 90:] = False
        content = dilate(content, 4)
        yy, xx = np.mgrid[0:ROWS, 0:W]
        cost = _cost_of(card_id)
        for i in range(cost):
            cx = gxedit.COST_X0 + gxedit.COST_PITCH * i
            content |= (np.hypot(xx - cx, yy - PAD - gxedit.BANNER_ICON_DY) < gxedit.BANNER_R + 3)
        stack.append(rows)
        valid.append(~content)
    stack, valid = np.stack(stack), np.stack(valid)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(valid[..., None], stack, np.nan), 0)
    none = ~valid.any(0)
    med[none] = gxedit.banner_template()["gx"][none]
    return _rimmed(med)


def _rimmed(med):
    """(RGB, alpha) of the banner: its dark core as lifted, round it the rim drawn by distance from the core (RIM_L:
    the outline's levels, measured across its top, bottom and slanted end on the three prints) and the soft shadow
    the prints show under it (SHADOW), at RIM_SS times the size and averaged down (anti-aliased)."""
    hue, sat, _ = hsv(med)
    core = fill_holes((luminance(med) < CORE_L) | ((sat > CORE_SAT) & (hue > CORE_HUE[0]) & (hue < CORE_HUE[1])))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=4)
    core = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    # its outline straight: notches closed, specks of the old print's stripes that joined it opened off
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CORE_OPEN, CORE_OPEN))
    core = cv2.morphologyEx(cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, disc), cv2.MORPH_OPEN, disc) > 0
    ss = RIM_SS
    big = cv2.resize(core.astype(np.uint8), (W * ss, ROWS * ss), interpolation=cv2.INTER_NEAREST)
    big = cv2.GaussianBlur(big.astype(np.float32), (0, 0), ss * 0.5) > 0.5     # its stair-steps smoothed
    dist = cv2.distanceTransform((~big).astype(np.uint8), cv2.DIST_L2, 5) / ss
    d_rim, level = zip(*RIM_L)
    rim = np.interp(dist, d_rim, level)
    rim_a = np.clip(RIM_OUT + 0.5 - dist, 0, 1) * (dist > 0)
    dx, dy = SHADOW_SHIFT
    shifted = np.zeros_like(big)
    shifted[dy * ss:, dx * ss:] = big[:big.shape[0] - dy * ss, :big.shape[1] - dx * ss]
    sdist = cv2.distanceTransform((~shifted).astype(np.uint8), cv2.DIST_L2, 5) / ss
    shadow = np.interp(sdist, *zip(*SHADOW)) * (dist > 0)
    core_rgb = cv2.resize(med, (W * ss, ROWS * ss), interpolation=cv2.INTER_LINEAR)
    inside = big.astype(np.float32)
    # over the panel: the shadow (black at its alpha), then the rim, then the core
    a = shadow * (1 - rim_a)
    rgb_a = np.zeros(core_rgb.shape, np.float32)          # premultiplied
    rgb_a += (rim * rim_a)[..., None] * (1 - inside[..., None])
    a = a + rim_a * (1 - inside)
    rgb_a = rgb_a + core_rgb * inside[..., None]
    a = a + inside
    a = np.clip(a, 0, 1)
    rgb_a = cv2.resize(rgb_a, (W, ROWS), interpolation=cv2.INTER_AREA)
    a = cv2.resize(a.astype(np.float32), (W, ROWS), interpolation=cv2.INTER_AREA)
    rgb = np.where(a[..., None] > 1e-4, rgb_a / np.maximum(a[..., None], 1e-4), 0)
    return np.clip(rgb, 0, 255).astype(np.float32), a.astype(np.float32)


def _cost_of(card_id):
    c = tcg.card(card_id)
    raw, given = trainer.gx_attacks(c.get("effect") or "", c.get("attacks") or [])
    return max([len(a.get("cost") or []) for a in given] or [0])


def fit(rgb, alpha, left=None, tip=None):
    """The banner with its left end moved to left and its tip to tip (None: as printed), the middle resampled."""
    if left is None and tip is None:
        return rgb, alpha
    dl = left - (LEFT_END - 30) if left is not None else 0
    dr = tip - TIP if tip is not None else 0
    out_rgb, out_a = np.zeros_like(rgb), np.zeros_like(alpha)

    def put(src_x0, src_x1, dst_x0, dst_x1):
        piece_rgb, piece_a = rgb[:, src_x0:src_x1], alpha[:, src_x0:src_x1]
        w = dst_x1 - dst_x0
        if w != src_x1 - src_x0:
            piece_rgb = cv2.resize(piece_rgb, (w, ROWS), interpolation=cv2.INTER_AREA)
            piece_a = cv2.resize(piece_a, (w, ROWS), interpolation=cv2.INTER_AREA)
        lo, hi = max(0, dst_x0), min(W, dst_x1)
        out_rgb[:, lo:hi] = piece_rgb[:, lo - dst_x0:hi - dst_x0]
        out_a[:, lo:hi] = piece_a[:, lo - dst_x0:hi - dst_x0]
    start = LEFT_END - 30
    put(start, LEFT_END, start + dl, LEFT_END + dl)
    put(LEFT_END, RIGHT_END, LEFT_END + dl, RIGHT_END + dr)
    put(RIGHT_END, W, RIGHT_END + dr, W + dr)
    return out_rgb, out_a


# ---------------------------------------------------------------- setting it
def _shift(cov, dx):
    if not dx:
        return cov
    return cv2.warpAffine(cov, np.float32([[1, 0, dx], [0, 1, 0]]), (W, H), flags=cv2.INTER_LINEAR)


def _name_cover(name, col, top, xscale, size):
    base = top + gxedit.BANNER_NAME_DY
    cov = ts.coverage([dict(text=name, x=col, base=base, **dict(gxedit.BANNER_NAME, xscale=xscale, size=size))])
    m = np.float32([[1, -gxedit.BANNER_SHEAR, gxedit.BANNER_SHEAR * base], [0, 1, 0]])
    return cv2.warpAffine(cov, m, (W, H), flags=cv2.INTER_LINEAR)


def _logo_width():
    _, a, rx, _, _ = gxedit.banner_logo()
    cols = np.flatnonzero(a.max(0) > 0.1)
    return float(cols[-1] - rx) if len(cols) else 90.0


def text_logo(fill):
    """The reminder's GX logo in fill, without the white keyline the Pokemon-GX prints set round it (gxedit.text_logo:
    its strokes' coverage read off its blue)."""
    rgb, _, rx, ry, o = gxedit.text_logo()
    cov = np.clip((255.0 - rgb[..., 0]) / (255.0 - float(gxedit.BLUE[0])), 0, 1).astype(np.float32)
    return np.broadcast_to(np.asarray(fill, np.float32), rgb.shape).copy(), cov, rx, ry, o


def draw_banner(canvas, attack, top, place):
    """The banner with the attack in it, its outline's top on row top. place: FRAMES' entry."""
    rgb, alpha = fit(*banner(), place["left"], place["tip"])
    y0 = int(round(top)) - PAD
    a = alpha[..., None]
    lo, hi = max(0, y0), min(H, y0 + ROWS)
    region = canvas[lo:hi, :, :3]
    region[:] = region * (1 - a[lo - y0:hi - y0]) + rgb[lo - y0:hi - y0] * a[lo - y0:hi - y0]
    with layers.kind("gx_banner"):
        full = np.zeros((H, W), np.float32)
        full[lo:hi] = alpha[lo - y0:hi - y0]
        layers.record(full)
    dx = (place["left"] - (LEFT_END - 30)) if place["left"] is not None else 0
    dr = (place["tip"] - TIP) if place["tip"] is not None else 0
    cost = attack.get("cost") or []
    for i, t in enumerate(cost or [gxedit.EMPTY]):
        gxedit.put_icon(canvas, t, gxedit.COST_X0 + dx + gxedit.COST_PITCH * i, top + gxedit.BANNER_ICON_DY,
                        "banner")
    widest = len(cost)
    col = dx + (max(gxedit.COL_X, gxedit.COST_X0 + gxedit.COST_PITCH * (widest - 1) + gxedit.COST_R
                    + gxedit.COL_GAP) if widest else gxedit.COL_X)
    base = top + gxedit.BANNER_NAME_DY
    name = gx_free(attack.get("name")).replace("'", "’")
    figures = _shift(compose.damage_figures(attack.get("damage"), base), dr) \
        if compose.damage_figures(attack.get("damage"), base) is not None else None
    limit = (np.flatnonzero(figures.max(0) > 0.1)[0] if figures is not None and figures.max() > 0.1
             else gxedit.DMG_RIGHT + dr) - NAME_DMG_GAP - _logo_width() - gxedit.BANNER_LOGO_GAP
    face, size, xscale = gxedit.BANNER_NAME["face"], gxedit.BANNER_NAME["size"], gxedit.BANNER_NAME["xscale"]
    width = ts.text_width(name, face, size, xscale)
    if col + width > limit:                 # narrower first (to NAME_MIN_XSCALE), then smaller
        r = (limit - col) / width
        squeeze = max(NAME_MIN_XSCALE / xscale, r)
        xscale *= squeeze
        size *= max(0.6, r / squeeze)
        width = ts.text_width(name, face, size, xscale)
    with layers.kind("gx_name"):
        ts.stamp(canvas, _name_cover(name, col, top, xscale, size), gxedit.WHITE, None)
        put_sprite(canvas, gxedit.banner_logo(), col + width + gxedit.BANNER_LOGO_GAP, base)
        if figures is not None:
            ts.stamp(canvas, figures, gxedit.WHITE, None)


def _gx_lines(attack, size, width):
    text, types = gxedit._effect(attack)
    if not text:
        return [], types
    return gxedit.paragraph(text, size, GX_SIZE, width=width), types


def draw_gx_text(canvas, lines, types, first, place):
    drawn = np.zeros((H, W), np.float32)
    cov, _, logos = gxedit.text_cover(lines, place["x"], first, types, drawn)
    with layers.kind("text"):
        ts.stamp(canvas, np.maximum(cov, drawn), place["ink"], None)
        for x, b, sz in logos:
            put_sprite(canvas, text_logo(place["logo"]), x, b, scale=sz / gxedit.REMINDER_SIZE)


def body(canvas, card, place_name="tool", ink=None):
    """The effect text from the Technical Machines' first baseline, then the GX attack's banner and its text, all
    shrunk together till they fit. card: worded (its attack named "... GX"). -> the body scale."""
    place = FRAMES[place_name]
    ink = np.array(frame.DARK_INK, np.float32) if ink is None else ink
    paragraphs = [p for p in card["effect"].split("\n") if p.strip()]
    attack = card["attacks"][-1]
    for k in trainer.SHRINK_STEPS:
        lines, rows = trainer.lay_paragraphs(paragraphs, k, width=place["width"] if place_name == "ace"
                                             else trainer.BODY_FULL_W)
        first = trainer.TM_FIRST_BASE + trainer._drop(lines)
        last = first + (rows - 1) * trainer.BODY_PITCH * k if lines else first - BANNER_GAP
        top = last + BANNER_GAP * k
        gx_lines, types = _gx_lines(attack, GX_SIZE * k, place["width"])
        gx_first = top + GX_FIRST - (1 - k) * ts.cap_height(gxedit.BODY_FACE, GX_SIZE)
        end = gx_first + sum(p for _, _, p in gx_lines[1:])
        if end <= place["bottom"]:
            break
    else:
        import warnings
        warnings.warn(f"{card['id']}: the effect and the GX attack run taller than the panel holds")
    # the room left under it shared above and below: the whole stack moved down by half of it (at most CENTRE_MAX)
    drop = min(max(0.0, (place["bottom"] - end) / 2), CENTRE_MAX)
    first, top, gx_first = first + drop, top + drop, gx_first + drop
    trainer.draw_lines(canvas, lines, first, k, place["x"] if place_name == "ace" else trainer.BODY_X, ink)
    draw_banner(canvas, attack, top, place)
    draw_gx_text(canvas, gx_lines, types, gx_first, place)
    return k
