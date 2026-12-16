"""Scarlet & Violet ex -> XY (Generation 6) Pokemon-EX.

The Scarlet & Violet frame and print are taken off the card and its art rebuilt where they covered it (LaMa), and the
art inside the SV border is zoomed to the card's width; the card is then set the way XY set its Pokemon-EX
(xyframe.py): the art over the whole card, the type's panel under the art window with the window's bottom bar, the
name bar, and the Pokemon's art popping out over the panel where the Scarlet & Violet art already ran over its own
panel (water splashing over it). Busy art under the text (full art) gets no pop-out. Its words take XY's places and
sizes, measured on Greninja-EX (XY20, a Water promo): Gill Sans, the attack names on the tab stops XY sets them at for
the widest cost on the card, the effect text justified by its word spaces. "ex" becomes "-EX" and the rule the XY
Pokemon-EX rule. A Stage card keeps its stage: no XY Pokemon-EX was one, so it takes the XY Mega EX's name bar (the
portrait ring and "Evolves from" strip on the Pokemon-EX bar), with the regular XY Stage pieces' silver: the STAGE
lettering and the pre-evolution's portrait from an XY Stage card that evolves from the same Pokemon. The name, ex
logo, HP figures, icons, labels and promo mark are lifted off XY prints, as lifted.py lifts Scarlet & Violet's.

Only Water has XY references so far (xyframe.REFS); other types are refused with what is missing.
"""
import functools
import re
import warnings

import cv2
import numpy as np

from . import cache, frame, inpaint, layers, meframe, modern, tcg, xyframe
from . import typeset as ts
from .imaging import dilate, disc_sprite, fill_holes, hsv, load_rgba, luminance, put_sprite, save_rgba

W, H = 733, 1024
CLEAN_VERSION = 2
BUSY_ZONE, BUSY = (60, 560, 680, 850), 7.0
# The SV art inside its silver border (x 28-704) zoomed to the card's width, about the art window's middle: an XY
# Pokemon-EX prints its art to the card's edges, and the SV window (y 110-487) lands on XY's (y 94-503).
ZOOM, ZOOM_CENTRE = W / (frame.INNER_X1 - frame.INNER_X0), (W / 2, 300.0)

INK = np.array([33, 29, 30], np.float32)      # XY's black print (XY20's letters, inside)
NAME_FACE, NAME_CAP, NAME_X, NAME_BASE = ts.BOLD, 35.0, 178, 82.5        # "Greninja" on XY20
NAME_X_STAGE = 170                                                      # after the portrait ring (M Blastoise-EX)
EX_GAP = 3                                                              # px between the name and the EX logo
HP_FACE, HP_CAP, HP_RIGHT, HP_BASE = ts.COND_BOLD, 35.0, 638.0, 82.5   # "170" on XY20: 589-638, the icon from 645
HP_LABEL = dict(text="HP", face=ts.COND_BOLD, cap=12.5, gap=9.0, base=80.5)                   # "HP": 556-580
ATK_FACE, ATK_CAP = ts.BOLD, 25.5                                       # "Sharpshooting", cap 594-619
ATK_TABS = {3: 203, 4: 240, 5: 289}                                     # attack name x by the widest cost
COST_X0, COST_PITCH, COST_DY = 77.0, 40.0, 13.5                        # icon centre = name baseline - COST_DY
DMG_RIGHT = 683
BODY_FACE, BODY_CAP = ts.REGULAR, 19.0
BODY_X, BODY_RIGHT, BODY_PITCH, NAME_TO_BODY = 63, 668, 30, 40.5
BLOCK_GAP = 62                    # last body baseline to the next name baseline (XY20)
SPACE_MIN = 0.8                   # how far a justified line's word spaces may close up
BLOCK_TOP, BLOCK_BOTTOM = 594, 858   # the first name's cap top at most this high; the last baseline at most this low
WEAK_ICON, RES_ICON, ROW_R = (79.0, 907.0), (209.0, 907.0), 14.0
ROW_VALUE = dict(face=ts.BOLD, cap=18.0, base=914.5)                    # "×2" on XY20: × at 98, 2 at 113
RETREAT_X0, RETREAT_Y, RETREAT_PITCH = 161.0, 954.0, 31.0
FOOTER_SIZE = 13.5
COPYRIGHT = dict(x=30, base=986.5)
ILLUS = dict(right=537, base=980.5)
NUMBER = dict(right=650, base=980.5)
STAR_BOX = (652, 955, 704, 997)                                         # XY20's Black Star promo mark
EX_LOGO_BOX = (340, 38, 452, 98)                                        # XY20's EX logo, on its name plate
EVOLVES = dict(face=ts.BOLD_ITALIC, cap=12.5, x=152, base=110.5)       # "Evolves from Blastoise-EX" (M Blastoise)
# Sprites lifted off XY prints: (card, centre x, y, radius).
COST_ICONS = {"Water": ("xyp-XY20", 77.0, 606.0, 19.5), "Colorless": ("xyp-XY20", 157.0, 770.0, 19.5)}
ROW_ICONS = {"Colorless": ("xyp-XY20", 161.0, 954.5, 14.5), "Grass": ("xyp-XY20", 79.0, 907.0, 14.5),
             "Lightning": ("xy9-26", 78.5, 906.5, 14.0)}
PORTRAIT_DISC = (72.0, 113.5, 47.0)       # the pre-evolution on its disc, inside the ring (XY regular Stage cards)
RING_DISC = (80.5, 114.0, 48.5)           # where the Mega EX bar holds its portrait disc (xy1-30)
STAGE_LETTERS = (26, 32, 152, 70)         # the STAGE lettering on an XY regular Stage card's tab (xy1-41: 32-143)
STAGE_GREY, STAGE_RIM = 165, 2            # the letters' grey fill (lighter tab round it) and their white rim, px


# ---------------------------------------------------------------- card data
def xy_wording(text_):
    """Effect text as XY prints it: a Pokemon ex is a Pokemon-EX ("Pokémon ex" -> "Pokémon-EX")."""
    return re.sub(r"Pok[eé]mon ex\b", "Pokémon-EX", text_)


def read_card(card_id):
    c = tcg.card(card_id)
    name = c.get("name", "")
    if c.get("category") != "Pokemon" or not name.endswith(" ex") or not card_id.startswith(("sv", "me")):
        raise SystemExit(f"{card_id} is {name!r}: only Scarlet & Violet / Mega Evolution Pokemon ex convert to XY EX")
    if name.startswith("Mega "):
        raise SystemExit(f"{card_id}: Mega ex cards are not converted (XY's M EX layout is not built)")
    types = c.get("types") or []
    if not types or types[0] not in xyframe.REFS:
        have = ", ".join(xyframe.REFS)
        raise SystemExit(f"{card_id}: no XY EX references for type {types[:1]} yet (have: {have})")
    s = tcg.set_info(c["set"]["id"])
    official = (s.get("cardCount") or {}).get("official") or (c["set"].get("cardCount") or {}).get("official")
    local = c.get("localId", "")
    promo = c["set"]["id"].endswith("p")
    if promo:
        number = f"{card_id.split('-')[0][:-1].upper()}{local}"          # svp-054 -> SV054, as XY prints XY20
    else:
        number = f"{int(local):0{len(str(official))}d}/{official}" if local.isdigit() and official else local
    printed = lambda t: xy_wording((t or "").replace("'", "’"))
    for b in (c.get("abilities") or []) + (c.get("attacks") or []):
        b["effect"] = printed(b.get("effect"))
        b["name"] = printed(b.get("name"))
    stage = {"Basic": 0, "Stage1": 1, "Stage2": 2}.get(c.get("stage"), 0)
    return {
        "id": card_id, "type": types[0], "name": name[:-3].strip(), "hp": str(c.get("hp", "")),
        "abilities": c.get("abilities") or [], "attacks": c.get("attacks") or [],
        "weakness": (c.get("weaknesses") or [None])[0], "resistance": (c.get("resistances") or [None])[0],
        "retreat": int(c.get("retreat") or 0), "illustrator": c.get("illustrator") or "",
        "number": number, "promo": promo, "year": (s.get("releaseDate") or "")[:4],
        "stage": stage, "evolves_from": c.get("evolveFrom") or "",
    }


# ---------------------------------------------------------------- the SV print taken off
def busy(scan):
    """True when the art runs busy under the text (full art, illustration rares: svp-132), not a smooth panel: the
    median of how far each pixel stands out from its 9 px neighbourhood in the text zone (2-4 on a panel, 16 on
    svp-132, 8 on a Special Illustration Rare)."""
    lum = np.clip(luminance(scan[..., :3]), 0, 255).astype(np.uint8)
    x0, y0, x1, y1 = BUSY_ZONE
    zone = lum[y0:y1, x0:x1]
    return float(np.median(np.abs(zone.astype(np.int16) - cv2.medianBlur(zone, 9).astype(np.int16)))) >= BUSY


def sv_print(scan):
    """bool HxW: the Scarlet & Violet ex frame and print on a scan: name bar and everything above it, the Stage pieces,
    the border's silver (not the art over it), the window bar, abilities and attacks (dark print and the cost icons
    whole; on busy art also the light keylines round the letters), the weakness row, rule box and footer. The art's
    splash over the border and panel is left."""
    rgb = scan[..., :3]
    yy, xx = np.mgrid[:H, :W]
    frame_px = frame.is_frame_pixel(rgb)
    mask = yy <= frame.underbar_bottom()[None, :] + 2
    rx, ry, ax, ay = meframe.PORTRAIT_RING
    mask |= ((xx - rx) / (ax + 4)) ** 2 + ((yy - ry) / (ay + 4)) ** 2 <= 1
    mask[86:130, 0:525] = True                                           # "Evolves from" strip
    border = (xx < frame.INNER_X0) | (xx >= frame.INNER_X1) | (yy >= frame.PANEL_Y1)
    mask |= border & dilate(frame_px, 1)
    bar = np.zeros((H, W), bool)
    bar[frame.BAR_Y0 - 2:frame.BAR_Y1 + 2, 26:706] = True
    mask |= bar & dilate(frame_px, 1)
    ink = xyframe.dark_ink(rgb, (30, 524, 703, 872), diff=32)
    mask |= dilate(ink, 2)
    if busy(scan):                                       # outlined text over the art: what stands out, light or dark
        mask |= dilate(modern.ink_in(scan, (24, 520, 709, 1000)), 3)
    n, _, st, cen = cv2.connectedComponentsWithStats(ink[:, :160].astype(np.uint8))
    for i in range(1, n):                                                 # cost icons whole
        x, y, w, h, a = st[i]
        if 8 <= w <= 40 and 8 <= h <= 40 and a > 30:
            mask |= np.hypot(xx - cen[i][0], yy - cen[i][1]) < 21
    mask |= dilate(xyframe.dark_ink(rgb, (0, 860, W, H), diff=32), 2)
    row = (yy >= 868) & (yy <= 926)
    mask |= row & dilate(frame_px, 1)
    box = (xx >= 250) & (yy >= 906) & (yy <= 992)
    mask |= fill_holes(box & dilate(frame_px, 2), max_area=20000) & box
    mask = fill_holes(mask, max_area=400)
    return mask | (scan[..., 3] < 255)               # the transparent corners: LaMa must not see their black


def clean_art(card_id):
    """RGBA HxW: the card's art with the SV frame and print rebuilt by LaMa (cached), and the mask taken off."""
    f = cache.path("art", f"{card_id}-xy-v{CLEAN_VERSION}.png")
    scan = tcg.scan(card_id)
    mask = sv_print(scan)
    if f.exists():
        return load_rgba(f), mask
    clean = inpaint.inpaint(scan, mask)
    clean[..., 3] = scan[..., 3]
    save_rgba(clean, f)
    return clean, mask


def zoomed(art):
    """The cleaned art zoomed ZOOM about ZOOM_CENTRE (its alpha kept as the card's)."""
    cx, cy = ZOOM_CENTRE
    m = np.float32([[ZOOM, 0, cx * (1 - ZOOM)], [0, ZOOM, cy * (1 - ZOOM)]])
    out = cv2.warpAffine(art, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    out[..., 3] = art[..., 3]
    return out


def splash(art, top=xyframe.WINDOW_BAR[0] - 8):
    """HxW alpha: the art's splash running over the lower card (light strokes over the SV panel it was drawn over),
    set over the XY panel again so the Pokemon's water still pops out of the frame."""
    lum = np.clip(luminance(art[..., :3]), 0, 255).astype(np.uint8)
    bg = cv2.medianBlur(lum, 61).astype(np.float32)
    _, sat, val = hsv(art[..., :3])
    lift = lum.astype(np.float32) - bg
    a = np.clip((lift - 14) / 46, 0, 1) * np.clip((val - 0.55) / 0.25, 0, 1)
    a[:top] = 0
    a = cv2.GaussianBlur(a, (0, 0), 0.8)
    return a


# ---------------------------------------------------------------- sprites lifted off XY prints
@functools.lru_cache(maxsize=None)
def _sprite(card_id, cx, cy, r):
    return disc_sprite(tcg.scan(card_id), cx, cy, r)


def cost_icon(canvas, type_name, cx, cy):
    src = COST_ICONS.get(type_name)
    if src is None:
        raise SystemExit(f"no XY attack cost icon for {type_name} yet")
    with layers.kind("icon"):
        put_sprite(canvas, _sprite(*src), cx, cy)


def row_icon(canvas, type_name, cx, cy):
    src = ROW_ICONS.get(type_name)
    if src is None:
        raise SystemExit(f"no XY weakness-row icon for {type_name} yet")
    sprite = _sprite(*src)
    with layers.kind("icon"):
        put_sprite(canvas, sprite, cx, cy, scale=ROW_R / src[3])


@functools.lru_cache(maxsize=4)
def _plate(type_name, stage):
    return xyframe.bar(type_name, stage)


def lifted_name(type_name, name):
    """(coverage HxW, x0, x1) of the name as a reference print of the type prints it (XY20 for "Greninja"), its own
    Gill Sans letters lifted off its name plate; None if none prints it."""
    for cid in xyframe.REFS[type_name]["basic"]:
        if tcg.card(cid).get("name", "").removesuffix(" EX").strip() != name:
            continue
        scan = tcg.scan(cid)
        plate = xyframe.bar(type_name, False)
        x0, y0, x1, y1 = xyframe.NAME_ZONE
        lum, bg = luminance(scan[..., :3]), luminance(plate[..., :3])
        hue, sat, val = hsv(scan[..., :3])
        gold = (hue > 30) & (hue < 62) & (sat > 0.45)
        cover = np.clip((bg - lum) / np.maximum(bg - luminance(INK[None, None]), 1), 0, 1)
        cover[:y0] = 0
        cover[y1:] = 0
        cover[:, :x0] = 0
        cover[:, x1:] = 0
        cover[dilate(gold, 2)] = 0
        solid = (cover > 0.5).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(solid)
        letters = np.zeros(n, bool)
        letters[1:] = (st[1:, cv2.CC_STAT_AREA] >= 25) & (st[1:, cv2.CC_STAT_HEIGHT] >= 8)
        cover *= dilate(letters[lab], 2)
        cols = np.nonzero((cover[y0:y1] > 0.5).any(0))[0]
        zone_gold = np.zeros((H, W), np.uint8)
        zone_gold[y0:y1, x0:x1] = gold[y0:y1, x0:x1]
        n, lab, st, _ = cv2.connectedComponentsWithStats(zone_gold)
        logo = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else np.zeros((H, W), bool)
        logo_x = np.nonzero(logo.any(0))[0]
        right = (logo_x.min() - 1) if len(logo_x) else x1
        cover[:, right:] = 0
        cols = cols[cols < right]
        return cover, int(cols.min()), int(cols.max()) + 1
    return None


@functools.lru_cache(maxsize=1)
def ex_logo():
    """(RGBA sprite of XY20's EX logo, its left x, top y) lifted off the name plate by its gold."""
    scan = tcg.scan(xyframe.GRENINJA_EX)
    plate = xyframe.bar("Water", False)
    x0, y0, x1, y1 = EX_LOGO_BOX
    rgb, bg = scan[y0:y1, x0:x1, :3], plate[y0:y1, x0:x1, :3]
    hue, sat, val = hsv(rgb)
    core = (hue > 30) & (hue < 62) & (sat > 0.6) & (val > 0.6)
    gold = np.median(rgb[core], axis=0)
    d_px, d_gold = np.linalg.norm(rgb - bg, axis=-1), np.linalg.norm(gold - bg, axis=-1)
    alpha = np.clip(d_px / np.maximum(d_gold, 1), 0, 1)
    alpha[~dilate(core, 2)] = 0
    alpha[core] = 1
    sprite = np.concatenate([rgb, alpha[..., None] * 255], -1)
    cols = np.nonzero(alpha.max(0) > 0.5)[0]
    return sprite, x0 + int(cols.min()), y0


@functools.lru_cache(maxsize=1)
def promo_star():
    """RGBA sprite (x0, y0) of XY20's Black Star promo mark, keyed off the panel by its darkness and white rim."""
    scan = tcg.scan(xyframe.GRENINJA_EX)
    panel = xyframe.panel("Water")
    x0, y0, x1, y1 = STAR_BOX
    rgb, bg = scan[y0:y1, x0:x1, :3], panel[y0:y1, x0:x1, :3]
    diff = np.abs(rgb - bg).max(-1)
    alpha = np.clip((diff - 12) / 40, 0, 1)
    alpha = fill_holes(alpha > 0.5, max_area=400) * 1.0
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.6)
    return np.concatenate([rgb, alpha[..., None] * 255], -1), x0, y0


LABEL_PRINTS = ("xyp-XY20", "xy10-20", "xy5-54", "xyp-XY102", "xyp-XY106")


@functools.lru_cache(maxsize=1)
def weakness_labels():
    """Coverage HxW of "weakness", "resistance" and "retreat" as the XY prints print them, lifted off the panel: how dark
    each pixel prints against the clean panel, the least of five prints (each has its own art round the words)."""
    panel = xyframe.panel("Water")
    bg = luminance(panel[..., :3])
    cover = np.zeros((H, W), np.float32)
    for x0, y0, x1, y1 in xyframe.LABEL_BOXES:
        cs = []
        for cid in LABEL_PRINTS:
            lum = luminance(tcg.scan(cid)[y0:y1, x0:x1, :3])
            cs.append(np.clip((bg[y0:y1, x0:x1] - lum) / np.maximum(bg[y0:y1, x0:x1] - 33, 1), 0, 1))
        c = np.min(cs, axis=0)
        c[c < 0.08] = 0
        cover[y0:y1, x0:x1] = c
    return cover


@functools.lru_cache(maxsize=4)
def portrait(evolves_from):
    """(disc sprite, card id) of the pre-evolution's portrait on the first XY regular Stage card evolving from it, or
    (None, None)."""
    for cid in _xy_evolving_from(evolves_from):
        scan = tcg.scan(cid)
        return disc_sprite(scan, *PORTRAIT_DISC), cid
    return None, None


def _xy_evolving_from(name):
    """XY Stage cards that evolve from name, main sets first (XY base set before the starter set)."""
    briefs = tcg.search("evolveFrom", name)
    ids = [b["id"] for b in briefs if re.match(r"xy([1-9]\d*)-\d+$", b["id"])]
    ids.sort(key=lambda i: (int(re.match(r"xy(\d+)", i)[1]), int(i.split("-")[1])))
    return [i for i in ids if tcg.card(i).get("stage") in ("Stage1", "Stage2")]


@functools.lru_cache(maxsize=4)
def stage_letters(evolves_from):
    """(RGBA sprite, x0, y0) of the STAGE1 / STAGE2 tab lettering (grey letters in a white rim) of the XY Stage card the
    portrait comes from: a card evolving from the same Pokemon is of the same stage."""
    for cid in _xy_evolving_from(evolves_from)[:1]:
        scan = tcg.scan(cid)
        x0, y0, x1, y1 = STAGE_LETTERS
        rgb = scan[y0:y1, x0:x1, :3]
        grey = luminance(rgb) < STAGE_GREY
        n, lab, st, _ = cv2.connectedComponentsWithStats(grey.astype(np.uint8))
        keep = np.zeros(n, bool)
        keep[1:] = ((st[1:, cv2.CC_STAT_HEIGHT] >= 14) & (st[1:, cv2.CC_STAT_TOP] >= 4)
                    & (st[1:, cv2.CC_STAT_TOP] + st[1:, cv2.CC_STAT_HEIGHT] <= y1 - y0 - 3))
        letters = fill_holes(keep[lab], max_area=150)
        alpha = cv2.GaussianBlur(dilate(letters, STAGE_RIM).astype(np.float32), (0, 0), 0.6)
        return np.concatenate([rgb, alpha[..., None] * 255], -1), x0, y0
    return None, 0, 0


def paste(canvas, sprite, x0, y0):
    h, w = sprite.shape[:2]
    a = sprite[..., 3:] / 255
    region = canvas[y0:y0 + h, x0:x0 + w, :3]
    canvas[y0:y0 + h, x0:x0 + w, :3] = region * (1 - a) + sprite[..., :3] * a
    layers.record(a[..., 0], x0, y0)


def overlay(canvas, rgba):
    a = rgba[..., 3:] / 255
    canvas[..., :3] = canvas[..., :3] * (1 - a) + rgba[..., :3] * a
    layers.record(a[..., 0])


# ---------------------------------------------------------------- HP in XY's own figures
# HP figures are lifted off XY prints (as lifted.py does for Scarlet & Violet's): a condensed bold no Gill Sans face
# matches, set right at HP_RIGHT with the prints' gap between figures and "HP" before them.
HP_PRINTS = (("xy10-20", "170"), ("xy5-54", "180"), ("xy5-38", "250"), ("xy3-64", "130"))
HP_LIFT_ZONE = (536, 36, 642, 94)
HP_DIGIT_H = 25                # px: a figure is at least this tall ("HP" is some 12)


def _hp_cover(card_id):
    """Coverage HxW of what prints dark in the HP zone of a print, against its plate with the print taken out."""
    x0, y0, x1, y1 = HP_LIFT_ZONE
    rgb = np.clip(tcg.scan(card_id)[..., :3], 0, 255).astype(np.uint8)
    crop = rgb[y0 - 6:y1 + 6, x0 - 6:x1 + 6]
    lum = luminance(crop.astype(np.float32))
    dark = dilate(lum < 150, 2).astype(np.uint8)
    plate = luminance(cv2.inpaint(crop, dark, 7, cv2.INPAINT_TELEA).astype(np.float32))
    cover = np.zeros((H, W), np.float32)
    cover[y0 - 6:y1 + 6, x0 - 6:x1 + 6] = np.clip((plate - lum) / np.maximum(plate - 33, 1), 0, 1)
    cover[:y0] = 0
    cover[y1:] = 0
    cover[:, :x0] = 0
    cover[:, x1:] = 0
    return cover


def _shapes(cover):
    """[(x0, y0, x1, y1)] of the shapes of a coverage, left to right."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((cover > 0.5).astype(np.uint8))
    boxes = [(st[i, 0], st[i, 1], st[i, 0] + st[i, 2], st[i, 1] + st[i, 3]) for i in range(1, n) if st[i, 4] > 12]
    return sorted(boxes)


@functools.lru_cache(maxsize=1)
def hp_glyphs():
    """({figure: coverage crop (its ink box, 1 px round)}, gap between figures, "HP" coverage crop)."""
    glyphs, gaps, label = {}, [], None
    for cid, hp in HP_PRINTS:
        cover = _hp_cover(cid)
        boxes = _shapes(cover)
        figs = [b for b in boxes if b[3] - b[1] >= HP_DIGIT_H]
        if len(figs) != len(hp):
            continue
        n, lab = cv2.connectedComponents((cover > 0.5).astype(np.uint8))
        for ch, (a, b, c, d) in zip(hp, figs):
            if ch in glyphs:
                continue
            ids = np.unique(lab[b:d, a:c])
            ids = ids[ids > 0]
            own = dilate(np.isin(lab, ids), 1)          # the figure and its soft edge, not its neighbours' bits
            glyphs[ch] = (cover * own)[b - 1:d + 1, a - 1:c + 1].copy()
        gaps += [figs[i + 1][0] - figs[i][2] for i in range(len(figs) - 1)]
        if label is None:
            small = [b for b in boxes if b[3] - b[1] < HP_DIGIT_H and b[2] <= figs[0][0]]
            if small:
                a, b = min(x[0] for x in small), min(x[1] for x in small)
                c, d = max(x[2] for x in small), max(x[3] for x in small)
                label = cover[b - 1:d + 1, a - 1:c + 1].copy()
    return glyphs, float(np.median(gaps)) if gaps else 2.0, label


def hp_figures(hp):
    """Coverage HxW of "HP" and the figures as XY prints them, or None if a figure was never lifted."""
    glyphs, gap, label = hp_glyphs()
    if not hp or any(ch not in glyphs for ch in hp) or label is None:
        return None
    cover = np.zeros((H, W), np.float32)
    right = int(round(HP_RIGHT)) + 1
    for ch in reversed(hp):
        g = glyphs[ch]
        h, w = g.shape
        top = int(round(HP_BASE)) + 1 - h
        np.maximum(cover[top:top + h, right - w:right], g, out=cover[top:top + h, right - w:right])
        right -= w + int(round(gap)) - 2
    h, w = label.shape
    right = int(round(right - HP_LABEL["gap"] + int(round(gap)) - 2))
    top = int(round(HP_LABEL["base"])) + 1 - h
    np.maximum(cover[top:top + h, right - w:right], label, out=cover[top:top + h, right - w:right])
    return cover


# ---------------------------------------------------------------- text
def size_for(face, cap):
    return cap / ts.cap_height(face, 100) * 100


def text(face, cap, **kw):
    return dict(face=face, size=size_for(face, cap), **kw)


def word_lines(text_, width, size):
    """Effect text broken greedily into lines of (word, face), as XY sets it: a word joins the line while the line
    fits with its word spaces squeezed to SPACE_MIN of a space; each full line is then justified by its word spaces."""
    ws = ts.words(text_, BODY_FACE, italic())
    lines, cur = [], []
    space = ts.length(" ", BODY_FACE, size) * SPACE_MIN

    def width_of(line):
        return sum(ts.length(w, f, size) for w, f in line) + space * (len(line) - 1)
    for w in ws:
        if cur and width_of(cur + [w]) > width:
            lines.append(cur)
            cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def body_items(lines, size, x, base0, width):
    items = []
    for i, line in enumerate(lines):
        base = base0 + i * BODY_PITCH
        natural = sum(ts.length(w, f, size) for w, f in line)
        space = ts.length(" ", BODY_FACE, size)
        gap = (width - natural) / max(1, len(line) - 1) if i < len(lines) - 1 and len(line) > 1 else space
        cx = x
        for w, f in line:
            items.append(dict(text=w, face=f, size=size, x=cx, base=base))
            cx += ts.length(w, f, size) + gap
    return items


def name_tab(costs):
    """x of the attack names: XY sets them at a tab stop after the widest cost on the card (203 up to three Energy,
    240 for four, 289 for five: Greninja-EX XY20, Kyogre-EX xy5-54, Wailord-EX xy5-38)."""
    return ATK_TABS[min(max(3, max(costs, default=0)), max(ATK_TABS))]


def block_bases(line_counts):
    """Baselines of the attack names, top to bottom, for attacks with these many lines of effect text: the first name's
    cap top at BLOCK_TOP, each next one BLOCK_GAP under the last line before it; all moved up when the last line
    would run past BLOCK_BOTTOM. (XY20, 3 and 1 lines: 619.5 and 782 as printed.)"""
    heights = [NAME_TO_BODY + BODY_PITCH * (n - 1) if n else 0 for n in line_counts]
    span = sum(heights) + BLOCK_GAP * (len(heights) - 1)
    first = min(BLOCK_TOP + ATK_CAP, BLOCK_BOTTOM - span)
    bases = []
    for h in heights:
        bases.append(first)
        first += h + BLOCK_GAP
    return bases


def attacks(canvas, card):
    blocks = card["attacks"]
    if card["abilities"]:
        warnings.warn(f"{card['id']}: Abilities are not set in the XY layout yet (left out)")
    if not blocks:
        return
    size = size_for(BODY_FACE, BODY_CAP)
    name_x = name_tab([len(b.get("cost") or []) for b in blocks])
    laid = [(b, word_lines(b.get("effect") or "", BODY_RIGHT - BODY_X, size)) for b in blocks]
    items, icons = [], []
    for (b, lines), base in zip(laid, block_bases([len(lines) for _, lines in laid])):
        for i, t in enumerate(b.get("cost") or []):
            icons.append((t, COST_X0 + COST_PITCH * i, base - COST_DY))
        items.append(text(ATK_FACE, ATK_CAP, text=b["name"], x=name_x, base=base))
        dmg = str(b.get("damage") or "").replace("x", "×")
        if dmg:
            items.append(text(ATK_FACE, ATK_CAP, text=dmg, x=DMG_RIGHT, base=base, anchor="r"))
        if lines:
            items += body_items(lines, size, BODY_X, base + NAME_TO_BODY, BODY_RIGHT - BODY_X)
    with layers.kind("text"):
        ts.stamp(canvas, ts.coverage(items), INK)
    for t, cx, cy in icons:
        cost_icon(canvas, t, cx, cy)


def name_bar(canvas, card):
    stage = card["stage"] > 0
    with layers.kind("frame"):
        overlay(canvas, _plate(card["type"], stage))
    if stage:
        disc, src = portrait(card["evolves_from"])
        if disc is not None:
            scale = RING_DISC[2] / PORTRAIT_DISC[2]
            with layers.kind("portrait"):
                put_sprite(canvas, disc, RING_DISC[0], RING_DISC[1], scale=scale)
        else:
            warnings.warn(f"{card['id']}: no XY card evolves from {card['evolves_from']}: the ring is left empty")
        letters, lx, ly = stage_letters(card["evolves_from"])
        if letters is not None:
            with layers.kind("tab"):
                paste(canvas, letters, lx, ly)
        ev = text(EVOLVES["face"], EVOLVES["cap"], text=f"Evolves from {card['evolves_from']}", x=EVOLVES["x"],
                  base=EVOLVES["base"])
        with layers.kind("text"):
            ts.stamp(canvas, ts.coverage([ev]), INK)
    # the name: the reference print's own letters when one prints it, else Gill Sans Bold
    x = NAME_X_STAGE if stage else NAME_X
    lifted = lifted_name(card["type"], card["name"])
    if lifted is not None:
        cover, lx0, lx1 = lifted
        moved = np.zeros_like(cover)
        dx = x - lx0
        moved[:, max(0, dx):W + min(0, dx)] = cover[:, max(0, -dx):W - max(0, dx)]
        right = x + (lx1 - lx0)
    else:
        item = text(NAME_FACE, NAME_CAP, text=card["name"], x=x, base=NAME_BASE)
        moved = ts.coverage([item])
        right = x + ts.text_width(card["name"], item["face"], item["size"])
    with layers.kind("text"):
        ts.stamp(canvas, moved, INK)
    logo, logo_x, logo_y = ex_logo()
    with layers.kind("logo"):
        paste(canvas, logo, int(round(right + EX_GAP)) - (logo_x - EX_LOGO_BOX[0]), logo_y)
    # HP: figures right at HP_RIGHT, "HP" before them (XY's own figures; Gill Sans for one never lifted)
    hp = card["hp"]
    cover = hp_figures(hp)
    if cover is None:
        figs = text(HP_FACE, HP_CAP, text=hp, x=HP_RIGHT, base=HP_BASE, anchor="r")
        w = ts.text_width(hp, figs["face"], figs["size"])
        label = text(HP_LABEL["face"], HP_LABEL["cap"], text="HP", x=HP_RIGHT - w - HP_LABEL["gap"],
                     base=HP_LABEL["base"], anchor="r")
        cover = ts.coverage([figs, label])
    with layers.kind("hp"):
        ts.stamp(canvas, cover, INK)


def weakness_row(canvas, card):
    with layers.kind("text"):
        ts.stamp(canvas, weakness_labels(), INK)
    items = []
    for key, (cx, cy) in (("weakness", WEAK_ICON), ("resistance", RES_ICON)):
        v = card.get(key)
        if not v:
            continue
        row_icon(canvas, v["type"], cx, cy)
        val = (v.get("value") or "").replace("x", "×").replace("−", "-")
        items.append(text(ROW_VALUE["face"], ROW_VALUE["cap"], text=val, x=cx + ROW_R + 5, base=ROW_VALUE["base"]))
    with layers.kind("text"):
        ts.stamp(canvas, ts.coverage(items), INK)
    for i in range(card["retreat"]):
        row_icon(canvas, "Colorless", RETREAT_X0 + RETREAT_PITCH * i, RETREAT_Y)


def italic():
    """Gill Sans Italic if the fonts folder has it, else Gill Sans Medium Italic."""
    from pathlib import Path
    return "Gill Sans Italic" if Path(ts._font_dir or "", "Gill Sans Italic.otf").exists() else ts.MEDIUM_ITALIC


def footer(canvas, card):
    size = FOOTER_SIZE
    items = [dict(text=f"©{card['year']} Pokémon", face=ts.REGULAR, size=size, x=COPYRIGHT["x"],
                  base=COPYRIGHT["base"])]
    if card["illustrator"]:
        items.append(dict(text=f"Illus. {card['illustrator']}", face=italic(), size=size + 1,
                          x=ILLUS["right"], base=ILLUS["base"], anchor="r"))
    items.append(dict(text=card["number"], face=ts.BOLD_ITALIC, size=size + 4, x=NUMBER["right"], base=NUMBER["base"],
                      anchor="r"))
    with layers.kind("footer"):
        ts.stamp(canvas, ts.coverage(items), INK)
    if card["promo"]:
        star, sx, sy = promo_star()
        with layers.kind("footer"):
            paste(canvas, star, sx, sy)


# ---------------------------------------------------------------- the card
def compose(card_id, card=None):
    """-> (RGBA HxW, report)."""
    card = card or read_card(card_id)
    art, mask = clean_art(card_id)
    art = zoomed(art)
    canvas = art.copy()
    # the art popping out of the frame is the splash a Scarlet & Violet print draws over its translucent panel; on busy
    # art (no panel) the panel simply covers the lower card
    pop = np.zeros((H, W), np.float32) if busy(tcg.scan(card_id)) else splash(art)
    with layers.kind("frame"):
        overlay(canvas, xyframe.panel(card["type"]))
    canvas[..., :3] = canvas[..., :3] * (1 - pop[..., None]) + art[..., :3] * pop[..., None]
    with layers.kind("frame"):
        overlay(canvas, xyframe.rule_box(card["type"]))
    name_bar(canvas, card)
    attacks(canvas, card)
    weakness_row(canvas, card)
    footer(canvas, card)
    canvas[..., 3] = art[..., 3]
    return canvas, {"card": card}
