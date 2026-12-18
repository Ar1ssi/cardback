"""A Trainer's Pokemon's medallion: the Trainer's portrait in a silver ring over the art window's lower right corner,
the head reaching out of the ring over the art (and over the frame beside it). Taken off a print when the card's
edits say so.

The Scarlet & Violet and Mega Evolution Trainer's Pokemon (Journey Together sv09, Destined Rivals sv10, Ascended Heroes
me02.5 and their promos) print it on their regular cards and Double Rare ex (182 prints); their full arts
(Illustration, Ultra, Special Illustration and Hyper Rares) print none, nor do some promos. The ring is one drawing at
one place on all of them (centre about x 662, y 500; the Journey Together prints a pixel lower); the portrait is the
Trainer's, the same picture on each of its cards (Team Rocket's: one of seven members, a red R on the ring).

- Found (carries): a Pokemon named "<Trainer>'s ..." whose print shows the ring, its bezel (look: what prints of
  different Trainers share there, regular and ex) within SHIFT px of its place, MATCH levels RMS off (the prints: 1-18;
  the full arts and the promos without it: 51 and more).
- Its shape (shape): what the print shares with other prints of the same portrait (peers: the Trainer's other cards
  showing the ring, whose portrait matches, moved onto it to a fraction of a pixel; a reprint, the same art, is no
  peer), two thirds of them at least, joined to the ring; then what they share, or what stands out from the blank
  frame, close round it (a hair's tip, a ribbon drawn half see-through), and the notches in its outline closed. On a
  regular card the peers share the frame too: there its part over the frame is where the print stands out from its
  type's blank frame (meframe.template), and its part over the art window what the peers share.
- Taken off (taken_off), as logo30 takes the 30th Celebration logo off: a regular card's frame under it is its type's
  blank frame, where that frame is the print's round it; an ex's, the frame most ex of its frame show there (ex_frame:
  the bar's tip, the border), moved onto the print, where the print shows that frame just beside it (logo30._follow);
  the art under it is rebuilt by LaMa (logo30._lama, half size).
- Holofoil (plate_off): the plates cut the portrait out of the foil and print the ring dim. Without it, a plate takes
  the frame's plate beside the hole under its frame part, and under its art part what the plate shows round the hole
  where that is flat (a reverse holo's art window), else the plate rebuilt by LaMa.

A card that prints one reads "medallion": True (modern.read_card); False takes it off (edit.py; the editor's "Remove
the Trainer's medallion"). The print its edits start from (modern.print_of) is then the print without it.
"""
import collections
import functools
import hashlib
import json
import re
import threading
import warnings

import cv2
import numpy as np
from PIL import Image

from . import cache, logo30, meframe, retype, tcg
from .imaging import dilate, fill_holes, load_rgba, save_rgba

W, H = 733, 1024
VERSION = "1"          # bump when shape() or taken_off() change what they make, so cached ones are made again
CENTRE = (662, 500)    # x, y: the ring's middle (retype.MARK_CORE) on the Destined Rivals and Ascended Heroes prints
CORE = 18              # px round CENTRE that are the medallion's on every print (the portrait inside the ring)
BOX = (540, 260, W, 600)     # x0, y0, x1, y1: what is compared round it (the medallion, and room to move it)
ZONE = (544, 344, W, 542)    # x0, y0, x1, y1 (at CENTRE): no medallion reaches past this (the 182 prints' reach
                             # 551-732, 356-538: Lillie's hair, Petrel's, Iono's hair clips)
# Prints of different Trainers, regular and ex, all at CENTRE: the ring is what they share. Team Rocket's five keep
# the R off it, Cynthia's two her hair.
RING_POOL = ("sv10-001", "sv10-007", "sv10-045", "sv10-083", "sv10-109", "sv10-130", "me02.5-001", "me02.5-163",
             "sv10-015", "sv10-037", "sv10-072", "me02.5-018", "me02.5-003", "me02.5-026", "me02.5-068",
             "me02.5-070", "me02.5-111", "me02.5-137", "me02.5-164", "sv10-136", "sv10-139", "sv10-145", "sv10-081")
RING_BOX = (596, 440, 729, 541)      # x0, y0, x1, y1: the bezel lies in this
RING_SAME, RING_SHARE = 16, 1.0      # a pixel is the ring's where this share of the pool shows it within these levels
SHIFT = 3              # px a print's ring may lie off CENTRE (Journey Together: 1)
MATCH = 34.0           # RMS levels off the ring under which a print shows it (the prints: 1-18; others: 51+)
PORTRAIT = (662, 495, 28)    # x, y, radius (at CENTRE): inside the ring, the portrait alone
# RMS levels there, a peer moved onto the print to a fraction of a pixel: the same portrait is 0-5 off in a set (one
# render), up to 30 across sets (Journey Together's and Ascended Heroes' renders differ a little); another Team Rocket
# member is 55 and more off, another Trainer 74 and more.
SAME_PORTRAIT, TIGHT = 40.0, 8.0
ART_FAR = (120, 140, 560, 420)   # x0, y0, x1, y1: art away from the medallion, regular and ex
SAME_ART = 20.0        # RMS levels there under which two prints show the same art: a reprint, no peer
PEERS = 6              # most peers a print's medallion is read with
OWN_SET_ENOUGH = 3     # peers of the same render in the card's own set that end the search there
SHARED = 24            # levels (any channel) within which a peer shows the print's pixel
QUORUM = 2 / 3         # share of the peers that must show it (another set's render, a peer's own art, may not)
HEAD_FOOT = 487        # y (at CENTRE): the art window's foot; below it the medallion is its ring and what touches it
FRAME_DIFF = 30        # levels (any channel) past which a regular card's pixel off its art window is not its frame
NEAR = 12              # px round the medallion where what the peers share, or what stands out from the blank frame
NEAR_DIFF = 16         # by this much (its silver border's noise: 0-11), is its too: a hair's tip over the border
# A pixel close round it (SEMI_REACH px) that differs from the peers by under SEMI of what the art round it differs by
# (read ART_RING px out from it) is drawn half see-through over the art: Marnie's ribbons.
SEMI, SEMI_REACH, ART_RING = 0.6, 16, (10, 40)
CLOSE = 6              # px: notches this narrow in its outline (between hair tips) are closed
GROW = 3               # px round the medallion taken off with it: its anti-aliased rim
# An ex's frame round the medallion, voted for by Double Rare ex of the same frame without one (Destined Rivals and
# Ascended Heroes, Mega and Tera ex aside): their bar (its tip under the ring), the border beside it.
EX_FRAME_POOL = ("sv10-003", "sv10-023", "sv10-025", "sv10-065", "sv10-066", "sv10-069", "sv10-101", "me02.5-048",
                 "me02.5-058", "me02.5-084", "me02.5-107", "me02.5-114", "me02.5-139", "me02.5-142", "me02.5-145",
                 "me02.5-149", "me02.5-167")
VOTE_SAME = 8          # levels (any channel) within which two of them show the same colour
EX_SHARE = 0.4         # share of them under which what they show is their art, not the frame (the bar shows on ~2/3)
EX_BORDER_X = 710      # x where an ex's border down the card's right begins
EX_REGISTER = 2        # px the voted frame is moved, at most, to lie on the print (a Journey Together ex: 1 lower)
# The blank frame is set under the medallion where it is the print's round it: its pixels RING px out from the hole,
# outside the art window, must differ from the print's by under AGREE levels, AGREE_SHARE of them.
RING = (4, 14)
AGREE, AGREE_SHARE, AGREE_MIN = 12.0, 0.8, 200
PLATE_FLAT = 6.0       # spread of a plate round a hole under which the hole takes its median (else LaMa)
MEMO = 8               # prints kept in memory

TRAINER = re.compile(r"(.+?)['’]s ")
_memo = collections.OrderedDict()    # (card id, print digest) -> RGBA uint8 without the medallion
_lock = threading.RLock()


def trainer_of(name):
    """The Trainer a Trainer's Pokemon's name names ("Team Rocket's Mewtwo ex" -> "Team Rocket"), or None."""
    m = TRAINER.match(name or "")
    return m[1] if m else None


def named(card_id):
    """Whether the card is a Scarlet & Violet / Mega Evolution Pokemon named after a Trainer (its TCGdex record)."""
    from . import modern
    if not modern.is_modern(card_id):
        return False
    c = tcg.card(card_id)
    return c.get("category") == "Pokemon" and trainer_of(c.get("name")) is not None


@functools.lru_cache(maxsize=512)
def carries(card_id):
    """Whether the card's print carries a medallion: a Trainer's Pokemon (named) whose print shows the ring."""
    try:
        return named(card_id) and find(tcg.printed(card_id)) is not None
    except (ValueError, cache.DownloadError):
        return False


def keeps(card):
    """Whether a card dict (modern.read_card's, edited) keeps its medallion on: its "medallion" (default on)."""
    return card.get("medallion", True) is not False


def off(rgba, card_id, card):
    """The print rgba without the medallion when the card takes it off (keeps), else rgba as it is."""
    return rgba if keeps(card) or not carries(card_id) else taken_off(card_id, rgba)


# ---------------------------------------------------------------- the ring
def _shift(img, dx, dy):
    """img moved dx px right and dy down; what it uncovers repeats its edge."""
    return retype._shift(img, dx, dy) if dx or dy else img


def look():
    """The ring as the prints set it (cached): {"ring": bool HxW, its bezel's pixels; "rgb": RGB HxWx3}: what
    RING_POOL's prints share in RING_BOX."""
    out = cache.path("assets", f"medallion-v{VERSION}", "look.npz")
    if out.exists():
        with np.load(out) as f:
            return {k: f[k] for k in f.files}
    x0, y0, x1, y1 = RING_BOX
    stack = np.stack([tcg.printed(c)[y0:y1, x0:x1, :3] for c in RING_POOL]).astype(np.float32)
    rgb = np.median(stack, axis=0)
    share = (np.abs(stack - rgb).max(axis=-1) < RING_SAME).mean(axis=0)
    ring = np.zeros((H, W), bool)
    ring[y0:y1, x0:x1] = share >= RING_SHARE
    full = np.zeros((H, W, 3), np.float32)
    full[y0:y1, x0:x1] = rgb
    if ring.sum() < 500:
        raise ValueError("Trainer's medallion: its pool of prints share no ring (are they TCG Live's? set "
                         "SVRESTYLE_TCGLIVE)")
    found = {"ring": ring, "rgb": full}
    np.savez_compressed(out, **found)
    return found


def find(rgb):
    """Where a print (RGB(A) HxW) shows the ring: (dx, dy) it lies off CENTRE, or None."""
    lk = look()
    ys, xs = np.nonzero(lk["ring"])
    want = lk["rgb"][ys, xs]
    best = None
    for dy in range(-SHIFT, SHIFT + 1):
        for dx in range(-SHIFT, SHIFT + 1):
            err = float(np.sqrt(((rgb[ys + dy, xs + dx, :3] - want) ** 2).mean()))
            if best is None or err < best[0] - 1e-9 or (abs(err - best[0]) < 1e-9 and abs(dx) + abs(dy) < best[1]):
                best = (err, abs(dx) + abs(dy), dx, dy)
    return (best[2], best[3]) if best[0] < MATCH else None


def _disc(x, y, r):
    yy, xx = np.mgrid[:H, :W]
    return np.hypot(xx - x, yy - y) < r


def _box(box, dx=0, dy=0):
    x0, y0, x1, y1 = box
    out = np.zeros((H, W), bool)
    out[max(y0 + dy, 0):min(y1 + dy, H), max(x0 + dx, 0):min(x1 + dx, W)] = True
    return out


@functools.lru_cache(maxsize=4)
def _hull(dx, dy):
    """The ring's convex hull: the ring and the portrait inside it (the head covers the ring's top, so the ring alone
    encloses nothing), the medallion's on every print."""
    ys, xs = np.nonzero(look()["ring"])
    out = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(np.stack([xs + dx, ys + dy], axis=1).astype(np.int32)), 1)
    return out > 0


# ---------------------------------------------------------------- its shape
def _portrait(rgb, at):
    x, y, r = PORTRAIT
    return rgb[_disc(x + at[0], y + at[1], r), :3]


def _art(rgb):
    x0, y0, x1, y1 = ART_FAR
    return rgb[y0:y1, x0:x1, :3]


def _rms(a, b):
    return float(np.sqrt(((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2).mean()))


def _number(local_id):
    m = re.fullmatch(r"0*(\d+)", str(local_id or ""))
    return int(m[1]) if m else None


def candidates(card_id, trainer):
    """Ids of Scarlet & Violet / Mega Evolution cards named after the Trainer, the card's own set first, then the
    others newest first; a set's secret rares (numbered past its official count: full arts) left out."""
    from . import modern
    own = card_id.rpartition("-")[0]
    try:
        others = [s["id"] for s in tcg.sets() if s["id"] != own]
    except cache.DownloadError:
        others = []
    for set_id in [own] + others:
        if not modern.is_modern(f"{set_id}-1"):
            continue
        try:
            info = tcg.set_info(set_id)
        except (ValueError, cache.DownloadError):
            continue
        official = (info.get("cardCount") or {}).get("official") or 0
        for brief in info.get("cards") or []:
            n = _number(brief.get("localId"))
            if brief.get("id") == card_id or trainer_of(brief.get("name")) != trainer:
                continue
            if official and n is not None and n > official:
                continue
            yield brief["id"]


def _ring_err(rgb, dx, dy):
    lk = look()
    ys, xs = np.nonzero(lk["ring"])
    return float(((rgb[ys + dy, xs + dx, :3] - lk["rgb"][ys, xs]) ** 2).mean())


def subpixel(rgb, at):
    """(x, y): where the print's ring lies off CENTRE to a fraction of a pixel (the vertex of the ring's match round
    `at`, find's whole pixels, along each axis)."""
    dx, dy = at
    e0 = _ring_err(rgb, dx, dy)

    def vertex(before, after):
        den = before - 2 * e0 + after
        return float(np.clip(0.5 * (before - after) / den, -0.5, 0.5)) if den > 1e-6 else 0.0

    return (dx + vertex(_ring_err(rgb, dx - 1, dy), _ring_err(rgb, dx + 1, dy)),
            dy + vertex(_ring_err(rgb, dx, dy - 1), _ring_err(rgb, dx, dy + 1)))


def _moved(img, sx, sy):
    """img's RGB moved sx px right and sy down (fractions too), its edges repeated."""
    m = np.float32([[1, 0, sx], [0, 1, sy]])
    return cv2.warpAffine(np.ascontiguousarray(img[..., :3], np.float32), m, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def peers(card_id, rgb, at):
    """Other prints of the card's portrait, its art not theirs, each moved onto the print (RGB HxWx3): the closest
    portraits first, at most PEERS. The card's own set comes first, and the search ends at PEERS of the same render
    (TIGHT): another set's print of the portrait is a render a little off this one."""
    trainer = trainer_of(tcg.card(card_id).get("name"))
    x, y, r = PORTRAIT
    disc = _disc(x + at[0], y + at[1], r)
    mine, art = rgb[disc, :3], _art(rgb)
    fx, fy = subpixel(rgb, at)
    own, found = card_id.rpartition("-")[0], []
    for other in candidates(card_id, trainer):
        if other.rpartition("-")[0] != own and sum(f < TIGHT for f, _, _ in found) >= OWN_SET_ENOUGH:
            break
        try:
            img = tcg.printed(other)
        except (ValueError, cache.DownloadError):
            continue
        where = find(img)
        if where is None or _rms(_art(img), art) < SAME_ART:
            continue
        qx, qy = subpixel(img, where)
        moved = _moved(img, fx - qx, fy - qy)
        far = _rms(moved[disc], mine)
        if far < SAME_PORTRAIT:
            found.append((far, len(found), moved))
        if sum(f < TIGHT for f, _, _ in found) >= PEERS:
            break
    return [m for _, _, m in sorted(found, key=lambda f: f[:2])[:PEERS]]


def _blank(card_id, rgb):
    """A regular card's blank frame (meframe.template of its type) and art window (bool HxW), moved onto the print."""
    tpl = meframe.template(tcg.card(card_id)["types"][0])
    dx, dy = retype.offset(np.asarray(rgb[..., :3], np.float32), tpl[..., :3])
    x0, y0, x1, y1 = meframe.ART
    return _shift(tpl, dx, dy), _box((x0, y0, x1, y1), dx, dy)


def _touching(mask, core, connectivity):
    """mask's parts that touch core."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
    hit = np.unique(labels[core & mask])
    return np.isin(labels, hit[hit > 0])


def _shape(card_id, rgb, at):
    dx, dy = at
    hull = _hull(dx, dy)
    core = _disc(CENTRE[0] + dx, CENTRE[1] + dy, CORE)
    zone = _box(ZONE, dx, dy)
    # the head reaches out above the ring: below the window's foot what the peers share is the ring's only where it
    # touches the medallion (a panel the peers print in its colours is not)
    above = _box((0, 0, W, HEAD_FOOT), dx, dy)
    found = peers(card_id, rgb, at)
    x0, y0, x1, y1 = BOX
    diffs = np.stack([np.abs(rgb[y0:y1, x0:x1, :3] - moved[y0:y1, x0:x1]).max(axis=-1) for moved in found]) \
        if found else None
    if found:
        need = max(1, int(np.ceil(QUORUM * len(found) - 1e-9)))
        shared = np.zeros((H, W), bool)
        shared[y0:y1, x0:x1] = (diffs < SHARED).sum(axis=0) >= need
    else:
        # no other print of the portrait: what reaches above the ring is not known, so all the room one takes
        warnings.warn(f"{card_id}: no other print of its Trainer's portrait; the medallion is taken off with all the "
                      "room one takes")
        shared = zone & above
    sure, loose, art = shared & above, shared, above
    if not tcg.card(card_id).get("name", "").endswith(" ex"):
        # a regular card: the peers share its frame too, so off the art window the medallion is what stands out from
        # the blank frame (lines a pixel wide along its edges are the print's registration, unless they touch it)
        tpl, window = _blank(card_id, rgb)
        differ = np.abs(rgb[..., :3] - tpl[..., :3]).max(axis=-1)
        opened = cv2.morphologyEx((~window & (differ > FRAME_DIFF)).astype(np.uint8), cv2.MORPH_OPEN,
                                  np.ones((3, 3), np.uint8)) > 0
        sure = (sure & window) | opened
        loose = (shared & window) | (~window & (differ > NEAR_DIFF))
        art = window
    main = _touching((sure | hull) & zone, core, 8)
    main |= _touching(loose & dilate(main, NEAR) & zone, main, 8)
    if diffs is not None and len(found) >= 2:
        main |= _touching(_see_through(diffs, main, art & dilate(main, SEMI_REACH) & zone), main, 8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CLOSE + 1,) * 2)
    main = cv2.morphologyEx(main.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    return fill_holes(main) & zone


def _see_through(diffs, main, where):
    """bool HxW: pixels in `where` the medallion draws half see-through over the art: the print differs from its
    peers there (diffs: per peer, levels in BOX) by under SEMI of what the art just round the medallion differs by."""
    x0, y0, x1, y1 = BOX
    d = np.zeros((H, W), np.float32)
    d[y0:y1, x0:x1] = np.median(diffs, axis=0)
    ring = (dilate(main, ART_RING[1]) & ~dilate(main, ART_RING[0]) & _box(BOX)).astype(np.float32)
    weight = cv2.GaussianBlur(ring, (0, 0), ART_RING[1] / 3)
    art = cv2.GaussianBlur(d * ring, (0, 0), ART_RING[1] / 3) / np.maximum(weight, 1e-3)
    return where & (weight > 0.05) & (d < SEMI * art) | (main & where)


def _digest(rgba):
    return hashlib.sha256(np.ascontiguousarray(rgba, np.float32).tobytes()).hexdigest()[:12]


def shape(card_id):
    """bool HxW: the medallion on the card's print (tcg.printed), or None when it carries none. Cached per print."""
    if not carries(card_id):
        return None
    raw = tcg.printed(card_id)
    png = cache.path("assets", f"medallion-v{VERSION}", f"shape-{card_id}-{_digest(raw)}.png")
    if png.exists():
        return np.asarray(Image.open(png)) > 127
    with _lock:
        if not png.exists():
            Image.fromarray((_shape(card_id, raw, find(raw)) * 255).astype(np.uint8)).save(png)
    return np.asarray(Image.open(png)) > 127


def hole(card_id):
    """bool HxW: what is taken off the print with the medallion (its shape and its rim), or None."""
    found = shape(card_id)
    if found is None:
        return None
    dx, dy = find(tcg.printed(card_id))
    return dilate(found, GROW) & _box(ZONE, dx, dy)


# ---------------------------------------------------------------- the print without it
def taken_off(card_id, rgba=None):
    """rgba (float32 RGBA 733x1024: the card's print, tcg.scan, or that print recoloured) without the medallion: the
    frame under it set again, the art under it rebuilt. Cached per print; rgba as it is when it carries none."""
    rgba = tcg.scan(card_id) if rgba is None else rgba
    gone = hole(card_id)
    if gone is None:
        return rgba
    key = (card_id, _digest(rgba))
    if key in _memo:
        _memo.move_to_end(key)
        return _memo[key].astype(np.float32)
    png = cache.path("art", f"medallion-v{VERSION}-{card_id}-{key[1]}.png")
    with _lock:
        if png.exists():
            out = load_rgba(png)
        else:
            out, how = _take_off(card_id, np.asarray(rgba, np.float32), gone)
            save_rgba(out, png)
            png.with_suffix(".json").write_text(json.dumps(how))
        _memo[key] = np.clip(out, 0, 255).round().astype(np.uint8)
        while len(_memo) > MEMO:
            _memo.popitem(last=False)
    return _memo[key].astype(np.float32)


def ex_frame():
    """What most ex of the medallion's ex frame (EX_FRAME_POOL) show in BOX: (RGB HxWx3, share HxW: how many of them
    show that colour, 0 outside BOX). Cached."""
    out = cache.path("assets", f"medallion-v{VERSION}", "ex-frame.npz")
    x0, y0, x1, y1 = BOX
    tpl, share = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    if not out.exists():
        stack = np.stack([tcg.printed(c)[y0:y1, x0:x1, :3] for c in EX_FRAME_POOL]).astype(np.float32)
        votes = np.zeros(stack.shape[1:3], np.int32)
        rgb = np.zeros(stack.shape[1:], np.float32)
        for one in stack:                      # each print's colour, counted over the pool; the most shared wins
            n = (np.abs(stack - one).max(axis=-1) < VOTE_SAME).sum(axis=0)
            more = n > votes
            votes[more], rgb[more] = n[more], one[more]
        np.savez_compressed(out, rgb=rgb, share=votes / len(EX_FRAME_POOL))
    with np.load(out) as f:
        tpl[y0:y1, x0:x1], share[y0:y1, x0:x1] = f["rgb"], f["share"]
    return tpl, share


def _on_print(rgba, gone):
    """ex_frame moved onto the print (whole pixels, at most EX_REGISTER): where the frame most of the pool shows round
    the hole is closest to the print's."""
    tpl, share = ex_frame()
    ring = dilate(gone, RING[1]) & ~dilate(gone, RING[0])
    best = None
    for sy in range(-EX_REGISTER, EX_REGISTER + 1):
        for sx in range(-EX_REGISTER, EX_REGISTER + 1):
            t, s = _shift(tpl, sx, sy), _shift(share, sx, sy)
            framed = ring & (s >= 0.5)
            if framed.sum() < AGREE_MIN:
                continue
            err = float(np.median(np.abs(t[framed] - rgba[framed, :3]).max(axis=-1)))
            if best is None or err < best[0] - 1e-9:
                best = (err, t, s)
    return (best[1], best[2]) if best else (tpl, share)


def _ex_frame_on(rgba, gone):
    """An ex's frame under the hole: (RGB HxWx3 the voted frame on the print, bool HxW: the hole's pixels it goes on
    (logo30._follow), bool HxW: the pixels round the hole where the print shows it)."""
    tpl, share = _on_print(rgba, gone)
    share = np.where(share >= EX_SHARE, share, 0)
    take = logo30._follow(rgba, gone, tpl, share)
    shown = (share > 0) & (np.abs(tpl - rgba[..., :3]).max(axis=-1) < logo30.FOLLOW_AGREE) & ~gone
    return tpl, take, shown


def _take_off(card_id, rgba, gone):
    """-> (RGBA without the medallion, how: {"frame": "blank" | "ex" | None, "rebuilt": px LaMa rebuilt})."""
    out = rgba.copy()
    art, how = gone, None
    if tcg.card(card_id).get("name", "").endswith(" ex"):
        tpl, take, _ = _ex_frame_on(rgba, gone)
        if take.any():
            out[take, :3] = tpl[take]
            art, how = gone & ~take, "ex"
    else:
        tpl, window = _blank(card_id, rgba)
        frame = gone & ~window
        ring = dilate(gone, RING[1]) & ~dilate(gone, RING[0]) & ~window
        differ = np.abs(tpl[..., :3] - rgba[..., :3]).mean(axis=-1)[ring]
        if ring.sum() >= AGREE_MIN and (differ < AGREE).mean() >= AGREE_SHARE:
            out[frame, :3] = tpl[frame, :3]
            art, how = gone & window, "blank"
        else:
            warnings.warn(f"{card_id}: the frame round its Trainer's medallion is not its type's blank frame; LaMa "
                          "rebuilds it all")
    if art.any():
        out = logo30._lama(out, art)
    out[..., 3] = rgba[..., 3]
    return out, {"frame": how, "rebuilt": int(art.sum())}


# ---------------------------------------------------------------- holofoil
def _frame_parts(card_id, gone):
    """(bool HxW: the hole's pixels over the frame, bool HxW: the frame's pixels round it, (x, y): where the border
    down the card's right begins and where the art window ends) on the card's print: a regular card's frame is all but
    its art window, its border right of it; an ex's, where its print shows the voted frame (_ex_frame_on), its border
    from EX_BORDER_X."""
    raw = tcg.printed(card_id)
    if tcg.card(card_id).get("name", "").endswith(" ex"):
        _, take, shown = _ex_frame_on(raw, gone)
        dy = find(raw)[1]
        return take, shown, (EX_BORDER_X, HEAD_FOOT + dy)
    _, window = _blank(card_id, raw)
    return (gone & ~window, ~window & ~gone,
            (int(np.nonzero(window.any(axis=0))[0].max()) + 1, int(np.nonzero(window.any(axis=1))[0].max()) + 1))


def _along(img, gaps, known, axis, sides=(False, True)):
    """img with each gap pixel taken from the nearest known pixel along its column (axis 0) or row (axis 1), looked
    for before it (False: above, left) and after it (True), and what found none."""
    out = img.copy()
    yy, xx = np.mgrid[:H, :W]
    at = (yy, xx)[axis]
    best = np.full((H, W), np.inf, np.float32)
    value = np.zeros((H, W), np.float32)
    for back in sides:
        q = logo30._nearest(~known, axis, back)
        qy = np.clip(q if axis == 0 else yy, 0, H - 1)
        qx = np.clip(q if axis == 1 else xx, 0, W - 1)
        far = np.abs(q - at).astype(np.float32)
        nearer = gaps & (q >= 0) & (far < best)
        best[nearer], value[nearer] = far[nearer], img[qy, qx][nearer]
    filled = gaps & np.isfinite(best)
    out[filled] = value[filled]
    return out, gaps & ~filled


def _nearest(img, gaps, known):
    """img with each gap pixel taken from the nearest known pixel."""
    if not known.any() or not gaps.any():
        return img
    _, labels = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(known)               # the labels number the known pixels in this order
    out = img.copy()
    at = labels[gaps] - 1
    out[gaps] = img[ys[at], xs[at]]
    return out


def plate_off(img, card_id):
    """A white plate of the card's own printing (foil.plate: card space, 0..255) without the medallion: the plates cut
    the portrait out and print the ring dim. Under the medallion's frame part the plate takes the frame's plate beside
    it (the nearest pixel of it); under its art part the plate round it where that is flat (a reverse holo's art
    window), else the plate rebuilt by LaMa, as the art is (a holo's art foil)."""
    gone = hole(card_id)
    if gone is None:
        return img
    out = np.asarray(img, np.float32).copy()
    frame, framed, (border_x, foot) = _frame_parts(card_id, gone)
    if frame.any():
        # the border runs down the card (its plate's bands on along their columns: from above beside the art window,
        # from below beside the bar and panel), the bar and the panel across it
        border, upper = np.zeros((H, W), bool), np.zeros((H, W), bool)
        border[:, border_x:] = True
        upper[:foot] = True
        out, left = _along(out, frame & border & upper, framed & border, 0, (False,))
        out, low = _along(out, frame & border & ~upper, framed & border, 0, (True,))
        out, more = _along(out, frame & ~border, framed & ~border, 1)
        out = _nearest(out, left | low | more, framed)
    art = gone & ~frame
    if art.any():
        ring = dilate(art, RING[1]) & ~dilate(art, RING[0]) & ~gone & ~framed
        if ring.sum() >= AGREE_MIN and float(out[ring].std()) < PLATE_FLAT:
            out[art] = float(np.median(out[ring]))
        else:
            out = logo30._lama(np.dstack([out, out, out, np.full_like(out, 255)]), art)[..., 0]
    return out
