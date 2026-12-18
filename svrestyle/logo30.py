"""The 30th Celebration's logo (Pikachu's face with "30" on its cheeks): taken off the prints, and set back on a card
that keeps it.

Every card of the 30th Celebration (TCGdex set 30th) prints it but the three RGB Rare Mew: a small logo over the art
window's lower right corner, its top left at x 551 and y 384 on most cards (lower on the Trainers and the illustration
rares, which keep it off their figure; at x 17 on two ex), yellow, or in rainbow stripes on the two Futuristic Rares;
the thirty Pikachu Rares print a big one behind their attack instead. The Classic Collection (30th-c) prints none.

tcg.scan gives a 30th Celebration print with its logo taken off (taken_off), so whatever is made from the print has
none. A card that keeps it ("logo": True, edit.py; the editor's default is False, taken off) gets it back on top when
it is composed (put_back), where and as the print sets it: it is printed over everything else. tcg.printed is the print
as it is.

Taking the small logo off: where the card's blank frame (the regular Mega Evolution frame of its type,
meframe.template; a Trainer's Gen 9 frame of its kind, trainerframe.template) is the print's round the logo, the
frame under the logo is that frame's; the art under it is rebuilt by LaMa, on a crop round it at half size (at full
size LaMa fills a hole this big with a yellow ghost of the logo). An ex (Double Rare) print shows only some of its frame
round the logo, its art running over the bar under it and the border beside it each its own way: the frame is what most
Mega Evolution ex prints show there (ex_frame, a vote), set under the logo where the print shows that same frame just
outside the hole along the same row or column (_follow: the bar runs along rows, the border down columns). A Pikachu Rare
is the regular Lightning frame with the
big logo on its panel: the panel is the blank one, and its abilities and attacks are set again in the print's ink, as
an edit sets them (modern). The holofoil plates cut the small logo out of the foil and make the big one all foil: a card
without it has it taken off its plates too (plate_off).
"""
import collections
import functools
import hashlib
import json
import threading
import warnings

import cv2
import numpy as np

from . import cache, edit, inpaint, meframe, tcg, trainerframe
from .imaging import dilate, fill_holes, load_rgba, save_rgba

W, H = 733, 1024
VERSION = "4"          # bump when taken_off() changes what it makes, so cached prints are made again
SETS = edit.LOGO_SETS
NO_LOGO = ("RGB Rare",)          # TCGdex rarities printed without it
BIG = ("Pikachu Rare",)          # printed with the big logo on the panel
# 30th Celebration prints with the logo at its usual place: its look is what they share there. Regular and ex cards
# of several types, so that the frame round it (one regular frame's silver border is every regular card's) is not.
POOL = ("30th-001", "30th-009", "30th-016", "30th-055", "30th-083", "30th-093",
        "30th-015", "30th-021", "30th-064", "30th-070", "30th-090", "30th-109")
SHAPE_MAX = (140, 180)           # px: the logo's shape is smaller than this (h, w; it is 128 x 168)
POOL_BOX = (530, 360, W, 530)    # x0, y0, x1, y1 round the logo on them
FACE = (640, 470)                # a pixel of its face there
SAME = 1.0                       # spread over the pool (mean of channels) under which a pixel is the logo's
# The Futuristic Rares' rainbow logo: card, and the top left of the logo's shape on it (the shape is the yellow one's).
RAINBOW = (("30th-157", 551, 451), ("30th-158", 551, 411))
RAINBOW_SAME = 3.0               # the two prints' logos differ by at most this (median, levels) where they are the logo
RIM = 2                          # px of the shape's rim left out when matching it (anti-aliased with what is behind)
MATCH = 20.0                     # RMS difference of a print's logo from its look (the prints: 0-8; anything else: 57+)
GROW = 4                         # px round the shape taken off with it: its soft white keyline
CROP, SCALE = 512, 0.5           # LaMa's crop round the hole, and the size it works at
DOWN_GROW = 1                    # px the hole grows by at that size (what the shrink blurs into it)
# The blank frame is used where it is the print's round the hole: its pixels between RING px out from the hole must
# differ from the print's by under AGREE levels, AGREE_SHARE of them (a regular card: about 0.95; ex and full art: 0).
RING = (6, 16)
AGREE, AGREE_SHARE, AGREE_MIN = 10.0, 0.8, 200
BIG_TYPE = "Lightning"           # the Pikachu Rares' frame
BIG_BANDS = 10                   # px along the panel's edges compared with the blank panel before it is used
BIG_AGREE_SHARE = 0.6            # (text may cross them)
# ex prints: the frame round the logo is voted for by Mega Evolution Double Rare ex (plain ones: a trainer's Pokemon
# ex sets its trainer's portrait ring there).
EX_RARITY = "Double rare"
EX_POOL = ("me02-018", "me03-016", "me02-029", "me02.5-058", "me02-036", "me02.5-084", "me04-041", "me02-070",
           "me02.5-145", "me02.5-149", "me04-064", "me03-012", "me04-003", "me05-004", "me02.5-048", "me03-022",
           "me05-016", "me02.5-107", "me02.5-114", "me05-045", "me02.5-139", "me02.5-142", "me03-053", "me04-055",
           "me05-055", "me02.5-167", "me03-062", "me04-073")
VOTE_SAME = 8                    # levels (any channel) within which two prints show the same colour
VOTE_SHARE = 0.2                 # a pixel is the frame's where at least this share of the pool shows its colour
VOTE_MARGIN = 40                 # px round the hole the vote covers
FOLLOW_AGREE = 12                # levels: the print shows the frame just outside the hole
FOLLOW_SAME = 30                 # levels: ... and it is the same piece of frame as under the hole there
MEMO = 8                         # prints kept in memory (each read many times per render)

_memo = collections.OrderedDict()   # card id -> (scan file's (mtime, size), RGBA uint8, where it was)
_plates = collections.OrderedDict()  # (card id, the plate's digest) -> the plate without the logo
_lock = threading.Lock()


def on_set(card_id):
    """Whether the card is of a set whose prints carry the logo (by its id alone)."""
    return isinstance(card_id, str) and card_id.rpartition("-")[0] in SETS


@functools.lru_cache(maxsize=512)
def carries(card_id):
    """Whether the card's print carries the logo: a 30th Celebration card but the RGB Rare Mew."""
    if not on_set(card_id):
        return False
    try:
        return tcg.card(card_id).get("rarity") not in NO_LOGO
    except (ValueError, cache.DownloadError):
        return True                 # the print is looked at instead (taken_off finds none on an RGB Rare)


def tag(card_id):
    """A cache-name suffix for art made from tcg.scan: a carrying card's art is made again without the logo."""
    return f"-logo30v{VERSION}" if carries(card_id) else ""


# ---------------------------------------------------------------- the logo's look
def look():
    """The logo as the prints set it (cached): {"shape": bool hxw, "yellow": RGB hxw, "rainbow": RGB hxw}. The shape
    is what the pool's prints share round FACE (its soft keyline aside, which shows what is behind it)."""
    out = cache.path("assets", f"logo30-v{VERSION}", "look.npz")
    if out.exists():
        with np.load(out) as f:
            return {k: f[k] for k in f.files}
    x0, y0, x1, y1 = POOL_BOX
    stack = np.stack([tcg.printed(c)[y0:y1, x0:x1, :3] for c in POOL])
    spread = stack.std(axis=0).mean(axis=-1)
    _, labels = cv2.connectedComponents((spread < SAME).astype(np.uint8), connectivity=4)
    face = labels[FACE[1] - y0, FACE[0] - x0]
    shape = fill_holes(labels == face) if face else np.zeros_like(spread, bool)
    ys, xs = np.nonzero(shape)
    if not len(ys) or np.ptp(ys) >= SHAPE_MAX[0] or np.ptp(xs) >= SHAPE_MAX[1]:
        raise ValueError("30th Celebration logo: what its pool of prints share round its face is not one logo (are "
                         "they TCG Live's? set SVRESTYLE_TCGLIVE)")
    box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    shape = shape[box]
    yellow = np.median(stack, axis=0)[box]
    h, w = shape.shape
    rainbow = np.stack([tcg.printed(c)[y:y + h, x:x + w, :3] for c, x, y in RAINBOW])
    differ = np.abs(rainbow[0] - rainbow[1]).mean(axis=-1)[shape]
    if np.median(differ) > RAINBOW_SAME:
        raise ValueError("30th Celebration logo: the Futuristic Rares' rainbow logos are not where RAINBOW says")
    found = {"shape": shape, "yellow": yellow.astype(np.float32), "rainbow": rainbow.mean(axis=0).astype(np.float32)}
    np.savez_compressed(out, **found)
    return found


def find(rgb):
    """Where a print (RGB HxWx3) carries the logo: (kind "yellow" | "rainbow", x, y of its shape's top left), or
    None."""
    lk = look()
    core = cv2.erode(lk["shape"].astype(np.uint8), np.ones((2 * RIM + 1,) * 2, np.uint8)) > 0
    mask = np.repeat(core[..., None], 3, axis=-1).astype(np.float32)
    rgb = np.ascontiguousarray(rgb[..., :3], np.float32)
    best = None
    for kind in ("yellow", "rainbow"):
        r = cv2.matchTemplate(rgb, lk[kind], cv2.TM_SQDIFF, mask=mask)
        _, _, (x, y), _ = cv2.minMaxLoc(r)
        err = float(np.sqrt(max(float(r[y, x]), 0.0) / mask.sum()))
        if err < MATCH and (best is None or err < best[0]):
            best = (err, kind, int(x), int(y))
    return best[1:] if best else None


def shape_at(x, y, grow=0):
    """bool HxW: the logo's shape with its top left at (x, y), grown by `grow` px."""
    shape = look()["shape"]
    h, w = shape.shape
    out = np.zeros((H, W), bool)
    ox0, oy0 = max(x, 0), max(y, 0)
    ox1, oy1 = min(x + w, W), min(y + h, H)
    out[oy0:oy1, ox0:ox1] = shape[oy0 - y:oy1 - y, ox0 - x:ox1 - x]
    return dilate(out, grow) if grow else out


def big_zone():
    """x0, y0, x1, y1 of the panel a Pikachu Rare prints its big logo and its abilities and attacks on."""
    from . import modern
    return modern.MOVES_ZONE["regular"]


# ---------------------------------------------------------------- the print without it
def _key(card_id):
    """The scan file's (mtime, size) (tcg.printed made, if it had not)."""
    dest = cache.path("scans", f"{card_id}.png")
    if not dest.exists():
        tcg.printed(card_id)
    st = dest.stat()
    return st.st_mtime_ns, st.st_size


def _remember(card_id, key, img, where):
    _memo[card_id] = (key, np.clip(img, 0, 255).round().astype(np.uint8), where)
    _memo.move_to_end(card_id)
    while len(_memo) > MEMO:
        _memo.popitem(last=False)


def _made(card_id):
    """(RGBA uint8, where) of the print without its logo, made once and cached by the print."""
    key = _key(card_id)
    hit = _memo.get(card_id)
    if hit and hit[0] == key:
        _memo.move_to_end(card_id)
        return hit[1], hit[2]
    with _lock:
        hit = _memo.get(card_id)
        if hit and hit[0] == key:
            return hit[1], hit[2]
        raw = tcg.printed(card_id)
        digest = hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()[:12]
        png = cache.path("art", f"logo30-v{VERSION}-{card_id}-{digest}.png")
        side = png.with_suffix(".json")
        if png.exists() and side.exists():
            img, where = load_rgba(png), json.loads(side.read_text())
        else:
            img, where = _take_off(card_id, raw)
            save_rgba(img, png)
            side.write_text(json.dumps(where))
        _remember(card_id, key, img, where)
        return _memo[card_id][1], where


def taken_off(card_id):
    """The card's print (tcg.printed) with the 30th Celebration logo taken off, float32 RGBA 733x1024; the print as it
    is when it carries none."""
    return _made(card_id)[0].astype(np.float32)


def where(card_id):
    """How the logo was found on the print: {"kind": "yellow" | "rainbow" | "big", "x", "y" (the small one's shape),
    "frame": what was set under it ("type:<type>" | "kind:<kind>": that blank frame; "ex": the voted ex frame; None:
    LaMa alone)}, or None (none found, or the print carries none)."""
    return _made(card_id)[1] if carries(card_id) else None


def _take_off(card_id, raw):
    c = tcg.card(card_id)
    if c.get("rarity") in BIG:
        return _big_off(card_id, raw, c)
    found = find(raw)
    if found is None:
        warnings.warn(f"{card_id}: no 30th Celebration logo found on the print; it is used as it is")
        return raw, None
    kind, x, y = found
    hole = shape_at(x, y, GROW)
    out = raw.copy()
    frame = _frame(c, raw, hole)
    art, name = hole, None
    if frame is not None:
        tpl, region, name = frame
        take = hole & region
        out[take, :3] = tpl[take, :3]
        art = hole & ~region
    elif c.get("rarity") == EX_RARITY:
        tpl, share = ex_frame(hole)
        take = _follow(raw, hole, tpl, share)
        if take.any():
            out[take, :3] = tpl[take]
            art, name = hole & ~take, "ex"
    if art.any():
        out = _lama(out, art)
    return out, {"kind": kind, "x": x, "y": y, "frame": name}


def _blank(name):
    """(the blank frame RGBA, bool HxW: its frame pixels) named by _frame: "type:<type>" | "kind:<Trainer kind>"."""
    what, _, value = name.partition(":")
    if what == "type":
        tpl = meframe.template(value)
        region = np.ones((H, W), bool)
        x0, y0, x1, y1 = meframe.ART
        region[y0:y1, x0:x1] = False
        return tpl, region
    tpl = trainerframe.template(value)
    return tpl, tpl[..., 3] > 250


def _frame(c, raw, hole):
    """The blank frame the print has round the hole: (RGBA, bool HxW: its frame pixels, its name) or None."""
    if c.get("category") == "Pokemon" and (c.get("types") or [None])[0] in meframe.TYPES:
        name = f"type:{c['types'][0]}"
    elif c.get("category") == "Trainer" and c.get("trainerType") in trainerframe.KINDS:
        name = f"kind:{c['trainerType']}"
    else:
        return None
    tpl, region = _blank(name)
    ring = dilate(hole, RING[1]) & ~dilate(hole, RING[0]) & region
    if ring.sum() < AGREE_MIN:
        return None
    differ = np.abs(tpl[..., :3] - raw[..., :3]).mean(axis=-1)[ring]
    if (differ < AGREE).mean() < AGREE_SHARE:
        return None
    return tpl, region, name


def _box(hole):
    """x0, y0, x1, y1: the hole's bounds VOTE_MARGIN px out, on the card."""
    ys, xs = np.nonzero(hole)
    return (max(int(xs.min()) - VOTE_MARGIN, 0), max(int(ys.min()) - VOTE_MARGIN, 0),
            min(int(xs.max()) + 1 + VOTE_MARGIN, W), min(int(ys.max()) + 1 + VOTE_MARGIN, H))


def ex_frame(hole):
    """What most Mega Evolution ex prints (EX_POOL) show round the hole: (RGB HxWx3, share HxW: how many of them show
    that colour, 0 outside the box voted on). Cached per box."""
    x0, y0, x1, y1 = _box(hole)
    out = cache.path("assets", f"logo30-v{VERSION}", f"ex-frame-{x0}-{y0}-{x1}-{y1}.npz")
    tpl, share = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    if out.exists():
        with np.load(out) as f:
            tpl[y0:y1, x0:x1], share[y0:y1, x0:x1] = f["rgb"], f["share"]
        return tpl, share
    stack = np.stack([tcg.printed(c)[y0:y1, x0:x1, :3] for c in EX_POOL]).astype(np.float32)
    votes = np.zeros(stack.shape[1:3], np.int32)
    rgb = np.zeros(stack.shape[1:], np.float32)
    for one in stack:                          # each print's colour, counted over the pool; the most shared wins
        n = (np.abs(stack - one).max(axis=-1) < VOTE_SAME).sum(axis=0)
        more = n > votes
        votes[more], rgb[more] = n[more], one[more]
    np.savez_compressed(out, rgb=rgb, share=votes / len(EX_POOL))
    tpl[y0:y1, x0:x1], share[y0:y1, x0:x1] = rgb, votes / len(EX_POOL)
    return tpl, share


def _nearest(hole, axis, back):
    """Per pixel, the index along `axis` of the nearest pixel outside the hole before it (back: after it); -1: none."""
    n = hole.shape[axis]
    idx = np.arange(n).reshape((-1, 1) if axis == 0 else (1, -1))
    if back:
        at = np.where(~hole, idx, n)
        at = np.flip(np.minimum.accumulate(np.flip(at, axis), axis=axis), axis)
        return np.where(at >= n, -1, at)
    return np.maximum.accumulate(np.where(~hole, idx, -1), axis=axis)


def _follow(raw, hole, tpl, share):
    """bool HxW: the hole's pixels where the voted frame goes on: frame (VOTE_SHARE) that the print shows just outside
    the hole along the same row or column, the same piece of it (FOLLOW_SAME) all the way (a bar crosses the hole)."""
    take = np.zeros((H, W), bool)
    yy, xx = np.mgrid[:H, :W]
    framed = share >= VOTE_SHARE
    for axis in (0, 1):
        for back in (False, True):
            q = _nearest(hole, axis, back)
            qy = np.clip(q if axis == 0 else yy, 0, H - 1)
            qx = np.clip(q if axis == 1 else xx, 0, W - 1)
            shown = np.abs(tpl[qy, qx] - raw[qy, qx, :3]).max(axis=-1) < FOLLOW_AGREE
            same = np.abs(tpl - tpl[qy, qx]).max(axis=-1) < FOLLOW_SAME
            take |= hole & (q >= 0) & framed & framed[qy, qx] & shown & same
    return take


def _lama(rgba, hole):
    """rgba with the hole rebuilt by LaMa, on a CROP-square round it at SCALE (the rest of the card untouched)."""
    ys, xs = np.nonzero(hole)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0 = int(np.clip(cy - CROP // 2, 0, H - CROP))
    x0 = int(np.clip(cx - CROP // 2, 0, W - CROP))
    crop = np.ascontiguousarray(rgba[y0:y0 + CROP, x0:x0 + CROP], np.float32)
    inside = hole[y0:y0 + CROP, x0:x0 + CROP]
    n = round(CROP * SCALE)
    small = cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA)
    gap = dilate(cv2.resize(inside.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA) > 0, DOWN_GROW)
    filled = inpaint.inpaint(small, gap)
    up = cv2.resize(filled[..., :3], (CROP, CROP), interpolation=cv2.INTER_CUBIC)
    out = rgba.copy()
    patch = out[y0:y0 + CROP, x0:x0 + CROP]
    patch[inside, :3] = np.clip(up[inside], 0, 255)
    return out


def _big_off(card_id, raw, c):
    """A Pikachu Rare without its big logo: the panel is the blank Lightning one, and the card's abilities and
    attacks are set on it again in the print's ink."""
    from . import modern, retype
    x0, y0, x1, y1 = big_zone()
    tpl = meframe.template(BIG_TYPE)
    bands = np.zeros((H, W), bool)
    bands[y0:y0 + BIG_BANDS, x0:x1] = bands[y1 - BIG_BANDS:y1, x0:x1] = True
    differ = np.abs(tpl[..., :3] - raw[..., :3]).mean(axis=-1)[bands]
    if (differ < AGREE).mean() < BIG_AGREE_SHARE:
        warnings.warn(f"{card_id}: its panel is not the Lightning frame's; the big 30th Celebration logo is kept")
        return raw, None
    original = modern.read_card(card_id)
    out = raw.copy()
    out[y0:y1, x0:x1, :3] = tpl[y0:y1, x0:x1, :3]
    zone = (x0, y0, x1, y1)
    ink = modern.print_ink(raw, zone, modern.old_text(raw, original)) or (retype.ink(original["type"]), None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # its fit is the print's, as when the block is edited
        modern._moves(out, original, *ink)
    out[..., 3] = raw[..., 3]
    return out, {"kind": "big", "x": x0, "y": y0, "frame": f"type:{BIG_TYPE}"}


# ---------------------------------------------------------------- a card that keeps it
def put_back(canvas, card_id):
    """canvas (the card composed from its print without the logo) with the logo set back on as the print has it: the
    small one over everything (its soft keyline only where the card is still the print), a Pikachu Rare's panel as
    printed when nothing on it is edited (else it stays off, warned)."""
    found = where(card_id)
    if found is None:
        return canvas
    raw, clean = tcg.printed(card_id), taken_off(card_id)
    out = canvas.copy()
    if found["kind"] == "big":
        x0, y0, x1, y1 = big_zone()
        if np.abs(canvas[y0:y1, x0:x1, :3] - clean[y0:y1, x0:x1, :3]).max() < 1:
            out[y0:y1, x0:x1, :3] = raw[y0:y1, x0:x1, :3]
        else:
            warnings.warn(f"{card_id}: a Pikachu Rare whose panel is edited (its abilities, attacks or type) is set "
                          "without its big 30th Celebration logo (the panel is printed over it)")
        return out
    logo = shape_at(found["x"], found["y"], 1)
    rim = shape_at(found["x"], found["y"], GROW) & ~logo
    same = np.abs(canvas[..., :3] - clean[..., :3]).max(axis=-1) < 1
    take = logo | (rim & same)
    out[take, :3] = raw[take, :3]
    return out


def keeps(card):
    """Whether a card dict (read_card's, edited) keeps the logo on: its "logo" (default off)."""
    return bool(card.get("logo"))


# ---------------------------------------------------------------- holofoil
def plate_off(img, card_id):
    """A white plate of the card's own printing (foil.plate: card space, 0..255) without the logo: the small one's
    cut-out takes the frame's plate under its frame part (what the plate shows round it there) and, under its art part,
    the plate rebuilt by LaMa as the art is (a smooth fill from round it draws a star of streaks); the big one's foil
    (all of it) is taken off the panel. Kept per plate (a holofoil render makes the card's plates each time)."""
    found = where(card_id)
    if found is None:
        return img
    out = np.asarray(img, np.float32).copy()
    key = (card_id, hashlib.sha256(np.ascontiguousarray(out).tobytes()).hexdigest()[:16])
    if key in _plates:
        _plates.move_to_end(key)
        return _plates[key].copy()
    if found["kind"] == "big":
        x0, y0, x1, y1 = big_zone()
        out[y0:y1, x0:x1] = 0               # the regular frame's panel is not foil
        return out
    hole = shape_at(found["x"], found["y"], GROW)
    art = hole
    if (found.get("frame") or "").startswith(("type:", "kind:")):
        _, region = _blank(found["frame"])
        frame = hole & region
        ring = dilate(hole, RING[1]) & ~hole & region
        if frame.any() and ring.any():
            out[frame] = np.median(out[ring])
        art = hole & ~region
    if art.any():
        out = _lama(np.dstack([out, out, out, np.full_like(out, 255)]), art)[..., 0]
    _plates[key] = out.copy()
    while len(_plates) > MEMO:
        _plates.popitem(last=False)
    return out
