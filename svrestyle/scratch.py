"""A Trainer made from scratch: your own picture in the art window of a Scarlet & Violet / Mega Evolution Trainer
frame, every word typed in the editor.

The picture is uploaded once (save_image) and kept on the server under SVRESTYLE_CACHE/scratch/<id>.png; the card's
id ("scratch-" and 12 hex digits) names it. The card reads as a blank Item (read_card) and everything else is an edit
like any other card's: name, kind, character, text, HP, Abilities and attacks, illustrator, and the fields a printed
card takes from its set (regulation mark, set code, number, rarity), plus where the picture sits in the window (its
box, dragged and resized in the editor) and how it is scaled (smoothly, or by nearest neighbour). trainer.compose_card sets it as it sets an older Trainer, its art from art() instead of a scan.
"""
import datetime
import io
import secrets

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import cache, edit, trainerframe
from .imaging import load_rgba

W, H = 733, 1024
ID = edit.SCRATCH_ID
ERA = "scratch"
FOLDER = "scratch"
MAX_SIDE = 2400             # px: a picture is kept at most this long a side (the window is 617 x 385)
MIN_SIDE = 8                # px: a picture's shorter side (pixel art may be tiny)
MAX_PIXELS = 60_000_000     # what is decoded at all (Pillow's bomb check is about 179 M)
FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF")
DEFAULT_NAME = "New Trainer"


def is_scratch(card_id):
    return isinstance(card_id, str) and ID.fullmatch(card_id) is not None


def image_path(card_id):
    return cache.where(FOLDER, f"{card_id}.png")


def has_image(card_id):
    return is_scratch(card_id) and image_path(card_id).is_file()


def save_image(data):
    """The uploaded picture (bytes of a PNG, JPEG, WebP, GIF, BMP or TIFF) -> the new card's id. The picture is turned
    upright by its EXIF tag, laid on white where it is transparent, cut to MAX_SIDE and kept as a PNG."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ValueError("image: no picture sent")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt, (w, h) = probe.format, probe.size
            if fmt not in FORMATS:
                raise ValueError(f"image: a {fmt or 'file of unknown'} format; send a PNG, JPEG or WebP picture")
            if w * h > MAX_PIXELS:
                raise ValueError(f"image: {w} x {h} px is too large (at most {MAX_PIXELS // 1_000_000} megapixels)")
            probe.load()
            img = ImageOps.exif_transpose(probe)
            img = img.convert("RGBA")
    except ValueError:
        raise
    except Exception as e:                       # noqa: BLE001 - Pillow raises many kinds on a broken file
        raise ValueError(f"image: not a picture Pillow can read ({e})") from e
    if min(img.size) < MIN_SIDE:
        raise ValueError(f"image: {img.size[0]} x {img.size[1]} px is too small (at least {MIN_SIDE} px a side)")
    flat = Image.new("RGBA", img.size, (255, 255, 255, 255))
    flat.alpha_composite(img)
    img = flat.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    card_id = f"scratch-{secrets.token_hex(6)}"
    img.save(cache.path(FOLDER, f"{card_id}.png"), "PNG", compress_level=6)
    return card_id


def read_card(card_id):
    """The card before any edit: a blank Item in trainer.read_card's shape, the picture covering the window, centred."""
    if not is_scratch(card_id):
        raise SystemExit(f"{card_id!r} is not a card made from scratch")
    if not image_path(card_id).is_file():
        raise SystemExit(f"{card_id}: its picture is not on this server (cards made from scratch keep their picture "
                         f"in {image_path(card_id).parent})")
    return {
        "id": card_id, "kind": "Item", "printed_kind": "Item", "prefix": "", "name": DEFAULT_NAME, "character": "",
        "hp": "", "effect": "", "abilities": [], "attacks": [], "illustrator": "", "reg_mark": "", "set_code": "",
        "number": "", "year": str(datetime.date.today().year), "rarity": "common", "era": ERA,
        "ace": False, "ace_convert": False, "lost_zone": False,
        # made an ACE SPEC (edit "ace_spec"): set on the Scarlet & Violet ACE SPEC frame of its kind with the pink star
        # (ace.convert_card, the picture from art()); off, the rarity typed in the footer ("printed_rarity")
        "ace_spec": False, "printed_rarity": "common",
        "scratch": True, "art_box": cover_box(picture_size(card_id)), "art_smooth": True,
    }


def picture_size(card_id):
    with Image.open(image_path(card_id)) as img:          # (the header only)
        return img.size


_pictures = cache.Recent(256 << 20)          # card id, file key -> the picture (RGB uint8): a drag in the editor
                                             # renders many times


def _picture(card_id):
    path = image_path(card_id)
    key = (card_id, cache.file_key(path))
    held = _pictures.get(key)
    if held is None:
        held = load_rgba(path)[..., :3].astype(np.uint8)
        _pictures.put(key, held, held.nbytes)
    return held


def window_size():
    x0, y0, x1, y1 = trainerframe.ART
    return x1 - x0, y1 - y0


def cover_box(size):
    """[left, top, width, height] in the art window's px (its top left 0, 0): the picture of size (w, h) scaled to
    cover the window, centred - where a new card's picture sits."""
    ww, wh = window_size()
    w, h = size
    k = max(ww / w, wh / h)
    return [round((ww - w * k) / 2, 2), round((wh - h * k) / 2, 2), round(w * k, 2), round(h * k, 2)]


def art(card):
    """RGBA 733x1024: the card's picture in the Gen 9 Trainer window, in its box ("art_box": left, top, width,
    height in the window's px; any size and place, stretched if its shape is not the picture's), white where the box
    leaves the window bare. "art_smooth": false scales by nearest neighbour (sharp pixels), else smoothly."""
    pic = _picture(card["id"])
    ph, pw = pic.shape[:2]
    left, top, bw, bh = card.get("art_box") or cover_box((pw, ph))
    smooth = card.get("art_smooth", True)
    if smooth and (bw < pw or bh < ph):      # area-averaged when it shrinks (a photo is often 3-4 times the window)
        pic = cv2.resize(pic, (max(1, min(pw, round(bw))), max(1, min(ph, round(bh)))), interpolation=cv2.INTER_AREA)
        ph, pw = pic.shape[:2]
    ww, wh = window_size()
    sx, sy = bw / pw, bh / ph
    # pixel centres: source pixel i covers [i, i + 1) and lands on [left + i * sx, left + (i + 1) * sx)
    m = np.array([[sx, 0, left + (sx - 1) / 2], [0, sy, top + (sy - 1) / 2]], np.float32)
    flags = cv2.INTER_LINEAR if smooth else cv2.INTER_NEAREST
    shown = cv2.warpAffine(pic, m, (ww, wh), flags=flags, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=(255, 255, 255))
    out = np.zeros((H, W, 4), np.float32)
    x0, y0, x1, y1 = trainerframe.ART
    out[y0:y1, x0:x1, :3] = shown
    out[..., 3] = 255
    return out


def original_png(card_id):
    """The 'as printed' view of a card made from scratch: its picture as uploaded."""
    return image_path(card_id).read_bytes()
