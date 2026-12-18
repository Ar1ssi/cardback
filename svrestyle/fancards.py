"""Fan-made cards: cards no company printed, drawn by fans in a real card's layout, made addable and editable as the
print they imitate. Neither TCGdex nor TCG Live has them, so each is written here as TCGdex's /cards/<id> would give
it, its words read off its image by hand, and its image is the fan's own, fetched once and checked by its SHA-256.

A fan-made Pokemon-GX (TAG TEAM too) is edited as a GX kept as printed (gxprint.py, gxedit.py): its image is laid on
the 733x1024 scan layout the GX editor measures (the fan cards are made on a template of the real frame: within a
few px of it). Its frame is the fan's own colours, not a real frame's, so a type change swaps its icon alone
(gxprint.ICON_ONLY's way). TCG Live has no printing of it: no holofoil (as tcg.ALT_PRINTS).

To add a card: its record on CARDS, its image's URL and SHA-256 on IMAGES.
"""
import copy

import numpy as np
from PIL import Image

from . import cache

W, H = 733, 1024
VERSION = 1                 # bump when printed() makes its image otherwise (cached)

SETS = {"fan": {"name": "Fan-made", "code": "FAN", "official": 100, "releaseDate": "2019-11-01",
                "serie": {"id": "sm", "name": "Sun & Moon"}}}

CARDS = {
    # RushforTacos's Thanos & Mewtwo-GX (zaba.tv), 54/100: a TAG TEAM on the Unified Minds TAG TEAM layout.
    "fan-54": {"name": "Thanos & Mewtwo GX", "hp": 300, "types": ["Psychic"], "stage": "Basic",
               "suffix": "TAG TEAM-GX", "dexId": [150], "rarity": "Ultra Rare", "illustrator": "RushforTacos",
               "attacks": [{"cost": ["Psychic", "Psychic"], "name": "Soul Gem",
                            "effect": "Move an opponent’s Benched Pokémon and all cards attached to it, to the "
                                      "Lost Zone. Your opponent takes 1 Prize card."},
                           {"cost": ["Psychic", "Psychic", "Colorless"], "name": "Titan Crush",
                            "effect": "Draw 1 card. If it is a {P} Energy, this attack does 100 more damage.",
                            "damage": "100+"},
                           {"cost": ["Psychic"], "name": "Decimation GX",
                            "effect": "Discard half the Energy (rounded down) from each Pokémon. If this Pokémon has "
                                      "a {W}, {R}, {F}, and {L} Energy attached to it (in addition to this attack’s "
                                      "cost), discard (rounded down): half of your opponent’s deck, cards in hand, "
                                      "and Bench, then take half of your remaining Prize cards. (You can’t use more "
                                      "than 1 GX attack in a game.)"}],
               "weaknesses": [{"type": "Lightning", "value": "×2"}], "resistances": [], "retreat": 3},
}
IMAGES = {
    "fan-54": ("https://i.pinimg.com/736x/59/f9/55/59f9555ed405821b8eba2ff42bbd1808.jpg",
               "68d2018c0b1de171de648a341293bd6bfacbbad51deeb6291f4b823d350ddf28"),
}
COMMON = {"category": "Pokemon", "legal": {"standard": False, "expanded": False}, "source": "fan"}


def is_set(set_id):
    return set_id in SETS


def is_card(card_id):
    return isinstance(card_id, str) and card_id in CARDS


def _set_brief(set_id):
    info = SETS[set_id]
    return {"id": set_id, "name": info["name"],
            "cardCount": {"official": info["official"], "total": sum(c.startswith(set_id + "-") for c in CARDS)}}


def card(card_id):
    """The card as TCGdex's /cards/<id> would give it."""
    if card_id not in CARDS:
        raise ValueError(f"no fan-made card {card_id!r} (fancards.CARDS)")
    set_id, local = card_id.rsplit("-", 1)
    rec = {**copy.deepcopy(COMMON), **copy.deepcopy(CARDS[card_id])}
    rec.update(id=card_id, localId=local, set=_set_brief(set_id))
    return rec


def set_info(set_id):
    """The set as TCGdex's /sets/<id> gives it."""
    info = SETS[set_id]
    cards = sorted(c for c in CARDS if c.startswith(set_id + "-"))
    return {**_set_brief(set_id), "releaseDate": info["releaseDate"], "serie": info["serie"],
            "abbreviation": {"official": info["code"]}, "legal": {"standard": False, "expanded": False},
            "cards": [{"id": c, "localId": c.rsplit("-", 1)[1], "name": CARDS[c]["name"]} for c in cards]}


def briefs(set_id):
    return [{"id": c["id"], "localId": c["localId"], "name": c["name"], "thumb": f"/api/original/{c['id']}.png"}
            for c in set_info(set_id)["cards"]]


def printed(card_id):
    """The fan's image as a scan: float32 RGBA 733x1024, the printed card's rounded corners (cached)."""
    from . import tcg
    from .imaging import load_rgba, save_rgba
    dest = cache.path("scans", f"{card_id}-fan-v{VERSION}.png")
    if dest.exists():
        return load_rgba(dest)
    url, sha = IMAGES[card_id]
    raw = cache.path("fan-scans", f"{card_id}{url[url.rfind('.'):]}")
    if not raw.exists() or not cache.sha256(raw) == sha:
        if raw.exists():
            raw.unlink()
        cache.fetch(url, raw, retries=2)
        if cache.sha256(raw) != sha:
            raw.unlink()
            raise ValueError(f"{card_id}: the image at {url} is not the one this card was read from")
    with Image.open(raw) as img:
        rgb = np.asarray(img.convert("RGB").resize((W, H), Image.LANCZOS), np.float32)
    out = np.dstack([rgb, tcg.corner_alpha()]).astype(np.float32)
    save_rgba(out, dest)
    return out
