"""English cards revealed before their set is out: Flowing Fists (me07, out 2027-02-05), the English Aura Seeker (M7).
Neither TCGdex nor TCG Live's card database (livedata.py: card-database-me7 has no rows) has them yet.

Each card is written here as TCGdex's /cards/<id> would give it, its words read off its official English image by hand
(fan sites' transcriptions drift from the print: Serebii's Mega Absol Z ex has its attack's two clauses the other way
round, its Mega Lucario Z ex a typo), its numbers the Japanese print's (the same card: japanese.signature agrees, so
a Japanese card loads as its English print, japanese.twin_of). The image is Serebii's copy of the official one (660x920
JPEG) registered onto the English layout as a Japanese scan is (japanese.register). TCG Live has no foil for them: their
plates are made as a Japanese Double Rare ex's are (japex.plate), from the print and its words where the composers set
them, so an edit cuts its new words in as on any English print (foil.build_modern).

tcg.py asks here only while TCGdex's set list lacks the set. To add a card: its record on CARDS.
"""
import copy
import hashlib

import numpy as np
from PIL import Image

from . import cache

W, H = 733, 1024
VERSION = 1                 # bump when printed() or printings() make their images otherwise (cached)

SETS = {"me07": {"name": "Flowing Fists", "code": "FLO", "official": 80, "releaseDate": "2027-02-05",
                 "serie": {"id": "me", "name": "Mega Evolution"},
                 "image": "https://www.serebii.net/card/flowingfists/{n}.jpg"}}

_MEGA_RULE = "Mega Evolution ex"
CARDS = {
    "me07-031": {"name": "Mega Absol Z ex", "hp": 270, "types": ["Psychic"], "stage": "Basic", "dexId": [359],
                 "attacks": [{"cost": ["Psychic", "Psychic", "Colorless"], "name": "Blood-Red Fear",
                              "effect": "During your opponent's next turn, they can't play any Special Energy or "
                                        "Stadium cards from their hand.", "damage": 160}],
                 "weaknesses": [{"type": "Darkness", "value": "×2"}], "resistances": [{"type": "Fighting",
                                                                                        "value": "-30"}],
                 "retreat": 1, "illustrator": "5ban Graphics"},
    "me07-058": {"name": "Mega Lucario Z ex", "hp": 330, "types": ["Metal"], "stage": "Stage1",
                 "evolveFrom": "Riolu", "dexId": [448],
                 "abilities": [{"type": "Ability", "name": "Aura Seeker",
                                "effect": "Once during your turn, if this Pokémon is in the Active Spot, you may use "
                                          "this Ability. Search your deck for a Supporter card, reveal it, and put "
                                          "it into your hand. Then, shuffle your deck."}],
                 "attacks": [{"cost": ["Metal", "Metal"], "name": "Dancing Fist",
                              "effect": "If your opponent's Active Pokémon is a Pokémon ex, this attack does 120 "
                                        "more damage.", "damage": "120+"}],
                 "weaknesses": [{"type": "Fire", "value": "×2"}], "resistances": [{"type": "Grass", "value": "-30"}],
                 "retreat": 2, "illustrator": "takuyoa"},
    "me07-068": {"name": "Mega Garchomp Z ex", "hp": 360, "types": ["Dragon"], "stage": "Stage2",
                 "evolveFrom": "Gabite", "dexId": [445],
                 "attacks": [{"cost": ["Water", "Fighting"], "name": "Draconic Avenger",
                              "effect": "This attack does 30 damage for each {N} Pokémon in your discard pile.",
                              "damage": "30×"},
                             {"cost": ["Water", "Fighting", "Colorless"], "name": "Sonic Edge",
                              "effect": "This attack's damage isn't affected by any effects on your opponent's Active "
                                        "Pokémon.", "damage": 240}],
                 "weaknesses": [], "resistances": [], "retreat": 1, "illustrator": "aky CG Works"},
}
COMMON = {"category": "Pokemon", "rarity": "Double rare", "regulationMark": "J", "suffix": "EX",
          "legal": {"standard": True, "expanded": True}, "source": "reveal"}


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
        raise ValueError(f"TCGdex has no card {card_id!r} yet, nor is it among the revealed cards (reveals.CARDS)")
    set_id, local = card_id.rsplit("-", 1)
    rec = {**copy.deepcopy(COMMON), **copy.deepcopy(CARDS[card_id])}
    rec.update(id=card_id, localId=local, set=_set_brief(set_id))
    return rec


def set_info(set_id):
    """The set as TCGdex's /sets/<id> gives it: the revealed cards only."""
    info = SETS[set_id]
    cards = sorted(c for c in CARDS if c.startswith(set_id + "-"))
    return {**_set_brief(set_id), "releaseDate": info["releaseDate"], "serie": info["serie"],
            "abbreviation": {"official": info["code"]}, "legal": {"standard": True, "expanded": True},
            "cards": [{"id": c, "localId": c.rsplit("-", 1)[1], "name": CARDS[c]["name"]} for c in cards]}


def briefs(set_id):
    return [{"id": c["id"], "localId": c["localId"], "name": c["name"]} for c in set_info(set_id)["cards"]]


def image_url(card_id):
    set_id, local = card_id.rsplit("-", 1)
    return SETS[set_id]["image"].format(n=int(local))


def printed(card_id):
    """The print: its official image registered onto the English layout, float32 RGBA 733x1024 (cached)."""
    from . import japanese
    from .imaging import load_rgba, save_rgba
    dest = cache.path("scans", f"{card_id}-reveal-v{VERSION}.png")
    if dest.exists():
        return load_rgba(dest)
    raw = cache.path("reveal-scans", f"{card_id}.jpg")
    cache.fetch(image_url(card_id), raw, retries=2)
    with Image.open(raw) as img:
        rgba = np.asarray(img.convert("RGBA"))
    out = japanese.register(rgba, "ex" if CARDS[card_id]["name"].endswith(" ex") else "regular")
    save_rgba(out, dest)
    return out


def print_layers(card_id, scan=None):
    """{kind: coverage} of the print's words where the composers set them: the name bar (the card's own logo:
    modern.card_logo), the abilities and attacks moved onto the print (modern.moves_as_printed), the weakness row, the
    footer (japrint._kept)."""
    from . import compose, japrint, modern
    original = modern.read_card(card_id)
    scan = printed(card_id) if scan is None else scan
    logo = modern.card_logo(scan, original) if original["family"] == "ex" else None
    return japrint.merged(modern._drawn(modern._name, original, logo), modern.moves_as_printed(scan, original),
                          modern._drawn(modern._row, original, compose.WHITE),
                          japrint._kept(japrint.card_dict(card_id)))


def printings(card_id):
    """{"base": record, "reverse": None} as foil.printings gives TCG Live's: the base a plate made here (japex.plate:
    a Double Rare ex's frame and the learnt art plate), saved as its 1024x1024 texture ("_png")."""
    import warnings
    from . import foil, japex, japrint
    if not CARDS[card_id]["name"].endswith(" ex"):
        return {"base": None, "reverse": None}
    path = cache.path("assets", f"reveals-v{VERSION}", f"{card_id}-plate.png")
    if not path.exists():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            front = printed(card_id)
            plate = japex.plate(front, print_layers(card_id, front), japrint.card_dict(card_id))
        Image.fromarray(foil.plate_texture(plate), "L").save(path)
    key = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    shader, material = japrint.SHADERS["ex"]
    return {"base": {"bundle": f"{card_id}-{key}", "manifest": "MaterialManifest", "_s": shader, "_f": material,
                     "_cc": "", "_w": "", "_e": "", "_cf": "", "_png": str(path)}, "reverse": None}
