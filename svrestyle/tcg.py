"""Card data (TCGdex) and card scans.

Scans come from a local Pokemon TCG Live extract when SVRESTYLE_TCGLIVE points at one (the game's 1024x1024 card
fronts, see tcglive_front), else from pokemontcg.io (733x1024), with TCGdex's 600x825 as a last fallback.
"""
import hashlib
import json
import os
import re
import time
import warnings
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from . import cache, edit, fancards, japanese, livedata, reveals

TCGDEX = "https://api.tcgdex.net/v2/en"
W, H = 733, 1024   # every layout constant in this package is measured at this size

# Pokemon TCG Live extract: a folder with cardart/bundles/<set>_en_<NNN> (the game's card bundles) and/or
# WebApp/assets/cards/<set>_<N>.webp (the same fronts, re-encoded).
TCGLIVE = os.environ.get("SVRESTYLE_TCGLIVE")
# A TCG Live front is the 733x1024 card plus 145 px of print bleed left and right, at the pokemontcg.io scale
# (SIFT-matched against pokemontcg.io on Sun & Moon, Sword & Shield, Scarlet & Violet and Mega Evolution cards:
# scale 1.0000, offset 145.0 px, 0.0 px).
BLEED_X = 145
# TCGdex set id -> (TCG Live set, number offset). Other sets map by rule: sv03.5 -> sv3-5, me01 -> me1.
TCGLIVE_SETS = {
    "sma": ("sm11-5", 69),     # Hidden Fates Shiny Vault: SV1 is Hidden Fates 70
    "sm115": ("sm11-5", 0),
    "sm35": ("sm3-5", 0),
    "sm75": ("sm7-5", 0),
    "swshp": ("swshbsp", 0),
    "smp": ("smbsp", 0),
    "svp": ("svbsp", 0),
    "mep": ("mebsp", 0),
    "xyp": ("xybsp", 0),
    "bwp": ("bwbsp", 0),
    "30th": ("me5-5", 0),      # 30th Celebration: 158 cards, the extract's me5-5
}
# Cards no set rule maps: (TCGdex set, card number as TCGdex writes it, leading zeros dropped) -> TCG Live card id.
# The 30th Celebration's three RGB Rare Mew (30th-R, -G, -B) are TCG Live's me5-5m_1..3. Its Classic Collection
# (30th-c) is TCG Live's me5-5c in another order: CLASSIC_30TH holds TCG Live's number for TCGdex's 001..030, matched by
# name. TCGdex's data cannot tell the two halves of Darkrai & Cresselia LEGEND (019, 020) apart: they are taken in
# number order (me5-5c_16 prints number 99, _17 prints 100).
CLASSIC_30TH = (2, 8, 11, 20, 3, 9, 5, 25, 22, 13, 14, 27, 24, 1, 4, 19, 23, 15, 16, 17, 18, 12, 21, 6, 10, 28, 29,
                26, 7, 30)
TCGLIVE_CARDS = {("30th", "R"): "me5-5m_1", ("30th", "G"): "me5-5m_2", ("30th", "B"): "me5-5m_3",
                 **{("30th-c", str(i)): f"me5-5c_{n}" for i, n in enumerate(CLASSIC_30TH, 1)}}
# Classic Collection reprints (Celebrations', the 30th Celebration's) print each card in its first frame: not a Gen 9
# card although the set is, and not restyled (the composers refuse it: restyle the card it reprints).
CLASSIC_SETS = ("cel25cc", "30th-c")
# TCGdex Shiny Vault subset ids that no letter rule reads: -> (pokemontcg.io set, TCG Live set, number offset).
# Shining Fates' 122 Shiny Vault cards (SV001..SV122) follow its 73 cards in TCG Live (swsh4-5_74 is SV001, Rowlet).
SUBSETS = {"swsh4.5sv": ("swsh45sv", "swsh4-5", 73)}
# pokemontcg.io ids of the half sets that drop the "pt5" ("sv3pt5", "swsh12pt5" keep it): Sun & Moon and early Sword & Shield
HALF_SETS = {"sm3.5": "sm35", "sm7.5": "sm75", "swsh3.5": "swsh35", "swsh4.5": "swsh45"}
# Sets released as a pair under one number: TCGdex suffixes the number (sv10.5b), pokemontcg.io and TCG Live prefix the
# series with the mascot's letter (zsv10pt5, zsv10-5: Zekrom's Black Bolt; Reshiram's White Flare).
PAIRED_SETS = {"sv10.5b": "z", "sv10.5w": "r"}
# Radiant Collections number apart from their set (bw11-RC20 is not bw11-20): no TCG Live id is known for them.
SUBSET_PREFIXES = ("RC",)
# Prints neither TCGdex nor TCG Live has, with the words of a card TCGdex does have: id -> (that card, the print's
# rarity). The record is that card's with this id, number and rarity and no TCGdex image; the scan is pokemontcg.io's.
# Guardians Rising's shiny Metagross-GX, 157a/145: the secret rare 157's text (rarity named as TCGdex names Hidden Fates'
# shiny GX prints).
ALT_PRINTS = {"sm2-157a": ("sm2-157", "Shiny rare")}


def own_print(card_id):
    """Whether the card is a print TCG Live has no printing of, whose image is its own: a print TCGdex lacks
    (ALT_PRINTS) or a fan-made card (fancards.py). No TCG Live id, front or holofoil."""
    return card_id in ALT_PRINTS or fancards.is_card(card_id)
CORNER_REF = "sv03-135"   # its pokemontcg.io scan's alpha gives TCG Live fronts the printed card's rounded corners
# Card search. TCGdex also lists TCG Pocket (the phone game), whose sets keep their art under .../tcgp/.
POCKET = "/tcgp/"
POCKET_RARITIES = {"None", "Crown", "One Diamond", "Two Diamond", "Three Diamond", "Four Diamond", "One Star",
                   "Two Star", "Three Star", "One Shiny", "Two Shiny"}
# filter name -> TCGdex card field; each filter is a list of exact values, any of which matches
FIND_FIELDS = {"category": "category", "types": "types", "stage": "stage", "suffix": "suffix",
               "trainerType": "trainerType", "energyType": "energyType", "regulationMark": "regulationMark", "rarity": "rarity", "set": "set.id"}
FIND_CATEGORIES = ("Pokemon", "Trainer", "Energy")
FIND_MAX = 96                                 # most cards one search answer carries


def _local(set_id):
    """Whether the set's card data comes from TCG Live's card database (livedata): a set on livedata.LOCAL_SETS that
    TCGdex does not list yet (or TCGdex cannot be reached and has never been asked)."""
    if not livedata.local_set(set_id):
        return False
    try:
        return all(s["id"] != set_id for s in _all_sets())
    except cache.DownloadError:
        return True


def _revealed(set_id):
    """Whether the set's cards come from reveals.py: a set revealed before it is out that TCGdex does not list yet."""
    if not reveals.is_set(set_id):
        return False
    try:
        return all(s["id"] != set_id for s in _all_sets())
    except cache.DownloadError:
        return True


def _set_of(card_id):
    return card_id.rsplit("-", 1)[0] if isinstance(card_id, str) else ""


# Inline markup some TCGdex text carries (the 30th Celebration's: "<em>(Don't apply Weakness ...)</em>"): taken out,
# as the rest of TCGdex writes it (the composers set reminder text in parentheses in italics themselves).
MARKUP = re.compile(r"</?(?:em|i|b|strong|p)>")      # <p>: Delta Reign's Azurill, me06-080 / me06-115
# TCGdex writes some energy in text as HTML (Delta Reign's Mega Rayquaza ex, me06-084: '<span class="energy-symbol
# Fire" title="Fire">Fire</span> Energy'): the prints set the type's symbol, {R}.
SYMBOL_SPAN = re.compile(r'<span[^>]*class="energy-symbol\s+(\w+)"[^>]*>.*?</span>', re.S)
SYMBOLS = {"Grass": "G", "Fire": "R", "Water": "W", "Lightning": "L", "Psychic": "P", "Fighting": "F",
           "Darkness": "D", "Metal": "M", "Fairy": "Y", "Dragon": "N", "Colorless": "C"}


RESISTANCE_DEFAULT = "-30"     # every resistance is -30 whatever era printed it (TCGdex has -10 / -20 / -30 by era)


def card(card_id):
    """The card's record, its resistance values all RESISTANCE_DEFAULT (an edit can still set another value)."""
    data = _card(card_id)
    if data.get("resistances"):
        data = {**data, "resistances": [{**r, "value": RESISTANCE_DEFAULT} if isinstance(r, dict) and r.get("value") else r
                                        for r in data["resistances"]]}
    return data


def as_printed(card_id):
    """The card's record as its print shows it: its resistance the one its era printed (-10 / -20 / -30), not
    RESISTANCE_DEFAULT. For what is read off a print kept as printed (gxedit.as_printed: a Sun & Moon GX prints -20,
    which an edit to -30 must set again). Not to be changed: it may be the cached record itself."""
    return _card(card_id)


def _card(card_id):
    if japanese.is_japanese(card_id):          # a Japanese card: its English record (japanese.py)
        return japanese.card(card_id)
    if _local(_set_of(card_id)):
        return livedata.card(card_id)
    if _revealed(_set_of(card_id)) and reveals.is_card(card_id):   # revealed before its set is out (reveals.py)
        return reveals.card(card_id)
    if fancards.is_card(card_id):              # a fan-made card (fancards.py)
        return fancards.card(card_id)
    if card_id in ALT_PRINTS:
        base, rarity = ALT_PRINTS[card_id]
        data = {k: v for k, v in card(base).items() if k != "image"}     # not the other print's picture
        return {**data, "id": card_id, "localId": card_id.rsplit("-", 1)[1], "rarity": rarity}
    data = cache.fetch_json(f"{TCGDEX}/cards/{card_id}", cache.path("data", f"{card_id}.json"))
    if not data.get("id"):
        raise ValueError(f"TCGdex has no card {card_id!r}")
    return _plain(data)


def _plain(data):
    """The card record with MARKUP taken out of its texts (effects, ability and attack names and effects)."""
    clean = lambda s: MARKUP.sub("", SYMBOL_SPAN.sub(lambda m: "{" + SYMBOLS.get(m[1], m[1][:1]) + "}", s))         if isinstance(s, str) else s
    for key in ("effect", "description"):
        if key in data:
            data[key] = clean(data[key])
    for key in ("abilities", "attacks"):
        for block in data.get(key) or []:
            if isinstance(block, dict):
                for k in ("name", "effect"):
                    if k in block:
                        block[k] = clean(block[k])
    return data


def set_info(set_id):
    if japanese.is_japanese(set_id):
        return japanese.set_info(set_id)
    if _local(set_id):
        return livedata.set_info(set_id)
    if _revealed(set_id):
        return reveals.set_info(set_id)
    if fancards.is_set(set_id):
        return fancards.set_info(set_id)
    return cache.fetch_json(f"{TCGDEX}/sets/{set_id}", cache.path("data", f"set-{set_id}.json"))


def search(field, value):
    """TCGdex card briefs whose `field` equals value (cached)."""
    value = value.replace("’", "'")          # TCGdex writes a straight apostrophe (Farfetch'd)
    slug = re.sub(r"[^\w-]+", "_", value)
    hits = cache.fetch_json(f"{TCGDEX}/cards?{field}=eq:{quote(value)}",
                            cache.path("data", f"search-{field}-{slug}.json")) or []
    if field == "name":                      # the newest cards first, as TCGdex lists the sets
        hits = [b for b in _local_briefs() if b["name"] == value] + hits
    return hits


def _local_briefs():
    """Card briefs of the sets TCG Live's card database stands in for, and of revealed sets (reveals.py), newest
    first."""
    revealed = [b for set_id in reversed(reveals.SETS) if _revealed(set_id) for b in reveals.briefs(set_id)]
    return revealed + [b for set_id in reversed(livedata.LOCAL_SETS) if _local(set_id)
                       for b in livedata.briefs(set_id)]


def _fresh_json(url, name, days=1):
    """cache.fetch_json that asks TCGdex again once the saved answer is `days` old (new sets and cards come out); the
    old answer stands in when TCGdex cannot be reached."""
    dest = cache.path("data", name)
    old = None
    if dest.exists() and time.time() - dest.stat().st_mtime > days * 86400:
        old = dest.read_bytes()
        dest.unlink()
    try:
        return cache.fetch_json(url, dest)
    except cache.DownloadError:
        if old is None:
            raise
        dest.write_bytes(old)
        return json.loads(old)


def _all_sets():
    return _fresh_json(f"{TCGDEX}/sets", "sets.json")


def _pocket(set_brief):
    return POCKET in set_brief.get("logo", "") + set_brief.get("symbol", "")


def sets():
    """The sets with real cards the editor takes, newest first (TCG Pocket's left out): [{"id", "name"}]."""
    local = [{"id": s, "name": livedata.LOCAL_SETS[s]["name"]} for s in reversed(livedata.LOCAL_SETS)
             if _local(s) and livedata.briefs(s)]
    return local + [{"id": s["id"], "name": s["name"]} for s in reversed(_all_sets())
                    if not _pocket(s) and edit.valid_card_id(f"{s['id']}-1")]         + [{"id": s, "name": info["name"]} for s, info in fancards.SETS.items()]


def rarities():
    return [r for r in _fresh_json(f"{TCGDEX}/rarities", "rarities.json") if r not in POCKET_RARITIES]


def _natural(local_id):
    """Sort key for card numbers: 9 before 10, 099 before SV01."""
    return [int(t) if i % 2 else t for i, t in enumerate(re.split(r"(\d+)", local_id))]


def find(name="", filters=None, offset=0, limit=48):
    """Cards of a TCGdex search, newest set first: {"total": n, "cards": [one page of {id, name, localId, set, thumb}]}.
    name: part of the card's name. filters: FIND_FIELDS keys, each a list of exact values (any matches), and "hpMin" /
    "hpMax". Pokemon, Trainer and Energy cards only, TCG Pocket's left out, and the cards whose id the editor takes (edit.CARD_ID:
    not 2011bw-1)."""
    filters = filters or {}
    if not isinstance(filters, dict) or not isinstance(name or "", str):
        raise ValueError("search: a name and a dict of filters")
    name = (name or "").strip().replace("’", "'")
    query = [f"name={quote(name)}"] if name else []
    for key, field in FIND_FIELDS.items():
        values = filters.get(key) or []
        if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
            raise ValueError(f"{key}: a list of names")
        if key == "category" and set(values) - set(FIND_CATEGORIES):
            raise ValueError(f"category: one of {', '.join(FIND_CATEGORIES)}")
        if values:
            query.append(f"{field}=eq:" + "%7C".join(quote(v, safe="") for v in values))
    for key, op in (("hpMin", "gte"), ("hpMax", "lte")):
        hp = filters.get(key)
        if hp is None:
            continue
        if not isinstance(hp, int) or isinstance(hp, bool) or not 0 <= hp <= 1000:
            raise ValueError(f"{key}: a number from 0 to 1000")
        query.append(f"hp={op}:{hp}")
    if not query:
        raise ValueError("Type a name or pick a filter")
    if not filters.get("category"):
        query.append("category=eq:" + "%7C".join(FIND_CATEGORIES))
    url = f"{TCGDEX}/cards?" + "&".join(query)
    briefs = _fresh_json(url, f"find-{hashlib.sha1(url.encode()).hexdigest()[:16]}.json") or []

    listed = _all_sets()
    order = {s["id"]: i for i, s in enumerate(listed)}
    names = {s["id"]: s["name"] for s in listed}
    for i, set_id in enumerate(livedata.LOCAL_SETS):      # sets TCGdex lacks yet: newer than any it lists
        if _local(set_id):
            order[set_id], names[set_id] = len(listed) + i, livedata.LOCAL_SETS[set_id]["name"]
            briefs = [{**b, "thumb": f"/api/original/{b['id']}.png"} for b in livedata.briefs(set_id)
                      if _local_match(livedata.card(b["id"]), name, filters)] + briefs
    for alt in ALT_PRINTS:                                # prints TCGdex does not list: found as it would find them
        if _set_of(alt) not in order:
            continue
        try:
            c = card(alt)
        except (ValueError, cache.DownloadError):
            continue
        if alt not in {b["id"] for b in briefs} and _local_match(c, name, filters):
            briefs.append({"id": alt, "name": c.get("name", ""), "localId": c["localId"]})
    for i, set_id in enumerate(fancards.SETS):           # fan-made cards: after every real set
        order[set_id], names[set_id] = -1 - i, fancards.SETS[set_id]["name"]
        briefs += [b for b in fancards.briefs(set_id) if _local_match(fancards.card(b["id"]), name, filters)]
    pocket = {s["id"] for s in listed if _pocket(s)}
    hits = []
    for b in briefs:
        set_id = b["id"].rsplit("-", 1)[0]
        if edit.valid_card_id(b["id"]) and set_id not in pocket and POCKET not in b.get("image", ""):
            hits.append((-order.get(set_id, -1), _natural(b.get("localId", "")), b, set_id))
    hits.sort(key=lambda h: h[:2])
    offset, limit = max(int(offset), 0), min(max(int(limit), 1), FIND_MAX)
    return {"total": len(hits), "cards": [
        {"id": b["id"], "name": b.get("name", ""), "localId": b.get("localId", ""), "set": names.get(set_id, set_id),
         "thumb": b.get("thumb") or (f"{b['image']}/low.webp" if b.get("image") else _ptcgio_thumb(b["id"]))}
        for _, _, b, set_id in hits[offset:offset + limit]]}


def _ptcgio_thumb(card_id):
    """pokemontcg.io's small card picture, for cards TCGdex has no image of (Shining Legends, Shining Fates' Shiny
    Vault); "" when the id maps to none."""
    try:
        return f"https://images.pokemontcg.io/{pokemontcg_id(card_id)}.png"
    except ValueError:
        return ""


def _local_match(c, name, filters):
    """Whether a card of TCG Live's card database answers a search as TCGdex would: name a part of the card's name
    (any case), each filter one of its values, hpMin / hpMax around its HP, and a Pokemon, Trainer or Energy."""
    if name and name.lower() not in c.get("name", "").replace("’", "'").lower():
        return False
    for key, field in FIND_FIELDS.items():
        values = filters.get(key) or (list(FIND_CATEGORIES) if key == "category" else [])
        if not values:
            continue
        have = c.get("set", {}).get("id") if field == "set.id" else c.get(field)
        if not set(have if isinstance(have, list) else [have]) & set(values):
            return False
    hp = c.get("hp")
    if filters.get("hpMin") is not None and not (isinstance(hp, int) and hp >= filters["hpMin"]):
        return False
    if filters.get("hpMax") is not None and not (isinstance(hp, int) and hp <= filters["hpMax"]):
        return False
    return True


def _split(card_id):
    """TCGdex id -> (series, set number, ".5" or None, card number), with a paired set's letter on the series:
    sv03.5-065 -> ("sv", "3", ".5", "65"), sv10.5b-001 -> ("zsv", "10", ".5", "1")."""
    m = re.fullmatch(r"([a-z]+|30th(?:-c)?)0*(\d*)(\.5)?([a-z]?)-0*(\w+)", card_id)
    if not m:
        raise ValueError(f"unexpected card id {card_id!r}")
    prefix, num, half, pair, local = m.groups()
    if pair:
        set_id = card_id.split("-", 1)[0]
        if set_id not in PAIRED_SETS:
            raise ValueError(f"unexpected card id {card_id!r}")
        prefix = PAIRED_SETS[set_id] + prefix
    return prefix, num, half, local


def pokemontcg_id(card_id):
    """TCGdex id -> pokemontcg.io image path: swsh6-099 -> swsh6/99, sv03.5-065 -> sv3pt5/65, sma-SV33 -> sma/SV33,
    sv10.5b-001 -> zsv10pt5/1."""
    if _set_of(card_id) in SUBSETS:
        return f"{SUBSETS[_set_of(card_id)][0]}/{card_id.rsplit('-', 1)[1]}"
    if _set_of(card_id) in HALF_SETS:
        return f"{HALF_SETS[_set_of(card_id)]}/{card_id.rsplit('-', 1)[1].lstrip('0')}"
    prefix, num, half, local = _split(card_id)
    return f"{prefix}{num}{'pt5' if half else ''}/{local}"


def tcglive_id(card_id):
    """TCGdex id -> TCG Live card id: swsh6-099 -> swsh6_99, sv03.5-065 -> sv3-5_65, sma-SV33 -> sm11-5_102,
    swshp-SWSH055 -> swshbsp_55, me01-054 -> me1_54, sv10.5w-001 -> rsv10-5_1, 30th-R -> me5-5m_1,
    30th-c-001 -> me5-5c_2."""
    set_id, _, local = card_id.rpartition("-")
    if own_print(card_id):
        raise ValueError(f"{card_id}: TCG Live does not have this print")
    if (set_id, local.lstrip("0")) in TCGLIVE_CARDS:
        return TCGLIVE_CARDS[set_id, local.lstrip("0")]
    if _set_of(card_id) in SUBSETS:
        _, set_id, offset = SUBSETS[_set_of(card_id)]
        digits = re.fullmatch(r"[A-Za-z]*0*(\d+)", card_id.rsplit("-", 1)[1])
        if not digits:
            raise ValueError(f"{card_id}: no card number")
        return f"{set_id}_{int(digits.group(1)) + offset}"
    prefix, num, half, local = _split(card_id)
    set_id, offset = TCGLIVE_SETS.get(f"{prefix}{num}", (f"{prefix}{num}{'-5' if half else ''}", 0))
    digits = re.fullmatch(r"[A-Za-z]*0*(\d+)", local)
    if not digits:
        raise ValueError(f"{card_id}: no card number")
    if local.upper().startswith(SUBSET_PREFIXES):
        raise ValueError(f"{card_id}: a sub-set card, numbered apart from its set (no TCG Live id known)")
    return f"{set_id}_{int(digits.group(1)) + offset}"


def tcglive_front(card_id, root=None):
    """The card's 1024x1024 TCG Live front as an RGB PIL image, or None if the extract does not have it.
    Decoded from the game bundle (needs UnityPy) when possible, else read from the web app's .webp copy."""
    root = root or TCGLIVE
    if not root or japanese.is_japanese(card_id) or own_print(card_id):   # TCG Live prints no Japanese card
        return None
    set_id, number = tcglive_id(card_id).rsplit("_", 1)
    bundle = Path(root, "cardart", "bundles", f"{set_id}_en_{int(number):03d}")
    if bundle.exists():
        try:
            import UnityPy
        except ImportError:
            UnityPy = None
        if UnityPy:
            for obj in UnityPy.load(str(bundle)).objects:
                if obj.type.name == "Texture2D" and obj.peek_name() == bundle.name:
                    return obj.read().image.convert("RGB")
    webp = Path(root, "WebApp", "assets", "cards", f"{set_id}_{number}.webp")
    if webp.exists():
        return Image.open(webp).convert("RGB")
    return None


def _web_scan(card_id, dest):
    try:
        cache.fetch(f"https://images.pokemontcg.io/{pokemontcg_id(card_id)}_hires.png", dest)
    except cache.DownloadError:
        base = card(card_id).get("image")
        if not base:
            raise
        warnings.warn(f"{card_id}: no 733x1024 scan, using TCGdex's 600x825 (softer result)")
        cache.fetch(f"{base}/high.png", dest)


def _open(dest):
    img = Image.open(dest).convert("RGBA")
    if img.size != (W, H):
        img = img.resize((W, H), Image.LANCZOS)
    return img


def corner_alpha():
    """HxW float32 0..255: the printed card's rounded corners (CORNER_REF's pokemontcg.io scan's alpha)."""
    corners = cache.path("web-scans", f"{CORNER_REF}.png")
    if not corners.exists():
        _web_scan(CORNER_REF, corners)
    return np.asarray(_open(corners).getchannel("A")).astype(np.float32)


def _tcglive_scan(card_id, dest):
    """Crop the TCG Live front to the card and give it rounded corners. False if the extract lacks the card."""
    try:
        live_id = tcglive_id(card_id)
    except ValueError as e:                   # xy10-111a, bw11-RC20: no TCG Live id to look for
        warnings.warn(f"{e}: using pokemontcg.io")
        return False
    front = tcglive_front(card_id)
    if front is None:
        warnings.warn(f"{card_id}: not in the TCG Live extract ({live_id}), using pokemontcg.io")
        return False
    if front.size != (1024, 1024):
        front = front.resize((1024, 1024), Image.LANCZOS)
    corners = cache.path("web-scans", f"{CORNER_REF}.png")
    if not corners.exists():
        _web_scan(CORNER_REF, corners)
    rgb = front.crop((BLEED_X, 0, BLEED_X + W, H))
    Image.merge("RGBA", (*rgb.split(), _open(corners).getchannel("A"))).save(dest)
    return True


def _in_extract(card_id):
    """Whether the TCG Live extract holds the card's front (bundle or web app copy), without warning."""
    try:
        set_id, number = tcglive_id(card_id).rsplit("_", 1)
    except ValueError:
        return False
    return Path(TCGLIVE, "cardart", "bundles", f"{set_id}_en_{int(number):03d}").exists() \
        or Path(TCGLIVE, "WebApp", "assets", "cards", f"{set_id}_{number}.webp").exists()


def scan(card_id, expect_sha=None):
    """The card scan as float32 RGBA at 733x1024, as the restyles and edits start from it: the print, but a 30th
    Celebration card's without its logo (logo30.taken_off; a card that keeps it gets it back when composed)."""
    from . import logo30
    if japanese.is_japanese(card_id):
        # a Japanese card: its English twin's print; a Scarlet & Violet or Mega Evolution one's English print (its
        # words set again, japrint.py); an older one's Japanese print, which the restyles take the words off themselves
        twin = japanese.twin_of(card_id)
        if twin:
            return scan(twin)
        if not japanese.is_modern(card_id) or card(card_id).get("category") != "Pokemon":
            return japanese.printed(card_id)          # a Trainer: the Trainer restyle takes its art window alone
        from . import japrint
        return japrint.english_print(card_id)[0].copy()
    if logo30.carries(card_id):
        return logo30.taken_off(card_id)
    return printed(card_id, expect_sha)


_scans = cache.Recent(72 << 20)           # the last scans read (HxWx4 bytes), by file, time of change and size


def printed(card_id, expect_sha=None):
    """The card's print as it is: its scan, float32 RGBA at 733x1024 (a Japanese card's: its Japanese print, registered
    onto the English layout, japanese.printed)."""
    if japanese.is_japanese(card_id):
        return japanese.printed(card_id)
    if reveals.is_card(card_id) and _revealed(_set_of(card_id)):   # its official image (reveals.py)
        return reveals.printed(card_id)
    if fancards.is_card(card_id):                  # the fan's own image (fancards.py)
        return fancards.printed(card_id)
    dest = cache.path("scans", f"{card_id}.png")
    # A scan saved before the extract had the card (or before its id mapped) is a web stand-in, TCGdex's 600x825 at
    # worst: made again from the extract's front once it is there.
    if dest.exists() and TCGLIVE:
        with Image.open(dest) as img:              # closed before the unlink (Windows)
            size = img.size
        if size != (W, H) and _in_extract(card_id):
            warnings.warn(f"{card_id}: the cached scan is a {size[0]}x{size[1]} web stand-in; "
                          "taking the TCG Live front instead")
            dest.unlink()
    if not dest.exists() and not (TCGLIVE and _tcglive_scan(card_id, dest)):
        _web_scan(card_id, dest)
        if expect_sha and not cache.sha256(dest).startswith(expect_sha):
            warnings.warn(f"{card_id}: scan differs from the one the layout was measured on; check the output")
    # a render reads its card's scan several times (the composer, the cleaner, the foil): the last ones stay decoded
    key = cache.file_key(dest)
    held = _scans.get(key) if key else None
    if held is None:
        held = np.asarray(_open(dest))
        if cache.settled(key):
            _scans.put(key, held, held.nbytes)
    return held.astype(np.float32)
