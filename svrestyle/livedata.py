"""Card data for sets TCGdex does not have yet, read from Pokemon TCG Live's own card text database.

TCG Live keeps each set's card text in its config cache (card-database-<set>_<part>_en_0.0.json under
%USERPROFILE%\\AppData\\LocalLow\\pokemon\\Pokemon TCG Live\\config-cache, or SVRESTYLE_TCGLIVE_DB): a .NET DataTable,
base64, one row per printing (me6_1 and its reverse holo me6_1_ph). This module turns the base printings into TCGdex
card and set records, so a set on LOCAL_SETS works like any other once its scans are in the TCG Live extract
(tcg.TCGLIVE). tcg.py asks here only while TCGdex's set list lacks the set; once TCGdex adds it, TCGdex answers.

The database has no illustrator, flavour text or Pokedex number: those stay empty (the editor can set the illustrator).
"""
import base64
import glob
import json
import os
import re
import struct
from pathlib import Path

DB = Path(os.environ.get("SVRESTYLE_TCGLIVE_DB")
          or Path.home() / "AppData" / "LocalLow" / "pokemon" / "Pokemon TCG Live" / "config-cache")

# TCGdex set id -> the set as TCGdex would list it. "live": TCG Live's set (tcg.tcglive_id maps the cards the same
# way); "code": the set code the footer prints (TCG Live's deck import maps DLR to ME6).
LOCAL_SETS = {
    "me06": {"live": "me6", "name": "Delta Reign", "code": "DLR", "serie": {"id": "me", "name": "Mega Evolution"}},
}

TYPES = {"G": "Grass", "R": "Fire", "W": "Water", "L": "Lightning", "P": "Psychic", "F": "Fighting", "D": "Darkness",
         "M": "Metal", "Y": "Fairy", "N": "Dragon", "C": "Colorless"}
SPRITES = {name.lower(): letter for letter, name in TYPES.items()}       # <sprite name="fire" tint=1> -> {R}
RARITIES = {"C": "Common", "U": "Uncommon", "R": "Rare", "2R": "Double rare", "2R-M": "Double rare",
            "IR": "Illustration rare", "UR": "Ultra Rare", "UR-M": "Ultra Rare", "SIR": "Special illustration rare",
            "MHR": "Mega Hyper Rare", "ACE": "ACE SPEC Rare", "BWR": "Black White Rare", "PR": "None"}
# "EN Format": a Pokemon's stage digit (then flag characters: ex, Mega); a Trainer's or Energy's kind letter
STAGES = {"0": "Basic", "1": "Stage1", "2": "Stage2"}
TRAINERS = {"S": "Supporter", "I": "Item", "T": "Tool", "A": "Stadium"}
CATEGORIES = {1: "Pokemon", 2: "Trainer", 3: "Energy"}
ABILITY = re.compile(r"\[(Ability|Pok[eé]-Power|Pok[eé]-Body|Ancient Trait)\]\s*(.*)")


def local_set(set_id):
    return set_id in LOCAL_SETS


# ---------------------------------------------------------------- the DataTable format
class _Reader:
    """CardDatabase.DataAccess.DataTableCustomFormatter (uncompressed): the table name, the columns (name, .NET type
    name), the row count, then per row and column a marker byte (0 = a value follows, else null) and the value."""
    FIXED = {"System.Int32": "<i", "System.UInt32": "<I", "System.Int64": "<q", "System.UInt64": "<Q",
             "System.Int16": "<h", "System.UInt16": "<H", "System.Double": "<d", "System.Single": "<f",
             "System.SByte": "<b"}

    def __init__(self, data):
        self.b, self.p = data, 0

    def byte(self):
        self.p += 1
        return self.b[self.p - 1]

    def unpack(self, fmt):
        v = struct.unpack_from(fmt, self.b, self.p)[0]
        self.p += struct.calcsize(fmt)
        return v

    def string(self):
        n = shift = 0
        while True:                                  # .NET BinaryWriter: 7-bit length prefix, then UTF-8
            b = self.byte()
            n |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                break
        self.p += n
        return self.b[self.p - n:self.p].decode("utf-8")

    def value(self, kind):
        if kind == "System.String":
            return self.string()
        if kind in ("System.Byte", "CardDatabase.DataAccess.CardCategory"):
            return self.byte()
        if kind == "System.Boolean":
            return self.byte() != 0
        if kind in self.FIXED:
            return self.unpack(self.FIXED[kind])
        raise ValueError(f"TCG Live card database: unknown column type {kind}")


def decode_table(data):
    """A DataTable's rows as dicts (column name -> value, None for null)."""
    r = _Reader(data)
    if r.byte() == 0:
        r.string()                                   # the table's name
    cols = [(r.string(), r.string()) for _ in range(r.unpack("<i"))]
    return [{name: (r.value(kind) if r.byte() == 0 else None) for name, kind in cols} for _ in range(r.unpack("<i"))]


_rows = {}


def rows(live_set, db=None):
    """Every row of a TCG Live set's card database (all its parts), or [] if the config cache lacks it."""
    files = sorted(glob.glob(str(Path(db or DB, f"card-database-{glob.escape(live_set)}_*_en_0.0.json"))))
    key = tuple((f, os.path.getmtime(f)) for f in files)
    if _rows.get(live_set, (None,))[0] != key:
        out = []
        for f in files:
            with open(f, encoding="utf-8") as fh:
                table = json.load(fh)["keys"]["table"]
            out += decode_table(base64.b64decode(table["contentBinary"]))
        _rows[live_set] = (key, out)
    return _rows[live_set][1]


# ---------------------------------------------------------------- TCGdex records
def text(s):
    """TCG Live's rich text as TCGdex writes it: energy sprites as {R}, {ex} as ex, no italics, one line break between
    paragraphs."""
    s = re.sub(r'<sprite name="?(\w+)"?[^>]*>', lambda m: "{" + SPRITES.get(m[1].lower(), "C") + "}", s or "")
    s = re.sub(r"<[^>]+>", "", s).replace("{ex}", "ex")
    s = re.sub(r"[ \t]*\r?\n[\s]*", "\n", s.strip())
    return re.sub(r"[ \t]{2,}", " ", s)


def card_name(name):
    """Bubbly {W} Energy -> Bubbly Water Energy (TCGdex spells the type out)."""
    return text(re.sub(r"\{([A-Z])\}", lambda m: TYPES.get(m[1], m[1]), name or "")).strip()


def damage(s):
    s = (s or "").strip().replace("x", "×")
    return int(s) if s.isdigit() else s or None


def cost(s):
    return [TYPES[ch] for ch in (s or "") if ch in TYPES]


def _moves(row):
    """(abilities, attacks) of the row's move columns, slot 1 then 2..4."""
    abilities, attacks = [], []
    for i in range(1, 5):
        sfx = "" if i == 1 else f" {i}"
        name, effect = (row.get(f"EN Attack Name{sfx}") or "").strip(), text(row.get(f"EN Attack Text{sfx}"))
        if not name:
            continue
        m = ABILITY.fullmatch(name)
        if m:
            abilities.append({"type": m[1].replace("Poke", "Poké"), "name": m[2].strip(), "effect": effect})
            continue
        a = {"cost": cost(row.get(f"EN Cost{sfx}")), "name": name}
        if effect:
            a["effect"] = effect
        if damage(row.get(f"Damage{sfx}")) is not None:
            a["damage"] = damage(row.get(f"Damage{sfx}"))
        attacks.append(a)
    return abilities, attacks


def _set_id(live_set):
    return next((s for s, info in LOCAL_SETS.items() if info["live"] == live_set), None)


def _local_id(row):
    return f"{int(row['EN Card #']):03d}"


def _base_rows(set_id, db=None):
    """The set's base printings (variant 0), in card-number order."""
    live = LOCAL_SETS[set_id]["live"]
    out = [r for r in rows(live, db) if not r.get("variant") and re.fullmatch(rf"{re.escape(live)}_\d+", r["cardID"] or "")]
    return sorted(out, key=lambda r: int(r["EN Card #"]))


def _variants(set_id, number, db=None):
    """TCGdex's variants from the card's printings: reverse holo (a _ph row), holo (a foil base printing)."""
    live = LOCAL_SETS[set_id]["live"]
    mine = [r for r in rows(live, db) if re.fullmatch(rf"{re.escape(live)}_{number}(?:_\w+)?", r["cardID"] or "")]
    base = next((r for r in mine if not r.get("variant")), {})
    foil = (base.get("Foil Effect") or "NonFoil") != "NonFoil"
    return {"firstEdition": False, "holo": foil, "normal": not foil,
            "reverse": any((r.get("Foil Mask") or "") == "Reverse" for r in mine), "wPromo": False}


def set_brief(set_id, db=None):
    base = _base_rows(set_id, db)
    info = LOCAL_SETS[set_id]
    official = int(base[0].get("EN Expansion Denominator") or 0) if base else 0
    return {"id": set_id, "name": info["name"], "cardCount": {"official": official, "total": len(base)}}


def set_info(set_id, db=None):
    """The set as TCGdex's /sets/<id> gives it, from the card database."""
    info, base = LOCAL_SETS[set_id], _base_rows(set_id, db)
    if not base:
        raise ValueError(f"TCGdex has no set {set_id!r} yet and TCG Live's card database for it "
                         f"(card-database-{info['live']}_*_en_0.0.json) is not in {db or DB}")
    released = min((r.get("Release Date") or "")[:10] for r in base)
    return {**set_brief(set_id, db), "releaseDate": released, "serie": info["serie"],
            "abbreviation": {"official": info["code"]}, "legal": {"standard": True, "expanded": True},
            "cards": [{"id": f"{set_id}-{_local_id(r)}", "localId": _local_id(r), "name": card_name(r["EN Card Name"])}
                      for r in base]}


def card(card_id, db=None):
    """The card as TCGdex's /cards/<id> gives it, from the card database."""
    set_id, _, local = card_id.rpartition("-")
    if set_id not in LOCAL_SETS or not local.isdigit():
        raise ValueError(f"TCGdex has no card {card_id!r}")
    number = int(local)
    row = next((r for r in _base_rows(set_id, db) if int(r["EN Card #"]) == number), None)
    if row is None:
        raise ValueError(f"TCGdex has no card {card_id!r}, and TCG Live's card database has no "
                         f"{LOCAL_SETS[set_id]['live']}_{number}")
    category = CATEGORIES.get(row.get("category"))
    fmt = (row.get("EN Format") or "")[:1]
    name = card_name(row["EN Card Name"])
    c = {"category": category, "id": f"{set_id}-{number:03d}", "illustrator": "", "localId": f"{number:03d}",
         "name": name, "rarity": RARITIES.get(row.get("CompSea Rarity Code") or "", ""),
         "set": set_brief(set_id, db), "variants": _variants(set_id, number, db),
         "regulationMark": row.get("Regulations symbol") or "", "legal": {"standard": True, "expanded": True},
         "source": "tcglive"}
    abilities, attacks = _moves(row)
    if category == "Pokemon":
        c.update(hp=row.get("HP") or 0, types=[TYPES[row["EN Type"]]] if row.get("EN Type") in TYPES else [],
                 stage=STAGES.get(fmt, "Basic"), retreat=row.get("Retreat") or 0)
        if row.get("EN Evolves From"):
            c["evolveFrom"] = row["EN Evolves From"]
        if name.endswith(" ex"):
            c["suffix"] = "EX"
        if abilities:
            c["abilities"] = abilities
        if attacks:
            c["attacks"] = attacks
        for side, key in (("Weakness", "weaknesses"), ("Resistance", "resistances")):
            t, amount = row.get(f"EN {side} Type") or "", (row.get(f"{side} Amount") or "").strip()
            if t in TYPES:
                value = f"×{amount}" if side == "Weakness" and amount.isdigit() else amount
                c[key] = [{"type": TYPES[t], "value": value}]
    else:
        # A Trainer's or Energy's text is slot 1's; an attack the card lends (Mega Rayquaza Cap) follows it.
        c["effect"] = text(row.get("EN Attack Text"))
        if category == "Trainer":
            c["trainerType"] = TRAINERS.get(fmt, "Item")
            if attacks:
                c["attacks"] = attacks
        else:
            c["energyType"] = "Normal" if re.fullmatch(r"(?:Basic )?\w+ Energy", name) and not c["effect"] \
                else "Special"
    return c


def briefs(set_id, db=None):
    """The set's cards as TCGdex search results give them (no image: TCGdex has none)."""
    return [{"id": b["id"], "localId": b["localId"], "name": b["name"]}
            for b in set_info(set_id, db)["cards"]] if _base_rows(set_id, db) else []
