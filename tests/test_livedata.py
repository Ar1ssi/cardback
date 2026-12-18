"""Sets TCGdex does not have yet (livedata): TCG Live's card database decoded and turned into TCGdex records, and
tcg.py asking it only while TCGdex's set list lacks the set. Run: python -m unittest discover tests"""
import base64
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from svrestyle import livedata, tcg

COLUMNS = [("EN Format", "System.String"), ("EN Type", "System.String"), ("EN Card Name", "System.String"),
           ("EN Card #", "System.String"), ("EN Expansion Denominator", "System.String"),
           ("CompSea Rarity Code", "System.String"), ("HP", "System.Int32"), ("Retreat", "System.Int32"),
           ("EN Attack Name", "System.String"), ("EN Attack Text", "System.String"), ("EN Cost", "System.String"),
           ("Damage", "System.String"), ("EN Attack Name 2", "System.String"), ("EN Attack Text 2", "System.String"),
           ("EN Cost 2", "System.String"), ("Damage 2", "System.String"), ("EN Weakness Type", "System.String"),
           ("Weakness Amount", "System.String"), ("EN Resistance Type", "System.String"),
           ("Resistance Amount", "System.String"), ("EN Evolves From", "System.String"), ("variant", "System.UInt32"),
           ("Regulations symbol", "System.String"), ("Release Date", "System.String"), ("OA Release Date", "System.Double"),
           ("cardID", "System.String"), ("category", "System.Byte"), ("Craftable", "System.Boolean"),
           ("CraftableDateUnixTime", "System.Int64"), ("Foil Effect", "System.String"), ("Foil Mask", "System.String")]
SPRITE = '<sprite name="fire" tint=1>'
ROWS = [
    {"EN Format": "1èê", "EN Type": "G", "EN Card Name": "Mega Golisopod ex", "EN Card #": "11",
     "CompSea Rarity Code": "2R-M", "HP": 340, "Retreat": 3, "EN Attack Name": "Finishing Blow",
     "EN Attack Text": "If your opponent's Active Pokémon already has any damage counters on it, this attack does "
                       "160 more damage.", "EN Cost": "G", "Damage": "60+", "EN Attack Name 2": "Quadruple Hold",
     "EN Cost 2": "CCC", "Damage 2": "160", "EN Weakness Type": "R", "Weakness Amount": "2",
     "EN Evolves From": "Wimpod", "variant": 0, "cardID": "me6_11", "category": 1, "Foil Effect": "SvUltra",
     "Foil Mask": "Etched"},
    {"EN Format": "0èê", "EN Type": "C", "EN Card Name": "Mega Rayquaza ex", "EN Card #": "84",
     "CompSea Rarity Code": "2R-M", "HP": 280, "Retreat": 2, "EN Attack Name": "[Ability] Ruler's Roar",
     "EN Attack Text": "Once during your turn, you may use this Ability.", "EN Attack Name 2": "Storm Emerald",
     "EN Attack Text 2": f"50 damage for each {SPRITE} Energy <i>(both yours)</i>.", "EN Cost 2": "RLC",
     "Damage 2": "50x", "EN Weakness Type": "L", "Weakness Amount": "2", "EN Resistance Type": "F",
     "Resistance Amount": "-30", "variant": 0, "cardID": "me6_84", "category": 1, "Foil Effect": "SvUltra"},
    {"EN Format": "T", "EN Card Name": "Mega Rayquaza Cap", "EN Card #": "100", "CompSea Rarity Code": "U",
     "EN Attack Text": "The Pokémon this card is attached to can use the attack on this card.",
     "EN Attack Name 2": "Delta Gift", "EN Attack Text 2": "Search your deck.", "EN Cost 2": "C", "variant": 0,
     "cardID": "me6_100", "category": 2, "Foil Effect": "NonFoil"},
    {"EN Format": "T", "EN Card Name": "Mega Rayquaza Cap", "EN Card #": "100", "variant": 1, "cardID": "me6_100_ph",
     "category": 2, "Foil Effect": "FlatSilver", "Foil Mask": "Reverse"},
    {"EN Format": "N", "EN Card Name": "Bubbly {W} Energy", "EN Card #": "132", "CompSea Rarity Code": "UR",
     "EN Attack Text": 'It provides <sprite name="water" tint=1> Energy.\r\n \r\nThe <sprite name="water" tint=1> '
                       "Pokémon recovers.", "variant": 0, "cardID": "me6_132", "category": 3},
]


def _string(s):
    data, n, out = s.encode("utf-8"), len(s.encode("utf-8")), bytearray()
    while True:
        out.append((n & 0x7F) | (0x80 if n > 0x7F else 0))
        n >>= 7
        if not n:
            return bytes(out) + data


def encode(rows):
    """The DataTableCustomFormatter layout livedata.decode_table reads."""
    fixed = {"System.Int32": "<i", "System.UInt32": "<I", "System.Int64": "<q", "System.Double": "<d"}
    out = b"\0" + _string("ME6_EN") + struct.pack("<i", len(COLUMNS))
    out += b"".join(_string(n) + _string(t) for n, t in COLUMNS) + struct.pack("<i", len(rows))
    for row in rows:
        for name, kind in COLUMNS:
            v = row.get(name, "" if kind == "System.String" else None)
            if v is None:
                out += b"\1"
            elif kind == "System.String":
                out += b"\0" + _string(v)
            elif kind in ("System.Byte", "System.Boolean"):
                out += b"\0" + bytes([int(v)])
            else:
                out += b"\0" + struct.pack(fixed[kind], v)
    return out


class LiveData(unittest.TestCase):
    def setUp(self):
        rows = [{**r, "EN Expansion Denominator": "103", "Regulations symbol": "J",
                 "Release Date": "2026-11-05T17:00:00.0000000Z"} for r in ROWS]
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        for part, chunk in enumerate((rows[:0], rows)):     # part 0 is empty, as the game ships it
            doc = {"keys": {"table": {"contentBinary": base64.b64encode(encode(chunk)).decode(), "isBinary": True}}}
            Path(self.dir.name, f"card-database-me6_{part}_en_0.0.json").write_text(json.dumps(doc), "utf-8")
        patch = mock.patch.object(livedata, "DB", Path(self.dir.name))
        patch.start()
        self.addCleanup(patch.stop)
        livedata._rows.clear()

    def test_decode(self):
        rows = livedata.rows("me6")
        self.assertEqual(len(rows), len(ROWS))
        self.assertEqual(rows[0]["HP"], 340)
        self.assertEqual(rows[0]["EN Format"], "1èê")
        self.assertIsNone(rows[0]["OA Release Date"])          # null marker
        self.assertEqual(livedata.rows("me7"), [])

    def test_pokemon(self):
        c = livedata.card("me06-011")
        self.assertEqual((c["id"], c["localId"], c["name"], c["category"]), ("me06-011", "011", "Mega Golisopod ex",
                                                                          "Pokemon"))
        self.assertEqual((c["hp"], c["types"], c["stage"], c["evolveFrom"], c["retreat"]),
                         (340, ["Grass"], "Stage1", "Wimpod", 3))
        self.assertEqual(c["rarity"], "Double rare")
        self.assertEqual(c["attacks"][0], {"cost": ["Grass"], "name": "Finishing Blow", "damage": "60+",
                                           "effect": ROWS[0]["EN Attack Text"]})
        self.assertEqual(c["attacks"][1], {"cost": ["Colorless"] * 3, "name": "Quadruple Hold", "damage": 160})
        self.assertEqual(c["weaknesses"], [{"type": "Fire", "value": "×2"}])
        self.assertNotIn("resistances", c)
        self.assertEqual(c["set"]["cardCount"], {"official": 103, "total": 4})
        self.assertTrue(c["variants"]["holo"])

    def test_ability_and_text(self):
        c = livedata.card("me06-084")
        self.assertEqual(c["abilities"], [{"type": "Ability", "name": "Ruler's Roar",
                                           "effect": "Once during your turn, you may use this Ability."}])
        self.assertEqual(c["attacks"], [{"cost": ["Fire", "Lightning", "Colorless"], "name": "Storm Emerald",
                                         "effect": "50 damage for each {R} Energy (both yours).", "damage": "50×"}])
        self.assertEqual(c["resistances"], [{"type": "Fighting", "value": "-30"}])
        self.assertEqual(c["stage"], "Basic")

    def test_trainer_and_energy(self):
        tool = livedata.card("me06-100")
        self.assertEqual((tool["trainerType"], tool["effect"]), ("Tool", ROWS[2]["EN Attack Text"]))
        self.assertEqual(tool["attacks"], [{"cost": ["Colorless"], "name": "Delta Gift", "effect": "Search your deck."}])
        self.assertTrue(tool["variants"]["reverse"])
        energy = livedata.card("me06-132")
        self.assertEqual(energy["name"], "Bubbly Water Energy")
        self.assertEqual(energy["energyType"], "Special")
        self.assertEqual(energy["effect"], "It provides {W} Energy.\nThe {W} Pokémon recovers.")

    def test_set(self):
        s = livedata.set_info("me06")
        self.assertEqual((s["name"], s["abbreviation"]["official"], s["releaseDate"]), ("Delta Reign", "DLR",
                                                                                       "2026-11-05"))
        self.assertEqual([c["id"] for c in s["cards"]], ["me06-011", "me06-084", "me06-100", "me06-132"])
        with self.assertRaises(ValueError):
            livedata.card("me06-050")

    def test_tcg_routes_while_tcgdex_lacks_the_set(self):
        listed = [{"id": "me05", "name": "Pitch Black", "logo": "https://assets.tcgdex.net/en/me/me05/logo"}]
        with mock.patch.object(tcg, "_all_sets", return_value=listed), \
                mock.patch.object(tcg.cache, "fetch_json", return_value=[]):
            self.assertEqual(tcg.card("me06-084")["name"], "Mega Rayquaza ex")
            self.assertEqual(tcg.set_info("me06")["name"], "Delta Reign")
            self.assertEqual(tcg.sets()[0], {"id": "me06", "name": "Delta Reign"})
            self.assertEqual([b["id"] for b in tcg.search("name", "Mega Rayquaza Cap")], ["me06-100"])
        with mock.patch.object(tcg, "_fresh_json", side_effect=lambda url, name, days=1:
                               listed if name == "sets.json" else []), \
                mock.patch.object(tcg, "_all_sets", return_value=listed):
            out = tcg.find("rayquaza", {"category": ["Pokemon"]})
            self.assertEqual([c["id"] for c in out["cards"]], ["me06-084"])
            self.assertEqual(out["cards"][0]["thumb"], "/api/original/me06-084.png")
            self.assertEqual(tcg.find("", {"set": ["me06"], "hpMin": 300})["total"], 1)
        listed.append({"id": "me06", "name": "Delta Reign"})     # TCGdex has it now: TCGdex answers
        with mock.patch.object(tcg, "_all_sets", return_value=listed), \
                mock.patch.object(tcg.cache, "fetch_json", return_value={"id": "me06-084", "name": "from TCGdex"}):
            self.assertEqual(tcg.card("me06-084")["name"], "from TCGdex")


if __name__ == "__main__":
    unittest.main()
