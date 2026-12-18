"""English cards revealed before their set is out (reveals.py: Flowing Fists' Mega Z ex): their records in TCGdex's
shape, tcg.py asking reveals.py only while TCGdex's set list lacks the set, and the Japanese print of the same card
loading as the English one (the same signature). Run: python -m unittest discover tests."""
import unittest
from unittest import mock

from svrestyle import japanese, reveals, tcg

# Aura Seeker's Japanese prints of the same cards (jaofficial's records, numbers as printed)
JAPANESE = {
    "me07-058": {"category": "Pokemon", "hp": 330, "types": ["Metal"], "stage": "Stage1",
                 "abilities": [{"type": "Ability", "name": "ハドウシーカー"}],
                 "attacks": [{"cost": ["Metal", "Metal"], "name": "ダンシングフィスト", "damage": "120+"}],
                 "weaknesses": [{"type": "Fire", "value": "x2"}], "resistances": [{"type": "Grass", "value": "-30"}],
                 "retreat": 2},
    "me07-068": {"category": "Pokemon", "hp": 360, "types": ["Dragon"], "stage": "Stage2",
                 "attacks": [{"cost": ["Water", "Fighting"], "name": "ドラゴアベンジャー", "damage": "30×"},
                             {"cost": ["Water", "Fighting", "Colorless"], "name": "ソニックエッジ", "damage": 240}],
                 "weaknesses": [], "resistances": [], "retreat": 1},
    "me07-031": {"category": "Pokemon", "hp": 270, "types": ["Psychic"], "stage": "Basic",
                 "attacks": [{"cost": ["Psychic", "Psychic", "Colorless"], "name": "ブラッディフィアー",
                              "damage": 160}],
                 "weaknesses": [{"type": "Darkness", "value": "x2"}],
                 "resistances": [{"type": "Fighting", "value": "-30"}], "retreat": 1},
}


class Records(unittest.TestCase):
    def test_shape(self):
        for card_id in reveals.CARDS:
            rec = reveals.card(card_id)
            self.assertEqual(rec["id"], card_id)
            self.assertEqual(rec["set"]["id"], "me07")
            self.assertEqual(rec["set"]["cardCount"]["official"], 80)
            self.assertTrue(rec["name"].startswith("Mega ") and rec["name"].endswith(" Z ex"))
            self.assertEqual((rec["rarity"], rec["regulationMark"], rec["suffix"]), ("Double rare", "J", "EX"))
        info = reveals.set_info("me07")
        self.assertEqual(info["abbreviation"]["official"], "FLO")
        self.assertEqual([c["localId"] for c in info["cards"]], ["031", "058", "068"])
        self.assertTrue(reveals.image_url("me07-058").endswith("/flowingfists/58.jpg"))

    def test_the_japanese_print_says_the_same(self):
        for card_id, ja in JAPANESE.items():
            self.assertEqual(japanese.signature(reveals.card(card_id)), japanese.signature(ja), card_id)


class Routing(unittest.TestCase):
    def test_asked_while_tcgdex_lacks_the_set(self):
        with mock.patch.object(tcg, "_all_sets", return_value=[{"id": "me06"}]):
            self.assertTrue(tcg._revealed("me07"))
            self.assertEqual(tcg.card("me07-058")["name"], "Mega Lucario Z ex")
            self.assertEqual(tcg.set_info("me07")["name"], "Flowing Fists")
            self.assertIn("me07-058", [b["id"] for b in tcg._local_briefs()])
        with mock.patch.object(tcg, "_all_sets", return_value=[{"id": "me07"}]):
            self.assertFalse(tcg._revealed("me07"))        # TCGdex lists it: TCGdex answers
        self.assertFalse(tcg._revealed("me06"))


if __name__ == "__main__":
    unittest.main()
