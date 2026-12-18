"""Japanese cards (japanese.py, japrint.py): ids, their English data (names, the English card that says the same,
flavour text, Claude's translation), the scan's registration onto the English layout, the Japanese words found and
the English set. Run: python -m unittest discover tests. The checks on real cards (Storm Emeralda's Kyogre and
Groudon against Delta Reign's) need the network, SVRESTYLE_TCGLIVE and SVRESTYLE_FONTS."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from svrestyle import edit, japanese, japrint, tcg, wording

LIVE = bool(os.environ.get("SVRESTYLE_TCGLIVE")) and bool(os.environ.get("SVRESTYLE_FONTS"))


class Ids(unittest.TestCase):
    def test_split_and_valid(self):
        self.assertEqual(japanese.split("ja-M6-080"), ("M6", "080"))
        self.assertEqual(japanese.split("ja-SV-P-001"), ("SV-P", "001"))
        self.assertEqual(japanese.split("ja-SM1+-001"), ("SM1+", "001"))
        self.assertEqual(japanese.tcgdex_id("ja-M6-080"), "M6-080")
        for good in ("ja-M6-080", "ja-SV-P-001", "ja-neo1-001", "ja-M2a-200"):
            self.assertTrue(edit.valid_card_id(good), good)
            self.assertTrue(japanese.is_japanese(good))
        for bad in ("M6-080", "ja-", "ja-M6", "ja-M6-0800000000000"):
            self.assertFalse(japanese.valid_id(bad), bad)
        self.assertTrue(edit.valid_card_id("sv03.5-065"))         # English ids as before
        self.assertFalse(japanese.is_japanese("me06-026"))

    def test_limitless_url(self):
        self.assertTrue(japanese.limitless_url("ja-M6-080").endswith("/tpc/M6/M6_80_R_JP.png"))
        self.assertTrue(japanese.limitless_url("ja-SV-P-001").endswith("/tpc/SVP/SVP_1_R_JP.png"))
        self.assertTrue(japanese.limitless_url("ja-M-P-012").endswith("/tpc/MP/MP_12_R_JP.png"))

    def test_normalise(self):
        sets = [{"id": "M6"}, {"id": "SV-P"}, {"id": "neo1"}]
        cards = {"M6": [{"id": "M6-080", "localId": "080"}, {"id": "M6-018", "localId": "018"}],
                 "SV-P": [{"id": "SV-P-001", "localId": "001"}]}
        with mock.patch.object(japanese, "all_sets", return_value=sets), \
                mock.patch.object(japanese, "set_record", side_effect=lambda s: {"cards": cards.get(s, [])}):
            for typed in ("M6-080", "m6 80", "ja-M6-80", "M6/080", "M6_80"):
                self.assertEqual(japanese.normalise(typed), "ja-M6-080", typed)
            self.assertEqual(japanese.normalise("SV-P-1"), "ja-SV-P-001")
            self.assertIsNone(japanese.normalise("M6-999"))
            self.assertIsNone(japanese.normalise("XX-1"))


SPECIES = {382: {"en": "Kyogre", "ja": ["カイオーガ"]}, 384: {"en": "Rayquaza", "ja": ["レックウザ"]},
           150: {"en": "Mewtwo", "ja": ["ミュウツー"]}, 52: {"en": "Meowth", "ja": ["ニャース"]},
           1017: {"en": "Ogerpon", "ja": ["オーガポン"]}, 6: {"en": "Charizard", "ja": ["リザードン"]},
           479: {"en": "Rotom", "ja": ["ロトム"]}}


class Names(unittest.TestCase):
    def name(self, ja, dex):
        with mock.patch.object(japanese, "species_names", side_effect=lambda d: SPECIES[d]):
            return japanese.english_name(ja, [dex])

    def test_names(self):
        self.assertEqual(self.name("カイオーガ", 382), "Kyogre")
        self.assertEqual(self.name("メガレックウザex", 384), "Mega Rayquaza ex")
        self.assertEqual(self.name("ロケット団のミュウツーex", 150), "Team Rocket’s Mewtwo ex")
        self.assertEqual(self.name("ガラルニャース", 52), "Galarian Meowth")
        self.assertEqual(self.name("オーガポン みどりのめんex", 1017), "Teal Mask Ogerpon ex")
        self.assertEqual(self.name("メガリザードンXex", 6), "Mega Charizard X ex")
        self.assertEqual(self.name("ヒートロトムex", 479), "Heat Rotom ex")
        self.assertIsNone(self.name("だれかのカイオーガ", 382))          # a Trainer OWNERS does not know


class Signature(unittest.TestCase):
    JA = {"category": "Pokemon", "hp": 150, "types": ["Water"], "stage": "Basic", "retreat": 3,
          "attacks": [{"cost": ["Water", "Colorless"], "name": "たきのぼり", "damage": 40},
                      {"cost": ["Water", "Water", "Colorless"], "name": "あらぶるうず", "damage": "100+"}],
          "weaknesses": [{"type": "Lightning", "value": "x2"}], "resistances": []}
    EN = {"category": "Pokemon", "hp": 150, "types": ["Water"], "stage": "Basic", "retreat": 3,
          "attacks": [{"cost": ["Water", "Colorless"], "name": "Waterfall", "damage": 40},
                      {"cost": ["Water", "Water", "Colorless"], "name": "Brutal Whirlpool", "damage": "100+"}],
          "weaknesses": [{"type": "Lightning", "value": "×2"}]}

    def test_same_card_both_languages(self):
        self.assertEqual(japanese.signature(self.JA), japanese.signature(self.EN))

    def test_other_card(self):
        self.assertNotEqual(japanese.signature(self.JA), japanese.signature(dict(self.EN, hp=160)))
        self.assertNotEqual(japanese.signature(self.JA), japanese.signature(dict(self.EN, retreat=2)))

    def test_blocks_take_the_counterparts_words(self):
        out = japanese._blocks(self.JA["attacks"], self.EN["attacks"], None)
        self.assertEqual([a["name"] for a in out], ["Waterfall", "Brutal Whirlpool"])
        self.assertEqual([a["damage"] for a in out], [40, "100+"])
        out = japanese._blocks(self.JA["attacks"], None, [{"name": "Waterfall"}, {"name": "Raging Whirlpool",
                                                                                  "effect": "Text."}])
        self.assertEqual(out[1], {"cost": ["Water", "Water", "Colorless"], "damage": "100+",
                                  "name": "Raging Whirlpool", "effect": "Text."})


class Flavour(unittest.TestCase):
    ENTRIES = [{"language": {"name": "ja"}, "version": {"name": "x"},
                "flavor_text": "大雨と　大津波で　海を\n広げた　神話の　ポケモン。"},
               {"language": {"name": "en"}, "version": {"name": "x"},
                "flavor_text": "A mythical Pokémon said to have\nswelled the seas."},
               {"language": {"name": "en"}, "version": {"name": "y"}, "flavor_text": "Another one."}]

    def test_the_games_entry(self):
        with mock.patch.object(japanese, "species", return_value={"flavor_text_entries": self.ENTRIES}):
            self.assertEqual(japanese.game_flavor("大雨と 大津波で 海を 広げた 神話の ポケモン。", [382]),
                             "A mythical Pokémon said to have swelled the seas.")
            self.assertEqual(japanese.game_flavor("ほかの ことば。", [382]), "")


class Translation(unittest.TestCase):
    def test_cached_and_checked(self):
        rec = {"category": "Pokemon", "name": "カイオーガ", "attacks": [{"name": "たきのぼり", "cost": ["Water"]}]}
        asked = []

        def ask(system, user, max_tokens):
            asked.append(json.loads(user.split("\n")[0]))
            return 'Here: {"name": "Kyogre", "attacks": [{"name": "Waterfall"}]}'

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(japanese, "record", return_value=rec), \
                mock.patch.object(japanese, "ja_flavor", return_value=""), \
                mock.patch.object(japanese, "english_name", return_value="Kyogre"), \
                mock.patch.object(japanese.cache, "path", side_effect=lambda *p: Path(tmp, *p)):
            Path(tmp, "data").mkdir()
            out = japanese.translation("ja-M6-080", ask=ask)
            self.assertEqual(out["attacks"][0]["name"], "Waterfall")
            self.assertEqual(asked[0]["attacks"][0]["name"], "たきのぼり")
            again = japanese.translation("ja-M6-080", ask=lambda *a, **k: self.fail("asked twice"))
            self.assertEqual(again, out)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(japanese, "record", return_value=rec), \
                mock.patch.object(japanese, "ja_flavor", return_value=""), \
                mock.patch.object(japanese, "english_name", return_value=None), \
                mock.patch.object(japanese.cache, "path", side_effect=lambda *p: Path(tmp, *p)):
            Path(tmp, "data").mkdir()
            with self.assertRaises(wording.SuggestionError):
                japanese.translation("ja-M6-080", ask=lambda *a, **k: "no json here")

    def test_ask_uses_the_given_system_prompt(self):
        sent = {}

        class Reply:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({"content": [{"type": "text", "text": '{"name": "Kyogre"}'}]}).encode()

        def urlopen(req, timeout):
            sent.update(json.loads(req.data))
            return Reply()

        out = wording.ask("SYSTEM X", "hello", max_tokens=99, urlopen=urlopen, api_key="k")
        self.assertEqual(out, '{"name": "Kyogre"}')
        self.assertEqual((sent["system"], sent["max_tokens"]), ("SYSTEM X", 99))


def _card_image(w, h, edges, art=(40, 120, 200)):
    """A card w x h: a silver border whose inner edges lie at edges (L, R, T, B, between pixels), art inside."""
    img = np.full((h, w, 4), 255, np.uint8)
    img[..., :3] = 205
    L, R, T, B = (int(round(edges[k])) for k in "LRTB")
    img[T:B, L:R, :3] = art
    img[T:B, L:R, 0] += (np.arange(R - L) % 7 * 3).astype(np.uint8)[None]
    return img


class Registration(unittest.TestCase):
    def test_edges_are_found_and_moved_onto_the_english_ones(self):
        edges = {"L": 29.0, "R": 707.0, "T": 27.0, "B": 997.0}
        img = _card_image(736, 1024, edges)
        found = japanese.border_edges(img)
        for k in "LRTB":
            self.assertAlmostEqual(found[k], edges[k], delta=0.6, msg=k)
        sx, sy, ox, oy = japanese.registration(img)
        target = japanese.EDGES["regular"]
        self.assertAlmostEqual(sx * found["L"] + ox, target["L"], delta=0.01)
        self.assertAlmostEqual(sx * found["R"] + ox, target["R"], delta=0.01)
        self.assertAlmostEqual(sy * found["B"] + oy, target["B"], delta=0.01)

    def test_an_ex_frames_height_follows_its_width(self):
        img = _card_image(736, 1024, {"L": 29.0, "R": 707.0, "T": 27.0, "B": 997.0})
        sx, sy, _, _ = japanese.registration(img, "ex")
        self.assertAlmostEqual(sy / sx, japanese.ASPECT, places=6)

    def test_a_stray_edge_on_a_limitless_scan_takes_its_usual_place(self):
        img = _card_image(736, 1024, {"L": 31.6, "R": 706.0, "T": 26.6, "B": 996.6})   # 3 px off on the left
        with mock.patch.object(japanese, "border_edges",
                               return_value={"L": 31.6, "R": 706.1, "T": 26.6, "B": 996.6}):
            sx, _, ox, _ = japanese.registration(img)
        usual = japanese.LIMITLESS_EDGES["regular"]["L"]
        self.assertAlmostEqual(sx * usual + ox, japanese.EDGES["regular"]["L"], delta=0.01)


def _glyph_line(img, x, y, n, dark=(30, 28, 28), key=(255, 255, 255), size=18):
    """n block letters (dark strokes, 3 px, in a 3 px white keyline) at x, y."""
    for i in range(n):
        x0 = x + i * (size + 8)
        cv2.rectangle(img, (x0 - 3, y - 3), (x0 + size + 3, y + size + 3), key, -1)
        cv2.rectangle(img, (x0, y), (x0 + size, y + size), dark, 3)
        cv2.line(img, (x0, y + size // 2), (x0 + size, y + size // 2), dark, 3)


class Letters(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        art = rng.integers(60, 200, (1024 // 8, 733 // 8, 3)).astype(np.uint8)
        self.scan = np.dstack([cv2.resize(art, (733, 1024), interpolation=cv2.INTER_CUBIC),
                               np.full((1024, 733), 255, np.uint8)]).astype(np.float32)

    def test_dark_letters_in_a_white_keyline_are_found(self):
        img = self.scan[..., :3].astype(np.uint8).copy()
        _glyph_line(img, 240, 600, 6)
        scan = np.dstack([img, self.scan[..., 3]]).astype(np.float32)
        found = japrint.text(scan, japrint._zone(japrint.MOVES_ZONE), ringed=True)
        mask = found.mask()
        self.assertGreater(mask[600:618, 240:400].mean(), 0.9)          # the letters and their keyline
        self.assertEqual(found.shade(), "dark")

    def test_teeth_are_no_letters(self):
        img = self.scan[..., :3].astype(np.uint8).copy()
        cv2.rectangle(img, (470, 560), (560, 610), (90, 20, 30), -1)    # a dark mouth
        for i in range(6):                                              # white teeth along its top
            x0 = 472 + i * 15
            cv2.fillConvexPoly(img, np.array([[x0, 560], [x0 + 12, 560], [x0 + 6, 575]]), (250, 250, 250))
        scan = np.dstack([img, self.scan[..., 3]]).astype(np.float32)
        found = japrint.text(scan, japrint._zone(japrint.MOVES_ZONE), ringed=True)
        self.assertLess(found.mask()[560:610, 470:560].mean(), 0.05)


class Small(unittest.TestCase):
    def test_card_number(self):
        self.assertEqual(japrint.card_number("080", 76), "080/076")
        self.assertEqual(japrint.card_number("123", 1000), "123/1000")
        self.assertEqual(japrint.card_number("SV-P", 0), "SV-P")

    def test_rarity_marks(self):
        self.assertEqual(japrint.rarity_mark("Illustration rare"), "rare")
        self.assertTrue(np.array_equal(japrint.mark_ink("Illustration rare"), japrint.GOLD))
        self.assertEqual(japrint.rarity_mark("Special illustration rare"), "double")
        self.assertIsNone(japrint.mark_ink("Rare"))
        self.assertEqual(japrint.rarity_mark("Common"), "common")
        self.assertEqual(japanese.RARITIES["AR"], "Illustration rare")

    def test_layers_merge_by_the_most(self):
        a, b = np.zeros((2, 2), np.float32), np.ones((2, 2), np.float32) * 0.5
        a[0, 0] = 0.9
        out = japrint.merged({"text": a}, {"text": b, "icon": b})
        self.assertEqual(float(out["text"][0, 0]), np.float32(0.9))
        self.assertEqual(float(out["text"][1, 1]), 0.5)
        self.assertIn("icon", out)

    def test_column_fill(self):
        img = np.zeros((1024, 733, 4), np.float32)
        img[..., :3] = np.linspace(100, 200, 1024, dtype=np.float32)[:, None, None]
        where = np.zeros((1024, 733), bool)
        where[1005:1015, 300:310] = True
        dirty = img.copy()
        dirty[where] = 0
        out = japrint.fill_columns(dirty, where)
        self.assertLess(float(np.abs(out[where] - img[where]).max()), 2.0)

    def test_tcgdex_energy_spans_become_symbols(self):
        rec = {"attacks": [{"name": "Storm Emerald", "effect": 'For each <span class="energy-symbol Fire" '
                                                               'title="Fire">Fire</span> Energy.'}]}
        self.assertEqual(tcg._plain(rec)["attacks"][0]["effect"], "For each {R} Energy.")


class Plates(unittest.TestCase):
    def test_guided_filter_keeps_the_fronts_edges(self):
        from svrestyle import plates
        guide = np.zeros((64, 64), np.float32)
        guide[:, 32:] = 1.0                               # an outline down the middle of the front
        coarse = cv2.GaussianBlur(guide, (0, 0), 6)       # the network's plate: the same edge, blurred
        out = plates.guided(guide, coarse)
        # sharper on both sides of the edge, within the filter's reach (GUIDE_R px)
        self.assertLess(float(out[32, 30]), float(coarse[32, 30]))
        self.assertGreater(float(out[32, 33]), float(coarse[32, 33]))

    def test_input_planes(self):
        from svrestyle import plates
        x = plates._input(np.zeros((2,) + plates.PLATE_SIZE[::-1] + (3,), np.uint8), [0, 1])
        self.assertEqual(tuple(x.shape), (2, 4) + plates.PLATE_SIZE[::-1])
        self.assertEqual(float(x[1, 3].mean()), 1.0)      # the kind plane

    @unittest.skipUnless(LIVE, "needs SVRESTYLE_TCGLIVE")
    def test_a_learnt_plate(self):
        from svrestyle import plates
        if not plates.available():
            self.skipTest("no learnt plates yet (python -m svrestyle plates)")
        front = plates.front_of("me6_en_111").astype(np.float32)       # held out of the fit
        p = plates.predict(front, "ir")
        self.assertEqual(p.shape, (1024, 733))
        self.assertTrue(0 <= p.min() and p.max() <= 255)
        real = plates.plate_of("me6_en_111")
        # where TPCi leaves the foil off (Groudon himself) the learnt plate is darker than where it lays it
        self.assertLess(float(p[real < 40].mean()), float(p[real > 150].mean()))


class Canonical(unittest.TestCase):
    def test_ids(self):
        from svrestyle import gui
        with mock.patch.object(japanese, "normalise", side_effect=lambda t: "ja-M6-080" if "80" in t else None), \
                mock.patch.object(japanese, "twin_of", return_value=None):
            self.assertEqual(gui.canonical("sv03.5-065"), ("sv03.5-065", None))
            self.assertEqual(gui.canonical("M6-080"), ("ja-M6-080", None))
            self.assertEqual(gui.canonical("M6_80_R_JP.png")[0], "ja-M6-080")
            self.assertEqual(gui.canonical("https://x/tpc/M6/M6_80_R_JP.png")[0], "ja-M6-080")
        with mock.patch.object(japanese, "normalise", return_value="ja-M6-018"), \
                mock.patch.object(japanese, "twin_of", return_value="me06-026"), \
                mock.patch.object(tcg, "card", return_value={"set": {"name": "Delta Reign"}}):
            card_id, note = gui.canonical("M6-018")
            self.assertEqual(card_id, "me06-026")
            self.assertIn("Delta Reign", note)


@unittest.skipUnless(LIVE, "needs the network, SVRESTYLE_TCGLIVE and SVRESTYLE_FONTS")
class RealCards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from svrestyle import typeset as ts
        ts.configure(os.environ["SVRESTYLE_FONTS"])

    def test_twins(self):
        self.assertEqual(japanese.twin_of("ja-M6-018"), "me06-026")        # Kyogre, the same art
        self.assertEqual(japanese.twin_of("ja-M6-084"), "me06-111")        # Groudon's Art Rare
        self.assertIsNone(japanese.twin_of("ja-M6-080"))                   # Kyogre's Art Rare: Japan only

    @unittest.skipUnless(wording.available(), "a Trainer's English name is asked of Claude")
    def test_trainer_twins(self):
        self.assertEqual(japanese.twin_of("ja-M6-066"), "me06-100")        # Mega Rayquaza Cap
        self.assertEqual(japanese.twin_of("ja-M-P-007"), "me02.5-192")     # Lillie's Determination (Gym promo)

    def test_the_english_record(self):
        c = japanese.card("ja-M6-080")
        self.assertEqual((c["name"], c["hp"], c["rarity"], c["illustrator"]), ("Kyogre", 150, "Illustration rare",
                                                                               "Nurikabe"))
        self.assertEqual([a["name"] for a in c["attacks"]], ["Waterfall", "Brutal Whirlpool"])
        self.assertEqual(c["japanese"]["counterpart"], "me06-026")
        self.assertTrue(c["description"].startswith("A mythical Pokémon"))

    def test_rarity_off_the_print(self):
        for card_id, code in (("ja-M6-080", "AR"), ("ja-M6-018", "R"), ("ja-M6-058", "RR"), ("ja-M6-110", "SAR")):
            self.assertEqual(japanese.printed_rarity(card_id), code, card_id)

    def test_no_japanese_left(self):
        """The English print of Kyogre's Art Rare: where the Japanese words were, nothing reads as words but what was
        set in English (the art's own specks of dark against white elsewhere are not asked about)."""
        from svrestyle.imaging import dilate
        img, drawn = japrint.english_print("ja-M6-080")
        ours = np.zeros(img.shape[:2], bool)
        for k in drawn:
            ours |= drawn[k] > 0.05
        were = np.zeros(img.shape[:2], bool)
        for m, _ in japrint.words(japanese.printed("ja-M6-080")).values():
            were |= m
        left = np.zeros(img.shape[:2], bool)
        for m, _ in japrint.words(img).values():
            left |= m
        stray = left & were & ~dilate(ours, 6)
        # art the Japanese print's words were found in too (a cloud's edge, a wave's foam against the dark sea) is
        # rebuilt as art and reads as before: specks; a word or a line left would be one shape hundreds of px big
        n, _, stats, _ = cv2.connectedComponentsWithStats(stray.astype(np.uint8))
        biggest = max([int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)] or [0])
        self.assertLess(biggest, 250, "a Japanese word left on the English print")
        self.assertLess(int(stray.sum()), 800, "Japanese words left on the English print")
        for k in ("name", "text", "row_text", "footer", "flavor"):
            self.assertIn(k, drawn)


if __name__ == "__main__":
    unittest.main()
