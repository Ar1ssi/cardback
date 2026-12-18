"""Pokemon-GX restyled as Scarlet & Violet ex (gx.py, compose.py; the command line's: the GUI keeps a GX as printed,
gxprint.py): card data, stage, routing, the GX frame cleaner and the GX layout. No network or model; the name test needs the fonts (SVRESTYLE_FONTS)."""
import os
import unittest
import warnings
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from svrestyle import compose, export, gui, gx, tcg
from svrestyle import typeset as ts

GX_ATTACK = {"cost": ["Psychic"], "name": "Tapu Cure GX",
             "effect": "Heal all damage from 2 of your Benched Pokémon. (You can't use more than 1 GX attack in a game.)"}


def gx_card(**over):
    base = {"id": "sm2-60", "name": "Tapu Lele GX", "category": "Pokemon", "stage": None, "suffix": "GX",
            "types": ["Psychic"], "hp": 170, "localId": "60", "set": {"id": "sm2"}, "evolveFrom": None,
            "abilities": [{"type": "Ability", "name": "Wonder Tag", "effect": "Search your deck for a Supporter card."}],
            "attacks": [{"cost": ["Colorless", "Colorless"], "name": "Energy Drive", "damage": "20×",
                         "effect": "This attack does 20 damage times the amount of Energy."}, dict(GX_ATTACK)],
            "retreat": 1, "illustrator": "5ban Graphics", "regulationMark": None}
    base.update(over)
    return base


SET = {"name": "Guardians Rising", "cardCount": {"official": 145}, "abbreviation": {"official": "GRI"},
       "releaseDate": "2017-05-05", "serie": {"id": "sm"}}


def read(**over):
    with mock.patch.object(tcg, "card", return_value=gx_card(**over)), \
         mock.patch.object(tcg, "set_info", return_value=SET):
        return compose.read_card("sm2-60")


class CardData(unittest.TestCase):
    def test_fields(self):
        c = read()
        self.assertEqual((c["prefix"], c["name"], c["number"], c["set_code"], c["year"], c["stage"]),
                         ("", "Tapu Lele", "060/145", "GRI", "2017", 0))
        self.assertEqual(c["old_frame"], "gx")
        self.assertTrue(c["retype"])
        self.assertNotIn("tag_team", c)

    def test_the_gx_attack_is_left_off(self):
        """No Gen 9 card has a GX attack; without it the text fits the ex window. Kept aside for the border style."""
        c = read()
        self.assertEqual([a["name"] for a in c["attacks"]], ["Energy Drive"])
        self.assertEqual([a["name"] for a in c["gx_attacks"]], ["Tapu Cure GX"])

    def test_hyphenated_and_prefixed_names(self):
        self.assertEqual(read(name="Guzzlord-GX")["name"], "Guzzlord")
        c = read(name="Alolan Ninetales GX")
        self.assertEqual((c["prefix"], c["name"]), ("Alolan", "Ninetales"))

    def test_tag_team(self):
        c = read(name="Pikachu & Zekrom GX", suffix="TAG TEAM-GX", types=["Lightning"], abilities=None)
        self.assertEqual(c["name"], "Pikachu & Zekrom")
        self.assertTrue(c["tag_team"])
        rec = export.tcgdex_record(c, "ex", "customtt", "001", {"id": "sm9-33"})
        self.assertEqual((rec["name"], rec["suffix"], rec["subtypes"], rec["rarity"]),
                         ("Pikachu & Zekrom ex", "ex", ["ex", "TAG TEAM"], "Double rare"))

    def test_a_plain_gx_exports_as_ex(self):
        rec = export.tcgdex_record(read(), "ex", "customtt", "001", {"id": "sm2-60"})
        self.assertEqual((rec["name"], rec["suffix"], rec["stage"]), ("Tapu Lele ex", "ex", "Basic"))
        self.assertNotIn("subtypes", rec)
        self.assertEqual([a["name"] for a in rec["attacks"]], ["Energy Drive"])
        border = export.tcgdex_record(read(), "ex", "customtt", "001", {"id": "sm2-60", "style": "border"})
        self.assertEqual(border["attacks"][-1]["name"], "Tapu Cure GX")      # as printed, GX and all

    def test_classic_collection_is_refused(self):
        with self.assertRaises(SystemExit):
            read(set={"id": "cel25cc"})

    def test_other_rule_boxes_are_refused(self):
        with self.assertRaises(SystemExit):
            read(name="Charizard VMAX", stage="VMAX")
        with self.assertRaises(SystemExit):
            read(name="Mewtwo EX")


class Stage(unittest.TestCase):
    def stage(self, card, named):
        """named: {pre-evolution name: [its TCGdex records]}"""
        gx._stage_named.cache_clear()
        briefs = {n: [{"id": f"{n}-{i}"} for i in range(len(rs))] for n, rs in named.items()}
        records = {f"{n}-{i}": r for n, rs in named.items() for i, r in enumerate(rs)}
        with mock.patch.object(tcg, "search", side_effect=lambda field, v: briefs.get(v, [])), \
             mock.patch.object(tcg, "card", side_effect=lambda cid: records[cid]):
            try:
                return gx.stage_of(card)
            finally:
                gx._stage_named.cache_clear()

    def test_basic(self):
        self.assertEqual(self.stage({"evolveFrom": None}, {}), 0)

    def test_tcgdex_stage_when_given(self):
        self.assertEqual(self.stage({"stage": "Stage2", "evolveFrom": "Dartrix"}, {}), 2)

    def test_from_the_pre_evolutions_own_cards(self):
        dartrix = [{"stage": "Stage1", "evolveFrom": "Rowlet", "category": "Pokemon"}]
        eevee = [{"stage": "Basic", "category": "Pokemon"}, {"stage": "Basic", "category": "Pokemon"}]
        self.assertEqual(self.stage({"evolveFrom": "Dartrix"}, {"Dartrix": dartrix}), 2)
        self.assertEqual(self.stage({"evolveFrom": "Eevee"}, {"Eevee": eevee}), 1)

    def test_a_gx_pre_evolution_without_stage_still_evolves(self):
        kirlia = [{"stage": None, "evolveFrom": "Ralts", "category": "Pokemon"}]
        self.assertEqual(self.stage({"evolveFrom": "Kirlia"}, {"Kirlia": kirlia}), 2)

    def test_a_fossil_counts_as_basic(self):
        fossil = [{"category": "Trainer", "stage": None}]
        self.assertEqual(self.stage({"evolveFrom": "Unidentified Fossil"}, {"Unidentified Fossil": fossil}), 1)

    def test_unknown_pre_evolution_warns_and_guesses_stage_1(self):
        with self.assertWarns(UserWarning):
            self.assertEqual(self.stage({"id": "x-1", "evolveFrom": "Nobody"}, {}), 1)

    def test_a_stage_gx_keeps_its_old_portrait(self):
        gx._stage_named.cache_clear()
        with mock.patch.object(gx, "_stage_named", return_value="Stage1"):
            c = read(name="Decidueye GX", evolveFrom="Dartrix", types=["Grass"])
        self.assertEqual((c["stage"], c["evolves_from"], c["portrait_of"]), (2, "Dartrix", "Dartrix"))


class Routing(unittest.TestCase):
    def test_names(self):
        for name in ("Tapu Lele GX", "Charizard-GX", "Pikachu & Zekrom GX", "Galarian Slowking V"):
            self.assertTrue(compose.takes_name(name), name)
        for name in ("Zekrom", "Charizard ex", "Charizard VMAX", "Mewtwo EX"):
            self.assertFalse(compose.takes_name(name), name)

    def test_records(self):
        self.assertTrue(compose.restyles(gx_card()))
        self.assertTrue(gx.is_gx(gx_card(name="Guzzlord-GX")))
        self.assertFalse(gx.is_gx(gx_card(category="Trainer")))
        self.assertTrue(gx.is_tag_team(gx_card(suffix="TAG TEAM-GX")))

    def test_editor_and_set_lists_keep_gx_as_printed(self):
        # the GUI keeps a GX as printed (gxprint.py); the restyle to ex stays for the command line
        with mock.patch.object(tcg, "card", return_value=gx_card()), \
             mock.patch.object(gui.modern, "is_modern", return_value=False):
            self.assertEqual(gui.layout_of("sm2-60"), "gx")
            self.assertEqual(gui._set_entry("sm2-60", "Tapu Lele-GX", "Pokémon")["layout"], "gx")
            self.assertEqual(gui._set_entry("swsh1-1", "Celebi V", "Pokémon")["layout"], "ex")


class Frame(unittest.TestCase):
    def test_frame_mask(self):
        plain, staged, tag = gx.frame_mask(), gx.frame_mask(stage=True), gx.frame_mask(tag=True)
        self.assertTrue(plain[:gx.TOP_MASKED].all() and plain[gx.BOTTOM_MASKED:].all())
        self.assertTrue(plain[:, :gx.ART[0]].all() and plain[:, gx.ART[2]:].all())
        self.assertFalse(plain[300:800, 100:600].any())                     # the art
        self.assertFalse(plain[130, 60] or plain[110, 300])
        self.assertTrue(staged[130, 60] and staged[110, 300])               # portrait octagon, "Evolves from" strip
        self.assertTrue(tag[200, 40] and tag[850, 690])                     # the yellow corner pieces
        self.assertFalse(tag[110, 150])                                      # its TAG TEAM banner stays

    def test_finds_dark_keylined_text_and_not_plain_art(self):
        rng = np.random.default_rng(0)
        img = Image.fromarray((rng.uniform(140, 200, (1024, 733, 3))).astype(np.uint8))
        d = ImageDraw.Draw(img)
        f = ImageFont.load_default(size=26)
        d.text((60, 640), "Discard a card from your hand. Then draw.", font=f, fill=(30, 30, 30),
               stroke_width=2, stroke_fill=(255, 255, 255))
        d.ellipse([400, 520, 470, 590], fill=(20, 20, 20))       # dark art blob with no keyline
        bands, badges, glyphs = gx.find_text(np.asarray(img).astype(np.float32), banner=722, top=480)
        self.assertTrue(any(b.y0 <= 652 <= b.y1 for b in bands))
        self.assertFalse(any(b.y0 <= 555 <= b.y1 for b in bands))
        self.assertTrue(glyphs[645:665, 80:300].any())
        self.assertFalse(glyphs[:470].any())                         # nothing above the text's zone

    def test_text_zone_starts_at_the_lowest_anchors(self):
        """Cost icons on the first slot mark the attacks: only as many as the card has count, from the banner up (a
        circle in the art above is not one); a block with none is allowed for by estimate."""
        img = np.full((1024, 733, 3), 150, np.uint8)
        for cy in (420, 600, 660):                                    # 420: a stray circle in the art
            cv_x, r = int(round(gx.ICON_X0)), 18
            pil = Image.fromarray(img)
            ImageDraw.Draw(pil).ellipse([cv_x - r, cy - r, cv_x + r, cy + r], fill=(240, 240, 240),
                                        outline=(20, 20, 20), width=3)
            img = np.asarray(pil).copy()
        rgb = img.astype(np.float32)
        two = {"attacks": [{"cost": ["Fire"], "name": "A"}, {"cost": ["Fire"], "name": "B"}, GX_ATTACK]}
        self.assertAlmostEqual(gx.anchors(rgb, two, 722), 600 - gx.ICON_HALF - gx.ZONE_MARGIN, delta=1.5)
        free_first = {"attacks": [{"cost": [], "name": "Free", "effect": ""}, *two["attacks"]]}
        self.assertAlmostEqual(gx.anchors(rgb, free_first, 722),
                               600 - gx.ICON_HALF - gx.BLOCK_EST - gx.ZONE_MARGIN, delta=1.5)
        self.assertEqual(gx.anchors(rgb, {"attacks": [GX_ATTACK]}, 722), 722)      # nothing above the banner




@unittest.skipUnless(os.environ.get("SVRESTYLE_FONTS"), "needs the Gill Sans faces (SVRESTYLE_FONTS)")
class LongNames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ts.configure(os.environ["SVRESTYLE_FONTS"])

    def name(self, name):
        prof = {"ink": np.zeros(3, np.float32), "light_text": False}
        canvas = np.zeros((1024, 733, 4), np.float32)
        # Absol ex's logo as frame.ex_logo gives it: drawn 261-338 of a 100 px crop at (256, 34)
        logo = ((np.zeros((62, 100, 3), np.float32), np.zeros((62, 100), np.float32), 256, 34, (256, 34)), 261, 338)
        with warnings.catch_warnings(record=True) as caught, \
             mock.patch.object(compose, "hp_coverage", return_value=np.zeros((1024, 733), np.float32)), \
             mock.patch.object(compose.frame, "ex_logo", return_value=logo):
            warnings.simplefilter("always")
            xscale = compose.name_bar_text(canvas, {"prefix": "", "name": name, "hp": "240"}, prof)
        return xscale, [str(w.message) for w in caught]

    def test_a_tag_teams_names_get_smaller_before_narrower(self):
        xscale, notes = self.name("Naganadel & Guzzlord")
        self.assertAlmostEqual(xscale, compose.NAME_MIN_XSCALE)
        self.assertFalse(notes)

    def test_a_short_name_is_as_before(self):
        xscale, notes = self.name("Tapu Lele")
        self.assertAlmostEqual(xscale, compose.NAME_MAX_XSCALE)


class RuleBox(unittest.TestCase):
    def test_tag_team_rule_sets_a_three_in_the_twos_place(self):
        canvas = np.full((1024, 733, 4), 200, np.float32)
        x0, y0, x1, y1 = compose.RULE_DIGIT_BOX
        canvas[957:968, 542:549, :3] = 24                   # the printed "2"
        if not os.environ.get("SVRESTYLE_FONTS"):
            self.skipTest("needs the Gill Sans faces (SVRESTYLE_FONTS)")
        ts.configure(os.environ["SVRESTYLE_FONTS"])
        compose.tag_team_rule(canvas)
        ink = canvas[y0:y1, x0:x1, 0] < 100
        self.assertTrue(ink.any())
        self.assertFalse(ink[:, :2].any())                   # set where the "2" stood, not beside it
        np.testing.assert_array_equal(canvas[:y0], 200)     # nothing else touched
        np.testing.assert_array_equal(canvas[y1:], 200)


class BorderStyle(unittest.TestCase):
    def test_only_the_border_changes(self):
        rng = np.random.default_rng(1)
        scan = np.dstack([rng.uniform(0, 255, (1024, 733, 3)), np.full((1024, 733), 255)]).astype(np.float32)
        template = np.dstack([np.full((1024, 733, 3), 222), np.full((1024, 733), 200)]).astype(np.float32)
        with mock.patch("svrestyle.meframe.template", return_value=template),              mock.patch.object(ts, "rounded_box", side_effect=lambda x0, y0, x1, y1, r: self.box(x0, y0, x1, y1)):
            out = gx.reborder(scan, "Fire")
        np.testing.assert_array_equal(out[300:900, 100:600, :3], scan[300:900, 100:600, :3])   # the print kept
        np.testing.assert_array_equal(out[500, :20, :3], 222)                                   # the new border
        np.testing.assert_array_equal(out[1010, 300, :3], 222)
        np.testing.assert_array_equal(out[30, 30, :3], 222)                                     # a chamfered corner
        np.testing.assert_array_equal(out[60, 24, :3], scan[60, 24, :3])                        # the tab's left end
        np.testing.assert_array_equal(out[..., 3], 200)                                         # its corners

    @staticmethod
    def box(x0, y0, x1, y1):
        m = np.zeros((1024, 733), np.float32)
        m[y0:y1, x0:x1] = 1
        return m

    def test_only_for_gx(self):
        v = {"old_frame": "v"}
        with self.assertRaises(SystemExit):
            compose.compose("swsh6-99", compose.Options(style="border"), card=v)

    def test_exported_as_the_gx_it_still_is(self):
        rec = export.tcgdex_record(read(name="Pikachu & Zekrom GX", suffix="TAG TEAM-GX"), "ex", "customtt", "001",
                                   {"id": "sm9-33", "style": "border"})
        self.assertEqual((rec["name"], rec["suffix"]), ("Pikachu & Zekrom GX", "TAG TEAM-GX"))
        self.assertNotIn("subtypes", rec)


class PrintPanel(unittest.TestCase):
    def test_the_panel_tints_the_art_from_the_bar_down(self):
        art = np.dstack([np.full((1024, 733, 3), 100), np.full((1024, 733), 255)]).astype(np.float32)
        with mock.patch.object(compose.frame, "sv_panel_params",
                               return_value=(np.array([150, 120, 90], np.float32), np.array([0.25, 0.2, 0.2], np.float32))):
            out = compose.frame.sv_panel(art, "Fire", top=450)
        np.testing.assert_array_equal(out[449], art[449])                       # the art window above: as it was
        np.testing.assert_allclose(out[600, 300, :3], [175, 140, 110])          # a + b * art
        np.testing.assert_array_equal(out[600, 10], art[600, 10])               # the border's columns untouched

    def test_a_gx_defaults_to_the_mega_frame_a_v_to_the_full_art(self):
        from svrestyle import cli
        with mock.patch.object(tcg, "card", return_value=gx_card()):
            self.assertEqual(cli.default_style("sm2-60"), "mega")
        with mock.patch.object(tcg, "card", return_value={"name": "Galarian Slowking V", "category": "Pokemon",
                                                          "stage": "Basic"}):
            self.assertEqual(cli.default_style("swsh6-99"), "hybrid")




if __name__ == "__main__":
    unittest.main()
