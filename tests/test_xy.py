"""Scarlet & Violet ex -> XY (Generation 6) Pokemon-EX (xycompose.py, xyframe.py): pure logic, checked against what
real XY prints print. No network or model: TCGdex answers are mocked with the cards' own records; the text checks need
the fonts (SVRESTYLE_FONTS).
Run: python -m unittest discover tests"""
import os
import unittest
from unittest import mock

import numpy as np

from svrestyle import tcg, xycompose, xyframe
from svrestyle import typeset as ts

GRENINJA_EX = {   # TCGdex svp-054
    "category": "Pokemon", "id": "svp-054", "illustrator": "takuyoa", "localId": "054", "name": "Greninja ex",
    "rarity": "Promo", "set": {"cardCount": {"official": 225, "total": 226}, "id": "svp", "name": "SVP Black Star Promos"},
    "hp": 300, "types": ["Water"], "evolveFrom": "Frogadier", "stage": "Stage2", "suffix": "ex",
    "attacks": [
        {"cost": ["Colorless"], "name": "Stealthy Shuriken",
         "effect": "This attack does 40 damage to 1 of your opponent's Pokémon. (Don't apply Weakness and Resistance "
                   "for Benched Pokémon.)"},
        {"cost": ["Water", "Water"], "name": "Torrential Slash", "damage": "120+",
         "effect": "If your opponent's Active Pokémon already has any damage counters on it, this attack does 120 more "
                   "damage."}],
    "weaknesses": [{"type": "Lightning", "value": "×2"}], "retreat": 1, "regulationMark": "G",
}
SVP = {"id": "svp", "releaseDate": "2023-01-01", "cardCount": {"official": 225}}


def card_of(record, set_info=SVP):
    with mock.patch.object(tcg, "card", return_value=record), mock.patch.object(tcg, "set_info", return_value=set_info):
        return xycompose.read_card(record["id"])


class ReadCard(unittest.TestCase):
    def test_greninja_ex_promo(self):
        c = card_of(GRENINJA_EX)
        self.assertEqual((c["name"], c["type"], c["hp"], c["stage"], c["evolves_from"]),
                         ("Greninja", "Water", "300", 2, "Frogadier"))
        self.assertEqual((c["number"], c["promo"], c["year"]), ("SV054", True, "2023"))   # as XY prints XY20
        self.assertEqual(c["weakness"], {"type": "Lightning", "value": "×2"})
        self.assertEqual(c["retreat"], 1)
        self.assertIn("opponent’s", c["attacks"][0]["effect"])                           # curly, as printed

    def test_set_number(self):
        record = {**GRENINJA_EX, "id": "sv02-061", "localId": "61",
                  "set": {"id": "sv02", "cardCount": {"official": 193}}}
        c = card_of(record, {"id": "sv02", "releaseDate": "2023-06-09", "cardCount": {"official": 193}})
        self.assertEqual((c["number"], c["promo"]), ("061/193", False))

    def test_refused(self):
        for record, why in (({**GRENINJA_EX, "name": "Greninja V", "id": "swsh8-73"}, "only Scarlet & Violet"),
                            ({**GRENINJA_EX, "name": "Mega Greninja ex", "id": "me04-022"}, "Mega ex"),
                            ({**GRENINJA_EX, "types": ["Fire"]}, "no XY EX references")):
            with self.subTest(record["name"]), self.assertRaises(SystemExit) as e:
                card_of(record)
            self.assertIn(why, str(e.exception))

    def test_xy_wording(self):
        self.assertEqual(xycompose.xy_wording("If your Pokémon ex is Knocked Out"),
                         "If your Pokémon-EX is Knocked Out")
        self.assertEqual(xycompose.xy_wording("Search your deck for an Energy card."), "Search your deck for an Energy card.")


class Layout(unittest.TestCase):
    def test_attack_names_on_xy_tab_stops(self):
        # Greninja-EX XY20 (costs 1, 3): 203; Kyogre-EX xy5-54 (2, 4): 240; Wailord-EX xy5-38 (5): 289
        self.assertEqual(xycompose.name_tab([1, 3]), 203)
        self.assertEqual(xycompose.name_tab([2, 4]), 240)
        self.assertEqual(xycompose.name_tab([5]), 289)
        self.assertEqual(xycompose.name_tab([1, 2]), 203)
        self.assertEqual(xycompose.name_tab([]), 203)

    def test_blocks_where_xy20_prints_them(self):
        # XY20: Sharpshooting (3 lines) baseline 619-620, Aqua Blast (1 line) 782-783
        first, second = xycompose.block_bases([3, 1])
        self.assertLessEqual(abs(first - 619.5), 1)
        self.assertLessEqual(abs(second - 782.5), 1)

    def test_long_text_moves_up(self):
        bases = xycompose.block_bases([4, 4])
        last = bases[-1] + xycompose.NAME_TO_BODY + xycompose.BODY_PITCH * 3
        self.assertLessEqual(last, xycompose.BLOCK_BOTTOM)
        self.assertLess(bases[0], xycompose.BLOCK_TOP + xycompose.ATK_CAP)


class Busy(unittest.TestCase):
    def test_panel_and_full_art(self):
        flat = np.full((1024, 733, 4), 255, np.float32)
        flat[..., :3] = (120, 190, 230)
        self.assertFalse(xycompose.busy(flat))
        rng = np.random.default_rng(1)
        art = flat.copy()
        art[..., :3] = rng.uniform(0, 255, (1024, 733, 1))
        self.assertTrue(xycompose.busy(art))


class Shapes(unittest.TestCase):
    def test_polygon_coverage(self):
        a = xyframe.poly_alpha([(100, 100), (200, 100), (200, 150), (100, 150)])
        self.assertAlmostEqual(float(a.sum()), 100 * 50, delta=60)
        self.assertEqual(float(a[125, 150]), 1.0)
        self.assertEqual(float(a[90, 150]), 0.0)

    def test_window_bar_rows(self):
        rows = xyframe._rows(xyframe.TUBE, 506, 535)
        self.assertEqual(rows.shape, (29, 3))
        np.testing.assert_allclose(rows[518 - 506], xyframe.TUBE[518])      # the gold line
        np.testing.assert_allclose(rows[512 - 506], (8, 6, 5.5), atol=1)    # black between measured rows

    def test_references_share_one_scan_colouring(self):
        for type_name, refs in xyframe.REFS.items():
            self.assertTrue(set(refs["bar"]) <= set(refs["basic"]) | {"xyp-XY133"}, type_name)
            self.assertIn(xyframe.GRENINJA_EX, refs["basic"])


@unittest.skipUnless(os.environ.get("SVRESTYLE_FONTS"), "needs the Gill Sans faces (SVRESTYLE_FONTS)")
class Text(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ts.configure(os.environ["SVRESTYLE_FONTS"])

    def test_justified_by_word_spaces(self):
        size = xycompose.size_for(xycompose.BODY_FACE, xycompose.BODY_CAP)
        width = xycompose.BODY_RIGHT - xycompose.BODY_X
        lines = xycompose.word_lines(GRENINJA_EX["attacks"][1]["effect"], width, size)
        self.assertGreaterEqual(len(lines), 2)
        items = xycompose.body_items(lines, size, xycompose.BODY_X, 700, width)
        for i, line in enumerate(lines[:-1]):          # every full line ends at the right edge
            last = [it for it in items if it["base"] == 700 + i * xycompose.BODY_PITCH][-1]
            right = last["x"] + ts.length(last["text"], last["face"], size)
            self.assertAlmostEqual(right, xycompose.BODY_RIGHT, delta=0.5)
        first = [it for it in items if it["base"] == 700]
        self.assertEqual(first[0]["x"], xycompose.BODY_X)

    def test_reminder_text_is_italic(self):
        size = xycompose.size_for(xycompose.BODY_FACE, xycompose.BODY_CAP)
        lines = xycompose.word_lines(GRENINJA_EX["attacks"][0]["effect"], 605, size)
        faces = {w: f for line in lines for w, f in line}
        self.assertEqual(faces["This"], xycompose.BODY_FACE)
        self.assertEqual(faces["(Don’t"] if "(Don’t" in faces else faces["(Don't"], xycompose.italic())


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------- XY Pokemon-EX -> Scarlet & Violet ex (xyex.py)
from svrestyle import xyex  # noqa: E402

ASH_GRENINJA_EX = {   # TCGdex xyp-XY133
    "category": "Pokemon", "id": "xyp-XY133", "illustrator": "5ban Graphics", "localId": "XY133",
    "name": "Ash Greninja EX", "rarity": "Promo", "set": {"cardCount": {"official": 211}, "id": "xyp"},
    "hp": 170, "types": ["Water"], "suffix": "EX",
    "attacks": [
        {"cost": ["Water", "Colorless"], "name": "Dancing Shuriken",
         "effect": "Flip 3 coins. This attack does 20 damage times the number of heads to 1 of your opponent's Pokémon. "
                   "(Don't apply Weakness and Resistance for Benched Pokémon.)"},
        {"cost": ["Water", "Water", "Colorless"], "name": "Ninja Blade", "damage": 130,
         "effect": "This Pokémon can't use Ninja Blade during your next turn."}],
    "weaknesses": [{"type": "Grass", "value": "×2"}], "retreat": 1,
}
XYP = {"id": "xyp", "releaseDate": "2013-10-12", "abbreviation": {"official": "XYP"}, "cardCount": {"official": 211}}


def xy_card_of(record, set_info=XYP, year="2016"):
    with mock.patch.object(tcg, "card", return_value=record), mock.patch.object(tcg, "set_info", return_value=set_info), \
            mock.patch.object(tcg, "scan", return_value=None), mock.patch.object(xyex, "printed_year", return_value=year):
        return xyex.read_card(record["id"])


class FromXY(unittest.TestCase):
    def test_ash_greninja_ex_promo(self):
        c = xy_card_of(ASH_GRENINJA_EX)
        self.assertEqual((c["name"], c["prefix"], c["type"], c["hp"], c["stage"]), ("Ash-Greninja", "", "Water", "170", 0))
        # as Scarlet & Violet promos print it: set box, three-figure number, the Black Star mark; no regulation mark
        self.assertEqual((c["set_code"], c["number"], c["rarity_mark"], c["reg_mark"]), ("XYP", "133", "promo", ""))
        self.assertEqual(c["year"], "2016")                      # the print's, not the promo set's 2013
        self.assertIn("opponent’s", c["attacks"][0]["effect"])
        self.assertEqual(c["weakness"], {"type": "Grass", "value": "×2"})

    def test_set_card(self):
        record = {**ASH_GRENINJA_EX, "id": "xy5-54", "localId": "54", "name": "Kyogre EX",
                  "set": {"id": "xy5", "cardCount": {"official": 160}}}
        c = xy_card_of(record, {"id": "xy5", "releaseDate": "2015-02-04", "abbreviation": {"official": "PRC"},
                                "cardCount": {"official": 160}})
        self.assertEqual((c["name"], c["number"], c["set_code"], c["rarity_mark"], c["year"]),
                         ("Kyogre", "054/160", "PRC", "double", "2015"))

    def test_refused(self):
        for record, why in (({**ASH_GRENINJA_EX, "name": "M Blastoise EX", "id": "xy1-30", "stage": "MEGA"}, "Mega"),
                            ({**ASH_GRENINJA_EX, "name": "Greninja ex", "id": "svp-054"}, "only XY Pokemon-EX"),
                            ({**ASH_GRENINJA_EX, "types": ["Fire"]}, "no XY frame")):
            with self.subTest(record["name"]), self.assertRaises(SystemExit) as e:
                xy_card_of(record)
            self.assertIn(why, str(e.exception))

    def test_sv_wording(self):
        self.assertEqual(xyex.sv_wording("If your Pokémon-EX is Knocked Out"), "If your Pokémon ex is Knocked Out")

    def test_is_xy_ex(self):
        with mock.patch.object(tcg, "card", return_value={"name": "Ash Greninja EX"}):
            self.assertTrue(xyex.is_xy_ex("xyp-XY133"))
            self.assertFalse(xyex.is_xy_ex("swsh8-73"))
        with mock.patch.object(tcg, "card", return_value={"name": "Greninja"}):
            self.assertFalse(xyex.is_xy_ex("xy1-41"))

    def test_printed_year(self):
        rng = np.random.default_rng(3)
        figures = {d: rng.uniform(0, 1, (17, 20)).astype(np.float32) for d in "456"}
        with mock.patch.object(xyex, "_year_templates", return_value={d: [t] for d, t in figures.items()}):
            with mock.patch.object(xyex, "_year_ink", return_value=figures["6"]):
                self.assertEqual(xyex.printed_year(None, "2013"), "2016")
            flat = np.full((17, 20), 0.5, np.float32)
            flat[0, 0] = 0.6
            with mock.patch.object(xyex, "_year_ink", return_value=flat):  # nothing stands out: the set's year
                self.assertEqual(xyex.printed_year(None, "2013"), "2013")

    def test_window_lands_on_the_sv_window(self):
        cx, cy = xyex.ZOOM_CENTRE
        to_sv = lambda x, c: c + (x - c) * xyex.ART_ZOOM
        self.assertLess(to_sv(52, cx), 28)                        # XY133's side strips (to 52, from 679) under the
        self.assertGreater(to_sv(679, cx), 704)                   # SV border (x < 28, x >= 704)
        self.assertLess(to_sv(110, cy), 100)                      # the window's top under the SV name bar
        self.assertGreater(to_sv(506, cy), 520)                   # its bottom bar under the SV window bar and panel

    def test_panel_keeps_a_flat_fill_flat(self):
        from svrestyle import compose
        gradient = np.linspace((20, 40, 60), (220, 240, 255), 33).astype(np.float32)
        art = np.full((1024, 733, 4), 255, np.float32)
        art[..., :3] = 210 + np.random.default_rng(5).normal(0, 3, (1024, 733, 1))    # LaMa's near-flat water
        rows = (slice(487, 996), slice(28, 704))
        by_rank = compose.panel(art, gradient)[rows][..., :3]
        as_is = compose.panel(art, gradient, contrast=xyex.PANEL_CONTRAST)[rows][..., :3]
        spread = lambda img: float(img.reshape(-1, 3).std(axis=0).mean())   # per channel, over the panel
        self.assertGreater(spread(by_rank), 50)                   # ranks stretch 3 levels of noise over the panel
        self.assertLess(spread(as_is), 3)                         # its brightness as it is keeps it smooth


class PopOut(unittest.TestCase):
    """Art over the XY frame set over the Scarlet & Violet one (xyex.popout_layer)."""
    H, W = 1024, 733

    def test_a_shape_on_a_strip_must_go_on_into_the_art(self):
        rgb = np.full((self.H, self.W, 3), 200, np.float32)
        shape = np.zeros((self.H, self.W), bool)
        shape[200:220, 40:53] = True                               # on the left strip, up to the window's edge
        rgb[200:220, 40:53] = (20, 80, 200)
        self.assertIsNone(xyex._comes_out(shape, rgb))             # the window past it is not like it: art seen
        rgb[200:220, 53:70] = (25, 85, 205)                        # through the strip; the Pokemon reaching out
        self.assertEqual(xyex._comes_out(shape, rgb), "strip")     # of the window goes on into it
        bubble = np.zeros((self.H, self.W), bool)
        bubble[300:320, 690:706] = True                            # on the right strip, in from the card's edge
        rgb[300:320, 690:715] = (120, 190, 230)
        self.assertEqual(xyex._comes_out(bubble, rgb), "strip")

    def test_a_foot_over_the_panels_edge_left_of_its_words(self):
        rgb = np.full((self.H, self.W, 3), 200, np.float32)
        foot = np.zeros((self.H, self.W), bool)
        foot[560:600, 30:50] = True                             # over the panel's edge, under the bar, left of the words
        rgb[560:600, 30:50] = (40, 110, 200)
        self.assertIsNone(xyex._comes_out(foot, rgb))           # the card's edge past it is not like it
        rgb[560:600, 18:30] = (45, 115, 205)                    # it goes on past the panel's edge (off the SV card)
        self.assertEqual(xyex._comes_out(foot, rgb), "strip")

    def test_a_leg_comes_down_out_of_the_window_and_nothing_lies_alone_on_the_panel(self):
        rgb = np.full((self.H, self.W, 3), 200, np.float32)
        leg, alone = np.zeros((2, self.H, self.W), bool)
        b0 = xyframe.WINDOW_BAR[0]
        leg[b0:b0 + 30, 300:320] = True
        alone[800:840, 600:690] = True                             # a light of the art seen through the panel
        self.assertEqual(xyex._comes_out(leg, rgb), "bar")
        self.assertIsNone(xyex._comes_out(alone, rgb))

    def test_a_leg_crosses_the_sv_window_bar_down_to_its_tip(self):
        from svrestyle import frame
        sky, water, blue = (240, 240, 245), (150, 200, 235), (30, 90, 180)
        art = np.empty((self.H, self.W, 4), np.float32)
        art[..., 3] = 255
        band = (frame.BAR_Y0 - 6, frame.BAR_Y1 + 4)
        art[:band[1], :, :3] = sky                                 # behind the bar: the window's sky
        art[band[1]:, :, :3] = water                               # under it: the water the panel lies over
        art[450:570, 300:330, :3] = blue                           # the leg, to its tip
        art[560:562, 330:380, :3] = blue                           # a streak of the water off it, 2 px
        alpha = np.zeros((self.H, self.W), np.float32)
        alpha[530:545, 300:330] = 1                                # where it ran over the XY window bar
        grown = xyex.grow_legs(alpha, art, band, (frame.INNER_X0, frame.INNER_X1))
        self.assertGreater(grown[frame.BAR_Y0 + 5:frame.BAR_Y1 - 5, 305:325].min(), 0.9)    # across the SV bar
        self.assertGreater(grown[560:567, 305:325].min(), 0.9)     # down to its tip
        self.assertLess(grown[frame.BAR_Y0:frame.BAR_Y1, 340:].max(), 0.1)                  # not the sky
        self.assertLess(grown[575:, :].max(), 0.1)                 # not the water under its tip
        self.assertLess(grown[560:562, 345:380].max(), 0.1)        # nor the streak

    @unittest.skipUnless(os.environ.get("SVRESTYLE_CACHE"), "needs the scans' cache (SVRESTYLE_CACHE)")
    def test_ash_greninja_bleeds_over_the_border_and_bar_only(self):
        from svrestyle import frame
        art, _ = xyex.clean_art("xyp-XY133")
        _, alpha = xyex.popout_layer("xyp-XY133", art)
        on = alpha > 0.5
        self.assertGreater(on[100:530, :frame.INNER_X0].sum(), 600)          # its blade, a bubble, a fin: left border
        self.assertGreater(on[100:560, frame.INNER_X1:].sum(), 1500)         # its arm: the right border
        self.assertGreater(on[frame.BAR_Y0:frame.BAR_Y1, frame.INNER_X0:frame.INNER_X1].sum(), 2500)  # legs, the bar
        self.assertEqual(int(on[620:, 40:].sum()), 0)                        # no scraps on the panel or the rule box,
        self.assertEqual(int(on[660:].sum()), 0)                             # its left foot's toe the lowest


class WaterRoundThePanel(unittest.TestCase):
    """A Scarlet & Violet Water print's splash over its border, set round the converted card's panel."""
    H, W = 1024, 733
    PLAIN, SPLASH = (150, 150, 155), (200, 225, 245)

    def frames(self):
        from svrestyle import frame
        plain = np.zeros((self.H, self.W, 4), np.float32)
        plain[..., :3] = self.PLAIN
        yy, xx = np.mgrid[:self.H, :self.W]
        plain[..., 3] = 255 * ((xx < frame.INNER_X0) | (xx >= frame.INNER_X1) | (yy >= frame.PANEL_Y1))
        scan = plain.copy()
        scan[..., 3] = 255
        scan[700:760, 5:25, :3] = self.SPLASH                  # over the border round the panel
        scan[200:260, 5:25, :3] = self.SPLASH                  # over the border round the art window
        scan[700:760, 300:400, :3] = self.SPLASH               # behind the panel
        scan[997:, 150:600, :3] = self.SPLASH                  # under the bottom border's copyright line ...
        scan[1003:1011, 250:256, :3] = scan[1003:1011, 270:276, :3] = 40     # ... its letters
        scan[600:640, 710:725, :3] = np.add(self.PLAIN, 8)    # the print's own border a shade off ours
        return plain, scan

    def test_splash_lifted_off_the_print_round_the_panel_only(self):
        from svrestyle import frame
        plain, scan = self.frames()
        with mock.patch.object(frame, "common_frame", return_value=plain), mock.patch.object(tcg, "scan", return_value=scan):
            rgb, alpha = frame.border_splash("Water")
            self.assertIsNone(frame.border_splash("Fire"))
        self.assertGreater(alpha[710:750, 8:22].min(), 0.9)
        self.assertEqual(alpha[200:260].max(), 0)               # the Pokemon's own pop-out has the upper border
        self.assertEqual(alpha[:frame.PANEL_Y1, frame.INNER_X0:frame.INNER_X1].max(), 0)    # not the panel
        self.assertEqual(alpha[600:640, 710:725].max(), 0)      # nor a shade of the print's own border
        self.assertLess(np.abs(rgb[1005:1009, 252:254] - self.SPLASH).max(), 30)   # its letters filled from the splash
        self.assertGreater(alpha[1005:1009, 252:254].min(), 0.9)                    # it runs on under the card's own

    def test_layered(self):
        red, blue = np.zeros((2, 2, 3), np.float32), np.zeros((2, 2, 3), np.float32)
        red[..., 0], blue[..., 2] = 255, 255
        rgb, alpha = xyex.layered((red, np.array([[1, 0], [0, 1]], np.float32)),
                                  (blue, np.array([[0.5, 0], [0, 0]], np.float32)))
        np.testing.assert_allclose(alpha, [[1, 0], [0, 1]])
        np.testing.assert_allclose(rgb[0, 0], (127.5, 0, 127.5))    # the pop-out half over the splash
        np.testing.assert_allclose(rgb[1, 1], (255, 0, 0))

    @unittest.skipUnless(os.environ.get("SVRESTYLE_CACHE"), "needs the scans' cache (SVRESTYLE_CACHE)")
    def test_svp054_splash(self):
        from svrestyle import frame
        _, alpha = frame.border_splash("Water")
        on = alpha > 0.5
        self.assertGreater(on[540:996, :frame.INNER_X0].sum(), 2500)     # down the left border
        self.assertGreater(on[540:996, frame.INNER_X1:].sum(), 2500)     # the right
        self.assertGreater(on[frame.PANEL_Y1:].sum(), 6000)              # and along the bottom
        self.assertEqual(int(on[:frame.SPLASH_ROWS[0]].sum()), 0)
        self.assertEqual(int(on[:frame.PANEL_Y1, frame.INNER_X0:frame.INNER_X1].sum()), 0)


class WaterUnderThePanel(unittest.TestCase):
    """The water a Scarlet & Violet Water print shows behind its panel, under the converted card's (xyex.panel_water)."""
    H, W = 1024, 733

    def test_its_brightness_under_the_panel_only(self):
        from svrestyle import frame, xycompose
        from svrestyle.imaging import luminance
        art = np.full((self.H, self.W, 4), 255, np.float32)
        art[..., :3] = 200
        water = np.full((self.H, self.W, 4), 255, np.float32)
        water[..., :3] = 150
        water[600:700, 60:70, :3] = 250                        # a splash streak by the panel's left edge
        water[600:700, 360:370, :3] = 250                      # one behind the text
        water[600:700, 30:34, :3] = 250                        # the print's own panel rim
        water[200:300, 300:400, :3] = 250                      # its Pokemon, in the art window
        with mock.patch.object(xycompose, "clean_art", return_value=(water, None)):
            out = xyex.panel_water(art, "Water")
            self.assertIs(xyex.panel_water(art, "Fire"), art)
        np.testing.assert_array_equal(out[:frame.BAR_Y1], art[:frame.BAR_Y1])     # the window and its bar untouched
        lift = lambda y, x: float(luminance(out[y, x, :3]) - 200)
        swing = xyex.PANEL_WATER[0] * 100                                         # its 100-level streak, swung
        self.assertAlmostEqual(lift(650, 65), swing, delta=swing * 0.1)           # in full by the edge
        self.assertAlmostEqual(lift(650, 365), swing * xyex.PANEL_WATER[2], delta=swing * 0.05)   # faint behind the text
        self.assertAlmostEqual(lift(650, 32), 0, delta=0.5)                       # not the print's own rim
        self.assertAlmostEqual(lift(800, 365), 0, delta=0.5)                      # its flat water changes nothing

    @unittest.skipUnless(os.environ.get("SVRESTYLE_CACHE"), "needs the scans' cache (SVRESTYLE_CACHE)")
    def test_svp054_water_under_ash_greninja_ex(self):
        from svrestyle import frame
        from svrestyle.imaging import luminance
        art, _ = xyex.clean_art("xyp-XY133")
        out = xyex.panel_water(art, "Water")
        np.testing.assert_array_equal(out[:frame.BAR_Y1], art[:frame.BAR_Y1])
        lum = lambda img, rows, cols: luminance(img[rows, cols, :3])
        band, middle = (slice(600, 980), slice(40, 140)), (slice(620, 860), slice(250, 480))
        self.assertGreater(lum(out, *band).std(), lum(art, *band).std() + 10)    # its splash by the left edge
        change = float(np.abs(lum(out, *middle) - lum(art, *middle)).mean())
        self.assertTrue(3 < change < 20, change)                                  # faint behind the text


class LegsAcrossTheBar(unittest.TestCase):
    """The legs' outlines across the SV window bar (xyex.cut_legs) and the bubbles they hold (xyex.held_bubbles)."""
    H, W = 1024, 733
    SKY, WATER, BLUE = (245, 245, 248), (150, 200, 235), (30, 90, 180)

    def art(self):
        from svrestyle import frame
        art = np.empty((self.H, self.W, 4), np.float32)
        art[..., 3] = 255
        art[:frame.BAR_Y1 + 4, :, :3] = self.SKY
        art[frame.BAR_Y1 + 4:, :, :3] = self.WATER
        art[440:575, 300:340, :3] = self.BLUE                   # a leg down across the bar
        return art

    def test_the_cut_follows_the_leg(self):
        from svrestyle import frame
        alpha = np.zeros((self.H, self.W), np.float32)
        alpha[440:550, 300:340] = 1                             # what its colours gave: short of its tip ...
        alpha[495:510, 312:340] = 0                             # ... and a notch across it
        out = xyex.cut_legs(alpha, self.art())
        self.assertGreater(out[497:508, 316:336].min(), 0.9)    # the notch closed
        self.assertGreater(out[552:572, 305:335].min(), 0.9)    # on to its tip
        self.assertLess(out[frame.BAR_Y0:frame.BAR_Y1, 360:].max(), 0.05)                  # not the sky
        self.assertLess(out[540:, 360:].max(), 0.05)            # nor the water
        np.testing.assert_array_equal(out[:frame.BAR_Y0 - 6], alpha[:frame.BAR_Y0 - 6])  # the window as it was

    def test_where_the_print_stood_out_the_cut_may_take_a_pale_part(self):
        art = self.art()
        art[530:570, 260:300, :3] = (231, 231, 183)             # a pale sole at the leg's side
        alpha = np.zeros((self.H, self.W), np.float32)
        alpha[440:575, 300:340] = 1
        maybe = np.zeros((self.H, self.W), bool)
        maybe[530:570, 280:300] = True                          # half of it stood out from the print's frame
        self.assertGreater(xyex.cut_legs(alpha, art, maybe)[535:565, 264:296].min(), 0.9)    # all of it comes
        self.assertLess(xyex.cut_legs(alpha, art)[535:565, 264:296].max(), 0.1)              # not by colour alone
        self.assertLess(xyex.cut_legs(alpha, art, maybe)[535:565, 180:245].max(), 0.05)      # nor the water by it

    def test_each_leg_is_cut_on_its_own(self):
        art = self.art()
        art[440:575, 560:600, :3] = self.BLUE                   # a second leg across the card ...
        art[530:570, 260:300, :3] = (231, 231, 183)             # ... while the first has a pale sole
        alpha = np.zeros((self.H, self.W), np.float32)
        alpha[440:575, 300:340] = alpha[440:550, 560:600] = 1
        maybe = np.zeros((self.H, self.W), bool)
        maybe[530:570, 280:300] = True
        both = xyex.cut_legs(alpha, art, maybe)
        alone = alpha.copy()
        alone[:, :450] = 0
        np.testing.assert_array_equal(both[:, 450:], xyex.cut_legs(alone, art)[:, 450:])   # the sole changes nothing there

    def test_a_cut_keeps_only_what_joins_the_leg(self):
        art = self.art()
        art[545:560, 355:365, :3] = self.BLUE                   # a dark streak 15 px off the leg, as blue as it
        alpha = np.zeros((self.H, self.W), np.float32)
        alpha[440:575, 300:340] = 1
        out = xyex.cut_legs(alpha, art)
        self.assertGreater(out[460:570, 305:335].min(), 0.9)
        self.assertLess(out[545:560, 355:365].max(), 0.05)

    def test_a_clear_bubble_a_leg_holds_comes_whole(self):
        from svrestyle import frame
        art = self.art()
        yy, xx = np.mgrid[:self.H, :self.W]

        def bubble(cx, colour):
            d = np.hypot(xx - cx, yy - 505)
            art[d < 45, :3] = colour
            art[(d >= 42) & (d < 46), :3] = (90, 150, 210)      # its rim
        bubble(250, (238, 242, 246))                            # held: the leg at its rim
        bubble(120, (238, 242, 246))                            # loose
        bubble(600, (40, 100, 200))                             # not clear water
        alpha = np.zeros((self.H, self.W), np.float32)
        alpha[440:575, 300:340] = 1
        out = xyex.held_bubbles(alpha, art)
        self.assertGreater(out[frame.BAR_Y0 + 5:frame.BAR_Y1 - 5, 230:270].min(), 0.9)    # across the bar
        self.assertGreater(out[535:545, 240:260].min(), 0.9)                               # and under it
        self.assertEqual(out[500:510, 115:125].max(), 0)
        self.assertEqual(out[500:510, 595:605].max(), 0)

    def test_the_hand_round_a_held_bubble_closes(self):
        art = self.art()
        yy, xx = np.mgrid[:self.H, :self.W]
        d = np.hypot(xx - 250, yy - 505)
        art[d < 45, :3] = (238, 242, 246)
        art[(d >= 42) & (d < 46), :3] = (90, 150, 210)
        alpha = np.zeros((self.H, self.W), np.float32)
        alpha[440:575, 300:340] = 1
        alpha[500:515, 300:312] = 0                             # by the bubble: its cuff, taken for the sky
        alpha[555:565, 300:316] = 0                             # away from it
        out = xyex.held_bubbles(alpha, art)
        self.assertGreater(out[502:513, 302:310].min(), 0.9)    # closed
        self.assertEqual(out[557:563, 302:314].max(), 0)        # left as it is

    @unittest.skipUnless(os.environ.get("SVRESTYLE_CACHE"), "needs the scans' cache (SVRESTYLE_CACHE)")
    def test_ash_greninja_ex_legs_and_bubble(self):
        art, _ = xyex.clean_art("xyp-XY133")
        _, alpha = xyex.popout_layer("xyp-XY133", art)
        for y, x in ((492, 520), (500, 318), (505, 141),      # the middle foot's top across the bar, the left
                     (540, 15), (540, 45), (615, 15), (625, 10),    # foot's tip, the bubble it holds; the left foot's
                     (515, 80), (545, 110)):                    # sole and toe; the wrist round the bubble
            self.assertGreater(alpha[y, x], 0.9, (y, x))
        for y, x in ((530, 470), (500, 610), (540, 470), (665, 10), (640, 60)):    # the sky and water round them
            self.assertLess(alpha[y, x], 0.1, (y, x))

    @unittest.skipUnless(os.environ.get("SVRESTYLE_CACHE"), "needs the scans' cache (SVRESTYLE_CACHE)")
    def test_ash_greninja_ex_toe_is_not_taken_for_print(self):
        scan = tcg.scan("xyp-XY133")
        for y, x in ((555, 30), (587, 52), (603, 55)):          # its toe, dark against the panel as words are
            self.assertTrue(xyframe.own_print(scan)[y, x], (y, x))
            self.assertFalse(xyex._own_print(scan)[y, x], (y, x))
        self.assertTrue(xyex._own_print(scan)[985, 45])        # the copyright line under it is still the print's


class ByHand(unittest.TestCase):
    """Outlines traced by hand on a print, over what the rules found (xyex.by_hand)."""
    H, W = 1024, 733

    def test_traced_outline_and_the_prints_colours_inside_its_zone(self):
        scan = np.full((self.H, self.W, 4), 255, np.float32)
        scan[..., :3] = (200, 60, 40)                          # the print
        colour = np.full((self.H, self.W, 3), 30, np.float32)  # the cleaned art's
        alpha = np.zeros((self.H, self.W), np.float32)
        alpha[100:300, 100:300] = 1                            # what the rules found
        hand = {"xyp-test": dict(art=[[(320, 120), (380, 120), (380, 180), (320, 180)]],
                                 not_art=[[(120, 250), (280, 250), (280, 290), (120, 290)]], zones=[(300, 100, 400, 200)])}
        with mock.patch.dict(xyex.HAND, hand):
            out_colour, out_alpha = xyex.by_hand("xyp-test", colour, alpha, colour, scan)
            same = xyex.by_hand("xyp-other", colour, alpha, colour, scan)
        self.assertGreater(out_alpha[130:170, 330:370].min(), 0.99)     # traced in
        self.assertLess(out_alpha[255:285, 130:270].max(), 0.01)        # traced out
        np.testing.assert_array_equal(out_alpha[110:240, 110:290], alpha[110:240, 110:290])
        np.testing.assert_allclose(out_colour[140:160, 340:360], np.broadcast_to([200, 60, 40], (20, 20, 3)), atol=1)
        np.testing.assert_array_equal(out_colour[400:500, 400:500], colour[400:500, 400:500])   # out of its zone
        self.assertIs(same[0], colour)
        self.assertIs(same[1], alpha)

    def test_a_shape_traced_to_decide_alone(self):
        from svrestyle import frame
        scan = np.full((self.H, self.W, 4), 255, np.float32)
        scan[..., :3] = (200, 60, 40)
        colour = np.full((self.H, self.W, 3), 30, np.float32)
        alpha = np.zeros((self.H, self.W), np.float32)
        alpha[540:560, 300:420] = 1                            # the rules' ragged outline round the leg ...
        alpha[600:610, 300:420] = 1                            # ... and a shape farther off
        alpha[300:320, 300:420] = 1                            # in the window
        leg = [(330, 500), (390, 500), (390, 580), (330, 580)]
        with mock.patch.dict(xyex.HAND, {"xyp-test": dict(alone=[leg], zones=[(320, 490, 400, 590)])}):
            out_colour, out_alpha = xyex.by_hand("xyp-test", colour, alpha, colour, scan)
        self.assertGreater(out_alpha[505:575, 335:385].min(), 0.99)     # inside: art
        self.assertLess(out_alpha[545:555, 318:329].max(), 0.01)        # within the margin (14 px): not
        self.assertLess(out_alpha[545:555, 392:402].max(), 0.01)
        np.testing.assert_array_equal(out_alpha[540:560, 300:312], alpha[540:560, 300:312])   # past it: as the rules
        np.testing.assert_array_equal(out_alpha[600:610], alpha[600:610])                     # found it
        np.testing.assert_array_equal(out_alpha[:frame.BAR_Y0 - 6], alpha[:frame.BAR_Y0 - 6])   # the window too
        np.testing.assert_allclose(out_colour[520:560, 345:375], np.broadcast_to([200, 60, 40], (40, 30, 3)), atol=1)

    def test_a_shape_added_is_not_cleared_by_ones_margin(self):
        scan = np.full((self.H, self.W, 4), 255, np.float32)
        colour = np.full((self.H, self.W, 3), 30, np.float32)
        alpha = np.zeros((self.H, self.W), np.float32)
        leg = [(330, 500), (390, 500), (390, 580), (330, 580)]
        arm = [(250, 520), (332, 520), (332, 530), (250, 530)]   # an arm traced on into the leg
        with mock.patch.dict(xyex.HAND, {"xyp-test": dict(alone=[leg], art=[arm])}):
            _, out_alpha = xyex.by_hand("xyp-test", colour, alpha, colour, scan)
        self.assertGreater(out_alpha[522:528, 252:330].min(), 0.99)       # inside the leg's margin, kept

    def test_a_traced_shape_takes_the_prints_colours_over_its_ink_test(self):
        scan = np.full((self.H, self.W, 4), 255, np.float32)
        scan[..., :3] = (200, 60, 40)
        colour = np.full((self.H, self.W, 3), 30, np.float32)
        alpha = np.zeros((self.H, self.W), np.float32)
        foot = [(40, 940), (90, 940), (90, 975), (40, 975)]    # over the print's weakness box (xyframe.ROW_BOXES)
        with mock.patch.dict(xyex.HAND, {"xyp-test": dict(art=[foot], zones=[(30, 930, 145, 985)])}):
            out_colour, _ = xyex.by_hand("xyp-test", colour, alpha, colour, scan)
        np.testing.assert_allclose(out_colour[948:968, 50:80], np.broadcast_to([200, 60, 40], (20, 30, 3)), atol=1)
        np.testing.assert_array_equal(out_colour[948:968, 110:135], colour[948:968, 110:135])   # the box's own print

    @unittest.skipUnless(os.environ.get("SVRESTYLE_CACHE"), "needs the scans' cache (SVRESTYLE_CACHE)")
    def test_ash_greninja_ex_other_leg(self):
        from svrestyle.imaging import luminance
        art, _ = xyex.clean_art("xyp-XY133")
        colour, alpha = xyex.popout_layer("xyp-XY133", art)
        for y, x in ((530, 525), (583, 585), (580, 631),      # the middle foot's pale side and tip, the leg's point;
                     (515, 420), (500, 470), (490, 320)):       # the hand's connector over the bar: its stem's foot,
            self.assertGreater(alpha[y, x], 0.9, (y, x))        # the arm on, the body over the left foot's tip
        for y, x in ((536, 515), (580, 620), (540, 610),      # the bar's gold by it, the water by the point, between,
                     (530, 420), (510, 497)):                   # the sky under the connector and the arm
            self.assertLess(alpha[y, x], 0.1, (y, x))
        lum = lambda img, y, x: float(luminance(img[y, x][None, None, :3])[0, 0])
        self.assertLess(lum(colour, 580, 631), 130)            # its point as dark as the print has it
        self.assertGreater(lum(art, 580, 631), 160)            # (the cleaning took it for the print's ink)

    @unittest.skipUnless(os.environ.get("SVRESTYLE_CACHE"), "needs the scans' cache (SVRESTYLE_CACHE)")
    def test_ash_greninja_ex_left_foot(self):
        art, _ = xyex.clean_art("xyp-XY133")
        colour, alpha = xyex.popout_layer("xyp-XY133", art)
        for y, x in ((580, 40), (565, 140), (630, 15)):       # the band under its sole, the cup over its rim, the toe
            self.assertGreater(alpha[y, x], 0.9, (y, x))
        for y, x in ((575, 80), (600, 140)):                   # the water past the band, under the cup's rim
            self.assertLess(alpha[y, x], 0.1, (y, x))
        self.assertGreater(colour[534, 106].min(), 200)        # its white cuff, as the print has it
        self.assertLess(art[534, 106, :3].min(), 150)          # (the cleaning took it for the bar's silver)


class BehindThePanel(unittest.TestCase):
    """What the hand traced of a print behind the converted card's panel, seen through it (xyex.behind_by_hand)."""
    H, W = 1024, 733
    DROP = [(400, 600), (460, 600), (460, 640), (400, 640)]

    def scan(self):
        scan = np.full((self.H, self.W, 4), 255, np.float32)
        scan[..., :3] = (200, 60, 40)
        return scan

    def test_the_prints_shapes_at_the_share_the_panel_shows(self):
        scan = self.scan()
        with mock.patch.dict(xyex.HAND, {"xyp-test": dict(behind=[self.DROP])}):
            rgb, alpha = xyex.behind_by_hand("xyp-test", scan)
            _, whole = xyex.behind_by_hand("xyp-test", scan, show=1)
            self.assertIsNone(xyex.behind_by_hand("xyp-other", scan))
        np.testing.assert_allclose(alpha[605:635, 405:455], xyex.BEHIND_SHOW, atol=1e-3)
        np.testing.assert_allclose(whole[605:635, 405:455], 1, atol=1e-3)
        np.testing.assert_allclose(rgb[605:635, 405:455], np.broadcast_to([200, 60, 40], (30, 50, 3)), atol=1)
        self.assertLess(alpha[:595].max(), 1e-3)                 # nothing round it
        self.assertLess(alpha[645:].max(), 1e-3)
        self.assertLess(alpha[:, :395].max(), 1e-3)

    def test_a_traced_ellipse(self):
        cover = xyframe.poly_alpha(xyex._ellipse(400, 600, 30, 10, 90))    # its long axis turned upright
        self.assertGreater(cover[575, 400], 0.99)                # 25 px up and down: in
        self.assertGreater(cover[625, 400], 0.99)
        self.assertLess(cover[600, 415], 0.01)                   # 15 px across: out
        self.assertLess(cover[600, 385], 0.01)

    def test_under_the_art_popping_out_over_the_panel_hybrid_whole(self):
        from svrestyle import compose, frame
        colour = np.full((self.H, self.W, 3), 30, np.float32)
        alpha = np.zeros((self.H, self.W), np.float32)
        alpha[595:610, 400:460] = 1                              # a hand over the drop's top
        art = np.zeros((self.H, self.W, 4), np.float32)
        layers = {}

        def drawn(card_id, opts, popout=None, **_):
            layers[opts.style] = popout
            return None, None
        with mock.patch.dict(xyex.HAND, {"xyp-test": dict(behind=[self.DROP])}), \
                mock.patch.object(xyex, "clean_art", return_value=(art, None)), \
                mock.patch.object(xyex, "popout_layer", return_value=(colour, alpha)), \
                mock.patch.object(xyex, "panel_water", side_effect=lambda art, type_name: art), \
                mock.patch.object(frame, "border_splash", return_value=None), \
                mock.patch.object(tcg, "scan", return_value=self.scan()), \
                mock.patch.object(compose, "compose", side_effect=drawn):
            for style in ("panel", "hybrid"):
                xyex.compose_card("xyp-test", compose.Options(style=style), card={"type": "Water"})
        rgb, cover = layers["panel"]
        self.assertAlmostEqual(float(cover[625, 430]), xyex.BEHIND_SHOW, places=3)     # seen through the panel
        np.testing.assert_allclose(rgb[625, 430], (200, 60, 40), atol=1)
        self.assertAlmostEqual(float(cover[603, 430]), 1, places=3)                   # the hand over it
        np.testing.assert_allclose(rgb[603, 430], (30, 30, 30), atol=1)
        self.assertAlmostEqual(float(layers["hybrid"][1][625, 430]), 1, places=3)      # no panel: whole

    @unittest.skipUnless(os.environ.get("SVRESTYLE_CACHE"), "needs the scans' cache (SVRESTYLE_CACHE)")
    def test_ash_greninja_ex_drops(self):
        from svrestyle.imaging import luminance
        rgb, alpha = xyex.behind_by_hand("xyp-XY133", tcg.scan("xyp-XY133"))
        for y, x in ((563, 421), (577, 471)):                    # the two drops under its hand
            self.assertAlmostEqual(float(alpha[y, x]), xyex.BEHIND_SHOW, places=2, msg=(y, x))
        on = alpha > 0.01
        self.assertEqual(int(on.sum() - on[545:605, 403:502].sum()), 0)    # nothing else
        lum = luminance(rgb)[alpha > 0.49]
        self.assertGreater(float(lum.max()), 240)                # their highlights
        self.assertLess(float(lum.min()), 60)                    # and their deep blue, as the print has them
