"""XY Mega Evolution Pokemon-EX restyled as Mega ex (xymega.py): card data, routing, export, the XY frame's mask and the
text finder, offline. The render check (SVRESTYLE_XYMEGA_GATE: the scans, the fonts, LaMa and, for the Mega ex frame,
the TCG Live extract) cleans and sets a print and looks for what the XY frame leaves: letters in the art, the rule box."""
import os
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from svrestyle import compose, export, exrule, gui, megarule, stage, tcg, xymega
from svrestyle import typeset as ts

W, H = 733, 1024
LINE_START = 190                  # px from a line's first letter that are its words on every print checked


def xy_card(**over):
    base = {"id": "xy2-13", "name": "M Charizard EX", "category": "Pokemon", "stage": "MEGA", "suffix": "EX",
            "types": ["Fire"], "hp": 220, "localId": "13", "set": {"id": "xy2"}, "evolveFrom": "Charizard-EX",
            "abilities": None,
            "attacks": [{"cost": ["Fire", "Fire", "Colorless", "Colorless", "Colorless"], "name": "Crimson Dive",
                         "effect": "This Pokémon does 50 damage to itself.", "damage": 300}],
            "weaknesses": [{"type": "Water", "value": "×2"}], "resistances": None, "retreat": 1,
            "illustrator": "5ban Graphics", "regulationMark": None}
    base.update(over)
    return base


SET = {"name": "Flashfire", "cardCount": {"official": 106}, "abbreviation": {"official": "FLF"},
       "releaseDate": "2014-05-07", "serie": {"id": "xy"}}


def read(card_id="xy2-13", **over):
    with mock.patch.object(tcg, "card", return_value=xy_card(id=card_id, **over)), \
         mock.patch.object(tcg, "set_info", return_value=SET):
        return xymega.read_card(card_id)


class CardData(unittest.TestCase):
    def test_fields(self):
        c = read()
        self.assertEqual((c["prefix"], c["name"], c["type"], c["hp"], c["number"], c["set_code"], c["year"]),
                         ("", "Mega Charizard Y", "Fire", "220", "013/106", "FLF", "2014"))
        self.assertEqual((c["stage"], c["evolves_from"], c["mega_rule"], c["family"], c["old_frame"]),
                         (stage.MEGA, "Charizard-EX", True, "ex", "xymega"))
        self.assertTrue(c["retype"])
        self.assertNotIn("type2", c)
        self.assertEqual(c["attacks"][0]["effect"], "This Pokémon does 50 damage to itself.")

    def test_x_and_y_only_where_xy_printed_two_megas(self):
        self.assertEqual(read("xy2-69", types=["Dragon"])["name"], "Mega Charizard X")
        self.assertEqual(read("xy1-2", name="M Venusaur EX", types=["Grass"])["name"], "Mega Venusaur")

    def test_hyphenated_names(self):
        self.assertEqual(xymega.species("M Manectric-EX"), "Manectric")
        self.assertEqual(read("xya-24a", name="M Manectric-EX", types=["Lightning"])["name"], "Mega Manectric")

    def test_steam_siege_dual_types(self):
        c = read("xy11-68", name="M Steelix EX", types=["Metal", "Fighting"])
        self.assertEqual((c["type"], c["type2"]), ("Metal", "Fighting"))

    def test_ancient_origins_traits_get_their_names_back(self):
        trait = {"type": "Ability", "name": "{title}:",
                 "effect": "{title}: Prevent all effects of your opponent's Pokémon's Abilities done to this Pokémon."}
        c = read("xy7-8", name="M Sceptile EX", types=["Grass"], abilities=[trait])
        self.assertEqual(c["abilities"][0]["name"], "θ Stop")
        self.assertTrue(c["abilities"][0]["effect"].startswith("Prevent all effects of your opponent’s"))

    def test_refused(self):
        for card_id, over, why in (("xy5-55", {"name": "Primal Kyogre EX"}, "Primal Reversion"),
                                   ("xy12-13", {"set": {"id": "xy12"}}, "retro layout"),
                                   ("cel25cc-CC024", {"set": {"id": "cel25cc"}}, "Classic Collection"),
                                   ("xy2-12", {"name": "Charizard EX", "stage": "Basic"}, "only XY Mega")):
            with self.subTest(card_id), self.assertRaisesRegex(SystemExit, why):
                read(card_id, **over)

    def test_names_it_takes(self):
        for name in ("M Charizard EX", "M Manectric-EX", "Primal Groudon EX"):
            self.assertTrue(xymega.takes_name(name), name)
        for name in ("Charizard EX", "Mega Charizard X ex", "Mewtwo-EX", "Magnezone"):
            self.assertFalse(xymega.takes_name(name), name)

    def test_the_rule_box_follows_the_stage(self):
        """The simulator's homebrew MEGA stage gives two Prize cards; a Mega ex at Stage 1 or 2, three (as printed)."""
        self.assertEqual(xymega.rule_of({"stage": stage.MEGA}), ("mega", 2))
        self.assertIsNone(xymega.rule_of({"stage": 1}))

    def test_the_badge_names_the_pokemon(self):
        card = {"stage": stage.MEGA, "evolves_from": "Charizard-EX", "name": "Mega Charizard Y"}
        self.assertEqual(megarule.label_of(card), (["Charizard"], True))
        self.assertEqual(megarule.label_of({**card, "evolves_from": "Absol"}), (["Absol"], True))


class Routing(unittest.TestCase):
    def test_layouts_by_name(self):
        for name, layout in (("M Charizard EX", "xymega"), ("Primal Kyogre EX", "xymega"), ("Tapu Lele GX", "gx"),
                             ("Absol V", "ex"), ("Charizard", "me")):
            self.assertEqual(gui._pokemon_layout(name), layout, name)

    def test_styles(self):
        with self.assertRaisesRegex(SystemExit, "hybrid or panel"):
            xymega.compose_card("xy2-13", {"stage": 3}, style="border")


class Export(unittest.TestCase):
    def test_record(self):
        card = read()
        with mock.patch.object(tcg, "card", return_value=xy_card()), \
             mock.patch.object(tcg, "search", side_effect=AssertionError("no lookup for a Pokemon-EX")):
            rec = export.tcgdex_record(card, "xymega", "customxy", "001", {"id": "xy2-13"})
        self.assertEqual((rec["name"], rec["suffix"], rec["rarity"], rec["stage"], rec["evolveFrom"]),
                         ("Mega Charizard Y ex", "ex", "Double rare", "Stage1", "Charizard-EX"))
        self.assertEqual(rec["custom"]["edits"]["stage"], stage.MEGA)    # the simulator's homebrew Mega
        self.assertNotIn("subtypes", rec)

    def test_mega_default(self):
        with mock.patch.object(tcg, "card", return_value=xy_card()):
            self.assertEqual(export.card_options({"id": "xy2-13"})["edits"], {"stage": stage.MEGA})
            self.assertEqual(export.card_options({"id": "xy2-13", "edits": {"stage": 1}})["edits"], {"stage": 1})
        with mock.patch.object(tcg, "card", side_effect=AssertionError("no lookup outside the XY sets")):
            self.assertEqual(export.card_options({"id": "swsh3-88"})["edits"], {})
        with mock.patch.object(tcg, "card", return_value=xy_card(name="Charizard EX", stage="Basic")):
            self.assertEqual(export.card_options({"id": "xy2-12"})["edits"], {})


def synthetic(light=False, blob=True):
    """A text zone as XY prints it: an attack's name and two lines of its text on a plain glow (white on a dark one),
    a thick dark shape of art below them."""
    bg, ink = ((40, 40, 60), (250, 250, 250)) if light else ((210, 190, 230), (20, 20, 20))
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    f = ImageFont.load_default(size=22)
    d.text((250, 718), "Phantom Gate", font=ImageFont.load_default(size=30), fill=ink)
    d.text((70, 760), "Choose 1 of your opponent's Pokemon's attacks and", font=f, fill=ink)
    d.text((70, 790), "use it as this attack.", font=f, fill=ink)
    if blob and not light:
        d.ellipse((400, 828, 470, 855), fill=(10, 10, 10))
    return np.asarray(img).astype(np.float32)


RECORD = {"types": ["Psychic"], "abilities": None,
          "attacks": [{"effect": "Choose 1 of your opponent's Pokémon's attacks and use it as this attack."}]}


class Mask(unittest.TestCase):
    def test_frame(self):
        m = xymega.frame_mask()
        self.assertTrue(m[:xymega.TOP_ROWS].all() and m[xymega.BOTTOM:].all())
        self.assertTrue(m[600, 300] and m[190, 100])                      # the rule box, the disc's piece
        self.assertFalse(m[300, 300] or m[150, 400] or m[780, 400])       # the art window, under the strip, attacks
        t = xymega.frame_mask(trait=True, dy=xymega.TRAIT_DY)
        self.assertTrue(t[150, 400] and t[720, 400])
        self.assertFalse(t[560, 400])

    def test_the_rule_box_is_found_where_it_sits(self):
        rng = np.random.default_rng(1)
        (y0, y1), (x0, x1) = xymega.RULE_TEMPLATE, xymega.RULE_TEMPLATE_X
        tmpl = rng.uniform(0, 255, (y1 - y0, x1 - x0)).astype(np.float32)
        img = np.full((H, W, 3), 128, np.float32)
        img[y0 + 22:y1 + 22, x0:x1] = tmpl[..., None]
        with mock.patch.object(xymega, "rule_template", return_value=(tmpl, np.ones_like(tmpl))):
            self.assertEqual(xymega.find_rule(img)[0], 22)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(xymega.find_rule(np.full((H, W, 3), 128, np.float32), trait=True)[0],
                                 xymega.TRAIT_DY)
            self.assertTrue(any("not found" in str(w.message) for w in caught))

    def test_letters_not_art(self):
        rgb = synthetic()
        letters = xymega.strokes(rgb, 703, xymega.BOTTOM, False)
        self.assertGreater(letters[755:815].sum(), 1000)
        blob = (synthetic(blob=True) != synthetic(blob=False)).any(-1)
        self.assertLess(letters[blob].sum(), 0.15 * blob.sum())      # the thick shape: at most its rim's tips
        bands = xymega.text_kept(letters, xymega.text_bands(letters, 703, xymega.BOTTOM), RECORD)
        lines = xymega.text_lines(letters, bands, RECORD)
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(y0 >= 715 and y1 <= 820 for _, y0, _, y1 in lines))

    def test_white_letters_on_a_dark_panel(self):
        letters = xymega.strokes(synthetic(light=True), 703, xymega.BOTTOM, True)
        self.assertEqual(len(xymega.text_bands(letters, 703, xymega.BOTTOM)), 3)

    def test_lines_past_the_text_need_letters(self):
        """Bands past as many lines as the text runs to are the art's unless they hold enough letter-sized marks."""
        letters = np.zeros((H, W), bool)
        letters[760:780, 100:102] = True                       # a lone stroke: one mark
        self.assertEqual(xymega.text_kept(letters, [(700, 740), (760, 780)], {"attacks": []}), [])
        self.assertEqual(xymega.expected_lines(RECORD), 3)


class Window(unittest.TestCase):
    def test_the_bar_is_put_back_as_printed(self):
        art = np.zeros((H, W, 4), np.float32)
        scan = np.repeat(np.arange(H, dtype=np.float32)[:, None, None], W, 1).repeat(4, 2)    # each row its own value
        y0, y1 = xymega.WINDOW_BAR
        out = xymega.with_window(art, scan, 22)                # an Ancient Trait card's bar, 22 px lower on its print
        self.assertTrue((out[y0:y1, :, 0] == np.arange(y0 + 22, y1 + 22)[:, None]).all())
        self.assertTrue((out[:y0, :, :3] == 0).all() and (out[y1:, :, :3] == 0).all())
        self.assertTrue((out[..., 3] == 0).all())            # the art's own alpha

    def test_attacks_centred_in_the_window(self):
        laid = [("attack", {}, [object(), object()])]
        tops, fits = xymega.window_layout()(laid, 29)
        span = compose.NAME_TO_BODY + 29 + xymega.LAST_LINE
        top, bottom = xymega.WINDOW_TEXT
        self.assertTrue(fits)
        self.assertLessEqual(abs((tops[0] + tops[0] + span) / 2 - (top + bottom) / 2), 1)

    def test_a_tight_window_closes_the_gap_first(self):
        trait, attack = ("ability", {}, [object()] * 2), ("attack", {}, [object()] * 4)
        tops, fits = xymega.window_layout()([trait, attack], 29)
        gap = tops[1] - tops[0] - (compose.NAME_TO_BODY + 29)
        self.assertLess(gap, 50)
        self.assertGreaterEqual(gap, xymega.MIN_GAP - 1)
        _, fits = xymega.window_layout()([("attack", {}, [object()] * 9)] * 2, 29)
        self.assertFalse(fits)


class Lines(unittest.TestCase):
    def test_a_line_is_its_words_not_the_art_along_it(self):
        """Marks far along the row, or off the line's rows, or at the card's edges are the art's."""
        letters = np.zeros((H, W), bool)
        for x in range(66, 300, 12):                           # a line of letters, x-height 767-781
            letters[767:781, x:x + 7] = True
        letters[761:781, 66:70] = True                         # a capital, taller
        letters[770:780, 600:606] = True                       # art past a long gap
        letters[790:812, 320:326] = True                       # art below the line, crossing its rows' end
        letters[766:781, 40:46] = True                         # art at the card's edge
        (x0, y0, x1, y1), = xymega.text_lines(letters, [(758, 815)], RECORD)
        self.assertEqual((x0, y0), (66, 761))
        self.assertLess(x1, 320)
        self.assertLessEqual(y1, 782)

    def test_a_name_line_runs_to_its_damage(self):
        letters = np.zeros((H, W), bool)
        letters[715:745, 200:206] = letters[715:745, 620:626] = True
        (x0, y0, x1, y1), = xymega.text_lines(letters, [(705, 750)], RECORD, names=[728.5])
        self.assertEqual((x0, x1), (200, 626))
        self.assertEqual((y0, y1), (708, 748))


class Traits(unittest.TestCase):
    def test_trait_names(self):
        self.assertEqual(compose.trait_of("Δ Wild"), ("Δ", "Wild"))
        self.assertEqual(compose.trait_of("θ Stop"), ("θ", "Stop"))
        self.assertEqual(compose.trait_of("δ Plus"), ("Δ", "Plus"))
        self.assertIsNone(compose.trait_of("Wonder Tag"))

    @unittest.skipUnless(os.environ.get("SVRESTYLE_FONTS"), "set SVRESTYLE_FONTS (Gill Sans)")
    def test_the_greek_letter_takes_another_face(self):
        ts.configure(os.environ["SVRESTYLE_FONTS"])
        items = compose.trait_items("Δ Wild", compose.TRAIT_X, 600)
        if len(items) == 2:                                    # a font with Greek found
            self.assertTrue(items[0]["face"].lower().endswith(".ttf"))
            self.assertEqual((items[0]["text"], items[1]["text"]), ("Δ", "Wild"))
            self.assertGreater(items[1]["x"], items[0]["x"])


class Rule(unittest.TestCase):
    def test_the_mega_box_only_says_two(self):
        with self.assertRaises(ValueError):
            exrule.reletter(np.zeros((H, W, 3), np.float32), "b", "mega", 3)


@unittest.skipUnless(os.environ.get("SVRESTYLE_XYMEGA_GATE"), "set SVRESTYLE_XYMEGA_GATE (scans, fonts, LaMa, TCG Live)")
class Gate(unittest.TestCase):
    """Clean M Charizard-EX (xy2-13) and M Gengar-EX (xy4-35): no XY letters left where the attacks were, no rule box
    where it was; then set them in both styles."""
    def test_cleaned_and_set(self):
        ts.configure(os.environ.get("SVRESTYLE_FONTS", str(Path.home() / "svrestyle-work" / "fonts")))
        for card_id in ("xy2-13", "xy4-35"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scan, record = tcg.scan(card_id), tcg.card(card_id)
                mask, report = xymega.text_mask(scan, record)
                art, _ = xymega.clean_art(card_id)
                for style in xymega.STYLES:
                    img, _ = xymega.compose_card(card_id, style=style)
                    self.assertEqual(img.shape, (H, W, 4))
            self.assertGreater(len(report["lines"]), 1, card_id)
            for x0, y0, x1, y1 in report["lines"]:      # the print's letters: none of them dark in the art still
                printed = xymega.strokes(scan[..., :3], y0, y1, False)
                printed[:, x0 + LINE_START:] = False   # a line's start is its words (its box runs on over the art)
                left = xymega.strokes(art[..., :3], y0, y1, False) & printed
                self.assertLess(left.sum(), 0.05 * printed.sum(), f"{card_id}: letters left at rows {y0}-{y1}")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, match = xymega.find_rule(art[..., :3])
            self.assertTrue(match is None or match > 2 * report["rule_match"], card_id)


if __name__ == "__main__":
    unittest.main()
