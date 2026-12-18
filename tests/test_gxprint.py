"""A Pokemon-GX kept as printed, its type changeable on its own print (gxprint.py; its other edits: gxedit.py,
tests/test_gxedit.py; its Stage: gxstage.py, tests/test_gxstage.py): the card the editor gets, its edits,
the export record, the GUI's routing, and the pure helpers. The Retype tests need a Pokemon TCG Live extract
(SVRESTYLE_TCGLIVE); the first builds the templates (about three minutes, then cached).
Run: python -m unittest discover tests"""
import os
import unittest
import warnings
from unittest import mock

import numpy as np

from svrestyle import edit, export, gui, gx, gxedit, gxprint, tcg

GX_ATTACK = {"cost": ["Psychic"], "name": "Tapu Cure GX",
             "effect": "Heal all damage from 2 of your Benched Pokémon. (You can't use more than 1 GX attack in a game.)"}


def record(**over):
    base = {"id": "sm2-60", "name": "Tapu Lele GX", "category": "Pokemon", "stage": None, "suffix": "GX",
            "types": ["Psychic"], "hp": 170, "localId": "60", "set": {"id": "sm2"}, "evolveFrom": None,
            "abilities": [{"type": "Ability", "name": "Wonder Tag", "effect": "Search your deck for a Supporter card."}],
            "attacks": [{"cost": ["Colorless", "Colorless"], "name": "Energy Drive", "damage": "20×",
                         "effect": "This attack does 20 damage times the amount of Energy."}, dict(GX_ATTACK)],
            "weaknesses": [{"type": "Psychic", "value": "×2"}], "retreat": 1, "illustrator": "5ban Graphics"}
    base.update(over)
    return base


def read(fits=True, **over):
    with mock.patch.object(tcg, "card", return_value=record(**over)), \
         mock.patch.object(tcg, "scan", return_value=np.zeros((1024, 733, 4), np.float32)), \
         mock.patch.object(gxprint, "fits", return_value=fits), \
         mock.patch.object(gx, "_stage_named", return_value="Basic"):
        return gxprint.read_card("sm2-60")


class Card(unittest.TestCase):
    def test_reads_the_print(self):
        c = read()
        self.assertTrue(c["gx_print"] and c["retype"])
        self.assertEqual((c["name"], c["type"], c["hp"], c["stage"]), ("Tapu Lele", "Psychic", "170", 0))
        self.assertEqual([a["name"] for a in c["attacks"]], ["Energy Drive", "Tapu Cure GX"])   # GX attack kept
        self.assertEqual(c["weakness"], {"type": "Psychic", "value": "×2"})

    def test_stage_and_tag_team(self):
        c = read(name="Decidueye GX", evolveFrom="Dartrix")
        self.assertEqual((c["stage"], c["evolves_from"]), (1, "Dartrix"))
        self.assertTrue(read(name="Pikachu & Zekrom GX", suffix="TAG TEAM-GX")["tag_team"])

    def test_other_frames_swap_their_icon(self):
        # a full art, rainbow, gold or Ultra Beast print changes type too: its name bar's icon alone
        self.assertTrue(read(fits=False)["retype"])
        self.assertFalse(read(fits=False)["recolour"])
        self.assertTrue(read()["recolour"])
        with self.assertRaises(SystemExit):
            read(name="Tapu Lele")                                           # not a GX

    def test_does_not_change_the_cached_record(self):
        rec = record()
        with mock.patch.object(tcg, "card", return_value=rec), \
             mock.patch.object(tcg, "scan", return_value=np.zeros((1024, 733, 4), np.float32)), \
             mock.patch.object(gxprint, "fits", return_value=True):
            gxprint.read_card("sm2-60")["attacks"].append({"name": "x"})
        self.assertEqual(len(rec["attacks"]), 2)


class Edits(unittest.TestCase):
    def test_the_type(self):
        # its other fields are edited on the print too (gxedit.py, tests/test_gxedit.py)
        c = read()
        self.assertEqual(edit.editable(c)["type"], "Psychic")
        self.assertEqual(edit.editable(read(fits=False))["type"], "Psychic")     # its icon swapped
        out = edit.apply(c, {"type": "Fire"})
        self.assertEqual(out["type"], "Fire")
        self.assertEqual(out["attacks"], c["attacks"])
        self.assertEqual(edit.changes(c, out), ["Type: Psychic → Fire"])
        self.assertEqual(edit.changes(c, c), [])

    def test_a_project_saved_as_ex_still_opens(self):
        # edits from when GX cards were restyled as ex: what the print says is kept
        c = read()
        out = edit.apply(c, {"name": "Other", "hp": "250", "attacks": [], "type": "Water", "type2": "Fire"})
        self.assertEqual((out["name"], out["hp"], out["type"], len(out["attacks"])), ("Tapu Lele", "170", "Water", 2))
        self.assertNotIn("type2", out)

    def test_rejections(self):
        with self.assertRaises(ValueError):
            edit.apply(read(), {"type": "Plasma"})
        self.assertEqual(edit.apply(read(fits=False), {"type": "Fire"})["type"], "Fire")     # any print: its icon


class Export(unittest.TestCase):
    def test_record_plays_as_gx(self):
        c = edit.apply(read(), {"type": "Fire"})
        rec = export.tcgdex_record(c, "gx", "customabc", "001", {"id": "sm2-60"})
        self.assertEqual((rec["name"], rec["suffix"], rec["rarity"]), ("Tapu Lele GX", "GX", "Ultra Rare"))
        self.assertEqual(rec["types"], ["Fire"])
        self.assertEqual([a["name"] for a in rec["attacks"]], ["Energy Drive", "Tapu Cure GX"])
        self.assertEqual(rec["custom"]["layout"], "gx")
        tag = export.tcgdex_record(read(name="Pikachu & Zekrom GX", suffix="TAG TEAM-GX"), "gx", "customabc", "002",
                                   {"id": "sm9-33"})
        self.assertEqual((tag["name"], tag["suffix"]), ("Pikachu & Zekrom GX", "TAG TEAM-GX"))


class Routing(unittest.TestCase):
    def test_layouts(self):
        with mock.patch.object(tcg, "card", return_value=record()), \
             mock.patch.object(gui.modern, "is_modern", return_value=False):
            self.assertEqual(gui.layout_of("sm2-60"), "gx")
        self.assertEqual(gui._pokemon_layout("Guzzlord-GX"), "gx")
        self.assertEqual(gui._pokemon_layout("Zacian V"), "ex")
        self.assertEqual(gui._pokemon_layout("Pikachu"), "me")

    def test_saved_lists_take_gx_as_printed(self):
        saved = [{"id": "sm2-60", "name": "Tapu Lele-GX", "layout": "ex", "gx": True},
                 {"id": "swsh1-1", "name": "Celebi V", "layout": "ex"}]
        self.assertEqual(gui._current_entries(saved),
                         [{"id": "sm2-60", "name": "Tapu Lele-GX", "layout": "gx"}, saved[1]])

    def test_render_is_the_print(self):
        img = np.zeros((1024, 733, 4), np.float32)
        c = read()
        made = {"front": None, "base": "the print's own plate", "reverse": None}
        with mock.patch.object(gxprint, "compose_card", return_value=(img, {})) as compose, \
                mock.patch.object(gui.foil, "build_gx", return_value=made) as foiled:
            out, built = gui.pokemon("sm2-60", "gx", c, c, style="mega", holo=True)
            self.assertIs(gui.pokemon("sm2-60", "gx", c, c, style="mega", holo=False)[1], None)
        self.assertIs(out, img)
        self.assertIs(built, made)                                # its print's own holofoil, edited (foil.build_gx)
        self.assertEqual(foiled.call_count, 1)
        self.assertEqual(compose.call_count, 2)

    def test_no_type_to_follow(self):
        c = read()
        with mock.patch.object(gui, "read", return_value=("gx", c)):
            with self.assertRaises(gui.UserError):
                gui.follow_type("sm2-60", {"type": "Fire"})

    def test_compose_keeps_its_print_when_the_type_is_its_own(self):
        scan = np.full((1024, 733, 4), 7, np.float32)
        with mock.patch.object(tcg, "scan", return_value=scan), \
             mock.patch.object(tcg, "card", return_value=record()), \
             mock.patch.object(gxprint, "retype") as retype:
            out, _ = gxprint.compose_card("sm2-60", read(), read())
            self.assertIs(out, scan)
            retype.assert_not_called()
            with mock.patch.object(gxprint, "swap_icon", return_value=scan) as swap:      # a full art: its icon
                gxprint.compose_card("sm2-60", {**read(fits=False), "type": "Fire"}, read(fits=False))
                swap.assert_called_once_with(scan, "Psychic", "Fire")
            retype.assert_not_called()
            with mock.patch.object(gxedit, "compose_edits", return_value=scan):
                # made a Stage 1: the print's own (Basic) pieces are what the retype keeps
                gxprint.compose_card("sm2-60", {**read(), "type": "Fire", "stage": 1, "evolves_from": "Cosmog"},
                                     read())
            retype.assert_called_once_with(scan, "Psychic", "Fire", stage=False, tag=False)

    def test_icon_only_prints_change_the_icon_alone(self):
        # sm2-157a (shiny Metagross-GX): the user wants its type change to set the icon and nothing else
        self.assertIn("sm2-157a", gxprint.ICON_ONLY)
        scan = np.full((1024, 733, 4), 7, np.float32)
        with mock.patch.object(gxprint, "ICON_ONLY", ("sm2-60",)), \
             mock.patch.object(tcg, "scan", return_value=scan), \
             mock.patch.object(tcg, "card", return_value=record()), \
             mock.patch.object(gxprint, "retype") as retype, \
             mock.patch.object(gxprint, "swap_icon", return_value=scan) as swap:
            self.assertTrue(read(fits=False)["retype"])                     # its frame need not fit
            gxprint.compose_card("sm2-60", {**read(), "type": "Fire"}, read())
            swap.assert_called_once_with(scan, "Psychic", "Fire")
            retype.assert_not_called()


class Helpers(unittest.TestCase):
    def test_nearest(self):
        rng = np.random.default_rng(1)
        solid = rng.random((40, 50)) < 0.05
        colours = rng.uniform(0, 255, (40, 50, 3)).astype(np.float32)
        near = gxprint._nearest(solid, colours)
        ys, xs = np.nonzero(solid)
        for y, x in ((0, 0), (20, 25), (39, 49)):
            d = (ys - y) ** 2 + (xs - x) ** 2
            best = np.flatnonzero(d <= d.min() + 2)          # the 5x5 mask's distances are a close approximation
            self.assertTrue(any(np.allclose(near[y, x], colours[ys[j], xs[j]]) for j in best))
        self.assertTrue(np.array_equal(near[solid], colours[solid]))

    def test_star_is_the_last_run_after_a_gap(self):
        ink = np.zeros((1024, 733), bool)
        y0, y1 = gxprint.NUMBER_ROWS
        ink[y0 + 5:y1 - 5, 100:150] = True                   # the number
        ink[y0 + 5:y1 - 10, 165:180] = True                  # the star
        self.assertEqual(gxprint._star(ink), (165, 180))
        ink[y0 + 5:y1 - 10, 165:180] = False
        self.assertIsNone(gxprint._star(ink))                # no star (a promo): nothing kept
        ink[y0:y1, 240:250] = True                           # the rule box's edge is not looked at
        self.assertIsNone(gxprint._star(ink))

    def test_hulls_fill_the_pieces(self):
        mask = np.zeros((1024, 733), bool)
        mask[50, 20:60] = mask[80, 20:60] = mask[50:81, 20] = mask[50:81, 59] = True     # an outline
        out = gxprint._hulls(mask, [(10, 40, 70, 90)])
        self.assertTrue(out[65, 40] and out[50, 20] and not out[45, 40])

    def test_symbol_disc(self):
        rgb = np.full((1024, 733, 3), 30, np.float32)
        yy, xx = np.mgrid[:1024, :733]
        rgb[np.hypot(xx - 62, yy - 966) <= 14] = 255
        rgb[np.hypot(xx - 62, yy - 966) <= 5] = 0             # its glyph
        sym = gxprint._symbol(rgb)
        self.assertTrue(sym[966, 62] and sym[966, 50] and not sym[966, 80])
        self.assertFalse(gxprint._symbol(np.full((1024, 733, 3), 30, np.float32)).any())


@unittest.skipUnless(os.environ.get("SVRESTYLE_TCGLIVE"), "needs a Pokemon TCG Live extract (SVRESTYLE_TCGLIVE)")
class Retype(unittest.TestCase):
    """On the prints: a type change takes the band and bar to the new type's, the frame and the words stay."""

    def setUp(self):
        warnings.simplefilter("ignore")

    def band_distance(self, img, type_name):
        x0, y0, x1, y1 = gxprint.FIT_BOX
        t = gxprint.template(type_name)[y0:y1, x0:x1]
        return float(np.median(np.sqrt(((img[y0:y1, x0:x1, :3] - t) ** 2).sum(-1))))

    def test_regular_prints_fit_and_others_do_not(self):
        for card_id, type_name in (("sm1-27", "Fire"), ("sm2-60", "Psychic"), ("sm9-1", "Grass"), ("sm10-107", "Darkness")):
            self.assertTrue(gxprint.fits(tcg.scan(card_id), type_name), card_id)
        for card_id, type_name in (("sm2-147", "Fire"), ("sm5-144", "Metal"), ("sm12-240", "Water")):
            self.assertFalse(gxprint.fits(tcg.scan(card_id), type_name), card_id)   # rainbow, Ultra Beast, gold

    def test_fire_to_water(self):
        scan = tcg.scan("sm1-27")
        out = gxprint.retype(scan, "Fire", "Water", stage=True)
        self.assertLess(self.band_distance(out, "Water"), 15)
        self.assertGreater(self.band_distance(scan, "Water"), 60)
        np.testing.assert_array_equal(out[..., 3], scan[..., 3])
        same = lambda box: float(np.abs(out[box][..., :3] - scan[box][..., :3]).mean())
        self.assertLess(same(np.s_[200:850, 40:690]), 0.01)                 # the art and attacks
        self.assertLess(same(np.s_[884:906, 30:700]), 1.0)                  # the weakness row
        self.assertLess(same(np.s_[940:985, 300:690]), 2.0)                 # the rule box
        pieces = gxprint.stage_pieces() & ~gxprint.tab()                   # the strip and the portrait box
        pieces = pieces & ~np.roll(~pieces, 2, 0) & ~np.roll(~pieces, -2, 0)   # not their soft edges
        self.assertLess(float(np.abs(out[pieces][:, :3] - scan[pieces][:, :3]).mean()), 1.0)
        yy, xx = np.mgrid[:1024, :733]
        ring = np.abs(np.hypot(xx - gxprint.ICON[0], yy - gxprint.ICON[1]) - 18) < 2    # the icon's disc, by its rim
        icon = np.median(out[ring][:, :3], 0)
        self.assertGreater(icon[2], icon[0] + 40)                          # Water's blue, not Fire's red

    def test_darkness_footer_words_turn_dark(self):
        scan = tcg.scan("sm1-80")
        out = gxprint.retype(scan, "Darkness", "Fire", stage=True)
        words = np.s_[930:948, 50:100]                                      # "Illus." in white on Darkness
        lum = lambda img: img[words][..., :3].mean(-1)
        self.assertGreater(np.percentile(lum(scan), 95), 200)
        self.assertLess(np.percentile(lum(out), 5), 80)                     # dark letters
        self.assertLess(self.band_distance(out, "Fire"), 15)

    def test_round_trip(self):
        scan = tcg.scan("sm3-20")
        back = gxprint.retype(gxprint.retype(scan, "Fire", "Grass", stage=True), "Grass", "Fire", stage=True)
        self.assertLess(self.band_distance(back, "Fire"), 15)
        self.assertLess(float(np.abs(back[30:90, 140:640, :3] - scan[30:90, 140:640, :3]).mean()), 12)

    def test_swap_icon_touches_the_icon_alone(self):
        scan = tcg.scan("sm1-27")
        out = gxprint.swap_icon(scan, "Fire", "Water")
        yy, xx = np.mgrid[:1024, :733]
        near = np.hypot(xx - gxprint.ICON[0], yy - gxprint.ICON[1]) <= gxprint.ICON_R + gxprint.ICON_SEARCH * 1.5 + 1
        changed = np.abs(out - scan).max(-1) > 0
        self.assertTrue(changed.any())
        self.assertFalse((changed & ~near).any())                         # bar, band and footer as printed
        ring = np.abs(np.hypot(xx - gxprint.ICON[0], yy - gxprint.ICON[1]) - 18) < 2
        icon = np.median(out[ring][:, :3], 0)
        self.assertGreater(icon[2], icon[0] + 40)                          # Water's blue


if __name__ == "__main__":
    unittest.main()
