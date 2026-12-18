"""The 30th Celebration logo (logo30.py): found on a print, taken off, set back on; the "logo" edit (edit.py) and how a
push tells a card made with the logo from one made without (export.card_options). No network, scans or fonts: the
logo's look and the prints are synthetic."""
import unittest
from unittest import mock

import numpy as np

from svrestyle import edit, export, logo30, tcg

H, W = 1024, 733


def disc_look(r=20):
    """A look whose shape is a disc of radius r: yellow inside, a red dot in the middle."""
    yy, xx = np.mgrid[:2 * r + 1, :2 * r + 1]
    shape = np.hypot(yy - r, xx - r) <= r
    yellow = np.zeros(shape.shape + (3,), np.float32)
    yellow[...] = (255, 220, 0)
    yellow[r - 3:r + 4, r - 3:r + 4] = (230, 30, 30)
    return {"shape": shape, "yellow": yellow, "rainbow": yellow[..., ::-1].copy()}


def noise(seed=0):
    return np.random.default_rng(seed).uniform(0, 255, (H, W, 3)).astype(np.float32)


class LogoEdit(unittest.TestCase):
    def test_a_30th_card_whose_edits_do_not_say_is_made_without_it(self):
        self.assertEqual(edit.logo_default("30th-064", {}), {"logo": False})
        self.assertEqual(edit.logo_default("30th-064", None), {"logo": False})
        self.assertEqual(edit.logo_default("30th-064", {"hp": "230", "logo": True}), {"hp": "230", "logo": True})
        self.assertEqual(edit.logo_default("sv03.5-065", {"hp": "60"}), {"hp": "60"})
        self.assertEqual(edit.logo_default("30th-c-001", {}), {})          # the Classic Collection prints none

    def test_editable_apply_and_changes(self):
        card = {"id": "30th-001", "family": "regular", "type": "Grass", "prefix": "", "name": "Exeggcute", "hp": "60",
                "stage": 0, "evolves_from": "", "portrait": "", "abilities": [], "attacks": [], "weakness": None,
                "resistance": None, "retreat": 1, "illustrator": "", "logo": False}
        self.assertIs(edit.editable(card)["logo"], False)
        kept = edit.apply(card, {"logo": True})
        self.assertIs(kept["logo"], True)
        self.assertEqual(edit.changes(card, kept), ["30th Celebration logo: kept"])
        self.assertEqual(edit.changes(kept, card), ["30th Celebration logo: taken off"])
        with self.assertRaises(ValueError):
            edit.apply(card, {"logo": "yes"})
        # a card whose print carries none (an RGB Rare Mew) leaves the default logo_default gives every 30th card
        bare = {k: v for k, v in card.items() if k != "logo"}
        self.assertNotIn("logo", edit.apply(bare, {"logo": False}))
        self.assertNotIn("logo", edit.editable(bare))

    def test_a_trainer_takes_it_too(self):
        card = {"id": "30th-126", "kind": "Item", "printed_kind": "Item", "prefix": "", "name": "Poké Pad",
                "character": "", "hp": "", "effect": "Search your deck.", "abilities": [], "attacks": [],
                "illustrator": "", "logo": False}
        self.assertIs(edit.editable(card)["logo"], False)
        kept = edit.apply(card, {"logo": True})
        self.assertEqual(edit.changes(card, kept), ["30th Celebration logo: kept"])


class LogoPush(unittest.TestCase):
    def test_a_card_pushed_before_the_logo_could_come_off_is_made_again(self):
        item = {"id": "30th-064", "edits": {"hp": "230"}}
        opts = export.card_options(item)
        self.assertEqual(opts["edits"], {"hp": "230", "logo": False})
        old = {"edits": {"hp": "230"}, "style": "hybrid", "attacks": True, "foil": False}       # made with the logo
        self.assertFalse(export.same_options(old, item))
        self.assertTrue(export.same_options(dict(old, edits={"hp": "230", "logo": False}), item))
        # other sets' cards read as they did
        other = {"id": "sv03.5-065", "edits": {"hp": "60"}}
        self.assertTrue(export.same_options({"edits": {"hp": "60"}, "style": "hybrid", "attacks": True,
                                             "foil": False}, other))


class Markup(unittest.TestCase):
    def test_tcgdex_markup_is_taken_out_of_card_text(self):
        data = {"id": "30th-038", "effect": "<b>Draw</b> 2.",
                "attacks": [{"name": "Targeted Spark", "effect": "Does 20. <em>(Don't apply Weakness.)</em>"}],
                "abilities": [{"name": "<i>Static</i>", "effect": "x"}]}
        out = tcg._plain(data)
        self.assertEqual(out["attacks"][0]["effect"], "Does 20. (Don't apply Weakness.)")
        self.assertEqual(out["abilities"][0]["name"], "Static")
        self.assertEqual(out["effect"], "Draw 2.")


class Find(unittest.TestCase):
    def setUp(self):
        self.look = disc_look()
        patcher = mock.patch.object(logo30, "look", return_value=self.look)
        patcher.start()
        self.addCleanup(patcher.stop)

    def stamp(self, rgb, x, y, kind="yellow"):
        h, w = self.look["shape"].shape
        patch = rgb[y:y + h, x:x + w]
        patch[self.look["shape"]] = self.look[kind][self.look["shape"]]
        return rgb

    def test_finds_where_and_which(self):
        self.assertEqual(logo30.find(self.stamp(noise(), 551, 384)), ("yellow", 551, 384))
        self.assertEqual(logo30.find(self.stamp(noise(1), 17, 600, "rainbow")), ("rainbow", 17, 600))
        self.assertIsNone(logo30.find(noise(2)))

    def test_shape_at_the_card_edge(self):
        out = logo30.shape_at(W - 10, 0)
        self.assertEqual(out.shape, (H, W))
        self.assertTrue(out[:, W - 10:].any())
        self.assertEqual(int(logo30.shape_at(100, 100).sum()), int(self.look["shape"].sum()))

    def test_put_back_sets_the_logo_over_everything_its_keyline_only_where_the_card_is_the_print(self):
        raw = self.stamp(noise(3), 300, 300)
        clean = noise(4)
        canvas = clean.copy()
        canvas[:, :350] += 5                       # an edit (a retype) changed the left half under the logo
        with mock.patch.object(logo30, "where", return_value={"kind": "yellow", "x": 300, "y": 300}), \
                mock.patch.object(tcg, "printed", return_value=raw), \
                mock.patch.object(logo30, "taken_off", return_value=clean):
            out = logo30.put_back(canvas, "30th-001")
        logo = logo30.shape_at(300, 300, 1)
        rim = logo30.shape_at(300, 300, logo30.GROW) & ~logo
        np.testing.assert_array_equal(out[logo], raw[logo])
        right, left = rim.copy(), rim.copy()
        right[:, :350] = False
        left[:, 350:] = False
        np.testing.assert_array_equal(out[right], raw[right])          # unedited: as printed
        np.testing.assert_array_equal(out[left], canvas[left])         # edited: kept

    def test_a_print_without_it_is_left_as_it_is(self):
        with mock.patch.object(logo30, "where", return_value=None):
            canvas = noise(5)
            plate = canvas[..., 0]
            self.assertIs(logo30.put_back(canvas, "30th-R"), canvas)
            self.assertIs(logo30.plate_off(plate, "30th-R"), plate)


class Follow(unittest.TestCase):
    def test_the_voted_frame_goes_on_where_the_print_shows_it_beside_the_hole(self):
        hole = np.zeros((H, W), bool)
        hole[400:460, 300:400] = True
        tpl = np.zeros((H, W, 3), np.float32)
        share = np.zeros((H, W), np.float32)
        tpl[430:440, 200:500] = 200                # a bar along rows through the hole
        share[430:440, 200:500] = 0.5
        raw = noise(6)
        raw[430:435, 200:300] = 200                # the print shows the bar's top half left of the hole
        take = logo30._follow(raw, hole, tpl, share)
        self.assertTrue(take[430:435, 300:400].all())
        self.assertFalse(take[435:440, 300:400].any())            # its art covers the bottom half there
        self.assertFalse(take[400:430].any() or take[440:460].any())


class Carries(unittest.TestCase):
    def tearDown(self):
        logo30.carries.cache_clear()

    def test_by_set_and_rarity(self):
        logo30.carries.cache_clear()
        cards = {"30th-001": {"rarity": "Common"}, "30th-R": {"rarity": "RGB Rare"}}
        with mock.patch.object(tcg, "card", side_effect=lambda i: cards[i]):
            self.assertTrue(logo30.carries("30th-001"))
            self.assertFalse(logo30.carries("30th-R"))
            self.assertFalse(logo30.carries("sv03.5-065"))
            self.assertFalse(logo30.carries("30th-c-001"))
        self.assertEqual(logo30.tag("sv03.5-065"), "")

    def test_scan_is_the_print_without_it(self):
        logo30.carries.cache_clear()
        clean, raw = np.zeros((H, W, 4), np.float32), np.ones((H, W, 4), np.float32)
        with mock.patch.object(logo30, "carries", side_effect=lambda i: i.startswith("30th-")), \
                mock.patch.object(logo30, "taken_off", return_value=clean), \
                mock.patch.object(tcg, "printed", return_value=raw):
            self.assertIs(tcg.scan("30th-064"), clean)
            self.assertIs(tcg.scan("sv03.5-065"), raw)


if __name__ == "__main__":
    unittest.main()
