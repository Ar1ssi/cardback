"""The Lost Zone ribbons (lostzone.py): read off the prints (the matte's solve), moved onto another frame, set on a card
being composed and on a print kept as printed; the "lost_zone" edit (edit.py) and how a push reads it (export). No
network, scans or fonts: the ribbons, frames and prints are synthetic."""
import unittest
import warnings
from unittest import mock

import numpy as np

from svrestyle import edit, export, lostzone

H, W = 1024, 733


def synthetic_ribbon(points):
    """lostzone.ribbon()'s shape: a solid white ribbon pixel (coverage 1) at each (x, y) of points."""
    colour, a = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    for x, y in points:
        a[y, x] = 1
        colour[y, x] = 255
    return colour, a


class Which(unittest.TestCase):
    def test_the_lost_zone_prints(self):
        for card_id in ("swsh11-079", "swsh11-070", "swsh11-163", "swsh12.5-076", "swsh12.5-135"):
            self.assertTrue(lostzone.carries(card_id), card_id)
        for card_id in ("swsh11-078", "swsh11-130", "sv01-001", None):
            self.assertFalse(lostzone.carries(card_id), card_id)
        self.assertEqual(len(lostzone.CARRIES), 17)

    def test_keeps(self):
        self.assertTrue(lostzone.keeps({"lost_zone": True}))
        self.assertFalse(lostzone.keeps({"lost_zone": False}))
        self.assertFalse(lostzone.keeps({}))

    def test_prints_regular_by_rarity_and_frame(self):
        from svrestyle import bwr, irex, japrint
        with mock.patch.object(bwr, "carries", return_value=False), \
                mock.patch.object(irex, "carries", return_value=False), \
                mock.patch.object(japrint, "full_art", return_value=False):
            regular = {"family": "regular"}
            self.assertTrue(lostzone.prints_regular("sv01-001", {"rarity": "Common"}, regular))
            self.assertTrue(lostzone.prints_regular("svp-001", {}, regular))           # a promo without a rarity
            self.assertFalse(lostzone.prints_regular("sv04.5-100", {"rarity": "Shiny rare"}, regular))
            self.assertFalse(lostzone.prints_regular("sv01-081", {"rarity": "Double rare"}, {"family": "ex"}))
        with mock.patch.object(bwr, "carries", return_value=False), \
                mock.patch.object(irex, "carries", return_value=True), \
                mock.patch.object(japrint, "full_art", return_value=False):
            self.assertFalse(lostzone.prints_regular("sv04-199", {"rarity": "Common"}, {"family": "regular"}))


class Solve(unittest.TestCase):
    def test_reads_colour_and_coverage_over_several_frames(self):
        rng = np.random.default_rng(1)
        n, h, w = 7, 4, 5
        B = rng.uniform(0, 1, (n, h, w, 3)).astype(np.float32)
        F = rng.uniform(0, 1, (h, w, 3)).astype(np.float32)
        a = rng.uniform(0, 1, (h, w)).astype(np.float32)
        C = a[None, ..., None] * F[None] + (1 - a[None, ..., None]) * B
        G, got, spread = lostzone._solve(C, B, np.ones((n, h, w), bool))
        np.testing.assert_allclose(got, a, atol=1e-3)
        np.testing.assert_allclose(G, a[..., None] * F, atol=1e-3)
        self.assertTrue((spread > 0).all())

    def test_leaves_out_a_print_that_sets_something_else_there(self):
        rng = np.random.default_rng(2)
        n, h, w = 8, 3, 3
        B = rng.uniform(0, 1, (n, h, w, 3)).astype(np.float32)
        a = np.full((h, w), 0.6, np.float32)
        F = np.full((h, w, 3), 0.8, np.float32)
        C = a[None, ..., None] * F[None] + (1 - a[None, ..., None]) * B
        C[0] = 0.0                                    # one print's word over the ribbon there
        _, got, _ = lostzone._solve(C, B, np.ones((n, h, w), bool))
        np.testing.assert_allclose(got, a, atol=0.02)

    def test_frames_alike_say_nothing(self):
        B = np.full((5, 2, 2, 3), 0.5, np.float32)    # the rim: the same on every type
        _, _, spread = lostzone._solve(B.copy(), B, np.ones((5, 2, 2), bool))
        self.assertTrue((spread < lostzone.SPREAD[0]).all())


class Move(unittest.TestCase):
    def test_axis_maps_the_knots_and_keeps_size_beyond(self):
        m = lostzone._axis(100, (10, 20, 80, 90), (12, 22, 72, 92))
        self.assertAlmostEqual(float(m[22]), 20)
        self.assertAlmostEqual(float(m[72]), 80)
        self.assertAlmostEqual(float(m[47]), 50)        # the window between: stretched
        self.assertAlmostEqual(float(m[5]), 3)          # beyond the first knot: moved, unscaled
        self.assertAlmostEqual(float(m[95]), 93)

    def test_moved_keeps_the_ribbons_beside_and_under_the_window(self):
        (sx0, _), (ax0, ay0, ax1, ay1) = lostzone.SOURCE.body, lostzone.SOURCE.anchor
        frame = lostzone.Frame(body=(20, 713), anchor=(50, 140, 690, 540), hide=(50, 140, 690, 535))
        left, below = (sx0 + 5, 300), (300, ay1 + 20)
        inside = (300, 300)                           # (none is read there: test that none comes out either way)
        with mock.patch.object(lostzone, "ribbon", return_value=synthetic_ribbon([left, below, inside])):
            _, a = lostzone.moved(frame)
        self.assertEqual(a[140:535, 50:690].max(), 0)  # nothing over the window
        self.assertEqual(a[:, :20].max(), 0)           # nor past the body
        ys, xs = np.nonzero(a > 0.5)
        got = set(zip(xs.tolist(), ys.tolist()))
        # the margin beside it: 22 px of source margin onto 30 px; rows: the window's onto the window's
        x_left = round(20 + (left[0] - sx0) * (50 - 20) / (ax0 - sx0))
        y_left = round(140 + (left[1] - ay0) * (540 - 140) / (ay1 - ay0))
        self.assertTrue(any(abs(x - x_left) <= 1 and abs(y - y_left) <= 1 for x, y in got), got)
        # the band below: as far below the window's bottom as on the source
        self.assertTrue(any(abs(y - (540 + 20)) <= 1 for x, y in got if x > 100), got)

    def test_feather_fades_in_from_the_window(self):
        colour, a = np.full((H, W, 3), 255, np.float32), np.ones((H, W), np.float32)
        frame = lostzone.Frame(body=(0, W), anchor=lostzone.SOURCE.anchor, hide=(100, 100, 600, 500), feather=8)
        with mock.patch.object(lostzone, "ribbon", return_value=(colour, a)):
            _, got = lostzone.moved(frame)
        self.assertEqual(got[300, 300], 0)
        self.assertAlmostEqual(float(got[300, 96]), 0.5)   # 4 px out of 8
        self.assertEqual(got[300, 80], 1)

    def test_lay_sets_them_over_what_is_on_the_canvas(self):
        colour = np.zeros((H, W, 3), np.float32)
        a = np.zeros((H, W), np.float32)
        colour[10, 10], a[10, 10] = (100, 50, 0), 0.5   # premultiplied: half of (200, 100, 0)
        canvas = np.full((H, W, 4), 200, np.float32)
        with mock.patch.object(lostzone, "laid", return_value=(colour, a)):
            lostzone.lay(canvas, "regular")
        np.testing.assert_allclose(canvas[10, 10], (200, 150, 100, 200))
        np.testing.assert_allclose(canvas[11, 11], (200, 200, 200, 200))


class OnPrint(unittest.TestCase):
    def setUp(self):
        self.blank = np.full((H, W, 4), 120, np.float32)
        colour, a = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
        a[200:400, 30:50] = 1                          # beside the window
        colour[200:400, 30:50] = (250, 0, 250)
        self.laid = (colour, a)
        from svrestyle import meframe, retype
        for patch in (mock.patch.object(meframe, "template", return_value=self.blank),
                      mock.patch.object(retype, "offset", return_value=(0, 0)),
                      mock.patch.object(lostzone, "laid", return_value=self.laid)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_under_what_the_print_sets_on_its_frame(self):
        img = self.blank.copy()
        img[300, 40, :3] = 0                           # a word's pixel on the frame
        out = lostzone.on_print(img, "sv01-001", ["Grass"])
        np.testing.assert_allclose(out[250, 40, :3], (250, 0, 250))
        np.testing.assert_allclose(out[300, 40, :3], (0, 0, 0))
        np.testing.assert_allclose(out[600, 400], img[600, 400])

    def test_a_print_of_another_frame_gets_none(self):
        img = self.blank.copy()
        img[:, :60, :3] = 255                          # its frame beside the window is not the regular one
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = lostzone.on_print(img, "sv04-086", ["Psychic"])
        self.assertIs(out, img)
        self.assertTrue(any("Lost Zone ribbons left off" in str(w.message) for w in caught))


class LostZoneEdit(unittest.TestCase):
    CARD = {"id": "sv01-001", "family": "regular", "type": "Grass", "prefix": "", "name": "Pineco", "hp": "60",
            "stage": 0, "evolves_from": "", "portrait": "", "abilities": [], "attacks": [], "weakness": None,
            "resistance": None, "retreat": 2, "illustrator": "", "lost_zone": False}
    TRAINER = {"id": "swsh11-163", "kind": "Item", "name": "Mirage Gate", "character": "", "hp": "", "effect": "x",
               "abilities": [], "attacks": [], "illustrator": "", "lost_zone": True}

    def test_editable_apply_and_changes(self):
        card = self.CARD
        self.assertIs(edit.editable(card)["lost_zone"], False)
        on = edit.apply(card, {"lost_zone": True})
        self.assertIs(on["lost_zone"], True)
        self.assertEqual(edit.changes(card, on), ["Lost Zone ribbons: added round the art"])
        self.assertEqual(edit.changes(on, card), ["Lost Zone ribbons: taken off"])
        with self.assertRaises(ValueError):
            edit.apply(card, {"lost_zone": "yes"})

    def test_a_trainer_too(self):
        off = edit.apply(self.TRAINER, {"lost_zone": False})
        self.assertIs(edit.editable(self.TRAINER)["lost_zone"], True)
        self.assertEqual(edit.changes(self.TRAINER, off), ["Lost Zone ribbons: taken off"])

    def test_a_card_whose_frame_takes_none_leaves_it(self):
        plain = {k: v for k, v in self.CARD.items() if k != "lost_zone"}
        self.assertNotIn("lost_zone", edit.apply(plain, {"lost_zone": True}))
        self.assertNotIn("lost_zone", edit.editable(plain))


class LostZonePush(unittest.TestCase):
    def test_a_lost_zone_print_keeps_them_when_its_edits_do_not_say(self):
        self.assertEqual(edit.lost_zone_default("swsh11-079", {}), {"lost_zone": True})
        self.assertEqual(edit.lost_zone_default("swsh11-079", {"lost_zone": False}), {"lost_zone": False})
        self.assertEqual(edit.lost_zone_default("sv01-001", {"hp": "70"}), {"hp": "70"})

    def test_none_reads_as_a_card_pushed_before_they_could_be_set(self):
        old = {"edits": {"hp": "70"}, "style": "hybrid", "attacks": True, "foil": True}
        self.assertTrue(export.same_options(old, {"id": "sv01-001", "edits": {"hp": "70", "lost_zone": False},
                                                  "foil": True}))
        self.assertFalse(export.same_options(old, {"id": "sv01-001", "edits": {"hp": "70", "lost_zone": True},
                                                   "foil": True}))

    def test_a_lost_zone_print_pushed_before_is_made_again(self):
        old = {"edits": {}, "style": "hybrid", "attacks": True, "foil": False}
        self.assertFalse(export.same_options(old, {"id": "swsh11-079", "edits": {}}))
        self.assertTrue(export.same_options(old, {"id": "swsh11-079", "edits": {"lost_zone": False}}))


if __name__ == "__main__":
    unittest.main()
