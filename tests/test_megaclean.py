"""The Mega ex frame made clean for a GX made ex (megaclean.py) and its rule box re-lettered (exrule.py): the pure helpers
offline; the render check (SVRESTYLE_MEGACLEAN_GATE, needs the scans, the fonts and the TCG Live extract) sets a GX on
the frame and checks it for what the frame had wrong: the prints' splash colours in the border and the window bar, the
Mega Evolution ex rule's words."""
import os
import unittest
import warnings
from unittest import mock

import cv2
import numpy as np

from svrestyle import compose, exrule, megaclean
from svrestyle import typeset as ts
from svrestyle.imaging import hsv


class Fill(unittest.TestCase):
    def test_rows_are_filled_from_either_side(self):
        rgb = np.zeros((2, 10, 3), np.float32)
        rgb[:, :, 0] = np.arange(10) * 10
        hole = np.zeros((2, 10), bool)
        hole[:, 3:6] = True
        rgb[hole] = 255
        out = exrule._fill_rows(rgb, hole)
        np.testing.assert_allclose(out[0, 3:6, 0], [30, 40, 50])

    def test_only_known_pixels_give_the_fill(self):
        rgb = np.zeros((1, 6, 3), np.float32)
        rgb[0, :, 0] = [0, 99, 50, 50, 50, 100]
        hole = np.zeros((1, 6), bool)
        hole[0, 2:5] = True
        known = np.ones((1, 6), bool)
        known[0, 1] = False                       # a rim pixel: not the ground
        out = exrule._fill_rows(rgb, hole, known)
        np.testing.assert_allclose(out[0, 2:5, 0], [40, 60, 80])


class Ground(unittest.TestCase):
    def label(self):
        """A black lozenge with yellow letters and silver rims above and below (the rule box's label)."""
        sub = np.full((26, 120, 3), 20, np.float32)
        sub[:2] = 190                              # rims
        sub[-2:] = 190
        sub[8:22, 20:24] = (230, 225, 30)          # a letter reaching down to the rim's anti-aliasing
        sub[22:24, 20:24] = (120, 115, 30)
        sub[10:18, 40:60] = (230, 225, 30)
        return sub

    def test_the_ground_holds_the_words_not_the_rims(self):
        g = exrule.ground(self.label(), dark=False)
        self.assertTrue(g[12, 50] and g[12, 22])             # the letters lie in it
        self.assertFalse(g[0].any() or g[-1].any())          # the rims do not

    def test_a_pill_is_its_yellow(self):
        sub = np.full((24, 80, 3), (235, 230, 20), np.float32)
        sub[:2] = 160
        sub[8:16, 10:30] = 15                                # dark words
        g = exrule.ground(sub, dark=True)
        self.assertTrue(g[12, 20])
        self.assertFalse(g[0].any())

    def test_extent_and_moves(self):
        cov = np.zeros((20, 30), np.float32)
        cov[5:15, 4:10] = 1
        self.assertEqual(exrule._extent(cov), (4, 10, 14))
        moved = exrule._moved(cov, 3, -2)
        self.assertEqual(exrule._extent(moved), (7, 13, 12))


class Runs(unittest.TestCase):
    def test_runs_of_equal_values(self):
        self.assertEqual(megaclean._runs(np.array([5, 5, 6, 6, 6, -1])), [(0, 2), (2, 5), (5, 6)])


class Basis(unittest.TestCase):
    def test_a_spline_basis_sums_to_one(self):
        b = megaclean._basis(np.linspace(10, 90, 50), 10, 90, 20)
        np.testing.assert_allclose(b.sum(1), 1, atol=1e-6)

    def test_the_fit_is_smooth_and_follows_the_data(self):
        xs, ys = np.meshgrid(np.arange(28, 520, 3), np.arange(20, 100, 3))
        xs, ys = xs.ravel(), ys.ravel()
        v = (100 + 0.1 * xs + 0.5 * ys)[:, None].repeat(3, 1)
        a, kx, ky = megaclean._design(xs, ys, "bar")
        coef = megaclean._solve(a, megaclean._penalty(kx, ky), v, np.ones(len(xs), bool))
        np.testing.assert_allclose(a @ coef, v, atol=1.0)    # a plane is fitted (near) exactly


class MegaStyle(unittest.TestCase):
    def test_only_a_gx_takes_the_mega_frame(self):
        with self.assertRaises(SystemExit):
            compose.compose("swsh6-99", compose.Options(style="mega"), card={"old_frame": "v"})

    def test_the_rule_is_the_pokemon_ex_rule_and_a_tag_team_takes_three(self):
        card = {"old_frame": "gx", "tag_team": True, "stage": 0, "abilities": [], "attacks": []}
        with mock.patch.object(compose, "clean_art", return_value=(np.zeros((1024, 733, 4), np.float32), None)), \
             mock.patch("svrestyle.megaex.compose_card", return_value=np.zeros((1024, 733, 4))) as made:
            compose.mega_card("sm9-33", card, compose.Options(style="mega"))
        kw = made.call_args.kwargs
        self.assertEqual((kw["rule"], kw["badge"], kw["clean"]), (("ex", 3), False, True))


@unittest.skipUnless(os.environ.get("SVRESTYLE_MEGACLEAN_GATE"), "set SVRESTYLE_MEGACLEAN_GATE (scans, fonts, TCG Live)")
class Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ts.configure(os.environ["SVRESTYLE_FONTS"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.img, _ = compose.compose("sm12-95", compose.Options(style="mega"))
        cls.rgb = np.clip(cls.img[..., :3], 0, 255).astype(np.uint8)

    def test_the_border_is_grey(self):
        _, sat, _ = hsv(self.rgb)
        for cols in (slice(4, 24), slice(709, 729)):
            self.assertLess(float(np.percentile(sat[150:950, cols], 99)), 0.15)

    def test_the_window_bar_is_grey_along_its_body(self):
        _, sat, _ = hsv(self.rgb)
        self.assertLess(float(sat[489:517, 120:620].max()), 0.15)

    def test_its_ends_are_one_piece(self):
        _, wa = megaclean.window_bar()
        n, _ = cv2.connectedComponents((wa[487:519] > 0.5).astype(np.uint8), connectivity=4)
        self.assertEqual(n, 2)                                 # the bar and the background

    def test_the_label_reads_the_pokemon_ex_rule(self):
        words = exrule.lettering("b")["label"]
        x0, y0, x1, y1 = exrule.RUNS["label"][0]
        lum = self.rgb[y0:y1, x0:x1].astype(np.float32).mean(-1)
        lit = lum > 90                                       # the letters against the label's black (~20)
        core = words > 0.7
        # the lifted lettering, moved where it is set, lies where the card is lit
        best = max(float((np.roll(np.roll(core, dy, 0), dx, 1) & lit).sum()) / max(int(core.sum()), 1)
                   for dy in range(-3, 4) for dx in range(-20, 21))
        self.assertGreater(best, 0.9)


if __name__ == "__main__":
    unittest.main()
