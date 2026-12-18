"""The shiny full-art fill (shinyfill.py) on drawn cards: a stroke LaMa smears comes back crisp in the outline's
colour, a half-hidden sparkle comes back from its half turn, colours the print shows nowhere near are refilled, only
the hole changes; and the GX editor uses it for "Shiny rare" prints. LaMa is stood in for. Run: python -m unittest
discover tests"""
import unittest
from unittest import mock

import cv2
import numpy as np

from svrestyle import gxedit, shinyfill, tcg

H, W = 300, 260
CYAN = np.array([0, 174, 239], np.float32)


def card():
    img = np.full((H, W, 4), 255, np.float32)
    return img


def blurred(truth, sigma=2.5, tint=None):
    """a LaMa stand-in: the truth, blurred (a smeared fill), optionally with a blot of another colour"""
    def lama(rgba, mask):
        out = np.asarray(rgba, np.float32).copy()
        soft = cv2.GaussianBlur(truth[..., :3], (0, 0), sigma)
        if tint is not None:
            (x0, y0, x1, y1), colour = tint
            soft[y0:y1, x0:x1] = colour
        out[mask, :3] = soft[mask]
        return out
    return lama


def sparkle_card(cx=120, cy=150):
    """white ground, a yellow-glowing four-point star (arms of two lengths) round (cx, cy)"""
    img = card()
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy)
    a = np.exp(-(d / 16.0) ** 2 / 2)[..., None]
    glow = np.array([255, 235, 160], np.float32)
    img[..., :3] = img[..., :3] * (1 - a) + glow * a
    u, v = (xx - cx + yy - cy) / np.sqrt(2), (xx - cx - (yy - cy)) / np.sqrt(2)
    star = ((np.abs(u) < 2.5) & (np.abs(v) < 30)) | ((np.abs(v) < 2.5) & (np.abs(u) < 18))
    img[star, :3] = 255
    return img


class Strokes(unittest.TestCase):
    def test_a_smeared_outline_comes_back_crisp(self):
        truth = card()
        truth[:, 120:127, :3] = CYAN                       # an outline down the card, 7 px wide
        mask = np.zeros((H, W), bool)
        mask[120:170, 60:200] = True                       # a band of words across it
        out = shinyfill.fill(truth.copy(), mask, lama=blurred(truth, sigma=1.2))
        line = mask.copy()
        line[:, :122] = line[:, 125:] = False              # the line's core
        self.assertLess(float(np.abs(out[line][:, :3] - CYAN).max()), 8)        # its flat colour, not LaMa's blur
        cyan = np.abs(out[..., :3] - CYAN).max(-1) < 40
        widths = cyan[125:165, 100:150].sum(1)
        self.assertTrue(((widths >= 5) & (widths <= 9)).all(), widths)          # as wide as the print's
        beside = mask.copy()
        beside[:, 114:133] = False
        self.assertFalse(shinyfill.half_cyan(out[..., :3], CYAN)[beside].any())  # no haze beside it
        np.testing.assert_array_equal(out[~mask], truth[~mask])                  # only the hole changes

    def test_a_blot_of_a_colour_the_print_lacks_is_filled_again(self):
        truth = card()
        truth[:, 120:127, :3] = CYAN
        mask = np.zeros((H, W), bool)
        mask[120:170, 60:200] = True
        green = np.array([90, 190, 60], np.float32)
        calls = []

        def lama(rgba, m):
            calls.append(m.copy())
            return blurred(truth, tint=((70, 130, 90, 150), green) if len(calls) == 1 else None)(rgba, m)
        out = shinyfill.fill(truth.copy(), mask, lama=lama)
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[1][135, 80])                 # the blot refilled
        self.assertLess(float(np.abs(out[130:150, 70:90, :3] - 255).max()), 30)

    def test_alien_unless_the_print_paints_it_solid(self):
        rgb = card()[..., :3].copy()
        known = np.ones((H, W), bool)
        known[100:140, 100:140] = False
        rgb[110:120, 110:120] = (90, 190, 60)               # LaMa's green blot
        self.assertTrue(shinyfill.alien(rgb, known, ~known)[115, 115])
        rgb[60:200, 30] = (90, 190, 60)                     # a 1 px green edge (cyan meeting glow): not a colour
        self.assertTrue(shinyfill.alien(rgb, known, ~known)[115, 115])
        rgb[200:210, 200:210] = (90, 190, 60)               # a patch the print paints green
        self.assertFalse(shinyfill.alien(rgb, known, ~known)[115, 115])


class Even(unittest.TestCase):
    """reink, deghost, tint_inside: the hole's outlines one width and crisp, no ghost of the words in a body"""
    def test_a_swelling_stroke_is_drawn_again_at_the_prints_width(self):
        img = card()
        img[:, 120:126, :3] = CYAN                         # the print's outline, 6 px
        mask = np.zeros((H, W), bool)
        mask[100:200, 60:200] = True
        a = np.zeros((H, W), np.float32)
        for y in range(100, 200):                          # LaMa's: swelling from 3 to 14 px and back
            half = 1.5 + 5.5 * (0.5 + 0.5 * np.sin(y / 7.0))
            a[y, int(123 - half):int(123 + half)] = 1.0
        known = (np.abs(img[..., :3] - CYAN).max(-1) < 1) & ~mask
        out, alpha = shinyfill.reink(img.copy(), a, mask, known, CYAN)
        widths = (alpha[110:190, 60:200] >= 0.5).sum(1)
        self.assertLessEqual(int(widths.max() - widths.min()), 2)               # even
        self.assertTrue(abs(float(np.median(widths)) - 6) <= 1.5)                # the print's width
        edge = (alpha[110:190] > 0.05) & (alpha[110:190] < 0.95)
        self.assertLessEqual(int(edge.sum(1).max()), 4)                          # one pixel of edge a side

    def test_a_body_in_the_outlines_tint_is_no_outline(self):
        img = card()
        img[40:260, 30:230, :3] = (20, 150, 225)          # a blue arm (Gardevoir's), white round it
        mask = np.zeros((H, W), bool)
        mask[140:152, 90:170] = True                       # a line of words across it
        mask[0:30, 100:130] = True                         # and a hole in the white ground beside an outline
        img[0:40, 112:118, :3] = CYAN
        inside = shinyfill.tint_inside(img[..., :3], mask, CYAN)
        self.assertTrue(inside[146, 130])
        self.assertFalse(inside[10, 115])

    def test_the_words_ghost_goes_but_what_lama_draws_stays(self):
        img = card()
        yy = np.mgrid[:H, :W][0].astype(np.float32)
        img[..., :3] = np.stack([20 + 0 * yy, 120 + yy / 6, 200 + yy / 12], -1)   # a shaded body
        mask = np.zeros((H, W), bool)
        mask[140:146, 60:200] = True                       # a thin line of words
        out = img.copy()
        out[mask, :3] -= 8                                 # LaMa's fill a little off: the ghost
        out[141:145, 150:156, :3] = 255                    # and something it draws (a sparkle's core)
        a = np.zeros((H, W), np.float32)
        res = shinyfill.deghost(out, mask, a, np.zeros((H, W), bool))
        self.assertLess(float(np.abs(res[143, 100, :3] - img[143, 100, :3]).max()), 4)
        self.assertTrue((res[143, 153, :3] == 255).all())


class Sparkles(unittest.TestCase):
    def test_found_by_symmetry(self):
        img = sparkle_card()
        mask = np.zeros((H, W), bool)
        mask[156:185, 40:220] = True
        found = shinyfill.sparkles(img[..., :3], mask)
        self.assertEqual(len(found), 1)
        cx, cy, r, score = found[0]
        self.assertLessEqual(np.hypot(cx - 120, cy - 150), 1.5)
        self.assertLess(score, shinyfill.SYM_MAX)

    def test_hidden_half_rebuilt_from_its_half_turn(self):
        truth = sparkle_card()
        mask = np.zeros((H, W), bool)
        mask[156:185, 40:220] = True                       # a line of words over its lower arms
        white = lambda rgba, m: np.where(m[..., None], 255.0, rgba).astype(np.float32)    # LaMa's white smudge
        out = shinyfill.fill(truth.copy(), mask, lama=white)
        err = float(np.abs(out[mask][:, :3] - truth[mask][:, :3]).mean())
        before = float(np.abs(white(truth, mask)[mask][:, :3] - truth[mask][:, :3]).mean())
        self.assertLess(err, before / 4)

    def test_no_glow_no_sparkle(self):
        img = card()
        img[100:200, 50:150, :3] = (90, 190, 60)           # green, and the gold of a mask: not glow
        img[100:200, 150:200, :3] = (240, 200, 20)
        self.assertFalse((shinyfill.glow(img[..., :3]) > 0).any())


class Editor(unittest.TestCase):
    def test_applies_to_shiny_rare_only(self):
        self.assertTrue(shinyfill.applies({"rarity": "Shiny rare"}))
        self.assertFalse(shinyfill.applies({"rarity": "Secret Rare"}))     # the gold Tapu SV91-SV94
        self.assertFalse(shinyfill.applies(None))

    def test_tighter_letters_on_shiny_prints(self):
        for rarity, grow in (("Shiny rare", gxedit.SHINY_KEYLINE_GROW), ("Rare Holo GX", gxedit.KEYLINE_GROW)):
            with self.subTest(rarity=rarity), mock.patch.object(tcg, "card", return_value={"rarity": rarity}):
                self.assertEqual(gxedit.keyline_grow("sm2-157a"), grow)
        self.assertLess(gxedit.SHINY_KEYLINE_GROW, gxedit.KEYLINE_GROW)

    def test_cleaned_uses_it_for_shiny_prints(self):
        scan = np.full((1024, 733, 4), 255, np.float32)
        hole = np.zeros((1024, 733), bool)
        hole[600:620, 100:200] = True
        none = np.zeros((1024, 733), bool)
        for rarity, shiny in (("Shiny rare", True), ("Rare Holo GX", False)):
            with self.subTest(rarity=rarity), \
                 mock.patch.object(tcg, "card", return_value={"rarity": rarity}), \
                 mock.patch.object(gxedit, "taken_off", return_value=(hole, none, none)) as taken, \
                 mock.patch.object(gxedit.cache, "path", side_effect=lambda *p: mock.MagicMock(
                     exists=lambda: False, name=p[-1])) as path, \
                 mock.patch.object(gxedit, "save_rgba"), \
                 mock.patch.object(shinyfill, "fill", side_effect=lambda a, m, guide=None: a) as sfill, \
                 mock.patch("svrestyle.shinytwin.guide", return_value=None), \
                 mock.patch.object(gxedit, "keep_shown", side_effect=lambda c, s, o, m: m) as kept, \
                 mock.patch.object(gxedit.inpaint, "inpaint", side_effect=lambda a, m: a) as lama:
                gxedit.cleaned("sm2-157a", scan, {}, {}, ("moves",))
                self.assertTrue(kept.called)
                self.assertEqual((sfill.called, lama.called), (shiny, not shiny))
                self.assertEqual("shiny" in path.call_args.args[-1], shiny)
                self.assertEqual(taken.call_args.args[-1], gxedit.SHINY_KEYLINE_GROW if shiny else gxedit.KEYLINE_GROW)


class Kept(unittest.TestCase):
    """The print's own outlines stay out of the hole: the letter finder takes the flat cyan (luminance 129) next to
    the white ground for letters' ink"""
    @staticmethod
    def print_():
        img = np.full((1024, 733, 4), 255, np.float32)
        img[600:606, 100:400, :3] = CYAN                         # an outline across a line of words
        img[596:612, 200:212, :3] = 255                          # a letter over it, in its white keyline
        img[598:610, 202:210, :3] = 20
        img[700:702, 300:302, :3] = CYAN                         # a cyan speck (4 px)
        return img

    def test_its_outline_goes_back_not_the_letter(self):
        img = self.print_()
        hole = np.zeros((1024, 733), bool)
        hole[590:620, 90:420] = True                             # the finder's letters, the outline with them
        hole[695:705, 295:305] = True
        exclude = np.zeros_like(hole)
        exclude[590:620, 350:420] = True                         # (a cost icon's place)
        kept = shinyfill.shown_outlines(img[..., :3], hole, CYAN, exclude)
        self.assertTrue(kept[603, 150])
        self.assertFalse(kept[603, 205])                          # the letter
        self.assertFalse(kept[597, 205])                          # its keyline
        self.assertFalse(kept[701, 301])                          # too small a piece
        self.assertFalse(kept[603, 380])                          # excluded
        self.assertFalse(kept[~hole].any())

    def test_the_editor_keeps_them_on_shiny_prints_only(self):
        img = self.print_()
        hole = np.zeros((1024, 733), bool)
        hole[590:620, 90:420] = True
        for rarity, shiny in (("Shiny rare", True), ("Rare Holo GX", False)):
            with self.subTest(rarity=rarity), \
                 mock.patch.object(tcg, "card", return_value={"rarity": rarity}), \
                 mock.patch.object(gxedit, "_logo_mask", return_value=np.zeros((1024, 733), bool)):
                lama = gxedit.keep_shown("sma-SV48", img, {}, hole.copy())
                self.assertEqual(bool(lama[603, 150]), not shiny)
                self.assertTrue(lama[603, 205])                   # the letter goes either way


if __name__ == "__main__":
    unittest.main()
