"""The Japanese print as a reference for the shiny full-art fill (shinytwin.py), on drawn cards: its words are found
(not the art's outlines), its banner where it lies, the art it shows taken over in the English print's colours, and
the GX editor fills with it (and keeps no fill made without it when it could not be fetched). No network or model.
Run: python -m unittest discover tests"""
import unittest
from unittest import mock

import cv2
import numpy as np

from svrestyle import cache, gxedit, shinyfill, shinytwin, tcg

H, W = 1024, 733


def white():
    return np.full((H, W, 3), 255, np.float32)


class Words(unittest.TestCase):
    def test_letters_ringed_by_their_keyline_not_outlines(self):
        jp = white()
        jp[300:400, 100:600] = (150, 200, 235)                 # a light blue body
        jp[200:214, 100:110] = 20                               # a letter on the white ground
        cv2.circle(jp, (400, 600), 150, (30, 30, 30), 4)        # a long dark outline
        jp[350:356, 300:306] = 40                               # a dark spot on the body (an eye): its ring is blue
        found = shinytwin.words(jp)
        self.assertTrue(found[207, 105])
        self.assertTrue(found[207, 112])                        # with its keyline
        self.assertFalse(found[600, 250])                       # the outline's stroke (x 250 = 400 - 150)
        self.assertFalse(found[353, 303])

    def test_the_banner_is_found_where_the_japanese_sets_it(self):
        top = gxedit.BANNER_AT["gx"]
        en, jp = white(), white()
        for img, at in ((en, top), (jp, top + 17)):
            img[at:at + 57, 40:690] = np.linspace(20, 180, 650)[None, :, None] * np.array([0.2, 0.5, 1.0])
        found = shinytwin.banner(jp, en, top)
        rows = np.flatnonzero(found.any(1))
        self.assertLessEqual(abs(rows.min() - (top + 17 - 6)), 2)
        self.assertLessEqual(abs(rows.max() - (top + 17 + 62)), 2)


class Transfer(unittest.TestCase):
    def test_hidden_pixels_take_the_english_colours_of_alike_ones(self):
        en, jp = white(), white()
        en[:, :366] = (150, 150, 150)                           # English: a grey body left, white right
        jp[:, :366] = (90, 170, 90)                             # Japanese: the body greenish, the ground grey
        jp[:, 366:] = (225, 225, 225)
        hole = np.zeros((H, W), bool)
        hole[500:520, 300:430] = True
        en[hole] = 0                                            # what the hole hides is not looked at
        pred, weight = shinytwin.transfer(en, ~hole, jp, hole)
        np.testing.assert_allclose(pred[510, 320], (150, 150, 150), atol=1)
        np.testing.assert_allclose(pred[510, 400], (255, 255, 255), atol=1)
        self.assertTrue((weight[hole] > shinytwin.WEIGHT_MIN).all())

    def test_an_outline_on_an_icy_body_stays_an_outline(self):
        """Articuno: the English outline flat cyan on a light blue body, the Japanese one a light blue much like the
        body's; averaged with the body round it, it faded"""
        en, jp = white(), white()
        en[:, :] = (190, 220, 240)
        jp[:, :] = (205, 222, 238)
        en[:, 360:367] = shinyfill.CYAN
        jp[:, 360:367] = (175, 208, 236)                         # 35 levels off the body's
        hole = np.zeros((H, W), bool)
        hole[500:530, 300:430] = True
        line = np.zeros((H, W), bool)
        line[:, 360:367] = True
        pred, _ = shinytwin.transfer(en, ~hole, jp, hole, line & ~hole)
        self.assertLess(float(np.abs(pred[515, 363] - shinyfill.CYAN).max()), 25)
        np.testing.assert_allclose(pred[515, 330], (190, 220, 240), atol=3)

    def test_registered_onto_the_english_print(self):
        rng = np.random.default_rng(3)
        en = cv2.GaussianBlur(rng.uniform(0, 255, (H, W, 3)).astype(np.float32), (0, 0), 2.5)
        en = np.clip((en - en.mean()) * 4 + 128, 0, 255)
        A = np.float32([[1 / 0.98, 0, 3.0], [0, 1 / 0.98, -2.0]])        # the English print onto a 748x1044 one
        jp = cv2.warpAffine(en, A, (748, 1044), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        warped, lands = shinytwin.register(jp, en)
        inner = np.s_[40:-40, 40:-40]
        self.assertLess(float(np.abs(warped[inner] - en[inner]).mean()), 6)
        self.assertTrue(lands[inner].all())


class Guide(unittest.TestCase):
    def test_words_of_the_japanese_print_are_not_taken(self):
        en = white()
        en[:, :366] = (150, 150, 150)
        jp = en * 0.9                                            # the same art, greyer
        jp[597:617, 117:133] = 245                              # a Japanese letter in the hole, in its keyline
        jp[600:614, 120:130] = 20
        hole = np.zeros((H, W), bool)
        hole[595:620, 100:200] = True
        with mock.patch.object(shinytwin, "register", side_effect=lambda j, e: (j, np.ones((H, W), bool))):
            ref = shinytwin.reference("sma-SV48", en, jp=jp)
            pred, sure = shinytwin.guide("sma-SV48", np.dstack([en, np.full((H, W), 255.0)]), hole, ref=ref)
        self.assertFalse(sure[607, 125])                        # the letter and its keyline: left to LaMa
        self.assertFalse(sure[607, 132])
        self.assertTrue(sure[598, 180])
        np.testing.assert_allclose(pred[598, 180], (150, 150, 150), atol=1)

    def test_no_twin_no_guide(self):
        self.assertIsNone(shinytwin.twin("sm3-150"))
        self.assertIsNone(shinytwin.guide("sm3-150", np.zeros((H, W, 4), np.float32), np.ones((H, W), bool)))
        self.assertEqual(shinytwin.twin("sm2-157a"), 36123)          # GX Ultra Shiny 234, Metagross-GX
        self.assertEqual(len(shinytwin.TWINS), 36)


class Fill(unittest.TestCase):
    def test_lama_fills_round_what_the_guide_sets(self):
        rgba = np.full((H, W, 4), 255, np.float32)
        rgba[:, :, :3] = (250, 250, 250)
        hole = np.zeros((H, W), bool)
        hole[500:540, 100:400] = True
        sure = np.zeros((H, W), bool)
        sure[500:540, 100:250] = True
        prior = np.zeros((H, W, 3), np.float32)
        prior[...] = (250, 250, 250)
        seen = []

        def lama(img, m):
            seen.append((m.copy(), img[..., :3].copy()))
            out = img.copy()
            out[m, :3] = 250
            return out
        shinyfill.fill(rgba, hole, lama=lama, guide=(prior, sure))
        first, given = seen[0]
        np.testing.assert_array_equal(first, hole & ~sure)       # LaMa fills the rest only
        self.assertTrue((given[sure] == 250).all())              # with the guide's pixels round it

    def test_the_editor_fills_twin_prints_with_their_japanese_print(self):
        scan = np.full((H, W, 4), 255, np.float32)
        hole = np.zeros((H, W), bool)
        hole[600:620, 100:200] = True
        none = np.zeros((H, W), bool)
        made = (np.zeros((H, W, 3), np.float32), hole)
        for fails in (False, True):
            with self.subTest(offline=fails), \
                 mock.patch.object(tcg, "card", return_value={"rarity": "Shiny rare"}), \
                 mock.patch.object(gxedit, "taken_off", return_value=(hole, none, none)), \
                 mock.patch.object(gxedit.cache, "path", side_effect=lambda *p: mock.MagicMock(
                     exists=lambda: False, name=p[-1])) as path, \
                 mock.patch.object(gxedit, "save_rgba") as saved, \
                 mock.patch.object(shinytwin, "guide", side_effect=cache.DownloadError("offline") if fails
                                   else (lambda *a: made)) as guided, \
                 mock.patch.object(gxedit, "keep_shown", side_effect=lambda c, s, o, m: m), \
                 mock.patch.object(shinyfill, "fill", side_effect=lambda a, m, guide=None: a) as filled:
                gxedit.cleaned("sma-SV48", scan, {}, {}, ("moves",))
                self.assertTrue(guided.called)
                self.assertIs(filled.call_args.kwargs["guide"], None if fails else made)
                self.assertIn(f"jp{shinytwin.VERSION}", path.call_args.args[-1])
                self.assertEqual(saved.called, not fails)       # a fill made offline is not kept


if __name__ == "__main__":
    unittest.main()
