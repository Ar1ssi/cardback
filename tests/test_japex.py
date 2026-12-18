"""Japanese Pokemon ex Double Rares made English in place (japex.py): the rule box's words taken off row by row and
the English lettering set in the box's inks, the text's strokes found in its ink (dark, or a Darkness ex's white), the
lines a glyph joined to art is taken on, which cards it converts. Run: python -m unittest discover tests. The checks
on real cards (Aura Seeker's ex) need the network, SVRESTYLE_TCGLIVE and SVRESTYLE_FONTS."""
import os
import unittest
from unittest import mock

import numpy as np

from svrestyle import exrule, japex, japrint

LIVE = bool(os.environ.get("SVRESTYLE_TCGLIVE")) and bool(os.environ.get("SVRESTYLE_FONTS")) \
    and bool(os.environ.get("SVRESTYLE_LIVE_M7"))
W, H = 733, 1024


class RuleBox(unittest.TestCase):
    def pill(self, h=34, w=200):
        """A silver pill (its rows' shade from 170 to 230), dark rims top and bottom, a dark word touching the rims."""
        sub = np.zeros((h, w, 3), np.float32)
        shade = np.linspace(170, 230, h)[:, None, None]
        sub[:] = shade
        sub[:2] = sub[-2:] = 40
        sub[:, :6] = 90                                # art beside the pill
        sub[2:h - 2, 60:70] = 30                       # a glyph from rim to rim
        return sub, shade

    def test_words_touching_the_rims_are_taken_off(self):
        sub, shade = self.pill()
        clean, hole, ink, span = japex._take_off(sub, dark=True)
        self.assertTrue(hole[10:20, 60:70].all())
        np.testing.assert_allclose(clean[5:29, 60:70, 0], np.broadcast_to(shade[5:29, :, 0], (24, 10)), atol=3)
        self.assertFalse(span[:, :6].any())            # the art beside it is no ground
        np.testing.assert_allclose(clean[:, :6], sub[:, :6])

    def test_light_words_on_the_label(self):
        sub = np.full((26, 120, 3), 12, np.float32)
        sub[8:18, 30:40] = 250
        clean, hole, ink, _ = japex._take_off(sub, dark=False)
        self.assertTrue(hole[8:18, 30:40].all())
        self.assertLess(float(clean[8:18, 30:40].max()), 40)
        np.testing.assert_allclose(ink, [250, 250, 250])

    def test_the_lettering_printings(self):
        self.assertEqual(japex.rule_printing(None, False), "a")
        self.assertEqual(japex.rule_printing(None, True), "b")

    def test_english_lettering_set_in_the_boxs_inks(self):
        art = np.zeros((H, W, 4), np.float32)
        art[..., :3] = 200
        x0, y0, x1, y1 = exrule.RUNS["label"][0]
        art[y0 + 2:y1 - 2, x0:x1, :3] = 10             # the label's black (inside its run: line 2's rows are silver)
        words = {name: np.zeros((b[3] - b[1], b[2] - b[0]), np.float32) for name, (b, _, _) in exrule.RUNS.items()}
        for cov in words.values():
            cov[8:14, 20:40] = 1
        with mock.patch.object(japex, "_lettering", return_value=words):
            out = japex.rule_box(art, art, mega=False)
        lx0, ly0 = exrule.RUNS["label"][0][:2]
        np.testing.assert_allclose(out[ly0 + 10, lx0 + 30, :3], 255, atol=1)     # no label words: white
        l1x0, l1y0 = exrule.RUNS["line1"][0][:2]
        np.testing.assert_allclose(out[l1y0 + 10, l1x0 + 30, :3], japex.DARK, atol=1)   # line 2's ink, else dark


class Strokes(unittest.TestCase):
    def panel(self, ground, ink):
        img = np.zeros((H, W, 4), np.float32)
        img[..., :3] = ground
        img[600:620, 100:300, :3] = ink                # a line of letters
        img[540:700, 400:406, :3] = ink                # art: a tall thin shape of the same shade
        return img

    def test_dark_and_light_ink(self):
        dark = japex._glyphs(japex._strokes(self.panel(200, 20), japex.MOVES_ZONE))
        self.assertTrue(dark[605, 150] and not dark[650, 402])
        light = japex._glyphs(japex._strokes(self.panel(40, 250), japex.MOVES_ZONE, light=True))
        self.assertTrue(light[605, 150] and not light[650, 402])

    def test_a_glyph_joined_to_art_on_a_text_line(self):
        img = self.panel(200, 20)
        img[600:620, 388:400, :3] = 20                 # a letter touching the tall shape
        strokes = japex._strokes(img, japex.MOVES_ZONE)
        words = japex._glyphs(strokes)
        self.assertFalse(words[610, 392])
        rows = japex.text_rows(words)
        self.assertTrue((strokes & rows)[610, 392])
        self.assertFalse((strokes & rows)[690, 402])   # the art off the line stays

    def test_name_rows_from_the_cost_icons(self):
        rows = japex.name_rows([(60.0, 700.0, 18.0)])
        self.assertTrue(rows[700, 650] and rows[680, 100] and not rows[730, 650] and not rows[700, 40])


class Which(unittest.TestCase):
    def test_double_rare_ex_only(self):
        recs = {"ja-M7-057": {"category": "Pokemon", "name": "Mega Lucario Z ex", "rarity": "Double rare"},
                "ja-M7-200": {"category": "Pokemon", "name": "Mega Lucario Z ex", "rarity": "Ultra Rare"},
                "ja-M7-016": {"category": "Pokemon", "name": "Blastoise", "rarity": "Rare"}}
        with mock.patch("svrestyle.tcg.card", side_effect=lambda c: recs[c]), \
                mock.patch("svrestyle.japanese.is_modern", return_value=True):
            self.assertTrue(japex.converts("ja-M7-057"))
            self.assertFalse(japex.converts("ja-M7-200"))
            self.assertFalse(japex.converts("ja-M7-016"))
        self.assertTrue(japex.is_mega({"family": "ex", "prefix": "", "name": "Mega Lucario Z"}))
        self.assertFalse(japex.is_mega({"family": "ex", "prefix": "", "name": "Sceptile"}))


@unittest.skipUnless(LIVE, "set SVRESTYLE_TCGLIVE, SVRESTYLE_FONTS and SVRESTYLE_LIVE_M7=1 for the real cards")
class RealCards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from svrestyle import typeset as ts
        ts.configure(os.environ["SVRESTYLE_FONTS"])

    def test_logos_found(self):
        from svrestyle import japanese
        for cid, mega in (("ja-M7-008", False), ("ja-M7-057", True)):
            self.assertIsNotNone(japex.find_logo(japanese.printed(cid), mega), cid)

    def test_darkness_ex_prints_white(self):
        from svrestyle import japanese
        self.assertGreater(float(np.mean(japex.text_ink(japanese.printed("ja-M7-054"))[0])), 128)
        self.assertLess(float(np.mean(japex.text_ink(japanese.printed("ja-M7-008"))[0])), 128)

    def test_no_japanese_left_in_the_moves(self):
        from svrestyle import japanese
        for cid in ("ja-M7-008", "ja-M7-054", "ja-M7-057"):
            front, _ = japrint.english_print(cid)
            jp = japanese.printed(cid)
            light = japex._light(japex.text_ink(jp))
            left = japex.moves_mask(jp, light) & japex.moves_mask(front, light)
            # what is found on both is the English words over the Japanese ones' place: little of it is the same ink
            x0, y0, x1, y1 = japex.MOVES_ZONE
            same = np.abs(front[..., :3] - jp[..., :3]).max(-1) < 6
            self.assertLess(float((left & same)[y0:y1, x0:x1].mean()), 0.01, cid)


if __name__ == "__main__":
    unittest.main()
