"""Textless shiny prints (textless.py) and the ComfyUI client's sizing (comfy.py)."""
import math
import unittest
from unittest import mock

import numpy as np

from svrestyle import comfy, gxedit, tcg, textless


class Fit(unittest.TestCase):
    def test_reference_scaling_keeps_it(self):
        for w, h in ((733, 1024), (733, 464), (400, 300)):
            ww, hh, s = comfy.fit(w, h)
            sc = math.sqrt(1024 * 1024 / (ww * hh))
            self.assertEqual((round(ww * sc / 8) * 8, round(hh * sc / 8) * 8), (ww, hh))
            self.assertLessEqual(round(w * s), ww)
            self.assertLessEqual(round(h * s), hh)
            self.assertGreater(w * s * h * s / (ww * hh), 0.97)

    def test_whole_card(self):
        self.assertEqual(comfy.fit(733, 1024)[:2], (864, 1208))


class Graph(unittest.TestCase):
    def test_no_reference(self):
        g = comfy._graph("p.png", "fix", 1)
        self.assertNotIn("image2", g["7"]["inputs"])
        self.assertEqual([k for k in g if g[k]["class_type"] == "LoadImage"], ["4"])

    def test_references_are_pictures_two_and_three(self):
        g = comfy._graph("p.png", "fix", 1, ["a.png", "b.png"])
        for enc in ("7", "8"):
            inputs = g[enc]["inputs"]
            self.assertEqual(inputs["image1"], ["4", 0])
            self.assertEqual(g[inputs["image2"][0]]["inputs"]["image"], "a.png")
            self.assertEqual(g[inputs["image3"][0]]["inputs"]["image"], "b.png")
        self.assertEqual(g["11"]["inputs"]["pixels"], ["4", 0])     # the edit is still Picture 1's

    def test_at_most_two(self):
        rgb = np.zeros((8, 8, 3), np.uint8)
        with mock.patch.object(comfy, "available", return_value=True):
            with self.assertRaises(ValueError):
                comfy.edit(rgb, "fix", 1, [rgb] * 3)


class Match(unittest.TestCase):
    def test_colours_shift_to_the_print(self):
        prn = np.full((200, 200, 3), 200, np.float32)
        q = prn - 30                                  # the edit a shade darker all over
        hole = np.zeros((200, 200), bool)
        hole[80:120, 60:140] = True
        out = textless.match(prn, q, hole)
        self.assertLess(np.abs(out[hole] - 200).max(), 1.0)

    def test_a_line_only_one_has_is_not_counted(self):
        prn = np.full((200, 200, 3), 200, np.float32)
        prn[:, 100:104] = 0                           # the print's line next to the hole: the edit has none
        q = np.full((200, 200, 3), 200, np.float32)
        hole = np.zeros((200, 200), bool)
        hole[80:120, 106:160] = True
        out = textless.match(prn, q, hole)
        self.assertLess(np.abs(out[hole] - 200).max(), 1.0)


class Editor(unittest.TestCase):
    def test_kept_textless_print_is_used(self):
        own = np.full((1024, 733, 4), 255, np.float32)
        own[20:60, 600:650, :3] = 10                  # the type icon
        own[300:320, 100:300, :3] = 0                 # words the textless print took off
        kept = own.copy()
        kept[300:320, 100:300, :3] = 255
        scan = own.copy()
        scan[20:60, 600:650, :3] = 90                 # a retype's new icon
        with mock.patch.object(textless, "stored", return_value=kept), \
             mock.patch.object(tcg, "scan", return_value=own), \
             mock.patch.object(gxedit, "cleaned") as cleaned:
            out = gxedit.textless("sm2-157a", scan, {}, True)
        self.assertFalse(cleaned.called)
        self.assertTrue((out[300:320, 100:300, :3] == 255).all())
        self.assertTrue((out[20:60, 600:650, :3] == 90).all())

    def test_not_made_yet_filled_as_before(self):
        with mock.patch.object(textless, "stored", return_value=None), \
             mock.patch.object(gxedit, "cleaned", return_value="filled") as cleaned:
            self.assertEqual(gxedit.textless("sma-SV48", None, {"attacks": []}, False), "filled")
        self.assertEqual(cleaned.call_args.args[4], gxedit.GROUPS)


class Compose(unittest.TestCase):
    def test_the_edit_goes_in_the_hole_and_the_banner_from_its_template(self):
        scan = np.full((1024, 733, 4), 255, np.float32)
        scan[400:410, 100:200, :3] = 0                # a word
        edit = np.full((1024, 733, 3), 250, np.uint8)
        hole = np.zeros((1024, 733), bool)
        hole[398:412, 98:202] = True
        banner = np.zeros((1024, 733), bool)
        banner[730:740, 300:400] = True
        with mock.patch.object(textless, "holes", return_value=(hole, banner)), \
             mock.patch.object(gxedit, "banner_top", return_value=722), \
             mock.patch.object(gxedit, "_fill_banner", side_effect=lambda img, *a: img + 0) as fb:
            out = textless.compose("sma-SV48", scan, {}, edit, True)
        self.assertTrue(fb.called)
        self.assertLess(np.abs(out[400:410, 100:200, :3] - 255).max(), 6)   # matched to the white round it
        self.assertTrue((out[~hole][:, :3] == 255).all())


class Make(unittest.TestCase):
    def test_lama_first_then_one_qwen_pass_for_both_prints(self):
        """LaMa takes the words off (Qwen never sees them); one Qwen edit of that, set into the no-GX hole; the GX print
        made from the no-GX one (with_banner)."""
        scan = np.full((1024, 733, 4), 255, np.float32)
        hole_n = np.zeros((1024, 733), bool)
        hole_n[100:120, 100:200] = True                       # words
        hole_n[700:760, :] = True                             # the banner's band
        no = np.zeros((1024, 733), bool)
        qwen = np.full((1024, 733, 3), 10, np.uint8)
        seen, lama, saved, banner_from = [], [], {}, []

        def inpaint(img, mask):
            lama.append(mask.copy())
            out = np.asarray(img, np.float32).copy()
            out[mask, :3] = 30
            return out

        with mock.patch.object(textless, "path", side_effect=lambda c, g: f"{c}-{g}"),              mock.patch.object(textless, "prompt", return_value="repair"),              mock.patch.object(tcg, "scan", return_value=scan),              mock.patch.object(textless.gxprint, "read_card", return_value={}),              mock.patch.object(gxedit, "Printed"),              mock.patch.object(textless, "holes", return_value=(hole_n, no)),              mock.patch.object(textless.shinytwin, "twin", return_value=None),              mock.patch.object(textless.inpaint, "inpaint", side_effect=inpaint),              mock.patch.object(textless.comfy, "edit", side_effect=lambda rgb, p, s, refs: seen.append((rgb.copy(), p, refs)) or qwen),              mock.patch.object(textless, "compose", return_value=np.full((1024, 733, 4), 50, np.float32)) as compose,              mock.patch.object(textless, "with_banner", side_effect=lambda c, s_, o, n, p: banner_from.append(n) or n + 1),              mock.patch.object(textless, "save_rgba", side_effect=lambda img, p: saved.__setitem__(p, img)):
            textless.make("sm3-20", force=True)
        self.assertEqual(len(seen), 1)                        # one pass
        self.assertTrue((lama[0] == hole_n).all())            # LaMa over the whole no-GX hole
        self.assertTrue((seen[0][0][100:120, 100:200] == 30).all())   # Qwen sees LaMa's fill, not the words
        self.assertEqual(compose.call_args.args[4], False)    # composed once: the no-GX print
        self.assertEqual(seen[0][2], [])                      # no Japanese print: no second picture
        self.assertIsNone(compose.call_args.args[7])          # nor the hole closed
        self.assertTrue((saved["sm3-20-False"] == 50).all())
        self.assertTrue((banner_from[0] == 50).all() and (saved["sm3-20-True"] == 51).all())

    def test_with_banner_takes_the_banners_rows_only(self):
        top = gxedit.banner_top({})
        scan = np.full((1024, 733, 4), 255, np.float32)
        scan[top:top + 59, 40:690, :3] = 20                   # the print's banner, rims and all
        scan[top - 4:top, 50:300, :3] = 0                     # an attack's descenders just above it
        scan[top + 62:top + 72, 50:300, :3] = 0               # a GX text line the GX hole misses
        hole_n = np.zeros((1024, 733), bool)
        hole_n[top - 20:top + 80, :] = True
        hole_g = np.zeros((1024, 733), bool)
        hole_g[top + 50:top + 62, 100:200] = True             # the GX hole reaching the banner's bottom rim
        rows = np.zeros((1024, 733), bool)
        rows[top - 3:top + 60, 28:703] = True                 # _banner_rows: 3 rows past the banner each way
        nogx = np.full((1024, 733, 4), 120, np.float32)
        with mock.patch.object(textless, "holes", side_effect=lambda c, s, o, g, p: (hole_g if g else hole_n, np.zeros((1024, 733), bool))),              mock.patch.object(gxedit, "_banner_rows", return_value=rows):
            out = textless.with_banner("sm12-1", scan, {}, nogx)
        self.assertTrue((out[top:top + 59, 40:690, :3] == 20).all())   # the banner back whole, rim under the GX hole too
        self.assertTrue((out[top - 3:top, 50:300, :3] == 120).all())   # the descenders stay off
        self.assertTrue((out[top + 59:top + 72, 50:300, :3] == 120).all())   # the stray line stays off


    def test_the_twins_art_stays_out_of_lamas_hole_and_qwen_sees_the_twin(self):
        scan = np.full((64, 64, 4), 255, np.float32)
        hole = np.zeros((64, 64), bool)
        hole[10:30, 10:30] = True
        shown = np.zeros((64, 64), bool)
        shown[10:20, 10:30] = True
        art = np.full((64, 64, 3), 77, np.float32)
        ref = (np.full((64, 64, 3), 99, np.float32), np.ones((64, 64), bool))
        got = {}

        def inpaint(img, mask):
            got["img"], got["mask"] = np.asarray(img).copy(), mask.copy()
            return np.asarray(img, np.float32)

        with mock.patch.object(textless, "path", side_effect=lambda c, g: f"{c}-{g}"),              mock.patch.object(textless, "prompt", side_effect=lambda c, s, twin=False: f"twin={twin}"),              mock.patch.object(tcg, "scan", return_value=scan),              mock.patch.object(textless.gxprint, "read_card", return_value={}),              mock.patch.object(gxedit, "Printed"),              mock.patch.object(textless, "holes", return_value=(hole, np.zeros((64, 64), bool))),              mock.patch.object(textless.shinytwin, "twin", return_value="36123"),              mock.patch.object(textless.shinytwin, "reference", return_value=ref),              mock.patch.object(textless.shinytwin, "guide", return_value=(art, shown)) as guide,              mock.patch.object(textless.shinytwin, "picture", return_value=np.full((64, 64, 3), 5, np.float32)),              mock.patch.object(textless.inpaint, "inpaint", side_effect=inpaint),              mock.patch.object(textless.comfy, "edit", return_value=np.zeros((64, 64, 3), np.uint8)) as edit,              mock.patch.object(textless, "compose", return_value=scan) as compose,              mock.patch.object(textless, "with_banner", return_value=scan),              mock.patch.object(textless, "save_rgba"):
            textless.make("sm2-157a", force=True)
        self.assertIs(guide.call_args.args[3], ref)           # registered once, used for both
        self.assertTrue((got["img"][10:20, 10:30, :3] == 77).all())
        self.assertFalse(got["mask"][10:20].any())
        self.assertTrue(got["mask"][20:30, 10:30].all())
        rgb, prompt, seed, refs = edit.call_args.args
        self.assertEqual(prompt, "twin=True")
        self.assertEqual(len(refs), 1)
        self.assertTrue((refs[0] == 5).all())
        self.assertEqual(compose.call_args.args[7], textless.TWIN_CLOSE)


    def test_the_name_bar_is_lamas_and_a_tag_teams_banner_found_where_it_is(self):
        """sm12-63: the twin's art between the letters of the name broke the name block back into words; sm12-1: a TAG
        TEAM's banner looked for at a Pokemon-GX's rows was missed on the Japanese print."""
        scan = np.full((1024, 733, 4), 255, np.float32)
        hole = np.zeros((1024, 733), bool)
        hole[40:80, 150:400] = True                           # the name
        hole[500:520, 100:600] = True                         # a line of text
        shown = np.ones((1024, 733), bool)
        got = {}

        def inpaint(img, mask):
            got.setdefault("mask", mask.copy())
            return np.asarray(img, np.float32)

        with mock.patch.object(textless, "path", side_effect=lambda c, g: f"{c}-{g}"), \
             mock.patch.object(textless, "prompt", return_value="p"), \
             mock.patch.object(tcg, "scan", return_value=scan), \
             mock.patch.object(textless.gxprint, "read_card", return_value={"tag_team": True}), \
             mock.patch.object(gxedit, "Printed"), \
             mock.patch.object(textless, "holes", return_value=(hole, np.zeros((1024, 733), bool))), \
             mock.patch.object(textless.shinytwin, "twin", return_value=37000), \
             mock.patch.object(textless.shinytwin, "reference", return_value=("ref", shown)) as reference, \
             mock.patch.object(textless.shinytwin, "guide",
                               return_value=(np.zeros((1024, 733, 3), np.float32), shown)) as guide, \
             mock.patch.object(textless.shinytwin, "picture", return_value=np.zeros((1024, 733, 3), np.float32)) as pic, \
             mock.patch.object(textless.inpaint, "inpaint", side_effect=inpaint), \
             mock.patch.object(textless.comfy, "edit", return_value=np.zeros((1024, 733, 3), np.uint8)), \
             mock.patch.object(textless, "compose", return_value=scan), \
             mock.patch.object(textless, "with_banner", return_value=scan), \
             mock.patch.object(textless, "save_rgba"):
            textless.make("sm12-1", force=True)
        top = gxedit.banner_top({"tag_team": True})
        self.assertNotEqual(top, gxedit.banner_top({}))
        self.assertEqual(reference.call_args.kwargs["top"], top)
        self.assertEqual(guide.call_args.args[4], top)
        self.assertEqual(pic.call_args.args[3], top)
        self.assertTrue(got["mask"][40:80, 150:400].all())   # the name: all LaMa's (one block)
        self.assertFalse(got["mask"][500:520].any())          # the text line: the twin's art


class NameBlocks(unittest.TestCase):
    def test_letters_in_the_name_zone_become_one_block(self):
        hole = np.zeros((1024, 733), bool)
        for x in range(150, 400, 30):                         # letters with gaps between them
            hole[40:80, x:x + 18] = True
        hole[500:540, 150:160] = hole[500:540, 180:190] = True   # words lower down: not the name zone
        block = textless.name_blocks(hole)
        self.assertTrue(block[45:75, 150:395].all())          # the gaps between the letters filled
        self.assertFalse(block[:, :130].any())
        self.assertFalse(block[500:540].any())                # only the name zone


class StagePieces(unittest.TestCase):
    def test_a_stage_cards_strip_stays_out_of_the_hole(self):
        lama = np.zeros((1024, 733), bool)
        lama[40:100, 100:400] = True                          # the name's hole, reaching the strip's top rows
        pieces = np.zeros((1024, 733), bool)
        pieces[95:125, 108:440] = True                        # the "Evolves from" strip
        nothing = np.zeros((1024, 733), bool)
        with mock.patch.object(gxedit, "taken_off", return_value=(lama, nothing, nothing)), \
             mock.patch.object(gxedit, "blank"), mock.patch.object(gxedit, "keyline_grow", return_value=3), \
             mock.patch.object(textless.gxprint, "stage_pieces", return_value=pieces):
            stage, _ = textless.holes("sm115-20", None, {"stage": 1}, False)
            basic, _ = textless.holes("sm12-1", None, {"stage": 0}, False)
        x0, y0, x1, y1 = textless.gx.STAGE_PIECES[1]
        self.assertFalse(stage[y0:y1, x0:x1].any())           # the strip's box
        self.assertFalse(stage[95:125, 108:440].any())
        self.assertTrue(stage[40:y0, 100:400].all())
        self.assertTrue(basic[95:100, 108:400].all())         # a Basic card has no strip to keep


class Regular(unittest.TestCase):
    def test_the_first_in_set_print_of_each_gx_is_regular(self):
        cards = [{"id": "sm1-110", "localId": "110", "name": "Gumshoos GX"},
                 {"id": "sm1-145", "localId": "145", "name": "Gumshoos GX"},       # its full art, in the count
                 {"id": "sm1-111", "localId": "111", "name": "Gumshoos"},
                 {"id": "sm1-160", "localId": "160", "name": "Tauros GX"},         # past the count: rainbow
                 {"id": "sm1-100", "localId": "100", "name": "Tauros GX"}]
        sets = {"sm1": {"cardCount": {"official": 149}, "cards": cards}}
        with mock.patch.object(tcg, "set_info", side_effect=lambda s: sets.get(s, {})):
            self.assertTrue(textless.regular("sm1-110"))
            self.assertTrue(textless.regular("sm1-100"))
            self.assertFalse(textless.regular("sm1-145"))        # full art: a later print of the same name
            self.assertFalse(textless.regular("sm1-160"))        # past the official count
            self.assertFalse(textless.regular("sm1-111"))        # not a GX
            self.assertFalse(textless.regular("smp-SM90"))       # a promo
            self.assertFalse(textless.regular("sma-SV49"))       # Shiny Vault: a shiny print, not a regular one
            self.assertEqual(textless.regular_cards(), ["sm1-100", "sm1-110"])

    def test_prompt_by_kind(self):
        white = np.full((1024, 733, 4), 255, np.float32)
        cyan = white.copy()
        cyan[200:400, 100:600, :3] = textless.shinyfill.CYAN     # cyan outlines over a share of the art
        with mock.patch.object(tcg, "card", return_value={"rarity": "Shiny rare"}), \
             mock.patch.object(textless.shinyfill, "applies", return_value=True):
            self.assertEqual(textless.prompt("sma-SV49", cyan), textless.SHINY_PROMPT)
            self.assertEqual(textless.prompt("sma-SV63", white), textless.SHINY_OWN_PROMPT)   # an Ultra Beast's
        with mock.patch.object(tcg, "card", return_value={"rarity": "Ultra Rare"}), \
             mock.patch.object(textless.shinyfill, "applies", return_value=False):
            self.assertEqual(textless.prompt("sm3-20"), textless.REGULAR_PROMPT)

    def test_prompt_with_the_japanese_print(self):
        for shiny, want in ((True, textless.SHINY_TWIN_PROMPT), (False, textless.REGULAR_TWIN_PROMPT)):
            with mock.patch.object(tcg, "card", return_value={}), \
                 mock.patch.object(textless.shinyfill, "applies", return_value=shiny):
                self.assertEqual(textless.prompt("sma-SV58", np.zeros((1024, 733, 4), np.float32), True), want)
        self.assertIn("Picture 2", textless.REGULAR_TWIN_PROMPT)
        with mock.patch.object(tcg, "card", return_value={}),              mock.patch.object(textless.shinyfill, "applies", return_value=True):
            self.assertEqual(textless.prompt("sma-SV56", None, True),
                             textless.SHINY_TWIN_PROMPT + " " + textless.HINTS["sma-SV56"])   # Greninja's toes
        self.assertIn(textless.NO_TEXT, textless.REGULAR_TWIN_PROMPT)

    def test_every_regular_print_has_a_japanese_print(self):
        with mock.patch.object(textless, "regular_ids",
                               side_effect=lambda s: frozenset(c for c in textless.shinytwin.REGULAR_TWINS
                                                               if c.rsplit("-", 1)[0] == s)):
            self.assertEqual(len(textless.regular_cards()), 166)
        self.assertTrue(all(textless.shinytwin.twin(c) for c in textless.shinytwin.REGULAR_TWINS))
        self.assertEqual(textless.shinytwin.twin("sma-SV58"), 36107)      # the shiny ones as before


class Picture(unittest.TestCase):
    def test_nothing_on_it_to_copy(self):
        """The Japanese print's words go to LaMa; its name bar and weakness row are the English print's own."""
        from svrestyle import shinytwin
        warped = np.full((1024, 733, 3), 200, np.float32)
        rough = np.full((1024, 733, 4), 40, np.float32)
        words = np.zeros((1024, 733), bool)
        words[500:510, 100:200] = True
        lama = {}

        def inpaint(img, mask):
            lama["mask"] = mask.copy()
            out = np.asarray(img, np.float32).copy()
            out[mask, :3] = 120
            return out

        none = lambda *a: np.zeros((1024, 733), bool)
        with mock.patch.object(shinytwin, "words", return_value=words), \
             mock.patch.object(shinytwin, "banner", side_effect=none), \
             mock.patch.object(shinytwin, "badges", side_effect=none), \
             mock.patch.object(gxedit, "_slot_icons", side_effect=none), \
             mock.patch("svrestyle.gxprint.logo_mask", side_effect=none), \
             mock.patch("svrestyle.inpaint.inpaint", side_effect=inpaint):
            out = shinytwin.picture((warped, np.ones((1024, 733), bool)), warped, rough)
        self.assertTrue(lama["mask"][500:510, 100:200].all())
        self.assertTrue((out[500:510, 100:200] == 120).all())
        x0, y0, x1, y1 = gxedit.NAME_ZONE
        self.assertTrue((out[y0:y1, x0:x1] == 40).all())
        self.assertTrue((out[shinytwin.ROW_TOP:] == 40).all())
        self.assertTrue((out[300:400, 300:400] == 200).all())          # the art as it is


class FromTextless(unittest.TestCase):
    def setUp(self):
        self.own = np.full((60, 80, 4), 200, np.float32)
        self.own[20:30, 10:70, :3] = 0                        # a word
        self.kept = self.own.copy()
        self.kept[18:32, 8:72, :3] = 120                      # Qwen's art where the word was
        self.lama = np.zeros((60, 80), bool)
        self.lama[18:32, 8:72] = True

    def test_the_hole_is_the_textless_art(self):
        with mock.patch.object(tcg, "scan", return_value=self.own), \
             mock.patch.object(gxedit.inpaint, "inpaint") as lama:
            out = gxedit._from_textless("sm3-20", self.own.copy(), self.lama, self.kept)
        self.assertFalse(lama.called)
        self.assertTrue((out[18:32, 8:72, :3] == 120).all())
        self.assertTrue((out[~self.lama][:, :3] == 200).all())

    def test_a_retyped_part_is_left_to_lama(self):
        base = self.own.copy()
        base[0:24, :, :3] += 10                               # a retype recoloured the bar above
        with mock.patch.object(tcg, "scan", return_value=self.own), \
             mock.patch.object(gxedit.inpaint, "inpaint", side_effect=lambda img, m: np.where(m[..., None], 7, img)) as lama:
            out = gxedit._from_textless("sm3-20", base, self.lama, self.kept)
        hole = lama.call_args.args[1]
        self.assertTrue(hole[18:28].any() and not hole[30:32].any())   # near the recoloured part only
        self.assertTrue((out[30:32, 8:72, :3] == 120).all())


if __name__ == "__main__":
    unittest.main()
