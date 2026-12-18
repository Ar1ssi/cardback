"""A Pokemon-GX's Stage edited on its print (gxstage.py): what changes, the edits and their checks, the export, the
group gxedit sets it in, the holofoil helpers; with a Pokemon TCG Live extract and the fonts (SVRESTYLE_TCGLIVE,
SVRESTYLE_FONTS) the pieces lifted from the prints and set on real ones (the first run lifts them, about a minute).
Run: python -m unittest discover tests"""
import os
import unittest
import warnings
from unittest import mock

import cv2
import numpy as np

from svrestyle import edit, export, foil, gx, gxedit, gxprint, gxstage, layers, tcg
from svrestyle.imaging import dilate

H, W = 1024, 733


def record(**over):
    base = {"id": "sm2-60", "name": "Tapu Lele GX", "category": "Pokemon", "stage": None, "suffix": "GX",
            "types": ["Psychic"], "hp": 170, "localId": "60", "set": {"id": "sm2"}, "evolveFrom": None,
            "attacks": [{"cost": ["Psychic"], "name": "Tapu Cure GX",
                         "effect": "Heal all damage from 2 of your Benched Pokémon. (You can't use more than 1 GX "
                                   "attack in a game.)"}],
            "weaknesses": [{"type": "Psychic", "value": "×2"}], "retreat": 1, "illustrator": "5ban Graphics"}
    base.update(over)
    return base


def read(fits=True, **over):
    with mock.patch.object(tcg, "card", return_value=record(**over)), \
         mock.patch.object(tcg, "scan", return_value=np.zeros((H, W, 4), np.float32)), \
         mock.patch.object(gxprint, "fits", return_value=fits), \
         mock.patch.object(gx, "_stage_named", return_value="Basic"):
        return gxprint.read_card("sm2-60")


def edited(card, **change):
    """card after the page sends its view back with change made (every field, GX_EDITS too)."""
    return edit.apply(card, {**edit.editable(card), **change})


class Changes(unittest.TestCase):
    def test_what_each_edit_sets_again(self):
        basic = {"stage": 0, "evolves_from": "", "portrait": ""}
        stage1 = {"stage": 1, "evolves_from": "Eevee", "portrait": ""}
        self.assertEqual(gxstage.changes(basic, stage1), {"tab", "pieces", "line", "portrait"})
        self.assertEqual(gxstage.changes(stage1, basic), {"tab", "pieces"})
        self.assertEqual(gxstage.changes(stage1, {**stage1, "stage": 2}), {"tab"})       # its portrait and line kept
        self.assertEqual(gxstage.changes(stage1, {**stage1, "evolves_from": "Pikachu"}), {"line", "portrait"})
        self.assertEqual(gxstage.changes(stage1, {**stage1, "portrait": "sm1-61"}), {"portrait"})
        self.assertEqual(gxstage.changes(stage1, stage1), set())
        self.assertEqual(gxstage.changes(basic, {**basic, "evolves_from": "Eevee"}), set())   # a Basic shows none

    def test_names_compared_as_typed(self):
        a = {"stage": 1, "evolves_from": "Farfetch’d"}
        self.assertEqual(gxstage.changes(a, {"stage": 1, "evolves_from": " farfetch'd "}), set())


class Edits(unittest.TestCase):
    def test_view(self):
        v = edit.editable(read())
        self.assertEqual((v["stage"], v["evolves_from"], v["portrait"]), (0, "", ""))
        self.assertNotIn("stage", edit.editable(read(name="Pikachu & Zekrom GX", suffix="TAG TEAM-GX")))

    def test_made_a_stage_card(self):
        c = read()
        out = edited(c, stage=1, evolves_from="Cosmog", portrait=" sm2-60 ")
        self.assertEqual((out["stage"], out["evolves_from"], out["portrait"]), (1, "Cosmog", "sm2-60"))
        lines = edit.changes(c, out)
        self.assertIn("Stage: Basic → Stage 1", lines)
        self.assertIn("Evolves from: none → Cosmog", lines)
        self.assertEqual(gxedit.changed(c, out), (gxedit.STAGE,))
        back = edited(out, stage=0)
        self.assertEqual(back["stage"], 0)
        self.assertEqual(gxedit.changed(c, edited(c, stage=0, evolves_from="Cosmog")), ())   # nothing shows

    def test_rejections(self):
        c = read()
        for change in (dict(stage=3, evolves_from="Charizard"), dict(stage=4, evolves_from="X"),
                       dict(stage=True, evolves_from="X"), dict(stage="1", evolves_from="X"),
                       dict(stage=1, evolves_from=""), dict(stage=1, evolves_from="X", portrait="not a card")):
            with self.assertRaises(ValueError, msg=change):
                edited(c, **change)
        tag = read(name="Pikachu & Zekrom GX", suffix="TAG TEAM-GX")
        with self.assertRaises(ValueError):
            edit.apply(tag, {**edit.editable(tag), "stage": 1, "evolves_from": "Pichu"})
        self.assertEqual(edit.apply(tag, {**edit.editable(tag), "stage": 0})["stage"], 0)

    def test_old_edits_keep_the_printed_stage(self):
        c = read(evolveFrom="Cosmog")
        self.assertEqual(c["stage"], 1)
        old = {k: v for k, v in edit.editable(c).items() if k not in ("stage", "evolves_from", "portrait")}
        self.assertEqual((edit.apply(c, old)["stage"], edit.apply(c, old)["evolves_from"]), (1, "Cosmog"))
        self.assertEqual(edit.apply(c, {"stage": 0})["stage"], 1)          # without GX_EDITS: the type alone

    def test_export(self):
        c = read()
        rec = export.tcgdex_record(edited(c, stage=1, evolves_from="Cosmog"), "gx", "customabc", "001",
                                   {"id": "sm2-60"})
        self.assertEqual((rec["stage"], rec["evolveFrom"], rec["suffix"]), ("Stage1", "Cosmog", "GX"))
        rec = export.tcgdex_record(edited(read(evolveFrom="Cosmog"), stage=0), "gx", "customabc", "001",
                                   {"id": "sm2-60"})
        self.assertEqual(rec["stage"], "Basic")
        self.assertNotIn("evolveFrom", rec)

    def test_saved_before_the_stage_reads_the_same(self):
        # a GX pushed before its Stage could be edited and the same card opened since: not listed as changed
        c = read(evolveFrom="Cosmog")
        old = {k: v for k, v in edit.editable(c).items() if k not in ("stage", "evolves_from", "portrait")}
        with mock.patch.object(gxprint, "read_card", return_value=c):
            self.assertTrue(export._same_gx("sm2-60", old, edit.editable(c)))
            self.assertFalse(export._same_gx("sm2-60", old, {**edit.editable(c), "stage": 2}))


class Group(unittest.TestCase):
    def test_a_stage_alone_is_set_on_the_print(self):
        c = read()
        card = edited(c, stage=1, evolves_from="Cosmog")
        scan = np.full((H, W, 4), 9, np.float32)
        with mock.patch.object(gxedit, "Printed"), \
             mock.patch.object(gxedit, "cleaned") as cleaned, \
             mock.patch.object(gxedit, "off_card", side_effect=lambda i, o, k, g: (k, g)), \
             mock.patch.object(gxstage, "erase", side_effect=lambda i, canvas, o, k: canvas) as erase, \
             mock.patch.object(gxstage, "draw") as draw:
            out = gxedit.compose_edits("sm2-60", scan, c, card)
        cleaned.assert_not_called()                   # no words to take off
        erase.assert_called_once()
        draw.assert_called_once()
        self.assertTrue(np.array_equal(out, scan))

    def test_a_shiny_print_keeps_its_stage_group(self):
        c = read()
        card = edited(c, stage=1, evolves_from="Cosmog", hp="200")
        with mock.patch.object(tcg, "card", return_value=record()), \
             mock.patch("svrestyle.shinyfill.applies", return_value=True):
            _, groups = gxedit.off_card("sm2-60", c, card, gxedit.changed(c, card))
        self.assertEqual(groups, gxedit.GROUPS + (gxedit.STAGE,))


class Foil(unittest.TestCase):
    def test_plate_takes_the_pieces_and_cuts_the_figure(self):
        img = np.full((H, W), 100, np.float32)
        a = np.zeros((H, W), np.float32)
        a[100:120, 100:200] = 1
        fig = np.zeros((H, W), np.float32)
        fig[105:110, 120:130] = 1
        pattern = np.full((H, W), 250, np.float32)
        out = foil._stage_foil(img, {"gx_stage": a, "figure": fig}, {1: pattern}, {"stage": 1})
        self.assertEqual((out[101, 101], out[107, 125], out[50, 50]), (250, 0, 100))
        self.assertIs(foil._stage_foil(img, {"gx_stage": a}, {}, {"stage": 1}), img)      # a foil not measured
        self.assertIs(foil._stage_foil(img, {}, {1: pattern}, {"stage": 1}), img)

    def test_etch_takes_the_pieces(self):
        etch = np.full((512, 512, 4), 30, np.uint8)
        a = np.zeros((H, W), np.float32)
        a[200:300, 100:300] = 1
        out = foil._stage_etch(etch, {"gx_stage": a}, {0: np.full((H, W), 200, np.float32)}, {"stage": 0})
        x = (foil.tcg.BLEED_X + 200) * 512 // foil.TEX
        self.assertEqual((out[125, x, 0], out[10, 10, 0], out[125, x, 3]), (200, 30, 30))   # alpha untouched


@unittest.skipUnless(os.environ.get("SVRESTYLE_TCGLIVE") and os.environ.get("SVRESTYLE_FONTS"),
                     "needs a Pokemon TCG Live extract and the fonts")
class Prints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from svrestyle import typeset
        typeset.configure(os.environ["SVRESTYLE_FONTS"])

    def test_the_pieces(self):
        part = gxstage.part
        self.assertFalse((part("disc") & ~part("octagon")).any())
        self.assertFalse((part("line") & ~part("strip")).any())
        xs = np.flatnonzero(part("stripes").any(0))
        self.assertGreater(xs.min(), 380)                               # the strip's end, not its words
        one, two = gxstage.pieces(1), gxstage.pieces(2)
        solid = (one[..., 3] > 254) & (two[..., 3] > 254)
        differ = solid & (np.abs(one[..., :3] - two[..., :3]).max(-1) > 25)
        self.assertFalse((differ & ~dilate(part("tab") | part("stripes"), 2)).any())   # tab and stripes alone
        shade = gxstage.shadow() < 1
        self.assertTrue(shade.any())
        self.assertFalse((shade & (part("octagon") | part("strip"))).any())
        self.assertGreater(np.nonzero(shade)[0].mean(), np.nonzero(part("strip"))[0].mean())   # cast below

    def test_basic_made_stage_one(self):
        # Tauros-GX made to evolve from Eevee: the tab, octagon and portrait as Espeon-GX (Stage 1, from Eevee) prints them
        c = gxprint.read_card("sm1-100")
        card = edit.apply(c, {**edit.editable(c), "stage": 1, "evolves_from": "Eevee"})
        scan = tcg.scan("sm1-100")
        with layers.recording() as drawn:
            out = gxstage.draw(scan.copy(), scan, c, card)
        self.assertTrue({"gx_stage", "evolves", "portrait", "figure"} <= set(drawn))
        espeon = tcg.scan("sm1-61")[..., :3]
        tab = cv2.erode(gxstage.part("tab").astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self.assertLess(np.abs(out[..., :3] - espeon)[tab].mean(), 6)
        self.assertLess(np.abs(out[..., :3] - espeon)[gxstage.part("disc")].mean(), 8)    # the same Eevee
        ring = gxstage.part("octagon") & ~gxstage.part("disc")
        self.assertLess(np.abs(out[..., :3] - espeon)[ring].mean(), 8)

    def test_stage_two_keeps_the_portrait(self):
        c = gxprint.read_card("sm1-61")
        card = edit.apply(c, {**edit.editable(c), "stage": 2})
        scan = tcg.scan("sm1-61")
        out = gxstage.draw(scan.copy(), scan, c, card)
        same = gxstage.part("disc") | gxstage.part("line")
        self.assertTrue(np.array_equal(out[same], scan[same]))
        self.assertGreater(np.abs(out - scan)[gxstage.part("stripes")].max(), 50)       # two stripes now

    def test_the_line_ends_as_printed(self):
        from svrestyle.imaging import luminance
        line = gxstage.part("line")

        def extent(ink):
            cols, rows = np.flatnonzero(ink.any(0)), np.flatnonzero(ink.any(1))
            return np.array([cols.min(), cols.max(), rows.min()])
        for card_id in ("sm11-224", "sm4-102", "sm8-205", "sm12-213"):      # none of them fitted
            c = gxprint.read_card(card_id)
            printed = extent((luminance(tcg.scan(card_id)[..., :3]) < 100) & line)
            mine = extent((gxstage.line_cover(c["evolves_from"]) > 0.6) & line)
            self.assertLessEqual(np.abs(printed - mine).max(), 2, card_id)

    def test_made_basic(self):
        c = gxprint.read_card("sm1-61")
        card = edit.apply(c, {**edit.editable(c), "stage": 0})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = gxprint.compose_card("sm1-61", card, c)[0]
        tauros = tcg.scan("sm1-100")[..., :3]
        tab = cv2.erode(gxstage.part("tab").astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self.assertLess(np.abs(out[..., :3] - tauros)[tab].mean(), 6)                 # BASIC
        strip = gxstage.part("strip")
        silver = (out[..., :3].max(-1) - out[..., :3].min(-1) < 12) & (out[..., :3].min(-1) > 180)
        self.assertLess(silver[strip].mean(), 0.2)                                     # the strip is gone

    def test_gold_prints_tint_the_pieces(self):
        self.assertIsNotNone(gxstage.tint(tcg.scan("sm5-172"), 2))
        self.assertIsNone(gxstage.tint(tcg.scan("sm1-61"), 1))

    def test_portrait_sources(self):
        self.assertIsNotNone(gxstage.octagon_of("sm1-61"))
        self.assertIsNone(gxstage.octagon_of("sm1-100"))                  # a Basic: no octagon

    def test_foil_patterns(self):
        disc = gxstage.part("disc")
        tab = cv2.erode(gxstage.part("tab").astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        lava = gxstage.foil_pieces("HoloFoil_SunLava_J", "plate")
        pillar = gxstage.foil_pieces("HoloFoil_SunPillar_Amplify_J", "plate")
        self.assertEqual(set(lava), {0, 1, 2})
        for plate in (lava, pillar):
            self.assertGreater(plate[1][disc].mean(), 150)                # the disc lit round the figure
        self.assertLess(lava[1][tab].mean(), 80)                          # the regular foil leaves the tab dark
        self.assertGreater(pillar[1][tab].mean(), 120)                    # a full art's half lit
        self.assertEqual(gxstage.foil_pieces("HoloFoil_Unknown", "plate"), {})
        self.assertEqual(gxstage.foil_pieces("HoloFoil_SunLava_J", "etch"), {})


if __name__ == "__main__":
    unittest.main()
