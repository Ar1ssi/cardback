"""Trainers made from scratch (scratch.py): the picture kept, the blank card, its edits, where the picture sits, and the
editor's handling of the id. No network: the picture is written to a temporary cache.
Run: python -m unittest discover tests"""
import base64
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from svrestyle import cache, edit, gui, scratch, trainer, trainerframe


def picture(w=900, h=1400, fmt="PNG", mode="RGB"):
    yy, xx = np.mgrid[:h, :w]
    arr = np.stack([xx * 255 // w, yy * 255 // h, np.full_like(xx, 120)], -1).astype(np.uint8)
    img = Image.fromarray(arr)
    if mode == "RGBA":
        img = img.convert("RGBA")
        img.putalpha(Image.fromarray(np.where(xx < w // 2, 0, 255).astype(np.uint8)))
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


class InCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        patch = mock.patch.object(cache, "CACHE", Path(self.tmp.name))
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)


class Ids(unittest.TestCase):
    def test_a_scratch_id_is_taken_and_is_never_a_tcgdex_one(self):
        self.assertTrue(edit.valid_card_id("scratch-0123456789ab"))
        self.assertTrue(scratch.is_scratch("scratch-0123456789ab"))
        self.assertIsNone(edit.CARD_ID.fullmatch("scratch-0123456789ab"))      # no TCGdex set is 7 letters
        for bad in ("scratch-0123", "scratch-0123456789AB", "scratch-../x", "sv01-001"):
            self.assertFalse(scratch.is_scratch(bad), bad)

    def test_the_editor_sees_a_trainer_without_asking_tcgdex(self):
        with mock.patch.object(gui.tcg, "card", side_effect=AssertionError("asked TCGdex")):
            self.assertEqual(gui.layout_of("scratch-0123456789ab"), "trainer")
            self.assertEqual(gui.canonical("scratch-0123456789ab"), ("scratch-0123456789ab", None))
            self.assertTrue(gui.takes_reverse("scratch-0123456789ab"))


class Upload(InCache):
    def test_the_picture_is_kept_as_png_with_a_new_id_each_time(self):
        a, b = scratch.save_image(picture(fmt="JPEG")), scratch.save_image(picture(fmt="JPEG"))
        self.assertNotEqual(a, b)
        self.assertTrue(scratch.is_scratch(a))
        with Image.open(scratch.image_path(a)) as img:
            self.assertEqual((img.format, img.mode, img.size), ("PNG", "RGB", (900, 1400)))

    def test_a_large_picture_is_cut_down_and_transparency_laid_on_white(self):
        card_id = scratch.save_image(picture(3000, 1500, mode="RGBA"))
        with Image.open(scratch.image_path(card_id)) as img:
            self.assertEqual(img.size, (scratch.MAX_SIDE, scratch.MAX_SIDE // 2))
            self.assertEqual(img.getpixel((10, 10)), (255, 255, 255))

    def test_what_is_not_a_usable_picture_is_refused(self):
        for data, said in ((b"", "no picture"), (b"not an image", "not a picture"),
                           (picture(6, 40), "too small")):
            with self.assertRaisesRegex(ValueError, said):
                scratch.save_image(data)

    def test_the_upload_endpoint_takes_base64_or_a_data_url(self):
        url = "data:image/png;base64," + base64.b64encode(picture()).decode()
        summary = gui.new_scratch({"image": url})
        self.assertEqual((summary["layout"], summary["scratch"], summary["name"]), ("trainer", True, "New Trainer"))
        self.assertEqual(summary["card"]["art_box"], scratch.cover_box((900, 1400)))
        with self.assertRaises(gui.UserError):
            gui.new_scratch({"image": "%%%"})
        with self.assertRaises(gui.UserError):
            gui.new_scratch({})


class Card(InCache):
    def setUp(self):
        super().setUp()
        self.id = scratch.save_image(picture())

    def test_reads_as_a_blank_item_and_through_trainer_read_card(self):
        card = trainer.read_card(self.id)
        self.assertEqual((card["kind"], card["name"], card["effect"], card["era"]), ("Item", "New Trainer", "", "scratch"))
        self.assertFalse(card["ace"] or card["ace_convert"] or card["lost_zone"])

    def test_a_card_whose_picture_is_gone_is_refused(self):
        scratch.image_path(self.id).unlink()
        with self.assertRaisesRegex(SystemExit, "not on this server"):
            scratch.read_card(self.id)
        with self.assertRaises(gui.UserError):
            gui.read(self.id)

    def test_footer_and_picture_place_are_edited_and_checked(self):
        card = scratch.read_card(self.id)
        view = edit.editable(card)
        for key in ("reg_mark", "set_code", "number", "rarity", "art_box", "art_smooth"):
            self.assertIn(key, view)
        out = edit.apply(card, dict(view, name="Field Research", kind="Supporter", reg_mark="i", set_code="cus",
                                    number="001/100", rarity="uncommon", art_box=[-20, 10.5, 300, 900],
                                    art_smooth=False))
        self.assertEqual((out["reg_mark"], out["set_code"], out["number"], out["rarity"], out["art_box"],
                          out["art_smooth"]), ("I", "CUS", "001/100", "uncommon", [-20.0, 10.5, 300.0, 900.0], False))
        for bad in ({"reg_mark": "AB"}, {"set_code": "TOOLONG"}, {"number": "1 / 2"}, {"rarity": "double"},
                    {"art_box": [0, 0, 0, 10]}, {"art_box": [0, 0, 10]}, {"art_box": [0, 0, "10", 10]},
                    {"art_box": [1e9, 0, 10, 10]}, {"art_box": [0, True, 10, 10]}, {"art_smooth": "no"}):
            with self.assertRaises(ValueError, msg=bad):
                edit.apply(card, bad)
        changes = edit.changes(card, out)
        self.assertIn("Set code: none → CUS", changes)
        self.assertIn("Picture moved or resized in the art window", changes)
        self.assertIn("Picture scaled by nearest neighbour", changes)

    def test_it_can_be_made_an_ace_spec_with_its_star_and_back(self):
        card = scratch.read_card(self.id)
        self.assertIs(edit.editable(card)["ace_spec"], False)
        out = edit.apply(card, {"ace_spec": True, "rarity": "uncommon"})
        self.assertEqual((out["ace_convert"], out["rarity"], out["printed_rarity"]), (True, "rare", "uncommon"))
        out = edit.apply(card, {"ace_spec": False, "rarity": "uncommon"})
        self.assertEqual((out["ace_convert"], out["rarity"]), (False, "uncommon"))
        with self.assertRaisesRegex(ValueError, "no ACE SPEC Supporter"):
            edit.apply(card, {"ace_spec": True, "kind": "Supporter"})

    def test_a_printed_trainer_takes_no_scratch_fields(self):
        printed = {k: v for k, v in scratch.read_card(self.id).items() if k not in ("scratch", *edit.SCRATCH_ART)}
        printed.update(set_code="SVI", rarity="uncommon", printed_rarity="uncommon")
        self.assertFalse(set(edit.SCRATCH_ART) & set(edit.editable(printed)))
        self.assertNotIn("set_code", edit.editable(printed))
        out = edit.apply(printed, {"set_code": "XX", "rarity": "rare", "art_box": [0, 0, 5, 5]})
        self.assertEqual((out["set_code"], out["rarity"], out.get("art_box")), ("SVI", "uncommon", None))

    def test_the_picture_covers_the_window_by_default(self):
        x0, y0, x1, y1 = trainerframe.ART
        card = scratch.read_card(self.id)
        left, top, w, h = card["art_box"]
        self.assertAlmostEqual(w, x1 - x0, places=1)            # a tall picture: as wide as the window, centred
        self.assertAlmostEqual(top, -(h - (y1 - y0)) / 2, places=1)
        shown = scratch.art(card)
        self.assertEqual(shown.shape, (1024, 733, 4))
        self.assertTrue((shown[..., 3] == 255).all())
        self.assertFalse((shown[:y0, :, :3] > 0).any())          # nothing outside the window
        self.assertFalse((shown[y0:y1, x0:x1, :3] == 255).all(-1).any())   # no white: the window is covered

    def test_the_box_places_and_stretches_the_picture_white_round_it(self):
        x0, y0, x1, y1 = trainerframe.ART
        card = dict(scratch.read_card(self.id), art_box=[100, 50, 200, 100])
        shown = scratch.art(card)[y0:y1, x0:x1, :3]
        self.assertTrue((shown[10, 10] == 255).all())             # outside the box: white
        self.assertTrue((shown[200, 400] == 255).all())
        inside = shown[50:150, 100:300]
        self.assertFalse((inside == 255).all(-1).any())
        # the test picture's red runs with x, its green with y, over the whole box (stretched to it)
        self.assertLess(inside[50, 2, 0], 10)
        self.assertGreater(inside[50, -3, 0], 245)
        self.assertLess(inside[2, 100, 1], 10)
        self.assertGreater(inside[-3, 100, 1], 245)

    def test_nearest_neighbour_keeps_pixels_sharp(self):
        tiny = Image.fromarray(np.array([[[255, 0, 0], [0, 0, 255]], [[0, 255, 0], [0, 0, 0]]], np.uint8))
        tiny = tiny.resize((16, 16), Image.NEAREST)            # (at least MIN_SIDE)
        buf = io.BytesIO()
        tiny.save(buf, "PNG")
        card = dict(scratch.read_card(scratch.save_image(buf.getvalue())), art_box=[0, 0, 160, 160])
        x0, y0, x1, y1 = trainerframe.ART
        sharp = scratch.art(dict(card, art_smooth=False))[y0:y0 + 160, x0:x0 + 160, :3]
        colours = {tuple(int(v) for v in px) for px in sharp.reshape(-1, 3)}
        self.assertEqual(colours, {(255, 0, 0), (0, 0, 255), (0, 255, 0), (0, 0, 0)})
        self.assertEqual(tuple(sharp[79, 79]), (255, 0, 0))
        self.assertEqual(tuple(sharp[80, 80]), (0, 0, 0))
        smooth = scratch.art(dict(card, art_smooth=True))[y0:y0 + 160, x0:x0 + 160, :3]
        self.assertGreater(len({tuple(int(v) for v in px) for px in smooth.reshape(-1, 3)}), 4)

    def test_changelog_names_it_by_its_typed_name(self):
        edits = dict(edit.editable(scratch.read_card(self.id)), name="Field Research", art_box=[0, 0, 50, 50])
        name, changes = gui._card_changes(self.id, edits)
        self.assertEqual(name, "Field Research")
        self.assertTrue(changes[0].startswith("Made from scratch"))
        self.assertFalse(any(c.startswith("Picture") for c in changes))

    def test_original_view_is_the_picture(self):
        self.assertEqual(gui.original_png(self.id)[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
