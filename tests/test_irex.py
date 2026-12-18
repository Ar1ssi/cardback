"""An Illustration Rare made a Pokemon ex (irex.py): which cards can be, the "make_ex" edit (edit.py), what the export
writes for it, and the pieces make() is built from (registration, the star, the strip, the icon-only type change). No
network, scans or fonts: the prints are synthetic. The look itself is checked on real prints by
`python -m tests.test_irex <out_dir>` (TCG Live extract and fonts needed), which renders IRS made ex."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from svrestyle import compose, edit, export, irex, modern

H, W = 1024, 733
# Basic, Stage 1 and Stage 2 Illustration Rares of several sets (sv03.5 and sv06 print a pixel off the others), and the
# Mega Evolution era's (me06-104: TCGdex names no pre-evolution, the print's line is kept)
IRS = ("sv04-199", "sv04-200", "sv04-202", "sv03.5-168", "sv06-172", "sv02-196", "sv08-200", "sv10.5w-089",
       "me06-111", "me06-104", "me01-142", "me02.5-249")


def record(**kw):
    return {"category": "Pokemon", "name": "Groudon", "rarity": "Illustration rare", **kw}


class Carries(unittest.TestCase):
    def test_illustration_rares_of_both_eras(self):
        self.assertTrue(irex.carries("sv04-199", record()))
        self.assertTrue(irex.carries("me04-087", record()))            # Mega Evolution era: its own frame (ERA["me"])
        self.assertFalse(irex.carries("sv04-199", record(name="Sandy Shocks ex")))
        self.assertFalse(irex.carries("sv04-250", record(rarity="Special illustration rare")))
        self.assertFalse(irex.carries("sv04-093", record(rarity="Common")))
        self.assertFalse(irex.carries("sv04-235", record(category="Trainer")))
        self.assertFalse(irex.carries("sv-A1-001", record()))          # TCG Pocket
        self.assertFalse(irex.carries("swsh12-160", record()))         # no frame of its era
        self.assertFalse(irex.carries(None, record()))

    def test_japanese_cards_by_their_sets_era(self):
        from svrestyle import japanese
        with mock.patch.object(japanese, "era", side_effect=lambda cid: {"ja-M6-080": "me", "ja-SV9-101": "sv",
                                                                         "ja-S12a-001": "swsh"}[cid]):
            self.assertEqual(irex.era_of("ja-M6-080"), "me")
            self.assertEqual(irex.era_of("ja-SV9-101"), "sv")
            self.assertIsNone(irex.era_of("ja-S12a-001"))
            self.assertTrue(irex.carries("ja-M6-080", record(name="Kyogre")))
            self.assertFalse(irex.carries("ja-S12a-001", record()))

    def test_era_of_an_id(self):
        self.assertEqual(irex.era_of("sv04-199"), "sv")
        self.assertEqual(irex.era_of("me06-111"), "me")
        self.assertEqual(irex.era_of("me02.5-249"), "me")
        self.assertIsNone(irex.era_of("sv-A1-001"))
        self.assertIsNone(irex.era_of(None))
        self.assertEqual(set(irex.ERA), set(irex.ERAS))
        self.assertEqual(irex.ERA["sv"][4], "")                         # Scarlet & Violet's assets keep their names

    def test_kind_follows_the_stage(self):
        self.assertEqual([irex._kind({"stage": s}) for s in (0, 1, 2, 3, 4)], [0, 1, 2, 2, 2])
        self.assertTrue(irex.makes({"make_ex": True}))
        self.assertFalse(irex.makes({"make_ex": False}))
        self.assertFalse(irex.makes({}))


class MakeExEdit(unittest.TestCase):
    CARD = {"id": "sv04-199", "family": "regular", "type": "Fighting", "prefix": "", "name": "Groudon", "hp": "130",
            "stage": 0, "evolves_from": "", "portrait": "", "abilities": [], "attacks": [], "weakness": None,
            "resistance": None, "retreat": 3, "illustrator": "Nurikabo", "make_ex": False}

    def test_editable_apply_and_changes(self):
        self.assertIs(edit.editable(self.CARD)["make_ex"], False)
        made = edit.apply(self.CARD, {"make_ex": True})
        self.assertIs(made["make_ex"], True)
        self.assertEqual(made["family"], "regular")      # set as the Illustration Rare it is, then made ex
        self.assertEqual(edit.changes(self.CARD, made), ["Made a Pokémon ex"])
        self.assertEqual(edit.changes(made, self.CARD), ["Kept as printed (not ex)"])
        with self.assertRaises(ValueError):
            edit.apply(self.CARD, {"make_ex": "yes"})

    def test_other_cards_leave_it(self):
        card = {k: v for k, v in self.CARD.items() if k != "make_ex"}
        self.assertNotIn("make_ex", edit.apply(card, {"make_ex": True}))
        self.assertNotIn("make_ex", edit.editable(card))

    def test_the_export_plays_it_as_an_ex(self):
        made = dict(self.CARD, make_ex=True)
        self.assertTrue(export.is_ex(made, "modern"))
        self.assertFalse(export.is_ex(self.CARD, "modern"))
        self.assertEqual(export.card_name(made, "modern"), "Groudon ex")
        source = {"id": "sv04-199", "edits": {"make_ex": True}}
        rec = export.tcgdex_record(made, "modern", "customhb", "001", source)
        self.assertEqual((rec["name"], rec["suffix"], rec["rarity"]), ("Groudon ex", "ex", "Double rare"))
        self.assertNotIn("subtypes", rec)


class Registration(unittest.TestCase):
    def frame(self):
        import cv2                                      # a frame of no period: smoothed noise to register on
        grain = np.random.default_rng(3).uniform(0, 255, (H, W)).astype(np.float32)
        return np.repeat(cv2.GaussianBlur(grain, (0, 0), 2.0)[..., None], 3, axis=2) * 4 - 380

    def test_offset_finds_a_shift_and_shifted_undoes_it(self):
        ref = self.frame()
        moved = irex.shifted(ref, 0.8, -0.6)
        dx, dy = irex.offset(ref, moved, irex.REG["ex"])
        self.assertAlmostEqual(dx, 0.8, delta=0.15)
        self.assertAlmostEqual(dy, -0.6, delta=0.15)
        back = irex.shifted(moved, -dx, -dy)
        self.assertLess(float(np.abs(back - ref)[880:980, 60:680].mean()), 3.0)

    def test_tiny_or_wild_shifts_are_none(self):
        ref = self.frame()
        self.assertIs(irex.shifted(ref, 0.05, 0.1), ref)
        noise = np.random.default_rng(0).uniform(0, 255, (H, W, 3)).astype(np.float32)
        self.assertEqual(irex.offset(ref, noise, irex.REG["ex"]), (0.0, 0.0))


class Star(unittest.TestCase):
    def canvas(self, gold=(250, 190, 20), at=(212, 980), r=8):
        img = np.zeros((H, W, 4), np.float32)
        img[..., :3] = (70, 90, 160)
        img[..., 3] = 255
        cover = compose.ts.star(at[0], at[1], r, r * 0.42)
        img[..., :3] = img[..., :3] * (1 - cover[..., None]) + np.array(gold, np.float32) * cover[..., None]
        return img

    def test_finds_the_gold_star_after_the_number(self):
        found = irex.star_off(self.canvas())
        self.assertIsNotNone(found)
        mask, fill, cx = found
        self.assertAlmostEqual(cx, 212, delta=1.5)
        self.assertTrue(mask[980, 212])
        self.assertGreater(fill[0], 200)

    def test_gold_art_is_not_a_star(self):
        img = self.canvas()
        img[962:996, 150:300, :3] = (240, 170, 30)      # the art behind the number all gold-orange
        self.assertIsNone(irex.star_off(img))
        plain = np.zeros((H, W, 4), np.float32)
        self.assertIsNone(irex.star_off(plain))


class Strip(unittest.TestCase):
    def test_the_line_is_filled_from_the_strip(self):
        med = np.zeros((H, W, 3), np.float32)
        a = np.zeros((H, W), np.float32)
        y0, y1 = 96, 118
        shade = np.linspace(150, 210, y1 - y0)[:, None, None]
        med[y0:y1, 130:500] = shade
        a[y0:y1, 130:500] = 1
        med[100:114, 150:260] = 30                     # "Evolves from": dark letters on the strip
        a[100:114, 270:380] = 0.2                      # the name: no agreement
        irex._strip(med, a)
        self.assertTrue((a[y0:y1, 140:490] == 1).all())
        self.assertLess(float(np.abs(med[100:114, 150:380] - shade[4:18]).max()), 1.0)


class Zone(unittest.TestCase):
    def test_the_border_is_the_ex_prints_all_round(self):
        """The boxes the card keeps (name, icon) stop at the border's inner edge: the ex frame's darker silver is laid
        on the whole border (they reached onto it, and the Illustration Rare's lighter border showed through)."""
        zone = irex._zone(0)
        ix0, iy0, ix1, iy1 = irex.INNER
        self.assertTrue(zone[iy0 - 2, 300])                             # over the name, on the top border
        self.assertTrue(zone[iy0 - 4, 680])                             # over the icon
        self.assertTrue(zone[60, ix1 + 2])                              # the right border beside the icon
        self.assertFalse(zone[60, 300])                                 # the name itself: the card's
        self.assertFalse(zone[60, 669])                                 # the icon: the card's


class StripPiece(unittest.TestCase):
    def test_other_stage_frames_take_the_clean_strip(self):
        y0, y1 = irex.STRIP_ROWS
        x0, x1 = irex.NAME_BOX[0], irex.STRIP_X[1]
        piece = np.zeros((H, W, 4), np.float32)
        piece[y0 + 6:y1 - 10, x0:x1, :3] = 200                        # the clean strip: rows laid whole
        piece[y0 + 6:y1 - 10, x0:x1, 3] = 255
        med = np.zeros((H, W, 3), np.float32)
        med[y0 + 6:y1 - 10, x0:x1] = 200
        med[y0 + 10:y0 + 20, x0 + 10:x0 + 120] = 30                    # the median's letters
        a = np.zeros((H, W), np.float32)
        a[y0 + 6:y1 - 10, x0:x1] = 0.3                                 # half laid: the names crossed it
        with mock.patch.object(irex, "_assets", return_value=(piece, None, None)), \
                mock.patch.object(irex, "offset", return_value=(0.0, 0.0)):
            irex._put_strip(med, a)
        self.assertTrue((a[y0 + 6:y1 - 10, x0:x1] == 1).all())
        self.assertEqual(float(med[y0 + 10:y0 + 20, x0 + 10:x0 + 120].min()), 200.0)
        self.assertEqual(float(a[y1 - 5, x0 + 50]), 0.0)                # rows the strip does not run along: as they were


class MakeEra(unittest.TestCase):
    def test_a_card_takes_its_eras_frame(self):
        class Built(Exception):
            pass
        seen = []

        def assets(kind, era="sv"):
            seen.append((kind, era))
            raise Built
        canvas = np.zeros((H, W, 4), np.float32)
        for card_id, era in (("me06-111", "me"), ("sv04-199", "sv")):
            with mock.patch.object(irex, "_assets", side_effect=assets), self.assertRaises(Built):
                irex.make(canvas, {"id": card_id, "stage": 0, "type": "Fighting"})
            self.assertEqual(seen[-1], (0, era))


class TypeChange(unittest.TestCase):
    def test_only_the_icon_changes(self):
        canvas = np.random.default_rng(1).uniform(0, 255, (H, W, 4)).astype(np.float32)
        canvas[..., 3] = 255
        drawn = mock.Mock()
        with mock.patch.object(irex.dual, "white_ring", return_value=True), \
                mock.patch.object(irex.dual, "bare", side_effect=lambda c, radius: c.copy()) as bare, \
                mock.patch.object(irex.compose, "energy", drawn):
            out = irex.retyped(canvas, "Fire")
        self.assertEqual(bare.call_args.kwargs["radius"], irex.dual.RING_OFF)
        self.assertEqual(drawn.call_args.args[0], "Fire")
        x, y = irex.dual.ICON_AT
        far = np.ones((H, W), bool)
        yy, xx = np.mgrid[:H, :W]
        far[np.hypot(xx - x, yy - y) < irex.dual.ICON_R * irex.dual.RING_SHARE + 2] = False
        self.assertTrue(np.array_equal(out[far], canvas[far]))


class ReadCard(unittest.TestCase):
    def test_an_illustration_rare_reads_make_ex_off(self):
        rec = {"category": "Pokemon", "name": "Groudon", "stage": "Basic", "types": ["Fighting"], "hp": 130,
               "rarity": "Illustration rare", "retreat": 3, "attacks": [], "illustrator": "Nurikabo"}
        with mock.patch.object(modern.tcg, "card", return_value=rec), \
                mock.patch.object(modern.bwr, "carries", return_value=False), \
                mock.patch.object(modern.logo30, "carries", return_value=False), \
                mock.patch.object(modern.medallion, "carries", return_value=False):
            card = modern.read_card("sv04-199")
        self.assertIs(card["make_ex"], False)
        self.assertEqual(card["family"], "regular")


class NameBar(unittest.TestCase):
    def test_the_card_keeps_its_name_bar(self):
        """Nothing of the ex frame is laid inside the border above TOP_Y1, and nothing the card alone prints there is
        taken off (its Stage tab, ring, strip and line stay); the border and the bottom are laid as before."""
        frame = np.zeros((H, W, 4), np.float32)
        frame[..., 3] = 255
        own = np.ones((H, W), bool)
        with mock.patch.object(irex, "_assets", return_value=(frame, own, None)):
            a, taken = irex._laid(1, "sv", 0.0, 0.0)
        x0, y0, x1, y1 = irex.NAME_BAR
        self.assertEqual(float(a[y0:y1, x0:x1].max()), 0.0)
        self.assertFalse(taken[y0:y1, x0:x1].any())
        self.assertEqual(float(a[y0 - 2, 300]), 1.0)                  # the top border
        self.assertEqual(float(a[60, x0 - 2]), 1.0)                   # the left border beside the bar
        self.assertEqual(float(a[950, 400]), 1.0)                     # the rule box
        self.assertTrue(taken[950, 400])


class LogoAt(unittest.TestCase):
    def test_a_prints_logo_is_found_on_its_shape(self):
        """The logo is found where it lies in its patch, whatever art is round it."""
        rng = np.random.default_rng(3)
        h, w, s = 20, 30, irex.LOGO_SHIFT
        shape = np.zeros((h, w), np.float32)
        shape[4:16, 5:25] = 1
        logo = rng.uniform(0, 255, (h, w, 3)).astype(np.float32)
        patch = rng.uniform(0, 255, (h + 2 * s, w + 2 * s, 3)).astype(np.float32)
        patch[s + 3:s + 3 + h, s - 5:s - 5 + w][shape > 0.5] = logo[shape > 0.5]
        self.assertEqual(irex._logo_at(patch, logo, shape), (s - 5, s + 3))


class BuildFoil(unittest.TestCase):
    def test_the_ex_frames_plate_is_laid_on_the_cards_own(self):
        """The card's own plate (its foil as an Illustration Rare) under the ex frame's where the frame is laid, the old
        name filled, the new name and HP cut out, the ex logo's plate where the logo is set, the stars as the old one;
        the shader is the card's own."""
        from svrestyle import foil, layers
        own_plate = np.full((H, W), 200, np.float32)
        own_plate[40:80, 150:300] = 0                                 # the old name, cut out
        spec = ("TPCi/Cards3D/HoloFoil/SunPillar", "MAT_Cards3D_SunPillar", None)
        built = {"front": None, "base": (spec, foil.plate_texture(own_plate), {"etch": None}), "reverse": None}
        frame_alpha = np.zeros((H, W, 4), np.float32)
        frame_alpha[900:990, 260:700, 3] = 255                        # the rule box
        frame_alpha[:, :20, 3] = 255                                  # the left border
        logo_sprite = (np.zeros((10, 20, 3), np.float32), np.ones((10, 20), np.float32), 0, 0, (0, 0))

        def make(canvas, card):
            for kind, box in (("name", (45, 75, 160, 280)), ("hp", (40, 80, 540, 620)),
                              ("logo", (50, 60, 300, 320)), ("rarity", (970, 980, 160, 170))):
                y0, y1, x0, x1 = box
                with layers.kind(kind):
                    layers.record(np.ones((y1 - y0, x1 - x0), np.float32), x0, y0)
            return canvas

        name_off = np.zeros((H, W), bool)
        name_off[40:80, 150:300] = True
        star = (np.pad(np.ones((8, 8), bool), ((965, H - 973), (160, W - 168))), None, 164.0)
        canvas = np.full((H, W, 4), 255, np.float32)
        with mock.patch.object(modern, "compose_card", return_value=(canvas, {})), \
                mock.patch.object(foil, "build_modern", return_value=built), \
                mock.patch.object(irex, "make", side_effect=make), \
                mock.patch.object(irex, "_assets", return_value=(frame_alpha, np.zeros((H, W), bool), None)), \
                mock.patch.object(irex, "offset", return_value=(0.0, 0.0)), \
                mock.patch.object(irex, "_plate_assets", return_value=np.full((H, W), 60, np.float32)), \
                mock.patch.object(irex, "ex_logo", return_value=(logo_sprite, 0, 20)), \
                mock.patch.object(irex, "_logo_assets", return_value=(None, np.full((10, 20), 150, np.float32))), \
                mock.patch.object(irex, "star_off", return_value=star), \
                mock.patch.object(irex, "name_off", return_value=name_off):
            out = irex.build_foil("sv04-199", {"id": "sv04-199", "stage": 0, "make_ex": True}, canvas, {})
        self.assertEqual(out["base"][0], spec)
        plate = foil.card_space(out["base"][1]).astype(np.float32)
        self.assertEqual(plate[950, 400], 60)                         # the frame's plate (the rule box)
        self.assertEqual(plate[500, 10], 60)                          # the border
        self.assertEqual(plate[500, 400], 200)                        # the art: the card's own
        self.assertAlmostEqual(float(plate[60, 290]), 200, delta=8)   # the old name's cut-out filled (Telea)
        self.assertEqual(plate[60, 200], 0)                           # the new name and HP cut out
        self.assertEqual(plate[60, 580], 0)
        self.assertEqual(plate[55, 310], 150)                         # the ex logo's plate
        self.assertEqual(plate[975, 165], 200)                        # the stars as the old one (its plate: 200)
        self.assertEqual(out["front"].shape, (1024, 1024, 3))


def render(out_dir):
    """Each of IRS made ex, next to the print, and its holofoil's plate, into out_dir (a look check: name bar, logo,
    weakness row, rule box, stars, the plate)."""
    from PIL import Image

    from svrestyle import foil, tcg
    from svrestyle import typeset as ts
    ts.configure(os.environ["SVRESTYLE_FONTS"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for card_id in IRS:
        card = modern.read_card(card_id)
        made = dict(card, make_ex=True)
        img, _ = modern.compose_card(card_id, made, card)
        built = irex.build_foil(card_id, made, img, card)
        plate = foil.card_space(built["base"][1]) if built and built["base"] else np.zeros((H, W), np.uint8)
        pair = np.concatenate([tcg.scan(card_id), img, np.dstack([plate] * 3 + [np.full((H, W), 255)])], axis=1)
        Image.fromarray(np.clip(pair, 0, 255).astype(np.uint8)).save(out / f"{card_id}-irex.png")
        print(card_id, out / f"{card_id}-irex.png")


if __name__ == "__main__":
    render(sys.argv[1])
