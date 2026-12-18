"""Dual type (dual.py): the editor's second type, the split, the icon pair and the plates, the render put together from
one render per type, and the export's types. No network, model, fonts or extract: LaMa and the icons are mocked.
Run: python -m unittest discover tests"""
import unittest
from unittest import mock

import numpy as np

from svrestyle import dual, edit, export, gui, layers

W, H = 733, 1024


def regular(**over):
    c = {"id": "me01-019", "family": "regular", "type": "Fire", "prefix": "", "name": "Vulpix", "hp": "70",
         "stage": 0, "evolves_from": "", "portrait": "", "abilities": [], "retreat": 1,
         "attacks": [{"cost": ["Fire"], "name": "Ember", "damage": "30", "effect": ""}],
         "weakness": {"type": "Water", "value": "×2"}, "resistance": None, "illustrator": "x", "reg_mark": "I",
         "rarity": "common"}
    c.update(over)
    return c


class SecondType(unittest.TestCase):
    def test_the_editor_offers_it_where_the_type_changes(self):
        self.assertEqual(edit.editable(regular())["type2"], "")
        self.assertEqual(edit.editable(regular(type2="Water"))["type2"], "Water")
        tera = regular(family="ex", name="Charizard")              # an ex whose frame is its own: neither field
        self.assertNotIn("type2", edit.editable(tera))
        self.assertNotIn("type", edit.editable(tera))

    def test_set_and_cleared(self):
        out = edit.apply(regular(), {"type2": "Water"})
        self.assertEqual((out["type"], out["type2"]), ("Fire", "Water"))
        self.assertNotIn("type2", edit.apply(out, {"type2": ""}))
        self.assertNotIn("type2", edit.apply(out, {"type2": None}))
        self.assertEqual(edit.apply(regular(), edit.editable(regular()))["type"], "Fire")   # "" round trip: one type
        self.assertNotIn("type2", edit.apply(regular(), edit.editable(regular())))

    def test_checks(self):
        with self.assertRaisesRegex(ValueError, "second type: Fire is the card's type"):
            edit.apply(regular(), {"type2": "Fire"})
        with self.assertRaisesRegex(ValueError, "second type: Water is the card's type"):
            edit.apply(regular(type2="Water"), {"type": "Water"})           # the first made the second
        with self.assertRaisesRegex(ValueError, "unknown energy type"):
            edit.apply(regular(), {"type2": "Sound"})
        with self.assertRaisesRegex(ValueError, "keeps its one type"):
            edit.apply(regular(family="ex", name="Charizard"), {"type2": "Water"})
        self.assertNotIn("type2", edit.apply(regular(family="ex", name="Charizard"), {"type2": ""}))

    def test_change_line(self):
        a = regular()
        self.assertEqual(edit.changes(a, edit.apply(a, {"type2": "Water"})), ["Type: Fire → Fire / Water"])
        self.assertEqual(edit.changes(a, edit.apply(a, {"type": "Grass", "type2": "Darkness"})),
                         ["Type: Fire → Grass / Darkness"])
        b = edit.apply(a, {"type2": "Water"})
        self.assertEqual(edit.changes(a, edit.apply(b, {"type2": ""})), [])

    def test_renders_one_card_per_type(self):
        card = regular(type2="Water")
        self.assertEqual(dual.types(card), ("Fire", "Water"))
        self.assertIsNone(dual.types(regular()))
        first, second = dual.renders(card)
        self.assertEqual((first["type"], second["type"]), ("Fire", "Water"))
        self.assertEqual(first["dual"], ("Fire", "Water"))
        self.assertEqual(second["dual"], ("Fire", "Water"))
        self.assertNotIn("type2", first)
        self.assertEqual(card["type2"], "Water")                     # the card itself is left as it was


class Split(unittest.TestCase):
    def test_line_through_the_first_icon_at_xys_slant(self):
        s = dual.split()
        self.assertEqual(s.shape, (H, W))
        self.assertEqual(s[60, 0], 0.0)
        self.assertEqual(s[60, W - 1], 1.0)
        # at the first icon's height the line runs through its centre; 100 px further down, 48.3 px further left
        row = s[round(dual.PAIR_Y)]
        self.assertAlmostEqual(float(np.argmax(row > 0.5)), dual.FRONT_X, delta=1.0)
        lower = s[round(dual.PAIR_Y) + 100]
        self.assertAlmostEqual(float(np.argmax(lower > 0.5)), dual.FRONT_X - 48.3, delta=1.0)

    def test_name_and_hp_on_the_first_side_second_icon_on_its_own(self):
        s = dual.split()
        self.assertEqual(float(s[40:86, 136:636].max()), 0.0)       # name and HP (figures end at x 635)
        yy, xx = np.mgrid[:H, :W]
        back = np.hypot(xx - dual.BACK_X, yy - dual.PAIR_Y) < dual.PAIR_R
        self.assertEqual(float(s[back].min()), 1.0)

    def test_pair_clear_of_hp_and_inside_the_bar(self):
        self.assertGreaterEqual(dual.FRONT_X - dual.PAIR_R, 635 + 4)
        self.assertLessEqual(dual.BACK_X + dual.PAIR_R, dual.BAR_END - 2)
        self.assertAlmostEqual((dual.BACK_X - dual.FRONT_X) / (2 * dual.PAIR_R), 0.74)   # XY's quarter overlap

    def test_texture_split_is_the_cards_in_tcg_lives_layout(self):
        tex = dual.texture_split((1024, 1024))
        x0 = gui.tcg.BLEED_X
        np.testing.assert_allclose(tex[:, x0:x0 + W], dual.split(), atol=1e-6)
        half = dual.texture_split((512, 512))                       # a texture at half size: the same line
        np.testing.assert_allclose(half, tex.reshape(512, 2, 512, 2).mean(axis=(1, 3)), atol=0.15)

    def test_blend(self):
        a = np.zeros((H, W, 3), np.uint8)
        b = np.full((H, W, 3), 200, np.uint8)
        out = dual.blend(a, b)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual((out[500, 10, 0], out[500, 720, 0]), (0, 200))
        f = dual.blend(a.astype(np.float32), b.astype(np.float32))
        self.assertEqual(f.dtype, np.float32)

    def test_blend_built(self):
        tex = lambda v, *shape: np.full(shape or (1024, 1024), v, np.uint8)
        spec = ("shader", "material", None)
        one = {"front": tex(10, 1024, 1024, 3), "base": (spec, tex(20), {"etch": tex(30, 1024, 1024, 4), "cf": None}),
               "reverse": None}
        two = {"front": tex(110, 1024, 1024, 3), "base": (spec, tex(120), {"etch": tex(130, 1024, 1024, 4), "cf": None}),
               "reverse": None}
        out = dual.blend_built(one, two)
        x = gui.tcg.BLEED_X
        self.assertEqual((out["front"][500, x + 10, 0], out["front"][500, x + 720, 0]), (10, 110))
        self.assertEqual((out["base"][1][500, x + 10], out["base"][1][500, x + 720]), (20, 120))
        self.assertEqual((out["base"][2]["etch"][500, x + 10, 0], out["base"][2]["etch"][500, x + 720, 0]), (30, 130))
        self.assertIsNone(out["base"][2]["cf"])
        self.assertIsNone(out["reverse"])
        self.assertEqual(out["base"][0], spec)
        two_tuple = {"front": one["front"], "base": None, "reverse": (spec, tex(5))}
        self.assertEqual(len(dual.blend_built(two_tuple, two_tuple)["reverse"]), 2)
        self.assertIs(dual.blend_built(None, one), one)


def fake_energy(type_name, cx, cy, r, canvas, kind="cost"):
    """An icon: a disc in a colour of its type's, recorded like put_sprite records."""
    colour = {"Fire": (250, 40, 30), "Water": (30, 120, 250), "Darkness": (20, 20, 20)}[type_name]
    yy, xx = np.mgrid[:H, :W]
    a = np.clip(r + 0.5 - np.hypot(xx - cx, yy - cy), 0, 1)
    canvas[..., :3] = canvas[..., :3] * (1 - a[..., None]) + np.array(colour, np.float32) * a[..., None]
    layers.record(a.astype(np.float32))


class Icons(unittest.TestCase):
    def setUp(self):
        patch = mock.patch("svrestyle.compose.energy", side_effect=fake_energy)
        patch.start()
        self.addCleanup(patch.stop)

    def test_pair_second_behind_first_in_front(self):
        canvas = np.full((H, W, 4), 128, np.float32)
        with layers.recording() as drawn:
            dual.draw_pair(canvas, ("Fire", "Water"))
        y = round(dual.PAIR_Y)
        np.testing.assert_allclose(canvas[y, round(dual.FRONT_X), :3], (250, 40, 30))
        np.testing.assert_allclose(canvas[y, round(dual.BACK_X) + 5, :3], (30, 120, 250))
        # where they overlap, the first
        mid = round((dual.FRONT_X + dual.PAIR_R + dual.BACK_X - dual.PAIR_R) / 2)
        np.testing.assert_allclose(canvas[y, mid, :3], (250, 40, 30))
        self.assertGreater(drawn["type_icon"][y, round(dual.BACK_X)], 0.99)
        np.testing.assert_allclose(drawn["type_icon"] > 0.5, dual.pair_cover() > 0.5)

    def test_full_art_ring(self):
        canvas = np.full((H, W, 4), 60, np.float32)
        dual.draw_pair(canvas, ("Fire", "Water"), ring=True)
        ring_x = round(dual.FRONT_X - dual.PAIR_R - 1.5)              # in the ring left of the first icon
        np.testing.assert_allclose(canvas[round(dual.PAIR_Y), ring_x, :3], (255, 255, 255))
        self.assertTrue(dual.white_ring(self.print_with_ring()))
        self.assertFalse(dual.white_ring(np.full((H, W, 4), 180, np.float32)))

    @staticmethod
    def print_with_ring():
        img = np.full((H, W, 4), 90, np.float32)
        yy, xx = np.mgrid[:H, :W]
        d = np.hypot(xx - dual.ICON_AT[0], yy - dual.ICON_AT[1])
        img[(d > dual.ICON_R) & (d < 30.8)] = 255
        return img

    def test_bare_takes_off_the_disc_on_the_bars_end_only(self):
        canvas = np.full((H, W, 4), 100, np.float32)
        yy, xx = np.mgrid[:H, :W]
        canvas[np.hypot(xx - dual.ICON_AT[0], yy - dual.ICON_AT[1]) < dual.ICON_R, :3] = 0
        seen = {}

        def lama(rgba, mask):
            seen["shape"] = rgba.shape
            out = rgba.copy()
            out[mask, :3] = 100
            return out

        with mock.patch.object(dual.inpaint, "inpaint", side_effect=lama):
            out = dual.bare(canvas)
        x0, y0, x1, y1 = dual.CROP
        self.assertEqual(seen["shape"], (y1 - y0, x1 - x0, 4))
        self.assertEqual(float(np.abs(out - 100).max()), 0.0)


class Plates(unittest.TestCase):
    def plate(self, ring=False):
        """A flat plate (200) with the icon cut out (20), a full-art one's inside lit (120) in a dark ring."""
        img = np.full((H, W), 200, np.float32)
        yy, xx = np.mgrid[:H, :W]
        d = np.hypot(xx - dual.ICON_AT[0], yy - dual.ICON_AT[1])
        if ring:
            img[d < 30.8] = 20
            img[d < dual.ICON_R] = 120
        else:
            img[d < dual.ICON_R] = 20
        return img

    def test_icon_off_pair_cut_as_the_plate_cuts_it(self):
        img = self.plate()
        self.assertFalse(dual._ringed(img, dual.ICON_AT, dual.ICON_R))
        out = dual.pair_plate(img)
        y = round(dual.PAIR_Y)
        for x in (dual.FRONT_X, dual.BACK_X):
            self.assertAlmostEqual(float(out[y, round(x)]), 20, delta=1)
        self.assertAlmostEqual(float(out[y - 24, round(dual.ICON_AT[0])]), 200, delta=2)    # the old disc's top
        self.assertAlmostEqual(float(out[y, round(dual.BACK_X + dual.PAIR_R + 2)]), 200, delta=2)

    def test_a_ringed_plate_rings_each_icon(self):
        img = self.plate(ring=True)
        self.assertTrue(dual._ringed(img, dual.ICON_AT, dual.ICON_R))
        out = dual.pair_plate(img)
        y = round(dual.PAIR_Y)
        self.assertAlmostEqual(float(out[y, round(dual.BACK_X)]), 120, delta=1)
        ring_x = round(dual.BACK_X + dual.PAIR_R + 1.5)                  # the second icon's ring, right of it
        self.assertAlmostEqual(float(out[y, ring_x]), 20, delta=5)
        self.assertAlmostEqual(float(out[y - 30, round(dual.ICON_AT[0])]), 200, delta=3)     # the old ring is off

    def test_etch_rings_scaled_from_the_single_icon(self):
        etch = np.full((1024, 1024, 4), 255, np.uint8)
        x0 = gui.tcg.BLEED_X
        yy, xx = np.mgrid[:1024, :1024]
        d = np.hypot(xx - (dual.ICON_AT[0] + x0), yy - dual.ICON_AT[1])
        etch[..., :3][(d < dual.ICON_R) & ((d // 4) % 2 == 0)] = 0      # rings 4 px apart
        with mock.patch.object(dual.inpaint, "inpaint",
                               side_effect=lambda rgba, mask: np.where(mask[..., None], 255.0, rgba)):
            out = dual.pair_etch(etch)
        self.assertEqual(out.shape, etch.shape)
        self.assertEqual(out.dtype, np.uint8)
        y = round(dual.PAIR_Y)
        self.assertEqual(int(out[y, round(dual.BACK_X) + x0, 0]), 0)    # the middle ring, scaled
        self.assertEqual(int(out[y - 25, round(dual.ICON_AT[0]) + x0, 0]), 255)    # the old icon's top: filled
        # each type's own icon (a Mega Hyper Rare's symbol): the first icon from the first type's etch (here all
        # black), the second from the second's (the rings)
        firsts = np.zeros_like(etch)
        with mock.patch.object(dual.inpaint, "inpaint",
                               side_effect=lambda rgba, mask: np.where(mask[..., None], 255.0, rgba)):
            both = dual.pair_etch(etch, ("Fire", "Water", lambda t: firsts if t == "Fire" else etch))
        self.assertEqual(int(both[y, round(dual.FRONT_X) + x0 - 5, 0]), 0)
        np.testing.assert_array_equal(both[y, round(dual.BACK_X) + x0:round(dual.BACK_X + dual.PAIR_R) + x0 - 1],
                                      out[y, round(dual.BACK_X) + x0:round(dual.BACK_X + dual.PAIR_R) + x0 - 1])


class Render(unittest.TestCase):
    def test_one_render_per_type_put_together(self):
        seen = []

        def compose_card(card_id, attacks=True, card=None):
            seen.append((card["type"], card.get("dual"), "type2" in card))
            colour = {"Fire": 250, "Water": 30}[card["type"]]
            return np.full((H, W, 4), colour, np.float32), {}

        with mock.patch.object(gui.mecompose, "compose_card", side_effect=compose_card):
            img, built = gui.pokemon("swsh1-30", "me", regular(type2="Water"), regular())
        self.assertEqual(seen, [("Fire", ("Fire", "Water"), False), ("Water", ("Fire", "Water"), False)])
        self.assertEqual((img[600, 50, 0], img[600, 700, 0]), (250, 30))
        self.assertIsNone(built)
        with mock.patch.object(gui.mecompose, "compose_card", side_effect=compose_card):
            img, _ = gui.pokemon("swsh1-30", "me", regular(), regular())
        self.assertEqual(seen[2:], [("Fire", None, False)])                # one type: set once, as before
        self.assertEqual(float(img[600, 700, 0]), 250)

    def test_holofoil_put_together_too(self):
        def compose_card(card_id, attacks=True, card=None):
            return np.full((H, W, 4), {"Fire": 250, "Water": 30}[card["type"]], np.float32), {}

        def build(card_id, layout, img, drawn, card):
            v = {"Fire": 200, "Water": 40}[card["type"]]
            return {"front": np.full((1024, 1024, 3), v, np.uint8), "base": None,
                    "reverse": (("FlatSilver", "m", None), np.full((1024, 1024), v, np.uint8))}

        with mock.patch.object(gui.mecompose, "compose_card", side_effect=compose_card), \
                mock.patch.object(gui.foil, "build", side_effect=build):
            _, built = gui.pokemon("swsh1-30", "me", regular(type2="Water"), regular(), holo=True)
        x = gui.tcg.BLEED_X
        self.assertEqual((built["reverse"][1][600, x + 50], built["reverse"][1][600, x + 700]), (200, 40))
        self.assertEqual((built["front"][600, x + 50, 0], built["front"][600, x + 700, 0]), (200, 40))


class Export(unittest.TestCase):
    def test_both_types(self):
        card = regular(type2="Water", name="Volcanion", hp="130")
        rec = export.tcgdex_record(card, "me", "customhb", "001", {"id": "xy11-25"})
        self.assertEqual(rec["types"], ["Fire", "Water"])
        self.assertEqual(export.tcgdex_record(regular(), "me", "customhb", "002", {"id": "x"})["types"], ["Fire"])
        # the simulator's schema guard looks at the second type too (a checkout without Fairy refuses a Fire / Fairy)
        self.assertEqual(export.card_types(regular(type2="Fairy", weakness=None, attacks=[])), {"Fire", "Fairy"})


if __name__ == "__main__":
    unittest.main()
