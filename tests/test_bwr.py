"""Black White Rares (bwr.py): which cards, the palette read off a print (its keyline, its colour ramp), the icons and
weakness in its style, the composers' style hook (compose.styled), what an edit takes off, the plate's values, and the
hand-offs in modern, inplace, foil and gui. No network, scans, fonts or model: prints and symbols are synthetic. The
last class renders the four prints and needs the Gill Sans faces and a TCG Live extract.
Run: python -m unittest discover tests"""
import os
import unittest
from unittest import mock

import cv2
import numpy as np

from svrestyle import bwr, compose, edit, foil, gui, inplace, layers, modern
from svrestyle.imaging import dilate

H, W = 1024, 733
WHITE, BLACK, RED = (np.array(c, np.float32) for c in ((255, 255, 255), (8, 4, 8), (236, 28, 35)))


def look(ink=WHITE, keyline=BLACK, width=2.0, disc=WHITE, symbol=BLACK, ramp=None):
    if ramp is None:
        ramp = np.repeat(np.arange(256, dtype=np.float32)[:, None], 3, axis=1)
    return bwr.Look(ink, (keyline, width, 1.0), disc, symbol, (669.4, 60.8), ramp)


def bar(angle):
    """A fake symbol: a bar through the icon's centre at angle (degrees), drawn into an image of `shape`."""
    def draw(type_name, shape, cx, cy, r):
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        a = np.deg2rad(angle(type_name))
        along = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a)
        across = -(xx - cx) * np.sin(a) + (yy - cy) * np.cos(a)
        return ((np.abs(across) < r * 0.2) & (np.abs(along) < r * 0.7)).astype(np.float32)
    return draw


TYPE_ANGLE = {t: 15.0 * i for i, t in enumerate(bwr.megaretype.TYPES)}
fake_symbol = bar(lambda t: TYPE_ANGLE[t])


class Carries(unittest.TestCase):
    def setUp(self):
        bwr._rarity.cache_clear()

    def tearDown(self):
        bwr._rarity.cache_clear()

    def test_by_its_tcgdex_rarity(self):
        rarity = {"sv10.5b-172": "Black White Rare", "sv10.5b-034": "Double rare"}
        with mock.patch.object(bwr.tcg, "card", side_effect=lambda cid: {"rarity": rarity[cid]}):
            self.assertTrue(bwr.carries("sv10.5b-172"))
            self.assertFalse(bwr.carries("sv10.5b-034"))

    def test_only_scarlet_and_violet_ids_are_looked_up(self):
        with mock.patch.object(bwr.tcg, "card") as card:
            self.assertFalse(bwr.carries("bw1-114"))
            self.assertFalse(bwr.carries(None))
            card.assert_not_called()

    def test_a_card_that_will_not_load_is_none_until_it_does(self):
        with mock.patch.object(bwr.tcg, "card", side_effect=ValueError("no such card")):
            self.assertFalse(bwr.carries("sv10.5b-172"))
        with mock.patch.object(bwr.tcg, "card", return_value={"rarity": "Black White Rare"}):
            self.assertTrue(bwr.carries("sv10.5b-172"))           # the failure was not kept


class Palette(unittest.TestCase):
    def test_shade_takes_a_colour_to_the_print_colour_at_its_luminance(self):
        ramp = np.zeros((256, 3), np.float32)
        ramp[:, 0] = 236
        ramp[:, 1] = ramp[:, 2] = np.arange(256)
        out = look(ramp=ramp).shade(np.array([[128, 128, 128], [0, 0, 0]], np.float32))
        np.testing.assert_allclose(out[0], [236, 128, 128], atol=0.6)
        np.testing.assert_allclose(out[1], [236, 0, 0], atol=0.6)

    def test_ramp_is_the_print_colour_by_luminance(self):
        rgb = np.zeros((H, W, 3), np.float32)
        rgb[:, :W // 2] = RED                     # luminance ~91
        rgb[:, W // 2:] = WHITE
        ramp = bwr._ramp(rgb)
        np.testing.assert_allclose(ramp[255], WHITE, atol=3)          # smoothed with the levels below it
        np.testing.assert_allclose(ramp[int(round(bwr.luminance(RED[None])[0]))], RED, atol=3)

    def test_keyline_width_and_colour_round_letters(self):
        """Letter cores in white, a pixel of anti-aliasing, a 2 px black keyline, then a grey ground: 2.5 px."""
        cores = np.zeros((H, W), bool)
        for x in range(100, 600, 40):
            cores[600:640, x:x + 6] = True
        d = cv2.distanceTransform((~cores).astype(np.uint8), cv2.DIST_L2, 5)
        rng = np.random.default_rng(0)
        rgb = rng.uniform(90, 200, (H, W, 1)).astype(np.float32).repeat(3, axis=2)
        rgb[(d > 0) & (d <= 1)] = 128
        rgb[(d > 1) & (d <= 3)] = BLACK
        rgb[cores] = WHITE
        colour, width, opacity = bwr._keyline(rgb, cores)
        np.testing.assert_allclose(colour, BLACK, atol=1)
        self.assertAlmostEqual(width, 2.5, delta=0.3)
        self.assertEqual(opacity, 1.0)

    def test_halo_covers_the_keyline_and_its_edge(self):
        self.assertEqual(look(width=2.0).halo, 4)
        self.assertEqual(look(width=1.6).halo, 4)


class Icons(unittest.TestCase):
    def tearDown(self):
        bwr._icon_sprite.cache_clear()

    def test_symbol_lands_on_its_centre_at_its_size(self):
        art = np.zeros((216, 216), np.float32)
        art[98:118, 98:118] = 1.0                  # 20 art px round the middle: 5 card px at the art's own radius
        with mock.patch.object(bwr, "symbol_art", return_value=art):
            cov = bwr.symbol("Fire", (64, 64), 20.0, 30.0, bwr.SYMBOL_ICON[2])
        ys, xs = np.nonzero(cov > 0.5)
        self.assertAlmostEqual(float((cov * np.arange(64)[None]).sum() / cov.sum()), 20.0, delta=0.15)
        self.assertAlmostEqual(float((cov * np.arange(64)[:, None]).sum() / cov.sum()), 30.0, delta=0.15)
        self.assertEqual(xs.max() - xs.min() + 1, 5)

    def test_fairy_takes_its_coin(self):
        with mock.patch.object(bwr.fairy, "symbol", return_value="coin") as coin:
            self.assertEqual(bwr.symbol("Fairy", (10, 10), 5, 5, 4), "coin")
        coin.assert_called_once_with((10, 10), 5, 5, 4, "fairy", solid=False)

    def test_icon_is_a_disc_in_the_ink_its_symbol_knocked_out_ringed_by_the_keyline(self):
        lk = look(disc=WHITE, symbol=RED, keyline=BLACK, width=2.0)
        with mock.patch.object(bwr, "look", return_value=lk), mock.patch.object(bwr, "symbol", fake_symbol):
            (rgb, alpha, cx, cy, origin), r = bwr._icon_sprite("sv10.5b-171", "Lightning", 12.0)
        c = int(cx)
        self.assertEqual(r, 12.0)
        np.testing.assert_allclose(rgb[c, c], RED, atol=1)              # the bar through the middle
        np.testing.assert_allclose(rgb[c - 8, c], WHITE, atol=1)        # the disc beside it (the bar runs along x)
        np.testing.assert_allclose(rgb[c, c + 13], BLACK, atol=1)       # the keyline past the rim
        self.assertEqual(alpha[c, c + 13], 1.0)
        self.assertEqual(alpha[c, c + 15], 0.0)                         # nothing past it
        self.assertEqual(origin, (0, 0))

    def test_style_sizes_and_types(self):
        style = bwr.Style.__new__(bwr.Style)
        style.card_id, style.look = "sv10.5b-172", look()
        with mock.patch.object(bwr, "_icon_sprite", side_effect=lambda cid, t, r: (t, r)):
            self.assertEqual(style.icon("Fire", "name"), ("Fire", bwr.ICON_R))
            self.assertEqual(style.icon("Water"), ("Water", compose.COST_R))
            with self.assertRaises(ValueError):
                style.icon("Shadow")
        np.testing.assert_array_equal(style.ability_ink[0], WHITE)

    def test_figures_are_set_crisp(self):
        out = bwr.Style.figures(np.array([0.0, 0.1, 0.5, 0.85, 1.0], np.float32))
        np.testing.assert_allclose(out, [0, 0, 0.5, 1, 1])


class Badge(unittest.TestCase):
    def test_capsule_is_round_ended_and_its_size(self):
        a, pad = bwr._capsule(100, 30)
        self.assertEqual(a.shape, (30 + 2 * pad, 100 + 2 * pad))
        self.assertAlmostEqual(float(a.sum()), 100 * 30 - (4 - np.pi) * 15 ** 2, delta=15)   # rectangle less corners
        self.assertEqual(float(a[pad + 15, pad + 50]), 1.0)
        self.assertLess(float(a[pad + 1, pad + 1]), 0.05)                                       # a corner: outside

    def test_grown_capsule_reaches_its_keyline(self):
        a, pad = bwr._capsule(100, 30, 2.0)
        self.assertEqual(float(a[pad - 1, pad + 50]), 1.0)                  # 1 px above the pill: keyline
        self.assertLess(float(a[0, pad + 50]), 0.5)                         # 3 px above: past it

    def test_badge_is_the_ink_its_word_knocked_out_ringed_by_the_keyline(self):
        word = np.zeros((30, 100), np.float32)
        word[10:20, 40:60] = 1.0
        ref = np.zeros((40, 110, 3), np.float32)
        ref_alpha = np.zeros((40, 110), np.float32)
        ref_alpha[5:35, 5:105] = 1.0
        lk = look(ink=WHITE, keyline=BLACK, width=2.0, disc=WHITE, symbol=RED)
        bwr._badge.cache_clear()
        with mock.patch.object(bwr, "look", return_value=lk),                 mock.patch.object(bwr.frame, "ability_badge", return_value=((ref, ref_alpha, 5, 5, (48, 546)), (100, 30))),                 mock.patch.object(bwr, "badge_word", return_value=(word, (0, 0))):
            (rgb, a, sx, sy, (ox, oy)), size = bwr._badge("sv10.5b-171")
        bwr._badge.cache_clear()
        p = int(np.ceil(2.0)) + 1
        self.assertEqual((ox, oy), (48 + 5 - p, 546 + 5 - p))              # the pill where the red one was
        np.testing.assert_allclose(rgb[p + 15, p + 50], RED, atol=1)        # the word, knocked out
        np.testing.assert_allclose(rgb[p + 15, p + 20], WHITE, atol=1)      # the pill in the ink
        np.testing.assert_allclose(rgb[p - 1, p + 50], BLACK, atol=1)       # the keyline round it
        self.assertEqual(float(a[p - 1, p + 50]), 1.0)
        self.assertEqual(size, (100, 30))


class Weakness(unittest.TestCase):
    def setUp(self):
        bwr._weakness.cache_clear()

    def tearDown(self):
        bwr._weakness.cache_clear()

    def scan(self, type_name):
        rgb = np.zeros((H, W, 4), np.float32)
        rgb[..., :3] = RED
        rgb[..., 3] = 255
        if type_name:
            cx, cy, r = compose.SV_ROW_ICONS["weakness"][:3]
            yy, xx = np.mgrid[:H, :W]
            disc = np.hypot(xx - cx, yy - cy) <= r
            sym = fake_symbol(type_name, (H, W), cx, cy, r) > 0.5
            rgb[disc, :3] = WHITE
            rgb[sym & disc, :3] = RED
        return rgb

    def test_read_off_the_row_icon(self):
        for type_name in ("Water", "Fighting"):
            bwr._weakness.cache_clear()                           # kept per card: another print here
            with mock.patch.object(bwr.tcg, "scan", return_value=self.scan(type_name)), \
                    mock.patch.object(bwr, "symbol", fake_symbol):
                self.assertEqual(bwr.weakness("sv10.5b-172", "ex"), {"type": type_name, "value": "×2"})

    def test_none_where_the_row_prints_none(self):
        with mock.patch.object(bwr.tcg, "scan", return_value=self.scan(None)), mock.patch.object(bwr, "symbol",
                                                                                               fake_symbol):
            self.assertIsNone(bwr.weakness("sv10.5b-172", "ex"))

    def test_plain_ground_with_grain_is_no_icon(self):
        grain = self.scan(None)
        grain[..., :3] += np.random.default_rng(1).normal(0, 12, (H, W, 1)).astype(np.float32)
        with mock.patch.object(bwr.tcg, "scan", return_value=grain), mock.patch.object(bwr, "symbol", fake_symbol):
            self.assertIsNone(bwr.weakness("sv10.5b-172", "ex"))

    def test_each_call_gets_its_own_dict(self):
        with mock.patch.object(bwr.tcg, "scan", return_value=self.scan("Water")),                 mock.patch.object(bwr, "symbol", fake_symbol):
            first = bwr.weakness("sv10.5b-172", "ex")
            first["type"] = "Fire"
            self.assertEqual(bwr.weakness("sv10.5b-172", "ex")["type"], "Water")


class StyleHook(unittest.TestCase):
    class Fake:
        ability_ink = (WHITE, (BLACK, 2.0, 1.0))

        def icon(self, type_name, kind="cost"):
            return ("fake", type_name, kind)

        def ability_badge(self):
            return "badge"

        @staticmethod
        def figures(cover):
            return cover * 0 + 0.25

    def test_icons_and_figures_come_from_the_style_inside_only(self):
        with mock.patch.object(compose.meframe, "icon", return_value="me"):
            self.assertEqual(compose.icon("Fire"), "me")
            with compose.styled(self.Fake()):
                self.assertEqual(compose.icon("Fire", "name"), ("fake", "Fire", "name"))
                np.testing.assert_allclose(compose.figures_cover(np.ones(3)), 0.25)
                self.assertIsNone(compose.figures_cover(None))
            self.assertEqual(compose.icon("Fire"), "me")
        np.testing.assert_allclose(compose.figures_cover(np.ones(3)), 1.0)


class TakenOff(unittest.TestCase):
    def masks(self):
        out = {}
        for i, group in enumerate(("name", "moves", "row", "icon")):
            m = np.zeros((H, W), bool)
            m[100 * i + 10:100 * i + 60, 50:400] = True
            out[group] = m
        return out

    def test_whole_groups_and_the_row_only_where_it_changes(self):
        found = self.masks()
        row = np.zeros((H, W), bool)
        row[215:225, 60:100] = True                      # one icon of the row changes
        with mock.patch.object(bwr, "glyphs", return_value=found), \
                mock.patch.object(modern, "taken_off", return_value=(np.zeros((H, W), bool), row)):
            np.testing.assert_array_equal(bwr.taken_off("x", {}, ("name",), {}, None), found["name"])
            np.testing.assert_array_equal(bwr.taken_off("x", {}, ("moves", "name"), {}, None),
                                          found["moves"] | found["name"])
            np.testing.assert_array_equal(bwr.taken_off("x", {}, ("row",), {}, None), found["row"] & dilate(row, 1))
            self.assertFalse(bwr.taken_off("x", {}, ("stage",), {}, None).any())


class Holofoil(unittest.TestCase):
    def test_role_runs_from_the_keyline_to_the_ink(self):
        canvas = np.zeros((2, 2, 4), np.float32)
        canvas[0, 0, :3], canvas[0, 1, :3], canvas[1, 0, :3] = WHITE, BLACK, (WHITE + BLACK) / 2
        role = bwr._role(canvas, look())
        np.testing.assert_allclose([role[0, 0], role[0, 1], role[1, 0]], [1, 0, 0.5], atol=0.01)

    def test_plane_takes_holes_from_its_blank_and_sets_what_was_drawn_by_role(self):
        plane = np.full((H, W), 120.0, np.float32)
        blank = np.full((H, W), 255.0, np.float32)           # the foil all over: the "over the foil" values
        holes = np.zeros((H, W), bool)
        holes[100:110, 100:110] = True
        text, icon = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        text[500, 100:102] = 1.0
        icon[600, 100] = 1.0
        role = np.zeros((H, W), np.float32)
        role[500, 100] = role[600, 100] = 1.0                 # ink / disc
        roles = {"word": (180.0, 200.0, 50.0, 60.0), "icon": (250.0, 30.0)}
        out = bwr._edited_plane(plane, blank, holes, {"text": text, "icon": icon}, role, roles)
        self.assertEqual(out[105, 105], 255.0)                # the hole: the blank
        self.assertEqual(out[300, 300], 120.0)                # elsewhere: as printed
        self.assertAlmostEqual(float(out[500, 100]), 200.0)   # a word's ink over the foil
        self.assertAlmostEqual(float(out[500, 101]), 60.0)    # its keyline
        self.assertAlmostEqual(float(out[600, 100]), 250.0)   # an icon's disc

    def test_build_modern_hands_a_black_white_rare_over(self):
        with mock.patch.object(foil.bwr, "carries", return_value=True), \
                mock.patch.object(foil.bwr, "build_foil", return_value="built") as built:
            self.assertEqual(foil.build_modern("sv10.5b-172", {"c": 1}, "canvas", {}, {"o": 1}), "built")
        built.assert_called_once_with("sv10.5b-172", {"c": 1}, "canvas", {}, {"o": 1})


def tcgdex(**over):
    c = {"name": "Zekrom ex", "category": "Pokemon", "stage": "Basic", "types": ["Lightning"], "hp": 230,
         "rarity": "Black White Rare", "attacks": [{"cost": ["Colorless", "Colorless"], "name": "Slash",
                                                    "damage": 50}],
         "weaknesses": None, "retreat": 2, "illustrator": "takuyoa", "regulationMark": "I"}
    c.update(over)
    return c


class Handoffs(unittest.TestCase):
    def test_read_card_lets_the_type_change_and_reads_the_weakness(self):
        with mock.patch.object(modern.tcg, "card", return_value=tcgdex()), \
                mock.patch.object(modern.bwr, "carries", return_value=True), \
                mock.patch.object(modern.bwr, "weakness", return_value={"type": "Fighting", "value": "×2"}), \
                mock.patch.object(modern.megaretype, "supports") as supports, \
                mock.patch.object(modern, "is_tera") as tera:
            card = modern.read_card("sv10.5b-172")
        supports.assert_not_called()
        tera.assert_not_called()
        self.assertTrue(card["retype"])
        self.assertFalse(card["tera"])
        self.assertEqual(card["weakness"], {"type": "Fighting", "value": "×2"})
        self.assertTrue(edit.retypes(card))
        self.assertEqual(edit.editable(card)["type"], "Lightning")

    def test_print_of_keeps_the_print_on_a_type_change(self):
        original = {"family": "ex", "retype": True, "type": "Lightning"}
        scan = np.zeros((H, W, 4), np.float32)
        with mock.patch.object(modern.tcg, "scan", return_value=scan), \
                mock.patch.object(modern.bwr, "carries", return_value=True), \
                mock.patch.object(modern, "_recoloured") as recoloured:
            out, printed_as = modern.print_of("sv10.5b-172", original, dict(original, type="Fire"))
        recoloured.assert_not_called()
        self.assertIs(printed_as, original)
        np.testing.assert_array_equal(out, scan)

    def test_compose_card_hands_a_black_white_rare_over(self):
        with mock.patch.object(modern.bwr, "carries", return_value=True), \
                mock.patch.object(modern.bwr, "compose_card", return_value=("img", {})) as composed:
            self.assertEqual(modern.compose_card("sv10.5b-172", {"c": 1}, {"o": 1}), ("img", {}))
        composed.assert_called_once_with("sv10.5b-172", {"c": 1}, {"o": 1})

    def test_a_dual_type_is_set_once_with_its_pair(self):
        card = {"type": "Fire", "type2": "Water", "family": "regular"}
        img = np.zeros((H, W, 4), np.float32)
        with mock.patch.object(gui.bwr, "carries", return_value=True), \
                mock.patch.object(gui.modern, "compose_card", return_value=(img, {})) as composed:
            out, built = gui.pokemon("sv10.5b-171", "modern", card, dict(card), holo=False)
        composed.assert_called_once()
        self.assertEqual(composed.call_args[0][1]["dual"], ("Fire", "Water"))
        self.assertIsNone(built)

    def test_inplace_fills_from_the_caller(self):
        rgba = np.full((H, W, 4), 255, np.float32)
        hole_seen = []

        def fill(img, hole):
            hole_seen.append(hole)
            out = img.copy()
            out[hole, :3] = 7
            return out

        class Style:
            ability_ink = (WHITE, None)

            def icon(self, type_name, kind="cost"):
                r = compose.COST_R
                half = int(np.ceil(r)) + 1
                yy, xx = np.mgrid[:2 * half + 1, :2 * half + 1]
                a = np.clip(r + 0.5 - np.hypot(xx - half, yy - half), 0, 1).astype(np.float32)
                return (np.zeros((2 * half + 1, 2 * half + 1, 3), np.float32), a, float(half), float(half), (0, 0)), r

        plan = {"icons": [("Lightning", "Fire", 71.0, 707.0)], "symbols": [], "damage": []}
        with compose.styled(Style()), layers.recording():
            out = inplace.apply(rgba, plan, {"family": "ex"}, fill=fill)
        self.assertEqual(len(hole_seen), 1)
        yy, xx = np.nonzero(hole_seen[0])
        self.assertAlmostEqual(float(xx.mean()), 71.0, delta=0.5)
        self.assertAlmostEqual(float(yy.mean()), 707.0, delta=0.5)
        self.assertEqual(out[707, 71, 0], 0.0)                         # the new icon over the hole
        self.assertEqual(out[707 + 20, 71, 0], 7.0)                   # the hole past the icon, filled by the caller


def stripes(period=12, angle=35.0, seed=0):
    """A woven-like ground: diagonal stripes of `period` px at `angle` degrees, grey 40 on 0, a little grain."""
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    a = np.deg2rad(angle)
    phase = (xx * np.sin(a) + yy * np.cos(a)) / period
    img = np.where((phase % 1.0) < 0.35, 40.0, 0.0).astype(np.float32)
    img += np.random.default_rng(seed).normal(0, 1.0, img.shape).astype(np.float32)
    return np.repeat(img[..., None], 3, axis=2)


class ArtEdge(unittest.TestCase):
    def test_no_silhouette_without_the_extract(self):
        bwr.silhouette.cache_clear()
        with mock.patch.object(bwr.tcg, "TCGLIVE", None):
            self.assertIsNone(bwr.silhouette("sv10.5b-172"))
        bwr.silhouette.cache_clear()

    def test_by_side_hides_the_other_side_from_each_fill(self):
        art = np.zeros((H, W), np.float32)
        art[:600] = 1.0                                   # the art above y 600, the ground below
        hole = np.zeros((H, W), bool)
        hole[590:610, 200:400] = True                     # a line of text across the edge
        seen = []

        def fill(img, gap):
            seen.append(gap.copy())
            out = img.copy()
            out[gap] = 0.0
            return out

        img = np.full((H, W, 3), 100.0, np.float32)
        out = bwr._by_side(fill, img, hole, art)
        self.assertEqual(len(seen), 3)                    # the whole card, then each side over the crop
        art_side, ground_side = seen[1], seen[2]
        # the crop's own rows: the art side's fill does not see the ground, nor the ground side's the art
        self.assertTrue(art_side[-1].all())
        self.assertTrue(ground_side[0].all())
        self.assertEqual(out.shape, img.shape)

    def test_edge_look_sets_the_outline_along_the_new_edge(self):
        """Art 100, ground 0, a 2 px outline of 200 just inside the art: under a hole the outline comes back."""
        yy, xx = np.mgrid[:H, :W]
        art = (yy < 600)
        rgb = np.where(art[..., None], 100.0, 0.0).astype(np.float32).repeat(3, axis=2)
        rgb[(yy >= 598) & (yy < 600)] = 200.0
        hole = np.zeros((H, W), bool)
        hole[585:615, 300:340] = True
        filled = rgb.copy()
        filled[hole] = np.where(art[hole][:, None], 100.0, 0.0)           # a fill that knows the sides, not the line
        out = bwr._edge_look(filled, rgb, hole, art.astype(np.float32))
        self.assertGreater(float(out[599, 320, 0]), 170.0)                # the outline set along the edge
        self.assertLess(float(abs(out[590, 320, 0] - 100.0)), 15.0)       # the art inside kept
        self.assertLess(float(out[608, 320, 0]), 15.0)                    # the ground outside kept


class Weave(unittest.TestCase):
    def test_shifts_follow_the_repeat(self):
        ground = stripes()
        known = np.ones((H, W), bool)
        shifts = bwr.weave_shifts(ground.mean(-1), known)
        self.assertTrue(shifts)
        grey = ground.mean(-1)
        for dy, dx in shifts[:5]:                         # each found shift lands the stripes on themselves
            a = grey[600:800, 100:600]
            b = grey[600 + dy:800 + dy, 100 + dx:600 + dx]
            self.assertGreater(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 0.5)

    def test_holes_on_the_ground_take_the_weave_itself(self):
        ground = stripes()
        hole = np.zeros((H, W), bool)
        hole[650:675, 150:500] = True                     # a line of text
        smeared = ground.copy()
        smeared[hole] = 20.0                              # what LaMa would leave: the stripes' mean
        share = np.zeros((H, W), np.float32)              # all ground
        out = bwr._weave(smeared, ground, hole, share, np.zeros((H, W), bool))
        err = np.abs(out[hole] - ground[hole]).mean()
        self.assertLess(float(err), 4.0)                  # the stripes back (the smear is 20 off everywhere)

    def test_a_ground_with_no_repeat_keeps_its_fill(self):
        noise = np.random.default_rng(3).uniform(0, 255, (H, W, 3)).astype(np.float32)
        hole = np.zeros((H, W), bool)
        hole[650:675, 150:500] = True
        filled = noise.copy()
        filled[hole] = 7.0
        out = bwr._weave(filled, noise, hole, np.zeros((H, W), np.float32), np.zeros((H, W), bool))
        np.testing.assert_array_equal(out[hole], filled[hole])


class MadeAhead(unittest.TestCase):
    def test_warm_prepares_each_print_and_skips_one_that_fails(self):
        calls = []

        def prepare(card_id):
            calls.append(card_id)
            if card_id == "b":
                raise ValueError("no scan")

        lock = mock.MagicMock()
        with mock.patch.object(bwr, "prepare", side_effect=prepare), self.assertWarns(UserWarning):
            done = bwr.warm(lock, ("a", "b", "c"))
        self.assertEqual(calls, ["a", "b", "c"])
        self.assertEqual(done, ["a", "c"])
        self.assertEqual(lock.__enter__.call_count, 3)    # one print at a time under the lock

    def test_the_gui_warms_only_with_the_extract(self):
        with mock.patch.object(gui.threading, "Thread") as thread:
            with mock.patch.object(gui.tcg, "TCGLIVE", None):
                gui.warm_ahead()
            thread.assert_not_called()
            with mock.patch.object(gui.tcg, "TCGLIVE", "E:/x"):
                gui.warm_ahead()
            thread.assert_called_once()
            self.assertIs(thread.call_args.kwargs["target"], bwr.warm)


@unittest.skipUnless(os.environ.get("SVRESTYLE_FONTS") and os.environ.get("SVRESTYLE_TCGLIVE"),
                     "needs the Gill Sans faces (SVRESTYLE_FONTS) and a TCG Live extract (SVRESTYLE_TCGLIVE)")
class Prints(unittest.TestCase):
    """The four prints: their palettes and weaknesses read right, and edits made in them."""

    @classmethod
    def setUpClass(cls):
        from svrestyle import typeset
        typeset.configure(os.environ["SVRESTYLE_FONTS"])

    def test_palettes(self):
        want = {"sv10.5b-171": (WHITE, RED, "Water"), "sv10.5w-172": (WHITE, RED, "Water"),
                "sv10.5b-172": (WHITE, BLACK, "Fighting"), "sv10.5w-173": ((95, 96, 99), WHITE, "Water")}
        for card_id, (ink, keyline, weak) in want.items():
            with self.subTest(card_id):
                self.assertTrue(bwr.carries(card_id))
                lk = bwr.look(card_id)
                np.testing.assert_allclose(lk.ink, ink, atol=12)
                np.testing.assert_allclose(lk.keyline[0], keyline, atol=25)
                self.assertTrue(1.2 <= lk.keyline[1] <= 3.0)
                self.assertEqual(modern.read_card(card_id)["weakness"], {"type": weak, "value": "×2"})

    def test_a_type_change_sets_the_new_icon_alone(self):
        card_id = "sv10.5b-172"
        original = modern.read_card(card_id)
        img, report = modern.compose_card(card_id, edit.apply(original, {"type": "Fire"}), original)
        scan = bwr.tcg.scan(card_id)
        changed = np.abs(img[..., :3] - scan[..., :3]).max(-1) > 2
        icon = bwr.glyphs(card_id)["icon"]
        self.assertTrue(changed[icon].any())
        self.assertFalse(changed[~dilate(icon, 1)].any())          # nothing else on the card moves
        self.assertEqual(report["edited"], ["type"])

    def test_costs_change_in_place(self):
        card_id = "sv10.5b-172"
        original = modern.read_card(card_id)
        attacks = [dict(a) for a in original["attacks"]]
        attacks[1]["cost"] = ["Fire", "Fire", "Colorless"]
        card = edit.apply(original, {"attacks": attacks})
        img, _ = modern.compose_card(card_id, card, original)
        scan = bwr.tcg.scan(card_id)
        changed = np.abs(img[..., :3] - scan[..., :3]).max(-1) > 2
        x0, y0, x1, y1 = modern.MOVES_ZONE["ex"]
        self.assertTrue(changed[y0:y1, :130].any())                 # the two Lightning icons
        self.assertFalse(changed[y0:y1, 200:].any())                # the words and damage stay as printed
