"""Scarlet & Violet / Mega Evolution cards edited in place, and energy symbols in effect text: pure logic.
No network, model, fonts or extract. Run: python -m unittest discover tests"""
import os
import unittest
from unittest import mock

import numpy as np

from svrestyle import compose, edit, frame, modern
from svrestyle import typeset as ts
from svrestyle.imaging import dilate

W, H = 733, 1024


def card(**over):
    c = {"id": "sv09-080", "family": "regular", "type": "Fighting", "prefix": "", "name": "Larvitar", "hp": "70",
         "stage": 0, "abilities": [], "retreat": 1,
         "attacks": [{"cost": ["Colorless", "Colorless"], "name": "Crunch", "damage": "20", "effect": "Flip a coin."}],
         "weakness": {"type": "Grass", "value": "×2"}, "resistance": None}
    c.update(over)
    return c


class Groups(unittest.TestCase):
    def test_nothing_changed(self):
        self.assertEqual(modern.changed(card(), card()), ())

    def test_each_group(self):
        self.assertEqual(modern.changed(card(), card(hp="80")), ("name",))
        self.assertEqual(modern.changed(card(), card(retreat=2)), ("row",))
        moved = card(attacks=[{"cost": ["Fighting"], "name": "Crunch", "damage": "20", "effect": "Flip a coin."}])
        self.assertEqual(modern.changed(card(), moved), ("moves",))
        both = card(name="Pupitar", resistance={"type": "Fire", "value": "-30"})
        self.assertEqual(modern.changed(card(), both), ("name", "row"))

    def test_edits_round_trip_unchanged(self):
        c = card()
        self.assertEqual(modern.changed(c, edit.apply(c, edit.editable(c))), ())

    def test_row_edits_touch_only_what_changes(self):
        fire = {"type": "Fire", "value": "×2"}
        # TCGdex leaves the printed weakness out (sv10.5b-046): it is looked for where the edit sets it
        gap, edited = card(weakness=None, retreat=3), card(weakness=fire, retreat=2)
        off, on = modern.row_off(gap, edited), modern.row_on(gap, edited)
        self.assertEqual((off["weakness"], off["resistance"], off["retreat_span"]), (fire, None, (2, 3)))
        self.assertEqual((on["weakness"], on["resistance"], on["retreat_span"]), (fire, None, (2, 2)))
        more = card(retreat=3)
        self.assertEqual(modern.row_off(card(), more)["retreat_span"], (1, 1))      # the printed circle stays
        self.assertEqual(modern.row_on(card(), more)["retreat_span"], (1, 3))
        self.assertIsNone(modern.row_on(card(), more)["weakness"])


class ReadCard(unittest.TestCase):
    def tcgdex(self, **over):
        c = {"category": "Pokemon", "name": "Gengar ex", "stage": "Stage2", "types": ["Darkness"], "hp": 310,
             "abilities": [{"name": "Gnawing Curse", "effect": "Put 2 damage counters on that Pokemon."}],
             "attacks": [], "weaknesses": [{"type": "Fighting", "value": "×2"}], "retreat": 2}
        c.update(over)
        return c

    def test_ex(self):
        with mock.patch.object(modern.tcg, "card", return_value=self.tcgdex()):
            c = modern.read_card("sv05-104")
        self.assertEqual((c["family"], c["name"], c["stage"], c["retreat"]), ("ex", "Gengar", 2, 2))
        self.assertEqual(c["abilities"][0]["effect"], "Put 2 damage counters on that Pokémon.")

    def test_refuses_what_it_cannot_edit(self):
        for over in ({"category": "Trainer"}, {"name": "Mewtwo V", "stage": "Basic"}, {"stage": "VSTAR"},
                     {"types": ["Plasma"]}):
            with self.subTest(over), mock.patch.object(modern.tcg, "card", return_value=self.tcgdex(**over)):
                with self.assertRaises(SystemExit):
                    modern.read_card("sv05-104")

    def test_is_modern(self):
        self.assertTrue(modern.is_modern("sv03.5-065"))
        self.assertTrue(modern.is_modern("me01-054"))
        self.assertFalse(modern.is_modern("swsh6-99"))
        self.assertTrue(modern.is_modern("30th-053"))
        self.assertTrue(modern.is_modern("30th-R"))
        self.assertFalse(modern.is_modern("30th-c-001"))     # a Classic Collection reprint prints its first frame
        self.assertFalse(modern.is_modern(None))


def strokes(y0, y1, x0, x1, step=5):
    """Coverage like a line of glyphs: upright strokes 2 px wide, step px apart."""
    out = np.zeros((H, W), np.float32)
    for x in range(x0, x1 - 1, step):
        out[y0:y1, x:x + 2] = 1
    return out


def outline(y0, y1, x0, x1, t=3):
    out = np.zeros((H, W), np.float32)
    out[y0:y1, x0:x1] = 1
    out[y0 + t:y1 - t, x0 + t:x1 - t] = 0
    return out


class MovesAsPrinted(unittest.TestCase):
    """The composers' layout of the old abilities and attacks moved onto the print, move by move: me02.5-152 prints
    its Ability 53 px above where the composers set it and its attack 23 px above."""
    LAYOUT = {"badge": outline(605, 640, 55, 229), "ability_name": strokes(612, 636, 240, 400),
              "text": np.maximum.reduce([strokes(655, 668, 50, 650), strokes(674, 687, 50, 500),
                                         strokes(736, 760, 160, 380), strokes(780, 793, 50, 450)]),
              "icon": outline(731, 765, 55, 89)}

    def printed(self, shifts):
        """A plain panel with the layout printed in dark ink, the Ability (above row 700) and the attack moved."""
        scan = np.full((H, W, 4), 230, np.float32)
        for kind, cover in self.LAYOUT.items():
            for (a, b), dy in zip(((0, 700), (700, H)), shifts):
                part = np.zeros((H, W), np.float32)
                part[a:b] = cover[a:b]
                ys, xs = np.nonzero(part > 0.5)
                scan[ys + dy, xs, :3] = 30
        return scan

    def moved(self, scan):
        with mock.patch.object(modern, "_drawn", return_value={k: v.copy() for k, v in self.LAYOUT.items()}):
            return modern.moves_as_printed(scan, card(family="ex"))

    @staticmethod
    def rows(cover):
        ys = np.flatnonzero((cover > 0.5).any(axis=1))
        return int(ys.min()), int(ys.max())

    def test_each_move_lands_on_its_print(self):
        out = self.moved(self.printed((-53, -23)))
        self.assertEqual(self.rows(out["badge"]), (552, 586))
        self.assertEqual(self.rows(out["ability_name"]), (559, 582))
        self.assertEqual(self.rows(out["icon"]), (708, 741))
        self.assertTrue(out["text"][602:615].any() and out["text"][757:770].any())     # body lines go with them
        self.assertFalse(out["text"][655:668].any())

    def test_a_print_set_where_the_composers_set_it_stays(self):
        out = self.moved(self.printed((0, 0)))
        for kind, cover in self.LAYOUT.items():
            np.testing.assert_array_equal(out[kind], cover)


class FindingPrint(unittest.TestCase):
    def test_ink_in_finds_text_not_panel(self):
        scan = np.full((H, W, 4), 200, np.float32)
        scan[600:615, 100:300, :3] = 20             # a line of dark text
        ink = modern.ink_in(scan, (36, 512, 697, 868))
        self.assertTrue(ink[607, 200])
        self.assertFalse(ink[700, 200])
        self.assertFalse(ink[607, 20])               # outside the zone

    def test_ink_near_takes_offset_print_whole_but_not_the_rule(self):
        scan = np.full((H, W, 4), 200, np.float32)
        scan[880:900, 350:362, :3] = 20             # a printed glyph, set further left than ours
        scan[870:872, 100:600, :3] = 20             # the bar's rule above it
        cover = np.zeros((H, W), np.float32)
        cover[880:900, 360:372] = 1                  # where the composer sets the glyph
        found = modern.ink_near(scan, cover, reach=4)
        self.assertTrue(found[890, 351])             # beyond the reach, but part of the glyph that reaches
        self.assertFalse(found[871, 120])            # the rule far from the glyph stays

    def test_ink_colour(self):
        scan = np.full((H, W, 4), 60, np.float32)
        where = np.zeros((H, W), bool)
        where[600:604, 100:200] = True
        scan[where, :3] = 250
        self.assertIs(modern.ink_colour(scan, where), compose.WHITE)
        scan[:, :, :3] = 230
        scan[where, :3] = 30
        self.assertFalse(np.array_equal(modern.ink_colour(scan, where), compose.WHITE))

    @staticmethod
    def text_on(panel, ink, outline=None):
        """A panel with two lines of glyph-sized marks, and a few art strokes of the other shade."""
        scan = np.full((H, W, 4), panel, np.float32)
        for base in (620, 660):
            for x in range(80, 600, 20):
                if outline is not None:
                    scan[base - 16:base + 2, x - 2:x + 6, :3] = outline
                scan[base - 14:base, x:x + 4, :3] = ink
        scan[720:724, 60:400, :3] = 255 - panel     # a long streak of art: not glyph-shaped
        return scan

    def test_print_ink_reads_dark_and_light_text(self):
        fill, edge = modern.print_ink(self.text_on(200, 30), modern.MOVES_ZONE["regular"])
        self.assertTrue(np.array_equal(fill, frame.DARK_INK))
        self.assertIsNone(edge)
        fill, edge = modern.print_ink(self.text_on(40, 250), modern.MOVES_ZONE["ex"])
        self.assertIs(fill, compose.WHITE)
        self.assertIsNone(edge)

    def test_print_ink_reads_a_keyline(self):
        fill, edge = modern.print_ink(self.text_on(120, 30, outline=250), modern.MOVES_ZONE["ex"])
        self.assertTrue(np.array_equal(fill, frame.DARK_INK))
        self.assertIs(edge[0], compose.WHITE)
        self.assertAlmostEqual(edge[1], 2.0, delta=0.3)             # the outline's own width: 2 px

    @staticmethod
    def future_panel():
        """A Future print's text panel (sv05-061 Iron Hands): yellow, rows of lit dots on black over its right part,
        and two lines of dark text outlined in white."""
        scan = np.full((H, W, 4), 255, np.float32)
        scan[..., :3] = (240, 200, 60)
        scan[520:870, 420:700, :3] = 15
        for y in range(526, 866, 11):
            for x in range(424, 696, 11):
                scan[y:y + 7, x:x + 7, :3] = (200, 205, 230)
        for base in (620, 660):
            for x in range(80, 380, 20):
                scan[base - 17:base + 3, x - 3:x + 7, :3] = 255
                scan[base - 14:base, x:x + 4, :3] = 30
        return scan

    def test_print_ink_reads_outlined_text_on_a_textured_panel(self):
        """Read where the old text is printed: across the zone, the dots' rows read as lines of light glyphs."""
        scan = self.future_panel()
        where = np.zeros((H, W), bool)
        where[598:668, 70:400] = True
        fill, edge = modern.print_ink(scan, modern.MOVES_ZONE["regular"], where)
        self.assertTrue(np.array_equal(fill, frame.DARK_INK))
        self.assertIs(edge[0], compose.WHITE)
        self.assertAlmostEqual(edge[1], 3.0, delta=0.5)

    def test_a_white_outline_on_a_light_panel_is_an_outline(self):
        scan = self.text_on(200, 30, outline=255)
        # sv05-061's pale yellow: white stands out from it by colour, but is barely lighter (34 levels)
        scan[(scan[..., :3] == 200).all(axis=-1), :3] = (250, 228, 110)
        fill, edge = modern.print_ink(scan, modern.MOVES_ZONE["regular"])
        self.assertTrue(np.array_equal(fill, frame.DARK_INK))
        self.assertIs(edge[0], compose.WHITE)

    def test_a_textured_panel_loses_only_the_old_text(self):
        """Ancient and Future panels: what stands out away from the old block is the panel's texture, kept, not
        taken off for LaMa to draw again; a printed line running a word past the composers' is taken to its end."""
        scan = self.future_panel()
        layout = {"text": np.zeros((H, W), np.float32)}
        layout["text"][603:620, 80:300] = 1          # the composers end the first line 70 px short of the print
        layout["text"][643:660, 80:380] = 1
        with mock.patch.object(modern, "moves_as_printed", return_value=layout):
            off = modern.moves_off(scan, card())
        self.assertTrue(off[610, 82] and off[610, 362])         # the old text, to the end of its printed line
        self.assertFalse(off[700, 500] or off[800, 600])        # the dots
        plain = np.full((H, W, 4), 200, np.float32)
        plain[603:620, 80:380:20, :3] = 30
        with mock.patch.object(modern, "moves_as_printed", return_value=layout):
            self.assertTrue(np.array_equal(modern.moves_off(plain, card()), modern.moves_ink(plain, "regular")))

    def test_print_ink_keeps_an_ink_it_does_not_know(self):
        fill, _ = modern.print_ink(self.text_on(220, (150, 20, 20)), modern.MOVES_ZONE["regular"])
        self.assertTrue(np.allclose(fill, (150, 20, 20), atol=12))

    def test_print_ink_finds_nothing_on_a_plain_panel(self):
        self.assertIsNone(modern.print_ink(np.full((H, W, 4), 200, np.float32), modern.MOVES_ZONE["regular"]))

    def test_fill_band_blends_along_rows(self):
        img = np.zeros((H, W, 4), np.float32)
        img[880:900, :300, :3] = 100
        img[880:900, 300:, :3] = 200
        where = np.zeros((H, W), bool)
        where[885:895, 280:320] = True
        img[where, :3] = 0                           # an icon
        out = modern.fill_band(img, where)
        self.assertTrue(100 <= out[890, 285, 0] < out[890, 315, 0] <= 200)
        self.assertEqual(out[870, 285, 0], 0)        # rows outside the gap untouched

    def test_fill_band_keeps_the_grain_and_the_rules(self):
        img = np.zeros((H, W, 4), np.float32)
        img[870:920, :, :3] = 150 + np.random.default_rng(1).normal(0, 12, (50, W, 1))   # the band's grain
        img[876:879, :, :3] = 220                    # a bar's rule
        where = np.zeros((H, W), bool)
        where[874:900, 300:330] = True               # an icon taken off, into the rule
        img[where, :3] = 0
        out = modern.fill_band(img, where)
        gap = out[882:898, 300:330, 0]
        self.assertGreater(float(gap.std()), 6)      # grain, not a flat blend
        self.assertLess(abs(float(gap.mean()) - 150), 8)
        self.assertTrue(np.all(np.abs(out[876:879, 300:330, 0] - 220) < 1))

    def test_fill_strip_rebuilds_the_strip_shading_not_the_ring(self):
        img = np.zeros((H, W, 4), np.float32)
        img[:95, :, :3] = (230, 120, 40)                             # the name bar
        img[116:, :, :3] = (40, 60, 160)                             # the art
        rows = np.linspace(255, 120, 21)[:, None, None]              # the strip's bands: light top, darker bottom
        cols = np.linspace(0, -12, W)[None, :, None]                  # a little darker along it
        img[95:116, :, :3] = rows + cols + np.random.default_rng(2).normal(0, 2, (21, W, 1))
        img[95:116, 128:136, :3] = 90                                # the ring's rim, left of the line
        where = np.zeros((H, W), bool)
        where[99:113, 140:300] = True                                # the old line
        img[where, :3] = 20
        strip = np.zeros((H, W), bool)
        strip[95:116, 128:520] = True
        with mock.patch.object(modern.stage, "strip_shape", return_value=strip):
            out = modern.fill_strip(img, where)
        want = np.broadcast_to(rows + cols, (21, W, 3))[4:18, 140:300]
        got = out[99:113, 140:300, :3]
        self.assertLess(float(np.abs(got - want).mean()), 4)
        self.assertLess(float(np.abs(got[:, :10] - want[:, :10]).mean()), 6)   # not the ring's grey at its left end
        self.assertTrue(np.array_equal(out[116:], img[116:]))        # the art below untouched

    @staticmethod
    def _ex_strip(edge_at=407.0):
        """An ex card's strip: each row flat (light top, darker bottom) to a slanted end (x falls 1.5 a row going
        down), darker past it, a lighter bevel just inside it; the old line's letters (dark strokes, a light keyline
        round them) from x 143 to 376."""
        img = np.zeros((H, W, 4), np.float32)
        img[:95, :, :3] = (230, 120, 40)                             # the name bar
        img[116:, :, :3] = (40, 60, 160)                             # the art
        body = np.linspace(255, 110, 21)
        end = body * 0.65
        xs = np.arange(W)
        for i, y in enumerate(range(95, 116)):
            edge = edge_at - 1.5 * (y - 104)
            img[y, :, :3] = np.where(xs < edge, body[i], end[i])[:, None]
            img[y, (xs >= edge - 3) & (xs < edge), :3] = min(255, body[i] + 8)   # the bevel
        img[95:116, 128:136, :3] = 90                                # the ring's rim
        letters = np.zeros((H, W), bool)
        for x in range(145, 374, 7):
            letters[99:112, x:x + 2] = True
        img[dilate(letters, 1) & ~letters, :3] = 250                 # their light keyline
        img[letters, :3] = 15
        where = dilate(letters, 4)
        return img, where, body, end

    def test_fill_strip_reads_the_body_not_the_slanted_end(self):
        img, where, body, _ = self._ex_strip()
        strip = np.zeros((H, W), bool)
        strip[95:116, 128:520] = True
        with mock.patch.object(modern.stage, "strip_shape", return_value=strip):
            out = modern.fill_strip(img, where)
        got = out[95:116, 150:370, 0]
        self.assertLess(float(np.abs(got - body[:, None]).max()), 3)        # each row the body's own shade

    def test_line_on_the_slanted_end_follows_it(self):
        img, where, body, end = self._ex_strip(edge_at=398.0)       # the old line runs onto the end's lower rows
        for y in range(95, 116):                                     # its letters reach x 400 there
            edge = 398.0 - 1.5 * (y - 104)
            if edge < 403:
                where[y, 370:401] = True
        strip = np.zeros((H, W), bool)
        strip[95:116, 128:520] = True
        with mock.patch.object(modern.stage, "strip_shape", return_value=strip):
            past, slant = modern.strip_past(img, where)
            self.assertIsNotNone(slant)
            self.assertAlmostEqual(slant[0], -1.5, delta=0.2)
            out = modern.fill_slant(modern.fill_strip(img, where & ~past), past, slant)
        y = 112                                                      # under the line: the edge at x 386
        self.assertLess(abs(float(out[y, 380, 0]) - body[y - 95]), 4)
        self.assertLess(abs(float(out[y, 395, 0]) - end[y - 95]), 4)

    def test_blot_on_plain_panel_is_patched_from_the_panel(self):
        art = np.full((H, W, 4), 200, np.float32)
        mask = np.zeros((H, W), bool)
        mask[580:660, 100:400] = True                # the taken-off area
        art[610:626, 240:256, :3] = 60               # a blot LaMa made up there
        blots = modern.ghosts(art, mask)
        self.assertTrue(blots[618, 248])
        self.assertFalse(blots[590, 120])
        out = modern.patch_blots(art, blots, mask)
        self.assertAlmostEqual(float(out[618, 248, 0]), 200, delta=2)

    def test_specks_are_left_as_grain(self):
        art = np.full((H, W, 4), 200, np.float32)
        mask = np.zeros((H, W), bool)
        mask[580:660, 100:400] = True
        art[618:621, 248:251, :3] = 60               # 9 px: under GHOST_MIN
        self.assertFalse(modern.ghosts(art, mask).any())

    def test_only_plain_panels_are_read_for_blots(self):
        def rarity(r):
            return mock.patch.object(modern.tcg, "card", return_value={"rarity": r})
        with rarity("Uncommon"):
            self.assertTrue(modern.plain_panel("sv04-128", card()))
            self.assertFalse(modern.plain_panel("sv08-076", card(family="ex")))
        with rarity("Special illustration rare"):
            self.assertFalse(modern.plain_panel("sv03.5-199", card()))


class TrainersPokemonName(unittest.TestCase):
    """A Trainer's Pokemon sets its Trainer's name as a regional form its prefix: smaller, narrower on a regular card;
    set whole, it lay off the print's letters and its ink read as the bar, outlined (sv10-145, sv10-104)."""
    def test_the_trainers_name_is_the_smaller_part(self):
        parts = lambda name, prefix="": compose.name_parts({"prefix": prefix, "name": name})
        self.assertEqual(parts("Steven’s Metagross"), ("Steven’s", "Metagross"))
        self.assertEqual(parts("Team Rocket's Crobat"), ("Team Rocket's", "Crobat"))
        self.assertEqual(parts("N’s Zekrom"), ("N’s", "Zekrom"))
        self.assertEqual(parts("Wooper", "Paldean"), ("Paldean", "Wooper"))
        for whole in ("Farfetch’d", "Mr. Mime", "Steven’s", "Metagross"):
            self.assertEqual(parts(whole), ("", whole))

    def _set(self, name, ex):
        items = []
        width = lambda text, face, size, xscale=1.0, tracking=0.0: len(text) * size * xscale * 0.5
        sprite = (np.zeros((2, 2, 3), np.float32), np.ones((2, 2), np.float32), 0, 0, (0, 0))
        with mock.patch.object(compose.ts, "text_width", side_effect=width), \
                mock.patch.object(compose.ts, "coverage", side_effect=lambda its: items.extend(its) or
                                  np.zeros((H, W), np.float32)), \
                mock.patch.object(compose.ts, "stamp"), mock.patch.object(compose, "put_sprite"), \
                mock.patch.object(compose, "hp_coverage", return_value=np.zeros((H, W), np.float32)):
            compose.name_bar_text(np.zeros((H, W, 4), np.float32), {"prefix": "", "name": name, "hp": "100"},
                                  frame.profile("Metal"), ex=ex, logo=(sprite, 0, 60))
        return items

    def test_regular_cards_set_it_narrower(self):
        for ex, narrow in ((True, 1.0), (False, compose.REGULAR_PREFIX_XSCALE)):
            small, big = self._set("Steven’s Metang", ex)
            self.assertEqual((small["text"], big["text"]), ("Steven’s", "Metang"))
            self.assertAlmostEqual(small["size"], big["size"] * compose.PREFIX_RATIO)
            self.assertAlmostEqual(small["xscale"], big["xscale"] * narrow)
            gap = big["x"] - small["x"] - len("Steven’s") * small["size"] * small["xscale"] * 0.5
            self.assertAlmostEqual(gap, compose.PREFIX_GAP[ex])


class EnergyInText(unittest.TestCase):
    def test_codes_become_marks(self):
        text, types = ts.energy_text("Move a Basic {G} Energy. Discard {R}{R}. Keep {Y}. Not {Z}.")
        self.assertEqual(types, ["Grass", "Fire", "Fire", "Fairy"])
        self.assertEqual(text.count(ts.ENERGY_MARK), 4)
        self.assertIn("{Z}", text)                    # no such type: left as written

    def test_marks_take_room_and_report_where(self):
        text, _ = ts.energy_text("a {G} b")
        ts.font.cache_clear()
        with mock.patch.object(ts, "font") as font:
            font.return_value.getlength = lambda s: len(s) * 10 * ts.SS
            marks = []
            items = ts.line_items([(text, ts.MEDIUM)], 0.0, 20.0, 100, 500, marks)
        self.assertEqual([i["text"] for i in items], ["a ", " b"])
        advance = ts.ENERGY_ADVANCE * 20.0
        self.assertAlmostEqual(marks[0], 100 + 20 + advance / 2)
        self.assertAlmostEqual(items[1]["x"], 100 + 20 + advance)


class ExInText(unittest.TestCase):
    """"ex" in effect text is the print's bold italic ex mark (Delta Reign's Wimpod me06-010, Norman sv04-168)."""

    def test_the_word_ex_becomes_a_mark_in_order_with_energy(self):
        text, types = ts.energy_text("If any Pokémon ex has {G} Energy, Beedrill ex's attack (Pokémon ex, Pokémon V)")
        self.assertEqual(types, ["ex", "Grass", "ex", "ex"])
        self.assertEqual(text.count(ts.EX_MARK), 3)
        self.assertEqual(ts.marks_in(text), 4)
        self.assertIn(ts.EX_MARK + "'s attack", text)
        self.assertIn("(Pokémon " + ts.EX_MARK + ",", text)

    def test_other_ex_is_left_alone(self):
        for text in ("next", "an Expert", "exactly", "Ex Machina"):
            self.assertEqual(ts.energy_text(text), (text, []), text)
        for text in ("Pokémon-EX", "Pokémon EX", "TAG TEAM"):        # phrases (PhrasesInText), not the ex mark
            marked, types = ts.energy_text(text)
            self.assertEqual((types, ts.EX_MARK in marked, ts.unmarked(marked)), ([], False, text), text)

    def test_the_mark_takes_its_own_room(self):
        text, _ = ts.energy_text("a ex {G} b")
        with mock.patch.object(ts, "font") as font:
            font.return_value.getlength = lambda s: len(s) * 10 * ts.SS
            marks = []
            items = ts.line_items([(text, ts.MEDIUM)], 0.0, 20.0, 100, 500, marks)
            self.assertAlmostEqual(ts.length(text, ts.MEDIUM, 20.0),
                                   10 * 5 + (ts.EX_ADVANCE + ts.ENERGY_ADVANCE) * 20.0)
        ex, energy = ts.EX_ADVANCE * 20.0, ts.ENERGY_ADVANCE * 20.0
        self.assertEqual([i["text"] for i in items], ["a ", " ", " b"])
        self.assertAlmostEqual(marks[0], 100 + 20 + ex / 2)
        self.assertAlmostEqual(marks[1], 100 + 20 + ex + 10 + energy / 2)
        self.assertEqual(ts.split_marks(text), [("", "a "), (ts.EX_MARK, " "), (ts.ENERGY_MARK, " b")])

    def test_drawn_as_the_lifted_mark_else_heavy_italic(self):
        cov = np.zeros((H, W), np.float32)
        cov[600:620, 300:340] = 0.9
        with mock.patch.object(compose.lifted, "symbol", return_value=cov) as lifted:
            out = compose.energy_symbol(ts.EX, 320, 620, compose.BODY_SIZE)
        lifted.assert_called_once_with(ts.EX, 320, 620, 1.0)
        self.assertEqual(float(out.max()), 1.0)                     # solid inside, as printed
        with mock.patch.object(compose.lifted, "symbol", return_value=None), \
                mock.patch.object(compose.ts, "coverage", return_value=cov) as coverage:
            compose.energy_symbol(ts.EX, 320, 620, compose.BODY_SIZE)
        item = coverage.call_args[0][0][0]
        self.assertEqual((item["text"], item["face"], item["anchor"]), ("ex", ts.HEAVY_ITALIC, "c"))


class PhrasesInText(unittest.TestCase):
    """"Pokémon V", "VSTAR Power", "an ACE SPEC card", "TAG TEAM" ... print in heavy italic capitals (Spiritomb
    sv02-089, Genesect sv06.5-040, Meloetta sm11-123); Sun & Moon's own text sets GX and EX in its italic (sm8-169)."""

    def test_phrases_become_marks_symbols_keep_their_order(self):
        text, types = ts.energy_text("Pokémon ex, Pokémon V, {G} an ACE SPEC card, 1 VSTAR Power, Pokémon-GX, "
                                     "Pokémon VMAX, V-UNION, TAG TEAM, Pokémon-EX. Zacian V's")
        self.assertEqual(types, ["ex", "Grass"])                    # phrases are text, not symbols
        self.assertEqual(ts.marks_in(text), 2)
        marked = [ts.phrase_of(c) for c in text if ts.phrase_of(c)]
        self.assertEqual([p for p, _ in marked], ["V", "ACE SPEC", "VSTAR", "GX", "VMAX", "V-UNION", "TAG TEAM",
                                                  "EX", "V"])
        self.assertTrue(all(face == ts.HEAVY_ITALIC for _, face in marked))
        self.assertIn(ts.PHRASE_MARKS["V", ts.HEAVY_ITALIC] + "'s", text)
        self.assertIn("Pokémon-" + ts.PHRASE_MARKS["GX", ts.HEAVY_ITALIC], text)

    def test_words_holding_the_letters_are_left_alone(self):
        for text in ("Vitamin", "V2", "IV", "a V-ball", "LV.X", "EXP", "GXs", "Gx", "ace spec", "Tag Team",
                     "Pokémon v"):
            self.assertEqual(ts.energy_text(text), (text, []), text)

    def test_sun_and_moon_style_sets_gx_and_ex_in_italic(self):
        text, _ = ts.energy_text("Pokémon-GX and Pokémon-EX, TAG TEAM", ts.PHRASES_SM)
        self.assertEqual([ts.phrase_of(c) for c in text if ts.phrase_of(c)],
                         [("GX", ts.MEDIUM_ITALIC), ("EX", ts.MEDIUM_ITALIC), ("TAG TEAM", ts.HEAVY_ITALIC)])

    def test_a_phrase_is_set_in_its_face_letter_spaced_and_measured(self):
        text, _ = ts.energy_text("a ACE SPEC b")
        with mock.patch.object(ts, "font") as font:
            font.return_value.getlength = lambda s: len(s) * 10 * ts.SS
            marks = []
            items = ts.line_items([(text, ts.MEDIUM)], 1.0, 20.0, 100, 500, marks)
            self.assertAlmostEqual(ts.length(text, ts.MEDIUM, 20.0), 10 * len("a ACE SPEC b"))
        self.assertEqual(marks, [])
        self.assertEqual([(i["text"], i["face"]) for i in items],
                         [("a ", ts.MEDIUM), ("ACE SPEC", ts.HEAVY_ITALIC), (" b", ts.MEDIUM)])
        self.assertAlmostEqual(items[1]["x"], 100 + 20 + 2 * 1.0)
        self.assertAlmostEqual(items[2]["x"], items[1]["x"] + 80 + 8 * 1.0)
        self.assertEqual(ts.letters(text), len("a ACE SPEC b"))
        self.assertEqual(ts.unmarked(text), "a ACE SPEC b")

    def test_a_line_never_breaks_inside_a_phrase(self):
        text, _ = ts.energy_text("aaaa ACE SPEC")
        with mock.patch.object(ts, "font") as font:
            font.return_value.getlength = lambda s: len(s) * 10 * ts.SS
            lines = ts.compose_paragraph(text, 20.0, 100.0, 0.0, -1.0)
        self.assertEqual([ts.unmarked("".join(t for t, _ in runs)).strip() for runs, _ in lines], ["aaaa", "ACE SPEC"])

    def test_prism_star_is_a_symbol_drawn_as_its_icon(self):
        text, types = ts.energy_text("except ◇ (Prism Star) Pokémon")
        self.assertEqual((types, text.count(ts.PRISM_MARK)), (["prism"], 1))
        with mock.patch.object(ts, "font") as font:
            font.return_value.getlength = lambda s: len(s) * 10 * ts.SS
            marks = []
            ts.line_items([(text, ts.MEDIUM)], 0.0, 20.0, 100, 500, marks)
        self.assertAlmostEqual(marks[0], 100 + 70 + ts.PRISM_ADVANCE * 20.0 / 2)
        cov = compose.energy_symbol(ts.PRISM, 320, 620, 26.3)
        ys, xs = np.nonzero(cov > 0.5)
        self.assertAlmostEqual(xs.max() - xs.min() + 1, 18.5, delta=1.5)          # as Sun & Moon print it
        self.assertAlmostEqual(ys.max() - ys.min() + 1, 26.5, delta=1.5)
        self.assertAlmostEqual(620 - ys.min(), 21.5, delta=1.5)
        self.assertGreater(cov[ys.min() + 13, 320], 0.5)            # the star inside the outline
        self.assertLess(cov[ys.min() + 6, 320], 0.5)


class Justification(unittest.TestCase):
    """A justified line is spread and squeezed as the prints do it (typeset.spread): a tight line gives up its word
    spaces first, a loose one spreads its letters and its word spaces, the letters no further than LETTER_MAX."""

    def setUp(self):
        patcher = mock.patch.object(ts, "font")
        patcher.start().return_value.getlength = lambda s: len(s) * 10 * ts.SS      # 10 px a character
        self.addCleanup(patcher.stop)

    RUNS = [("aaaa bbbb cccc dddd", ts.MEDIUM)]     # 190 px untracked: 18 letter-spaces, 3 word spaces

    def test_a_tight_line_gives_up_its_word_spaces_first(self):
        t = ts.spread(self.RUNS, 20.0, 187, 0.0)
        self.assertEqual((float(t), t.word), (0.0, -1.0))
        t = ts.spread(self.RUNS, 20.0, 190 - 3 * ts.WORD_SQUEEZE - 18, 0.0)
        self.assertAlmostEqual(t.word, -ts.WORD_SQUEEZE)
        self.assertAlmostEqual(float(t), -1.0)
        self.assertAlmostEqual(ts.runs_width(self.RUNS, 20.0, t), 190 - 3 * ts.WORD_SQUEEZE - 18)

    def test_a_loose_line_spreads_its_letters_and_its_word_spaces(self):
        t = ts.spread(self.RUNS, 20.0, 208, 0.5)            # 9 px past its natural 190 + 18 x 0.5
        self.assertAlmostEqual(float(t) - 0.5, 9 / (18 + ts.LOOSE_WORD * 3))
        self.assertAlmostEqual(t.word, ts.LOOSE_WORD * (float(t) - 0.5))
        self.assertAlmostEqual(ts.runs_width(self.RUNS, 20.0, t), 208)
        t = ts.spread(self.RUNS, 20.0, 400, 0.0)            # very loose: the letters stop, the spaces take the rest
        self.assertAlmostEqual(float(t), ts.LETTER_MAX)
        self.assertAlmostEqual(t.word, (210 - 18 * ts.LETTER_MAX) / 3)

    def test_a_line_without_a_space_spreads_its_letters(self):
        t = ts.spread([("abcdef", ts.MEDIUM)], 20.0, 65, 0.0)
        self.assertEqual((float(t), t.word), (1.0, 0.0))

    def test_word_spacing_moves_each_word_after_a_space(self):
        runs = ts.runs_of([("ab", ts.MEDIUM), ("cd", ts.MEDIUM), ("(ef)", ts.MEDIUM_ITALIC)])
        items = ts.line_items(runs, ts.Tracking(1.0, 2.0), 20.0, 100, 500)
        self.assertEqual([i["text"] for i in items], ["ab cd ", "(ef)"])
        self.assertEqual((items[0]["word"], items[0]["tracking"]), (2.0, 1.0))
        self.assertAlmostEqual(items[1]["x"], 100 + 60 + 6 * 1.0 + 2 * 2.0)
        self.assertNotIn("word", ts.line_items(runs, 1.0, 20.0, 100, 500)[0])
        self.assertNotEqual(ts._item_key(items[0]), ts._item_key({**items[0], "word": 0.0}))   # drawn apart

    def test_full_lines_fill_the_measure_and_the_last_keeps_its_spacing(self):
        for lines in (ts.compose_paragraph("aaaa bbbb cccc dddd eeee", 20.0, 120, 0.5, -1.0),
                      ts.justify("aaaa bbbb cccc dddd eeee", 20.0, 120, 0.5)):
            *full, (last, tracking) = lines
            self.assertTrue(full)
            for runs, t in full:
                self.assertAlmostEqual(ts.runs_width(runs, 20.0, t), 120)
            self.assertEqual((float(tracking), tracking.word), (0.5, 0.0))

    def test_a_last_line_never_runs_past_the_measure(self):
        """A word joins a line while it fits at fit_tracking: set at the natural tracking the last line would run
        past the measure (sv10.5b-080's Ability ran 16 px into the frame)."""
        [(runs, t)] = ts.justify("aaaa bbbb", 20.0, 90, 1.0, 0.0)
        self.assertAlmostEqual(ts.runs_width(runs, 20.0, t), 90)
        [(runs, t)] = ts.justify("aaaa bbbb", 20.0, 200, 1.0, 0.0)
        self.assertEqual((float(t), t.word), (1.0, 0.0))


class FreeAttack(unittest.TestCase):
    """An attack costing nothing prints an empty grey disc in the first cost slot (me01-071 Tyrogue)."""

    @unittest.skipUnless(os.environ.get("SVRESTYLE_FONTS"), "needs the Gill Sans faces (SVRESTYLE_FONTS)")
    def test_the_empty_disc_is_drawn_in_the_first_slot(self):
        ts.configure(os.environ["SVRESTYLE_FONTS"])
        card = {"id": "t-1", "abilities": [], "attacks": [
            {"cost": [], "name": "Pow-Pow Punching", "damage": "10+", "effect": ""},
            {"cost": ["Fighting", "Colorless"], "name": "Punch", "damage": "30", "effect": ""}]}
        drawn = []
        with mock.patch.object(compose, "energy", side_effect=lambda t, cx, cy, r, canvas: drawn.append((t, cx))), \
                mock.patch.object(compose.ts, "stamp"), \
                mock.patch.object(compose, "damage_figures", return_value=None):
            compose.text_block(np.zeros((H, W, 4), np.float32), card, compose.WHITE, None)
        self.assertEqual(drawn, [("Free", compose.COST_X0), ("Fighting", compose.COST_X0),
                                 ("Colorless", compose.COST_X0 + compose.COST_PITCH)])

    def test_its_sprite_is_the_mega_evolution_cost_slot(self):
        from svrestyle import meframe
        card_id, x, y, r = meframe.COST_ICONS[meframe.FREE]
        self.assertEqual(card_id, "me01-071")
        self.assertAlmostEqual(x, 71, delta=1)
        self.assertAlmostEqual(r, 18.5, delta=0.5)


if __name__ == "__main__":
    unittest.main()
