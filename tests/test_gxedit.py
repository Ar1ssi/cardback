"""A Pokemon-GX print edited in place (gxedit.py): what an edit changes, how the effect text is set, the editor's GX
fields and their checks, the export of an edited GX; with a Pokemon TCG Live extract (SVRESTYLE_TCGLIVE), the
composers set the printed cards again where the prints have them, an unedited GX stays its print, and an edit changes
the card only where it sets something.
Run: python -m unittest discover tests"""
import copy
import os
import unittest
import warnings
from unittest import mock

import numpy as np

from svrestyle import edit, export, gx, gxedit, gxprint, tcg

GX_ATTACK = {"cost": ["Psychic", "Colorless", "Colorless"], "name": "Divide GX", "effect":
             "Put 10 damage counters on your opponent's Pokémon in any way you like. (You can't use more than 1 GX "
             "attack in a game.)"}


def record(**over):
    base = {"id": "sm1-61", "name": "Espeon GX", "category": "Pokemon", "stage": None, "suffix": "GX",
            "types": ["Psychic"], "hp": 200, "localId": "61", "set": {"id": "sm1"}, "evolveFrom": "Eevee",
            "attacks": [{"cost": ["Psychic"], "name": "Psybeam", "damage": 30,
                         "effect": "Your opponent's Active Pokémon is now Confused."},
                        {"cost": ["Psychic", "Colorless", "Colorless"], "name": "Psychic", "damage": "60+",
                         "effect": "This attack does 30 more damage times the amount of Energy attached to your "
                                   "opponent's Active Pokémon."}, dict(GX_ATTACK)],
            "weaknesses": [{"type": "Psychic", "value": "×2"}], "retreat": 1, "illustrator": "5ban Graphics"}
    base.update(over)
    return base


def read(fits=True, **over):
    with mock.patch.object(tcg, "card", return_value=record(**over)), \
         mock.patch.object(tcg, "scan", return_value=np.zeros((1024, 733, 4), np.float32)), \
         mock.patch.object(gxprint, "fits", return_value=fits), \
         mock.patch.object(gx, "_stage_named", return_value="Basic"):
        return gxprint.read_card("sm1-61")


def edited(card, change):
    """card after the editor sends its view back with change made (as the page does: every field, GX_EDITS too)."""
    view = copy.deepcopy(edit.editable(card))
    change(view)
    return edit.apply(card, view)


class Groups(unittest.TestCase):
    def test_unedited_reads_unedited(self):
        c = read()
        self.assertEqual(gxedit.changed(c, edited(c, lambda v: None)), ())
        self.assertEqual(edit.changes(c, edited(c, lambda v: None)), [])

    def test_each_group(self):
        c = read()
        self.assertEqual(gxedit.changed(c, edited(c, lambda v: v.update(hp="220"))), ("name",))
        self.assertEqual(gxedit.changed(c, edited(c, lambda v: v["attacks"][0].update(damage="50"))), ("moves",))
        self.assertEqual(gxedit.changed(c, edited(c, lambda v: v["attacks"][2].update(damage="100"))), ("gx",))
        self.assertEqual(gxedit.changed(c, edited(c, lambda v: v.update(retreat=2))), ("row",))
        self.assertEqual(gxedit.changed(c, edited(c, lambda v: v.update(weakness={"type": "Fire", "value": "×2"}))),
                         ("row",))

    def test_resistance_against_the_print_s_own(self):
        # tcg.card makes every resistance -30; the print shows its era's -20. Set against the print, the -30 (the
        # default, or an edit) sets the row again; an edit back to -20 keeps the print's
        c = read(resistances=[{"type": "Fighting", "value": "-30"}])
        self.assertEqual(c["resistance"], {"type": "Fighting", "value": "-30"})
        self.assertEqual(gxedit.changed(c, edited(c, lambda v: None)), ())          # the editor: nothing edited
        with mock.patch.object(tcg, "as_printed", return_value=record(resistances=[{"type": "Fighting",
                                                                                     "value": "-20"}])):
            shown = gxedit.as_printed(c)
            self.assertEqual(shown["resistance"], {"type": "Fighting", "value": "-20"})
            self.assertEqual(gxedit.changed(shown, edited(c, lambda v: None)), ("row",))
            self.assertEqual(gxedit.changed(shown, edited(c, lambda v: v.update(
                resistance={"type": "Fighting", "value": "-30"}))), ("row",))
            self.assertEqual(gxedit.changed(shown, edited(c, lambda v: v.update(
                resistance={"type": "Fighting", "value": "-20"}))), ())
            self.assertEqual(gxedit.as_printed(dict(c, resistance=None)), dict(c, resistance=None))
        with mock.patch.object(tcg, "as_printed", return_value=record()):         # a print without one: as it was
            self.assertEqual(gxedit.as_printed(c), c)

    def test_gx_attack_gone_moves_the_blocks(self):
        # renamed without GX it is a plain attack: the banner goes and the blocks stack down to the text zone's foot
        c = read()
        out = edited(c, lambda v: v["attacks"][2].update(name="Divide"))
        self.assertIsNone(gxedit.gx_attack(out))
        self.assertEqual(gxedit.changed(c, out), ("moves", "gx"))

    def test_gx_attack_and_column(self):
        c = read()
        self.assertEqual(gxedit.gx_attack(c)["name"], "Divide GX")
        self.assertEqual([a["name"] for a in gxedit.regular_attacks(c)], ["Psybeam", "Psychic"])
        self.assertAlmostEqual(gxedit._name_column(c), gxedit.COL_X)
        five = dict(c, attacks=[{"cost": ["Fire"] * 5, "name": "Crimson Storm"}])
        self.assertAlmostEqual(gxedit._name_column(five), 276.3, places=1)      # Charizard-GX's names: x 276


class Text(unittest.TestCase):
    def setUp(self):
        fonts = os.environ.get("SVRESTYLE_FONTS")
        if not fonts:
            self.skipTest("needs SVRESTYLE_FONTS")
        gxedit.ts.configure(fonts)

    def test_justified_by_word_spacing(self):
        text, _ = gxedit._effect(record()["attacks"][1])
        lines = gxedit.paragraph(text, gxedit.BODY_SIZE)
        self.assertEqual(len(lines), 2)                          # as sm1-61 prints it
        self.assertGreater(lines[0][1], 0)                       # the full line spread by its spaces
        self.assertEqual(lines[-1][1], 0.0)                      # the last one natural
        self.assertAlmostEqual(lines[1][2], gxedit.PITCH)

    def test_reminder_small_with_its_logo(self):
        text, _ = gxedit._effect(GX_ATTACK)
        lines = gxedit.paragraph(text, gxedit.GX_SIZE, gxedit.GX_SIZE)
        self.assertEqual([len(ws) for ws, _, _ in lines][:1], [9])     # "... Pokémon in any" on the first line
        smalls = [w for ws, _, _ in lines for w in ws if w[3]]
        self.assertEqual(smalls[0][0], "(You")
        self.assertAlmostEqual(smalls[0][2], gxedit.REMINDER_SIZE, places=1)
        cover, bases, logos = gxedit.text_cover(lines, gxedit.BODY_X, 809, [], np.zeros((1024, 733), np.float32))
        self.assertEqual(len(logos), 1)                          # the reminder's GX set as its logo
        self.assertEqual(len(bases), 2)

    def test_energy_spelled_out_prints_as_its_symbol(self):
        text, types = gxedit._effect({"effect": "Discard 3 Fire Energy from this Pokémon."})
        self.assertEqual(types, ["Fire"])

    def test_without_its_gx_attack_the_text_ends_where_the_print_ends_it(self):
        # the stack's last baseline at NO_GX_LAST (where the prints end their GX attack's text), well clear of the
        # weakness row (878), not 6 px over it
        c = read()
        c["attacks"] = gxedit.regular_attacks(c)
        size, laid, heads = gxedit.layout(c, gxedit.no_gx_bottom())
        k = size / gxedit.BODY_SIZE
        last = heads[-1] + gxedit.FIRST * k + sum(p for _, _, p in laid[-1][2][1:])
        self.assertAlmostEqual(last, gxedit.NO_GX_LAST, delta=0.5)
        self.assertLess(last, 878 - 30)

    def test_a_looser_squeeze_breaks_later(self):
        text, _ = gxedit._effect({"effect": "When you play this Pokémon from your hand to evolve 1 of your Pokémon "
                                            "during your turn, you may search your deck for up to 2 Item cards, "
                                            "reveal them, and put them into your hand. Then, shuffle your deck."})
        tight = gxedit.paragraph_key(text, gxedit.BODY_SIZE, gxedit.SQUEEZE)
        loose = gxedit.paragraph_key(text, gxedit.BODY_SIZE, 1.2)
        self.assertEqual(sum(tight), sum(loose))                 # the same words
        self.assertGreaterEqual(len(loose), len(tight))
        self.assertLessEqual(loose[0], tight[0])                 # no more words on a line than squeezed
        # a block whose text the print breaks otherwise is laid that way (printed_lines: {effect: squeeze})
        c = read()
        b = c["attacks"][1]
        laid = gxedit._laid(c, gxedit.BODY_SIZE, {b["effect"]: 1.2})
        mine = [ws for kind, blk, ws, _ in laid if blk is b][0]
        self.assertEqual(tuple(len(w) for w, _, _ in mine),
                         gxedit.paragraph_key(gxedit._effect(b)[0], gxedit.BODY_SIZE, 1.2))

    def test_gx_text_keeps_the_print_s_squeeze_and_saves_a_line_before_shrinking(self):
        text, _ = gxedit._effect({"effect": "Search your deck for up to 3 cards and put them into your hand. Then, "
                                            "shuffle your deck. (You can't use more than 1 GX attack in a game.)"})
        top = gxedit.BANNER_AT["gx"]
        size = gxedit.BODY_SIZE
        lines, first = gxedit._gx_lines(text, size, top, 1.0)          # as sm10-140 prints its "5 cards"
        self.assertEqual(tuple(len(ws) for ws, _, _ in lines), (11, 11, 5))
        self.assertEqual(lines[0][0][0][2], size)                       # not set smaller: it fits
        self.assertAlmostEqual(lines[1][2], gxedit.PITCH, delta=0.1)    # the prints' 28-29 px at the body's size
        squeezed, _ = gxedit._gx_lines(text, size, top)                 # no print known: SQUEEZE's breaks
        self.assertNotEqual(tuple(len(ws) for ws, _, _ in squeezed), (11, 11, 5))
        # a text too long for the room at this size is broken tighter first, then set smaller, its lines closed up
        long_text, _ = gxedit._effect({"effect": " ".join(["Search your deck for up to 3 cards."] * 6)})
        lines, first = gxedit._gx_lines(long_text, size, top, 1.0)
        self.assertLess(lines[0][0][0][2], size)
        self.assertLess(lines[1][2], gxedit.PITCH * lines[0][0][0][2] / gxedit.BODY_SIZE)     # closed up
        self.assertLessEqual(top + first + sum(p for _, _, p in lines[1:]), gxedit.GX_BOTTOM + 1e-6)

    def test_line_ncc_prefers_the_print_s_letters(self):
        darkness = np.zeros((1024, 733), np.float32)
        darkness[600:618, 60:300:6] = 1.0                        # strokes every 6 px
        same = darkness.copy()
        wider = np.zeros_like(darkness)
        wider[600:618, 60:330:7] = 1.0                           # the same strokes spread wider (larger letters)
        self.assertGreater(gxedit._line_ncc(np.roll(same, 2, 0), darkness, [620], 24.6, 560, 660), 0.95)
        self.assertLess(gxedit._line_ncc(wider, darkness, [618], 24.6, 560, 660), 0.5)

    def test_line_fit_prefers_lines_on_the_print(self):
        ink = np.zeros((1024, 733), bool)
        ink[600:620, 60:600] = True
        on = np.zeros_like(ink)
        on[603:621, 60:600] = True                               # 3 px off: within LINE_FIT
        off = np.zeros_like(ink)
        off[603:621, 300:700] = True                             # half of it where the print has nothing
        f_on = gxedit._line_fit(on, [618], ink, 580, 660, 1.0)
        f_off = gxedit._line_fit(off, [618], ink, 580, 660, 1.0)
        self.assertGreater(f_on, 0.8)
        self.assertGreater(f_on, f_off + 0.2)


class Edits(unittest.TestCase):
    def test_view(self):
        v = edit.editable(read())
        self.assertTrue(v[edit.GX_EDITS])
        self.assertEqual((v["name"], v["hp"], v["type"], v["retreat"]), ("Espeon", "200", "Psychic", 1))
        self.assertEqual([a["name"] for a in v["attacks"]], ["Psybeam", "Psychic", "Divide GX"])
        self.assertEqual(v["attacks"][0]["damage"], "30")
        self.assertEqual((v["stage"], v["evolves_from"], v["portrait"]), (1, "Eevee", ""))   # gxstage.py
        self.assertEqual(edit.editable(read(fits=False))["type"], "Psychic")   # a full art: its icon swapped

    def test_apply(self):
        c = read()
        out = edited(c, lambda v: (v.update(name="Espeon Prime", hp="220", retreat=2,
                                            resistance={"type": "Metal", "value": "-20"}),
                                   v["attacks"][0].update(damage="50", effect="Your opponent's active pokemon is now asleep.")))
        self.assertEqual((out["name"], out["hp"], out["retreat"]), ("Espeon Prime", "220", 2))
        self.assertEqual(out["resistance"], {"type": "Metal", "value": "-20"})
        self.assertEqual(out["attacks"][0]["effect"], "Your opponent’s Active Pokémon is now Asleep.")
        lines = edit.changes(c, out)
        self.assertIn("Name: Espeon → Espeon Prime", lines)
        self.assertIn("HP: 200 → 220", lines)
        self.assertIn("Retreat: 1 → 2", lines)

    def test_rejections(self):
        c = read()
        for change in (lambda v: v.update(hp="215"), lambda v: v.update(name=""),
                       lambda v: v["attacks"][0].update(damage="lots"), lambda v: v.update(retreat=9)):
            with self.assertRaises(ValueError):
                edited(c, change)

    def test_saved_as_ex_changes_the_type_alone(self):
        # a project's edits from when GX cards were restyled as ex (no GX_EDITS): the print says what it says
        out = edit.apply(read(), {"name": "Other", "hp": "250", "attacks": [], "type": "Water"})
        self.assertEqual((out["name"], out["hp"], out["type"], len(out["attacks"])), ("Espeon", "200", "Water", 3))

    def test_export_plays_the_edits(self):
        out = edited(read(), lambda v: (v.update(hp="220"), v["attacks"][2].update(damage="100")))
        rec = export.tcgdex_record(out, "gx", "customabc", "001", {"id": "sm1-61"})
        self.assertEqual((rec["name"], rec["suffix"], rec["hp"]), ("Espeon GX", "GX", 220))
        self.assertEqual(rec["attacks"][2]["name"], "Divide GX")              # still a GX attack
        self.assertEqual(rec["attacks"][2]["damage"], 100)


class Closed(unittest.TestCase):
    """What is taken off has no slivers of the print left in it: they showed as dashes beside LaMa's fill."""
    def test_slits_and_the_gap_to_the_banner_close(self):
        top = gxedit.BANNER_AT["gx"]
        lama = np.zeros((gxedit.H, gxedit.W), bool)
        lama[top - 60:top - 40, 100:300] = True         # a line of text
        lama[top - 38:top - 8, 100:300] = True          # the next, 2 px under it, ending 8 px over the banner
        out = gxedit._closed(lama, {"attacks": [{"name": "Divide GX", "cost": []}]})
        self.assertTrue(out[top - 40:top - 38, 120:280].all())      # the slit between the lines
        self.assertTrue(out[top - 8:top, 120:280].all())            # the strip over the banner's rim
        self.assertFalse(out[top:top + 59].any())                   # the banner itself kept
        self.assertFalse(out[:top - 70].any() or out[:, :90].any())  # nothing grown outward

    def test_without_a_banner_the_rows_stay_open_to_the_band(self):
        lama = np.zeros((gxedit.H, gxedit.W), bool)
        lama[840:870, 100:300] = True                   # the last line, 8 px over the weakness row's band
        out = gxedit._closed(lama, {"attacks": []})
        self.assertTrue(out[870:878, 120:280].all())
        self.assertFalse(out[878:].any())


@unittest.skipUnless(os.environ.get("SVRESTYLE_TCGLIVE") and os.environ.get("SVRESTYLE_FONTS"),
                     "needs a Pokemon TCG Live extract and the fonts")
class Prints(unittest.TestCase):
    """On the TCG Live scans (the assets are lifted on first use: a few minutes, then cached)."""
    CARDS = ("sm1-61", "sm3-20", "sm2-60", "sm7-28", "sm9-33", "sm11-79", "sm10-149")

    @classmethod
    def setUpClass(cls):
        gxedit.ts.configure(os.environ["SVRESTYLE_FONTS"])
        warnings.simplefilter("ignore")

    def test_set_again_where_printed(self):
        # every block of the printed card, set again by the composers, is found where the print has it (Printed.moves:
        # each block moved onto the print's ink, as modern.moves_as_printed moves an ex's) and lands there as well as
        # any block does (twice the shared ink over both, 0.42-0.56 on these); the stack's last block, the banner's
        # anchor, lies within a few px of the composers' (sm1 prints sit up to 5 px off the later sets)
        for card_id in self.CARDS:
            c = gxprint.read_card(card_id)
            p = gxedit.Printed(tcg.scan(card_id), c)
            size, moved, _ = p.moves
            ink = gxedit.keyed_ink(p.rgb, (30, 330, 705, p.top))
            self.assertTrue(moved, card_id)
            self.assertLessEqual(abs(moved[-1][3]), 5, (card_id, [m[3] for m in moved]))
            for kind, b, drawn, dy in moved:
                cover = np.roll(gxedit._cover(drawn, ("text", "ability_name")) > 0.5, dy, 0)
                self.assertGreater(gxedit._best_dy(ink, cover, 0)[1], 0.38, (card_id, b["name"], dy))
            self.assertTrue(p.name.any(), card_id)

    def test_a_print_setting_its_gap_tighter(self):
        # sm11-79 (Jirachi-GX) sets its Ability 11 px under where the 66 px gap most prints keep after a block puts it
        # (its gap: 55 px, header 531, lines 565 and 593, next name 648; 10 of the 159 prints set 53-58): at the
        # composers' place the block lands badly, where the print has it as well as any block
        c = gxprint.read_card("sm11-79")
        p = gxedit.Printed(tcg.scan("sm11-79"), c)
        kind, block, drawn, dy = p.moves[1][0]
        self.assertEqual((kind, dy), ("ability", 11))
        ink = gxedit.keyed_ink(p.rgb, (30, 330, 705, p.top))
        cover = gxedit._cover(drawn, ("text", "ability_name")) > 0.5
        self.assertLess(gxedit._best_dy(ink, cover, 0)[1], 0.3)
        self.assertGreater(gxedit._best_dy(ink, np.roll(cover, dy, 0), 0)[1], 0.38)

    def test_blocks_keep_the_print_s_line_breaks(self):
        # set again without moving its words (the GX attack gone), a block breaks its text as the print does: the
        # prints break about where the words stop fitting at full spacing (Alolan Ninetales-GX's Ability: "... to
        # evolve / 1 of your Pokémon ..."; Snowy Wind: "... Resistance / for Benched Pokémon.)"; Pikachu & Zekrom's Full
        # Blitz: "... and attach / them ..."); Adamantine Press squeezes hard to keep 2 lines, and stays that way
        want = {("sm8-132", "Mysterious Guidance"): (10, 9, 11, 8), ("sm8-132", "Snowy Wind"): (8, 7, 3),
                ("sm9-33", "Full Blitz"): (11, 9), ("sm2-100", "Adamantine Press"): (9, 8),
                ("sm10-57", "Dedechange"): (10, 10, 8, 3)}
        for card_id in sorted({c for c, _ in want}):
            c = gxprint.read_card(card_id)
            p = gxedit.Printed(tcg.scan(card_id), c)
            size = p.moves[0]
            for b in (c.get("abilities") or []) + gxedit.regular_attacks(c):
                if (card_id, b["name"]) in want:
                    key = gxedit.paragraph_key(gxedit._effect(b)[0], size, p.lines.get(b["effect"]))
                    self.assertEqual(key, want[(card_id, b["name"])], (card_id, b["name"]))

    def test_without_its_gx_attack(self):
        # the banner and every letter of the GX attack's text go (sm12-110 wraps its reminder onto a third line), the
        # banner's end over the border is filled before LaMa (no dark smudge by the border), the text above stacks
        # down to NO_GX_LAST
        c = gxprint.read_card("sm12-110")
        scan = tcg.scan("sm12-110")
        out, _ = gxprint.compose_card("sm12-110", edited(c, lambda v: v.update(
            attacks=[a for a in v["attacks"] if not a["name"].endswith("GX")])), c)
        top = gxedit.BANNER_AT["gx"]
        # under the moved stack's last line: the reminder's third line was at y 856
        box = (30, int(gxedit.NO_GX_LAST) + 12, 705, 876)
        letters = lambda img: int(gxedit.keyed(img[..., :3].astype(np.float32), box).sum())
        self.assertGreater(letters(scan), 2000)                  # printed there (2718 px) ...
        self.assertLess(letters(out), 0.25 * letters(scan))      # ... and gone (337 px: specks of art keyed)
        dark = gxedit.luminance(out[top:top + 57, 640:703, :3]) < 60
        self.assertLess(float(dark.mean()), 0.2)
        ink = gxedit.keyed_ink(out[..., :3].astype(np.float32), (30, 330, 705, 876))
        bases = gxedit._baselines(ink, (30, 330, 705, 876))
        self.assertLessEqual(abs(bases[-1] - gxedit.NO_GX_LAST), 6)

    def test_holofoil_is_the_print_s_following_the_edits(self):
        from svrestyle import foil, layers
        c = gxprint.read_card("sm8-132")
        own = foil.plate(foil.printings("sm8-132")["base"])

        def built(card):
            with layers.recording() as drawn:
                img, _ = gxprint.compose_card("sm8-132", card, c)
            out = foil.build_gx("sm8-132", card, img, drawn, c)
            return foil.card_space(out["base"][1]).astype(np.float32), drawn

        plate, _ = built(edit.apply(c, edit.editable(c)))      # unedited: the print's own plate, but round its
        inside = (slice(20, 1000), slice(20, 710))              # resistance (it prints -20, the card reads -30)
        off = np.abs(plate[inside] - own[inside]) >= 1.0
        ys, xs = np.nonzero(off if off.ndim == 2 else off.any(-1))
        rx0, ry0, rx1, ry1 = gxedit.ROW_BOXES["resistance"]
        self.assertGreaterEqual(ys.min() + 20, 860)
        self.assertGreaterEqual(xs.min() + 20, gxedit.ROW_ICONS["resistance"] - 30)
        self.assertLessEqual(xs.max() + 20, rx1 + 10)
        plate, drawn = built(edited(c, lambda v: v.update(
            attacks=[a for a in v["attacks"] if not a["name"].endswith("GX")])))
        top = gxedit.BANNER_AT["gx"]
        band = (slice(top + 4, top + 50), slice(60, 690))       # the banner's lit body went with it
        self.assertLess(float(np.mean(np.abs(plate[band] - own[band]) < 8)), 0.6)
        letters = drawn["text"] > 0.6                           # the stack set lower: its letters cut out
        self.assertLess(float(np.median(plate[letters])), 8)
        badge = drawn["badge"] > 0.9                            # the badge lit as printed (208), its word cut out
        self.assertGreater(float(np.median(plate[badge])), 120)

    def test_a_long_gx_name_past_a_wide_cost_fits_the_banner(self):
        # sm6-95 given a 5 Energy "Light That Burns The Sky GX": its logo ran off the card (x 760)
        col = gxedit.COST_X0 + gxedit.COST_PITCH * 4 + gxedit.COST_R + gxedit.COL_GAP
        name = "Light That Burns The Sky"
        xscale, size, width = gxedit.banner_fit(name, col)
        self.assertLessEqual(col + width + gxedit.BANNER_LOGO_GAP + gxedit.banner_logo_width(), gxedit.DMG_RIGHT + 0.5)
        self.assertGreaterEqual(xscale, gxedit.BANNER_MIN_XSCALE - 1e-6)
        top = gxedit.BANNER_AT["gx"]
        figures = gxedit.compose.damage_figures("200", top + gxedit.BANNER_NAME_DY)
        _, _, w2 = gxedit.banner_fit(name, col, figures)
        left = np.flatnonzero(figures.max(0) > 0.1)[0]
        self.assertLessEqual(col + w2 + gxedit.BANNER_LOGO_GAP + gxedit.banner_logo_width(),
                             left - gxedit.BANNER_DMG_GAP + 0.5)
        self.assertEqual(gxedit.banner_fit("Divide", gxedit.COL_X)[:2],          # a name that fits: as printed
                         (gxedit.BANNER_NAME["xscale"], gxedit.BANNER_NAME["size"]))

    def test_an_ultra_beast_banner_is_filled_by_lama(self):
        # the red swirl banner is no template's: filled from it, the old name stayed as letter-shaped patches
        c = gxprint.read_card("sm6-95")
        scan = tcg.scan("sm6-95")
        content = gxedit.Printed(scan, c).banner_off()
        with mock.patch.object(gxedit.inpaint, "inpaint", side_effect=lambda img, m: img) as lama:
            gxedit._fill_banner(scan, content, gxedit.banner_top(c), "gx")
        lama.assert_called_once()
        c = gxprint.read_card("sm1-61")                  # the blue banner: its template
        scan = tcg.scan("sm1-61")
        content = gxedit.Printed(scan, c).banner_off()
        with mock.patch.object(gxedit.inpaint, "inpaint") as lama:
            gxedit._fill_banner(scan, content, gxedit.banner_top(c), "gx")
        lama.assert_not_called()

    def test_a_reminder_the_print_carries_onto_a_line_more_is_taken_off(self):
        # sm5-142 and sm6-90 break the GX text looser than the composers: "1 GX attack in a game.)" on a 3rd line,
        # which stayed on the card under edited text
        for card_id in ("sm5-142", "sm6-90"):
            c = gxprint.read_card(card_id)
            p = gxedit.Printed(tcg.scan(card_id), c)
            box = (30, 846, 705, 870)                        # the carried line's letters (baseline ~861)
            letters = gxedit.keyed(p.rgb, box)
            self.assertGreater(int(letters.sum()), 800, card_id)
            self.assertGreater(float((p.gx[2] & letters).sum() / letters.sum()), 0.8, card_id)

    def test_gx_text_at_the_print_s_size_and_breaks(self):
        # the prints set the GX attack's text at the body's size, smaller only for a long text; an edit of one figure
        # (sm10-140's "up to 5 cards" made 3, 2026-12-08) is set as the print sets it, not smaller and squeezed
        def lines_of(card_id, text=None):
            c = gxprint.read_card(card_id)
            p = gxedit.Printed(tcg.scan(card_id), c)
            size, squeeze = p.gx_set
            g = gxedit.gx_attack(c)
            words, _ = gxedit._effect({"effect": text or g["effect"]})
            lines, _ = gxedit._gx_lines(words, size, p.top, squeeze)
            return size, tuple(len(ws) for ws, _, _ in lines)
        self.assertEqual(lines_of("sm10-140"), (26.25, (11, 11, 5)))           # its three lines, the reminder carried
        self.assertEqual(lines_of("sm10-140", "Search your deck for up to 3 cards and put them into your hand. Then, "
                                  "shuffle your deck. (You can't use more than 1 GX attack in a game.)"),
                         (26.25, (11, 11, 5)))
        self.assertEqual(lines_of("sm8-159")[1], (9, 16))       # "... all cards attached / to it in the Lost Zone."
        for card_id in ("sm8-132", "sm2-22", "sm5-142"):
            self.assertGreaterEqual(lines_of(card_id)[0], 25.75, card_id)
        size, key = lines_of("sm10-163")                        # four lines of it: set smaller, as printed
        self.assertLessEqual(size, 22.75)
        self.assertEqual(len(key), 4)
        # a long text the print sets small (sm5-63: three lines of 20 px) made short is set larger, not left small
        c = gxprint.read_card("sm5-63")
        p = gxedit.Printed(tcg.scan("sm5-63"), c)
        size, squeeze = p.gx_set
        self.assertLessEqual(size, 21.0)
        short, _ = gxedit._effect({"effect": "Put the top 3 cards of both yours and your opponent's deck into the Lost "
                                             "Zone. (You can't use more than 1 GX attack in a game.)"})
        lines, _ = gxedit._gx_lines(short, size, p.top, squeeze, p.gx_count)
        self.assertGreaterEqual(lines[0][0][0][2], 25.0)
        self.assertLessEqual(len(lines), p.gx_count)

    def test_gx_text_in_the_print_s_colour(self):
        # Ultra Beasts print it red; blue letters on a red ground (sm12-213) and red ones on teal (sm4-105) read right
        want = {"sm5-142": gxedit.UB_RED, "sm4-105": gxedit.UB_RED, "sm6-95": gxedit.UB_RED,
                "sm12-213": gxedit.BLUE, "sm3-132": gxedit.BLUE, "sm1-61": gxedit.BLUE}
        for card_id, ink in want.items():
            got = gxedit.Printed(tcg.scan(card_id), gxprint.read_card(card_id)).gx_ink
            self.assertTrue(np.array_equal(got, ink), card_id)
        rgb, a, *_ = gxedit.gx_text_logo(gxedit.UB_RED)       # the reminder's logo too: red in its white keyline
        body = a > 0.9
        self.assertGreater(float(np.median(rgb[body][:, 0] - rgb[body][:, 2])), 100)

    def test_a_tag_team_name_starts_past_the_plus(self):
        from svrestyle import layers
        c = gxprint.read_card("sm9-33")
        card = edited(c, lambda v: v["attacks"][-1].update(cost=["Colorless"] * 4))
        with layers.recording() as drawn:
            gxprint.compose_card("sm9-33", card, c)
        name = np.flatnonzero(drawn["gx_name"].max(0) > 0.3)
        plus = gxedit.COST_X0 + gxedit.COST_PITCH * 3 + gxedit.BANNER_R + gxedit.PLUS_GAP + gxedit.PLUS_HALF
        self.assertGreater(name[0], plus + 10)

    def test_unedited_is_the_print(self):
        scan = tcg.scan("sm1-61")
        c = gxprint.read_card("sm1-61")
        out, _ = gxprint.compose_card("sm1-61", edit.apply(c, edit.editable(c)), c)
        self.assertTrue(np.array_equal(out, scan))

    def test_a_print_s_minus_20_resistance_is_set_again_as_minus_30(self):
        # Scizor-GX prints Psychic -20; the card reads -30 (tcg.RESISTANCE_DEFAULT) and is set so, edited to -30 or
        # not: the resistance's box changes, the weakness's stays the print's; set back to -20 it is the print
        scan = tcg.scan("sm7-90")
        c = gxprint.read_card("sm7-90")
        self.assertEqual(c["resistance"], {"type": "Psychic", "value": "-30"})
        (wx0, wy0, wx1, wy1), (rx0, ry0, rx1, ry1) = gxedit.ROW_BOXES["weakness"], gxedit.ROW_BOXES["resistance"]
        for card in (c, edited(c, lambda v: v.update(resistance={"type": "Psychic", "value": "-30"}))):
            out, _ = gxprint.compose_card("sm7-90", card, c)
            diff = np.abs(out[..., :3] - scan[..., :3]).max(-1) > 8
            self.assertGreater(diff[ry0:ry1, rx0:rx1].mean(), 0.02)
            self.assertEqual(diff[wy0:wy1, wx0:wx1].sum(), 0)
            ys = np.flatnonzero(diff.any(1))
            self.assertGreaterEqual(ys.min(), 860)
        back = edited(c, lambda v: v.update(resistance={"type": "Psychic", "value": "-20"}))
        self.assertTrue(np.array_equal(gxprint.compose_card("sm7-90", back, c)[0], scan))

    def test_an_edit_changes_its_part_only(self):
        c = gxprint.read_card("sm1-61")
        scan = tcg.scan("sm1-61")
        out, _ = gxprint.compose_card("sm1-61", edited(c, lambda v: v.update(retreat=2)), c)
        diff = np.abs(out[..., :3] - scan[..., :3]).max(-1) > 0
        ys = np.flatnonzero(diff.any(1))
        self.assertTrue(len(ys))
        self.assertGreaterEqual(ys.min(), 870)                   # the weakness row alone
        self.assertLessEqual(ys.max(), 920)
        out, _ = gxprint.compose_card("sm1-61", edited(c, lambda v: v["attacks"][2].update(damage="100")), c)
        diff = np.abs(out[..., :3] - scan[..., :3]).max(-1) > 0
        ys = np.flatnonzero(diff.any(1))
        self.assertGreaterEqual(ys.min(), gxedit.BANNER_AT["gx"] - 5)   # the banner and the text under it
        self.assertLessEqual(ys.max(), 880)


class PushedBefore(unittest.TestCase):
    """A GX pushed when the editor saved its type alone reads the same once the editor saves every field of it
    (export.same_options): the push does not list it as changed nor make it again."""

    def same(self, old, new):
        card = read()
        opts = {"style": "hybrid", "attacks": True, "foil": False}
        with mock.patch.object(gxprint, "read_card", return_value=card):
            return export.same_options({**opts, "edits": old}, {"id": "sm1-61", **opts, "edits": new})

    def test_shape_only(self):
        view = edit.editable(read())
        self.assertTrue(self.same({}, view))
        self.assertTrue(self.same(None, view))
        self.assertTrue(self.same({"type": "Psychic"}, view))
        self.assertTrue(self.same({"type": "Fire"}, dict(view, type="Fire")))

    def test_real_changes(self):
        view = edit.editable(read())
        self.assertFalse(self.same({"type": "Fire"}, view))                  # changed back to its own type
        self.assertFalse(self.same({}, dict(view, hp="220")))
        # pushed when GX cards were restyled as ex: its image is an ex card's, made again
        self.assertFalse(self.same({"name": "Espeon", "attacks": [], "type": "Psychic"}, view))


if __name__ == "__main__":
    unittest.main()
