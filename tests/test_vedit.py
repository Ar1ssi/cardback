"""A Pokemon V kept a V and edited in place (vedit.py), the switch that keeps it (compose.read_card's "keep_v",
edit.apply), the editor's fields and checks, its export as a V and the GUI's layout for it; with a Pokemon TCG Live
extract (SVRESTYLE_TCGLIVE) and the fonts, the composers set the printed cards again where the prints have them, an
unedited V stays its print, an edit changes the card only where it sets something, a type change recolours a regular
print's band and its foot (the type's colour at the bottom) and keeps their letters, and the holofoil is the print's
own.
Run: python -m unittest discover tests"""
import copy
import os
import unittest
import warnings
from unittest import mock

import numpy as np

from svrestyle import compose, edit, export, gui, tcg, vedit, vmaxedit


def record(**over):
    base = {"id": "swsh3.5-21", "name": "Galarian Cursola V", "category": "Pokemon", "stage": "Basic",
            "types": ["Psychic"], "hp": 190, "localId": "21", "set": {"id": "swsh3.5"}, "rarity": "Holo Rare V",
            "abilities": [{"type": "Ability", "name": "Gnawing Aura", "effect":
                           "As long as this Pokemon is in the Active Spot, whenever your opponent attaches an Energy "
                           "card from their hand to 1 of their Pokemon, put 3 damage counters on that Pokemon."}],
            "attacks": [{"cost": ["Psychic", "Colorless"], "name": "Hollow Missile", "damage": 60,
                         "effect": "Put 3 damage counters on your opponent's Benched Pokemon in any way you like."}],
            "weaknesses": [{"type": "Darkness", "value": "×2"}],
            "resistances": [{"type": "Fighting", "value": "-30"}], "retreat": 2, "illustrator": "5ban Graphics",
            "regulationMark": "D"}
    base.update(over)
    return base


def read(**over):
    with mock.patch.object(tcg, "card", return_value=record(**over)):
        return vedit.read_card("swsh3.5-21")


def edited(card, change):
    """card after the editor sends its view back with change made (as the page does: every field)."""
    view = copy.deepcopy(edit.editable(card))
    change(view)
    return edit.apply(card, view)


class Reading(unittest.TestCase):
    def test_fields(self):
        c = read()
        self.assertTrue(c["v_print"] and c["keep_v"])
        self.assertEqual((c["prefix"], c["name"], c["hp"], c["type"], c["retreat"], c["stage"]),
                         ("Galarian", "Cursola", "190", "Psychic", 2, 0))
        self.assertIn("Pokémon", c["abilities"][0]["effect"])                 # as the card prints it
        self.assertEqual(c["attacks"][0]["effect"].count("’"), 1)             # printed apostrophe
        self.assertEqual(c["rarity_name"], "Holo Rare V")

    def test_refuses_what_is_not_a_v(self):
        for over in ({"name": "Umbreon VMAX", "stage": "VMAX"}, {"name": "Charizard GX"},
                     {"category": "Trainer", "name": "Max Potion"}):
            with self.assertRaises(SystemExit):
                read(**over)
        with self.assertRaises(SystemExit):
            read(set={"id": "cel25cc"})                                       # a Classic Collection reprint

    def test_takes_name(self):
        self.assertTrue(vedit.takes_name("Charizard V"))
        self.assertFalse(vedit.takes_name("Charizard VMAX"))
        self.assertEqual(gui._pokemon_layout("Charizard V"), "ex")           # restyled as ex unless kept a V


class Switch(unittest.TestCase):
    """compose.read_card offers the switch on a V (off: restyled as ex); on, edit.apply hands the card to vedit."""

    def ex_card(self, **over):
        with mock.patch.object(tcg, "card", return_value=record(**over)), \
                mock.patch.object(tcg, "set_info", return_value={"cardCount": {"official": 73},
                                                                   "abbreviation": {"official": "CPA"},
                                                                   "releaseDate": "2020-11-13"}):
            return compose.read_card("swsh3.5-21")

    def test_offered_off(self):
        c = self.ex_card()
        self.assertIs(c["keep_v"], False)
        self.assertIs(edit.editable(c)["keep_v"], False)
        self.assertFalse(edit.is_v_print(edit.apply(c, edit.editable(c))))

    def test_on_gives_the_v_with_its_edits(self):
        c = self.ex_card()
        view = edit.editable(c)
        view.update(keep_v=True, name="Mimikyu", prefix="", hp="230", type="Fire", stage=1, evolves_from="Corsola",
                    type2="Water", mega_rule=True)
        view["attacks"][0]["damage"] = "90"
        with mock.patch.object(tcg, "card", return_value=record()):
            out = edit.apply(c, view)
        self.assertTrue(edit.is_v_print(out) and edit.is_kept_print(out))
        self.assertEqual((out["prefix"], out["name"], out["hp"], out["type"]), ("", "Mimikyu", "230", "Fire"))
        self.assertEqual(out["attacks"][0]["damage"], "90")
        # its Stage is set on the V (vstage.py); what the ex restyle alone sets stays out of it (one type, no rule)
        self.assertEqual((out["stage"], out["evolves_from"]), (1, "Corsola"))
        self.assertEqual((out.get("type2"), out.get("mega_rule")), (None, None))
        with mock.patch.object(tcg, "card", return_value=record()):
            self.assertEqual(edit.apply(c, dict(view, stage=4))["stage"], 0)   # a Tera ex's Stage: Basic on a V

    def test_not_on_a_gx_or_japanese_card(self):
        self.assertNotIn("keep_v", self.ex_card(name="Charizard GX", stage="Basic", hp=250,
                                                 suffix="GX", id="sm3-20"))
        self.assertFalse(edit.keeps_v({"name": "x"}, {"keep_v": True}))       # a card without the switch

    def test_rejections(self):
        c = self.ex_card()
        with self.assertRaises(ValueError):
            edit.apply(c, {"keep_v": "yes"})


class Groups(unittest.TestCase):
    def test_unedited_reads_unedited(self):
        c = read()
        self.assertEqual(vedit.changed(c, edited(c, lambda v: None)), ())
        self.assertEqual(edit.changes(c, edited(c, lambda v: None)), [])

    def test_each_group(self):
        c = read()
        self.assertEqual(vedit.changed(c, edited(c, lambda v: v.update(hp="200"))), ("name",))
        self.assertEqual(vedit.changed(c, edited(c, lambda v: v.update(type="Fire"))), ("type",))
        self.assertEqual(vedit.changed(c, edited(c, lambda v: v["attacks"][0].update(damage="90"))), ("moves",))
        self.assertEqual(vedit.changed(c, edited(c, lambda v: v.update(retreat=1))), ("row",))
        self.assertEqual(vedit.changed(c, edited(c, lambda v: v.update(stage=2, evolves_from="Corsola"))), ("stage",))
        self.assertEqual(edit.editable(c)["stage"], 0)
        with self.assertRaises(ValueError):
            edited(c, lambda v: v.update(stage=1, evolves_from=""))
        self.assertFalse(vedit._name_changed(c, edited(c, lambda v: v.update(hp="200"))))
        self.assertTrue(vedit._hp_changed(c, edited(c, lambda v: v.update(hp="200"))))


class Export(unittest.TestCase):
    def test_plays_as_a_v(self):
        out = edited(read(), lambda v: (v.update(hp="200", type="Fire"), v["attacks"][0].update(damage="90")))
        rec = export.tcgdex_record(out, "ex", "customabc", "001", {"id": "swsh3.5-21", "edits": {"keep_v": True}})
        self.assertEqual((rec["name"], rec["suffix"], rec["hp"], rec["rarity"], rec["stage"], rec["types"]),
                         ("Galarian Cursola V", "V", 200, "Holo Rare V", "Basic", ["Fire"]))
        self.assertNotIn("evolveFrom", rec)
        self.assertEqual(rec["custom"]["layout"], "v")
        self.assertEqual(rec["attacks"][0]["damage"], 90)
        self.assertEqual(export.card_name(out, "ex"), "Galarian Cursola V")

    def test_switch_off_reads_as_before(self):
        # the editor saves "keep_v": false for every V: a V pushed before the switch was there reads the same
        old = {"edits": {"name": "Cursola"}, "style": "hybrid", "attacks": True, "foil": False}
        self.assertTrue(export.same_options(old, {"id": "swsh3.5-21", "edits": {"name": "Cursola", "keep_v": False}}))
        self.assertFalse(export.same_options(old, {"id": "swsh3.5-21", "edits": {"name": "Cursola", "keep_v": True}}))

    def test_stage_record(self):
        out = edited(read(), lambda v: v.update(stage=2, evolves_from="Corsola"))
        rec = export.tcgdex_record(out, "ex", "customabc", "001", {"id": "swsh3.5-21", "edits": {"keep_v": True}})
        self.assertEqual((rec["name"], rec["stage"], rec["evolveFrom"], rec["suffix"]),
                         ("Galarian Cursola V", "Stage2", "Corsola", "V"))

    def test_no_mega_or_tera_for_the_simulator(self):
        # the simulator plays custom.edits.stage 3 / 4 as a homebrew Mega / Tera: a V kept a V keeps neither in the set
        opts = export.card_options({"id": "swsh3.5-21", "edits": {"keep_v": True, "stage": 4, "name": "Cursola"}})
        self.assertNotIn("stage", opts["edits"])
        opts = export.card_options({"id": "swsh3.5-21", "edits": {"keep_v": True, "stage": 2}})
        self.assertEqual(opts["edits"]["stage"], 2)
        opts = export.card_options({"id": "swsh3.5-21", "edits": {"keep_v": False, "stage": 1}})
        self.assertEqual(opts["edits"]["stage"], 1)                         # restyled as ex: its Stage stands

    def test_sorted_in_its_line(self):
        self.assertEqual(export.LINE_MEMBERS["gallade v"], ("ralts", 2))

    def test_follow_type_refused(self):
        with mock.patch.object(gui, "read", return_value=("ex", dict(read(), v_print=False, keep_v=False))):
            with self.assertRaises(gui.UserError):
                gui.follow_type("swsh3.5-21", {"keep_v": True})


class Picker(unittest.TestCase):
    def test_best_break_in_the_print_s_lines(self):
        # Celebi V's Find a Friend: every squeeze breaks it in 2 lines; the print's (10, 9) scores best, not the
        # loosest (9, 10) vmaxedit's picker takes
        scored = {1.2: (0.332, 2), 1.1: (0.575, 2), 0.4: (0.318, 2)}
        self.assertEqual(vmaxedit.Printed.pick_break(scored, 2), 1.2)
        self.assertEqual(vedit.Printed.pick_break(scored, 2), 1.1)
        # in another count of lines (a short last line too faint to count): as vmaxedit picks, the best only when
        # BREAK_CLEAR better than SQUEEZE's
        self.assertEqual(vedit.Printed.pick_break({1.2: (0.4, 3), 0.4: (0.33, 3)}, 2), 1.2)
        self.assertEqual(vedit.Printed.pick_break({1.2: (0.35, 3), 0.4: (0.33, 3)}, 2), 0.4)


@unittest.skipUnless(os.environ.get("SVRESTYLE_TCGLIVE") and os.environ.get("SVRESTYLE_FONTS"),
                     "needs a Pokemon TCG Live extract and the fonts")
class Prints(unittest.TestCase):
    """On the TCG Live scans (the assets are lifted on first use: a minute, then cached)."""
    CARDS = ("swsh3.5-21", "swsh4.5-44", "swsh1-1", "swsh5-154", "swshp-SWSH057")

    @classmethod
    def setUpClass(cls):
        vedit.ts.configure(os.environ["SVRESTYLE_FONTS"])
        warnings.simplefilter("ignore")

    def test_set_again_where_printed(self):
        # every block set again lands on the print's letters; the name, logo and HP are found; a regular print's band
        # fits its type's template, a full art's does not
        for card_id in self.CARDS:
            c = vedit.read_card(card_id)
            scan = tcg.scan(card_id)
            p = vedit.Printed(scan, c)
            size, moved, _ = p.moves
            ink = vedit.gxedit.keyed_ink(p.rgb, (30, 330, 705, vedit.ROW_TOP))
            self.assertTrue(moved, card_id)
            for kind, b, drawn, dy in moved:
                cover = np.roll(vedit.gxedit._cover(drawn, ("text", "ability_name")) > 0.5, dy, 0)
                self.assertGreater(vedit.gxedit._best_dy(ink, cover, 0)[1], 0.3, (card_id, b["name"], dy))
            self.assertTrue(p.name.any(), card_id)
            self.assertIsNotNone(p.logo_at, card_id)
            self.assertGreater(int(p.hp().sum()), 1000, card_id)
            self.assertEqual(p.band is None, card_id == "swsh5-154", card_id)

    def test_unedited_is_the_print(self):
        for card_id in ("swsh3.5-21", "swsh5-154"):
            scan = tcg.scan(card_id)
            c = vedit.read_card(card_id)
            out, _ = vedit.compose_card(card_id, edit.apply(c, edit.editable(c)), c)
            self.assertTrue(np.array_equal(out, scan), card_id)

    def test_an_edit_changes_its_part_only(self):
        c = vedit.read_card("swsh1-1")
        scan = tcg.scan("swsh1-1")

        def rows_changed(change):
            out, _ = vedit.compose_card("swsh1-1", edited(c, change), c)
            ys = np.flatnonzero((np.abs(out[..., :3] - scan[..., :3]).max(-1) > 0).any(1))
            self.assertTrue(len(ys))
            return ys.min(), ys.max()

        lo, hi = rows_changed(lambda v: v.update(retreat=2))
        self.assertGreaterEqual(lo, 875)                                       # the weakness row alone
        self.assertLessEqual(hi, 915)
        lo, hi = rows_changed(lambda v: v["attacks"][1].update(damage="90+"))
        self.assertGreaterEqual(lo, 600)                                       # the blocks
        self.assertLessEqual(hi, 878)
        for change in (lambda v: v.update(hp="200"), lambda v: v.update(name="Jirachi")):
            lo, hi = rows_changed(change)
            self.assertGreaterEqual(lo, 20)                                    # the name bar
            self.assertLessEqual(hi, 100)
        out, _ = vedit.compose_card("swsh1-1", edited(c, lambda v: v.update(type="Fire")), c)
        ys = np.flatnonzero((np.abs(out[..., :3] - scan[..., :3]).max(-1) > 0).any(1))
        self.assertGreaterEqual(ys.min(), 20)                                  # the name bar and the foot
        self.assertFalse(((ys > 100) & (ys < vedit.RAMP_ROWS[0])).any())
        self.assertLess(ys.max(), vedit.FOOT_ROWS[1] + 3)

    def test_a_type_change_recolours_the_band_and_keeps_the_letters(self):
        # Celebi V (Grass) made Darkness: its band takes Darkness's colour, its name turns white where it was black;
        # made Fire, the letters stay as printed (black on either band)
        c = vedit.read_card("swsh1-1")
        scan = tcg.scan("swsh1-1")
        p = vedit.Printed(scan, c)
        letters = p.name & ~vedit.dilate(~p.name, 1)                          # the letters' cores
        templates, band = vedit.band_templates()
        inner = np.zeros(scan.shape[:2], bool)
        inner[:vedit.BAND_H] = band & ~vedit.dilate(~band, 4)
        inner &= ~vedit.dilate(p.name | p.logo_mask(), 3)
        dark, _ = vedit.compose_card("swsh1-1", edited(c, lambda v: v.update(type="Darkness")), c)
        self.assertLess(float(np.median(np.abs(dark[inner][:, :3] - templates["Darkness"][inner[:vedit.BAND_H]]))),
                        8.0)
        self.assertGreater(float(np.median(vedit.luminance(dark[letters][:, :3]))), 200)     # white letters
        fire, _ = vedit.compose_card("swsh1-1", edited(c, lambda v: v.update(type="Fire")), c)
        moved = np.abs(fire[letters][:, :3] - scan[letters][:, :3]).max(-1)      # the letters kept as printed
        self.assertLess(float(np.median(moved)), 1.0)
        self.assertLess(float(np.mean(moved > 20)), 0.05)
        self.assertLess(float(np.median(np.abs(fire[inner][:, :3] - templates["Fire"][inner[:vedit.BAND_H]]))), 8.0)

    def test_every_regular_foot_fits_and_a_full_art_s_does_not(self):
        for card_id in vedit.SOURCES[::25] + ("swshp-SWSH021",):              # a promo on the regular frame
            self.assertIsNotNone(vedit.foot_state(tcg.scan(card_id), vedit.read_card(card_id)), card_id)
        for card_id in ("swsh5-154", "swsh1-190", "swsh6-183", "swsh4.5sv-SV118"):
            self.assertIsNone(vedit.foot_state(tcg.scan(card_id), vedit.read_card(card_id)), card_id)

    def test_a_type_change_recolours_the_foot_and_keeps_its_print(self):
        # Celebi V (Grass) made Fire, then Darkness: its foot takes the type's colour (its template), the footer's
        # symbol, mark and star stay as printed, its words stay black on Fire and turn white on Darkness; over the
        # art the ramp moves, the blocks' letters stay
        c = vedit.read_card("swsh1-1")
        scan = tcg.scan("swsh1-1")
        p = vedit.Printed(scan, c)
        foot = p.foot
        self.assertIsNotNone(foot)                                             # a regular print's foot
        y0, y1 = vedit.FOOT_ROWS
        templates, _, _, _ = vedit.foot_templates()
        plain = foot["zone"] & ~vedit.dilate(~foot["zone"], 3) & ~vedit.dilate(foot["words"] | foot["marks"], 3)
        cores = vedit.cv2.erode(foot["marks"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        words = vedit.cv2.erode(foot["words"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        words &= np.abs(vedit.luminance(scan[y0:y1, :, :3]) - vedit.luminance(foot["bg"])) > 100
        self.assertGreater(int(words.sum()), 200)                              # the illustrator's and the number's
        self.assertGreater(int(cores.sum()), 300)                              # the symbol, the mark
        letters = p.moves_off() & ~vedit.dilate(~p.moves_off(), 1)
        letters[:vedit.RAMP_ROWS[0] + 40] = False                              # (where the ramp lays colour)
        letters &= vedit.luminance(scan[..., :3]) < 60                         # their black cores
        for t, light in (("Fire", False), ("Darkness", True)):
            out, _ = vedit.compose_card("swsh1-1", edited(c, lambda v: v.update(type=t)), c)
            f = out[y0:y1, :, :3]
            self.assertLess(float(np.median(np.abs(f[plain] - templates[t][plain]).max(-1))), 10.0, t)
            self.assertLess(float(np.median(np.abs(f[cores] - scan[y0:y1, :, :3][cores]).max(-1))), 1.0, t)
            lum = float(np.median(vedit.luminance(f[words])))
            self.assertTrue(lum > 200 if light else lum < 60, (t, lum))
            ramp = (slice(830, 870), slice(60, 600))
            self.assertGreater(float(np.abs(out[ramp][..., :3] - scan[ramp][..., :3]).mean()), 20, t)
            moved = np.abs(out[letters][:, :3] - scan[letters][:, :3]).max(-1)
            self.assertLess(float(np.median(moved)), 2.0, t)

    def test_a_full_art_swaps_its_icon_alone(self):
        c = vedit.read_card("swsh5-154")
        scan = tcg.scan("swsh5-154")
        out, _ = vedit.compose_card("swsh5-154", edited(c, lambda v: v.update(type="Fire")), c)
        ys, xs = np.nonzero(np.abs(out[..., :3] - scan[..., :3]).max(-1) > 0)
        self.assertGreater(xs.min(), vedit.TYPE_ICON[0] - vedit.TYPE_ICON_COVER - 2)
        self.assertLess(ys.max(), vedit.TYPE_ICON[1] + vedit.TYPE_ICON_COVER + 2)

    def test_a_new_name_takes_the_logo_along(self):
        for card_id in ("swsh3.5-21", "swsh5-154"):
            c = vedit.read_card(card_id)
            out, _ = vedit.compose_card(card_id, edited(c, lambda v: v.update(prefix="", name="Zu")), c)
            old = vedit.logo_at(tcg.scan(card_id)[..., :3])
            new = vedit.logo_at(out[..., :3])
            self.assertIsNotNone(new, card_id)
            self.assertLess(new[0], old[0] - 80, card_id)                      # after "Zu", not the printed name

    def test_a_stage_sets_its_tab_portrait_and_strip(self):
        c = vedit.read_card("swsh7-110")
        scan = tcg.scan("swsh7-110")
        card = edited(c, lambda v: v.update(stage=2, evolves_from="Dragonair"))
        out, _ = vedit.compose_card("swsh7-110", card, c)
        ys, xs = np.nonzero(np.abs(out[..., :3] - scan[..., :3]).max(-1) > 0)
        self.assertLessEqual(ys.max(), 175)                                    # the top left alone
        self.assertLessEqual(xs.max(), 470)
        tab = vedit.vstage.pieces()["tab2"][0]
        x0, y0, x1, y1 = vedit.vstage.TAB_BOX
        inside = vedit.vstage.pieces()["tab2"][1] > 0.99
        self.assertLess(float(np.median(np.abs(out[y0:y1, x0:x1, :3][inside] - tab[inside]))), 1.0)
        box = vedit.vstage.portrait_box(card)                                  # a Sword & Shield print's (swsh12-131)
        self.assertEqual(box.shape[:2], (vedit.vstage.BOX_REGION[3] - vedit.vstage.BOX_REGION[1],
                                         vedit.vstage.BOX_REGION[2] - vedit.vstage.BOX_REGION[0]))
        basic = edited(c, lambda v: v.update(stage=0))
        self.assertTrue(np.array_equal(vedit.compose_card("swsh7-110", basic, c)[0], scan))

    def test_holofoil_unedited_is_the_print_s(self):
        from svrestyle import foil, layers
        c = vedit.read_card("swsh3.5-21")
        record = foil.printings("swsh3.5-21")["base"]
        own = foil.plate(record).astype(np.float32)
        for card in (edit.apply(c, edit.editable(c)), edited(c, lambda v: v.update(type="Water"))):
            with layers.recording() as drawn:
                img, _ = vedit.compose_card("swsh3.5-21", card, c)
            out = foil.build_vmax("swsh3.5-21", card, img, drawn, c, vedit)
            plate = foil.card_space(out["base"][1]).astype(np.float32)
            inside = (slice(20, 1000), slice(20, 710))
            self.assertLess(float(np.abs(plate[inside] - own[inside]).max()), 1.0)

    def test_holofoil_cuts_a_new_name(self):
        from svrestyle import foil, layers
        c = vedit.read_card("swsh3.5-21")
        card = edited(c, lambda v: v.update(prefix="", name="Mimikyu"))
        with layers.recording() as drawn:
            img, _ = vedit.compose_card("swsh3.5-21", card, c)
        out = foil.build_vmax("swsh3.5-21", card, img, drawn, c, vedit)
        plate = foil.card_space(out["base"][1]).astype(np.float32)
        self.assertLess(float(np.median(plate[drawn["name"] > 0.9])), 8)

    def test_holofoil_leaves_new_icons_matte_as_a_regular_v_does(self):
        from svrestyle import foil, layers
        c = vedit.read_card("swsh3.5-21")
        def more(v):
            v["attacks"][-1]["cost"] = ["Fire", "Water", "Colorless", "Colorless"]
            v["retreat"] = 3
        card = edited(c, more)
        with layers.recording() as drawn:
            img, _ = vedit.compose_card("swsh3.5-21", card, c)
        out = foil.build_vmax("swsh3.5-21", card, img, drawn, c, vedit)
        plate = foil.card_space(out["base"][1]).astype(np.float32)
        for kind in ("icon", "row_icon"):
            cover = foil._not_type_icon(drawn[kind]) if kind == "icon" else drawn[kind]
            self.assertLess(float(np.median(plate[cover > 0.9])), 8, kind)      # TCG Live's V plates: 0 there


class Matte(unittest.TestCase):
    def test_icons_matte_goes_by_the_print_s_own_icons(self):
        from svrestyle import foil
        plate = np.full((foil.H, foil.W), 200, np.float32)
        places = {"icon": [(100.0, 600.0), (130.0, 600.0)], "row_icon": [(200.0, 900.0)]}
        lit = foil.icons_matte(plate, places, {})
        for x, y in places["icon"] + places["row_icon"]:
            plate[int(y) - 6:int(y) + 7, int(x) - 6:int(x) + 7] = 0
        self.assertEqual((lit, foil.icons_matte(plate, places, {})), (False, True))
        self.assertEqual((foil.icons_matte(plate, {}, {"_e": "etch"}), foil.icons_matte(plate, {}, {"_e": ""})),
                         (False, True), "no icons to look at: by its etch")
