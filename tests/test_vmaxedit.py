"""A Pokemon VMAX kept as printed and edited in place (vmaxedit.py): reading one, what an edit changes, the editor's
fields and their checks, the export of an edited VMAX, the GUI's layout for it, the weakness row's fill; with a Pokemon
TCG Live extract (SVRESTYLE_TCGLIVE) and the fonts, the composers set the printed cards again where the prints have
them, an unedited VMAX stays its print, and an edit changes the card only where it sets something.
Run: python -m unittest discover tests"""
import copy
import os
import unittest
import warnings
from unittest import mock

import cv2
import numpy as np

from svrestyle import edit, export, gui, tcg, vmaxedit


def record(**over):
    base = {"id": "swsh7-95", "name": "Umbreon VMAX", "category": "Pokemon", "stage": "VMAX", "types": ["Darkness"],
            "hp": 310, "localId": "95", "set": {"id": "swsh7"}, "evolveFrom": "Umbreon V", "rarity": "Holo Rare VMAX",
            "abilities": [{"type": "Ability", "name": "Dark Signal", "effect":
                           "When you play this Pokémon from your hand to evolve 1 of your Pokémon during your turn, "
                           "you may switch 1 of your opponent's Benched Pokémon with their Active Pokémon."}],
            "attacks": [{"cost": ["Darkness", "Colorless", "Colorless"], "name": "Max Darkness", "damage": 160}],
            "weaknesses": [{"type": "Grass", "value": "×2"}], "retreat": 2, "illustrator": "AKIRA EGAWA",
            "regulationMark": "E"}
    base.update(over)
    return base


def read(**over):
    with mock.patch.object(tcg, "card", return_value=record(**over)):
        return vmaxedit.read_card("swsh7-95")


def edited(card, change):
    """card after the editor sends its view back with change made (as the page does: every field)."""
    view = copy.deepcopy(edit.editable(card))
    change(view)
    return edit.apply(card, view)


class Reading(unittest.TestCase):
    def test_fields(self):
        c = read()
        self.assertTrue(c["vmax_print"])
        self.assertEqual((c["prefix"], c["name"], c["hp"], c["type"], c["retreat"]), ("", "Umbreon", "310", "Darkness", 2))
        self.assertEqual((c["stage"], c["evolves_from"]), (1, "Umbreon V"))         # the Stage 1 slot over its V
        self.assertEqual(c["abilities"][0]["effect"].count("’"), 1)                # printed apostrophe
        self.assertEqual(c["attacks"][0]["damage"], 160)

    def test_prefix_apart(self):
        c = read(name="Single Strike Urshifu VMAX", evolveFrom="Single Strike Urshifu V")
        self.assertEqual((c["prefix"], c["name"]), ("Single Strike", "Urshifu"))

    def test_refuses_what_is_not_a_vmax(self):
        for over in ({"name": "Umbreon V", "stage": "Basic"}, {"category": "Trainer", "name": "Max Potion"}):
            with self.assertRaises(SystemExit):
                read(**over)

    def test_takes_name(self):
        self.assertTrue(vmaxedit.takes_name("Charizard VMAX"))
        self.assertFalse(vmaxedit.takes_name("Charizard V"))
        self.assertFalse(vmaxedit.takes_name("Charizard VSTAR"))
        self.assertEqual(gui._pokemon_layout("Charizard VMAX"), "vmax")
        self.assertEqual(gui._pokemon_layout("Charizard V"), "ex")              # a V is still restyled as ex
        self.assertEqual(gui._pokemon_layout("Charizard GX"), "gx")


class Groups(unittest.TestCase):
    def test_unedited_reads_unedited(self):
        c = read()
        self.assertEqual(vmaxedit.changed(c, edited(c, lambda v: None)), ())
        self.assertEqual(edit.changes(c, edited(c, lambda v: None)), [])

    def test_each_group(self):
        c = read()
        self.assertEqual(vmaxedit.changed(c, edited(c, lambda v: v.update(hp="320"))), ("name",))
        self.assertEqual(vmaxedit.changed(c, edited(c, lambda v: v.update(name="Espeon"))), ("name",))
        self.assertEqual(vmaxedit.changed(c, edited(c, lambda v: v.update(type="Psychic"))), ("type",))
        self.assertEqual(vmaxedit.changed(c, edited(c, lambda v: v["attacks"][0].update(damage="180"))), ("moves",))
        self.assertEqual(vmaxedit.changed(c, edited(c, lambda v: v["abilities"][0].update(name="Moon Signal"))),
                         ("moves",))
        self.assertEqual(vmaxedit.changed(c, edited(c, lambda v: v.update(retreat=1))), ("row",))
        self.assertEqual(vmaxedit.changed(c, edited(c, lambda v: v.update(resistance={"type": "Psychic",
                                                                                      "value": "-30"}))), ("row",))

    def test_column_past_a_five_icon_cost(self):
        c = read()
        self.assertEqual(vmaxedit._name_column(c), vmaxedit.COL_X)
        five = edited(c, lambda v: v["attacks"][0].update(cost=["Darkness"] * 5))
        self.assertAlmostEqual(vmaxedit._name_column(five), 280.0)              # as Charizard VMAX prints G-Max Wildfire


class Edits(unittest.TestCase):
    def test_view(self):
        v = edit.editable(read())
        self.assertEqual((v["name"], v["hp"], v["type"], v["retreat"]), ("Umbreon", "310", "Darkness", 2))
        self.assertEqual(v["attacks"][0]["damage"], "160")
        self.assertNotIn("stage", v)
        self.assertNotIn("type2", v)

    def test_apply(self):
        c = read()
        out = edited(c, lambda v: (v.update(name="Umbreon Prime", hp="320", retreat=1, type="Psychic",
                                            resistance={"type": "Fighting", "value": "-30"}),
                                   v["attacks"][0].update(damage="180", effect="Your opponent's active pokemon is now confused.")))
        self.assertEqual((out["name"], out["hp"], out["retreat"], out["type"]), ("Umbreon Prime", "320", 1, "Psychic"))
        self.assertEqual(out["attacks"][0]["effect"], "Your opponent’s Active Pokémon is now Confused.")
        self.assertEqual(out["evolves_from"], "Umbreon V")                     # the print's strip stays
        lines = edit.changes(c, out)
        self.assertIn("HP: 310 → 320", lines)
        self.assertIn("Retreat: 2 → 1", lines)

    def test_rejections(self):
        c = read()
        for change in (lambda v: v.update(hp="315"), lambda v: v.update(name=""),
                       lambda v: v["attacks"][0].update(damage="lots"), lambda v: v.update(retreat=9),
                       lambda v: v.update(type="Plasma")):
            with self.assertRaises(ValueError):
                edited(c, change)

    def test_export_plays_as_a_vmax(self):
        out = edited(read(), lambda v: (v.update(hp="320"), v["attacks"][0].update(damage="180")))
        rec = export.tcgdex_record(out, "vmax", "customabc", "001", {"id": "swsh7-95"})
        self.assertEqual((rec["name"], rec["suffix"], rec["hp"], rec["rarity"]),
                         ("Umbreon VMAX", "VMAX", 320, "Holo Rare VMAX"))
        # the custom-set schema has no VMAX stage: the Stage 1 slot over the V, which the simulator matches by name
        self.assertEqual((rec["stage"], rec["evolveFrom"]), ("Stage1", "Umbreon V"))
        self.assertEqual(rec["attacks"][0]["damage"], 180)
        self.assertEqual(rec["abilities"][0]["name"], "Dark Signal")

    def test_follow_type_refused(self):
        with mock.patch.object(gui, "read", return_value=("vmax", read())):
            with self.assertRaises(gui.UserError):
                gui.follow_type("swsh7-95", {})


class RowFill(unittest.TestCase):
    def test_gap_blends_past_the_print_beside_it(self):
        # a black bar with a light circle kept left of the gap: the gap takes the bar's black, not the circle's ring
        img = np.zeros((1024, 733, 4), np.float32)
        y = 895
        img[y, 500:530, :3] = 230                                               # the kept circle's ring on this row
        img[y, 560:600, :3] = 200                                               # the one taken off
        where = np.zeros((1024, 733), bool)
        where[y, 531:600] = True
        out = vmaxedit.fill_rows(img, where)
        self.assertLess(float(out[y, 531:600, :3].max()), 1.0)


@unittest.skipUnless(os.environ.get("SVRESTYLE_TCGLIVE") and os.environ.get("SVRESTYLE_FONTS"),
                     "needs a Pokemon TCG Live extract and the fonts")
class Prints(unittest.TestCase):
    """On the TCG Live scans (the assets are lifted on first use: a minute, then cached)."""
    CARDS = ("swsh7-95", "swsh3-20", "swsh8-114", "swsh12.5-101", "swsh6-100", "swsh4.5sv-SV107")

    @classmethod
    def setUpClass(cls):
        vmaxedit.ts.configure(os.environ["SVRESTYLE_FONTS"])
        warnings.simplefilter("ignore")

    def test_set_again_where_printed(self):
        # every block of the printed card, set again, lands on the print's letters as well as on a GX print (0.46-0.55
        # on these); the stack's last block lies within a few px of STACK_BOTTOM's; the name, logo and HP are found
        for card_id in self.CARDS:
            c = vmaxedit.read_card(card_id)
            scan = tcg.scan(card_id)
            p = vmaxedit.Printed(scan, c)
            size, moved, _ = p.moves
            ink = vmaxedit.gxedit.keyed_ink(p.rgb, (30, 330, 705, vmaxedit.ROW_TOP))
            self.assertTrue(moved, card_id)
            self.assertLessEqual(abs(moved[-1][3]), 6, (card_id, [m[3] for m in moved]))
            for kind, b, drawn, dy in moved:
                cover = np.roll(vmaxedit.gxedit._cover(drawn, ("text", "ability_name")) > 0.5, dy, 0)
                self.assertGreater(vmaxedit.gxedit._best_dy(ink, cover, 0)[1], 0.38, (card_id, b["name"], dy))
            self.assertTrue(p.name.any(), card_id)
            self.assertTrue(vmaxedit.logo_shape(scan).any(), card_id)
            self.assertGreater(int(p.hp().sum()), 1500, card_id)

    def test_unedited_is_the_print(self):
        scan = tcg.scan("swsh7-95")
        c = vmaxedit.read_card("swsh7-95")
        out, _ = vmaxedit.compose_card("swsh7-95", edit.apply(c, edit.editable(c)), c)
        self.assertTrue(np.array_equal(out, scan))

    def test_an_edit_changes_its_part_only(self):
        c = vmaxedit.read_card("swsh7-95")
        scan = tcg.scan("swsh7-95")

        def rows_changed(change):
            out, _ = vmaxedit.compose_card("swsh7-95", edited(c, change), c)
            ys = np.flatnonzero((np.abs(out[..., :3] - scan[..., :3]).max(-1) > 0).any(1))
            self.assertTrue(len(ys))
            return ys.min(), ys.max()

        lo, hi = rows_changed(lambda v: v.update(retreat=1))
        self.assertGreaterEqual(lo, 875)                                       # the weakness row alone
        self.assertLessEqual(hi, 915)
        lo, hi = rows_changed(lambda v: v["attacks"][0].update(damage="180"))
        self.assertGreaterEqual(lo, 600)                                       # the blocks
        self.assertLessEqual(hi, 878)
        lo, hi = rows_changed(lambda v: v.update(hp="320"))
        self.assertLessEqual(hi, 100)                                          # the name bar
        lo, hi = rows_changed(lambda v: v.update(type="Psychic"))
        self.assertGreaterEqual(lo, 25)                                        # the type icon
        self.assertLessEqual(hi, 100)

    def test_a_new_name_takes_the_logo_along(self):
        c = vmaxedit.read_card("swsh3-20")
        out, _ = vmaxedit.compose_card("swsh3-20", edited(c, lambda v: v.update(name="Zard")), c)
        old = np.flatnonzero(vmaxedit.logo_shape(tcg.scan("swsh3-20")).any(0))
        new = np.flatnonzero(vmaxedit.logo_shape(out).any(0))
        self.assertTrue(len(new))
        self.assertLess(new[0], old[0] - 80)                                    # after "Zard", not "Charizard"

    def test_a_retreat_circle_taken_off_leaves_the_bar_black(self):
        # Shining Fates' Charizard VMAX prints its Retreat circles a px or two lower than the composers set them: the
        # third one goes whole (its lower rim too), the second stays whole
        c = vmaxedit.read_card("swsh4.5sv-SV107")
        scan = tcg.scan("swsh4.5sv-SV107")
        out, _ = vmaxedit.compose_card("swsh4.5sv-SV107", edited(c, lambda v: v.update(retreat=2)), c)
        third = vmaxedit.RETREAT_X0 + 2 * vmaxedit.RETREAT_PITCH
        lum = vmaxedit.luminance(out[891:906, int(third - 14):int(third + 15), :3])   # (its bar's black: 890-905)
        self.assertLess(float(lum.max()), 60)
        second = vmaxedit.RETREAT_X0 + vmaxedit.RETREAT_PITCH
        yy, xx = np.mgrid[:1024, :733]
        disc = np.hypot(xx - second, yy - vmaxedit.ROW_Y) <= 12                # the kept circle
        self.assertLess(float(np.abs(out[disc][..., :3] - scan[disc][..., :3]).max()), 1.0)

    def built(self, card_id, card, c):
        """(plate, etch, both card space float; what the composers drew) of foil.build_vmax for the edited card."""
        from svrestyle import foil, layers
        with layers.recording() as drawn:
            img, _ = vmaxedit.compose_card(card_id, card, c)
        out = foil.build_vmax(card_id, card, img, drawn, c)
        etch = foil._planes(out["base"][2]["etch"])[..., 0].astype(np.float32)
        etch = cv2.resize(etch, (foil.TEX, foil.TEX), interpolation=cv2.INTER_LINEAR)[:, tcg.BLEED_X:tcg.BLEED_X + 733]
        return foil.card_space(out["base"][1]).astype(np.float32), etch, drawn

    def own(self, card_id):
        from svrestyle import foil
        record = foil.printings(card_id)["base"]
        etch = foil._planes(foil.texture(record, record["_e"]))[..., 0].astype(np.float32)
        etch = cv2.resize(etch, (foil.TEX, foil.TEX), interpolation=cv2.INTER_LINEAR)[:, tcg.BLEED_X:tcg.BLEED_X + 733]
        return foil.plate(record).astype(np.float32), etch

    def test_holofoil_unedited_or_retyped_is_the_print_s(self):
        c = vmaxedit.read_card("swsh3-20")
        own_plate, own_etch = self.own("swsh3-20")
        inside = (slice(20, 1000), slice(20, 710))
        for card in (edit.apply(c, edit.editable(c)), edited(c, lambda v: v.update(type="Water"))):
            plate, etch, _ = self.built("swsh3-20", card, c)
            self.assertLess(float(np.abs(plate[inside] - own_plate[inside]).max()), 1.0)
            self.assertTrue(np.array_equal(etch, own_etch))

    def test_holofoil_follows_the_edits(self):
        # Charizard VMAX (SunPillar) given an Ability and a new first attack: what is set again is cut out of the
        # plate (0) and set on the etch as the print sets its own (words white, name black, Ability badge black); the
        # badge, which Charizard does not print, lit as VMAX_BADGE_REF's; the new cost icons the print's flat 178
        c = vmaxedit.read_card("swsh3-20")

        def change(v):
            v.update(name="Zard", abilities=[{"name": "Hot Shield", "effect": "Prevent all damage done to this Pokémon "
                                                                              "by attacks from Basic Pokémon."}])
            v["attacks"][0].update(name="Flame Claw", cost=["Fire", "Fire", "Colorless", "Colorless"], damage="120")

        plate, etch, drawn = self.built("swsh3-20", edited(c, change), c)
        text = drawn["text"] > 0.9
        self.assertLess(float(np.median(plate[text])), 8)
        self.assertGreater(float(np.median(etch[cv2.erode(text.astype(np.uint8), np.ones((3, 3))) > 0])), 200)
        name = drawn["name"] > 0.9
        self.assertLess(float(np.median(plate[name])), 8)
        self.assertLess(float(np.median(etch[name])), 40)
        badge = drawn["badge"] > 0.9
        self.assertGreater(float(np.median(plate[badge])), 200)
        self.assertLess(float(np.median(etch[badge])), 40)
        from svrestyle import foil
        yy, xx = np.mgrid[:1024, :733]
        for cx, cy, _ in foil._icons_of(drawn["icon"]):
            core = np.hypot(xx - cx, yy - cy) < 12
            self.assertLess(abs(float(np.median(plate[core])) - 178), 6, (cx, cy))
            self.assertLess(float(np.median(etch[core])), 40, (cx, cy))   # a regular print's etch: black discs

    def test_holofoil_icons_and_kept_circles_on_a_secret_print(self):
        # Umbreon VMAX's alternate art (SWSecret) rings its icons on the etch: new ones are its own first, as sharp
        # (the whole etch px); a Retreat circle taken off goes from plate and etch, the one kept stays as it is
        from svrestyle import foil
        c = vmaxedit.read_card("swsh7-215")
        own_plate, own_etch = self.own("swsh7-215")
        card = edited(c, lambda v: (v.update(retreat=1), v["attacks"][0].update(cost=["Darkness"] * 4)))
        plate, etch, drawn = self.built("swsh7-215", card, c)
        yy, xx = np.mgrid[:1024, :733]
        icons = foil._icons_of(drawn["icon"])
        self.assertEqual(len(icons), 4)
        disc = lambda x, y: np.hypot(xx - x, yy - y) < 14
        printed = [p for p in foil.vmax_own_icons(vmaxedit.Printed(tcg.scan("swsh7-215"), c), c)["icon"]
                   if abs(float(np.median(own_plate[disc(*p)])) - foil.VMAX_ICON_PLATE) < 15]
        self.assertEqual(len(printed), 3)                                # Max Darkness's (not circles in the text)
        cx, cy, _ = icons[-1]                                            # a slot the print leaves empty
        own_rings = float(own_etch[disc(*printed[0])].std())
        self.assertGreater(float(etch[disc(cx, cy)].std()), 0.85 * own_rings)   # rings as sharp, not a grey blur
        first = vmaxedit.RETREAT_X0
        kept = np.hypot(xx - first, yy - vmaxedit.ROW_Y) <= vmaxedit.ROW_R
        self.assertLess(float(np.abs(etch[kept] - own_etch[kept]).max()), 1.0)
        self.assertLess(float(np.abs(plate[kept] - own_plate[kept]).max()), 1.0)
        gone = np.hypot(xx - (first + vmaxedit.RETREAT_PITCH), yy - vmaxedit.ROW_Y) <= 8
        self.assertGreater(float(np.median(plate[gone])), 230)           # the bar's white, not the circle's 178

    def test_an_hp_the_prints_never_print(self):
        # VMAX prints HP 300 to 340 alone (figures 0 to 4): a 5 sets the figures in Gill Sans, the label kept
        cov = vmaxedit.hp_cover("250")
        cols = np.flatnonzero(cov.max(0) > 0.3)
        self.assertTrue(500 < cols[0] < 560)
        self.assertTrue(625 < cols[-1] < 640)
