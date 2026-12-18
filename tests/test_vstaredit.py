"""A Pokemon VSTAR kept as printed and edited in place (vstaredit.py): reading one (its VSTAR Power from TCG Live's card
database), which block is its VSTAR Power, what an edit changes, the editor's fields and their checks, the export of an
edited VSTAR, the GUI's layout for it, the weakness row's fill; with a Pokemon TCG Live extract (SVRESTYLE_TCGLIVE) and
the fonts, the composers set the printed cards again where the prints have them, an unedited VSTAR stays its print,
an edit changes the card only where it sets something, and a VSTAR Power that outgrows a short panel grows it.
Run: python -m unittest discover tests"""
import copy
import os
import unittest
import warnings
from unittest import mock

import cv2
import numpy as np

from svrestyle import edit, export, gui, tcg, vstaredit

STARBIRTH = ("During your turn, you may search your deck for up to 2 cards and put them into your hand. Then, shuffle "
             "your deck. (You can't use more than 1 VSTAR Power in a game.)")


def record(**over):
    """Arceus VSTAR as TCGdex has it: its VSTAR Power Ability (Starbirth) left out."""
    base = {"id": "swsh9-123", "name": "Arceus VSTAR", "category": "Pokemon", "stage": "VSTAR", "types": ["Colorless"],
            "hp": 280, "localId": "123", "set": {"id": "swsh9"}, "evolveFrom": "Arceus V", "rarity": "Holo Rare VSTAR",
            "attacks": [{"cost": ["Colorless"] * 3, "name": "Trinity Nova", "damage": 200, "effect":
                         "Search your deck for up to 3 Basic Energy cards and attach them to your Pokémon V in any "
                         "way you like. Then, shuffle your deck."}],
            "weaknesses": [{"type": "Fighting", "value": "×2"}], "retreat": 2, "illustrator": "5ban Graphics",
            "regulationMark": "F"}
    base.update(over)
    return base


def read(live=("ability", "Starbirth", STARBIRTH), **over):
    with mock.patch.object(tcg, "card", return_value=record(**over)), \
            mock.patch.object(vstaredit, "_live_power", return_value=live):
        return vstaredit.read_card("swsh9-123")


def charizard():
    """Charizard VSTAR (swsh9-018): its VSTAR Power an attack, which TCGdex lists."""
    attacks = [{"cost": ["Fire", "Fire", "Colorless"], "name": "Explosive Fire", "damage": "130+",
                "effect": "If this Pokémon has any damage counters on it, this attack does 100 more damage."},
               {"cost": ["Fire", "Fire", "Fire", "Colorless"], "name": "Star Blaze", "damage": 320,
                "effect": "Discard 2 Energy from this Pokémon. (You can't use more than 1 VSTAR Power in a game.)"}]
    return read(live=("attack", "Star Blaze", "Discard 2 Energy from this Pokémon."), name="Charizard VSTAR",
                types=["Fire"], evolveFrom="Charizard V", attacks=attacks)


def edited(card, change):
    """card after the editor sends its view back with change made (as the page does: every field)."""
    view = copy.deepcopy(edit.editable(card))
    change(view)
    return edit.apply(card, view)


class Reading(unittest.TestCase):
    def test_fields(self):
        c = read()
        self.assertTrue(c["vstar_print"])
        self.assertEqual((c["prefix"], c["name"], c["hp"], c["type"], c["retreat"]), ("", "Arceus", "280", "Colorless", 2))
        self.assertEqual((c["stage"], c["evolves_from"]), (1, "Arceus V"))          # the Stage 1 slot over its V
        self.assertEqual(c["attacks"][0]["damage"], 200)

    def test_power_ability_from_tcg_live(self):
        # TCGdex leaves Starbirth out; the card database names it ("[VSTAR Power][Ability] Starbirth")
        c = read()
        self.assertEqual(c["vstar_power"], "ability")
        self.assertEqual([a["name"] for a in c["abilities"]], ["Starbirth"])
        self.assertIn("You can’t use more than 1 VSTAR Power in a game.", c["abilities"][0]["effect"])
        self.assertEqual(vstaredit.power_of(c), ("ability", 0))

    def test_power_attack_is_the_last(self):
        c = charizard()
        self.assertEqual(c["vstar_power"], "attack")
        self.assertEqual([a["name"] for a in c["attacks"]], ["Explosive Fire", "Star Blaze"])
        self.assertEqual([a["name"] for a in vstaredit.upper(c)["attacks"]], ["Explosive Fire"])
        self.assertEqual([a["name"] for a in vstaredit.panel(c)["attacks"]], ["Star Blaze"])

    def test_power_by_its_reminder_without_the_database(self):
        attacks = list(reversed(charizard()["attacks"]))                          # (the power listed first)
        c = read(live=None, attacks=attacks)
        self.assertEqual(c["vstar_power"], "attack")
        self.assertEqual(c["attacks"][-1]["name"], "Star Blaze")

    def test_the_other_kind_when_its_own_has_none(self):
        c = dict(read(), abilities=[])
        self.assertEqual(vstaredit.power_of(c), ("attack", 0))
        self.assertIsNone(vstaredit.power_of(dict(c, attacks=[])))

    def test_prefix_apart(self):
        c = read(name="Origin Forme Palkia VSTAR", evolveFrom="Origin Forme Palkia V")
        self.assertEqual((c["prefix"], c["name"]), ("Origin Forme", "Palkia"))

    def test_refuses_what_is_not_a_vstar(self):
        for over in ({"name": "Arceus V", "stage": "Basic"}, {"category": "Trainer", "name": "Arceus VSTAR"}):
            with self.assertRaises(SystemExit):
                read(**over)

    def test_takes_name(self):
        self.assertTrue(vstaredit.takes_name("Arceus VSTAR"))
        self.assertFalse(vstaredit.takes_name("Arceus V"))
        self.assertEqual(gui._pokemon_layout("Arceus VSTAR"), "vstar")
        self.assertEqual(gui._pokemon_layout("Origin Forme Palkia VSTAR"), "vstar")
        self.assertEqual(gui._pokemon_layout("Charizard VMAX"), "vmax")
        self.assertEqual(gui._pokemon_layout("Arceus V"), "ex")


class Groups(unittest.TestCase):
    def test_unedited_reads_unedited(self):
        c = read()
        self.assertEqual(vstaredit.changed(c, edited(c, lambda v: None)), ())
        self.assertEqual(edit.changes(c, edited(c, lambda v: None)), [])

    def test_each_group(self):
        c = read()
        self.assertEqual(vstaredit.changed(c, edited(c, lambda v: v.update(hp="300"))), ("name",))
        self.assertEqual(vstaredit.changed(c, edited(c, lambda v: v.update(type="Psychic"))), ("type",))
        self.assertEqual(vstaredit.changed(c, edited(c, lambda v: v["attacks"][0].update(damage="230"))), ("moves",))
        self.assertEqual(vstaredit.changed(c, edited(c, lambda v: v["abilities"][0].update(name="Star Birth"))),
                         ("power",))
        self.assertEqual(vstaredit.changed(c, edited(c, lambda v: v.update(retreat=1))), ("row",))
        self.assertEqual(vstaredit.changed(c, edited(c, lambda v: (v.update(hp="300"), v["attacks"][0].update(
            damage="230")))), ("name", "moves"))

    def test_moving_the_power_changes_both_stacks(self):
        c = read()
        out = edited(c, lambda v: v.update(vstar_power="attack"))
        self.assertEqual(vstaredit.power_of(out), ("attack", 0))
        self.assertEqual(vstaredit.changed(c, out), ("moves", "power"))
        self.assertIn("VSTAR Power: the last Ability → the last attack", edit.changes(c, out))


class Edits(unittest.TestCase):
    def test_view(self):
        v = edit.editable(read())
        self.assertEqual((v["name"], v["hp"], v["type"], v["retreat"], v["vstar_power"]),
                         ("Arceus", "280", "Colorless", 2, "ability"))
        self.assertEqual(v["attacks"][0]["damage"], "200")
        self.assertNotIn("stage", v)
        self.assertNotIn("type2", v)
        self.assertTrue(v[edit.GX_EDITS])

    def test_apply(self):
        c = read()
        out = edited(c, lambda v: (v.update(name="Arceus Prime", hp="300", retreat=1, type="Psychic"),
                                   v["abilities"][0].update(effect="During your turn, you may draw 3 cards. (You can't "
                                                                   "use more than 1 VSTAR Power in a game.)")))
        self.assertEqual((out["name"], out["hp"], out["retreat"], out["type"]), ("Arceus Prime", "300", 1, "Psychic"))
        self.assertIn("can’t", out["abilities"][0]["effect"])
        self.assertEqual(out["evolves_from"], "Arceus V")                       # the print's strip stays
        lines = edit.changes(c, out)
        self.assertIn("HP: 280 → 300", lines)

    def test_rejections(self):
        c = read()
        for change in (lambda v: v.update(hp="315"), lambda v: v.update(name=""), lambda v: v.update(retreat=9),
                       lambda v: v.update(vstar_power="both"), lambda v: v.update(type="Plasma")):
            with self.assertRaises(ValueError):
                edited(c, change)

    def test_export_plays_as_a_vstar(self):
        out = edited(read(), lambda v: (v.update(hp="300"), v["attacks"][0].update(damage="230")))
        rec = export.tcgdex_record(out, "vstar", "customabc", "001", {"id": "swsh9-123"})
        self.assertEqual((rec["name"], rec["suffix"], rec["hp"], rec["rarity"]),
                         ("Arceus VSTAR", "VSTAR", 300, "Holo Rare VSTAR"))
        self.assertEqual((rec["stage"], rec["evolveFrom"]), ("Stage1", "Arceus V"))
        self.assertEqual(rec["attacks"][0]["damage"], 230)
        # the simulator knows a VSTAR Power by its reminder (damage-parser.mjs isVstarPowerAttack)
        self.assertIn("more than 1 VSTAR Power", rec["abilities"][0]["effect"])
        self.assertEqual(rec["custom"]["layout"], "vstar")

    def test_follow_type_refused(self):
        with mock.patch.object(gui, "read", return_value=("vstar", read())):
            with self.assertRaises(gui.UserError):
                gui.follow_type("swsh9-123", {})


class RowFill(unittest.TestCase):
    def test_dark_print_on_a_light_bar(self):
        # a silver bar with a dark circle kept left of the gap: the gap takes the bar's light, not the circle's ring
        img = np.full((1024, 733, 4), 230, np.float32)
        y = 895
        img[y, 500:530, :3] = 40
        img[y, 560:600, :3] = 60
        where = np.zeros((1024, 733), bool)
        where[y, 531:600] = True
        out = vstaredit.vm.fill_rows(img, where, vstaredit.ROW_INSIDE, dark=True)
        self.assertGreater(float(out[y, 531:600, :3].min()), 229.0)


@unittest.skipUnless(os.environ.get("SVRESTYLE_TCGLIVE") and os.environ.get("SVRESTYLE_FONTS"),
                     "needs a Pokemon TCG Live extract and the fonts")
class Prints(unittest.TestCase):
    """On the TCG Live scans (the assets are lifted on first use: a few minutes, then cached)."""
    CARDS = ("swsh9-123", "swsh9-018", "swsh11-093", "swsh10-040", "swsh12-139", "swsh9-176")

    @classmethod
    def setUpClass(cls):
        vstaredit.ts.configure(os.environ["SVRESTYLE_FONTS"])
        warnings.simplefilter("ignore")

    def test_banner_on_every_print(self):
        # every VSTAR print sets its VSTAR Power banner at one of two rows
        for card_id in vstaredit.SOURCES + vstaredit.PROMOS:
            self.assertIn(vstaredit.find_banner(tcg.scan(card_id)[..., :3]), vstaredit.BANNERS, card_id)
        self.assertEqual(vstaredit.find_banner(tcg.scan("swsh11-093")[..., :3]), vstaredit.BANNER_TALL)
        self.assertEqual(vstaredit.find_banner(tcg.scan("swsh9-018")[..., :3]), vstaredit.BANNER_SHORT)

    def test_set_again_where_printed(self):
        # the blocks over the art and the VSTAR Power, set again, land on the print's letters; the name, logo, HP found
        for card_id in self.CARDS:
            c = vstaredit.read_card(card_id)
            scan = tcg.scan(card_id)
            p = vstaredit.Printed(scan, c)
            for part, box_top, box_end in ((p.upper, vstaredit.UPPER_TOP, p.banner), (p.panel, p.banner + 30, 876)):
                size, moved, _ = part.moves
                self.assertTrue(moved, card_id)
                ink = vstaredit.gxedit.keyed_ink(p.rgb, (30, box_top, 705, box_end))
                for kind, b, drawn, dy in moved:
                    self.assertLessEqual(abs(dy), vstaredit.gxedit.SHIFT, (card_id, b["name"], dy))
                    cover = np.roll(vstaredit.gxedit._cover(drawn, ("text", "ability_name")) > 0.5, dy, 0)
                    self.assertGreater(vstaredit.gxedit._best_dy(ink, cover, 0)[1], 0.38, (card_id, b["name"], dy))
            self.assertTrue(p.name.any(), card_id)
            self.assertIsNotNone(p.logo_at, card_id)
            self.assertGreater(int(p.hp().sum()), 1500, card_id)

    def test_unedited_is_the_print(self):
        scan = tcg.scan("swsh9-123")
        c = vstaredit.read_card("swsh9-123")
        out, _ = vstaredit.compose_card("swsh9-123", edit.apply(c, edit.editable(c)), c)
        self.assertTrue(np.array_equal(out, scan))

    def test_an_edit_changes_its_part_only(self):
        c = vstaredit.read_card("swsh9-018")
        scan = tcg.scan("swsh9-018")

        def rows_changed(change):
            out, _ = vstaredit.compose_card("swsh9-018", edited(c, change), c)
            ys = np.flatnonzero((np.abs(out[..., :3] - scan[..., :3]).max(-1) > 0).any(1))
            self.assertTrue(len(ys))
            return ys.min(), ys.max()

        lo, hi = rows_changed(lambda v: v.update(retreat=1))
        self.assertGreaterEqual(lo, 875)                                       # the weakness row alone
        self.assertLessEqual(hi, 915)
        lo, hi = rows_changed(lambda v: v["attacks"][0].update(damage="180"))
        self.assertGreaterEqual(lo, 400)                                       # the attack over the art
        self.assertLessEqual(hi, 672)                                          # ... not the panel
        lo, hi = rows_changed(lambda v: v["attacks"][1].update(damage="300"))
        self.assertGreaterEqual(lo, 700)                                       # the VSTAR Power's panel
        self.assertLessEqual(hi, 878)
        lo, hi = rows_changed(lambda v: v.update(hp="300"))
        self.assertLessEqual(hi, 100)                                          # the name bar
        lo, hi = rows_changed(lambda v: v.update(type="Water"))
        self.assertGreaterEqual(lo, 25)                                        # the type icon
        self.assertLessEqual(hi, 100)

    def test_a_new_name_takes_the_logo_along(self):
        c = vstaredit.read_card("swsh9-018")
        out, _ = vstaredit.compose_card("swsh9-018", edited(c, lambda v: v.update(name="Zard")), c)
        old = vstaredit.logo_at(tcg.scan("swsh9-018")[..., :3])
        new = vstaredit.logo_at(out[..., :3])
        self.assertIsNotNone(new)
        self.assertLess(new[0], old[0] - 80)                                    # after "Zard", not "Charizard"

    LONG = ("During your turn, you may search your deck for up to 5 cards of any kind, reveal them, and put them into "
            "your hand. Then, shuffle your deck. Your opponent can't play any Supporter cards during their next turn. "
            "(You can't use more than 1 VSTAR Power in a game.)")

    def test_a_long_power_grows_a_short_panel(self):
        c = vstaredit.read_card("swsh9-123")
        scan = tcg.scan("swsh9-123")
        card = edited(c, lambda v: v["abilities"][0].update(effect=self.LONG))
        p = vstaredit.printed_of(scan, c)
        how = vstaredit.plan(p, c, card, vstaredit.changed(c, card))
        self.assertTrue(how["grow"])
        self.assertEqual(how["banner"], vstaredit.BANNER_TALL)
        out, _ = vstaredit.compose_card("swsh9-123", card, c)
        self.assertEqual(vstaredit.find_banner(out[..., :3]), vstaredit.BANNER_TALL)
        # a short one that fits stays short
        short = edited(c, lambda v: v["abilities"][0].update(effect="Draw 3 cards. (You can't use more than 1 VSTAR "
                                                                     "Power in a game.)"))
        self.assertFalse(vstaredit.plan(p, c, short, vstaredit.changed(c, short))["grow"])

    def test_a_secret_rare_panel_does_not_grow(self):
        c = vstaredit.read_card("swsh9-176")                                    # the rainbow Arceus VSTAR
        card = edited(c, lambda v: v["abilities"][0].update(effect=self.LONG))
        p = vstaredit.printed_of(tcg.scan("swsh9-176"), c)
        self.assertFalse(p.can_grow)
        how = vstaredit.plan(p, c, card, vstaredit.changed(c, card))
        self.assertFalse(how["grow"])
        self.assertLess(how["size"], p.panel.moves[0])                         # set smaller instead

    def built(self, card_id, card, c):
        """(plate, etch, both card space float; what the composers drew) of foil.build_vmax for the edited card."""
        from svrestyle import foil, layers
        with layers.recording() as drawn:
            img, _ = vstaredit.compose_card(card_id, card, c)
        out = foil.build_vmax(card_id, card, img, drawn, c, vstaredit)
        etch = foil._planes(out["base"][2]["etch"])[..., 0].astype(np.float32)
        etch = cv2.resize(etch, (foil.TEX, foil.TEX), interpolation=cv2.INTER_LINEAR)[:, tcg.BLEED_X:tcg.BLEED_X + 733]
        return foil.card_space(out["base"][1]).astype(np.float32), etch, drawn

    def test_holofoil_unedited_is_the_print_s(self):
        from svrestyle import foil
        c = vstaredit.read_card("swsh9-018")
        record = foil.printings("swsh9-018")["base"]
        own_plate = foil.plate(record).astype(np.float32)
        plate, _, _ = self.built("swsh9-018", edit.apply(c, edit.editable(c)), c)
        inside = (slice(20, 1000), slice(20, 710))
        self.assertLess(float(np.abs(plate[inside] - own_plate[inside]).max()), 1.0)

    def test_holofoil_follows_the_edits(self):
        # a VSTAR's plate cuts out its blocks' words (0) but not its name or HP; a grown panel's banner is lit
        c = vstaredit.read_card("swsh9-123")
        card = edited(c, lambda v: (v.update(hp="300"), v["abilities"][0].update(effect=self.LONG)))
        plate, etch, drawn = self.built("swsh9-123", card, c)
        text = drawn["text"] > 0.9
        self.assertLess(float(np.median(plate[text])), 8)
        hp = drawn["hp"] > 0.9
        self.assertGreater(float(np.median(plate[hp])), 60)                     # the HP is no hole in the plate
        from svrestyle import foil                                              # the banner as a tall print's
        tall = foil.plate(foil.printings("swsh11-093")["base"]).astype(np.float32)
        banner = (slice(vstaredit.BANNER_TALL - 6, vstaredit.BANNER_TALL + 28), slice(60, 670))
        self.assertLess(float(np.median(np.abs(plate[banner] - tall[banner]))), 20)


if __name__ == "__main__":
    unittest.main()
