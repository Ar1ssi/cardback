"""Tests for hybrid attack costs ("Fire|Water": one symbol either type pays, drawn as the two icons cut on the 45° line):
hybrid.py, their checks in edit.py, "Follow the type" (follow.py), the publish guard (export.unsupported_types) and,
with fonts and a TCG Live extract, the Mega Evolution icon. Run: python -m unittest tests.test_hybrid"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from svrestyle import edit, export, follow, hybrid

ATTACK = {"name": "Flare", "damage": "30", "effect": ""}


def disc(rgb, r, cx, cy, size=48):
    """A flat-colour sprite (as imaging.disc_sprite) of radius r centred on (cx, cy) in its crop."""
    yy, xx = np.mgrid[0:size, 0:size]
    alpha = np.clip(r + 0.5 - np.hypot(xx - cx, yy - cy), 0, 1).astype(np.float32)
    crop = np.empty((size, size, 3), np.float32)
    crop[:] = rgb
    return crop, alpha, float(cx), float(cy), (0, 0)


class Symbols(unittest.TestCase):
    def test_parts(self):
        self.assertEqual(hybrid.parts("Fire|Water"), ("Fire", "Water"))
        self.assertIsNone(hybrid.parts("Fire"))
        self.assertIsNone(hybrid.parts(None))
        self.assertTrue(hybrid.is_hybrid(hybrid.join("Grass", "Psychic")))
        self.assertEqual(hybrid.halves("Fire|Water"), ["Fire", "Water"])
        self.assertEqual(hybrid.halves("Fire"), ["Fire"])
        self.assertEqual(hybrid.types_in(["Fire|Water", "Colorless"]), ["Fire", "Water", "Colorless"])

    def test_check(self):
        self.assertEqual(hybrid.check("Fire|Water", edit.ENERGY), "Fire|Water")
        for bad, why in (("Fire|Colorless", "Colorless"), ("Fire|Fire", "two different"), ("Fire|Nope", "unknown")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, why):
                hybrid.check(bad, edit.ENERGY)

    def test_swap(self):
        self.assertEqual(hybrid.swap("Fire|Water", {"Fire": "Grass"}), "Grass|Water")
        self.assertEqual(hybrid.swap("Fire|Water", {"Fire": "Water"}), "Water")     # one type: a plain symbol
        self.assertEqual(hybrid.swap("Fire", {"Fire": "Grass"}), "Grass")

    def test_letters(self):
        self.assertEqual(hybrid.letters("Fire|Water", edit.LETTER), "{R/W}")
        self.assertEqual(hybrid.letters("Metal", edit.LETTER), "{M}")


class Edits(unittest.TestCase):
    def test_an_attack_takes_a_hybrid(self):
        a = edit._attack(dict(ATTACK, cost=["Fire|Water", "Colorless"]), 0)
        self.assertEqual(a["cost"], ["Fire|Water", "Colorless"])

    def test_bad_hybrids_are_refused(self):
        for bad in ("Fire|Colorless", "Water|Water", "Fire|Blue", "Fire|Water|Grass"):
            with self.subTest(bad), self.assertRaises(ValueError):
                edit._attack(dict(ATTACK, cost=[bad]), 0)

    def test_what_changed_reads_it(self):
        self.assertEqual(edit._cost(["Fire|Water", "Colorless"]), "{R/W}{C}")

    def test_follow_the_type_maps_each_half(self):
        self.assertEqual(follow.costs(["Fire|Water", "Fire", "Colorless"], "Fire", "Grass"),
                         ["Grass|Water", "Grass", "Colorless"])
        self.assertEqual(follow.costs(["Fire|Water"], "Fire", "Water"), ["Water"])
        self.assertEqual(follow.costs(["Grass|Water"], "Fire", "Psychic"), ["Grass|Water"])


class Blend(unittest.TestCase):
    RED, BLUE = (220.0, 30.0, 30.0), (30.0, 60.0, 220.0)

    def test_first_top_left_second_bottom_right(self):
        crop, alpha, cx, cy, origin = hybrid.blend(disc(self.RED, 18.5, 24, 24), 18.5, disc(self.BLUE, 18.5, 24, 24), 18.5)
        self.assertEqual((cx, cy, origin), (24.0, 24.0, (0, 0)))
        np.testing.assert_allclose(crop[12, 12], self.RED)          # top left
        np.testing.assert_allclose(crop[36, 36], self.BLUE)         # bottom right
        np.testing.assert_allclose(crop[12, 36], (np.array(self.RED) + self.BLUE) / 2, atol=1)  # on the line: half each
        np.testing.assert_allclose(alpha, disc(self.RED, 18.5, 24, 24)[1], atol=1e-6)

    def test_no_line_between_the_halves(self):
        crop, *_ = hybrid.blend(disc(self.RED, 18.5, 24, 24), 18.5, disc(self.RED, 18.5, 24, 24), 18.5)
        np.testing.assert_allclose(crop[6:42, 6:42], np.broadcast_to(self.RED, (36, 36, 3)), atol=1e-3)

    def test_second_moved_and_scaled_onto_the_first(self):
        first = disc(self.RED, 18.5, 24, 24)
        second = disc(self.BLUE, 17.0, 20.3, 26.7, size=44)          # another centre and size: met rim to rim
        crop, alpha, *_ = hybrid.blend(first, 18.5, second, 17.0)
        np.testing.assert_allclose(alpha, first[1], atol=0.3)                 # the resampled rim's 1 px soften
        self.assertAlmostEqual(float(alpha.sum()), float(first[1].sum()), delta=0.01 * float(first[1].sum()))
        np.testing.assert_allclose(crop[36, 36], self.BLUE, atol=1e-3)

    def test_sprite_alone(self):
        fn = mock.Mock(side_effect=lambda t, kind: disc(self.RED if t == "Fire" else self.BLUE, 18.5, 24, 24))
        self.assertAlmostEqual(hybrid.radius(fn("Fire", "cost")), 18.5, delta=0.1)
        crop, *_ = hybrid.sprite(fn, "Fire|Water", "cost")
        np.testing.assert_allclose(crop[36, 36], self.BLUE, atol=1e-3)
        hybrid.sprite(fn, "Fire|Water", "cost")
        self.assertEqual(fn.call_count, 3)                           # the blend is kept


class Publish(unittest.TestCase):
    SCHEMA = "export const ENERGY_TYPES = Object.freeze([\n  'Fire',\n  'Water',\n  'Colorless',\n]);\n"
    HYBRID = "export const HYBRID_COST_SEPARATOR = '|';\n"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.root = Path(tmp.name, "sim", "client", "src", "assets", "custom-sets")
        self.root.mkdir(parents=True)

    def schema(self, text):
        path = Path(self.tmp, "sim", *export.SCHEMA)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    @staticmethod
    def card(cost):
        return {"id": "sm1-1", "family": "regular", "type": "Fire", "name": "Vulpix", "hp": "60", "stage": 0,
                "abilities": [], "attacks": [dict(ATTACK, cost=cost)], "weakness": {"type": "Water", "value": "×2"},
                "resistance": None, "retreat": 1}

    def refused(self, cost):
        return export.unsupported_types([{"id": "x"}], self.root, read=lambda i: ("me", self.card(cost)),
                                        apply=edit.apply)

    def test_card_types_name_both_halves(self):
        self.assertEqual(export.card_types(self.card(["Fire|Water"])), {"Fire", "Water", "Fire|Water"})

    def test_a_schema_without_hybrids_refuses_them(self):
        self.schema(self.SCHEMA)
        self.assertFalse(export.schema_hybrid(self.root))
        self.assertEqual(self.refused(["Fire|Water"]), [("Vulpix", ["Fire|Water"])])
        self.assertEqual(self.refused(["Fire"]), [])

    def test_a_schema_with_hybrids_checks_their_types(self):
        self.schema(self.SCHEMA + self.HYBRID)
        self.assertTrue(export.schema_hybrid(self.root))
        self.assertEqual(self.refused(["Fire|Water"]), [])
        self.assertEqual(self.refused(["Fire|Grass"]), [("Vulpix", ["Grass"])])

    def test_the_push_says_why(self):
        self.schema(self.SCHEMA)
        render = mock.Mock(side_effect=AssertionError("nothing is rendered before the check"))
        with self.assertRaisesRegex(ValueError, "does not take hybrid costs yet.*Vulpix \\(Fire\\|Water\\)"):
            export.write_set_dir([{"id": "sm1-1", "edits": {}}], "", "HB", self.root,
                                 read=lambda i: ("me", self.card(["Fire|Water"])), render=render, apply=edit.apply,
                                 changelog=lambda *a: "")


@unittest.skipUnless(os.environ.get("SVRESTYLE_TCGLIVE"), "needs a TCG Live extract (SVRESTYLE_TCGLIVE)")
class MegaEvolutionIcon(unittest.TestCase):
    def test_halves_are_the_types_icons(self):
        from svrestyle import meframe
        (crop, alpha, cx, cy, (ox, oy)), r = meframe.icon("Fire|Water")
        (fire, *_), r_fire = meframe.icon("Fire")
        self.assertEqual(r, r_fire)
        x, y = round(cx - ox), round(cy - oy)
        np.testing.assert_allclose(crop[y - 9, x - 9], fire[y - 9, x - 9], atol=1e-3)     # top left: Fire's own
        blue = crop[y + 9, x + 9]
        self.assertGreater(blue[2], blue[0])                                                # bottom right: Water's
