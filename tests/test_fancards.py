"""Fan-made cards (fancards.py): a record as TCGdex would give it, found by the search after every real set, no TCG
Live printing, edited as a GX kept as printed with its icon alone changing type; the GX editor's fixes for a fan's
layout (its banner where drawn, its smaller TAG TEAM logo, Retreat circles where printed)."""
import unittest
from unittest import mock

import numpy as np

from svrestyle import edit, fancards, gx, gxedit, tcg

SETS = [{"id": "sm11", "name": "Unified Minds"}]


def answer(url, name, days=1):
    return {"sets.json": SETS}.get(name, [])


class Record(unittest.TestCase):
    def test_thanos_and_mewtwo_is_a_tag_team_gx(self):
        c = tcg.card("fan-54")
        self.assertEqual((c["id"], c["localId"], c["name"], c["hp"], c["types"], c["stage"], c["set"]["id"]),
                         ("fan-54", "54", "Thanos & Mewtwo GX", 300, ["Psychic"], "Basic", "fan"))
        self.assertTrue(gx.is_gx(c) and gx.is_tag_team(c))
        self.assertEqual([a["name"] for a in c["attacks"]], ["Soul Gem", "Titan Crush", "Decimation GX"])
        self.assertTrue(gx.is_gx_attack(c["attacks"][-1]))
        self.assertEqual(c["retreat"], 3)
        self.assertEqual(c["weaknesses"], [{"type": "Lightning", "value": "×2"}])

    def test_the_editor_takes_its_id(self):
        self.assertTrue(edit.valid_card_id("fan-54"))
        self.assertFalse(fancards.is_card("fan-55"))
        with self.assertRaises(ValueError):
            fancards.card("fan-55")

    def test_set_info(self):
        info = tcg.set_info("fan")
        self.assertEqual((info["name"], info["abbreviation"]["official"]), ("Fan-made", "FAN"))
        self.assertEqual([c["id"] for c in info["cards"]], ["fan-54"])

    def test_every_card_has_an_image_checked_by_its_hash(self):
        self.assertEqual(set(fancards.IMAGES), set(fancards.CARDS))
        for url, sha in fancards.IMAGES.values():
            self.assertTrue(url.startswith("https://"))
            self.assertRegex(sha, r"^[0-9a-f]{64}$")


class Search(unittest.TestCase):
    def test_found_by_name_and_filters_after_the_real_sets(self):
        with mock.patch.object(tcg, "_fresh_json", side_effect=answer):
            out = tcg.find("thanos")
            self.assertEqual(out["cards"], [{"id": "fan-54", "name": "Thanos & Mewtwo GX", "localId": "54",
                                             "set": "Fan-made", "thumb": "/api/original/fan-54.png"}])
            self.assertEqual([c["id"] for c in tcg.find("", {"set": ["fan"]})["cards"]], ["fan-54"])
            self.assertNotIn("fan-54", [c["id"] for c in tcg.find("", {"types": ["Fire"]})["cards"]])
            self.assertNotIn("fan-54", [c["id"] for c in tcg.find("pikachu")["cards"]])
            self.assertEqual(tcg.sets()[-1], {"id": "fan", "name": "Fan-made"})


class NoTcgLive(unittest.TestCase):
    def test_own_print(self):
        self.assertTrue(tcg.own_print("fan-54"))
        self.assertTrue(tcg.own_print("sm2-157a"))
        self.assertFalse(tcg.own_print("sm11-71"))
        with self.assertRaisesRegex(ValueError, "TCG Live does not have this print"):
            tcg.tcglive_id("fan-54")
        self.assertIsNone(tcg.tcglive_front("fan-54", root="unused"))

    def test_scan_is_the_fans_image(self):
        with mock.patch.object(fancards, "printed", return_value=np.zeros((1024, 733, 4), np.float32)) as p:
            self.assertEqual(tcg.printed("fan-54").shape, (1024, 733, 4))
        p.assert_called_once_with("fan-54")


class Editor(unittest.TestCase):
    def test_banner_where_the_fan_drew_it(self):
        gxedit._found_banner.cache_clear()
        with mock.patch.object(gx, "find_banner", return_value=(683, 59.0)), \
                mock.patch.object(tcg, "scan", return_value=np.zeros((1024, 733, 4), np.float32)):
            self.assertEqual(gxedit.banner_top({"id": "fan-54", "tag_team": True}), 683)
        gxedit._found_banner.cache_clear()
        self.assertEqual(gxedit.banner_top({"id": "sm11-71", "tag_team": True}), gxedit.BANNER_AT["tag"])
        self.assertEqual(gxedit.banner_top({"id": "sm2-157a"}), gxedit.BANNER_AT["gx"])

    def test_tag_logo_found_smaller(self):
        """A logo drawn 95 % of the prints' size is found at that size, its shape resized with it."""
        rng = np.random.default_rng(1)
        patch = rng.uniform(0, 255, (54, 105)).astype(np.float32)
        shape = np.ones((54, 105), bool)
        small = cv2_resize(patch, 0.95)
        rgb = np.full((1024, 733, 3), 128, np.float32)
        rgb[44:44 + small.shape[0], 381:381 + small.shape[1]] = small[..., None]
        (x, y), got = gxedit._match_logo_sized(rgb, patch, shape)
        self.assertEqual((x, y), (381, 44))
        self.assertEqual(got.shape, small.shape)
        rgb[44:44 + 54, 381:381 + 105] = patch[..., None]          # the prints' own size: matched as it is
        (x, y), got = gxedit._match_logo_sized(rgb, patch, shape)
        self.assertEqual(((x, y), got.shape), ((381, 44), (54, 105)))

    def test_retreat_circles_found_where_printed(self):
        """Circles 27.5 px apart (a fan card's), not the composers' 29.5: each slot takes the one printed near it."""
        import cv2
        rgb = np.full((1024, 733, 3), 230, np.uint8)
        xs = [560.0, 587.5, 615.0]
        for cx in xs:
            cv2.circle(rgb, (int(round(cx)), 896), 13, (20, 20, 20), -1)
        off = gxedit._retreat_printed(rgb.astype(np.float32), [2])
        cols = np.flatnonzero(off.any(0))
        self.assertLess(abs((cols.min() + cols.max()) / 2 - xs[2]), 2.0)
        kept = gxedit._retreat_printed(rgb.astype(np.float32), [0, 1], grow=0)
        self.assertFalse((kept & off).all())
        self.assertFalse(gxedit._retreat_printed(rgb.astype(np.float32), []).any())


def cv2_resize(a, f):
    import cv2
    return cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    unittest.main()
