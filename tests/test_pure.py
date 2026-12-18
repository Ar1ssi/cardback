"""Tests for the logic that needs no network, model or fonts. Run: python -m unittest discover tests"""
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from svrestyle import compose, swsh, tcg
from svrestyle import typeset as ts


class PokemonTcgId(unittest.TestCase):
    def test_sword_and_shield(self):
        self.assertEqual(tcg.pokemontcg_id("swsh6-99"), "swsh6/99")
        self.assertEqual(tcg.pokemontcg_id("swsh9-040"), "swsh9/40")

    def test_half_sets(self):
        self.assertEqual(tcg.pokemontcg_id("sv03.5-065"), "sv3pt5/65")
        self.assertEqual(tcg.pokemontcg_id("swsh12.5-013"), "swsh12pt5/13")

    def test_paired_sets(self):
        # TCGdex sv10.5b-001 / sv10.5w-001 are Snivy (Black Bolt) / Sewaddle (White Flare): pokemontcg.io
        # zsv10pt5-1 / rsv10pt5-1
        self.assertEqual(tcg.pokemontcg_id("sv10.5b-001"), "zsv10pt5/1")
        self.assertEqual(tcg.pokemontcg_id("sv10.5w-001"), "rsv10pt5/1")
        with self.assertRaises(ValueError):
            tcg.pokemontcg_id("sv10.5x-001")

    def test_rejects_garbage(self):
        with self.assertRaises(ValueError):
            tcg.pokemontcg_id("not a card")


class TcgLiveId(unittest.TestCase):
    def test_sets_by_rule(self):
        self.assertEqual(tcg.tcglive_id("swsh6-099"), "swsh6_99")
        self.assertEqual(tcg.tcglive_id("sv03.5-065"), "sv3-5_65")
        self.assertEqual(tcg.tcglive_id("me01-054"), "me1_54")
        self.assertEqual(tcg.tcglive_id("swsh12-089"), "swsh12_89")

    def test_promos_and_subsets(self):
        self.assertEqual(tcg.tcglive_id("swshp-SWSH055"), "swshbsp_55")
        self.assertEqual(tcg.tcglive_id("sma-SV33"), "sm11-5_102")
        self.assertEqual(tcg.tcglive_id("swsh4.5sv-SV001"), "swsh4-5_74")      # Rowlet; SV122 is swsh4-5_195
        self.assertEqual(tcg.tcglive_id("swsh4.5sv-SV122"), "swsh4-5_195")
        self.assertEqual(tcg.pokemontcg_id("swsh4.5sv-SV001"), "swsh45sv/SV001")
        self.assertEqual(tcg.pokemontcg_id("sm3.5-1"), "sm35/1")
        self.assertEqual(tcg.pokemontcg_id("swsh4.5-1"), "swsh45/1")
        self.assertEqual(tcg.pokemontcg_id("sv03.5-065"), "sv3pt5/65")
        self.assertEqual(tcg._ptcgio_thumb("swsh4.5sv-SV001"), "https://images.pokemontcg.io/swsh45sv/SV001.png")
        self.assertEqual(tcg.tcglive_id("sv10.5b-086"), "zsv10-5_86")      # bundles zsv10-5_en_086
        self.assertEqual(tcg.tcglive_id("sv10.5w-172"), "rsv10-5_172")

    def test_30th_celebration(self):
        self.assertEqual(tcg.tcglive_id("30th-053"), "me5-5_53")
        self.assertEqual(tcg.tcglive_id("30th-158"), "me5-5_158")
        # the RGB Rare Mew are me5-5m; the Classic Collection is me5-5c, numbered in another order
        self.assertEqual([tcg.tcglive_id(f"30th-{c}") for c in "RGB"], ["me5-5m_1", "me5-5m_2", "me5-5m_3"])
        self.assertEqual(tcg.tcglive_id("30th-c-001"), "me5-5c_2")       # Charizard
        self.assertEqual(tcg.tcglive_id("30th-c-1"), "me5-5c_2")
        self.assertEqual(tcg.tcglive_id("30th-c-014"), "me5-5c_1")       # Pikachu
        self.assertEqual(tcg.tcglive_id("30th-c-030"), "me5-5c_30")      # Magikarp
        self.assertEqual(sorted(tcg.CLASSIC_30TH), list(range(1, 31)))

    def test_stale_web_scan_is_replaced_by_the_extracts_front(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d, "30th-064.png")
            Image.new("RGBA", (600, 825)).save(dest)          # TCGdex's stand-in, cached before the id mapped

            def live(card_id, path):
                Image.new("RGBA", (733, 1024)).save(path)
                return True
            with mock.patch.object(tcg, "TCGLIVE", d), mock.patch.object(tcg.cache, "path", return_value=dest), \
                    mock.patch.object(tcg, "_in_extract", return_value=True), \
                    mock.patch.object(tcg, "_tcglive_scan", side_effect=live), self.assertWarns(UserWarning):
                self.assertEqual(tcg.printed("30th-064").shape, (1024, 733, 4))
            # a stand-in for a card the extract lacks (Base Set) stays
            Image.new("RGBA", (600, 825)).save(dest)
            with mock.patch.object(tcg, "TCGLIVE", d), mock.patch.object(tcg.cache, "path", return_value=dest), \
                    mock.patch.object(tcg, "_in_extract", return_value=False):
                tcg.printed("base1-4")
            with Image.open(dest) as img:
                self.assertEqual(img.size, (600, 825))

    def test_radiant_collection_has_no_id(self):
        # bw11-RC20 is Elesa, bw11-20 a Vulpix: no TCG Live id rather than the wrong card's
        with self.assertRaises(ValueError):
            tcg.tcglive_id("bw11-RC20")
        with mock.patch.object(tcg, "TCGLIVE", "x"), self.assertWarns(UserWarning):
            self.assertFalse(tcg._tcglive_scan("bw11-RC20", None))

    def test_no_extract_means_no_front(self):
        with mock.patch.object(tcg, "TCGLIVE", None):
            self.assertIsNone(tcg.tcglive_front("swsh6-99"))


class ReminderTextItalics(unittest.TestCase):
    def test_parentheses_are_italic(self):
        out = ts.words("Heal 30. (Don't apply Weakness.) Then draw.")
        faces = {w: f for w, f in out}
        self.assertEqual(faces["Heal"], ts.MEDIUM)
        self.assertEqual(faces["(Don't"], ts.MEDIUM_ITALIC)
        self.assertEqual(faces["Weakness.)"], ts.MEDIUM_ITALIC)
        self.assertEqual(faces["Then"], ts.MEDIUM)

    def test_runs_merge_same_face(self):
        runs = ts.runs_of([("a", ts.MEDIUM), ("b", ts.MEDIUM), ("(c)", ts.MEDIUM_ITALIC)])
        self.assertEqual(runs, [("a b ", ts.MEDIUM), ("(c)", ts.MEDIUM_ITALIC)])


def fake_card(**over):
    base = {"id": "swsh6-99", "name": "Galarian Slowking V", "category": "Pokemon", "stage": "Basic",
            "types": ["Darkness"], "hp": 220, "localId": "099", "set": {"id": "swsh6"},
            "attacks": [{"name": "Word of Ruin", "effect": "The opponent's Pokémon is Knocked Out.", "cost": ["Darkness"]}],
            "retreat": 3, "illustrator": "Mitsuhiro Arita", "regulationMark": "E"}
    base.update(over)
    return base


SET = {"cardCount": {"official": 198}, "abbreviation": {"official": "CRE"}, "releaseDate": "2021-06-18"}


class ReadCard(unittest.TestCase):
    def read(self, **over):
        with mock.patch.object(tcg, "card", return_value=fake_card(**over)), \
             mock.patch.object(tcg, "set_info", return_value=SET):
            return compose.read_card("swsh6-99")

    def test_fields(self):
        c = self.read()
        self.assertEqual((c["prefix"], c["name"], c["number"], c["set_code"], c["year"]),
                         ("Galarian", "Slowking", "099/198", "CRE", "2021"))
        self.assertIn("’", c["attacks"][0]["effect"])      # printed apostrophe

    def test_rejects_vmax(self):
        with self.assertRaises(SystemExit):
            self.read(name="Galarian Slowking VMAX", stage="VMAX")

    def test_rejects_type_without_sv_frame(self):
        with self.assertRaises(SystemExit):
            self.read(types=["Fairy"])


class TextDetection(unittest.TestCase):
    def test_finds_keylined_white_text_and_not_plain_art(self):
        rng = np.random.default_rng(0)
        img = Image.fromarray((rng.uniform(70, 160, (1024, 733, 3))).astype(np.uint8))
        d = ImageDraw.Draw(img)
        f = ImageFont.load_default(size=26)
        d.text((60, 700), "Discard a card from your hand. Then draw.", font=f, fill=(255, 255, 255),
               stroke_width=2, stroke_fill=(0, 0, 0))
        d.ellipse([400, 560, 470, 630], fill=(240, 240, 240))       # bright art blob with no keyline
        bands, badges, glyphs = swsh.find_text(np.asarray(img).astype(np.float32))
        self.assertTrue(any(b.y0 <= 712 <= b.y1 for b in bands))
        self.assertFalse(any(b.y0 <= 595 <= b.y1 for b in bands))
        self.assertFalse(badges)
        self.assertTrue(glyphs[705:725, 80:300].any())


class VGradient(unittest.TestCase):
    def test_a_new_type_swaps_the_gradients_colour_and_keeps_the_art(self):
        """swsh6-99 Galarian Slowking V (Darkness) made Fire: the teal behind its text becomes the Fire V's red, row by
        row in the frame's share, over the same art."""
        rng = np.random.default_rng(0)
        under = rng.uniform(0, 255, (1024, 733, 3)).astype(np.float32)
        share = swsh.gradient_share()[:, None, None]
        dark, fire = swsh.gradient_colour("Darkness"), swsh.gradient_colour("Fire")
        art = np.dstack([under * (1 - share) + dark * share, np.full((1024, 733), 255, np.float32)])
        out = swsh.retint(art, "Darkness", "Fire")
        np.testing.assert_allclose(out[..., :3], under * (1 - share) + fire * share, atol=1e-3)
        np.testing.assert_array_equal(out[:700], art[:700])                       # above the gradient: as it was
        np.testing.assert_allclose(out[1000, 300, :3], fire, atol=1e-3)            # under the row band: all Fire
        np.testing.assert_array_equal(out[..., 3], art[..., 3])

    def test_the_ramp_runs_from_the_texts_middle_to_the_row_band(self):
        share = swsh.gradient_share(shift=0)
        self.assertEqual(share[swsh.GRADIENT_TOP], 0)
        self.assertEqual(share[swsh.GRADIENT_BOTTOM], 1)
        self.assertTrue((np.diff(share) >= 0).all())
        self.assertEqual(swsh.gradient_share()[swsh.GRADIENT_TOP + swsh.SHIFT_DOWN], 0)   # clean's art is moved down


if __name__ == "__main__":
    unittest.main()
