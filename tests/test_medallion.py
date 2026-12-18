"""A Trainer's Pokemon's medallion (medallion.py): found on a print, its shape read with other prints of the same
portrait, taken off a plate; the "medallion" edit (edit.py), how a push reads it (export.card_options) and where the
edits start (modern.print_of). No network, scans or fonts: the ring and the prints are synthetic."""
import unittest
from unittest import mock

import numpy as np

from svrestyle import edit, export, medallion, modern, tcg

H, W = 1024, 733


def noise(seed=0):
    return np.random.default_rng(seed).uniform(0, 255, (H, W, 3)).astype(np.float32)


def ring_look():
    """A look whose ring is an annulus round CENTRE, open at the top (the head covers it there), grey stripes."""
    yy, xx = np.mgrid[:H, :W]
    cx, cy = medallion.CENTRE
    r = np.hypot(xx - cx, yy - cy)
    ring = (r > 40) & (r < 52) & (yy > cy - 38)
    rgb = np.zeros((H, W, 3), np.float32)
    rgb[ring] = (np.sin(xx[ring] / 3.0) * 60 + 150)[:, None]
    return {"ring": ring, "rgb": rgb}


class Names(unittest.TestCase):
    def test_trainer_of(self):
        self.assertEqual(medallion.trainer_of("Team Rocket's Mewtwo ex"), "Team Rocket")
        self.assertEqual(medallion.trainer_of("N's Zekrom"), "N")
        self.assertEqual(medallion.trainer_of("Iono’s Bellibolt ex"), "Iono")
        self.assertIsNone(medallion.trainer_of("Metagross ex"))
        self.assertIsNone(medallion.trainer_of(None))

    def test_keeps_unless_the_edits_take_it_off(self):
        self.assertTrue(medallion.keeps({}))
        self.assertTrue(medallion.keeps({"medallion": True}))
        self.assertFalse(medallion.keeps({"medallion": False}))

    def test_off_takes_it_off_only_a_card_that_says_so(self):
        rgba, clean = np.ones((H, W, 4), np.float32), np.zeros((H, W, 4), np.float32)
        with mock.patch.object(medallion, "carries", return_value=True), \
                mock.patch.object(medallion, "taken_off", return_value=clean) as taken:
            self.assertIs(medallion.off(rgba, "sv10-145", {"medallion": True}), rgba)
            self.assertIs(medallion.off(rgba, "sv10-145", {}), rgba)
            self.assertIs(medallion.off(rgba, "sv10-145", {"medallion": False}), clean)
            taken.assert_called_once_with("sv10-145", rgba)
        with mock.patch.object(medallion, "carries", return_value=False):
            self.assertIs(medallion.off(rgba, "sv10-230", {"medallion": False}), rgba)


class MedallionEdit(unittest.TestCase):
    CARD = {"id": "sv10-145", "family": "ex", "type": "Metal", "prefix": "", "name": "Steven's Metagross", "hp": "340",
            "stage": 2, "evolves_from": "Steven's Metang", "portrait": "", "abilities": [], "attacks": [],
            "weakness": None, "resistance": None, "retreat": 3, "illustrator": "", "medallion": True}

    def test_editable_apply_and_changes(self):
        card = self.CARD
        self.assertIs(edit.editable(card)["medallion"], True)
        bare = edit.apply(card, {"medallion": False})
        self.assertIs(bare["medallion"], False)
        self.assertEqual(edit.changes(card, bare), ["Trainer's medallion: taken off"])
        self.assertEqual(edit.changes(bare, card), ["Trainer's medallion: kept"])
        self.assertEqual(edit.changes(card, edit.apply(card, {"medallion": True})), [])
        with self.assertRaises(ValueError):
            edit.apply(card, {"medallion": "no"})

    def test_a_card_without_one_leaves_it(self):
        plain = {k: v for k, v in self.CARD.items() if k != "medallion"}
        self.assertNotIn("medallion", edit.apply(plain, {"medallion": False}))
        self.assertNotIn("medallion", edit.editable(plain))


class MedallionPush(unittest.TestCase):
    def test_a_kept_medallion_reads_as_a_card_pushed_before_it_could_come_off(self):
        old = {"edits": {"hp": "340"}, "style": "hybrid", "attacks": True, "foil": True}
        self.assertTrue(export.same_options(old, {"id": "sv10-145", "edits": {"hp": "340", "medallion": True},
                                                  "foil": True}))
        self.assertFalse(export.same_options(old, {"id": "sv10-145", "edits": {"hp": "340", "medallion": False},
                                                   "foil": True}))


class Find(unittest.TestCase):
    def setUp(self):
        self.look = ring_look()
        patcher = mock.patch.object(medallion, "look", return_value=self.look)
        patcher.start()
        self.addCleanup(patcher.stop)
        medallion._hull.cache_clear()
        self.addCleanup(medallion._hull.cache_clear)

    def stamp(self, rgb, dx, dy):
        ring = medallion._shift(self.look["ring"].astype(np.uint8)[..., None], dx, dy)[..., 0] > 0
        rgb[ring] = medallion._shift(self.look["rgb"], dx, dy)[ring]
        return rgb

    def test_finds_where_its_ring_lies(self):
        self.assertEqual(medallion.find(self.stamp(noise(), 0, 0)), (0, 0))
        self.assertEqual(medallion.find(self.stamp(noise(1), 1, -2)), (1, -2))
        self.assertIsNone(medallion.find(noise(2)))

    def test_the_hull_holds_the_portrait_inside_the_ring(self):
        hull = medallion._hull(0, 0)
        cx, cy = medallion.CENTRE
        self.assertTrue(hull[cy, cx] and hull[cy + 45, cx])
        self.assertFalse(hull[cy - 60, cx])


class Shape(unittest.TestCase):
    """An ex print: the head (shared with the peers) above the ring is the medallion's, the art round it (not shared)
    is not, and below the window's foot only the ring is, whatever the peers share there."""

    def test_what_the_peers_share_joined_to_the_ring(self):
        look = ring_look()
        cx, cy = medallion.CENTRE
        rgb = noise(3)
        head = np.zeros((H, W), bool)
        head[cy - 90:cy - 30, cx - 30:cx + 30] = True          # the head above the ring
        inside = medallion._disc(cx, cy, 40)                    # the portrait in the ring
        panel = np.zeros((H, W), bool)
        panel[cy + 30:cy + 40, cx - 110:cx - 70] = True         # a panel the peers print in its colours too
        peers = []
        for seed in (4, 5, 6):
            other = noise(seed)
            for m in (head, inside, panel):
                other[m] = rgb[m]
            other[look["ring"]] = rgb[look["ring"]]
            peers.append(other)
        lower = np.zeros((H, W), bool)                          # joins the panel to the ring for the peers
        lower[cy + 30:cy + 34, cx - 70:cx - 40] = True
        for other in peers:
            other[lower] = rgb[lower]
        with mock.patch.object(medallion, "look", return_value=look), \
                mock.patch.object(medallion, "peers", return_value=peers), \
                mock.patch.object(tcg, "card", return_value={"name": "Steven's Metagross ex", "types": ["Metal"]}):
            medallion._hull.cache_clear()
            shape = medallion._shape("sv10-145", rgb, (0, 0))
        medallion._hull.cache_clear()
        self.assertTrue(shape[head].all() and shape[inside].all())
        self.assertFalse(shape[panel].any())
        self.assertFalse(shape[cy - 150, cx] or shape[cy - 60, cx - 80])


class Candidates(unittest.TestCase):
    def test_own_set_first_secret_rares_and_other_trainers_left_out(self):
        sets = {"sv10": {"cardCount": {"official": 182}, "cards": [
                    {"id": "sv10-083", "localId": "083", "name": "Steven's Baltoy"},
                    {"id": "sv10-145", "localId": "145", "name": "Steven's Metagross ex"},
                    {"id": "sv10-104", "localId": "104", "name": "Cynthia's Garchomp ex"},
                    {"id": "sv10-236", "localId": "236", "name": "Steven's Metagross ex"}]},
                "svp": {"cardCount": {"official": 0}, "cards": [
                    {"id": "svp-207", "localId": "207", "name": "Steven's Beldum"}]},
                "swsh1": {"cardCount": {"official": 202}, "cards": [
                    {"id": "swsh1-1", "localId": "1", "name": "Steven's Something"}]}}
        with mock.patch.object(tcg, "sets", return_value=[{"id": "svp"}, {"id": "sv10"}, {"id": "swsh1"}]), \
                mock.patch.object(tcg, "set_info", side_effect=lambda s: sets[s]):
            self.assertEqual(list(medallion.candidates("sv10-145", "Steven")), ["sv10-083", "svp-207"])


class PlateOff(unittest.TestCase):
    def test_the_frame_beside_it_under_its_frame_part_the_flat_plate_round_it_under_its_art_part(self):
        hole = np.zeros((H, W), bool)
        hole[400:500, 600:700] = True
        frame = hole.copy()
        frame[:450] = False                                      # the frame below y 450, the art window above
        framed = np.zeros((H, W), bool)
        framed[450:] = True
        framed &= ~hole
        plate = np.zeros((H, W), np.float32)                     # the art window: no foil
        plate[450:, :650] = 180                                  # the frame: the panel's foil left, the border's right
        plate[450:, 650:] = 255
        plate[400:500, 600:700] = 90                             # the medallion's cut-out and dim ring
        with mock.patch.object(medallion, "hole", return_value=hole),                 mock.patch.object(medallion, "_frame_parts", return_value=(frame, framed, (650, 450))):
            out = medallion.plate_off(plate, "sv10-143")
        self.assertTrue((out[450:500, 600:650] == 180).all() and (out[450:500, 650:700] == 255).all())
        self.assertTrue((out[400:450, 600:700] == 0).all())
        self.assertTrue((out[:400] == plate[:400]).all())

    def test_a_card_without_one_keeps_its_plate(self):
        plate = np.zeros((H, W), np.float32)
        with mock.patch.object(medallion, "hole", return_value=None):
            self.assertIs(medallion.plate_off(plate, "sv10-230"), plate)


class PrintOf(unittest.TestCase):
    def test_the_edits_start_from_the_print_without_it(self):
        scan, clean = np.ones((H, W, 4), np.float32), np.zeros((H, W, 4), np.float32)
        original = {"family": "regular", "type": "Metal", "medallion": True}
        card = dict(original, medallion=False)
        with mock.patch.object(tcg, "scan", return_value=scan), \
                mock.patch.object(medallion, "carries", return_value=True), \
                mock.patch.object(medallion, "taken_off", return_value=clean):
            self.assertIs(modern.print_of("sv10-143", original, original)[0], scan)
            out, printed_as = modern.print_of("sv10-143", original, card)
        self.assertIs(out, clean)
        self.assertIs(printed_as, original)


if __name__ == "__main__":
    unittest.main()
