"""What makes the editor quick, and that none of it changes an answer: text and shapes drawn only where they lie
(typeset.stamp, coverage), answers kept while what they were made from stays as it is (cache.Recent, files known by
their time and size, read()'s cards, a set's kept files), renders nobody waits for left unmade, and what the browser
may keep. No network, model or fonts.
Run: python -m unittest discover tests"""
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from svrestyle import cache, export, gui, imaging, layers, megaretype
from svrestyle import typeset as ts

H, W = ts.H, ts.W


def old(path, seconds=60):
    """Makes the file `seconds` old: what is read of a file just written is not kept (cache.settled)."""
    then = time.time() - seconds
    os.utime(path, (then, then))


def blob(seed, y0, y1, x0, x1):
    cov = np.zeros((H, W), np.float32)
    cov[y0:y1, x0:x1] = np.random.default_rng(seed).random((y1 - y0, x1 - x0), np.float32)
    return cov


class Stamp(unittest.TestCase):
    """stamp works on the rows and columns its coverage reaches: the canvas and the layers come out as when it
    worked on all of it (_stamp)."""

    def both(self, cov, fill, edge=None, channels=4):
        base = (np.random.default_rng(1).random((H, W, channels), np.float32) * 255).astype(np.float32)
        out = []
        for stamp in (ts._stamp, ts.stamp):
            canvas = base.copy()
            with layers.recording() as drawn, layers.kind("text"):
                stamp(canvas, cov, fill, edge)
            out.append((canvas, drawn))
        return out

    def assertSame(self, cov, fill, edge=None, channels=4):
        (a, da), (b, db) = self.both(cov, fill, edge, channels)
        self.assertTrue(np.array_equal(a, b), "the canvas differs")
        self.assertEqual(set(da), set(db))
        for k in da:
            self.assertTrue(np.array_equal(da[k], db[k]), f"the {k} layer differs")

    def test_a_colour_a_keyline_and_fills_of_every_shape(self):
        cov = blob(2, 300, 340, 100, 420)
        picture = np.random.default_rng(3).random((H, W, 3)) * 255
        self.assertSame(cov, [20, 30, 40])
        self.assertSame(cov, (255, 255, 255), edge=([0, 0, 0], 1.5, 0.85))
        self.assertSame(cov, picture, edge=(picture[::-1], 3.4, 1.0), channels=3)
        self.assertSame(cov, picture[:1].astype(np.float32))            # a colour per column
        self.assertSame(cov, picture[:, :1])                            # a colour per row

    def test_at_the_card_s_edges_and_all_of_it_and_none_of_it(self):
        edge = ([255, 255, 255], 2, 0.7)
        corner = np.zeros((H, W), np.float32)
        corner[:3, :5] = corner[-2:, -4:] = 0.8
        self.assertSame(corner, [1, 2, 3], edge)
        self.assertSame(np.random.default_rng(4).random((H, W), np.float32), [9, 9, 9], edge)
        self.assertSame(np.zeros((H, W), np.float32), [9, 9, 9])
        self.assertSame(np.zeros((H, W), np.float32), [9, 9, 9], edge)

    def test_a_small_canvas_and_a_map_that_is_no_coverage(self):
        cov = np.zeros((40, 60), np.float32)
        cov[10:20, 5:30] = 0.5
        made = []
        for stamp in (ts._stamp, ts.stamp):
            canvas = np.full((40, 60, 3), 100, np.float32)
            stamp(canvas, cov, [0, 0, 0], ([255, 0, 0], 1, 1.0))
            self.assertEqual(float(canvas[15, 10, 0]), 88.75)        # the red keyline at half, then the black at half
            self.assertEqual(float(canvas[5, 10, 0]), 100.0)
            made.append(canvas)
        self.assertTrue(np.array_equal(*made))
        signed = blob(5, 500, 520, 50, 90) - 0.5                     # negative values: its keyline over the whole map
        self.assertSame(signed, [5, 5, 5], ([0, 0, 0], 2, 0.5))

    def test_extent(self):
        self.assertIsNone(ts.extent(np.zeros((8, 9), np.float32)))
        cov = np.zeros((8, 9), np.float32)
        cov[2, 3] = cov[5, 7] = 1
        self.assertEqual(ts.extent(cov), (2, 6, 3, 8))


class Maps(unittest.TestCase):
    """Boxes, stars and lines of text are made once and kept as the part that is not zero: each answer is the map
    as made, and its own array."""

    def test_a_box_and_a_star_come_back_as_made(self):
        ts._maps.clear()
        for make, made, args in ((ts.rounded_box, ts._rounded_box, (44.5, 960.5, 62.5, 987.5, 3)),
                                 (ts.star, ts._star, (300.2, 512.7, 7.6, 3.1))):
            first, again = make(*args), make(*args)
            self.assertTrue(np.array_equal(first, made(*args)))
            self.assertTrue(np.array_equal(first, again))
            self.assertIsNot(first, again)
            first[:] = 7                                             # a caller's own to change
            self.assertTrue(np.array_equal(make(*args), again))

    def test_kept_within_its_budget_and_made_once(self):
        maps = ts._Maps(budget=3 * 100 * 100 * 4)
        calls = []

        def make(n):
            calls.append(n)
            out = np.zeros((H, W), np.float32)
            out[n:n + 100, 0:100] = 1
            return out
        for n in (0, 1, 2, 0, 1, 2):
            maps.get(("m", n), lambda n=n: make(n))
        self.assertEqual(calls, [0, 1, 2])
        maps.get(("m", 3), lambda: make(3))                          # past the budget: the oldest goes
        maps.get(("m", 0), lambda: make(0))
        self.assertEqual(calls, [0, 1, 2, 3, 0])
        self.assertTrue(np.array_equal(maps.get(("empty",), lambda: np.zeros((H, W), np.float32)), np.zeros((H, W))))
        self.assertTrue(np.array_equal(maps.get(("empty",), lambda: 1 / 0), np.zeros((H, W))))
        self.assertEqual(maps.get(("unhashable", []), lambda: "made"), "made")


class Kept(unittest.TestCase):
    def test_recent_keeps_its_budget_and_the_last_asked_for(self):
        r = cache.Recent(30)
        for k in "abc":
            r.put(k, k.upper(), 10)
        self.assertEqual(r.get("a"), "A")                            # asked for: now the newest
        r.put("d", "D", 10)
        self.assertEqual([r.get(k) for k in "abcd"], ["A", None, "C", "D"])
        r.put("big", "BIG", 500)                                     # over the budget by itself: kept alone
        self.assertEqual((r.get("big"), r.get("a")), ("BIG", None))
        r.clear()
        self.assertIsNone(r.get("big"))

    def test_digest_goes_by_contents_shape_and_type(self):
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        self.assertEqual(cache.digest(a, "x", 3), cache.digest(a.copy(), "x", 3))
        self.assertEqual(cache.digest(a[:, ::2]), cache.digest(np.ascontiguousarray(a[:, ::2])))
        self.assertNotEqual(cache.digest(a), cache.digest(a.reshape(4, 3)))
        self.assertNotEqual(cache.digest(a), cache.digest(a.astype(np.float64)))
        self.assertNotEqual(cache.digest(a, 1), cache.digest(a, 2))

    def test_a_picture_is_read_again_when_its_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "a.png"
            Image.new("RGBA", (5, 4), (10, 20, 30, 255)).save(f)
            old(f)
            first = imaging.load_rgba(f)
            with mock.patch.object(Image, "open", side_effect=AssertionError("read again")):
                again = imaging.load_rgba(f)
            self.assertTrue(np.array_equal(first, again))
            self.assertEqual((first.dtype, first.shape), (np.float32, (4, 5, 4)))
            first[:] = 0                                             # a caller's own to change
            self.assertEqual(float(imaging.load_rgba(f)[0, 0, 0]), 10.0)
            Image.new("RGBA", (5, 4), (99, 20, 30, 255)).save(f)     # the same size on disk, another time
            self.assertEqual(float(imaging.load_rgba(f)[0, 0, 0]), 99.0)
            Image.new("RGBA", (5, 4), (42, 20, 30, 255)).save(f)     # written a moment ago: read, not kept
            self.assertEqual(float(imaging.load_rgba(f)[0, 0, 0]), 42.0)

    def test_a_record_is_parsed_from_what_was_read_until_its_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "card.json"
            f.write_text('{"id": "x1-1", "hp": 60}', encoding="utf-8")
            old(f)
            first = cache.fetch_json("http://nowhere.invalid/x", f)
            first["hp"] = 0                                          # a caller's own to change
            with mock.patch.object(Path, "read_text", side_effect=AssertionError("read again")):
                self.assertEqual(cache.fetch_json("http://nowhere.invalid/x", f)["hp"], 60)
            f.write_text('{"id": "x1-1", "hp": 70}', encoding="utf-8")
            self.assertEqual(cache.fetch_json("http://nowhere.invalid/x", f)["hp"], 70)


class Reads(unittest.TestCase):
    """read() keeps a card's answer while the files it was read from stay as they are."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "data").mkdir()
        self.record = self.root / "data" / "zz1-1.json"
        self.record.write_text("{}", encoding="utf-8")
        old(self.record)
        self.calls = []
        gui._reads.clear()
        for p in (mock.patch.object(cache, "CACHE", self.root), mock.patch.object(cache, "SOURCE", ""),
                  mock.patch.object(gui, "_read", side_effect=self.fake_read)):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(gui._reads.clear)

    def fake_read(self, card_id):
        self.calls.append(card_id)
        warnings.warn(f"{card_id}: its kind guessed")
        return "me", {"id": card_id, "name": "Pidgey", "attacks": [{"name": "Gust"}], "n": len(self.calls)}

    def read(self, card_id="zz1-1"):
        with warnings.catch_warnings():              # (nobody records: the read's warnings are printed, here not)
            warnings.simplefilter("ignore")
            return gui.read(card_id)

    def test_read_once_and_each_answer_its_own(self):
        layout, first = self.read()
        first["attacks"].append("mine")
        layout2, again = self.read()
        self.assertEqual((layout, layout2, self.calls), ("me", "me", ["zz1-1"]))
        self.assertEqual(again["attacks"], [{"name": "Gust"}])
        again["name"] = "changed"
        self.assertEqual(self.read()[1]["name"], "Pidgey")

    def test_read_again_when_a_file_changes_or_the_answer_is_old(self):
        self.read()
        self.record.write_text('{"a": 1}', encoding="utf-8")
        old(self.record, 30)
        self.assertEqual(self.read()[1]["n"], 2)
        (self.root / "scans").mkdir()
        Image.new("RGBA", (2, 2)).save(self.root / "scans" / "zz1-1.png")      # its scan arrived
        old(self.root / "scans" / "zz1-1.png")
        self.assertEqual(self.read()[1]["n"], 3)
        self.assertEqual(self.read()[1]["n"], 3)
        gui._reads["zz1-1"]["until"] = time.monotonic() - 1
        self.assertEqual(self.read()[1]["n"], 4)

    def test_a_card_with_no_record_in_the_cache_and_a_record_just_written_are_read_each_time(self):
        self.read("zz1-2")
        self.read("zz1-2")
        self.assertEqual(self.calls, ["zz1-2", "zz1-2"])
        self.record.write_text('{"new": true}', encoding="utf-8")   # (written now)
        self.read()
        self.read()
        self.assertEqual(self.calls[2:], ["zz1-1", "zz1-1"])

    def test_whoever_records_warnings_gets_the_read_s_with_a_kept_answer_too(self):
        self.read()                                                  # kept, its warnings not known
        for _ in range(2):                                           # a render, a set's build: they record
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertIs(cache.recording(), caught)
                gui.read("zz1-1")
                self.assertEqual([str(w.message) for w in caught], ["zz1-1: its kind guessed"])
        self.assertEqual(self.calls, ["zz1-1", "zz1-1"], "read once more to learn its warnings, then kept")
        self.assertIsNone(cache.recording())
        self.read()                                                  # nobody records: the kept answer stands in
        self.assertEqual(len(self.calls), 2)

    def test_nothing_is_kept_when_it_cannot_be_told_who_records(self):
        with mock.patch.object(cache, "recording", return_value=False):
            self.read()
            self.read()
        self.assertEqual(self.calls, ["zz1-1", "zz1-1"])

    def test_card_changes_is_kept_with_the_read(self):
        gui._changes.clear()
        with mock.patch.object(gui, "_card_changes", side_effect=lambda *a: ("Pidgey", [f"call {len(self.calls)}"])) as c, \
                warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.read()
            first = gui.card_changes("zz1-1", {"hp": "70"})
            first[1].append("mine")
            self.assertEqual(gui.card_changes("zz1-1", {"hp": "70"}), ("Pidgey", ["call 1"]))
            self.assertEqual(c.call_count, 1)
            gui.card_changes("zz1-1", {"hp": "80"})                  # other edits
            gui.card_changes("zz1-1", {"hp": "70"}, "panel")         # another style
            self.assertEqual(c.call_count, 3)
            self.record.write_text('{"a": 2}', encoding="utf-8")     # the card's record changed: read and asked again
            old(self.record, 40)
            self.read()
            gui.card_changes("zz1-1", {"hp": "70"})
            self.assertEqual(c.call_count, 4)
        def changes(card_id, *a):                    # as the real one: it reads the card
            gui.read(card_id)
            return "Pidgey", []
        with mock.patch.object(gui, "_card_changes", side_effect=changes) as c, \
                warnings.catch_warnings(record=True) as caught:      # a set's build records what the reads warn
            warnings.simplefilter("always")
            gui.card_changes("zz1-1", {"hp": "70"})                  # read again, to learn its warnings
            del caught[:]
            self.assertEqual(gui.card_changes("zz1-1", {"hp": "70"}), ("Pidgey", []))
            self.assertEqual(c.call_count, 1)
            self.assertEqual([str(w.message) for w in caught], ["zz1-1: its kind guessed"], "given again")

    def test_a_card_read_again_that_reads_the_same_keeps_its_number(self):
        with mock.patch.object(gui, "_read", side_effect=lambda i: ("me", {"id": i, "name": "Pidgey"})) as r:
            self.read()
            first = gui._reads["zz1-1"]["serial"]
            with warnings.catch_warnings(record=True):               # somebody records: read again for its warnings
                gui.read("zz1-1")
            kept = gui._reads["zz1-1"]
            self.assertEqual((r.call_count, kept["serial"], kept["warnings"]), (2, first, []))


class Inks(unittest.TestCase):
    """modern.ink_in looks at its box of the print alone, and keeps its answer by those pixels."""

    def test_kept_by_the_pixels_of_its_box(self):
        from svrestyle import modern
        modern._inks.clear()
        scan = np.full((H, W, 4), 200, np.float32)
        scan[400:420, 100:300, :3] = 20                              # a line of ink
        box = (60, 380, 680, 600)
        first = modern.ink_in(scan, box)
        self.assertTrue(first[410, 200] and not first[500, 200] and not first[100, 100])
        with mock.patch.object(modern.cv2, "medianBlur", side_effect=AssertionError("found again")):
            again = modern.ink_in(scan, box)
            scan[50:60, 50:60, :3] = 0                               # outside the box: the same answer
            self.assertTrue(np.array_equal(modern.ink_in(scan, box), first))
        self.assertTrue(np.array_equal(first, again))
        self.assertIsNot(first, again)
        scan[500:520, 100:300, :3] = 20                              # another line in the box: found
        self.assertTrue(modern.ink_in(scan, box)[510, 200])
        self.assertFalse(np.array_equal(modern.ink_in(scan, box, holes=False), first))


try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "needs torch")
class Fills(unittest.TestCase):
    """LaMa's fills are kept by picture and hole: in memory, and the real model's in the cache folder."""

    def setUp(self):
        from svrestyle import inpaint
        self.inpaint = inpaint
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.calls = 0
        model = self.model                           # (one object: the model read is told by being it)
        for p in (mock.patch.object(cache, "CACHE", Path(self._tmp.name)), mock.patch.object(cache, "SOURCE", ""),
                  mock.patch.object(inpaint, "_model", model), mock.patch.object(inpaint, "_real", model)):
            p.start()
            self.addCleanup(p.stop)
        inpaint._recent.clear()
        self.addCleanup(inpaint._recent.clear)
        self.picture = (np.random.default_rng(3).random((24, 32, 4), np.float32) * 255).astype(np.float32)
        self.hole = np.zeros((24, 32), bool)
        self.hole[5:9, 4:20] = True

    def model(self, img, msk):
        self.calls += 1
        return torch.full_like(img, 0.4)             # every pixel 102

    def test_a_fill_comes_back_from_memory_then_from_the_folder(self):
        first = self.inpaint.inpaint(self.picture, self.hole)
        self.assertTrue((first[self.hole, :3] == 102).all())
        self.assertTrue(np.array_equal(first[~self.hole], self.picture[~self.hole]))
        self.assertTrue(np.array_equal(first[..., 3], self.picture[..., 3]))
        again = self.inpaint.inpaint(self.picture, self.hole)
        self.inpaint._recent.clear()                                 # as after the editor is started again
        later = self.inpaint.inpaint(self.picture, self.hole)
        self.assertEqual(self.calls, 1)
        self.assertTrue(np.array_equal(first, again) and np.array_equal(first, later))
        self.assertEqual(len(list((Path(self._tmp.name) / "fills").glob("lama-*.npy"))), 1)
        other = self.hole.copy()
        other[20, 20] = True                                         # another hole: filled
        self.inpaint.inpaint(self.picture, other)
        self.assertEqual(self.calls, 2)

    def test_a_model_standing_in_keeps_nothing_in_the_folder(self):
        with mock.patch.object(self.inpaint, "_real", object()):
            self.inpaint.inpaint(self.picture, self.hole)
            self.inpaint._recent.clear()
            self.inpaint.inpaint(self.picture, self.hole)
        self.assertEqual(self.calls, 2)
        self.assertFalse((Path(self._tmp.name) / "fills").exists() and any((Path(self._tmp.name) / "fills").iterdir()))

    def test_a_file_that_is_not_this_hole_s_fill_is_not_used(self):
        self.inpaint.inpaint(self.picture, self.hole)
        (file,) = (Path(self._tmp.name) / "fills").glob("lama-*.npy")
        np.save(file, np.zeros((3, 3), np.uint8))                    # cut short, or another shape
        self.inpaint._recent.clear()
        out = self.inpaint.inpaint(self.picture, self.hole)
        self.assertEqual(self.calls, 2)
        self.assertTrue((out[self.hole, :3] == 102).all())


class Renders(unittest.TestCase):
    def test_a_render_the_page_no_longer_waits_for_is_not_made(self):
        first = gui.newest_render("page-1", 4)
        self.assertFalse(first())
        second = gui.newest_render("page-1", 5)
        self.assertTrue(first())
        self.assertFalse(second())
        self.assertFalse(gui.newest_render("page-2", 1)())           # another page's count is its own
        self.assertIsNone(gui.newest_render(None, 3))
        self.assertIsNone(gui.newest_render("page-1", "3"))
        gui._renders.clear()
        with mock.patch.object(gui, "read", side_effect=AssertionError("made anyway")):
            with self.assertRaises(gui.Superseded):
                gui.render("swsh3-88", {"hp": "190"}, stale=first)

    def test_a_render_made_meanwhile_is_taken(self):
        gui._renders.clear()
        key = json.dumps(["swsh3-88", None, "hybrid", True, False], sort_keys=True, ensure_ascii=False)
        made = gui.Render(b"png", [], "me")

        def arrive(*a, **k):                         # as if another request made it while this one waited its turn
            gui._renders[key] = made
            return True
        with mock.patch.object(gui, "_render_lock") as lock, \
                mock.patch.object(gui, "read", side_effect=AssertionError("made twice")):
            lock.__enter__.side_effect = arrive
            self.assertIs(gui.render("swsh3-88"), made)
        gui._renders.clear()

    def test_the_tag_names_the_answer_and_the_run(self):
        a, b = gui.Render(b"one", [], "me"), gui.Render(b"two", [], "me")
        self.assertEqual(gui.render_tag(a), gui.render_tag(gui.Render(b"one", ["x"], "me")))
        self.assertNotEqual(gui.render_tag(a), gui.render_tag(b))
        self.assertTrue(gui.render_tag(a).startswith(gui.BOOT + "-"))


class Http(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = gui.make_server(0)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def test_the_page_is_sent_again_only_when_it_changed(self):
        status, headers, body = self.call("/")
        self.assertEqual((status, headers["Cache-Control"]), (200, "no-cache"))
        tag = headers["ETag"]
        status, headers, again = self.call("/", headers={"If-None-Match": tag})
        self.assertEqual((status, again, headers["ETag"]), (304, b"", tag))
        self.assertEqual(self.call("/", headers={"If-None-Match": f'"other", W/{tag}'})[0], 304)   # as a proxy sends it
        self.assertEqual(self.call("/", headers={"If-None-Match": '"other"'})[0], 200)

    def test_answers_of_the_moment_are_not_kept(self):
        status, headers, body = self.call("/api/meta")
        self.assertEqual((status, headers["Cache-Control"], headers["ETag"]), (200, "no-store", None))
        self.assertEqual(json.loads(body)["boot"], gui.BOOT)

    def test_an_icon_with_the_run_in_its_address_is_kept_for_good(self):
        gui.icon_png.cache_clear()
        with mock.patch.object(gui.meframe, "icon", return_value=((np.zeros((4, 4, 3)), np.ones((4, 4))), None)) as icon:
            status, headers, body = self.call(f"/api/icon/Fire.png?v={gui.BOOT}")
            self.assertEqual((status, headers["Cache-Control"]), (200, gui.FOREVER))
            self.assertEqual(body[:4], b"\x89PNG")
            status, headers, again = self.call("/api/icon/Fire.png")             # no run named: asked about each time
            self.assertEqual((status, headers["Cache-Control"], again), (200, "no-cache", body))
            self.assertEqual(self.call("/api/icon/Fire.png?v=another-run")[1]["Cache-Control"], "no-cache")
            self.assertEqual(self.call("/api/icon/Fire.png", headers={"If-None-Match": headers["ETag"]})[0], 304)
            self.assertEqual(icon.call_count, 1, "made once")
        gui.icon_png.cache_clear()

    def test_a_render_the_page_holds_is_not_sent_again(self):
        fake = gui.Render(b"\x89PNG fake", [], "me")
        with mock.patch.object(gui, "render", return_value=fake) as render, \
                mock.patch.object(gui, "card_changes", return_value=("Tyranitar", [])):
            status, _, body = self.call("/api/render", {"id": "swsh3-88"})
            data = json.loads(body)
            self.assertEqual((status, data["tag"]), (200, gui.render_tag(fake)))
            status, _, body = self.call("/api/render", {"id": "swsh3-88", "have": data["tag"]})
            self.assertEqual((status, json.loads(body)), (200, {"same": True, "tag": data["tag"]}))
            status, _, body = self.call("/api/render", {"id": "swsh3-88", "have": "an-older-run"})
            self.assertIn("png", json.loads(body))
            render.assert_called_with("swsh3-88", None, "hybrid", True, False)   # no page named: always made

    def test_a_superseded_render_answers_409(self):
        def render(card_id, edits=None, style="hybrid", attacks=True, holo=False, stale=None):
            if stale and stale():
                raise gui.Superseded("a newer render was asked for")
            return gui.Render(b"\x89PNG fake", [], "me")
        with mock.patch.object(gui, "render", side_effect=render), \
                mock.patch.object(gui, "card_changes", return_value=("Tyranitar", [])):
            self.assertEqual(self.call("/api/render", {"id": "swsh3-88", "client": "tab-a", "seq": 7})[0], 200)
            status, _, body = self.call("/api/render", {"id": "swsh3-88", "client": "tab-a", "seq": 6})
            self.assertEqual((status, json.loads(body)["superseded"]), (409, True))


class SetJobs(unittest.TestCase):
    """A look at a send that names the progress the page has waits for news of it."""

    def setUp(self):
        self.job = {"id": "j1", "kind": "push", "code": "HBW", "setId": "customhbw", "state": "running",
                    "phase": "rendering", "done": 0, "total": 3, "current": "", "started": time.time(), "ended": None,
                    "cancel": False, "result": None, "error": None, "pushed": None, "engine": None}
        gui._set_jobs["j1"] = self.job
        self.addCleanup(gui._set_jobs.pop, "j1", None)

    def test_answers_at_once_without_a_mark_or_with_an_old_one(self):
        start = time.monotonic()
        view = gui.set_job_progress("j1")
        self.assertEqual(gui.set_job_progress("j1", "an older mark")["mark"], view["mark"])
        self.assertLess(time.monotonic() - start, 0.5)

    def test_waits_for_the_next_step_and_no_longer_than_the_wait(self):
        mark = gui.set_job_progress("j1")["mark"]
        threading.Timer(0.15, lambda: self.job.update(done=1, current="swsh3-88")).start()
        start = time.monotonic()
        view = gui.set_job_progress("j1", mark, wait=5)
        self.assertEqual((view["done"], view["current"]), (1, "swsh3-88"))
        self.assertLess(time.monotonic() - start, 2)
        start = time.monotonic()
        self.assertEqual(gui.set_job_progress("j1", view["mark"], wait=0.2)["mark"], view["mark"])
        self.assertGreaterEqual(time.monotonic() - start, 0.15)

    def test_a_job_that_is_over_answers_at_once(self):
        mark = gui.set_job_progress("j1")["mark"]
        self.job.update(state="done")
        start = time.monotonic()
        self.assertEqual(gui.set_job_progress("j1", gui.set_job_progress("j1")["mark"], wait=5)["state"], "done")
        self.assertNotEqual(gui.set_job_progress("j1")["mark"], mark)
        self.assertLess(time.monotonic() - start, 0.5)


class KeptFiles(unittest.TestCase):
    """A push knows the files it keeps by their time and size: they are hashed once, and neither read nor written."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.set_dir = self.root / "customhbw"
        self.renders = []
        export._digests.clear()
        self.addCleanup(export._digests.clear)

    def push(self, ids, **extra):
        def render(card_id, edits=None, style="hybrid", attacks=True, foil=False):
            self.renders.append(card_id)
            buf = __import__("io").BytesIO()
            Image.new("RGBA", (733, 1024), (len(card_id) * 20 % 255, int(card_id[-1]) * 25, 90, 255)).save(buf, "PNG")
            return buf.getvalue(), [], "me", None
        card = {"type": "Fighting", "prefix": "", "name": "Larvitar", "hp": "60", "stage": 0, "evolves_from": "",
                "abilities": [], "attacks": [], "weakness": None, "resistance": None, "retreat": 1, "illustrator": "x"}
        return export.write_set_dir([{"id": i} for i in ids], "Wave", "HBW", self.root,
                                    read=lambda i: ("me", {**card, "id": i, "name": f"Larvitar {i[-1]}"}), render=render,
                                    apply=lambda c, e: c, changelog=lambda items, title: "# Wave", **extra)

    def age(self):
        for f in self.set_dir.rglob("*"):
            if f.is_file():
                old(f)

    def test_kept_files_are_hashed_once_and_left_alone(self):
        self.push(["swsh3-1", "swsh3-2"])
        self.age()
        times = {f: f.stat().st_mtime_ns for f in self.set_dir.rglob("*.webp")}
        again = self.push(["swsh3-1", "swsh3-2"])                    # reads and hashes them, this once
        self.assertEqual((again["rendered"], again["reused"], again["written"], again["unchanged"]), (0, 2, [], 6))
        with mock.patch.object(export, "_digest", side_effect=AssertionError("hashed again")), \
                mock.patch.object(export.Kept, "read", side_effect=AssertionError("read again")):
            kept = export._kept_cards(self.set_dir)
            self.assertEqual(sorted(kept), ["swsh3-1", "swsh3-2"])
            plan = export.plan_set([{"id": "swsh3-1"}, {"id": "swsh3-2"}], self.set_dir)
            self.assertEqual((plan["unchanged"], plan["changed"]), (2, []))
        self.assertEqual(times, {f: f.stat().st_mtime_ns for f in self.set_dir.rglob("*.webp")})
        whole = export.exported_cards(self.set_dir)                  # the bytes, for who asks for them
        self.assertEqual(whole["swsh3-1"][1], (self.set_dir / "001" / "high.webp").read_bytes())

    def test_a_file_changed_since_is_hashed_again_and_its_card_made_again(self):
        self.push(["swsh3-1", "swsh3-2"])
        self.age()
        export._kept_cards(self.set_dir)
        other = (self.set_dir / "002" / "high.webp").read_bytes()
        (self.set_dir / "001" / "high.webp").write_bytes(other + b" ")       # another size
        self.assertEqual(sorted(export._kept_cards(self.set_dir)), ["swsh3-2"])
        self.age()
        self.assertEqual(sorted(export._kept_cards(self.set_dir)), ["swsh3-2"])
        self.renders.clear()
        r = self.push(["swsh3-1", "swsh3-2"])
        self.assertEqual((r["rendered"], r["reused"], self.renders), (1, 1, ["swsh3-1"]))

    def test_a_file_written_a_moment_ago_is_not_gone_by(self):
        self.push(["swsh3-1"])                                       # (its files are new)
        low = self.set_dir / "001" / "low.webp"
        before = low.stat()
        swapped = bytes(reversed(low.read_bytes()))                  # the same size, and the clock may not have ticked
        low.write_bytes(swapped)
        os.utime(low, ns=(before.st_atime_ns, before.st_mtime_ns))   # the same time, to the tick
        self.assertEqual(export._kept_cards(self.set_dir), {}, "its images are not the ones its record names")

    def test_a_kept_card_that_takes_another_number_is_read_before_anything_is_written(self):
        self.push(["swsh3-1", "swsh3-2"])
        self.age()
        first, second = ((self.set_dir / n / "high.webp").read_bytes() for n in ("001", "002"))
        with mock.patch.object(export, "stable_numbers", return_value=["002", "001"]):     # the two swapped
            r = self.push(["swsh3-1", "swsh3-2"])
        self.assertEqual((r["rendered"], r["reused"]), (0, 2))
        self.assertEqual(((self.set_dir / "002" / "high.webp").read_bytes(),
                          (self.set_dir / "001" / "high.webp").read_bytes()), (first, second))


class FirstRenders(unittest.TestCase):
    """A card's first render is LaMa's fills: a render can answer with the card before a holofoil that needs one
    (staged), and a card set ahead (nobody waits) gives way to a render somebody waits for."""

    def tearDown(self):
        gui._mode.defer = gui._mode.ahead = False
        gui._mode.setting = 0
        gui._held_until = 0.0
        gui._queued = 0

    def test_a_fill_for_the_holofoil_is_not_waited_for_but_one_for_the_card_is(self):
        gui._before_fill()                                           # an ordinary render: every fill is made
        with gui._deferring():
            with gui._setting():
                gui._before_fill()                                   # setting the card itself: made
                with gui._setting():
                    gui._before_fill()
            with self.assertRaises(gui.FillNeeded):                  # the card is set: the holofoil's fill is left
                gui._before_fill()
        gui._before_fill()
        self.assertFalse(issubclass(gui.FillNeeded, Exception), "nothing takes it for a fill that failed")
        self.assertFalse(issubclass(gui.GaveWay, Exception))

    def test_a_card_set_ahead_gives_way_to_a_render_somebody_waits_for(self):
        gui._mode.ahead = True
        gui._before_fill()                                           # nobody waits: it goes on
        with gui._setting():
            pass
        gui._queue(1)                                                # a render waits its turn
        with self.assertRaises(gui.GaveWay):
            gui._before_fill()
        with self.assertRaises(gui.GaveWay):
            with gui._setting():
                self.fail("set on")
        gui._queue(-1)
        gui._before_fill()
        gui.hold_ahead(30)                                           # a page said somebody is at work
        with self.assertRaises(gui.GaveWay):
            gui._before_fill()
        gui._mode.ahead = False
        gui._before_fill()                                           # a render somebody waits for is not held

    def test_a_render_ahead_is_not_begun_while_somebody_is_at_work_and_does_not_count_as_waiting(self):
        gui._renders.clear()
        seen = []

        def read(card_id):
            seen.append((gui._queued, gui._mode.ahead))
            raise gui.UserError("far enough")
        with mock.patch.object(gui, "read", side_effect=read):
            with self.assertRaises(gui.UserError):
                gui.render("swsh3-88", ahead=True)
            self.assertEqual((seen, gui._queued, gui._mode.ahead), ([(0, True)], 0, False))
            with self.assertRaises(gui.UserError):
                gui.render("swsh3-88")
            self.assertEqual((seen[-1], gui._queued), ((0, False), 0), "counted only while it waits its turn")
            gui.hold_ahead(30)
            with self.assertRaises(gui.GaveWay):
                gui.render("swsh3-88", ahead=True)
            self.assertEqual(len(seen), 2)

    def test_a_render_waiting_its_turn_is_counted(self):
        gui._renders.clear()
        begun, go, counted = threading.Event(), threading.Event(), []

        def held():
            with gui._render_lock:
                begun.set()
                go.wait(5)
        holder = threading.Thread(target=held)
        holder.start()
        begun.wait(5)
        with mock.patch.object(gui, "read", side_effect=gui.UserError("far enough")):
            waiter = threading.Thread(target=lambda: self.assertRaises(gui.UserError, gui.render, "swsh3-88"))
            waiter.start()
            for _ in range(100):
                if gui._queued:
                    break
                time.sleep(0.01)
            counted.append(gui._queued)
            go.set()
            holder.join(5)
            waiter.join(5)
        self.assertEqual((counted, gui._queued), ([1], 0))


class FirstRendersHttp(Http):
    def test_the_card_comes_first_when_its_holofoil_needs_a_fill(self):
        card, full = gui.Render(b"\x89PNG card", [], "gx"), gui.Render(b"\x89PNG card", [], "gx", (
            {"front": "f.png", "base": {"shader": "s", "material": "m", "wp": "w.png"}, "reverse": None},
            {"f.png": b"f", "w.png": b"w"}, {"base": b"plate"}, "token"))
        calls = []

        def render(card_id, edits=None, style="hybrid", attacks=True, holo=False, **more):
            calls.append((holo, bool(getattr(gui._mode, "defer", False))))
            if holo and calls[-1][1]:
                raise gui.FillNeeded("the holofoil needs a fill")
            return full if holo else card
        with mock.patch.object(gui, "render", side_effect=render), \
                mock.patch.object(gui, "card_changes", return_value=("Mewtwo", [])), \
                mock.patch.object(gui.tcg, "TCGLIVE", "somewhere"):
            status, _, body = self.call("/api/render", {"id": "sm8-121", "foil": True, "staged": True})
            data = json.loads(body)
            self.assertEqual((status, data.get("foilPending"), "foil" in data), (200, True, False))
            self.assertEqual(calls, [(True, True), (False, False)], "the holofoil tried, then the card alone")
            status, _, body = self.call("/api/render", {"id": "sm8-121", "foil": True})        # the page asks again
            data = json.loads(body)
            self.assertEqual((status, "foilPending" in data, data["foil"]["base"]["shader"]), (200, False, "s"))
            self.assertEqual(calls[-1], (True, False), "now waited for")

    def test_a_holofoil_that_needs_no_fill_comes_with_the_card(self):
        full = gui.Render(b"\x89PNG card", [], "me")
        with mock.patch.object(gui, "render", return_value=full) as render, \
                mock.patch.object(gui, "card_changes", return_value=("Tyranitar", [])):
            status, _, body = self.call("/api/render", {"id": "swsh3-88", "foil": True, "staged": True})
            self.assertEqual((status, "foilPending" in json.loads(body), render.call_count), (200, False, 1))
            render.assert_called_with("swsh3-88", None, "hybrid", True, True)

    def test_a_card_set_ahead_answers_with_no_picture_or_that_it_gave_way(self):
        with mock.patch.object(gui, "render", return_value=gui.Render(b"\x89PNG card", [], "me")) as render:
            status, _, body = self.call("/api/render", {"id": "swsh3-88", "ahead": True})
            self.assertEqual((status, json.loads(body)), (200, {"ahead": True}))
            render.assert_called_with("swsh3-88", None, "hybrid", True, False, ahead=True)
        with mock.patch.object(gui, "render", side_effect=gui.GaveWay("a render somebody waits for came")):
            status, _, body = self.call("/api/render", {"id": "swsh3-88", "ahead": True})
            self.assertEqual((status, json.loads(body)["gaveWay"]), (409, True))

    def test_a_page_says_somebody_is_at_work(self):
        gui._held_until = 0.0
        self.assertFalse(gui._wanted())
        with mock.patch.object(gui, "render", side_effect=AssertionError("nothing to render")):
            status, _, body = self.call("/api/render", {"hold": True})
        self.assertEqual((status, json.loads(body), gui._wanted()), (200, {"held": True}, True))
        gui._held_until = 0.0
        self.assertTrue(json.loads(self.call("/api/meta")[2])["ahead"])


@unittest.skipUnless(torch, "needs torch")
class FillsAhead(Fills):
    def test_before_fill_is_asked_for_a_fill_to_make_and_not_for_one_kept(self):
        asked = []
        with mock.patch.object(self.inpaint, "before_fill", side_effect=lambda: asked.append(self.calls)):
            self.inpaint.inpaint(self.picture, self.hole)
            self.inpaint.inpaint(self.picture, self.hole)            # kept in memory
            self.inpaint._recent.clear()
            self.inpaint.inpaint(self.picture, self.hole)            # kept in the folder
            self.inpaint.inpaint(self.picture, np.zeros_like(self.hole))       # no hole: nothing to fill
        self.assertEqual((asked, self.calls), ([0], 1))

    def test_a_fill_given_up_is_not_made_and_nothing_is_kept(self):
        class Leave(BaseException):
            pass
        with mock.patch.object(self.inpaint, "before_fill", side_effect=Leave):
            with self.assertRaises(Leave):
                self.inpaint.inpaint(self.picture, self.hole)
        self.assertEqual(self.calls, 0)
        self.inpaint.inpaint(self.picture, self.hole)
        self.assertEqual(self.calls, 1)

    def test_the_model_runs_on_torch_s_threads_unless_another_number_is_asked_for(self):
        was, seen = torch.get_num_threads(), []
        model = lambda img, msk: seen.append(torch.get_num_threads())             # noqa: E731
        with mock.patch.object(self.inpaint, "THREADS", 0):
            self.inpaint._run(model, torch.zeros(1), torch.zeros(1))
        with mock.patch.object(self.inpaint, "THREADS", max(2, was - 1)):
            self.inpaint._run(model, torch.zeros(1), torch.zeros(1))
        self.assertEqual((seen, torch.get_num_threads()), ([was, max(2, was - 1)], was))

    def test_nothing_is_loaded_ahead_without_the_model(self):
        with mock.patch.object(self.inpaint, "_model", None), \
                mock.patch.object(self.inpaint, "_load", side_effect=AssertionError("downloaded")):
            self.assertFalse(self.inpaint.preload())                 # (the folder of this test has no model)
        self.assertFalse(self.inpaint.preload(), "loaded already: nothing to do")


class RetypeFit(unittest.TestCase):
    """megaretype._fit blurs only down to where its blurs reach: the same answer as over the whole card."""

    def whole(self, cs, frees, steps):
        import cv2
        out, weak = None, None
        for sx, sy in steps:
            num, den = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
            for c, free in zip(cs, frees):
                free = free.astype(np.float32)
                num += cv2.GaussianBlur(c * free[..., None], (0, 0), sx, sigmaY=sy)
                den += cv2.GaussianBlur(free, (0, 0), sx, sigmaY=sy)
            g = num / np.maximum(den, 1e-6)[..., None]
            if out is None:
                out, weak = g, den < megaretype.FIT_MIN * len(cs)
            else:
                out = np.where(weak[..., None], g, out)
                weak &= den < megaretype.FIT_MIN * len(cs)
        return out

    def test_the_same_as_over_the_whole_card(self):
        rng = np.random.default_rng(8)
        steps = ((6, 1.2), (24, 4.8), (48, 19.2))
        for y0, y1 in ((0, 100), (40, 41), (300, 420), (980, 1024), (0, 0)):
            cs = [(rng.random((H, W, 3), np.float32) * 255).astype(np.float32) for _ in range(2)]
            frees = []
            for _ in cs:
                free = np.zeros((H, W), bool)
                free[y0:y1] = rng.random((y1 - y0, W)) < 0.6
                frees.append(free)
            self.assertTrue(np.array_equal(megaretype._fit(cs, frees, steps), self.whole(cs, frees, steps)),
                            f"rows {y0}-{y1}")


if __name__ == "__main__":
    unittest.main()
