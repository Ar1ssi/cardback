"""The Mega ex frame (megaex): the per-pixel mode, the text layout, the printing split, offline; and the rebuild check
on three real Mega ex Double Rares, each rebuilt from its own scan as the art with assets built without it.

The rebuild check needs the scans, the fonts (SVRESTYLE_FONTS) and the TCG Live extract (SVRESTYLE_TCGLIVE: the white
plates tell the glitter band from what lies over it); it runs when SVRESTYLE_MEGAEX_GATE is set. Report and side-by-side
images (print | ours | difference x4):
    python -m tests.test_megaex [out_dir]
Run all: python -m unittest discover tests"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from svrestyle import compose, megaex

W, H = 733, 1024
# One Basic, one Stage 1, one Stage 2, three types, both printings of the frame.
REBUILD = ("me01-104", "me01-022", "me02-056")
REGIONS = {"name bar": [(28, 0, 704, 95)], "badge": [(400, 92, 733, 142)], "panel": [megaex.PANEL],
           "weakness row": [(28, 872, 704, 914)], "rule box": [(250, 912, 716, 994)],
           "border": [(0, 0, 28, 1024), (704, 0, 733, 1024), (28, 994, 704, 1024)]}
GATE_MAD, GATE_BASELINE = 6.0, 2
TEXT_KINDS = ("name", "hp", "logo", "text", "ability_name", "icon", "badge", "row_text", "row_icon", "footer",
              "evolves", "portrait", "type_icon", "stage_text")
POP_DIFF, POP_MIN = 40, 30      # the print this far off the frame (1.5 px soft), in blobs this big: art over the frame


class Mode(unittest.TestCase):
    def test_frame_seen_through_splashes(self):
        rng = np.random.default_rng(1)
        frame = np.full((8, 6, 3), 120, np.uint8)
        stack = np.repeat(frame[None], 9, 0).copy()
        for i in range(9):                                  # each print splashed somewhere else, 4 of 9 at (2, 3)
            ys, xs = rng.integers(0, 8, 4), rng.integers(0, 6, 4)
            stack[i, ys, xs] = rng.integers(0, 255, (4, 3))
            if i < 4:
                stack[i, 2, 3] = rng.integers(0, 60, 3)
        value, count, _ = megaex.mode(stack)
        self.assertTrue(np.all(np.abs(value - 120) < 1))
        self.assertGreaterEqual(int(count.min()), 5)

    def test_groups_counted(self):
        stack = np.zeros((4, 2, 2, 3), np.uint8)
        _, count, spread = megaex.mode(stack, groups=[0, 0, 1, 2])
        self.assertTrue(np.all(count == 4) and np.all(spread == 3))


class Layout(unittest.TestCase):
    def laid(self, *blocks):
        return [(kind, {}, [None] * n) for kind, n in blocks]

    def test_first_tops(self):
        tops, fits = megaex.mega_layout(self.laid(("ability", 3), ("attack", 2)), compose.BODY_PITCH)
        self.assertEqual(tops[0], 558)
        self.assertEqual(tops[1], 558 + compose.NAME_TO_BODY + 2 * compose.BODY_PITCH + megaex.BLOCK_GAP)
        self.assertTrue(fits)
        tops, _ = megaex.mega_layout(self.laid(("attack", 2), ("attack", 1)), compose.BODY_PITCH)
        self.assertEqual(tops, [598, 722])                 # me01-022 Mega Camerupt ex, measured

    def test_lone_attack_centred(self):
        tops, _ = megaex.mega_layout(self.laid(("attack", 3)), compose.BODY_PITCH)
        self.assertEqual(tops, [638])                      # me02-013 Mega Charizard X ex

    def test_tall_stack_moves_up(self):
        tops, _ = megaex.mega_layout(self.laid(("attack", 3), ("attack", 3)), compose.BODY_PITCH)
        self.assertEqual(tops[0], 557)                     # me01-036 Mega Abomasnow ex


class Printing(unittest.TestCase):
    def test_split_on_the_rule_box_shade(self):
        for red, want in ((189, "a"), (239, "b")):
            scan = np.zeros((H, W, 4), np.float32)
            x0, y0, x1, y1 = megaex.RULE_SHADE
            scan[y0:y1, x0:x1, 0] = red
            megaex.printing.cache_clear()
            with mock.patch.object(megaex.tcg, "scan", return_value=scan):
                self.assertEqual(megaex.printing("x"), want)
        megaex.printing.cache_clear()


# ---------------------------------------------------------------- the rebuild check
def card_of(card_id):
    """The print's card as makecard hands it to the frame: prefix "Mega", its own set code and number."""
    from svrestyle import mecompose, modern, tcg
    c = tcg.card(card_id)
    m = modern.read_card(card_id)
    s = tcg.set_info(c["set"]["id"])
    official = (s.get("cardCount") or {}).get("official")
    return {**m, "prefix": "Mega", "name": m["name"][len("Mega "):],
            "set_code": mecompose.set_code(c["set"]["id"], s),
            "number": f"{int(c['localId']):03d}/{int(official):03d}", "year": (s.get("releaseDate") or "")[:4]}


def art_over_frame(card_id, scan, frgb, fa, layout, printed, exclude):
    """HxW 0..1: where the print lays art over its frame (the rebuild's pop): far off the frame seen soft, in blobs;
    on the glitter band, where the print's white plate is light."""
    import cv2
    from svrestyle import megaretype, tcg
    soft = lambda a: cv2.GaussianBlur(np.ascontiguousarray(a, np.float32), (0, 0), 1.5)
    diff = np.abs(soft(scan[..., :3]) - soft(frgb)).max(-1)
    own = np.zeros((H, W), bool)
    for b in [megaex.NAME_BOX, megaex.HP_BOX, megaex.FOOT_PRINT, megarule_box(), (0, 14, 142, 200),
              (128, 95, 410, 125)] + megaex.ROW_VALUES + megaex.ROW_LABELS:
        own |= megaex.box(b)
    far = ((diff > POP_DIFF) & (fa > 0.5) & ~own).astype(np.uint8)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(far)
    far = np.isin(lab, 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= POP_MIN))
    if tcg.TCGLIVE:
        plate = megaretype.layers(card_id)[1]
        chave = megaex.chrome(exclude, printed)[layout][1]
        zone = (megaex.box((megaex.BORDER_L, megaex.BOTTOM, megaex.BORDER_R, megaex.COPYRIGHT[1] - 3))
                | megaex.box(megaex.STRIP_L)) & ~cv2.dilate(chave.astype(np.uint8), np.ones((3, 3), np.uint8)) \
            .astype(bool) & ~own
        far |= zone & (plate >= megaex.PLATE_DARK)
    pop = cv2.dilate(far.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    return cv2.GaussianBlur(pop, (0, 0), 1.0) * (fa > 0.5)


def megarule_box():
    from svrestyle import megarule
    return megarule.BADGE


def baselines(drawn, out_ink, scan_ink):
    """Per line of the abilities and attacks (rows of our text coverage): the vertical shift (px) that lands it best on
    the print's ink."""
    cov = drawn.get("text")
    if cov is None:
        return []
    rows = np.flatnonzero(cov.max(1) > 0.5)
    lines, start = [], None
    for a, b in zip(rows, np.r_[rows[1:], -10]):
        start = a if start is None else start
        if b - a > 2:
            lines.append((start, a + 1))
            start = None
    out = []
    for y0, y1 in lines:
        part = np.zeros_like(cov)
        part[y0:y1] = cov[y0:y1]
        scores = [(float((np.roll(part, dy, 0) * scan_ink).sum()), dy) for dy in range(-6, 7)]
        out.append(max(scores)[1])
    return out


def rebuild(card_id, out_dir=None):
    """Rebuild a print from its scan as the art, assets built without the three REBUILD cards. -> ({region: (MAD,
    share left out as art over the frame, share at glyph edges)}, [baseline shifts px])"""
    import cv2
    from PIL import Image
    from svrestyle import layers, tcg
    from svrestyle.imaging import luminance
    exclude = tuple(sorted(REBUILD))
    card = card_of(card_id)
    scan = tcg.scan(card_id)
    art = scan[..., :3].copy()
    inside = megaex.box(megaex.PANEL)
    art[inside] = megaex.unpanel(scan[..., :3], card["type"], exclude)[inside]       # the art under the print's panel
    layout = min(card["stage"], 2)
    printed = megaex.printing(card_id)
    frgb, fa = megaex.frame_of(card["type"], layout, exclude, printed)
    pop = art_over_frame(card_id, scan, frgb, fa, layout, printed, exclude)
    with layers.recording() as drawn:
        out = megaex.compose_card(card, art, pop=pop, exclude=exclude, keep=False, printed=printed)
    cov = np.zeros((H, W), np.float32)
    for k in TEXT_KINDS:
        if k in drawn:
            cov = np.maximum(cov, drawn[k])
    edge = (cv2.dilate((cov > 0.05).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & \
        ~(cv2.erode((cov > 0.95).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    popped = pop > 0.05
    d = np.abs(out[..., :3] - scan[..., :3]).mean(-1)
    report = {}
    for name, boxes in REGIONS.items():
        m = np.zeros((H, W), bool)
        for b in boxes:
            m |= megaex.box(b)
        m &= scan[..., 3] > 250
        use = m & ~edge & ~popped
        report[name] = (float(d[use].mean()), float((m & popped).sum() / m.sum()), float((m & edge).sum() / m.sum()))
    lum = luminance(scan[..., :3])
    med = cv2.medianBlur(np.clip(lum, 0, 255).astype(np.uint8), 31).astype(np.float32)
    ink = np.clip(((lum - med) if megaex.white_text(card["type"]) else (med - lum)) / 80, 0, 1)
    shifts = baselines(drawn, out, ink)
    if out_dir:
        side = np.concatenate([np.clip(scan[..., :3], 0, 255), np.clip(out[..., :3], 0, 255),
                               np.clip(np.repeat(d[..., None] * 4, 3, -1), 0, 255)], 1).astype(np.uint8)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        Image.fromarray(side).save(Path(out_dir, f"rebuild_{card_id}.png"))
    return report, shifts


@unittest.skipUnless(os.environ.get("SVRESTYLE_MEGAEX_GATE"), "set SVRESTYLE_MEGAEX_GATE (scans, fonts, TCG Live)")
class Rebuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from svrestyle import typeset as ts
        ts.configure(os.environ.get("SVRESTYLE_FONTS", str(Path.home() / "svrestyle-work" / "fonts")))

    def test_rebuilt_prints_match(self):
        for card_id in REBUILD:
            report, shifts = rebuild(card_id)
            with self.subTest(card=card_id):
                for region, (mad, _, _) in report.items():
                    self.assertLess(mad, GATE_MAD, f"{card_id} {region}")
                self.assertLessEqual(max(map(abs, shifts), default=0), GATE_BASELINE, f"{card_id} baselines")


def main(out_dir=None):
    from svrestyle import typeset as ts
    ts.configure(os.environ.get("SVRESTYLE_FONTS", str(Path.home() / "svrestyle-work" / "fonts")))
    for card_id in REBUILD:
        report, shifts = rebuild(card_id, out_dir)
        print(card_id, f"baselines off by {shifts} px (gate {GATE_BASELINE})")
        for region, (mad, popped, edges) in report.items():
            flag = "ok " if mad < GATE_MAD else "OVER"
            print(f"   {flag} {region:13s} MAD {mad:5.2f}  (art over frame left out {popped:.0%}, glyph edges {edges:.0%})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
