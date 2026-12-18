"""Textless GX prints: every word the editor sets taken off and the art under it rebuilt by Qwen-Image-Edit-2511 on the
GPU (comfy.py), made once per print and kept in the cache. Two kinds:
- the shiny full-art prints (Hidden Fates' Shiny Vault, 157a: shinyfill.applies): the editor sets all of a shiny
  print's text on these (gxedit.textless); a print not made yet is filled as before (shinyfill);
- the regular prints (regular: in-set Sun & Moon Pokemon-GX and TAG TEAM-GX, not full art, rainbow, gold or promo):
  what an edit takes off is filled from the textless print (gxedit.cleaned) instead of LaMa, the rest kept as printed.

  python -m svrestyle textless [card ...] [--regular] [--force]
      (ComfyUI running, start-comfy.py; no cards: the 36 shiny prints, or with --regular all regular prints, newest
      set first; prints already made are skipped, so a stopped run picks up where it was)

How (version 3, 2026-11-26): LaMa takes every word off first (inpaint.inpaint over the whole hole: taken_off's for a
print with nothing on it, grown HOLE_GROW px over the letters' soft edges; for a shiny print the Japanese twin's real
art goes in first where it shows, shinytwin.guide); Qwen is then given that smudgy, wordless print and asked to redraw
its blurry patches sharply (prompt). It never sees a word it could leave a ghost of, nor the GX banner it would keep
whatever it is asked. The no-GX print is the edit set into the no-GX hole, colours matched to the print round it
(match); the GX print is made from it (with_banner: the print's banner back in its rows, its content drawn from the
banner's template, gxedit._fill_banner), so it needs no Qwen of its own and can be remade from the stored no-GX print
(rebanner, --rebanner). A line of the GX attack's text the GX hole misses (sm12-1's) goes with the rest.

The Japanese print of the same art (shinytwin.twin: every shiny print and every regular one) is also handed to Qwen as
a second picture, its own words taken off (shinytwin.picture), and the prompt asks for what it shows there
(SHINY_TWIN_PROMPT, REGULAR_TWIN_PROMPT); the hole is then closed over the gaps between lines (TWIN_CLOSE). Without it
Qwen guessed what the words hid: Xurkitree's legs (sma-SV58) became smooth blue tubes with no red outlines. A picture
of the Pokemon itself (its Pokemon HOME render) was tried first: it found Raichu's hidden foot (sm3.5-29) but pasted
the render's own pose into Kingdra (sm7.5-18), however the prompt was put; the Japanese print has the card's pose.

Tried and dropped the same day: Qwen asked to take the words off the print itself (version 2), with a second pass for
the banner band: faint ghosts of the words in the art, and seams where the two passes met. The hole kept the shiny
prints' own outlines (gxedit.keep_shown) until version 3: that also kept black HP digits (sma-SV49), and Qwen redraws
the outlines anyway."""
import argparse
import os
import sys

import cv2
import numpy as np

from . import cache, comfy, gx, gxedit, gxprint, inpaint, shinyfill, shinytwin, tcg
from .imaging import dilate, load_rgba, save_rgba

VERSION = 3
CARDS = ("sm2-157a",) + tuple(f"sma-SV{n}" for n in range(46, 81))
# The sets whose in-set GX prints are regular ones (numbered within the set's official count), newest first
REGULAR_SETS = ("sm12", "sm115", "sm11", "sm10", "sm9", "sm8", "sm7.5", "sm7", "sm6", "sm5", "sm4", "sm3.5", "sm3",
                "sm2", "sm1")
NO_TEXT = " Do not add any text, letters, numbers or symbols."
SHINY_PROMPT = ("Repair the smudged, blurry patches of this illustration: redraw them sharply, continuing the Pokemon's "
                "crisp light blue outlines and smooth shading, and the white background with soft yellow sparkles. Keep "
                "everything else exactly the same." + NO_TEXT)
SHINY_OWN_PROMPT = ("Repair the smudged, blurry patches of this illustration: redraw them sharply, continuing the "
                    "Pokemon's crisp outlines in their own colour and its smooth shading, and the white background with "
                    "soft yellow sparkles. Keep everything else exactly the same." + NO_TEXT)
CYAN_MIN = 0.03        # share of a shiny print's art in its cyan outline colour: under it (the Ultra Beasts: 0-1.4%,
                       # the rest 5.5-17.6%) the outlines are another colour
REGULAR_PROMPT = ("Repair the smudged, blurry patches of this illustration: redraw them sharply, continuing the Pokemon "
                  "and the background in the artwork's own style. Keep everything else exactly the same." + NO_TEXT)
# With the Japanese print of the same art as Picture 2 (shinytwin.picture)
SHINY_TWIN_PROMPT = ("Picture 1 is a Pokemon card illustration with smudged, blurry patches. Picture 2 is the same "
                     "illustration, printed with a silvery texture and smudges of its own in other places. Repair the "
                     "smudged, blurry patches of Picture 1: redraw them sharply so that they show what Picture 2 shows "
                     "there, the same Pokemon parts in the same places, in Picture 1's own colours and style: the "
                     "Pokemon's crisp outlines in their own colour, its smooth shading, and the white background with "
                     "soft yellow sparkles. Keep everything else exactly the same." + NO_TEXT)
REGULAR_TWIN_PROMPT = ("Picture 1 is a Pokemon card illustration with smudged, blurry patches. Picture 2 is the same "
                       "illustration, with smudges of its own in other places. Repair the smudged, blurry patches of "
                       "Picture 1: redraw them sharply so that they show what Picture 2 shows there, the same Pokemon "
                       "parts and background in the same places, in Picture 1's own colours and style. Keep everything "
                       "else exactly the same." + NO_TEXT)
# What the words hide on both prints, said in the prompt (neither picture shows it, and Qwen drew a stump)
HINTS = {"sma-SV56": "Greninja's feet, like its hands, end in long black toes with round tips: its right leg, bent at "
                     "the white knee, ends in a foot with two such toes."}
TWIN_CLOSE = 12        # px the hole is closed over the gaps between a block's lines when Qwen had the Japanese print:
                       # what it drew there differs from the slivers of art the gaps show (sma-SV58: streaks, blotches)
BANNER_LAST = 58       # the banner's last row (its white bottom rim) from its top (row 0, its soft top edge; above:
                       # art and the text's descenders); below it, art and the GX text's tops
HOLE_GROW = 2          # px the hole is grown past what the letter finder takes (their soft edges, a digit's rim)
NAME_CLOSE = 31        # px: the hole in the name zone (name, GX logo, HP) closed into solid word blocks (name_blocks)
SEED = 1
CLOSE = 0              # px: the hole closed over a word's letters
TAKEN = 0.0            # least change (0-255) Qwen made next to the hole that the hole is grown over (0: none)
TAKEN_NEAR = 14        # ... within this many px of it
MATCH = (10, 8.0, 30.0, 40.0)    # ring px, near and wide blur sigmas, largest difference counted (match)


def path(card_id, with_gx):
    return cache.path("art", f"textless-v{VERSION}-{card_id}-{'gx' if with_gx else 'nogx'}.png")


def regular_ids(set_id):
    """The set's regular GX prints: of each Pokemon-GX or TAG TEAM-GX name numbered within the set's official count,
    the lowest-numbered print. The early Sun & Moon sets number their full arts within the count too (sm1-145
    Gumshoos-GX, the full art of sm1-110), after the regular print of the same name; later sets number them past it."""
    if set_id not in REGULAR_SETS:
        return frozenset()
    info = tcg.set_info(set_id)
    official = int((info.get("cardCount") or {}).get("official") or 0)
    first = {}
    for c in info.get("cards") or []:
        local = str(c.get("localId", ""))
        if local.isdigit() and int(local) <= official and gx.SUFFIX.search(str(c.get("name") or "")):
            if c["name"] not in first or int(local) < first[c["name"]][0]:
                first[c["name"]] = (int(local), c["id"])
    return frozenset(cid for _, cid in first.values())


def regular(card_id):
    """Whether card_id is a regular GX print (regular_ids)."""
    set_id = str(card_id).rsplit("-", 1)[0]
    return card_id in regular_ids(set_id)


def regular_cards():
    """Every regular GX print, newest set first, in card order."""
    out = []
    for set_id in REGULAR_SETS:
        out += sorted(regular_ids(set_id), key=lambda cid: int(cid.rsplit("-", 1)[1]))
    return out


def prompt(card_id, scan=None, twin=False):
    """The prompt for the print: a shiny print's names its white ground, sparkles and cyan outlines (the Ultra Beasts'
    have none: theirs asks for the outlines' own colour, else Qwen inks Naganadel's red ones cyan, sma-SV63); any other
    print's asks for the artwork's own style. twin: Qwen has the Japanese print as Picture 2 (its prompt asks for the
    outlines' own colour, which Picture 1 shows). The card's HINTS sentence, if any, goes at the end."""
    hint = " " + HINTS[card_id] if card_id in HINTS else ""
    shiny = shinyfill.applies(tcg.card(card_id))
    if twin:
        return (SHINY_TWIN_PROMPT if shiny else REGULAR_TWIN_PROMPT) + hint
    if not shiny:
        return REGULAR_PROMPT + hint
    rgb = (tcg.scan(card_id) if scan is None else scan)[..., :3].astype(np.float32)
    art = rgb[120:880, 40:690]
    cyan = float((np.sqrt(((art - shinyfill.CYAN) ** 2).sum(-1)) < shinyfill.TOL).mean())
    return (SHINY_PROMPT if cyan >= CYAN_MIN else SHINY_OWN_PROMPT) + hint


def stored(card_id, with_gx):
    """The kept textless print (RGBA float32), or None."""
    p = path(card_id, with_gx)
    return load_rgba(p) if p.exists() else None


def match(prn, q, hole, ring=MATCH[0], sigma=MATCH[1], wide=MATCH[2], cap=MATCH[3]):
    """q (float RGB) shifted to agree with the print round the hole: the print - q difference on a ring outside it
    (where they differ by less than cap: not a line only one of them has there) spread into the hole by normalised
    blurs, the near one where the ring is close, the wide one past it."""
    band = dilate(hole, ring) & ~dilate(hole, 1)
    d = prn - q
    w = (band & (np.abs(d).max(-1) < cap)).astype(np.float32)
    fields = []
    for s in (sigma, wide):
        num = cv2.GaussianBlur(d * w[..., None], (0, 0), s)
        den = cv2.GaussianBlur(w, (0, 0), s)
        fields.append((num / np.maximum(den, 1e-4)[..., None], den))
    (c1, d1), (c2, d2) = fields
    corr = np.where((d1 > 0.02)[..., None], c1, np.where((d2 > 1e-3)[..., None], c2, 0))
    return np.clip(q + corr, 0, 255)


def holes(card_id, scan, original, with_gx, printed=None):
    """(hole Qwen's edit goes in, the banner's content the template fills) for the textless print: everything
    taken_off takes off a print with nothing on it (with_gx: but its GX attack's banner), grown HOLE_GROW px."""
    card = gxedit.blank(original, with_gx)
    lama, row, banner = gxedit.taken_off(scan, original, card, gxedit.GROUPS, printed, gxedit.keyline_grow(card_id))
    hole = dilate(lama | row, HOLE_GROW) & ~banner
    return (hole | name_blocks(hole)) & ~stage_pieces(original, printed), banner


def name_blocks(hole):
    """The hole's part in the name zone (gxedit.NAME_ZONE: name, GX logo, HP) closed into solid blocks (NAME_CLOSE px,
    no further than half that past it). LaMa fills a letter-shaped hole with a letter-shaped smudge, and Qwen,
    asked to sharpen it, wrote it back as made-up words ("Sap Dsbr..." on sm12-63, "260" on sm9-97); a solid block
    leaves it nothing shaped like a word. Added 2026-11-26 after the first full run (version 3 prints made before it
    were reviewed and the ones with made-up words redone)."""
    zone = _zone(gxedit.NAME_ZONE, hole.shape)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (NAME_CLOSE, NAME_CLOSE))
    block = cv2.morphologyEx((hole & zone).astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    return block & zone & dilate(hole & zone, NAME_CLOSE // 2)


def _zone(box, shape=(gxedit.H, gxedit.W)):
    x0, y0, x1, y1 = box
    out = np.zeros(shape, bool)
    out[y0:y1, x0:x1] = True
    return out


def stage_pieces(original, printed=None):
    """bool HxW: a Stage card's "Evolves from" strip and evolution portrait box, kept as printed: gxprint.stage_pieces
    2 px round, and the strip's whole box (gx.STAGE_PIECES[1]: its slashes, the rows above its edge). The name's hole
    reached those rows, and Qwen wrote a ghost of the strip's words over its edge (sm115-20) or dropped its slashes
    (sma-SV46). Not less the name's letters: the letter finder takes the strip's dark top edge for some (the ghost's
    rows), and the names end above the box (descenders to about row 87). Nothing for a Basic card. printed: unused,
    kept for the callers."""
    if not original.get("stage"):
        return np.zeros((gxedit.H, gxedit.W), bool)
    keep = dilate(gxprint.stage_pieces(), 2)
    x0, y0, x1, y1 = gx.STAGE_PIECES[1]
    keep[y0:y1, x0:x1] = True
    return keep


def keep_stage_pieces(scan, original, img, printed=None):
    """img with the print's own Stage pieces put back (stage_pieces)."""
    keep = stage_pieces(original, printed)
    out = np.asarray(img, np.float32).copy()
    out[..., :3] = np.where(keep[..., None], scan[..., :3], out[..., :3])
    return out


def compose(card_id, scan, original, edit, with_gx, guide=None, printed=None, close=None):
    """The textless print (RGBA float32) from Qwen's edit of the whole print. close: px the hole is closed over
    (CLOSE)."""
    hole, banner = holes(card_id, scan, original, with_gx, printed)
    prn = scan[..., :3].astype(np.float32)
    if guide is not None:
        prn = np.where((guide[1] & hole)[..., None], guide[0], prn)
    q = edit.astype(np.float32)
    close = CLOSE if close is None else close
    if close:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close + 1, 2 * close + 1))
        hole = (cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0) & dilate(hole, close) & ~banner
    if TAKEN:
        gone = (np.abs(match(prn, q, hole) - prn).max(-1) > TAKEN) & dilate(hole, TAKEN_NEAR) & ~banner
        n, lab = cv2.connectedComponents(gone.astype(np.uint8), connectivity=8)
        hit = np.unique(lab[gone & dilate(hole, 2)])
        hole |= dilate(np.isin(lab, hit[hit > 0]), 2)
    out = scan.astype(np.float32).copy()
    out[..., :3] = np.where(hole[..., None], match(prn, q, hole), prn)
    if banner.any():
        out = gxedit._fill_banner(out, banner, gxedit.banner_top(original), "tag" if original.get("tag_team") else "gx")
    return out


def make(card_id, force=False, seed=None):
    """Both textless prints of card_id made and kept (if not kept already, or force). seed: Qwen's (SEED)."""
    if not force and all(path(card_id, g).exists() for g in (True, False)):
        return
    scan = tcg.scan(card_id)
    original = gxprint.read_card(card_id)
    printed = gxedit.Printed(scan, original)
    hole, _ = holes(card_id, scan, original, False, printed)
    base, unknown, ref = scan, hole, None
    top = gxedit.banner_top(original)
    if shinytwin.twin(card_id) is not None:          # the Japanese print's real art first, where it shows
        try:
            ref = shinytwin.reference(card_id, scan[..., :3].astype(np.float32), top=top)
        except cache.DownloadError:                  # offline: Qwen redraws it all
            ref = None
        guide = None if ref is None else shinytwin.guide(card_id, scan, hole, ref, top)
        if guide is not None:
            # not in the name bar: a short Japanese name shows art between the English letters, and name_blocks'
            # block, in pieces, was word-shaped again (sm12-63: made-up words)
            shown = guide[1] & hole & ~_zone(gxedit.NAME_ZONE, hole.shape)
            base = scan.astype(np.float32).copy()
            base[..., :3] = np.where(shown[..., None], guide[0], base[..., :3])
            unknown = hole & ~shown                  # LaMa blanks its hole: the twin's art stays out of it
    rough = inpaint.inpaint(base, unknown)
    refs = [] if ref is None else [_u8(shinytwin.picture(ref, scan[..., :3].astype(np.float32), rough, top))]
    edit = comfy.edit(_u8(rough), prompt(card_id, scan, bool(refs)), SEED if seed is None else seed, refs)
    out = compose(card_id, scan, original, edit, False, None, printed, TWIN_CLOSE if refs else None)
    save_rgba(out, path(card_id, False))
    save_rgba(with_banner(card_id, scan, original, out, printed), path(card_id, True))


def with_banner(card_id, scan, original, nogx, printed=None):
    """The GX print from the no-GX one: in the GX banner's own rows (its top to BANNER_LAST, across
    gxedit._banner_rows and its slanted end over the border) the print's banner back whole, rims and all, its content
    drawn from the banner's template; everywhere else the no-GX print, so a line of the GX attack's text the GX hole
    misses goes as well (sm12-1's "than 1 GX attack in a game.)"). Was: the no-GX hole less the GX one, which let that
    line back, and then, cut to the rows, broke the rims wherever the GX hole touched them (sm7.5-18)."""
    hole, _ = holes(card_id, scan, original, False, printed)
    _, banner = holes(card_id, scan, original, True, printed)
    top = gxedit.banner_top(original)
    rows = gxedit._banner_rows(original) | gxedit._banner_rows(original, over_border=True)
    rows[:top] = rows[top + BANNER_LAST + 1:] = False   # the banner itself: above it, text's descenders; below, the
    band = hole & rows                                  # GX text's tops (taking all of it keeps its rims whole)
    out = np.asarray(nogx, np.float32).copy()
    out[..., :3] = np.where(band[..., None], scan[..., :3], out[..., :3])
    if banner.any():
        out = gxedit._fill_banner(out, banner, gxedit.banner_top(original), "tag" if original.get("tag_team") else "gx")
    out[..., 3] = scan[..., 3]
    return out


def rebanner(card_id):
    """The GX print remade from the stored no-GX one (with_banner), with no Qwen pass; the no-GX one's Stage pieces
    put back as printed first (made before stage_pieces kept them out of the hole). False: no no-GX print kept."""
    nogx = stored(card_id, False)
    if nogx is None:
        return False
    scan = tcg.scan(card_id)
    original = gxprint.read_card(card_id)
    printed = gxedit.Printed(scan, original)
    nogx = keep_stage_pieces(scan, original, nogx, printed)
    save_rgba(nogx, path(card_id, False))
    save_rgba(with_banner(card_id, scan, original, nogx, printed), path(card_id, True))
    return True


def _u8(img):
    return np.clip(img[..., :3], 0, 255).astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="svrestyle textless", description=__doc__.split("\n\n")[0])
    ap.add_argument("cards", nargs="*")
    ap.add_argument("--regular", action="store_true", help="no cards given: every regular GX print")
    ap.add_argument("--force", action="store_true", help="make them again")
    ap.add_argument("--seed", type=int, help=f"Qwen's seed (default {SEED}): another try at a print")
    ap.add_argument("--rebanner", action="store_true", help="only remake the GX prints from the kept no-GX ones, their "
                                                            "Stage pieces put back (no ComfyUI needed)")
    a = ap.parse_args(argv)
    cards = a.cards or (regular_cards() if a.regular else CARDS)
    if a.rebanner:
        for card_id in cards:
            print(card_id, "remade" if rebanner(card_id) else "no no-GX print kept", flush=True)
        return
    for card_id in cards:
        if not shinyfill.applies(tcg.card(card_id)) and not regular(card_id):
            sys.exit(f"{card_id}: not a shiny full-art or regular GX print")
    for i, card_id in enumerate(cards, 1):
        try:
            make(card_id, a.force, a.seed)
        except comfy.Unavailable:
            raise
        except Exception as e:              # one print's failure does not stop a long run
            print(f"{card_id}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        print(f"{card_id} ({i}/{len(cards)})", flush=True)
