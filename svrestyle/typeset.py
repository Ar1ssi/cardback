"""Text rendering in the Scarlet & Violet house style (Gill Sans), supersampled and composited as coverage maps."""
import functools
import re
import threading
from collections import OrderedDict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import layers
from .imaging import grow

W, H = 733, 1024
SS = 4

BOLD, MEDIUM, MEDIUM_ITALIC, REGULAR = "Gill Sans Bold", "Gill Sans Medium", "Gill Sans Medium Italic", "Gill Sans"
COND_BOLD, BOLD_ITALIC, HEAVY_ITALIC = "GillSans Condensed Bold", "Gill Sans Bold Italic", "Gill Sans Heavy Italic"
REQUIRED_FACES = [BOLD, MEDIUM, MEDIUM_ITALIC, REGULAR, COND_BOLD, BOLD_ITALIC, HEAVY_ITALIC]

_font_dir = None


def configure(font_dir):
    """Point at a directory of Gill Sans .otf files named like 'Gill Sans Bold.otf'. Raises if any face is missing."""
    global _font_dir
    from pathlib import Path
    missing = [f for f in REQUIRED_FACES if not (Path(font_dir) / f"{f}.otf").exists()]
    if missing:
        raise SystemExit(f"{font_dir}: missing Gill Sans faces: {', '.join(m + '.otf' for m in missing)}")
    _font_dir = str(font_dir)
    font.cache_clear()
    _maps.clear()


@functools.lru_cache(maxsize=256)
def font(face, size):
    if _font_dir is None:
        raise RuntimeError("typeset.configure(font_dir) first")
    if face.lower().endswith((".ttf", ".otf")):          # a font file by path (stage.evolves_style)
        return ImageFont.truetype(face, round(size * SS))
    return ImageFont.truetype(f"{_font_dir}/{face}.otf", round(size * SS))


def text_width(text, face, size, xscale=1.0, tracking=0.0):
    return (font(face, size).getlength(text) / SS + tracking * max(0, len(text) - 1)) * xscale


def cap_height(face, size):
    b = font(face, size).getbbox("H")
    return (b[3] - b[1]) / SS


NO_GLYPH = "\U000F0000"     # a private-use code point no font maps: it draws the face's empty box


def _glyph(f, ch):
    mask = f.getmask(ch)
    return mask.size, bytes(mask)


def missing_glyphs(text, face):
    """The characters of text the face has no glyph for (Gill Sans: Greek, arrows): they would print as its box."""
    f = font(face, 20)
    box = _glyph(f, NO_GLYPH)
    return sorted({ch for ch in text if not ch.isspace() and _glyph(f, ch) == box})


class _Maps:
    """The last coverage maps made, by what they were made from. A card set again after an edit draws the same boxes,
    stars and lines of text but the few the edit changed, so most are made once. Kept as the part that is not zero
    alone (a line of text covers a strip of the card); every answer is a new array, as when it is made."""

    def __init__(self, budget=96 << 20):
        self._held, self._bytes, self._budget, self._lock = OrderedDict(), 0, budget, threading.Lock()

    def clear(self):
        with self._lock:
            self._held.clear()
            self._bytes = 0

    def get(self, key, make):
        """The map for `key`: the one kept, else make() -> HxW float32, kept. An unhashable key is not kept."""
        try:
            with self._lock:
                held = self._held.get(key)
                if held is not None:
                    self._held.move_to_end(key)
        except TypeError:
            return make()
        if held is None:
            full = make()
            box = extent(full)
            held = (full.shape, box, None if box is None else full[box[0]:box[1], box[2]:box[3]].copy())
            with self._lock:
                if key not in self._held:
                    self._held[key] = held
                    self._bytes += 0 if held[2] is None else held[2].nbytes
                    while self._bytes > self._budget and len(self._held) > 1:
                        _, (_, _, gone) = self._held.popitem(last=False)
                        self._bytes -= 0 if gone is None else gone.nbytes
            return full
        shape, box, part = held
        out = np.zeros(shape, np.float32)
        if box is not None:
            out[box[0]:box[1], box[2]:box[3]] = part
        return out


_maps = _Maps()


def kept_map(key, make):
    """A coverage map another module draws (make() -> HxW float32) kept with the lines, boxes and stars: made once
    for `key` (which names everything it is made from), each answer a new array."""
    return _maps.get(key, make)


def extent(cov):
    """(y0, y1, x0, x1): the rows and columns of a 2-D map that hold all of it that is not zero; None when it is all
    zero."""
    rows = np.flatnonzero(cov.any(axis=1))
    if not rows.size:
        return None
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    cols = np.flatnonzero(cov[y0:y1].any(axis=0))
    return y0, y1, int(cols[0]), int(cols[-1]) + 1


def _item_key(it):
    return (it["text"], it["face"], it["size"], it["x"], it["base"], it.get("xscale", 1.0), it.get("tracking", 0.0),
            it.get("anchor", "l"), it.get("thin", 0.0), it.get("word", 0.0))


def coverage(items):
    """items: dicts(text, face, size, x, base, xscale=1, tracking=0, anchor='l'|'c'|'r', thin=0, word=0) -> HxW float
    coverage. thin: px taken off each side of every stroke, for a weight between two faces (1 / SS px steps). word: px
    each word space takes on top of the tracking (a justified line, line_items)."""
    items = list(items)
    return _maps.get(("text", *map(_item_key, items)), lambda: _coverage(items))


def _coverage(items):
    """coverage's map. The letters are drawn SS times the size and averaged down in SS x SS blocks: only the blocks
    the letters reach are drawn and averaged (a block's average does not depend on the others), the rest are zero."""
    tiles = []
    for it in items:
        text = it["text"].replace(GLUE, " ")
        if not text:
            continue
        f = font(it["face"], it["size"])
        asc, desc = f.getmetrics()
        xscale, tracking, word = it.get("xscale", 1.0), it.get("tracking", 0.0), it.get("word", 0.0)
        pad = 6 * SS
        adv = [f.getlength(text[:i]) + i * tracking * SS + text[:i].count(" ") * word * SS for i in range(len(text) + 1)]
        tile = Image.new("L", (int(adv[-1]) + 2 * pad, asc + desc + 2 * pad), 0)
        d = ImageDraw.Draw(tile)
        for i, ch in enumerate(text):
            d.text((pad + adv[i], pad + asc), ch, font=f, fill=255, anchor="ls")
        if xscale != 1.0:
            tile = tile.resize((max(1, round(tile.width * xscale)), tile.height), Image.LANCZOS)
        thin = round(it.get("thin", 0.0) * SS)
        if thin > 0:
            tile = Image.fromarray(cv2.erode(np.asarray(tile), cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * thin + 1, 2 * thin + 1))))
        width = (adv[-1] - tracking * SS) * xscale
        left = it["x"] * SS - {"l": 0, "c": width / 2, "r": width}[it.get("anchor", "l")] - pad * xscale
        top = it["base"] * SS - pad - asc
        t = np.asarray(tile, np.float32) / 255
        x0, y0 = round(left), round(top)
        tx0, ty0 = max(0, -x0), max(0, -y0)
        x1, y1 = min(W * SS, x0 + t.shape[1]), min(H * SS, y0 + t.shape[0])
        if x1 <= x0 + tx0 or y1 <= y0 + ty0:
            continue
        tiles.append((y0 + ty0, y1, x0 + tx0, x1, t[ty0:ty0 + y1 - y0 - ty0, tx0:tx0 + x1 - x0 - tx0]))
    out = np.zeros((H, W), np.float32)
    if not tiles:
        return out
    top, left = min(t[0] for t in tiles) // SS, min(t[2] for t in tiles) // SS          # in card px, whole blocks
    bottom, right = -(-max(t[1] for t in tiles) // SS), -(-max(t[3] for t in tiles) // SS)
    canvas = np.zeros(((bottom - top) * SS, (right - left) * SS), np.float32)
    for ya, yb, xa, xb, t in tiles:
        region = canvas[ya - top * SS:yb - top * SS, xa - left * SS:xb - left * SS]
        np.maximum(region, t, out=region)
    out[top:bottom, left:right] = _area(canvas)
    return out


def _area(canvas):
    """A map drawn SS times the size averaged down in SS x SS blocks (cv2's INTER_AREA at a whole scale)."""
    return cv2.resize(canvas, (canvas.shape[1] // SS, canvas.shape[0] // SS), interpolation=cv2.INTER_AREA)


def stamp(canvas, cov, fill, edge=None):
    """Composite coverage in `fill` (RGB or HxWx3). edge: (rgb, radius, opacity) keyline under the fill.
    Only the part of the canvas the coverage (and its keyline) reaches is worked on: the rest would come out as it
    is."""
    whole = getattr(cov, "ndim", 0) == 2 and canvas.shape[:2] == cov.shape
    box = extent(cov) if whole else None
    if box is None:
        if whole and edge is None:
            layers.record(cov)                       # nothing to draw: the layer is still named
            return
        return _stamp(canvas, cov, fill, edge)
    y0, y1, x0, x1 = box
    if edge is not None:
        color, radius, opacity = edge
        reach = int(np.ceil(radius)) + 1             # past the keyline's disc (imaging.disc_kernel)
        ey0, ey1 = max(0, y0 - reach), min(cov.shape[0], y1 + reach)
        ex0, ex1 = max(0, x0 - reach), min(cov.shape[1], x1 + reach)
        part = cov[ey0:ey1, ex0:ex1]
        if part.min() < 0:                           # not a coverage: the zeros round it would count in its keyline
            return _stamp(canvas, cov, fill, edge)
        e = grow(part, radius) * opacity
        region = canvas[ey0:ey1, ex0:ex1, :3]
        canvas[ey0:ey1, ex0:ex1, :3] = (region * (1 - e[..., None])
                                        + _part(color, cov.shape, ey0, ey1, ex0, ex1) * e[..., None])
        layers.record(e, ex0, ey0)
    part = cov[y0:y1, x0:x1]
    region = canvas[y0:y1, x0:x1, :3]
    canvas[y0:y1, x0:x1, :3] = region * (1 - part[..., None]) + _part(fill, cov.shape, y0, y1, x0, x1) * part[..., None]
    layers.record(part, x0, y0)


def _part(fill, shape, y0, y1, x0, x1):
    """A fill (an RGB, or a map of the canvas's size) as float32, cut to the rows and columns worked on."""
    fill = np.asarray(fill, np.float32)
    if fill.ndim == 3:
        rows = slice(y0, y1) if fill.shape[0] == shape[0] else slice(None)
        return fill[rows, slice(x0, x1) if fill.shape[1] == shape[1] else slice(None)]
    if fill.ndim == 2 and fill.shape[0] == shape[1]:           # W x 3: a colour per column
        return fill[x0:x1]
    return fill


def _stamp(canvas, cov, fill, edge=None):
    """stamp over the whole canvas."""
    if edge is not None:
        color, radius, opacity = edge
        e = grow(cov, radius) * opacity
        canvas[..., :3] = canvas[..., :3] * (1 - e[..., None]) + np.asarray(color, np.float32) * e[..., None]
        layers.record(e)
    canvas[..., :3] = canvas[..., :3] * (1 - cov[..., None]) + np.asarray(fill, np.float32) * cov[..., None]
    layers.record(cov)


def rounded_box(x0, y0, x1, y1, r):
    return _maps.get(("box", x0, y0, x1, y1, r), lambda: _rounded_box(x0, y0, x1, y1, r))


def _rounded_box(x0, y0, x1, y1, r):
    img = Image.new("L", (W * SS, H * SS), 0)
    ImageDraw.Draw(img).rounded_rectangle([x0 * SS, y0 * SS, x1 * SS, y1 * SS], r * SS, fill=255)
    return cv2.resize(np.asarray(img, np.float32) / 255, (W, H), interpolation=cv2.INTER_AREA)


def star(cx, cy, outer, inner):
    return _maps.get(("star", cx, cy, outer, inner), lambda: _star(cx, cy, outer, inner))


def _star(cx, cy, outer, inner):
    angles = np.pi / 2 + np.arange(10) * np.pi / 5
    radii = np.where(np.arange(10) % 2 == 0, outer, inner)
    img = Image.new("L", (W * SS, H * SS), 0)
    ImageDraw.Draw(img).polygon([((cx + r * np.cos(a)) * SS, (cy - r * np.sin(a)) * SS)
                                 for a, r in zip(angles, radii)], fill=255)
    return cv2.resize(np.asarray(img, np.float32) / 255, (W, H), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- body text: words, italics, justification
def words(text, roman=MEDIUM, italic=MEDIUM_ITALIC):
    """Split effect text into (word, face); reminder text in parentheses is italic, as printed."""
    out, depth = [], 0
    for word in re.findall(r"\S+", text):
        opens, closes = word.count("("), word.count(")")
        face = italic if depth > 0 or opens > 0 else roman
        out.append((word, face))
        depth = max(0, depth + opens - closes)
    return out


def runs_of(line_words):
    """[(word, face)] -> [(text, face)] with words of the same face merged (spaces kept with the run before)."""
    runs = []
    for i, (word, face) in enumerate(line_words):
        piece = word + (" " if i < len(line_words) - 1 else "")
        if runs and runs[-1][1] == face:
            runs[-1] = (runs[-1][0] + piece, face)
        else:
            runs.append((piece, face))
    return runs


# Energy symbols in effect text: TCGdex writes {G}, {R} ...; the text carries ENERGY_MARK in their place, which is
# laid out as a gap ENERGY_ADVANCE x size wide and filled with the symbol afterwards (line_items' marks).
ENERGY_CODES = {"G": "Grass", "R": "Fire", "W": "Water", "L": "Lightning", "P": "Psychic", "F": "Fighting",
                "D": "Darkness", "M": "Metal", "Y": "Fairy", "N": "Dragon", "C": "Colorless"}
ENERGY_MARK = ""
# A space no line breaks at: drawn and measured as a space, but part of the word either side (the prints keep a
# number with the word after it, glue_numbers).
GLUE = ""
ENERGY_ADVANCE = 0.93          # the print leaves a symbol 23 px between spaces in 24.9 px body text (130 SV / ME)
# "ex" in effect text ("Pokémon ex", "Beedrill ex"): Scarlet & Violet and Mega Evolution print it as the bold italic
# ex mark in the text's ink (Delta Reign's Wimpod me06-010, Norman sv04-168), not in Gill Sans. The text carries
# EX_MARK in its place, laid out as a gap EX_ADVANCE x size wide and filled with the print's mark (lifted.py "ex"),
# its "type" EX in the marks' list.
EX_MARK = ""
EX = "ex"
EX_ADVANCE = 1.64              # the words either side of 35 printed marks matched to ours (lifted.find_gap): 1.62 0 px
                               # median, 0.6 mean apart; 1.80 -4 / -2.8
EX_WORD = r"(?<![\w\-])ex(?![\w\-])"
# The Prism Star in effect text ("except ◇ (Prism Star) Pokémon", Cottonee sm12-147): Sun & Moon print its icon, a
# diamond outline round a small eight-point star, in the text's ink; Gill Sans has no ◇ (it set the face's empty box).
# PRISM_MARK stands for it as EX_MARK does, a gap PRISM_ADVANCE x size wide filled with compose.prism_symbol.
PRISM_MARK = ""
PRISM = "prism"
PRISM_CHAR = "◇"
PRISM_ADVANCE = 0.80           # sm12-147: the icon 19 px wide between its spaces, the text ~24 px
MARKS = ENERGY_MARK + EX_MARK + PRISM_MARK        # marks filled with a symbol drawn afterwards (line_items' marks)
# Names the prints set apart from the words round them, in heavy italic capitals: Sword & Shield on, Scarlet & Violet
# and Mega Evolution too, "Pokémon V" (Spiritomb sv02-089, Neutralization Zone sv06.5-060), "Pokémon VMAX" (Zamazenta
# V swsh1-139), "VSTAR Power" (swsh10-054), "an ACE SPEC card" (Genesect sv06.5-040); Sun & Moon "TAG TEAM" (Meloetta
# sm11-123). "Pokémon-GX" and "Pokémon-EX" were last printed by Sword & Shield as a heavy GX (Pot Helmet swsh9-146):
# set as the rest. The era style PHRASES_SM (Sun & Moon's own text, gxedit) sets GX and EX in the body's italic, as Sun
# & Moon print them (Choice Helmet sm8-169), and the Black & White / XY prints did (Vaporeon bw9-20).
# The text carries a phrase mark in a phrase's place (one per phrase and face), so a line never breaks inside it; it
# is measured and drawn as that phrase in that face (line_items), one letter-space either side as one character.
PHRASES = ("V-UNION", "VSTAR", "VMAX", "ACE SPEC", "TAG TEAM", "GX", "EX", "V")    # longest first
PHRASE_WORD = r"(?<![\w’'])(" + "|".join(re.escape(p) for p in PHRASES) + r")(?![\w\-])"
PHRASE_FACES = (HEAVY_ITALIC, MEDIUM_ITALIC)
PHRASE_MARKS = {(p, f): chr(0xE010 + 16 * i + j) for i, f in enumerate(PHRASE_FACES) for j, p in enumerate(PHRASES)}
PHRASE_OF = {m: pf for pf, m in PHRASE_MARKS.items()}     # mark -> (phrase, face)
PHRASES_SV = {p: HEAVY_ITALIC for p in PHRASES}
PHRASES_SM = {**PHRASES_SV, "GX": MEDIUM_ITALIC, "EX": MEDIUM_ITALIC}
_MARKED = re.compile(r"\{([" + "".join(ENERGY_CODES) + r"])\}|(" + EX_WORD + r")|(" + PRISM_CHAR + r")|"
                     + PHRASE_WORD)
_SPLIT = re.compile("([" + MARKS + "".join(PHRASE_MARKS.values()) + "])")


def energy_text(text, phrases=None):
    """'Move a Basic {G} Energy' -> ('Move a Basic \\ue000 Energy', ['Grass']); 'a Pokémon ex' -> ('a Pokémon
    \\ue002', ['ex']); 'except ◇ (Prism Star)' -> ('except \\ue003 (Prism Star)', ['prism']); 'Pokémon V' ->
    ('Pokémon \\ue017', []): a phrase is text, not a symbol (types lists the symbols alone). phrases: {phrase: face}
    of the era's style (default PHRASES_SV)."""
    phrases = PHRASES_SV if phrases is None else phrases
    types = []

    def mark(m):
        if m.group(1):
            types.append(ENERGY_CODES[m.group(1)])
            return ENERGY_MARK
        if m.group(2):
            types.append(EX)
            return EX_MARK
        if m.group(3):
            types.append(PRISM)
            return PRISM_MARK
        face = phrases.get(m.group(4))
        return PHRASE_MARKS[m.group(4), face] if face else m.group(4)
    return _MARKED.sub(mark, text or ""), types


def phrase_of(mark):
    """(phrase, face) a phrase mark stands for; None for any other character."""
    return PHRASE_OF.get(mark)


def unmarked(text):
    """text with its phrase marks spelled out again (energy and ex marks kept)."""
    return "".join(PHRASE_OF[c][0] if c in PHRASE_OF else c for c in text)


def advance(mark, size):
    """px a mark (ENERGY_MARK, EX_MARK, PRISM_MARK, a phrase mark) takes in text at size."""
    if mark in PHRASE_OF:
        phrase, face = PHRASE_OF[mark]
        return font(face, size).getlength(phrase) / SS
    return {EX_MARK: EX_ADVANCE, PRISM_MARK: PRISM_ADVANCE}.get(mark, ENERGY_ADVANCE) * size


def marks_in(text):
    """How many symbol marks (energy symbols, ex marks, Prism Stars) text carries: phrase marks are not."""
    return sum(text.count(m) for m in MARKS)


def split_marks(text):
    """[(mark or "", part)]: text's pieces, each with the mark (symbol or phrase) before it ("" for the first)."""
    pieces = _SPLIT.split(text)
    return [("", pieces[0])] + list(zip(pieces[1::2], pieces[2::2]))


def length(text, face, size):
    """Width of text in px, energy, ex and Prism Star marks and phrases included."""
    width = 0.0
    for mark, part in split_marks(text):
        if mark:
            width += advance(mark, size)
        if part:
            width += font(face, size).getlength(part.replace(GLUE, " ")) / SS
    return width


def letters(text):
    """How many letter-spaces text takes: a phrase mark as its phrase's letters, any other mark as one."""
    return len(text) + sum(len(PHRASE_OF[c][0]) - 1 for c in text if c in PHRASE_OF)


def runs_width(runs, size, tracking):
    chars = sum(letters(t) for t, _ in runs)
    return sum(length(t, f, size) for t, f in runs) + tracking * max(0, chars - 1) + word_extra(tracking) * sum(
        spaces(t) for t, _ in runs)


# How the Scarlet & Violet and Mega Evolution prints justify a line (word positions on 95 full lines of 220 SV / ME
# Pokemon prints against ours set at natural tracking, svrestyle-work/spacing/printfit2.py): a loose line spreads its
# letters and its word spaces, each word space taking LOOSE_WORD times a letter-space's share (rms 0.16 px a letter,
# 0.84 a space; the letters alone 0.18 / 0.99), the letters never past LETTER_MAX px over natural (the loosest print
# measured 1.33); a tight line gives up its word spaces first, down to WORD_SQUEEZE px each, then its letters (rms 0.23
# / 1.33; the letters alone 0.33 / 2.08). Spreading and squeezing the letters alone set a tight line's letters 2 px a
# letter closer than a loose line's next to it.
LOOSE_WORD, LETTER_MAX, WORD_SQUEEZE = 1.5, 1.2, 1.8


class Tracking(float):
    """A justified line's spacing: its letter-spacing (the float: px after every character) and `word`, the px each
    word space takes on top of it. Used wherever a line's tracking is (line_items, runs_width)."""
    __slots__ = ("word",)

    def __new__(cls, letters, word=0.0):
        self = super().__new__(cls, letters)
        self.word = float(word)
        return self

    def __repr__(self):
        return f"Tracking({float(self)!r}, word={self.word!r})"


def word_extra(tracking):
    """px each word space takes on top of the letter-spacing (a Tracking's word; 0 for a plain number)."""
    return getattr(tracking, "word", 0.0)


def spaces(text):
    """How many word spaces text holds (a glued space is one: it is set as a space)."""
    return text.count(" ") + text.count(GLUE)


def spread(runs, size, full_width, natural_tracking):
    """The Tracking that sets runs full_width wide as the prints justify (LOOSE_WORD, LETTER_MAX, WORD_SQUEEZE); a
    line with no word space spreads or squeezes its letters alone."""
    chars = max(1, sum(letters(t) for t, _ in runs) - 1)
    gaps = sum(spaces(t) for t, _ in runs)
    extra = full_width - runs_width(runs, size, natural_tracking)
    if not gaps:
        return Tracking(natural_tracking + extra / chars)
    if extra >= 0:
        letter = min(extra / (chars + LOOSE_WORD * gaps), LETTER_MAX)
    else:
        letter = min(0.0, (extra + WORD_SQUEEZE * gaps) / chars)
    return Tracking(natural_tracking + letter, (extra - letter * chars) / gaps)


def justify(text, size, full_width, natural_tracking, fit_tracking=None):
    """SV effect text is justified: full lines spread to full_width (spread), the last line keeps the natural
    tracking when it fits at it (else it is squeezed as a full line). A word joins a line while the line fits at
    fit_tracking (default: natural_tracking). -> [(runs, Tracking)]"""
    fit = natural_tracking if fit_tracking is None else fit_tracking
    ws, lines = words(text), []
    while ws:
        n = len(ws)
        while n > 1 and runs_width(runs_of(ws[:n]), size, fit) > full_width:
            n -= 1
        runs = runs_of(ws[:n])
        ws = ws[n:]
        if ws or runs_width(runs, size, natural_tracking) > full_width:
            lines.append((runs, spread(runs, size, full_width, natural_tracking)))
        else:
            lines.append((runs, Tracking(natural_tracking)))
    return lines


LOOSE_LIMIT = 2.0          # px of letter-spacing past which a composed line counts as badly loose


def glue_numbers(text):
    """A number stays on the line of the word after it ('30 more damage', '1 of your'), as the prints break."""
    return re.sub(r"(?<!\S)(\d+) (?=\S)", lambda m: m[1] + GLUE, text)


def compose_paragraph(text, size, full_width, natural_tracking, min_tracking):
    """Line breaks for the paragraph as a whole, the way a paragraph composer sets it: of every way to break it,
    the one whose full lines stay closest to the natural letter-spacing (least sum of squared deviations), no line
    squeezed below min_tracking; the last line keeps the natural spacing when it fits. Trainer text breaks like this
    (it squeezes one line hard rather than leave the next loose). The breaks are weighed by the letter-spacing a line
    would need alone; each line is then spread as the prints spread it (spread). -> [(runs, Tracking)] as justify."""
    ws = words(text)
    if not ws:
        return []
    n = len(ws)
    best = [None] * (n + 1)              # best[j]: (cost, start of the last line, justified?) for words[:j]
    best[0] = (0.0, None, None)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            if best[i] is None:
                continue
            runs = runs_of(ws[i:j])
            chars = sum(letters(t) for t, _ in runs)
            natural = runs_width(runs, size, 0)
            needed = (full_width - natural) / max(1, chars - 1)
            if needed < min_tracking and i < j - 1:
                break                                     # longer lines are only tighter
            if j == n and needed >= natural_tracking:
                cost, justified = 0.0, False
            else:
                cost, justified = (needed - natural_tracking) ** 2 + 1e3 * max(0.0, needed - LOOSE_LIMIT), True
            total = best[i][0] + cost
            if best[j] is None or total < best[j][0]:
                best[j] = (total, i, justified)
    lines, j = [], n
    while j > 0:
        _, i, justified = best[j]
        runs = runs_of(ws[i:j])
        lines.append((runs, spread(runs, size, full_width, natural_tracking) if justified
                      else Tracking(natural_tracking)))
        j = i
    return lines[::-1]


def line_items(runs, tracking, size, x, base, marks=None):
    """Coverage items for one line of runs. marks: a list that gets the centre x of each symbol mark (energy symbol,
    ex mark, Prism Star), in order; a phrase mark is set as its phrase in its face, letter-spaced as the line.
    tracking: the letter-spacing, or a Tracking whose word px each word space takes on top."""
    items, cursor = [], x
    word, tracking = word_extra(tracking), float(tracking)
    spaced = {"word": word} if word else {}
    for text, face in runs:
        for mark, part in split_marks(text):
            if mark:
                gap = advance(mark, size)
                if mark in PHRASE_OF:
                    phrase, phrase_face = PHRASE_OF[mark]
                    items.append(dict(text=phrase, face=phrase_face, size=size, x=cursor, base=base, tracking=tracking))
                    cursor += gap + tracking * len(phrase)
                else:
                    if marks is not None:
                        marks.append(cursor + gap / 2)
                    cursor += gap + tracking
            if part:
                items.append(dict(text=part, face=face, size=size, x=cursor, base=base, tracking=tracking, **spaced))
                cursor += (font(face, size).getlength(part.replace(GLUE, " ")) / SS + tracking * len(part)
                           + word * spaces(part))
    return items
