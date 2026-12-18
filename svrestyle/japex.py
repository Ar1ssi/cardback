"""A Japanese Pokemon ex Double Rare (Scarlet & Violet, Mega Evolution) made English in place: japrint.py's in_place
for the ex frame.

Measured on Aura Seeker (M7: Sceptile ex 008, Floatzel ex 020, Mega Absol Z ex 030, Mega Lucario Z ex 057, ...)
registered onto the English layout against Mega Evolution's English Double Rares (me01-me05): the frame is the same in
both languages, piece for piece (name bar, HP, type icon, Stage tab, "Evolves from" strip, Mega badge, weakness row,
rule box: within a pixel); so is the ink of each word, which differs from a full art's (japrint.KEYLINES):
- the name: dark (white on Darkness, the type's ink: compose.name_bar_text's default), a Mega's yellow in a 2 px dark
  outline (MEGA_NAME); the ex logo after it is the same artwork (the card's own is cut and set after the English
  name);
- abilities, attacks and the weakness row's labels: dark, no keyline (the ex frame's panel lightens the art behind
  them); the footer dark in a white keyline (FOOTER);
- the rule box: the same box, its words "exルール" / "ポケモンexがきぜつしたとき、相手はサイドを2枚とる。" where the
  English set "Pokemon ex rule" / "When your Pokemon ex / is Knocked Out, your opponent takes 2 Prize cards." (a Mega:
  "メガシンカexルール", 3 Prize cards). Its words are taken off along its rows from the box's own shade and the English
  lettering set in its inks (exrule.py's way; the Mega lettering lifted off the English Mega ex prints the same way);
- a Mega's badge ("ルカリオがメガシンカしたすがた") under the name bar: the English one ("The Mega-Evolved form of
  Lucario", megarule.rebuilt_badge) set over it.
Words over art are found as japrint finds them on full arts, by part, but as the ex frame inks them: dark strokes
standing out from the panel round them (EX_DARK, EX_LIFT), the ability name's red, the cost icons, the Ability badge.
"""
import re
import warnings

import cv2
import numpy as np

from . import cache, compose, exrule, frame, inpaint, japanese, japrint, layers, megarule, stage, tcg
from .imaging import dilate, fill_holes, grow, hsv, load_rgba, luminance, save_rgba

W, H = 733, 1024
VERSION = 1

DARK = np.array(frame.DARK_INK, np.float32)
MEGA_NAME = (np.array([237, 232, 16], np.float32), (np.array(frame.DARK_INK, np.float32), 2.0, 1.0))  # me01-003/022
FOOTER = (DARK, (compose.WHITE, 2.35, 1.0))       # me01-me05 ex: keyline 2.27-2.49 px
NO_KEY = (DARK, None)

# The name and its logo on the ex name bar: from the Stage tab's end to the bar's swoosh (x), inside the bar (y).
NAME_BOX = (133, 36, 520, 99)
LOGO_SEARCH = (150, 30, 530, 104)     # where the logo is looked for
LOGO_MATCH = 0.6                      # normalised correlation under which no logo is taken to be found
LOGO_REFS = {"ex": "me03-012", "mega": "me01-022"}   # English Double Rares whose own logo is the template
NAME_GROW = 2

# The abilities and attacks: strokes of the text's ink (dark: under EX_DARK luminance, EX_LIFT darker than the panel's
# median round them, MEDIAN px; a Darkness ex's white: over 255 - EX_DARK and EX_LIFT lighter, or white: WHITE_*),
# joined into lines of letters no taller than GLYPH_H (art's shapes are taller); the ability's name in red (RED_*), its
# badge, the cost icons. Which ink: the print's (modern.print_ink: white on Darkness, me01-086, me02-061, M7-054).
MOVES_ZONE = (30, 524, 703, 872)
EX_DARK, EX_LIFT, MEDIAN = 110, 38, 45
WHITE_L, WHITE_SAT = 185, 0.22        # a white letter's luminance over, saturation under (the art's light is coloured)
GLYPH_H = 44                          # px: the tallest a line's joined letters stand (damage figures: 30-34)
GLYPH_MIN = 6                         # px of area: smaller specks are the print's grain
RED_HUE, RED_SAT, RED_VAL = 18, 0.5, 0.45
MOVES_GROW = 2
BADGE_RIM = 6                         # px: the Ability badge's silver rim round its red pill


def is_ex(card):
    """Whether the card (japrint.card_dict's) is a Pokemon ex."""
    return card.get("family") == "ex"


def is_mega(card):
    return is_ex(card) and (card.get("prefix") == "Mega" or str(card.get("name", "")).startswith("Mega "))


def converts(card_id):
    """Whether japex makes this Japanese card's English print: a Scarlet & Violet or Mega Evolution Pokemon ex printed
    as a Double Rare (its full arts are other frames)."""
    from . import tcg as _tcg
    if not japanese.is_japanese(card_id) or not japanese.is_modern(card_id):
        return False
    rec = _tcg.card(card_id)
    return (rec.get("category") == "Pokemon" and (rec.get("name") or "").endswith(" ex")
            and (rec.get("rarity") or "").lower() == "double rare")


# ---------------------------------------------------------------- the name and its logo
def _logo_ref(kind):
    """(rgb, alpha) of an English Double Rare's own ex logo (modern.card_logo), cached."""
    from . import modern
    path = cache.path("assets", f"japex-v{VERSION}-logo-{kind}.png")
    if path.exists():
        rgba = load_rgba(path)
        return rgba[..., :3], rgba[..., 3] / 255
    cid = LOGO_REFS[kind]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sprite, _, _ = modern.card_logo(tcg.scan(cid), modern.read_card(cid))
    rgb, alpha = sprite[0], sprite[1]
    save_rgba(np.dstack([rgb, alpha * 255]), path)
    return rgb, alpha


def find_logo(jp, mega):
    """(x0, y0, alpha HxW over the logo's box) of the ex logo on the print's name bar (the English logo's shape matched
    against it), or None."""
    rgb, alpha = _logo_ref("mega" if mega else "ex")
    x0, y0, x1, y1 = LOGO_SEARCH
    area = np.clip(jp[y0:y1, x0:x1, :3], 0, 255).astype(np.float32)
    mask = (alpha > 0.5).astype(np.float32)
    score = cv2.matchTemplate(area, rgb.astype(np.float32), cv2.TM_CCOEFF_NORMED,
                              mask=np.repeat(mask[..., None], 3, axis=2))
    score = np.nan_to_num(score, nan=-1, posinf=-1, neginf=-1)
    _, best, _, at = cv2.minMaxLoc(score)
    if best < LOGO_MATCH:
        return None
    return x0 + at[0], y0 + at[1], alpha


def logo_sprite(jp, found):
    """The print's own logo as compose.name_bar_text takes one: ((rgb, alpha, x0, y0, (x0, y0)), left, right)."""
    x, y, alpha = found
    h, w = alpha.shape
    rgb = jp[y:y + h, x:x + w, :3].copy()
    cols = np.flatnonzero((alpha > 0.5).any(axis=0))
    return (rgb, alpha, x, y, (x, y)), x + int(cols[0]), x + int(cols[-1]) + 1


def name_mask(jp, found):
    """bool HxW: the Japanese name (what stands out from the bar from the Stage tab to the logo) and the logo."""
    from . import modern
    x0, y0, x1, y1 = NAME_BOX
    out = np.zeros((H, W), bool)
    if found is not None:
        x, y, alpha = found
        h, w = alpha.shape
        logo = np.zeros((H, W), bool)
        logo[y:y + h, x:x + w] = alpha > 0.1
        out |= dilate(logo, NAME_GROW)
        x1 = x + 2
    out |= dilate(modern.ink_in(jp, (x0, y0, x1, y1)), NAME_GROW)
    keep = np.zeros((H, W), bool)
    keep[y0:y1, x0:max(x1, NAME_BOX[2])] = True
    return out & keep


# ---------------------------------------------------------------- abilities, attacks, the weakness row's labels
def text_ink(jp):
    """(fill, None): the ink the print sets its abilities and attacks in: white (a Darkness ex) or dark."""
    from . import modern
    found = modern.print_ink(jp, MOVES_ZONE)
    light = found is not None and float(luminance(found[0][None, None])[0, 0]) > 128
    return (compose.WHITE if light else DARK), None


def _light(ink):
    return float(np.mean(ink[0])) > 128


def _strokes(jp, box, light=False):
    """bool HxW: strokes of the text's ink standing out from the panel round them in box (EX_DARK, EX_LIFT): dark, or
    light."""
    x0, y0, x1, y1 = box
    L = luminance(jp[..., :3])
    pad = MEDIAN
    crop = cv2.copyMakeBorder(np.clip(L[y0:y1, x0:x1], 0, 255).astype(np.uint8), pad, pad, pad, pad,
                              cv2.BORDER_REFLECT)
    bg = cv2.medianBlur(crop, MEDIAN)[pad:-pad, pad:-pad].astype(np.float32)
    sub = L[y0:y1, x0:x1]
    out = np.zeros((H, W), bool)
    if light:                                   # big white digits lift the median round them: white is white too
        _, sat, _ = hsv(jp[y0:y1, x0:x1, :3])
        out[y0:y1, x0:x1] = (sub > 255 - EX_DARK) & ((sub - bg > EX_LIFT) | ((sub > WHITE_L) & (sat < WHITE_SAT)))
    else:
        out[y0:y1, x0:x1] = (sub < EX_DARK) & (bg - sub > EX_LIFT)
    return out


def _glyphs(strokes):
    """strokes kept where they make shapes a line of letters makes (joined by 3 px): no taller than GLYPH_H (bold
    letters join along their line: any length), GLYPH_MIN px at least; art's shapes are taller."""
    joined = cv2.morphologyEx(strokes.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    ok = (st[:, cv2.CC_STAT_HEIGHT] <= GLYPH_H) & (st[:, cv2.CC_STAT_AREA] >= GLYPH_MIN)
    ok[0] = False
    return ok[lab] & (joined > 0)


def red_words(jp, box):
    """bool HxW: red lettering in box (an ability's name)."""
    hue, sat, val = hsv(jp[..., :3])
    red = ((hue < RED_HUE) | (hue > 360 - RED_HUE)) & (sat > RED_SAT) & (val > RED_VAL)
    out = np.zeros((H, W), bool)
    x0, y0, x1, y1 = box
    out[y0:y1, x0:x1] = red[y0:y1, x0:x1]
    return out


def moves_mask(jp, light=False):
    """bool HxW: the Japanese abilities and attacks: their words (glyphs of the text's ink, the ability's red name),
    cost icons and Ability badges."""
    badge = japrint.badges(jp, MOVES_ZONE)
    strokes = _strokes(jp, MOVES_ZONE, light)
    words = _glyphs(strokes) | (red_words(jp, MOVES_ZONE) & ~dilate(badge, 2))
    found = japrint.icons(jp, MOVES_ZONE)
    words |= strokes & (name_rows(found) | text_rows(words))
    discs = japrint._discs(found, ICON_GROW)
    return dilate(fill_holes(words, japrint.COUNTER), MOVES_GROW) | discs | dilate(badge, BADGE_RIM)


# An attack's name and damage stand on its cost icons' row: there the text's ink is taken whatever shape it makes (a
# damage figure touching light art made one tall shape with it: Mega Glimmora ex M7-054's "250"). The icons' discs are
# taken off ICON_GROW px out (their rim and shadow: japrint's 3 px left a grey ring under English text, M7-031).
NAME_ROW, ICON_GROW = 20, 6


LINE_PX, LINE_PAD = 25, 3             # px of found letters that make a row a text line's; rows either side added


def text_rows(words):
    """bool HxW: the rows of the moves zone the found letters make lines of (LINE_PX, LINE_PAD), all across it: a
    glyph whose shape art joins (a line's first letter on a light crystal, M7-054) is taken there all the same."""
    x0, y0, x1, y1 = MOVES_ZONE
    rows = np.zeros(H, bool)
    rows[y0:y1] = words[y0:y1, x0:x1].sum(axis=1) >= LINE_PX
    rows = cv2.dilate(rows.astype(np.uint8)[:, None], np.ones((2 * LINE_PAD + 1, 1), np.uint8))[:, 0] > 0
    out = np.zeros((H, W), bool)
    out[rows, x0:x1] = True
    return out


def name_rows(found):
    """bool HxW: the rows (NAME_ROW px either side) of the attack names, from the cost icons' centres (found), right of
    the icons to the zone's end."""
    out = np.zeros((H, W), bool)
    x1 = MOVES_ZONE[2]
    for cx, cy, r in found:
        out[max(0, int(cy) - NAME_ROW):int(cy) + NAME_ROW + 1, int(cx):x1] = True
    return out


def labels_mask(jp, light=False):
    """bool HxW: the weakness row's Japanese labels (in the text's ink, on the row's band)."""
    out = np.zeros((H, W), bool)
    for box in japrint.LABEL_BOXES:
        out |= _glyphs(_strokes(jp, box, light))
    return dilate(out, MOVES_GROW)


def strip_mask(jp):
    """bool HxW: the Japanese "Evolves from" line's letters on its strip (dark on silver, left of a Mega's badge: from
    stage.MEGA_STRIP_END). They go with the other words to LaMa: the Mega prints bake their foil's glitter into the
    strip, where modern.fill_strip finds no clean body to read its shading off."""
    shape = stage.strip_shape(jp)
    x0, y0, x1, y1 = stage.STRIP
    end = stage.MEGA_STRIP_END - 2
    letters = np.zeros((H, W), bool)
    letters[y0:y1, x0:end] = luminance(jp[y0:y1, x0:end, :3]) < japrint.STRIP_DARK
    return dilate(letters & shape, japrint.STRIP_GROW + 1)


def footer_mask(jp):
    """bool HxW: the set code's box, the number and the rarity letters (dark in a white keyline, as a full art's)."""
    where = japrint._zone(japrint.FOOTER_ZONE)
    out = japrint.text(jp, where).mask() & where
    box = japrint._footer_box(jp)
    return out | box if box is not None else out


# ---------------------------------------------------------------- the rule box
# The Japanese words lie a little outside exrule's runs (the furigana over line 2, the label's longer word): each is
# taken off over its run grown by RULE_REACH px up and down, within the box's ground.
RULE_REACH = 4
MEGA_SOURCES = megarule.SOURCES      # English Mega ex Double Rares: their rule box's lettering


def _lettering(kind, printed):
    """{run: coverage over its box} of the English rule: exrule.lettering for the Pokemon ex rule; the Mega Evolution
    ex rule lifted the same way off English Mega ex prints of that printing (megaex.printing)."""
    if kind == "ex":
        return exrule.lettering(printed)
    from . import megaex
    out = {}
    for name, (box, _, dark) in exrule.RUNS.items():
        path = cache.path("assets", f"japex-v{VERSION}-megarule-{printed}-{name}.png")
        if path.exists():
            out[name] = load_rgba(path)[..., 0] / 255
            continue
        covs = []
        for cid in MEGA_SOURCES:
            try:
                if megaex.printing(cid) != printed:
                    continue
                covs.append(exrule._run(tcg.scan(cid)[..., :3], box, dark)[1])
            except Exception:                    # noqa: BLE001 - a print that will not load is left out
                continue
        if len(covs) < 3:
            raise ValueError(f"too few English Mega ex prints ({len(covs)}) of printing {printed!r} for the Mega "
                             "Evolution ex rule's lettering")
        cov = exrule._words_only(np.median(np.stack(covs), 0))
        v = np.clip(cov * 255, 0, 255)
        save_rgba(np.dstack([v, v, v, np.full_like(v, 255)]), path)
        out[name] = cov
    return out


def rule_printing(jp, mega):
    """The rendering ("a" / "b") whose lettering the box takes: the Pokemon ex rule's "a" (me03, me04: the latest sets'
    but me05); the Mega Evolution ex rule's "b" (me02's plain yellow: on "a"'s olive-shaded yellow the shading joins
    line 1's letters into a shape touching the box's ends, which exrule._words_only drops, their tops with it). The box
    keeps its own inks either way."""
    return "b" if mega else "a"


# Each run's ground, row by row: the span from its first to its last ground pixel (the label's black: luminance under
# LABEL_GROUND; a pill's silver or yellow: exrule.ground's colours) holds the words, whatever touches the rims (the
# Japanese glyphs run to them: exrule's enclosed-hole test leaves them). A word pixel there: WORD_LIFT levels lighter
# (the label) or darker (a pill) than the row's ground (its 10th / 90th percentile).
LABEL_GROUND, WORD_LIFT, WORD_GROW, SOLID_LIFT = 70, 70, 2, 120


def _ground(sub, dark):
    """bool: the run's ground colour (exrule.ground's tests, without its hole filling)."""
    hue, sat, val = hsv(sub)
    if not dark:
        return luminance(sub) < LABEL_GROUND
    yellow = (hue > 35) & (hue < 75) & (sat > 0.45) & (val > 0.45)
    silver = (sat < 0.2) & (luminance(sub) > 120)
    return yellow if yellow.mean() > silver.mean() else silver


def _span(ground):
    """bool: each row's span from its first to its last ground pixel."""
    out = np.zeros_like(ground)
    for y in np.flatnonzero(ground.any(axis=1)):
        xs = np.flatnonzero(ground[y])
        out[y, xs[0]:xs[-1] + 1] = True
    return out


def _take_off(sub, dark):
    """(sub with its words filled along their rows from the ground beside them, the words' bool, their ink or None)."""
    span = _span(_ground(sub, dark))
    L = luminance(sub)
    base = np.zeros((L.shape[0], 1), np.float32)
    for y in np.flatnonzero(span.any(axis=1)):          # the row's ground: its 90th (a pill) / 10th (the label)
        base[y] = np.percentile(L[y, span[y]], 90 if dark else 10)
    lift = (base - L) if dark else (L - base)
    word = span & (lift > WORD_LIFT)
    solid = word & (lift > SOLID_LIFT)
    hole = dilate(word, WORD_GROW) & span
    filled = exrule._fill_rows(sub, hole, known=span)
    ink = np.median(sub[solid], axis=0).astype(np.float32) if solid.sum() > 20 else None
    return np.where(span[..., None], filled, sub), hole, ink, span


def rule_box(art, jp, mega):
    """art with the rule box's Japanese words taken off and the English rule set where the English prints set it, in
    the box's own inks: the Pokemon ex rule, or a Mega's Mega Evolution ex rule."""
    out = art.copy()
    words = _lettering("mega" if mega else "ex", rule_printing(jp, mega))
    inks = {}
    for name, (box, _, dark) in exrule.RUNS.items():
        x0, y0, x1, y1 = box
        gy0, gy1 = y0 - RULE_REACH, y1 + RULE_REACH
        if name == "line1":                  # the Japanese prints nothing beside its label: its shading stays
            continue
        clean, _, ink, _ = _take_off(out[gy0:gy1, x0:x1, :3], dark)
        if ink is not None:
            inks[name] = ink
        out[gy0:gy1, x0:x1, :3] = clean
    for name, (box, _, dark) in exrule.RUNS.items():
        x0, y0, x1, y1 = box
        ink = inks.get(name) if name != "line1" else None      # line 1 holds no Japanese: line 2's ink
        if ink is None:
            ink = inks.get("line2", DARK) if dark else inks.get("label", compose.WHITE)
        cov = words[name]                    # the English words lie inside the box: the same box in both languages
        sub = out[y0:y1, x0:x1, :3]
        out[y0:y1, x0:x1, :3] = sub * (1 - cov[..., None]) + ink * cov[..., None]
        with layers.kind("rule"):
            full = np.zeros((H, W), np.float32)
            full[y0:y1, x0:x1] = cov
            layers.record(full)
    return out


# ---------------------------------------------------------------- the Mega badge
def badge(art, card):
    """art with the English Mega badge ("The Mega-Evolved form of <Pokemon>") over the Japanese one."""
    base = re.sub(r"\s+[XYZ]$", "", str(card.get("name", "")))       # Mega Lucario Z -> its badge names Lucario
    named = dict(card, name=base if base.startswith("Mega ") else f"Mega {base}")
    rgb, alpha = megarule.rebuilt_badge(named)
    x0, y0, x1, y1 = megarule.BADGE
    a = alpha[..., None]
    out = art.copy()
    out[y0:y1, x0:x1, :3] = out[y0:y1, x0:x1, :3] * (1 - a) + rgb * a
    with layers.kind(BADGE_KIND):                # lit on the plate, as the English prints' (not megarule.KIND's cut)
        full = np.zeros((H, W), np.float32)
        full[y0:y1, x0:x1] = alpha
        layers.record(full)
    return out


# ---------------------------------------------------------------- the card
def ex_print(card_id, card, jp):
    """The Japanese ex print in English (RGBA float32), what it sets recorded (layers)."""
    mega = is_mega(card)
    found = find_logo(jp, mega)
    if found is None:
        warnings.warn(f"{card_id}: the ex logo was not found on the name bar: the composers' logo is set")
    ink = text_ink(jp)
    light = _light(ink)
    mask = (name_mask(jp, found) | moves_mask(jp, light) | labels_mask(jp, light)
            | dilate(footer_mask(jp), japrint.MASK_GROW))
    if card["stage"]:
        mask |= strip_mask(jp)
    art = inpaint.inpaint(jp, mask)
    art = japrint.fill_columns(art, japrint.copyright_line(jp))
    with layers.kind("stage"):
        stage.draw(art, card, ("tab",), printed=bool(card["stage"]))
    if card["stage"]:                       # the strip's Japanese letters went with the LaMa pass
        with layers.kind("evolves"):
            stage.evolves_line(art, card["evolves_from"], stage.evolves_right(card))
    if mega:
        art = badge(art, card)
    art = rule_box(art, jp, mega)
    logo = logo_sprite(jp, found) if found is not None else None
    prof = frame.profile(card["type"])
    tmp = art.copy()
    with layers.recording() as rec, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compose.name_bar_text(tmp, card, prof, ex=True, logo=logo,
                              inks={"name": MEGA_NAME} if mega else None)
    japrint._copy_kinds(art, tmp, rec, ("name", "logo"), 3)
    japrint.set_moves(art, card, ink)
    japrint.set_labels(art, ink)
    japrint.set_footer(art, card, FOOTER, None)
    art[..., 3] = jp[..., 3]
    return art


# ---------------------------------------------------------------- holofoil
# An English ex Double Rare's white plate (TCG Live: SunPillar on a regular ex, SvUltra and an etch on a Mega ex) is
# its frame's, the same on every print of its Stage, over the art's: the Pokemon out, the rest lit by the art. So:
# the frame from the English prints' plates (their per-pixel median where FRAME_AGREE of them agree within FRAME_DIFF
# levels, by Stage, regular and Mega apart: SOURCES), the art from the learnt plate (plates.py's "ir": a full art's,
# the same way of lighting), and on the frame what moves with the card's words: the text panel one value (the prints'
# icons sit where theirs do), the name band one value with the ex logo lit on it where it is set (LOGO_LIT; a Mega's
# yellow name too, MEGA_NAME_LIT). Measured on 5 prints a kind and Stage (me01-me06): logo 165-188, a Mega's name
# 162-182, the band 22-33 (a Mega's 34-50), the panel 183-197. Its shader: foil.EX_ULTRA, as foil.build_modern gives
# any ex edited in place (no etch).
SOURCES = {
    "ex": {"Basic": ("me02-018", "me02-029", "me02.5-026", "me02.5-048", "me02.5-058", "me02.5-068", "me02.5-076",
                     "me02.5-079", "me02.5-107", "me02.5-114", "me02.5-142", "me02.5-145", "me02.5-149", "me02.5-162",
                     "me02.5-167", "me03-022", "me03-053", "me03-062", "me04-064", "me05-055", "me06-014",
                     "me06-023", "me06-029", "me06-033", "me06-067", "me06-088"),
           "Stage1": ("me02-036", "me02.5-070", "me02.5-084", "me02.5-137", "me02.5-139", "me02.5-164", "me03-016",
                      "me04-041", "me04-073", "me05-004", "me05-016"),
           "Stage2": ("me02-070", "me02.5-003", "me02.5-111", "me03-012", "me04-003", "me04-055", "me05-045")},
    "mega": {"Basic": ("me01-086", "me01-094", "me01-100", "me01-104", "me02-004", "me02-041", "me02.5-116",
                       "me02.5-172", "me03-047", "me03-055", "me04-035", "me05-027", "me05-048", "me06-011",
                       "me06-047", "me06-069", "me06-084"),
             "Stage1": ("me01-022", "me01-036", "me01-050", "me01-077", "me02-061", "me02-084", "me02.5-047",
                        "me02.5-113", "me02.5-135", "me03-021", "me03-031", "me04-015", "me04-065", "me05-031",
                        "me05-065"),
             "Stage2": ("me01-003", "me01-060", "me02-013", "me02-056", "me02.5-010", "me02.5-022", "me02.5-031",
                        "me02.5-043", "me02.5-061", "me02.5-089", "me02.5-125", "me02.5-152", "me04-022", "me04-048",
                        "me05-008", "me05-038")}}
STAGES = ("Basic", "Stage1", "Stage2")
FRAME_AGREE, FRAME_DIFF = 0.6, 25
PANEL_BOX, PANEL_SAMPLE, PANEL_NEAR, PANEL_CLOSE = (30, 500, 703, 880), (100, 600, 650, 840), 15, 41
BAND_BOX, BAND_SAMPLE = (128, 34, 470, 100), (140, 40, 180, 95)   # the name band left of the HP; where it is read
LOGO_LIT, MEGA_NAME_LIT = 170.0, 170.0
BADGE_KIND = "mega_badge"
# What the plate cuts out (foil.EX_CUT but the HP: the English prints light it, 183 at the median; the card keeps
# its print's), cut with a white keyline round words set in one (the footer: japrint.KEY_CUT).
CUT = tuple(k for k in ("type_icon", "icon", "row_icon", "badge", "ability_name", "text", "row_text", "footer",
                        "stage_text", "portrait", "evolves", "rule"))


def frame_plate(kind, stage_name):
    """(value HxW 0..255, alpha HxW 0..1): the plate of the ex frame (kind "ex" | "mega") at a Stage, from the English
    prints' plates (cached)."""
    from . import foil
    path = cache.path("assets", f"japex-v{VERSION}-plate-{kind}-{stage_name}.png")
    if path.exists():
        rgba = load_rgba(path)
        return rgba[..., 0], rgba[..., 3] / 255
    plates = np.stack([foil.plate(foil.printings(c)["base"]) for c in SOURCES[kind][stage_name]])
    med = np.median(plates, axis=0)
    agree = (np.abs(plates - med) < FRAME_DIFF).mean(axis=0)
    alpha = cv2.GaussianBlur((agree > FRAME_AGREE).astype(np.float32), (0, 0), 1.0)
    x0, y0, x1, y1 = PANEL_SAMPLE
    panel_value = float(np.median(med[y0:y1, x0:x1]))
    x0, y0, x1, y1 = PANEL_BOX
    near = np.zeros((H, W), bool)
    near[y0:y1, x0:x1] = np.abs(med[y0:y1, x0:x1] - panel_value) < PANEL_NEAR
    near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((PANEL_CLOSE, PANEL_CLOSE), np.uint8)) > 0
    panel = fill_holes(near)
    med[panel], alpha[panel] = panel_value, 1.0
    x0, y0, x1, y1 = BAND_SAMPLE
    band_value = float(np.median(med[y0:y1, x0:x1]))
    x0, y0, x1, y1 = BAND_BOX
    med[y0:y1, x0:x1], alpha[y0:y1, x0:x1] = band_value, 1.0
    v = np.clip(med, 0, 255)
    save_rgba(np.dstack([v, v, v, np.clip(alpha * 255, 0, 255)]), path)
    return v.astype(np.float32), alpha.astype(np.float32)


def plate(front, every, card):
    """The white plate (HxW 0..255) of the converted ex: its frame's (frame_plate), its art's learnt (japrint._learnt),
    the logo (and a Mega's name) lit where set, what CUT names cut out. front: the card as rendered; every: {kind:
    coverage} of what is printed on it where the composers set it."""
    from . import foil
    mega = is_mega(card)
    value, alpha = frame_plate("mega" if mega else "ex", STAGES[min(int(card.get("stage") or 0), 2)])
    img = value * alpha + japrint._learnt(front, "ir") * (1 - alpha)
    if "logo" in every:
        img = np.maximum(img, LOGO_LIT * np.clip(every["logo"], 0, 1))
    if mega and "name" in every:
        img = img * (1 - every["name"]) + MEGA_NAME_LIT * every["name"]
    keyed = {k: (grow(v, japrint.KEY_CUT) if k == "footer" else v) for k, v in every.items()}
    img = foil.cut(foil.ex_stage(img, every), keyed, CUT)
    return img * (front[..., 3] / 255)
