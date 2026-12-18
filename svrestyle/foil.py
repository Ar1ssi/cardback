"""Holofoil for restyled cards the way Pokemon TCG Live draws it: a 1024x1024 front and white-plate masks in the
game's texture layout (the 733x1024 card plus 145 px of bleed each side, tcg.BLEED_X), and the shader / material
to draw them with. Needs a TCG Live extract (tcg.TCGLIVE): the masks start from the game's own plates.

The foil is the target era's:
- ex: Mega ex's foil (SvUltra, EX_ULTRA) on the plate below; SunPillar with the TEX_SouthernCross pattern (EX_FOIL, as
  on every SV ex in refs.TYPES) is the old default, now only a Scarlet & Violet ex's own print before it is swapped.
  Its white plate is the V card's own plate for the art (the Pokemon left out of the foil, as the game drew it),
  with what the V frame and text covered filled in, and Absol ex's plate for the SV frame; the HP, icons and text
  drawn on it are cut out (black), the ex logo is Absol's, the name takes the bar's value (as Absol's does).
- Mega Evolution: SvHolo on the art window when the old card's base printing was foil (the old plate's art
  window, Pokemon left out), and on every card a FlatSilver reverse holo in Sword & Shield's (Gen 8) pattern of the
  card's type (gen8_plate): where Mega Evolution's reverse plate (me1 Abra for Basics, Meganium for Stage cards,
  with the reference card's icons, Ability badge, Ability name and footer filled in, then this card's cut out)
  shows foil. 1-prize Pokemon kept as printed and Trainers take the Gen 8 reverse holo too.

Stage pieces (stage.py): SV ex plates print the tab, ring and strip in the frame's silver value (Alakazam ex's), with
the tab's letters, the portrait and the "Evolves from" line left out; on every other plate they are left out. Where
the tab's lettering changes, the plate first takes the tab's own value around it (retab).

What a composer drew comes from layers.recording(): every stamp and sprite is recorded under its kind.
"""
import functools
import io
import json
import re
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import bwr, cache, compose, dual, edit, frame, irex, layers, logo30, mecompose, medallion, meframe, refs, retype, stage, tcg
from .imaging import dilate, hsv

W, H = 733, 1024
TEX = 1024
ASSET_VERSION = "2"

# (shader, material, cast-and-cure pattern), as TCG Live's MaterialManifests name them
EX_FOIL = ("TPCi/Cards3D/HoloFoil/SunPillar", "MAT_Cards3D_SunPillar", "TEX_SouthernCross")
ME_HOLO = ("TPCi/Cards3D/HoloFoil/SvHolo", "MAT_Cards3D_SvHolo", None)
ME_REVERSE = ("TPCi/Cards3D/HoloFoil/FlatSilver", "MAT_Cards3D_FlatSilver", None)
ME_ULTRA = "TPCi/Cards3D/HoloFoil/SvUltra"      # a Mega ex Double Rare's shader
# The default for an ex Double Rare (a V or GX made ex, a Scarlet & Violet ex edited in place): Mega ex's, not SunPillar's
# diagonal lines. Its plate is the ex card's own; the etch Mega ex prints is left out (white: nothing etched).
EX_ULTRA = (ME_ULTRA, "MAT_Cards3D_SvUltra", None)
NON_FOIL = "NonFoil"      # in the material name of a non-foil printing (old bundles: Standard_NonFoil_J)

# Drawn kinds left out of the foil (black on the plate).
STAGE_CUT = ("stage", "stage_text", "portrait", "evolves", "mega_rule")     # mega_rule: megarule.KIND
EX_CUT = ("hp", "type_icon", "icon", "row_icon", "badge", "ability_name", "text", "row_text", "footer",
          "stage_text", "portrait", "evolves", "mega_rule")
ME_REVERSE_CUT = ("icon", "row_icon", "badge", "ability_name", "footer") + STAGE_CUT
# Edits to the text blocks on cards edited in place (abilities and attacks, the weakness row), and the kinds they
# draw. Their plates are the card's own foil field where the old block's cut-outs were (block_cutout_value).
BLOCKS = ("moves", "row")
BLOCK_KINDS = {"moves": ("text", "icon", "badge", "ability_name"), "row": ("row_icon", "row_text")}
# Scarlet & Violet Trainers: TCG Live's reverse holo, the Poké Ball pattern plate every Trainer of Scarlet & Violet's sets
# (sv01 to sv08.5) shares; one print per kind (the plates differ only in the header's lettering and the rule pill).
# Mega Evolution's Trainers print a plain plate. What a print cuts out of it is its footer (the illustrator, the boxes).
TRAINER_FOIL_REFS = {"Item": "sv01-168", "Supporter": "sv01-166", "Stadium": "sv01-167", "Tool": "sv01-169"}
TRAINER_REVERSE_CUT = ("footer", "gx_banner")      # (a Z-Crystal's GX banner, zgx.py: dark ink, no foil)
# Gen 8 (Sword & Shield) reverse holo, the standard on every 1-prize Pokemon and every Trainer but ACE SPEC: TCG Live's
# chevron pattern, the card's type's symbol in each tile (Trainers: Poke Balls). Per type a Basic whose plate prints
# the pattern with the fewest marks (Ultra Ball for Trainers); its cut-outs, its weakness row and footer (from
# GEN8_ROWS_FROM: the row's icons and the footer's marks are not all black) and GEN8_HOLES (white lettering the foil
# runs through, a Trainer's header) are filled from the pattern GEN8_PERIOD px up or down. Fairy, which Sword & Shield
# does not print, is Psychic's with the Fairy symbol (fairy.coin_symbol) set in each tile (gen8_swapped).
GEN8_REFS = {"Grass": "swsh4-10", "Fire": "swsh2-31", "Water": "swsh2-39", "Lightning": "swsh4-53",
             "Psychic": "swsh4-67", "Fighting": "swsh4-90", "Darkness": "swsh8-162", "Metal": "swsh4-123",
             "Dragon": "swsh9-110", "Colorless": "swsh4-143", "Trainer": "swsh9-150"}
GEN8_DERIVED = {"Fairy": "Psychic"}
GEN8_VERSION = "1"
GEN8_PERIOD = 120               # px: the chevrons repeat this far down each column
GEN8_FACE = (32, 30, 702, 996)  # x0, y0, x1, y1: the part of the plate the pattern covers (not the card's rim)
GEN8_ROWS_FROM = 876
GEN8_HOLES = {"Darkness": ((0, 0, W, 108), (0, 630, W, 715)),   # Carvanha's name and HP, its attack
              "Trainer": ((0, 0, W, 140),)}                     # the header: TRAINER and the kind
GEN8_LIT = (36, 56)             # plate levels: a reverse plate shows no foil up to the first (SV's dark ground is
                                # 20-30), all from the second on (its pattern's darkest is 59-65)
GEN8_HEADER = 130              # px: a Gen 9 Trainer plate's header ends above this
# Symbols set in each tile (gen8_swapped): the base's own symbol is where these types' templates differ from it
GEN8_PEERS = ("Grass", "Fire", "Water", "Lightning", "Fighting", "Metal", "Colorless")
GEN8_SYMBOL_DIFF = 18           # plate levels: a symbol differs from its tile by more than this
GEN8_SYMBOL_REACH = 40          # px round a tile's centre its symbol lies in
GEN8_PANEL = (530, 860)         # y range the tile centres are found in (the print's own pattern)
GEN8_SV_REFS = {"basic": "sv01-001", "stage": "sv01-002"}   # Sprigatito, Floragato: the SV frame's reverse plates
EX_STAGE_REF = "sv03.5-065"   # Alakazam ex (Stage 2): its plate gives the SV ex Stage pieces' foil value
ME_REVERSE_REFS = {"basic": "me01-054", "stage": "me01-010"}   # Abra, Meganium: their reverse plates
FILL_GROW = 4      # px around a reference card's own marks that are filled in when its plate becomes a template
PANEL_INSET = 6    # the Mega Evolution text panel (meframe.PANEL) less its rim: all foil but the marks on it
BLOCK_REACH = 3     # px: a block's printed cut-outs may sit this far from where the composers set its ink
BLOCK_SHOWN = 0.3   # share of a kind's ink that must fall on cut-outs for the plate to cut that kind out
BLOCK_RIM = 6       # px round an old block's ink (moved onto its print) that its print on the plate may reach
BLOCK_ON = 0.7      # share of a cut-out shape on that rim for the whole shape to be the block's (a badge, an icon)
BLOCK_SIGMA = 12    # px the plate round a block's ink is read over (ink_value): into the middle of a Mega ex's white
                    # badge, whose silver rim prints as the plate round it
FOOTER_ZONE = (40, 935, 330, 996)   # x0, y0, x1, y1: illustrator, regulation mark, set code, number, rarity
ROW_REACH = 40     # px either side a filled pixel takes its row's value from
BADGE_ETCH = "me02.5-152"   # Mega Dragonite ex: its etch edges an Ability badge's pill (a Mega ex given an Ability)
# ex plates that light the Ability badge (a white pill, its word cut out): Mega ex (me02.5-152, me04-022, me01-003)
# and Scarlet & Violet ex (sv05-104, sv03.5-003). An ex given an Ability takes BADGE_ETCH's badge on these.
LIT_BADGES = (ME_ULTRA, EX_FOIL[0])
ETCH_GROW = 4      # px round a new icon or badge kept clear of other etch
ETCH_OWN = {"icon": 2, "row_icon": 2, "badge": -1}   # px round an icon or badge its own etch reaches (negative:
ETCH_OFF = {"icon": 2, "row_icon": 2, "badge": 1}    # inside it), and what taking it off takes (etched)
WORDS = ("text", "ability_name")   # kinds of print the etch cuts out of the art's etch (etch_words)
ETCH_INK_REACH = 3   # px: name-bar print (a Mega ex's HP) may be etched this far from where the composers set it
ETCHED = 128       # etch value under which a pixel is etched
WORD_REACH = 2     # px round the old words' letters (moved onto the print) their holes in the etch may reach
WORD_GAP = 6       # px: a hole closes with solid etch this near on both sides of it (across or up and down),
WORD_PASSES = 4    # and closed holes count as solid for the next pass
EX_FILL_GROW = 5   # Absol's plate: its HP digits are a little bolder there than as set here
BORDER_FOIL = 255  # the SV ex border on Absol's plate where its art does not spill over: all foil
# A card's own foil field (field()): its plate with what is printed on it taken off.
MARK_DARK = 48       # plate value below which a pixel is a cut-out (text, icons, art window), not foil
MARK_GROW = 3        # px around cut-outs: their anti-aliased rims
PEERS = 24           # plates a card's foil field is rebuilt from
PEER_SIZE = 128      # px: plates are compared at this size
PEER_SHARED = 0.12   # share of the card both plates must show foil on to be compared
PEER_MATCH = 0.5     # correlation of two plates' detail for them to share foil shapes
FIT_RADII = (16, 40, 90)   # px: windows a peer is fitted to the card in
FIT_MIN = 0.15       # share of a window the card and the peer must both show foil on for the fit
FIT_EPS = 25.0       # plate levels squared: keeps the gain sane on flat foil
FIT_GAIN = 3.0
FIT_TOL = 6.0        # plate levels: fits this much worse weigh e times less
BRIDGE_SIGMAS = (6, 12, 24, 48, 96, 192)   # px: blurs that bridge what no peer shows
OWN_FEATHER = 3      # px: soft edge between a card's own foil and the template's
# A type change between white words (Darkness) and dark ones: reverse plates cut white lettering out and run the foil
# through dark lettering (every ME type's plates, me1-me2), so the card's lettering and the row's labels follow.
TYPE_TEXT = ("name", "hp", "text", "row_text")          # kinds an edit sets in the type's word ink
LETTERING_ZONES = [(0, 0, W, 100), (0, 512, W, 914)]    # name bar; panel and weakness row (not the footer, always cut)
LABEL_REF, LABEL_HEIGHT = "me01-087", 16   # Spiritomb (Darkness): its reverse plate cuts the row's labels; px tall
GRAIN_SIGMA, GRAIN_SIZE, GRAIN_NEAR = 3, 0.7, 12   # px: the plate's grain is finer than GRAIN_SIGMA; its specks'
                                                 # size; it is read this near the fills
LETTER_FILL, LETTER_REACHED = (2, 5, 12, 30), 1e-3   # px blurs of the foil round a lettering cut-out that fill it
LETTER_MAX = 2000        # px: a cut-out shape larger than this is no lettering
LETTER_RIM = 6           # px round a cut-out the plate still shows it (its edge brightens up to 233 against 229)
SPECK_MAX, SPECK_REACH = 120, 8   # px: a cut-out this small this near the lettering is part of it
OWN_KNOWN = 0.5      # field's own weight above which a filled cut-out is the card's foil, not a guess
# How a card's own plate prints a kind of ink (ink_value)
INK_MIN = 20         # px: less printed ink than this is not judged
INK_CLEAR = 2        # px: the ground is read this far out from all the ink
INK_SIGMA = 4        # px: and interpolated over this
INK_VISIBLE = 24     # plate levels: ink this far from its ground shows on the plate (block compression: ~10)
TAB_BIN = 8          # plate levels per histogram bin when finding the tab's own value
# An ACE SPEC plate cuts the text out a little bolder than the print sets it: the set text's coverage is raised by
# this, fitted on Prime Catcher's effect text (dark plate pixels in it: 10754 printed, 10142 set again)
ACE_CUT_GAIN = 6.0
INK_AREA = 10        # px around a kind's ink that its taking off may reach (modern REACH + MARK_GROW + rims)


# ---------------------------------------------------------------- TCG Live data
@functools.lru_cache(maxsize=1)
def _manifests():
    """bundle -> [MaterialManifest records] from the extract's cardart/manifests.jsonl."""
    out = {}
    with open(Path(tcg.TCGLIVE, "cardart", "manifests.jsonl"), encoding="utf-8") as f:
        for line in f:
            records = json.loads(line)
            if records:
                out[records[0]["bundle"]] = records
    return out


def printings(card_id):
    """{'base': record, 'reverse': record or None} of the card's TCG Live printing (record: MaterialManifest JSON). A
    Japanese card's are its English print's, made by japrint.printings (their plates by path: "_png")."""
    if not tcg.TCGLIVE:
        raise SystemExit("foil needs a Pokemon TCG Live extract: pass --tcglive DIR (or set SVRESTYLE_TCGLIVE)")
    from . import japanese
    if japanese.is_japanese(card_id):
        from . import japrint
        return japrint.printings(card_id)
    from . import reveals
    if reveals.is_card(card_id) and tcg._revealed(tcg._set_of(card_id)):   # revealed before TCG Live has it
        return reveals.printings(card_id)
    set_id, number = tcg.tcglive_id(card_id).rsplit("_", 1)
    records = _manifests().get(f"{set_id}_en_{int(number):03d}")
    if not records:
        raise ValueError(f"{card_id}: no MaterialManifest in the TCG Live extract")
    by = {r["manifest"]: r for r in records}
    return {"base": by.get("MaterialManifest"), "reverse": by.get("MaterialManifest_ph")}


def is_foil(record):
    return bool(record) and NON_FOIL not in (record.get("_f") or "") + (record.get("_s") or "")


def plate(record):
    """The record's white plate in card space: float32 733x1024, 0 (no foil) .. 255. A foil printing without a
    plate is foil all over."""
    name = record.get("_w")
    if record.get("_png"):                       # a plate made here (japrint.printings)
        img = Image.open(record["_png"]).convert("L").resize((TEX, TEX), Image.BICUBIC)
        return np.asarray(img, np.float32)[:, tcg.BLEED_X:tcg.BLEED_X + W].copy()
    if not name:
        return np.full((H, W), 255, np.float32)
    png = Path(tcg.TCGLIVE, "cardart", "masks", name.split("_")[0], f"{name}.png")
    if png.exists():
        img = Image.open(png)
    else:
        import UnityPy
        bundle = Path(tcg.TCGLIVE, "cardart", "bundles", record["bundle"])
        img = next(o.read().image for o in UnityPy.load(str(bundle)).objects
                   if o.type.name == "Texture2D" and o.peek_name() == name)
    img = img.convert("L").resize((TEX, TEX), Image.BICUBIC)
    return np.asarray(img, np.float32)[:, tcg.BLEED_X:tcg.BLEED_X + W].copy()


_fills = cache.Recent(24 << 20)           # fill's last answers (plates as bytes), by plate, hole and radius


def fill(img, where, radius=5):
    """Fill the `where` pixels of a 0..255 plate from their surroundings."""
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    hole = where.astype(np.uint8)
    key = cache.digest(u8, hole, radius)     # a card set again mostly fills the plate it filled before: kept
    held = _fills.get(key)
    if held is None:
        held = cv2.inpaint(u8, hole, radius, cv2.INPAINT_TELEA)
        _fills.put(key, held, held.nbytes)
    return held.astype(np.float32)


def fill_rows(img, where, reach=ROW_REACH):
    """Fill the `where` pixels with the median of their row's unfilled pixels within `reach`: for plates whose
    shapes run across (the weakness row's lines), where inpainting leaves crosses. Pixels with none in reach
    (inside long marks) are inpainted."""
    out = img.copy()
    left = np.zeros_like(where)
    for y in np.flatnonzero(where.any(axis=1)):
        keep = ~where[y]
        for x in np.flatnonzero(where[y]):
            lo, hi = max(0, x - reach), min(W, x + reach + 1)
            near = img[y, lo:hi][keep[lo:hi]]
            if near.size:
                out[y, x] = np.median(near)
            else:
                left[y, x] = True
    return fill(out, left) if left.any() else out


def _plate_file(record):
    if record.get("_png"):
        return Path(record["_png"])
    name = record.get("_w")
    png = Path(tcg.TCGLIVE, "cardart", "masks", name.split("_")[0], f"{name}.png") if name else None
    return png if png and png.exists() else None


def _thumb(png):
    """A plate PNG at PEER_SIZE, card part only, float32 0..255."""
    img = Image.open(png).convert("L").resize((PEER_SIZE, PEER_SIZE), Image.BOX)
    a = np.asarray(img, np.float32)
    x0 = round(tcg.BLEED_X * PEER_SIZE / TEX)
    return a[:, x0:x0 + round(W * PEER_SIZE / TEX)]


def _detail(thumb):
    return thumb - cv2.GaussianBlur(thumb, (0, 0), 3)


def _foil_at(thumb):
    return cv2.erode((thumb >= MARK_DARK).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def peers(record):
    """Other printings of the same set and kind (base / reverse) whose plates have this one's foil shapes (the
    detail correlates where neither is cut out): the same pattern under other cards' text. Most alike first."""
    own_png = _plate_file(record)
    if own_png is None:
        return []
    set_id = record["bundle"].split("_en_")[0]
    own = _thumb(own_png)
    own_ok, own_detail = _foil_at(own), _detail(own)
    out = []
    for bundle, records in _manifests().items():
        if bundle == record["bundle"] or bundle.split("_en_")[0] != set_id:
            continue
        other = next((r for r in records if r["manifest"] == record["manifest"]), None)
        png = _plate_file(other) if other and is_foil(other) else None
        if png is None:
            continue
        thumb = _thumb(png)
        both = own_ok & _foil_at(thumb)
        if both.mean() < PEER_SHARED:
            continue
        a, b = own_detail[both], _detail(thumb)[both]
        spread = np.sqrt((a * a).mean() * (b * b).mean())
        alike = (a * b).mean() / spread if spread > 0.5 else 0
        if alike >= PEER_MATCH:
            out.append((alike, other))
    out.sort(key=lambda t: -t[0])
    return [r for _, r in out[:PEERS]]


def _box(img, r):
    return cv2.boxFilter(img, -1, (2 * r + 1, 2 * r + 1), normalize=False)


def transfer(img, ok, others, radius):
    """Predict img where it is not ok from other plates of the same pattern: around each pixel, each other plate is
    fitted to img (gain and offset, on the pixels both show), and the fits are blended by how well they hold there.
    -> (prediction, bool: predicted). others: [(plate, its ok)]."""
    num = np.zeros((H, W), np.float32)
    den = np.zeros((H, W), np.float32)
    for other, other_ok in others:
        m = (ok & other_ok).astype(np.float32)
        n = _box(m, radius)
        enough = n > FIT_MIN * (2 * radius + 1) ** 2
        n = np.maximum(n, 1)
        mo, mi = _box(other * m, radius) / n, _box(img * m, radius) / n
        cov = _box(other * img * m, radius) / n - mo * mi
        var = _box(other * other * m, radius) / n - mo * mo
        gain = np.clip(cov / (var + FIT_EPS), 0, FIT_GAIN)
        offset = mi - gain * mo
        guess = gain * other + offset
        err = _box(np.abs(img - (gain * other + offset)) * m, radius) / n
        w = np.where(enough & other_ok, np.exp(-err / FIT_TOL), 0).astype(np.float32)
        num += w * guess
        den += w
    have = den > 1e-3
    return np.where(have, num / np.maximum(den, 1e-6), 0).astype(np.float32), have


def bridge(img, gaps):
    """Fill gaps with the foil around them, smoothly (normalised blurs, wider until every gap is reached): for the
    art window, where inpainting draws streaks to the middle."""
    out = img.copy()
    known = ~gaps
    left = gaps.copy()
    for sigma in BRIDGE_SIGMAS:
        value, weight = _smooth(img, known, sigma)
        take = left & (weight > 0.02)
        out[take] = value[take]
        left &= ~take
    out[left] = float(np.median(img[known])) if known.any() else 255
    return out


def _smooth(img, ok, sigma):
    """Gaussian blur of img over the ok pixels only (normalised convolution), and how much ok each pixel saw."""
    weight = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sigma)
    value = cv2.GaussianBlur(np.where(ok, img, 0).astype(np.float32), (0, 0), sigma)
    return value / np.maximum(weight, 1e-6), weight


def field(record):
    """The printing's own foil with everything printed on it taken off -> (plate, own: 0..1 how much of each pixel
    is this printing's foil). Cut-outs (text, icons, figure) are filled from the same set's printings of the same
    kind that share its foil shapes (peers), whose text and icons sit elsewhere, toned to this card's own foil
    around each gap (transfer). What no peer shows either (the art window, a border without foil) is bridged
    smoothly and is not own. Restyled plates keep this card's pattern and strength where it has them: the target
    era's template says where the foil goes, and gives it where this card has none."""
    def build():
        img = plate(record)
        marks = dilate(img < MARK_DARK, MARK_GROW)
        if not marks.any():
            return img, np.ones((H, W), np.float32)
        others = []
        for other in peers(record):
            p = plate(other)
            others.append((p, ~dilate(p < MARK_DARK, MARK_GROW)))
        out = img.copy()
        left = marks.copy()
        for radius in FIT_RADII:                     # tight fits first; wider ones reach the middle of big gaps
            if not others or not left.any():
                break
            guess, have = transfer(img, ~marks, others, radius)
            take = left & have
            out[take] = guess[take]
            left &= ~take
        own = cv2.GaussianBlur((~left).astype(np.float32), (0, 0), OWN_FEATHER)
        if left.any():
            out = bridge(out, left)
        speckless = cv2.medianBlur(np.clip(out, 0, 255).astype(np.uint8), 5).astype(np.float32)
        out[marks] = speckless[marks]        # peers' fits leave single-pixel misses on text rims
        return out, own * 255

    stem = f"field-{record['bundle']}-{record['manifest']}"
    paths = [cache.path("assets", f"foil-v{ASSET_VERSION}", f"{stem}{end}.png") for end in ("", "-own")]
    if not all(path.exists() for path in paths):
        for path, img in zip(paths, build()):
            Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    img, own = (np.asarray(Image.open(path), np.float32) for path in paths)
    return img, own / 255


def cut(img, drawn, kinds):
    """Black out what was drawn of the given kinds."""
    cover = np.zeros((H, W), np.float32)
    for k in kinds:
        if k in drawn:
            np.maximum(cover, drawn[k], out=cover)
    return img * (1 - np.clip(cover, 0, 1))


def _cached(name, build):
    path = cache.path("assets", f"foil-v{ASSET_VERSION}", name)
    if path.exists():
        return np.asarray(Image.open(path), np.float32)
    img = build()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    return img


# ---------------------------------------------------------------- templates
@functools.lru_cache(maxsize=1)
def _absol():
    """Absol ex's plate and what the composer draws on its name bar (calibrated on Absol: same places)."""
    with layers.recording() as drawn:
        compose.name_bar_text(np.zeros((H, W, 4), np.float32), {"prefix": "", "name": "Absol", "hp": "210"},
                              frame.profile("Darkness"))
    return plate(printings(refs.ABSOL.card_id)["base"]), drawn


def ex_template():
    """Absol ex's plate with its name, ex logo and HP filled in, and its border plain foil (Absol's art spills
    over its border, and the plate with it)."""
    def build():
        absol, drawn = _absol()
        marks = (drawn["name"] > 0.1) | (drawn["logo"] > 0.1) | (drawn["hp"] > 0.1)
        out = fill(absol, dilate(marks, EX_FILL_GROW))
        out[:, :frame.INNER_X0] = out[:, frame.INNER_X1:] = out[frame.PANEL_Y1:] = BORDER_FOIL
        return out

    return _cached("ex-template.png", build)


def put_logo(out, logo):
    """Absol's ex logo plate, moved to where this card's logo was drawn (same height, other x)."""
    absol, drawn = _absol()
    cols = lambda a: np.flatnonzero(a.max(axis=0) > 0.5)
    dx = int(cols(logo)[0] - cols(drawn["logo"])[0])
    moved = np.roll(absol, dx, axis=1)
    return out * (1 - logo) + moved * logo


def me_reverse_template(stage):
    """Mega Evolution reverse-holo plate for a Basic (stage 0) or Stage card, the reference card's own marks
    filled in."""
    which = "stage" if stage else "basic"
    ref = ME_REVERSE_REFS[which]

    def build():
        with layers.recording() as drawn:
            mecompose.compose_card(ref)
        marks = cut(np.ones((H, W), np.float32), drawn, ME_REVERSE_CUT) < 0.9
        reverse = plate(printings(ref)["reverse"])
        # On the panel, take every dark mark: TCGdex spells energy in words, so the reference's attacks are not
        # always set where its print has them.
        x0, y0, x1, y1 = mecompose.meframe.PANEL
        i = PANEL_INSET
        out = reverse.copy()
        fx0, fy0, fx1, fy1 = FOOTER_ZONE
        for zx0, zy0, zx1, zy1 in ((x0 + i, y0 + i, x1 - i, y1 - i), (fx0, fy0, fx1, fy1)):
            zone = np.zeros((H, W), bool)
            zone[zy0:zy1, zx0:zx1] = True
            dark = dilate(zone & (reverse < 128), FILL_GROW) & zone
            out[dark] = np.median(reverse[zone & ~dark])       # both zones are one flat value
            marks &= ~zone
        return fill_rows(out, dilate(marks, FILL_GROW))

    return _cached(f"me-reverse-{which}.png", build)


@functools.lru_cache(maxsize=1)
def ex_stage_value():
    """Plate value of the SV ex ring and strip (Alakazam ex)."""
    pieces = (meframe.stage_sprite(2)[..., 3] > 240) & stage.part_mask(("ring", "strip"))
    return float(np.median(plate(printings(EX_STAGE_REF)["base"])[pieces]))


def _tab_letters(img, drawn):
    """(bool HxW: the tab lettering the plate prints where a tab was pasted, the tab's own value) or None."""
    where = drawn.get("stage_tab", np.zeros((H, W), np.float32)) > 0.05
    box = np.zeros((H, W), bool)
    x0, y0, x1, y1 = stage.LETTER_BOX
    box[y0:y1, x0:x1] = True
    letters_at = box & where
    if letters_at.sum() < INK_MIN:
        return None
    # the tab's own value: the commonest there (letters are thin strokes on it; the rim around differs)
    counts = np.bincount(np.clip(img[letters_at] / TAB_BIN, 0, 255 // TAB_BIN).astype(int), minlength=256 // TAB_BIN + 1)
    common = int(np.argmax(np.convolve(counts, np.ones(3), "same")))
    near = letters_at & (np.abs(img / TAB_BIN - (common + 0.5)) <= 1.5)
    tab = float(np.median(img[near]))
    return letters_at & (np.abs(img - tab) > INK_VISIBLE), tab


def tab_letter_value(img, drawn):
    """The plate value of the tab's printed letters, or None when the plate does not show them."""
    found = _tab_letters(img, drawn)
    if found is None or found[0].sum() < INK_MIN:
        return None
    return float(np.median(img[found[0]]))


def retab(img, drawn):
    """Old tab letters off the plate where a new tab was pasted: the letters it prints and the new ones' place take
    the tab's own value. The rest of the tab stays as printed."""
    found = _tab_letters(img, drawn)
    if found is None:
        return img
    old, tab = found
    new = drawn.get("stage_text", np.zeros((H, W), np.float32)) > 0.05
    where = (dilate(old, 1) | new) & (drawn["stage_tab"] > 0.05)
    out = img.copy()
    out[where] = tab
    return out


def ex_stage(img, drawn):
    """SV ex plate: the Stage pieces drawn take the frame's silver value."""
    if "stage" not in drawn:
        return img
    return img * (1 - drawn["stage"]) + ex_stage_value() * drawn["stage"]


# ---------------------------------------------------------------- masks per card
def ex_plate(card_id, drawn, alpha):
    """White plate of a V or GX card restyled as ex (compose.compose, hybrid)."""
    art = plate(printings(card_id)["base"])
    covered, d, top = compose.old_text_mask(card_id)
    # the art moved down with the art scan (swsh.clean, gx.clean)
    art[d:], art[:d] = art[:-d].copy(), art[0]
    moved = np.empty_like(covered)
    moved[d:], moved[:top + d] = covered[:-d], True
    art = fill(art, moved)
    framed = drawn.get("frame", np.zeros((H, W), np.float32))
    out = art * (1 - framed) + ex_template() * framed
    if "logo" in drawn:
        out = put_logo(out, drawn["logo"])
    return cut(ex_stage(retab(out, drawn), drawn), drawn, EX_CUT) * (alpha / 255)


def me_holo_plate(card_id, card, drawn, alpha):
    """SvHolo plate of a regular card restyled as Mega Evolution: the old plate's art window only."""
    old = plate(printings(card_id)["base"])
    if logo30.carries(card_id) and not logo30.keeps(card):      # the art is made without the 30th Celebration logo
        old = logo30.plate_off(old, card_id)
    if card.get("old_stage"):
        boxes = np.zeros((H, W), bool)
        for x0, y0, x1, y1 in mecompose.OLD_STAGE_OVERLAY:
            boxes[y0:y1, x0:x1] = True
        old = fill(old, boxes)
    x0, y0, x1, y1 = mecompose.meframe.ART
    out = np.zeros((H, W), np.float32)
    out[y0:y1, x0:x1] = old[y0:y1, x0:x1]
    return cut(out, drawn, STAGE_CUT) * (alpha / 255)


def me_reverse_plate(card, drawn, alpha):
    """Mega Evolution reverse holo: the template's plain FlatSilver plate, as every Mega Evolution card prints it,
    whatever pattern the old card's reverse had (Sword & Shield chevrons, XY and Sun & Moon type symbols)."""
    return cut(retab(me_reverse_template(card["stage"]), drawn), drawn, ME_REVERSE_CUT) * (alpha / 255)


# ---------------------------------------------------------------- Gen 8 reverse holo
def _gen8_filled(card_id, holes=()):
    """The reference's reverse plate with its cut-outs, its weakness row and footer and `holes` ((x0, y0, x1, y1)
    boxes) filled from the pattern GEN8_PERIOD px up or down, the nearest first: the pattern over the whole face."""
    img = plate(printings(card_id)["reverse"])
    x0, y0, x1, y1 = GEN8_FACE
    face = np.zeros((H, W), bool)
    face[y0:y1, x0:x1] = True
    valid = face & ~dilate(img < MARK_DARK, MARK_GROW)
    valid[GEN8_ROWS_FROM:] = False
    for bx0, by0, bx1, by1 in holes:
        valid[by0:by1, bx0:bx1] = False
    out, left = img.copy(), face & ~valid
    for k in range(1, H // GEN8_PERIOD + 1):
        for s in (k * GEN8_PERIOD, -k * GEN8_PERIOD):
            src, moved = np.zeros((H, W), bool), np.zeros((H, W), np.float32)
            if s > 0:
                src[:-s], moved[:-s] = valid[s:], img[s:]
            else:
                src[-s:], moved[-s:] = valid[:s], img[:s]
            take = left & src
            out[take] = moved[take]
            left &= ~take
    return fill(out, left) if left.any() else out


def _tile_centres(own):
    """The pattern's tile centres: found on the panel (GEN8_PANEL) where the symbols are, each column's run on
    every GEN8_PERIOD px over the card."""
    blur = cv2.GaussianBlur(own.astype(np.float32), (0, 0), 9)
    peak = (blur == cv2.dilate(blur, np.ones((61, 61), np.uint8))) & (blur > 0.15)
    peak[:GEN8_PANEL[0]] = False
    peak[GEN8_PANEL[1]:] = False
    ys, xs = np.nonzero(peak)
    columns, run = [], []
    for i in np.argsort(xs):
        if run and xs[i] - xs[run[-1]] > 30:
            columns.append(run)
            run = []
        run.append(i)
    columns.append(run)
    out = []
    for run in columns:
        if len(run) < 2:                 # a lone peak: a cut-out's rim, not a column of tiles
            continue
        x, phase = float(np.median(xs[run])), float(np.median(ys[run] % GEN8_PERIOD))
        out += [(x, phase + k * GEN8_PERIOD) for k in range(-1, H // GEN8_PERIOD + 2)]
    return out


def gen8_swapped(base, glyph):
    """base's Gen 8 pattern with its symbol swapped in every tile for glyph (coverage, 512x512, as
    fairy.coin_symbol): the base's symbol is taken off (inpainted from its tile), and glyph set at its size in its
    brightest value."""
    own_t = gen8_pattern(base)
    diff = np.zeros((H, W), bool)
    for peer in GEN8_PEERS:
        diff |= np.abs(gen8_pattern(peer) - own_t) > GEN8_SYMBOL_DIFF
    diff = dilate(diff, 2)
    rough = fill(own_t, diff, 4)
    own = diff & (np.abs(own_t - rough) > GEN8_SYMBOL_DIFF)
    centres = _tile_centres(own)
    yy, xx = np.mgrid[:H, :W]
    zone = np.zeros((H, W), bool)
    for cx, cy in centres:
        zone |= np.hypot(xx - cx, yy - cy) < GEN8_SYMBOL_REACH
    ground = fill(own_t, zone & diff, 4)
    sizes = []
    for cx, cy in centres:
        m = own & (np.hypot(xx - cx, yy - cy) < GEN8_SYMBOL_REACH)
        if GEN8_PANEL[0] < cy < GEN8_PANEL[1] and m.sum() > 300:
            ys, xs = np.nonzero(m)
            sizes.append(max(np.ptp(xs), np.ptp(ys)))
    gy, gx = np.nonzero(glyph > 0.5)
    scale = float(np.median(sizes)) / max(np.ptp(gx), np.ptp(gy))
    gcx, gcy = (gx.min() + gx.max()) / 2, (gy.min() + gy.max()) / 2
    x0, y0, x1, y1 = GEN8_FACE
    face = np.zeros((H, W), np.float32)
    face[y0:y1, x0:x1] = 1
    out = ground.copy()
    for cx, cy in centres:
        m = own & (np.hypot(xx - cx, yy - cy) < GEN8_SYMBOL_REACH)
        if m.sum() < 100:
            continue
        shape = cv2.warpAffine(glyph, np.float32([[scale, 0, cx - gcx * scale], [0, scale, cy - gcy * scale]]),
                               (W, H), flags=cv2.INTER_LINEAR) * face
        out = out * (1 - shape) + float(np.percentile(own_t[m], 90)) * shape
    return np.where(face > 0, out, own_t)


@functools.lru_cache(maxsize=None)
def gen8_pattern(kind):
    """The Gen 8 reverse-holo pattern over the whole face for a type, or "Trainer": float32 733x1024 (a type Sword &
    Shield has no pattern for, and no derived one, takes Colorless's)."""
    if kind not in GEN8_REFS and kind not in GEN8_DERIVED:
        kind = "Colorless"

    def build():
        if kind in GEN8_DERIVED:
            from . import fairy
            return gen8_swapped(GEN8_DERIVED[kind], fairy.coin_symbol(kind.lower()))
        return _gen8_filled(GEN8_REFS[kind], GEN8_HOLES.get(kind, ()))

    return _cached(f"gen8-v{GEN8_VERSION}-{kind.lower()}.png", build)


def generic_reverse(record):
    """Whether a print's reverse holo is the generic one (FlatSilver, nothing etched or cast on it) that the Gen 8
    reverse holo replaces; a card's own foil (any other shader, an etch) stays."""
    return (legacy_shader(record.get("_s") or "") == ME_REVERSE[0]
            and not any(record.get(k) for k in ("_e", "_cf", "_cc")))


def gen8_plate(kind, own):
    """A Pokemon's Gen 8 reverse plate: the type's pattern where its own reverse plate (Mega Evolution's flat one, or
    a Scarlet & Violet print's in its own pattern; what the card prints cut out) shows foil (GEN8_LIT)."""
    lo, hi = GEN8_LIT
    return gen8_pattern(kind) * np.clip((own - lo) / (hi - lo), 0, 1)


def gen8_trainer_plate(kind):
    """A Trainer's Gen 8 reverse plate: the Gen 9 plate of its kind (TRAINER_FOIL_REFS: the header's lettering, the
    rule pill) with Sword & Shield's Poke Ball chevrons on its pattern's field (its largest lit shape under the
    header)."""
    gen9 = plate(printings(TRAINER_FOIL_REFS[kind])["reverse"])
    lit = (gen9 > MARK_DARK).astype(np.uint8)
    lit[:GEN8_HEADER] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(lit, connectivity=4)
    field = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(field, gen8_pattern("Trainer"), gen9)


# ---------------------------------------------------------------- textures
def front_texture(canvas):
    """733x1024 card -> 1024x1024 RGB front; the bleed repeats the card's edge columns."""
    rgb = np.clip(canvas[..., :3], 0, 255).astype(np.uint8)
    right = TEX - W - tcg.BLEED_X
    return np.pad(rgb, ((0, 0), (tcg.BLEED_X, right), (0, 0)), mode="edge")


def plate_texture(img):
    right = TEX - W - tcg.BLEED_X
    return np.pad(np.clip(img, 0, 255).astype(np.uint8), ((0, 0), (tcg.BLEED_X, right)))


def build(card_id, layout, canvas, drawn, card):
    """-> {'front': RGB 1024x1024, 'base': (foil, plate) or None, 'reverse': (foil, plate) or None}
    foil = (shader, material, pattern); plate = L 1024x1024. layout: 'ex' or 'me'."""
    alpha = canvas[..., 3]
    old = printings(card_id)
    # a dual-type card's render on one of its types (dual.renders): the frame plate's icon taken off, the pair set
    paired = (lambda img, *at, **kw: dual.pair_plate(img, *at, **kw)) if card.get("dual") else (lambda img, *_, **__: img)
    if layout == "ex":      # Absol ex's plate: its icon off with the glow round it, no ring
        plate_ex = paired(ex_plate(card_id, drawn, alpha), refs.ABSOL.icon, refs.ICON_R, off=compose.NAME_ICON_CLEAR + 2,
                          ringed=False)
        base, reverse = (EX_ULTRA, plate_ex), None
    else:
        base = (ME_HOLO, me_holo_plate(card_id, card, drawn, alpha)) if is_foil(old["base"]) else None
        # every one, whether the old print had a reverse holo or not: the Gen 8 one is the standard
        reverse = (ME_REVERSE, gen8_plate(card["type"], paired(me_reverse_plate(card, drawn, alpha), meframe.ICON[:2])))
    pack = lambda p: None if p is None else (p[0], plate_texture(p[1]))
    return {"front": front_texture(canvas), "base": pack(base), "reverse": pack(reverse)}


# ---------------------------------------------------------------- Scarlet & Violet / Mega Evolution cards, edited in place
def legacy_shader(name):
    """Shader name as the client knows it (old bundles use pre-rename names); WebApp tools/assets/cards_import.py."""
    if name.startswith("TPCi/Cards3D"):
        return name
    rep = {"Cards/": "TPCi/Cards3D/", "_Amplify": "", "_J": "", "SW": "Sw", "SV": "Sv", "Standard_": "",
           "Foil/": "", "HoloFoil_": "HoloFoil/", "Cracked_Ice": "CrackedIce"}
    return re.sub(r"(^Cards/)|(_J)|(_Amplify)|(Standard_)|(Foil/)|(HoloFoil_)|(SW)|(SV)|(Cracked_Ice)",
                  lambda m: rep.get(m.group(0), m.group(0)), name)


def material_name(f):
    """MaterialManifest _f -> material name; WebApp tools/assets/cards_import.py."""
    if f == "HoloFoil_SWSecret_J":
        f = "HoloFoil_SwSecret_Amplify_J"
    if f == "HoloFoil_SWHolo_J":
        f = "HoloFoil_SwHolo_Amplify_J"
    rep = {"HoloFoil": "", "Standard": "", "Amplify": "", "J": "", "SW": "Sw", "SV": "Sv", "_": ""}
    return "MAT_Cards3D_" + re.sub(r"(HoloFoil)|(Standard)|(Amplify)|(J)|(_)|(SW)|(SV)", lambda m: rep[m.group(0)], f)


def texture(record, name):
    """A texture of the record's bundle at its own size (uint8 array), or None."""
    if not name:
        return None
    png = Path(tcg.TCGLIVE, "cardart", "masks", name.split("_")[0], f"{name}.png")
    if png.exists():
        return _plain(Image.open(png))
    import UnityPy
    bundle = Path(tcg.TCGLIVE, "cardart", "bundles", record["bundle"])
    img = next((o.read().image for o in UnityPy.load(str(bundle)).objects
                if o.type.name == "Texture2D" and o.peek_name() == name), None)
    return None if img is None else _plain(img)


def _plain(img):
    return np.asarray(img if img.mode in ("L", "RGB", "RGBA") else img.convert("RGBA"))


def modern_front(card_id, canvas):
    """The card's own 1024x1024 front (its real bleed) with the edited card in the middle."""
    front = tcg.tcglive_front(card_id)
    if front is None or front.size != (TEX, TEX):
        return front_texture(canvas)
    out = np.asarray(front.convert("RGB")).copy()
    out[:, tcg.BLEED_X:tcg.BLEED_X + W] = np.clip(canvas[..., :3], 0, 255).astype(np.uint8)
    return out


def printed_ink(original, groups):
    """What the card prints for the edited groups, by kind, as the composers set it (coverage 0..1)."""
    from . import modern
    out = {}
    if "name" in groups:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # the printed name's fit was reported when the card was set
            out.update(modern._drawn(modern._name, original))
    if "stage" in groups and original["stage"]:
        out.update(modern._drawn(modern._evolves, original))
        cx, cy, r = meframe.PORTRAIT_DISC
        yy, xx = np.mgrid[:H, :W]
        out["portrait"] = np.clip(r - 0.5 - np.hypot(xx - cx, yy - cy), 0, 1).astype(np.float32)
    return out


def ink_value(img, cover, around, sigma=INK_SIGMA):
    """The plate value a printed kind of ink has where it is printed (cover), against the plate interpolated from
    just around each stroke (outside `around`, all the ink; over sigma px): (value, ground), or None where the plate
    does not show it (the foil runs through, as on most reverse holos' names)."""
    core = cover > 0.5
    if core.sum() < INK_MIN:
        return None
    ground, weight = _smooth(img, ~dilate(around, INK_CLEAR), sigma)
    judged = core & (weight > 0.05)
    if judged.sum() < INK_MIN:
        return None
    if np.median(np.abs(img[judged] - ground[judged])) < INK_VISIBLE:
        return None
    return float(np.median(img[judged])), float(np.median(ground[judged]))


def printed_blocks(original, groups, card=None, scan=None):
    """What the card prints in the edited text blocks, by kind, as the composers set it (coverage 0..1): its
    abilities and attacks moved onto the print (scan: modern.moves_as_printed), the weakness row where the composers
    set it (they match it), only what the edit to card takes off."""
    from . import modern
    out = {}
    if "moves" in groups:
        out.update(modern.moves_as_printed(scan, original) if scan is not None
                   else modern._drawn(modern._moves, original, compose.WHITE))
    if "row" in groups:
        out.update(modern._drawn(modern._row, modern.row_off(original, card) if card else original, compose.WHITE))
    return out


def block_cutouts(img, cover):
    """The plate's cut-outs of an old block's print (cover: its ink, moved onto the print), rims and all: every
    cut-out shape that touches the ink and is no bigger than lettering, or lies mostly on it (an icon, a cut-out
    Ability badge). Other dark shapes stay whole: the art and the frame's glitter the print runs into, a panel the
    plate leaves dark all over (SvHolo prints: foil on the art only), where the print is no cut-out."""
    cut_px = img < MARK_DARK
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cut_px.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    on = np.bincount(labels[dilate(cover > 0.05, BLOCK_RIM) & cut_px], minlength=n)
    whole = (on > 0) & ((area <= LETTER_MAX) | (on >= BLOCK_ON * area))
    whole[0] = False
    return dilate(whole[labels], MARK_GROW)


def take_off_blocks(img, record, printed, moves_off, row_off):
    """The edited blocks' old print off a plate -> (plate, {kind: (value, ground) | (value, None) | None}): how the
    plate printed each kind (cut out: block_cutout_value; else lit or dark on its ground: ink_value; None: the foil
    runs through it). printed: the blocks' ink by kind (printed_blocks); moves_off, row_off: what the edit takes off
    the card (modern.taken_off). Abilities and attacks: their cut-outs take the card's own foil field, their lit or
    dark print the plate round it. The weakness row: its cut-outs take the foil field where the card's own foil is
    known (what every printing cuts, the row's lines, stays)."""
    marks = dilate(img < MARK_DARK, MARK_GROW)
    around = np.zeros((H, W), bool)
    for cover in printed.values():
        around |= cover > 0.05
    moves = [k for k in BLOCK_KINDS["moves"] if k in printed]
    learned = {}
    for kind, cover in printed.items():
        if kind in moves:
            shown = ink_value(img, cover, around, BLOCK_SIGMA)
            if shown is not None and shown[0] >= MARK_DARK:      # lit, or dark but not cut out (a white badge's
                learned[kind] = shown                            # word is cut out, the badge is not)
                continue
        value = block_cutout_value(img, cover, marks)
        learned[kind] = None if value is None else (value, None)
    old = np.zeros((H, W), np.float32)
    for kind in moves:
        np.maximum(old, printed[kind], out=old)
    gone = moves_off & block_cutouts(img, old)
    if gone.any() or (row_off & marks).any():
        own_field, own = field(record)
        gone |= row_off & marks & (own > OWN_KNOWN)      # what every printing cuts (the row's lines) stays
        out = np.where(gone, own_field, img)
        # the filled cut-out's edge, softened so no rim shows where it was (cut-outs kept stay sharp)
        inner = cv2.erode(gone.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        seam = dilate(gone, 2) & ~inner & ~(marks & ~gone)
        out[seam] = cv2.GaussianBlur(out, (0, 0), 1.5)[seam]
        img = out
    shown = np.zeros((H, W), bool)       # lit or dark print, not cut out (a Mega ex's white badge, its names)
    for kind in moves:
        value = learned[kind]
        if value is not None and value[1] is not None:
            shown |= dilate(printed[kind] > 0.05, BLOCK_RIM)
    shown &= moves_off
    if shown.any():
        source = ~dilate(shown | (img < MARK_DARK), MARK_GROW)
        img = np.where(shown, fill_from(img, source) + grain_like(img, source & dilate(shown, GRAIN_NEAR)), img)
    return img, learned


def lit(value):
    """Whether a learned value is ink the plate lights (brighter than the plate round it)."""
    return value is not None and value[1] is not None and value[0] > value[1]


@functools.lru_cache(maxsize=1)
def _badge_plate():
    """(BADGE_ETCH's white plate, its Ability badge's box, its Ability name's plate value): the badge and name of a
    Mega ex's plate, for one whose print has no Ability. Both are found on the print by their red."""
    rgb = tcg.scan(BADGE_ETCH)[..., :3]
    red = retype._print_red(rgb)
    badge = retype._badge(red)
    ys, xs = np.nonzero(badge)
    img = plate(printings(BADGE_ETCH)["base"])
    rows = np.zeros((H, W), bool)
    rows[ys.min():ys.max() + 1, xs.max():] = True
    name = cv2.erode((red & rows).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return img, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), float(np.median(img[name]))


def badge_source(learned, printed, as_printed, record, original):
    """Where an Ability badge the plate lights is taken from -> (plate, the badge's box on it), or None (the plate
    cuts the badge out, or prints none): the print's own (an ex's white pill, its word cut out), or on an ex whose
    print has no Ability, BADGE_ETCH's (its name's value is learned with it) when its kind of plate lights badges."""
    value = learned.get("badge")
    if value is not None:
        if not lit(value):
            return None
        ys, xs = np.nonzero(printed > 0.5)
        return as_printed, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    if not (original["family"] == "ex" and "badge" not in learned
            and legacy_shader(record.get("_s") or "") in LIT_BADGES):
        return None
    img, box, name = _badge_plate()
    learned["ability_name"] = (name, None)
    return img, box


def put_badge(img, cover, src, box):
    """src's badge (inside box) set where cover is, centred on each part of it."""
    sx0, sy0, sx1, sy1 = box
    for part, (x0, y0, x1, y1) in _parts(cover):
        dx, dy = round((x0 + x1 - sx0 - sx1) / 2), round((y0 + y1 - sy0 - sy1) / 2)
        moved = np.roll(src, (dy, dx), axis=(0, 1))
        c = cover * dilate(part, 2)
        img = img * (1 - c) + moved * c
    return img


def block_cutout_value(img, cover, marks):
    """The plate value of a block's printed ink where the plate cuts it out (energy circles, the Ability badge),
    or None where the foil runs through it. Read off the cut-outs near where the composers set the ink: TCGdex
    spells energy in words, so a block is not always set exactly where its print has it."""
    core = cover > 0.5
    if core.sum() < INK_MIN:
        return None
    hit = dilate(core, BLOCK_REACH) & marks
    if hit.sum() < BLOCK_SHOWN * core.sum():
        return None
    cut_px = hit & (img < MARK_DARK)           # not the rims round them: thin text would be set as grey as its rims
    return float(np.median(img[cut_px if cut_px.any() else hit]))


@functools.lru_cache(maxsize=1)
def row_labels():
    """Coverage (HxW) of the weakness row's labels as a white-lettering plate cuts them (LABEL_REF's: the labels
    sit in the same place on every card): its small cut-outs in the row, not the rules or icons."""
    from . import modern
    img = plate(printings(LABEL_REF)["reverse"]).astype(np.float32)
    x0, y0, x1, y1 = modern.ROW_LABELS
    cut_px = np.zeros((H, W), np.uint8)
    cut_px[y0:y1, x0:x1] = img[y0:y1, x0:x1] < MARK_DARK
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cut_px, connectivity=8)
    letter = np.zeros(n, bool)
    letter[1:] = (stats[1:, cv2.CC_STAT_AREA] <= SPECK_MAX) & (stats[1:, cv2.CC_STAT_HEIGHT] <= LABEL_HEIGHT)
    near = dilate(letter[labels], MARK_GROW)
    ground = float(np.median(img[y0:y1, x0:x1][img[y0:y1, x0:x1] >= MARK_DARK]))
    return np.where(near, np.clip(1 - img / ground, 0, 1), 0).astype(np.float32)


def lettering(words):
    """Where a type change moves lettering between white and dark: the retyped words (retype.WORDS) in the name
    bar, panel and row, and the row's labels."""
    zones = np.zeros((H, W), np.float32)
    for x0, y0, x1, y1 in LETTERING_ZONES:
        zones[y0:y1, x0:x1] = 1
    words = np.zeros((H, W), np.float32) if words is None else words
    return np.maximum(words * zones, row_labels())


def fill_from(img, ok):
    """img filled from the ok pixels: each pixel from those nearest it (the finest of LETTER_FILL that reaches some)."""
    out, missing = img.astype(np.float32).copy(), np.ones(img.shape, bool)
    for sigma in LETTER_FILL:
        value, weight = _smooth(img, ok, sigma)
        take = missing & (weight > LETTER_REACHED)
        out[take] = value[take]
        missing &= ~take
    return out


def grain_like(img, ok):
    """Noise with the plate's own fine grain (its spread over the ok pixels, robust to the odd edge), so a fill
    does not show as a smooth patch."""
    img = img.astype(np.float32)
    fine = img - cv2.GaussianBlur(img, (0, 0), GRAIN_SIGMA)
    spread = 1.4826 * float(np.median(np.abs(fine[ok]))) if ok.any() else 0.0
    noise = cv2.GaussianBlur(np.random.default_rng(0).standard_normal(img.shape).astype(np.float32), (0, 0), GRAIN_SIZE)
    return noise * (spread / max(float(noise.std()), 1e-6))


def lettering_cutouts(img, letters):
    """The plate's cut-outs of lettering, with the rim round them the plate still shows: every cut-out shape the
    lettering touches, and the small marks beside it the word finder leaves (apostrophes, brackets, dots). Other
    cut-outs (energy symbols, the Ability badge and red name, the row's rules) stay, rims and all."""
    words = letters > 0.05
    cut_px = img < MARK_DARK
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cut_px.astype(np.uint8), connectivity=8)
    hit = np.zeros(n, bool)
    hit[np.unique(labels[dilate(words, MARK_GROW) & cut_px])] = True
    small = stats[:, cv2.CC_STAT_AREA] <= SPECK_MAX
    near = np.zeros(n, bool)
    near[np.unique(labels[dilate(words, SPECK_REACH) & cut_px])] = True
    zones = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in LETTERING_ZONES:
        zones[y0:y1, x0:x1] = True
    hit[0] = False
    hit &= stats[:, cv2.CC_STAT_AREA] <= LETTER_MAX     # not the border or the art window a letter touches
    lettered = (hit | (small & near))[labels] & zones
    kept = dilate(cut_px & ~lettered, MARK_GROW) & ~dilate(words, MARK_GROW)
    return dilate(lettered | (words & zones), LETTER_RIM) & ~kept


def build_modern(card_id, card, canvas, drawn, original):
    """Foil of a Scarlet & Violet / Mega Evolution card edited in place (modern.compose_card): its own printings,
    edited. Edits to the name or the Stage pieces re-make their part of each plate the way the card's own plate
    prints that kind of ink (ink_value): ink the plate shows is taken off (cut-outs filled from the card's own
    foil field, a lit ink from the plate around it) and set again at the printed value; ink the plate does not
    show leaves it as printed. Abilities, attacks and the weakness row (BLOCKS): the old block's cut-outs (energy
    circles, badge) take the card's own foil field, and the new block's ink of each kind is cut at the value the
    print gives it; kinds the foil runs through stay as printed. Kinds the card does not print (Stage pieces on a
    Basic made Stage) follow the era: ex: cut out, as on SV ex plates; reverse holo: what Mega Evolution reverse
    plates leave out. Same shape as build().

    A Mega ex made another type (megaretype) starts from its print recoloured: its white plate cuts its re-inked words
    out (to Darkness) or closes them (from it), a Mega Hyper Rare's etch takes the new symbol. An edit made in place
    (inplace: Energy, damage) keeps the plates, but for print in the text block the plate cuts out (white text): it is
    cut again. The etch
    of an ex whose abilities, attacks or weakness row are set again follows them (etch_edits). A card that takes its
    Trainer's medallion off has its cut-out taken off each plate too (medallion.plate_off)."""
    from . import inplace, japanese, megaretype, modern
    if bwr.carries(card_id):            # a Black White Rare: its plate and etch edited as its front is (bwr.py)
        return bwr.build_foil(card_id, card, canvas, drawn, original)
    if japanese.is_japanese(card_id) and not japanese.twin_of(card_id):   # a Japanese print made English: its plates
        from . import japrint                                             # made from this render (japrint.py)
        return japrint.build_foil(card_id, card, canvas, drawn, original)
    alpha = canvas[..., 3]
    old = printings(card_id)
    scan, printed_as = modern.print_of(card_id, original, card, record=False)
    mega = printed_as is not original          # an ex (Mega or Scarlet & Violet) recoloured on its new type
    edited = modern.changed(printed_as, card)
    swapped = any(k in drawn for k in (inplace.OFF, inplace.ON, inplace.ICON))
    groups = tuple(g for g in edited if g not in BLOCKS)
    blocks = tuple(g for g in edited if g in BLOCKS and not (g == "moves" and swapped))
    taken_off = modern.taken_off(card_id, printed_as, groups, card, scan) if groups else None
    block_off = modern.taken_off(card_id, printed_as, blocks, card, scan) if blocks else None
    printed = printed_ink(printed_as, groups)
    in_blocks = printed_blocks(printed_as, blocks, card, scan)
    shed = modern.stage_off(printed_as, card) if "stage" in groups else np.zeros((H, W), bool)
    if printed_as["stage"]:
        drawn.pop("stage", None)            # the card's own pieces, set again where they were: as printed
    retyped = drawn.pop(retype.WORDS, None)
    # a dual-type card's render on one of its types (modern.paired): the print's icon (and the ring a full-art or Mega
    # Hyper Rare plate prints round it) off each plate and etch, the pair set in its pattern (dual.pair_plate,
    # pair_etch), not cut out
    pair = card.get("dual")
    if pair:
        drawn.pop("type_icon", None)
    flip = ("type" in edited and printed_as["family"] == "regular" and not bwr.carries(card_id)   # its ink stays
            and not irex.carries(card_id)
            and retype.white_ink(printed_as["type"]) != retype.white_ink(card["type"]))
    white_now = flip and retype.white_ink(card["type"])
    letters_off = lettering(retyped) if flip else None
    out = {"front": modern_front(card_id, canvas), "base": None, "reverse": None}
    logo_off = logo30.carries(card_id) and not logo30.keeps(card)
    medallion_off = not medallion.keeps(card) and medallion.carries(card_id)
    for key in ("base", "reverse"):
        record = old[key]
        if not is_foil(record):
            continue
        img = plate(record)
        if logo_off:                          # the 30th Celebration logo's cut-out (or foil) off the plate too
            img = logo30.plate_off(img, card_id)
        if medallion_off:                     # the Trainer's medallion's cut-out off the plate too
            img = medallion.plate_off(img, card_id)
        if mega and key == "base":
            img = megaretype.plate(img, original["type"], card["type"],
                                   np.zeros((H, W), np.float32) if retyped is None else retyped,
                                   megaretype.family_of(original))
        if shed.any():
            img = fill(img, shed)
        if inplace.OFF in drawn:
            img = reprinted(img, drawn[inplace.OFF], drawn.get(inplace.ON))
        learned, as_printed = {}, img
        if block_off is not None:
            img, learned = take_off_blocks(img, record, in_blocks, *block_off)
        if taken_off is not None:
            mask, row = taken_off
            off = mask | row
            around = np.zeros((H, W), bool)
            for cover in printed.values():
                around |= cover > 0.05
            own_field = None
            for kind, cover in printed.items():
                value = ink_value(img, cover, around)
                learned[kind] = value
                if value is None:
                    continue
                area = off & dilate(cover > 0.05, INK_AREA)
                if value[0] < value[1]:                       # cut out: the foil under it, from the field
                    if own_field is None:
                        own_field = field(record)[0]
                    img = np.where(area, own_field, img)
                else:                                          # lit ink on plainer ground
                    img = fill(img, area)
        if flip and key == "reverse":
            for kind in TYPE_TEXT:
                learned[kind] = None          # set by the type below, not as the old type's plate printed it
            if not white_now:                 # the old white lettering's cut-outs: the plate's foil runs through
                gone = lettering_cutouts(img, letters_off)
                # from the foil round it only, past the rims: the row's rules and the icons are cut-outs too
                source = ~dilate(gone | (img < MARK_DARK), MARK_GROW)
                img = np.where(gone, fill_from(img, source) + grain_like(img, source & dilate(gone, GRAIN_NEAR)), img)
        letters = tab_letter_value(img, drawn) if original["stage"] else None
        img = retab(img, drawn)
        if letters is not None and "stage_text" in drawn:
            learned["stage_text"] = (letters, None)
        badge = (badge_source(learned, in_blocks.get("badge"), as_printed, record, printed_as)
                 if "badge" in drawn and "moves" in blocks else None)
        if badge is not None:
            img = put_badge(img, drawn["badge"], *badge)
        for kind, value in learned.items():
            if value is not None and kind in drawn and kind != "logo" and not (kind == "badge" and badge):
                img = img * (1 - drawn[kind]) + value[0] * drawn[kind]
        if badge is not None:
            learned.setdefault("badge", None)         # set: not cut out below
        if card["family"] == "ex" and key == "base" and "logo" in drawn and learned.get("logo"):
            before = printed["logo"]
            cols = lambda a: np.flatnonzero(a.max(axis=0) > 0.5)
            moved = np.roll(plate(record), int(cols(drawn["logo"])[0] - cols(before)[0]), axis=1)
            img = img * (1 - drawn["logo"]) + moved * drawn["logo"]
        rest = {k: v for k, v in drawn.items() if k not in learned}
        if card["family"] == "ex" and key == "base":
            img = cut(ex_stage(img, rest), rest, EX_CUT)
        elif key == "reverse":
            img = cut(img, rest, ME_REVERSE_CUT)
            if flip and white_now:
                img = cut(img, {**drawn, "lettering": letters_off}, TYPE_TEXT + ("lettering",))
        else:
            img = cut(img, rest, STAGE_CUT)
        if pair:
            img = dual.pair_plate(img)
        spec = (legacy_shader(record.get("_s") or ""), material_name(record.get("_f") or ""), record.get("_cc") or None)
        if key == "base" and card["family"] == "ex" and spec[0] == EX_FOIL[0]:
            spec = EX_ULTRA         # a Scarlet & Violet ex Double Rare: Mega ex's foil, not SunPillar's
        if key == "reverse" and card["family"] == "regular" and generic_reverse(record):
            img, spec = gen8_plate(card["type"], img), ME_REVERSE     # a 1-prize Pokemon: the Gen 8 reverse holo
        own_etch = texture(record, record.get("_e"))
        extra = {"etch": own_etch, "cf": texture(record, record.get("_cf"))}
        if mega:
            extra["etch"] = megaretype.etch(extra["etch"], original, card["type"])
        if blocks and extra["etch"] is not None and printed_as["family"] == "ex" and card["name"].startswith("Mega "):
            extra["etch"] = etch_edits(extra["etch"], printed_as, card, drawn, blocks, in_blocks)
        if "name" in groups and extra["etch"] is not None:
            extra["etch"] = etch_reprinted(extra["etch"], printed, drawn, ("name", "hp"))
        if pair and extra["etch"] is not None:      # a Mega Hyper Rare etches each type's symbol in its icon
            symbols = (*pair, lambda t: megaretype.etch(own_etch, original, t)) if original["family"] == "ex" else None
            extra["etch"] = dual.pair_etch(extra["etch"], symbols)
        out[key] = (spec, plate_texture(img * (alpha / 255)), extra)
    if card["family"] == "regular" and out["base"] is None and out["reverse"] is None:
        # a print with no foil at all: the Gen 8 reverse holo on its era's frame (a reference print's plate, the
        # marks on its text panel filled in: the card's own icons are not cut out)
        frame_refs = ME_REVERSE_REFS if card_id.startswith("me") else GEN8_SV_REFS
        img = plate(printings(frame_refs["stage" if card["stage"] else "basic"])["reverse"])
        x0, y0, x1, y1 = mecompose.meframe.PANEL
        i = PANEL_INSET
        panel = img[y0 + i:y1 - i, x0 + i:x1 - i]
        panel[panel < GEN8_LIT[1]] = 255
        img = cut(img, drawn, ME_REVERSE_CUT)
        if pair:
            img = dual.pair_plate(img)
        out["reverse"] = (ME_REVERSE, plate_texture(gen8_plate(card["type"], img) * (alpha / 255)), {})
    return out


def reprinted(img, off, on):
    """A plate after print in the text block was set again in place (inplace: symbols, damage; off what was taken
    off, on what was set): where the plate cuts it out (white text), the old cut-outs close (filled from round them)
    and the new print is cut at the old one's value; where the foil runs through the text, it stays as it is."""
    gone = off > 0.5
    around = dilate(gone, 2 * MARK_GROW) & ~dilate(gone, MARK_GROW)
    if not gone.any() or not around.any():
        return img
    cut, ground = float(np.median(img[gone])), float(np.median(img[around]))
    if ground - cut < INK_VISIBLE:
        return img
    img = fill(img, dilate(off > 0.05, MARK_GROW))
    return img if on is None else img * (1 - on) + cut * on


def _parts(cover):
    """Connected shapes of a coverage: [(bool HxW, (x0, y0, x1, y1))]."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((cover > 0.5).astype(np.uint8))
    return [(lab == i, (st[i, 0], st[i, 1], st[i, 0] + st[i, 2], st[i, 1] + st[i, 3])) for i in range(1, n)]


@functools.lru_cache(maxsize=1)
def _badge_etch():
    """(BADGE_ETCH's etch in card space, its Ability badge): the badge found on its print by its red."""
    rgb = tcg.scan(BADGE_ETCH)[..., :3]
    badge = retype._badge(retype._print_red(rgb))
    rec = printings(BADGE_ETCH)["base"]
    etch = _planes(texture(rec, rec["_e"]))[:, tcg.BLEED_X:tcg.BLEED_X + W, 0].astype(np.float32)
    return etch, badge


def etched(mask, kind, taking_off=False):
    """Where an icon's or the badge's own etch lies (mask: where it is printed; me02.5-152, me04-022, me05-008): an
    icon's out to ETCH_OWN px, the badge's inside its silver rim but for its dotted edge, which taking it off takes
    too; past that is the art's etch (it may touch the badge's rim)."""
    reach = ETCH_OFF[kind] if taking_off else ETCH_OWN[kind]
    if reach >= 0:
        return dilate(mask, reach)
    return cv2.erode(mask.astype(np.uint8), np.ones((2 * -reach + 1,) * 2, np.uint8)).astype(bool)


def _planes(img):
    """A texture as rows x columns x channels (an L-mode one as one channel)."""
    return img[..., None] if img.ndim == 2 else img


def etch_words(view, colours, e, old, new):
    """The words of abilities and attacks are never etched: where they run over the art's etch, it is cut out round
    their letters (me03-055's "Shuffle", me04-048's "attack"). The old words' holes close where solid etch lies
    either side of them (not hatching: it opens away), and the new words are cut out. view: the etch being edited
    (card space), e: as printed; old, new: the words' coverage."""
    body = cv2.morphologyEx((e < ETCHED).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    holes = dilate(old > 0.3, WORD_REACH) & (e >= ETCHED)
    if holes.any() and body.any():
        dark, closed = float(np.median(e[body])), np.zeros_like(holes)
        for _ in range(WORD_PASSES):            # letters closed back the ones beside them (lines over lines)
            between = np.zeros_like(holes)
            for axis in (0, 1):
                before, after = np.zeros_like(holes), np.zeros_like(holes)
                for k in range(1, WORD_GAP + 1):
                    before |= np.roll(body, k, axis=axis)
                    after |= np.roll(body, -k, axis=axis)
                between |= before & after
            more = holes & between & ~closed
            if not more.any():
                break
            closed |= more
            body |= more
        view[closed, :colours] = dark
    c = np.clip(new, 0, 1)[..., None]
    view[..., :colours] = np.round(view[..., :colours] * (1 - c) + 255 * c).astype(view.dtype)


def etch_reprinted(etch, printed, drawn, kinds):
    """An etch after name-bar print is set again (kinds of printed_ink: a Mega ex's HP, etched black on its white
    box): what the etch etches as ink on plain etch is taken off (the plain etch round it) and the new ink etched as
    the old was. Kinds the etch does not show so (the name, inside a solid slab) are left as they are."""
    if etch.shape[0] != TEX:
        return etch
    out = etch.copy()
    view = _planes(out)[:, tcg.BLEED_X:tcg.BLEED_X + W]
    colours = min(3, view.shape[2])
    e = _planes(etch)[:, tcg.BLEED_X:tcg.BLEED_X + W, 0].astype(np.float32)
    for kind in kinds:
        old, new = printed.get(kind), drawn.get(kind)
        if old is None or new is None or (old > 0.5).sum() < INK_MIN:
            continue
        near = dilate(old > 0.05, ETCH_INK_REACH)
        ring = dilate(near, 6) & ~dilate(near, 2)
        inked, ground = float(np.median(e[old > 0.5])), float(np.median(e[ring]))
        if not inked < ETCHED <= ground:
            continue
        view[near & (e < ETCHED), :colours] = ground
        c = np.clip(new, 0, 1)[..., None]
        view[..., :colours] = np.round(view[..., :colours] * (1 - c) + inked * c).astype(view.dtype)
    return out


def etch_edits(etch, original, card, drawn, groups, printed=None):
    """A Mega ex's etch (1024x1024, TCG Live's layout) after its abilities, attacks or weakness row are set again:
    the etch rings the print's cost and row icons and edges the Ability badge's pill, so the old ones go (filled with
    the etch round them) and the new ones get the print's own: an icon or badge this card prints, else the badge
    BADGE_ETCH's. printed: the old abilities and attacks by kind where the print has them (printed_blocks; default
    where the composers set them)."""
    from . import modern
    if etch.shape[0] != TEX:
        return etch
    out = etch.copy()
    view = _planes(out)[:, tcg.BLEED_X:tcg.BLEED_X + W]
    colours = min(3, view.shape[2])                      # not an alpha channel
    e = _planes(etch)[:, tcg.BLEED_X:tcg.BLEED_X + W, 0].astype(np.float32)
    printed_as = lambda draw, c, kinds: modern._cover(modern._drawn(draw, c, compose.WHITE), kinds)
    kinds = []
    if "moves" in groups:
        moves = printed if printed is not None else modern._drawn(modern._moves, original, compose.WHITE)
        etch_words(view, colours, e, modern._cover(moves, WORDS), modern._cover(drawn, WORDS))
        icons, badge = modern._cover(moves, ("icon",)), modern._cover(moves, ("badge",))
        kinds += [("icon", icons, _parts(icons)), ("badge", badge, _parts(badge))]
    if "row" in groups:
        # only the row's changed sides are taken off and set again (modern.row_off / row_on)
        kinds += [("row_icon", printed_as(modern._row, modern.row_off(original, card), ("row_icon",)),
                   _parts(printed_as(modern._row, original, ("row_icon",))))]
    for kind, gone, own in kinds:
        for mask, _ in _parts(gone):                                # the old ones go
            hole = etched(mask, kind, taking_off=True)
            ring = dilate(hole, 6) & ~dilate(hole, 2)               # the etch round it, past its own edge
            view[hole, :colours] = np.median(e[ring])
        new = drawn.get(kind)
        donor = None if new is None else (e, own[0][0]) if own else _badge_etch() if kind == "badge" else None
        if donor is None:
            continue
        src, smask = donor
        shape = etched(smask, kind)
        clean = np.where(shape, src, 255)                           # its own etch only, on plain etch round it
        ys, xs = np.nonzero(smask)
        scx, scy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
        for mask, (x0, y0, x1, y1) in _parts(new):                  # the new ones get the print's own, centred
            dx, dy = round((x0 + x1) / 2 - scx), round((y0 + y1) / 2 - scy)
            where = np.roll(shape, (dy, dx), axis=(0, 1)) | dilate(mask, ETCH_GROW)
            moved = np.roll(clean, (dy, dx), axis=(0, 1))
            view[where, :colours] = moved[where][:, None]
    return out


def build_trainer(card_id, card, canvas, drawn):
    """Foil of a Trainer set on the Scarlet & Violet frame of its kind (trainer.compose_card; not an ACE SPEC card:
    build_ace): the Gen 8 reverse holo, FlatSilver on Sword & Shield's Poké Ball chevrons in the Gen 9 plate of its
    kind (gen8_trainer_plate), with the card's footer cut out, whether the old print had a reverse holo or not.
    Same shape as build()."""
    modern_print = card.get("era") == "modern"
    out = {"front": modern_front(card_id, canvas) if modern_print else front_texture(canvas), "base": None,
           "reverse": None}
    img = cut(gen8_trainer_plate(card["kind"]), drawn, TRAINER_REVERSE_CUT)
    out["reverse"] = (ME_REVERSE, plate_texture(img * (canvas[..., 3] / 255)), {})
    return out


def reprinted_ink(img, record, printed, drawn, gain=ACE_CUT_GAIN, flat=False):
    """A plate whose print was set again in place: what the old ink prints on it (printed: {kind: coverage, as found on
    the card}) is taken off where the plate shows it (cut out: the foil under it from the record's foil field; lit:
    filled from the plate around it) and the new ink (drawn, by the same kinds) set at the value the plate gives that
    kind (ink_value), its coverage raised by gain (plates cut a little bolder than the print). Ink the plate does not
    show leaves it as printed. flat: the ground under the ink is plain (an Energy's panel): cut-outs are filled from
    round them too (the foil field, made from peer prints, leaves their words' ghosts there)."""
    around = np.zeros((H, W), bool)
    for cover in printed.values():
        around |= cover > 0.05
    learned, own_field = {}, None
    for kind, cover in printed.items():
        value = ink_value(img, cover, around)
        learned[kind] = value
        if value is None:
            continue
        area = dilate(cover > 0.05, MARK_GROW + 1)         # the print is found whole (its cut-out's rim too)
        if value[0] < value[1] and not flat:              # cut out: the foil under it, from the field
            if own_field is None:
                own_field = field(record)[0]
            img = np.where(area, own_field, img)
        else:                                              # lit ink on plainer ground
            img = fill(img, area)
    for kind, value in learned.items():
        if value is not None and kind in drawn:
            cover = np.clip(drawn[kind] * gain, 0, 1)
            img = img * (1 - cover) + value[0] * cover
    return img


def build_ace(card_id, card, canvas, drawn, original):
    """Foil of a Scarlet & Violet ACE SPEC Trainer edited in place (ace.compose_card): its own AceFoil printing,
    edited. What the old name, text and illustrator print on the plate is taken off where the plate shows it (cut
    out: the foil under it from the card's own foil field; lit: filled from the plate around it) and the new ink is
    set at the value the print gives that kind (ink_value); ink the plate does not show leaves it as printed. A card
    nothing is edited on keeps its own plate. Same shape as build()."""
    from . import ace
    alpha = canvas[..., 3]
    record = printings(card_id)["base"]
    out = {"front": modern_front(card_id, canvas), "base": None, "reverse": None}
    if not is_foil(record):
        return out
    img = plate(record)
    groups = ace.changed(original, card)
    if groups:
        img = reprinted_ink(img, record, ace.printed_ink(tcg.scan(card_id), original, groups), drawn)
    spec = (legacy_shader(record.get("_s") or ""), material_name(record.get("_f") or ""), record.get("_cc") or None)
    extra = {"etch": texture(record, record.get("_e")), "cf": texture(record, record.get("_cf"))}
    out["base"] = (spec, plate_texture(img * (alpha / 255)), extra)
    return out


# AceFoil of an old ACE SPEC Trainer set on the Scarlet & Violet ACE SPEC frame (ace.convert_card). The plate of its
# kind's frame is the median of the kind's prints' plates (aceframe.POOL); on its plain name bar and text panel what
# the words cut out (darker than ACE_MARK) is filled from round it. In the art window the prints foil the ground round the item
# more the darker the art is (fitted on 10 prints: plate ~ 260 - 0.4 * luminance, r -0.5) and leave the item itself
# bare: the item is found on the old art by GrabCut (a Stadium's art has none). The new name and text are cut out at
# the value the prints cut theirs.
ACE_GROUND = (260.0, -0.4, 90.0)   # plate = a + b * art luminance, at least the last
ACE_CUT = {"name": 21.0, "text": 27.0, "icon": 27.0, "gx_banner": 27.0}    # (a Z-Crystal's GX banner: zgx.py)
ACE_SUBJECT_INSET = (0.08, 0.06)   # GrabCut's rectangle: the window less this share of its width / height each side
ACE_SUBJECT_EDGE = 1.5             # px blur of the item's edge on the plate
ACE_SUBJECT_SHARE = (0.05, 0.75)   # an item found outside this share of the window is not one: the art all foiled
ACE_MARK = 60                      # plate value below which the name bar and panel are cut out (they are ~98)


def ace_frame_plate(kind):
    """The AceFoil plate of the kind's ACE SPEC frame with nothing printed (the art window still as one print has it):
    float32 733x1024; cached."""
    from . import aceframe

    def build():
        own = np.median(np.stack([plate(printings(i)["base"]) for i in aceframe.POOL[kind]]), axis=0)
        marks = np.zeros((H, W), bool)
        for x0, y0, x1, y1 in (aceframe.NAME_ZONE, aceframe.TEXT_ZONE):
            marks[y0:y1, x0:x1] = own[y0:y1, x0:x1] < ACE_MARK
        return fill(own, dilate(marks, MARK_GROW + 1))
    return _cached(f"ace-frame-v2-{kind}.png", build)


def ace_subject(art):
    """bool HxW of the window: the item on an art (RGB uint8), by GrabCut; all False when none is found."""
    h, w = art.shape[:2]
    sx, sy = ACE_SUBJECT_INSET
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * sx), int(h * sy), int(w * (1 - 2 * sx)), int(h * (1 - 2 * sy)))
    cv2.grabCut(cv2.cvtColor(art, cv2.COLOR_RGB2BGR), mask, rect, None, None, 5, cv2.GC_INIT_WITH_RECT)
    fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    lo, hi = ACE_SUBJECT_SHARE
    return fg if lo <= fg.mean() <= hi else np.zeros_like(fg)


def build_ace_convert(card, canvas, drawn):
    """Foil of an old ACE SPEC Trainer on the Scarlet & Violet ACE SPEC frame (ace.convert_card): the AceFoil the
    prints of its kind carry, on its own art. Same shape as build()."""
    from . import aceframe, trainer
    kind = card["kind"]
    record = printings(aceframe.POOL[kind][0])["base"]
    img = ace_frame_plate(kind).copy()
    x0, y0, x1, y1 = aceframe.tf.ART
    art = np.clip(trainer.old_art(card)[y0:y1, x0:x1, :3], 0, 255).astype(np.uint8)
    a, b, least = ACE_GROUND
    ground = np.maximum(a + b * (art.astype(np.float32) * [0.299, 0.587, 0.114]).sum(-1), least)
    ground = cv2.GaussianBlur(np.minimum(ground, 255), (0, 0), 2)
    if kind != "Stadium":
        bare = cv2.GaussianBlur(ace_subject(art).astype(np.float32), (0, 0), ACE_SUBJECT_EDGE)
        ground = ground * (1 - bare)
    template = aceframe.template(kind)[y0:y1, x0:x1, 3] / 255          # the window's rim belongs to the frame
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * template + ground * (1 - template)
    for kind_drawn, value in ACE_CUT.items():
        if kind_drawn in drawn:
            cover = np.clip(drawn[kind_drawn] * ACE_CUT_GAIN, 0, 1)
            img = img * (1 - cover) + value * cover
    spec = (legacy_shader(record.get("_s") or ""), material_name(record.get("_f") or ""), record.get("_cc") or None)
    return {"front": front_texture(canvas), "reverse": None,
            "base": (spec, plate_texture(img * (canvas[..., 3] / 255)), {})}


def files(foil, stem, card_id):
    """-> (record, {file name: PNG bytes}): <stem>-front.png, -wp.png, -wp-ph.png; record is <stem>-foil.json's
    content (file names in it relative to it)."""
    out = {}

    def png(name, arr):
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, "PNG", compress_level=2)    # the same pixels in half the time, 5 % larger
        out[name] = buf.getvalue()
        return name

    from . import japanese
    from . import reveals
    # TCG Live prints no Japanese card, nor yet a card revealed before its set is out (reveals.py)
    # nor a Trainer made from scratch (scratch.py)
    own = edit.is_scratch_id(card_id)
    revealed = not own and reveals.is_card(card_id) and tcg._revealed(tcg._set_of(card_id))
    live = None if own or japanese.is_japanese(card_id) or revealed else tcg.tcglive_id(card_id)
    record = {"id": card_id, "tcglive": live, "front": png(f"{stem}-front.png", foil["front"])}
    for key, suffix in (("base", "wp"), ("reverse", "wp-ph")):
        if foil[key] is None:
            record[key] = None
            continue
        (shader, material, pattern), img, *more = foil[key]
        extra = more[0] if more else {}
        record[key] = {"shader": shader, "material": material, "wp": png(f"{stem}-{suffix}.png", img),
                       "cc": pattern}
        for tex in ("etch", "cf"):          # carried over unchanged from the card's own printing
            name = f"{stem}-{suffix}-{tex}.png"
            record[key][tex] = png(name, extra[tex]) if extra.get(tex) is not None else None
    out[f"{stem}-foil.json"] = json.dumps(record, indent=2).encode()
    return record, out


def save(foil, out_dir, stem, card_id):
    """Write files() into out_dir; -> the -foil.json path."""
    _, written = files(foil, stem, card_id)
    for name, data in written.items():
        (Path(out_dir) / name).write_bytes(data)
    return Path(out_dir) / f"{stem}-foil.json"


def card_space(texture):
    """A 1024x1024 texture's card part (733x1024), for previews."""
    return texture[:, tcg.BLEED_X:tcg.BLEED_X + W]


# ---------------------------------------------------------------- Pokemon-GX kept as printed (gxprint.py, gxedit.py)
# A GX print's own plate (TCG Live: HoloFoil_SunLava) cuts out everything printed on it, keyline and all: the plate's
# median under each kind the GX composers draw, on 16 prints, is 0 for the name, HP, icons, Ability name and text, 16
# for the banner's white name (thin strokes); the Ability badge is lit (208) with its word cut out, and the name bar's
# GX logo is lit (246). So an edited GX's plate is its own with what the edits take off filled from the plate round it,
# then the new print cut out, the badge and logo moved as the print has them. What is taken off is rebuilt by LaMa on the
# plate (plate_inpainted), as the art under it is.
GX_CUT = ("name", "hp", "icon", "row_icon", "ability_name", "text", "gx_name", "row_text")
GX_OFF_GROW = 2          # px round what the edits take off: the plate's cut-outs reach a little past the keyline
# A full-art GX's etch (Rainbow, SunPillar: _e) hatches the art and leaves the words white out to their keyline (white
# share by px past the ink on SV46, SV48, SV75: 0.5-0.6 to 2 px, 0.25-0.35 at 3, 0.1 at 4); the Ability badge and the
# banner are etched black, the cost and row icons ringed. Carried over as printed, an edited card showed its old
# words in it: what the edits take off is rebuilt by LaMa from the hatching round it, the new print etched as the
# print etches its own.
GX_ETCH_WORDS = ("name", "hp", "ability_name", "text", "row_text")
GX_ETCH_REACH = 2        # px past the new words' ink the etch leaves white
GX_ETCH_OFF = 4          # px round what the edits take off that the old words' white reaches
ICON_RING_SPREAD = 900.0  # an icon's etch varies this much at least (levels squared: its rings are black and white)
ICON_RING_LEFT = 0.5     # and its rings (the mean at each distance from its centre) explain all but this share of it
ICON_RIM = 2.0           # px: gxedit._slot_icons' discs reach this far past the icon (its white ring)


def plate_inpainted(img, where):
    """A plate with the `where` pixels rebuilt by LaMa, as the art under them is (the edge of the Pokemon, which the
    foil leaves out, carries on through them; a smooth fill would grey it, and not reach the middle of a wide hole)."""
    from . import inpaint
    rgba = np.dstack([img, img, img, np.full_like(img, 255)]).astype(np.float32)
    out = inpaint.inpaint(rgba, where)[..., :3].mean(axis=-1)
    return np.where(where, out, img).astype(np.float32)


def build_gx(card_id, card, canvas, drawn, original):
    """Foil of a Pokemon-GX kept as printed (gxprint.compose_card): its own printing; where the edits set something
    again (gxedit), what was taken off is filled from the plate round it and the new print cut out, the Ability badge
    and the GX logo taken from the print's own plate; Stage pieces set again take the plate and etch their foil's
    prints give them (gxstage.foil_pieces), a new portrait's figure cut out. A type change leaves the plate (the print
    is recoloured where it is). Same shape as build(); a GX has no reverse holo. None for a print TCG Live does not have
    (tcg.ALT_PRINTS): there is no printing to take its foil from."""
    from . import gx, gxedit, gxstage
    if tcg.own_print(card_id):
        warnings.warn(f"{card_id}: TCG Live does not have this print, so it has no holofoil to make")
        return None
    out = {"front": modern_front(card_id, canvas), "base": None, "reverse": None}
    record = printings(card_id)["base"]
    if not is_foil(record):
        return out
    img = plate(record)
    original = gxedit.as_printed(original)        # the row as the print shows it (a -20 an edit sets to -30)
    groups = gxedit.changed(original, card)
    if groups:
        own = img.copy()
        scan = tcg.scan(card_id)            # the plate lies as the print does, whatever its colours
        printed = gxedit.printed_of(scan, original)
        off, groups = gxedit.off_card(card_id, original, card, groups)   # a shiny print: all of it (textless)
        lama, row, banner = gxedit.taken_off(scan, original, off, groups, printed, gxedit.keyline_grow(card_id))
        lama = gxedit.keep_shown(card_id, scan, original, lama)       # as the art keeps them (a shiny's outlines)
        lama = lama | gxstage.taken_off(original, card)               # a Stage card made Basic: its pieces
        off = dilate(lama | row | banner, GX_OFF_GROW)
        if off.any():
            img = plate_inpainted(img, off)
        if "badge" in drawn:                # the print's own badge: lit, its word cut out
            hue, sat, val = hsv(scan[..., :3])
            pills = gx.badge_pills(hue, sat, val, 330, H)
            if pills.any():
                ys, xs = np.nonzero(pills)
                img = put_badge(img, drawn["badge"], own, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
            else:
                img = cut(img, drawn, ("badge",))
        if "logo" in drawn:                 # the name bar's GX logo, lit as printed, moved with the name
            before = gxedit.logo_shape(scan, bool(original.get("tag_team")))
            cols = lambda a: np.flatnonzero(a.max(axis=0) > 0.5)
            if before.any() and len(cols(drawn["logo"])):
                moved = np.roll(own, int(cols(drawn["logo"])[0] - cols(before)[0]), axis=1)
                img = img * (1 - drawn["logo"]) + moved * drawn["logo"]
        img = cut(img, drawn, GX_CUT)
        img = _stage_foil(img, drawn, gxstage.foil_pieces(record.get("_f") or "", "plate"), card)
    spec = (legacy_shader(record.get("_s") or ""), material_name(record.get("_f") or ""), record.get("_cc") or None)
    extra = {"etch": texture(record, record.get("_e")), "cf": texture(record, record.get("_cf"))}
    if groups and extra["etch"] is not None:
        logo = None
        if "logo" in drawn:
            logo = gxedit.logo_shape(scan, bool(original.get("tag_team")))
        extra["etch"] = etch_gx(extra["etch"], lama | row | banner, drawn,
                                gxedit._slot_icons(scan[..., :3], 330, H - 120), logo)
        extra["etch"] = _stage_etch(extra["etch"], drawn, gxstage.foil_pieces(record.get("_f") or "", "etch"), card)
    out["base"] = (spec, plate_texture(img * (canvas[..., 3] / 255)), extra)
    return out


def _stage_foil(img, drawn, patterns, card):
    """A plate (card space) with the GX Stage pieces set again (drawn "gx_stage") as the foil's prints show them
    (patterns: gxstage.foil_pieces), the new portrait's figure (drawn "figure") cut out. As it is for a foil not
    measured."""
    a = drawn.get("gx_stage")
    pattern = patterns.get(int(card.get("stage") or 0))
    if a is None or pattern is None:
        return img
    img = img * (1 - a) + pattern * a
    if drawn.get("figure") is not None:
        img = img * (1 - np.clip(drawn["figure"], 0, 1))
    return img.astype(np.float32)


def _stage_etch(etch, drawn, patterns, card):
    """A full-art GX's etch with the Stage pieces set again (drawn "gx_stage") as the foil's prints etch them (their
    octagon black, figure and all)."""
    a = drawn.get("gx_stage")
    pattern = patterns.get(int(card.get("stage") or 0))
    if a is None or pattern is None:
        return etch
    n = etch.shape[0]
    out = etch.copy()
    view = _planes(out)
    colours = min(3, view.shape[2])
    c = np.clip(_etch_space(a, n), 0, 1)
    e = view[..., 0].astype(np.float32) * (1 - c) + _etch_space(pattern, n) * c
    view[..., :colours] = np.round(np.clip(e, 0, 255))[..., None].astype(view.dtype)
    return out


def _etch_space(cover, n):
    """Card-space coverage (HxW, 0..1) in an n x n texture's space (the card in the middle of TEX x TEX)."""
    tex = np.zeros((TEX, TEX), np.float32)
    tex[:, tcg.BLEED_X:tcg.BLEED_X + W] = cover
    return tex if n == TEX else cv2.resize(tex, (n, n), interpolation=cv2.INTER_AREA)


def _grey_inpainted(img, where):
    """A one-channel texture with the `where` pixels rebuilt by LaMa from round them."""
    from . import inpaint
    rgba = np.dstack([img, img, img, np.full_like(img, 255)]).astype(np.float32)
    return np.where(where, inpaint.inpaint(rgba, where)[..., :3].mean(axis=-1), img).astype(np.float32)


def _shifted(img, dx, dy=0.0):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def etch_gx(etch, off, drawn, own_icons=None, logo_before=None):
    """A full-art GX's etch (as TCG Live has it) after its print was edited in place (gxedit): what the edits took off
    (off: card space, the old words' white keyline reached past it by GX_ETCH_OFF) rebuilt by LaMa from the hatching
    round it; the new words white out to GX_ETCH_REACH past their ink, a new Ability badge black, new cost and row
    icons ringed as the print's own first cost icon is (own_icons: the print's icon discs, card space), the name's GX
    logo moved with it (logo_before: where it was)."""
    n = etch.shape[0]
    out = etch.copy()
    view = _planes(out)
    colours = min(3, view.shape[2])                        # not an alpha channel
    before = view[..., 0].astype(np.float32)
    e = before.copy()
    gone = _etch_space(dilate(off, GX_ETCH_OFF).astype(np.float32), n) > 0.02
    if gone.any():
        e = _grey_inpainted(e, gone)
    k = n / TEX                                            # etch px per card px
    if logo_before is not None and logo_before.any() and drawn.get("logo") is not None and drawn["logo"].any():
        cols = lambda a: np.flatnonzero(a.max(axis=0) > 0.5)
        dx = float(cols(drawn["logo"])[0] - cols(logo_before)[0]) * k
        c = np.clip(_etch_space(dilate(drawn["logo"] > 0.5, 2).astype(np.float32), n), 0, 1)
        e = e * (1 - c) + _shifted(before, dx) * c
    words = np.zeros((H, W), np.float32)
    for kind in GX_ETCH_WORDS:
        if kind in drawn:
            np.maximum(words, drawn[kind], out=words)
    if words.any():
        r = GX_ETCH_REACH
        grown = cv2.dilate(words, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        c = np.clip(_etch_space(grown, n), 0, 1)
        e = e * (1 - c) + 255 * c
    if drawn.get("badge") is not None:
        e = e * (1 - np.clip(_etch_space(drawn["badge"], n), 0, 1))
    donor = _icon_donor(before, own_icons, k) if own_icons is not None else None
    if donor is not None:
        for kind in ("icon", "row_icon"):
            if drawn.get(kind) is not None:
                _stamp_icons(e, drawn[kind], *donor, k, tcg.BLEED_X)
    view[..., :colours] = np.round(np.clip(e, 0, 255))[..., None].astype(view.dtype)
    return out


def _stamp_icons(img, cover, patch, pr, k=1.0, x_off=0, snap=False):
    """Each round icon drawn in cover (card space) stamped on img in place, as patch (a square round an icon of radius
    pr px, its centre in the middle) shows one, scaled to it. img: card space (k 1, x_off 0) or a texture's (k its px
    per card px, x_off the card's left edge in card px). snap: an icon about the patch's size is set on whole px,
    unscaled (an etch's fine rings stay sharp)."""
    q = (patch.shape[0] - 1) / 2
    for icon in _icons_of(cover):
        cx, cy, r = (icon[0] + x_off) * k, icon[1] * k, icon[2] * k
        s = r / pr
        if snap and abs(s - 1) < 0.05:
            cx, cy, s = round(cx), round(cy), 1.0
        ty0, ty1 = max(int(cy - r) - 2, 0), min(int(cy + r) + 3, img.shape[0])
        tx0, tx1 = max(int(cx - r) - 2, 0), min(int(cx + r) + 3, img.shape[1])
        if ty1 <= ty0 or tx1 <= tx0:
            continue
        yy, xx = np.mgrid[ty0:ty1, tx0:tx1].astype(np.float32)
        stamp = cv2.remap(patch, (q + (xx - cx) / s).astype(np.float32),
                          (q + (yy - cy) / s).astype(np.float32), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        disc = np.clip(r + 0.5 - np.hypot(xx - cx, yy - cy), 0, 1)
        img[ty0:ty1, tx0:tx1] = img[ty0:ty1, tx0:tx1] * (1 - disc) + stamp * disc
    return img


def _radial(src, cx, cy, r):
    """(what the mean at each distance from (cx, cy) leaves of src's disc of radius r, as a share of its variance;
    that variance; the square patch round it): how round a shape is, centred there."""
    q = int(np.ceil(r)) + 2
    yy, xx = np.mgrid[-q:q + 1, -q:q + 1].astype(np.float32)
    patch = cv2.remap(src, (xx + cx).astype(np.float32), (yy + cy).astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    d = np.round(np.hypot(xx, yy) * 2).astype(int)
    inside = d <= 2 * r
    rings = (np.bincount(d[inside], weights=patch[inside]) / np.maximum(np.bincount(d[inside]), 1))[d[inside]]
    spread = float(patch[inside].var())
    return float(((patch[inside] - rings) ** 2).mean()) / max(spread, 1.0), spread, patch


def _centred(src, cx, cy, r, reach=2.0):
    """(cx, cy) moved by up to reach px (half px steps) to where src's disc of radius r there is roundest (_radial)."""
    steps = np.arange(-reach, reach + 0.01, 0.5)
    return min(((cx + dx, cy + dy) for dx in steps for dy in steps), key=lambda c: _radial(src, c[0], c[1], r)[0])


def _icons_of(cover):
    """[(cx, cy, r)] card space: the round icons drawn in a coverage, a row of touching ones (a cost) split by its
    width (each as wide as tall)."""
    out = []
    for mask, (x0, y0, x1, y1) in _parts(cover):
        if mask.sum() < 60:
            continue
        m = max(1, int(round((x1 - x0) / max(y1 - y0, 1))))
        step = (x1 - x0) / m
        ys, xs = np.nonzero(mask)
        for i in range(m):
            piece = (xs >= x0 + i * step) & (xs < x0 + (i + 1) * step)
            if piece.sum() >= 30:        # its centre and radius from its pixels (a disc's centroid and area)
                out.append((float(xs[piece].mean()), float(ys[piece].mean()), float(np.sqrt(piece.sum() / np.pi))))
    return out


def _icon_donor(etch, discs, k):
    """(the etch of the print's first cost icon, as a square patch round its centre; its radius in etch px), or None:
    the rings the etch draws an icon with."""
    src = etch.astype(np.float32)
    rings_at = lambda cx, cy, r: _radial(src, cx, cy, r)      # what rings leave
    best = None
    for x, y, r in _icons_of(discs.astype(np.float32)):      # circles found on the print: icons, now and then art
        r = (r - ICON_RIM) * k                                # the icon, not the white ring round it
        tries = [rings_at((x + tcg.BLEED_X + dx) * k, (y + dy) * k, r)
                 for dx in np.arange(-2, 2.01, 0.5) for dy in np.arange(-2, 2.01, 0.5)]   # its centre, to a half px
        left, spread, patch = min(tries, key=lambda t: t[0])
        if spread > ICON_RING_SPREAD and left < ICON_RING_LEFT and (best is None or left < best[0]):
            best = (left, patch, r)
    return None if best is None else best[1:]


# ---------------------------------------------------------------- a Pokemon VMAX kept as printed (vmaxedit.py)
# Every VMAX printing TCG Live has carries a plate and an etch (_e): the regular Holo Rare VMAX and the promos
# SunPillar_Amplify, the Secret ones (rainbow, alternate art) and Shining Fates' Shiny Vault SWSecret. Measured on 30
# of them (12 regular, 10 Secret, 4 Shiny Vault, 4 promos), each kind of print where the composers set the original
# again (vmaxedit), the median of its core against the plate round it:
# - plate: the name, HP, attack and Ability names, damage, text and the weakness row's words cut out to 0, keylines
#   and all; the VMAX logo ~45 (mostly cut); a cost or row icon a flat 178 disc (a cost icon with a darker rim where its
#   white ring is, a row icon none: the bar round it is 250); the name bar's type icon 180 (106 on a Secret print);
#   the Ability badge lit (255), its word cut out.
# - etch: the name, HP, logo, Ability badge and the weakness row black; attack and Ability names, damage and text white
#   with their keylines, reaching about 1 px past them (white share 0.5 at 1 px, 0.3 at 2, 0.17 round them); the black
#   ones end at their keylines; cost and row icons black discs on a regular print, ringed on a Secret one.
# So an edited VMAX's plate and etch are its own with what the edits take off rebuilt by LaMa from round it (as the
# art under it is), then the new print set as the print sets its own: words cut out of the plate, white or black on
# the etch; icons stamped as the print's own first ones show on each (found on the print, centred where they are
# roundest); the badge and logo taken from the print's own plate, moved where they now are. A type change swaps the
# type icon for one of the same shape: the plate and etch keep it.
VMAX_CUT = ("name", "hp", "ability_name", "text", "row_text")    # cut out of the plate (0)
VMAX_ETCH_WHITE = ("ability_name", "text")
VMAX_ETCH_BLACK = ("name", "hp", "row_text", "badge")
VMAX_ETCH_REACH = 1        # px past the white words' keylines the etch leaves white
VMAX_OFF_GROW = 2          # px round what the edits take off: the plate's cut-outs reach a little past the keyline
VMAX_ICON_REACH = 2.0      # px a print's icon may lie off where it is found
# A cost or row icon's plate: its middle is flat at VMAX_ICON_PLATE (188 cost icons on 50 prints, std within 14 px of
# the centre: median 0.7, 5th percentile 0.4; placed off them on text or art: 30 to 100), its disc varies at least
# VMAX_ICON_SPREAD (levels squared; 217 cost icons on 60 prints: 1st percentile 957, its dark rim; 213 row icons: 40,
# its edge on the bar). It is looked for in a square of VMAX_ICON_LOOK's side px round each point near where it is
# set (x, y reach): vmaxedit.Printed sets some prints' blocks a line of text (28.6 px) off (10 of 181).
VMAX_ICON_PLATE, VMAX_ICON_PLATE_TOL, VMAX_ICON_FLAT = 178.0, 15.0, 6.0
VMAX_ICON_LOOK = {"icon": (19, 6, 32), "row_icon": (11, 4, 4)}
VMAX_ICON_SPREAD = {"icon": 600.0, "row_icon": 20.0}
# prints that lend their icons (by shader: a regular print's etch draws them black, a Secret one's ringed) and their
# Ability badge to a print without its own
VMAX_ICON_REFS = {"Cards/Foil/HoloFoil_SunPillar_Amplify_J": "swsh3-20", "Cards/Foil/HoloFoil_SWSecret_J": "swsh7-215"}
VMAX_ICON_REF = "swsh3-20"
VMAX_BADGE_REF = "swsh4-21"
# A regular Pokemon V's plate (vedit.py, the same template) leaves its cost and row icons matte: 0 at the middle of
# every one on the 76 Holo Rare V measured (a VMAX's: VMAX_ICON_PLATE). Below ICON_MATTE (median of the print's own
# icons, a (2 ICON_MATTE_R + 1) px square at each middle) an edited print's new icons are cut out, not stamped.
ICON_MATTE, ICON_MATTE_R = 60.0, 3


def vmax_own_icons(printed, original):
    """{"icon": [(cx, cy)], "row_icon": [(cx, cy)]}: card space, where the print sets its cost icons (its attacks
    where vmaxedit.Printed finds them: circles found on the print are as often art or letters) and its weakness row's
    icons (weakness, resistance, Retreat), as the composers place them."""
    from . import vmaxedit as vm
    _, moved, _ = printed.moves
    cost = []
    for kind, _, got, dy in moved:
        if kind == "attack" and got.get("icon") is not None:
            cost += [(x, y) for x, y, _ in _icons_of(np.roll(got["icon"], dy, 0))]
    row = [(vm.ROW_ICONS[s], vm.ROW_Y) for s in ("weakness", "resistance") if original.get(s)]
    row += [(vm.RETREAT_X0 + vm.RETREAT_PITCH * i, vm.ROW_Y) for i in range(int(original.get("retreat") or 0))]
    return {"icon": cost, "row_icon": row}


def icons_matte(img, places, record):
    """Whether a print's plate leaves its cost and row icons matte (0): every regular Holo Rare V TCG Live has (76 of
    them measured: 0 at each icon's middle), where a VMAX's and a promo V with an etch light them (VMAX_ICON_PLATE).
    img: the print's own plate; places: vmax_own_icons. A print with no icons to look at goes by its etch: none, matte."""
    got = [float(np.median(img[max(int(round(y)) - ICON_MATTE_R, 0):int(round(y)) + ICON_MATTE_R + 1,
                               max(int(round(x)) - ICON_MATTE_R, 0):int(round(x)) + ICON_MATTE_R + 1]))
           for kind in ("icon", "row_icon") for x, y in places.get(kind, ())]
    if not got:
        return not record.get("_e")
    return float(np.median(got)) < ICON_MATTE


def vmax_donors(img, etch, places):
    """{kind: ((plate patch, radius), (etch patch, radius) or None)}: each kind of icon as the plate and the etch
    (one channel, n x n, or None) show the print's roundest one of it (places: vmax_own_icons). Kinds it prints none
    of are left out."""
    from . import vmaxedit as vm
    radius = {"icon": vm.COST_R, "row_icon": vm.ROW_R}
    out = {}
    for kind, at in places.items():
        r = radius[kind]
        best = None
        for place in at:
            c = _flat_disc(img, *place, *VMAX_ICON_LOOK[kind])
            if c is None:
                continue                # no icon there (the finder set its block a line off; art, text)
            c = _centred(img, *c, r, VMAX_ICON_REACH)
            left, spread, _ = _radial(img, *c, r)
            if spread < VMAX_ICON_SPREAD[kind]:
                continue                        # flat: no icon's rim
            if best is None or left < best[0]:
                best = (left, c)
        if best is None:
            continue
        (cx, cy), e = best[1], None
        if etch is not None:            # on whole etch px: its rings are a px or two wide, a half px greys them
            k = etch.shape[0] / TEX
            ex, ey = round((cx + tcg.BLEED_X) * k), round(cy * k)
            ex, ey = min(((ex + dx, ey + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)),
                         key=lambda c: _radial(etch, c[0], c[1], r * k)[0])
            e = (_radial(etch, ex, ey, r * k)[2], r * k)
        out[kind] = ((_radial(img, cx, cy, r)[2], r), e)
    return out


def _flat_disc(img, cx, cy, side, reach_x, reach_y):
    """Where near (cx, cy) (within reach_x, reach_y px) img holds an icon's flat middle: the centre of the patch of
    points whose side x side px square round them is VMAX_ICON_PLATE and flat (VMAX_ICON_FLAT), the largest there;
    None if there is none."""
    x0, x1 = max(int(cx - reach_x), 0), min(int(cx + reach_x) + 1, W)
    y0, y1 = max(int(cy - reach_y), 0), min(int(cy + reach_y) + 1, H)
    if x1 <= x0 or y1 <= y0:
        return None
    m = side // 2 + 1
    a0, a1, b0, b1 = max(x0 - m, 0), min(x1 + m, W), max(y0 - m, 0), min(y1 + m, H)
    part = img[b0:b1, a0:a1].astype(np.float32)
    mean = cv2.blur(part, (side, side))
    std = np.sqrt(np.maximum(cv2.blur(part * part, (side, side)) - mean * mean, 0))
    ok = (np.abs(mean - VMAX_ICON_PLATE) <= VMAX_ICON_PLATE_TOL) & (std < VMAX_ICON_FLAT)
    ok = ok[y0 - b0:y1 - b0, x0 - a0:x1 - a0]
    n, labels, stats, centres = cv2.connectedComponentsWithStats(ok.astype(np.uint8))
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return float(centres[i][0] + x0), float(centres[i][1] + y0)


def _vmax_etch(record):
    e = texture(record, record.get("_e"))
    return None if e is None else _planes(e)[..., 0].astype(np.float32)


@functools.lru_cache(maxsize=4)
def _vmax_ref_donors(card_id):
    """vmax_donors of a VMAX_ICON_REFS print, as it is printed."""
    from . import vmaxedit as vm
    record, original = printings(card_id)["base"], vm.read_card(card_id)
    return vmax_donors(plate(record).astype(np.float32), _vmax_etch(record),
                       vmax_own_icons(vm.Printed(tcg.scan(card_id), original), original))


def _vmax_badge_box(printed):
    """The box (x0, y0, x1, y1) round the print's first Ability badge, where vmaxedit.Printed finds its block (its
    red alone is no guide: red art passes for a badge), or None."""
    _, moved, _ = printed.moves
    for kind, _, got, dy in moved:
        if kind == "ability" and got.get("badge") is not None and got["badge"].max() > 0.5:
            ys, xs = np.nonzero(np.roll(got["badge"] > 0.5, dy, 0))
            return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    return None


@functools.lru_cache(maxsize=1)
def _vmax_ref_badge():
    """(VMAX_BADGE_REF's plate, the box round its Ability badge)."""
    from . import vmaxedit as vm
    printed = vm.Printed(tcg.scan(VMAX_BADGE_REF), vm.read_card(VMAX_BADGE_REF))
    return plate(printings(VMAX_BADGE_REF)["base"]).astype(np.float32), _vmax_badge_box(printed)


def vmax_kept(original, card):
    """bool HxW: the print's icons an edit keeps, which what it takes off round them must not reach when it is rebuilt
    (on the etch it is grown by GX_ETCH_OFF): the type icon (its plate and etch stay whatever the type), the weakness
    and resistance icons whose side does not change, and the Retreat circles the card keeps."""
    from . import vmaxedit as vm
    yy, xx = np.mgrid[:H, :W]
    out = np.hypot(xx - vm.TYPE_ICON[0], yy - vm.TYPE_ICON[1]) <= vm.TYPE_ICON_COVER
    r = vm.ROW_R + vm.KEPT_MARGIN
    for side, x in vm.ROW_ICONS.items():
        if original.get(side) and vm._side_view(original.get(side)) == vm._side_view(card.get(side)):
            out |= np.hypot(xx - x, yy - vm.ROW_Y) <= r
    for i in range(min(int(original.get("retreat") or 0), int(card.get("retreat") or 0))):
        out |= np.hypot(xx - (vm.RETREAT_X0 + vm.RETREAT_PITCH * i), yy - vm.ROW_Y) <= r
    return out


def _not_type_icon(cover):
    """An "icon" coverage without the name bar's type icon (a type change: its plate and etch stay)."""
    from . import vmaxedit as vm
    yy, xx = np.mgrid[:H, :W]
    away = np.hypot(xx - vm.TYPE_ICON[0], yy - vm.TYPE_ICON[1]) > vm.TYPE_ICON_COVER + 3
    return cover * away


def build_vmax(card_id, card, canvas, drawn, original, editor=None):
    """Foil of a Pokemon VMAX kept as printed (vmaxedit.compose_card): its own printing (plate and etch); where the
    edits set something again, what was taken off is rebuilt by LaMa from round it and the new print set on both as
    the print sets its own (see above). Same shape as build(); a VMAX has no reverse holo. None for a print TCG Live
    does not have (tcg.ALT_PRINTS). editor: the module that edited the print (default vmaxedit; vedit for a Pokemon V
    kept a V: the same Sword & Shield template, plates and etches as a VMAX's, its icons where a VMAX's are; a type
    change, which recolours a regular V's band, keeps the plate as printed, as it keeps a VMAX's; vstaredit for a
    Pokemon VSTAR). An editor may say how its prints differ: FOIL_CUTS, the kinds its plate cuts out (default
    VMAX_CUT, then its FOIL_CUT); FOIL_ETCH_BLACK, the kinds its etch blacks out (default VMAX_ETCH_BLACK); foil_edit
    (plate, etch, scan, original, card, printed) -> (plate, etch, card-space bool mask they now hold as the edit
    wants it, not to be rebuilt round the taken-off print: a VSTAR's grown VSTAR Power panel)."""
    from . import vmaxedit
    vm = editor or vmaxedit
    if tcg.own_print(card_id):
        warnings.warn(f"{card_id}: TCG Live does not have this print, so it has no holofoil to make")
        return None
    out = {"front": modern_front(card_id, canvas), "base": None, "reverse": None}
    record = printings(card_id)["base"]
    if not is_foil(record):
        return out
    img = plate(record).astype(np.float32)
    spec = (legacy_shader(record.get("_s") or ""), material_name(record.get("_f") or ""), record.get("_cc") or None)
    extra = {"etch": texture(record, record.get("_e")), "cf": texture(record, record.get("_cf"))}
    groups = tuple(g for g in vm.changed(original, card) if g != "type")    # a type change keeps both
    if groups:
        own = img.copy()
        scan = tcg.scan(card_id)
        printed = vm.printed_of(scan, original)
        lama, row = vm.taken_off(scan, original, card, groups, printed)
        off = lama | row
        kept = vmax_kept(original, card)
        if off.any():
            img = plate_inpainted(img, dilate(off, VMAX_OFF_GROW) & ~kept)
        edit_foil = getattr(vm, "foil_edit", None)
        if edit_foil is not None:           # the editor's own changes to both (a VSTAR's grown panel)
            img, extra["etch"], held = edit_foil(img, extra["etch"], scan, original, card, printed)
            off = off & ~held
        icons = {k: _not_type_icon(drawn[k]) if k == "icon" else drawn[k]
                 for k in ("icon", "row_icon") if drawn.get(k) is not None}
        icons = {k: c for k, c in icons.items() if c.max() > 0.5}
        donors, matte = {}, {}
        if icons and icons_matte(own, vmax_own_icons(printed, original), record):
            matte, icons = icons, {}       # a regular V's: cut out as the words are (its type icon as printed)
        if icons:
            donors = vmax_donors(own, _vmax_etch(record), vmax_own_icons(printed, original))
            ref = VMAX_ICON_REFS.get(record.get("_s") or "", VMAX_ICON_REF)
            for kind in icons:
                if kind not in donors and ref != card_id:
                    donors[kind] = _vmax_ref_donors(ref).get(kind)
                if donors.get(kind) is None and kind == "row_icon" and donors.get("icon"):
                    donors[kind] = donors["icon"]              # a cost icon, scaled, is the next best
        for kind, c in icons.items():
            if donors.get(kind):
                _stamp_icons(img, c, *donors[kind][0])
        if drawn.get("badge") is not None and drawn["badge"].max() > 0.5:   # the badge: lit, its word cut out
            box = _vmax_badge_box(printed) if original.get("abilities") else None
            src, box = (own, box) if box else _vmax_ref_badge()
            img = put_badge(img, drawn["badge"], src, box)
        logo = vm.logo_shape(scan) if drawn.get("logo") is not None else None
        cols = lambda a: np.flatnonzero(a.max(axis=0) > 0.5)
        if logo is not None and logo.any() and len(cols(drawn["logo"])):    # the VMAX logo, moved with the name
            moved = np.roll(own, int(cols(drawn["logo"])[0] - cols(logo)[0]), axis=1)
            img = img * (1 - drawn["logo"]) + moved * drawn["logo"]
        more = tuple(getattr(vm, "FOIL_CUT", ()))       # pieces of the editor's own (a V's Stage: vstage.py)
        cuts = tuple(getattr(vm, "FOIL_CUTS", VMAX_CUT))
        img = cut(img, {**drawn, **matte}, cuts + more + tuple(matte))
        if extra["etch"] is not None:
            extra["etch"] = etch_vmax(extra["etch"], off, {**drawn, **matte}, icons,
                                      {k: d[1] for k, d in donors.items() if d and d[1] is not None}, logo, kept,
                                      black=tuple(getattr(vm, "FOIL_ETCH_BLACK", VMAX_ETCH_BLACK)) + more
                                      + tuple(matte))
    out["base"] = (spec, plate_texture(img * (canvas[..., 3] / 255)), extra)
    return out


def etch_vmax(etch, off, drawn, icons, donors, logo_before=None, kept=None, black=VMAX_ETCH_BLACK):
    """A VMAX's etch (as TCG Live has it) after its print was edited in place (vmaxedit): what the edits took off
    (off: card space, reached past by GX_ETCH_OFF, not into kept: vmax_kept) rebuilt by LaMa from round it; the new attack and Ability words
    white out to VMAX_ETCH_REACH past their keylines, the name, HP, badge and the weakness row's words black, the icons
    (icons: {kind: coverage}) stamped as donors ({kind: (etch patch, radius)}: vmax_donors) show the print's own, the
    VMAX logo moved with the name (logo_before: where it was)."""
    n = etch.shape[0]
    out = etch.copy()
    view = _planes(out)
    colours = min(3, view.shape[2])                        # not an alpha channel
    before = view[..., 0].astype(np.float32)
    e = before.copy()
    grown = dilate(off, GX_ETCH_OFF)
    if kept is not None:
        grown &= ~dilate(kept, 1)
    gone = _etch_space(grown.astype(np.float32), n) > 0.02
    if gone.any():
        e = _grey_inpainted(e, gone)
    k = n / TEX                                            # etch px per card px
    if logo_before is not None and logo_before.any() and drawn.get("logo") is not None and drawn["logo"].any():
        cols = lambda a: np.flatnonzero(a.max(axis=0) > 0.5)
        dx = float(cols(drawn["logo"])[0] - cols(logo_before)[0]) * k
        c = np.clip(_etch_space(dilate(drawn["logo"] > 0.5, 2).astype(np.float32), n), 0, 1)
        e = e * (1 - c) + _shifted(before, dx) * c

    def cover(kinds):
        got = np.zeros((H, W), np.float32)
        for kind in kinds:
            if drawn.get(kind) is not None:
                np.maximum(got, drawn[kind], out=got)
        return got

    white = cover(VMAX_ETCH_WHITE)
    if white.any():
        r = VMAX_ETCH_REACH
        grown = cv2.dilate(white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        c = np.clip(_etch_space(grown, n), 0, 1)
        e = e * (1 - c) + 255 * c
    black = cover(black)
    if black.any():
        e = e * (1 - np.clip(_etch_space(black, n), 0, 1))
    for kind, c in icons.items():
        if donors.get(kind) is not None:
            _stamp_icons(e, c, *donors[kind], k, tcg.BLEED_X, snap=True)
    view[..., :colours] = np.round(np.clip(e, 0, 255))[..., None].astype(view.dtype)
    return out

