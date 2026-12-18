"""Japanese cards: their data (TCGdex's Japanese database), their scans (Limitless's copies of the official
images) and their English version.

A Japanese card's id is its TCGdex Japanese id with "ja-" before it: ja-M6-080 (TCGdex M6-080, Kyogre, Storm
Emeralda's Art Rare), ja-SV-P-001. The prefix keeps them apart from English ids, which can read the same (neo1-1)
or differ only in case on a Windows disk.

English version, in this order:
- twin: an English print of the same card with the same art (TCGdex's English cards of the same Pokemon whose card
  text says the same - HP, type, stage, costs, damages, weakness, retreat - and whose art matches the scan's): the
  card is that print. tcg.py hands its English id on (twin_of), so it is edited and foiled as any English card.
- otherwise the card is converted (english.py): its card text from the English card that says the same (its
  counterpart: names and effects as TPCi translated them), else from Claude (wording.ask; cached per card, the
  editor can change any of it); its Pokemon names from PokeAPI; its flavour text from the counterpart, else
  PokeAPI's English entry of the game whose Japanese entry the card prints, else Claude. Its print is the Japanese
  scan with the Japanese text taken off and the English set as the English prints set it.

Sets TCGdex does not list yet (Aura Seeker, M7): jaofficial.py reads them off the official Japanese card database
and a set guide's images, in TCGdex's shape (record, set_record, all_sets, raw_scan ask it first).

Scans: Limitless (https://limitlesstcg.nyc3.cdn.digitaloceanspaces.com/tpc/<SET>/<SET>_<n>_R_JP.png, 736x1024, the
official card images), jaofficial's for its sets (868x1212), or a scan of your own in <cache>/jp-scans/own/<id>.png (any size; the editor's upload). They
are registered onto the English layout: the inner edges of the silver border (each found as the strongest edge
along it, averaged down its length: a holo print's rainbow border does not move it) moved onto the English prints'
(measured on Delta Reign's TCG Live fronts), a scale and shift per axis.
"""
import copy
import functools
import hashlib
import json
import re
import warnings
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

from . import cache

JA = "https://api.tcgdex.net/v2/ja"
POKEAPI = "https://pokeapi.co/api/v2"
PREFIX = "ja-"
LIMITLESS = "https://limitlesstcg.nyc3.cdn.digitaloceanspaces.com/tpc"
W, H = 733, 1024
DATA_VERSION = 3           # bump when card() makes its English record differently (cached)
SCAN_VERSION = 1           # bump when printed() registers differently (cached)
ID = re.compile(r"ja-([A-Za-z0-9][A-Za-z0-9.+]*(?:-P)?)-([A-Za-z0-9]{1,10})")
# TCGdex's Japanese series -> the English era their frame is (only these are converted in place)
ERAS = {"M": "me", "SV": "sv", "S": "swsh", "SM": "sm", "XY": "xy", "BW": "bw"}
MODERN_ERAS = ("sv", "me")
# Set ids Limitless writes otherwise (its promos drop the hyphen)
LIMITLESS_SETS = {"SV-P": "SVP", "M-P": "MP", "S-P": "SP", "SM-P": "SMP"}

# The English prints' inner border edges (px, at 733x1024; between pixel columns / rows): the medians of 40 regular
# and Illustration Rare TCG Live fronts of me04-me06 and sv10 (spread 0.1-0.2 px; the bottom 1 px over the
# Illustration Rares' art), and of 40 ex fronts (Double Rare, Ultra Rare, Special Illustration Rare, Mega ex): their
# frame's bevel sits half a pixel further in, and its bottom edge is not the strongest step there (the rule box,
# the footer's boxes): an ex scan's height scale is its width's times the scans' own ASPECT.
EDGES = {"regular": {"L": 27.68, "R": 702.90, "T": 27.67, "B": 995.14},
         "ex": {"L": 28.2, "R": 702.97, "T": 28.12, "B": None}}
EDGE_REACH = 5             # px either side of where an edge lies on a card of the scan's size it is looked for
# A Limitless scan (736x1024, the official images) is a touch taller for its width than the English fronts: its
# height scale over its width scale, on 7 regular and Art Rare scans of M6, SV9 and M2a (1.0008-1.0015)
ASPECT = 1.0012
# Where the edges lie on a Limitless scan (the medians of 14 scans of M6, SV9 and M2a, within 0.3 px of them but
# for a Mega ex whose art runs to its border, 2.5 px off on the left): a measured edge further than EDGE_TRUST from
# its place there is not the border's, and the place is taken instead. A scan of your own is measured only.
LIMITLESS_SIZE = (736, 1024)
LIMITLESS_EDGES = {"regular": {"L": 28.45, "R": 706.1, "T": 26.6, "B": 996.6},
                   "ex": {"L": 28.95, "R": 706.2, "T": 27.2, "B": None}}
# The official images at full size (868x1212: the official database's and the set guides' of jaofficial.py): the
# medians of Aura Seeker's (M7) 64 regular Pokemon and 8 ex (spread 0.3-0.6 px; a Trainer's frame puts no edge at
# the top one's place: 28.1 is its own; Mega Absol Z ex M7-030's art passes the top at 37.5).
OFFICIAL_SIZE = (868, 1212)
OFFICIAL_EDGES = {"regular": {"L": 33.55, "R": 833.12, "T": 33.48, "B": 1177.58},
                  "ex": {"L": 34.02, "R": 833.35, "T": 34.09, "B": None}}
PRIORS = {LIMITLESS_SIZE: LIMITLESS_EDGES, OFFICIAL_SIZE: OFFICIAL_EDGES}
EDGE_TRUST = 1.0
EDGE_ALONG = (150, 850)    # rows the left and right edges are averaged over; columns for top and bottom: EDGE_ACROSS
EDGE_ACROSS = (150, 600)
EDGE_SPREAD = 2            # px either side of the strongest step the edge's centroid is taken over
SCALE_RANGE = (0.97, 1.03)  # a registration scaling past this is no card's: the edges were not found


def is_japanese(card_id):
    return isinstance(card_id, str) and card_id.startswith(PREFIX)


def valid_id(card_id):
    return isinstance(card_id, str) and ID.fullmatch(card_id) is not None


def tcgdex_id(card_id):
    """ja-M6-080 -> M6-080."""
    return card_id[len(PREFIX):]


def split(card_id):
    """ja-M6-080 -> ("M6", "080")."""
    m = ID.fullmatch(card_id or "")
    if not m:
        raise ValueError(f"{card_id!r} is not a Japanese card id (like ja-M6-080)")
    return m.group(1), m.group(2)


def set_of(card_id):
    return split(card_id)[0]


# ---------------------------------------------------------------- TCGdex's Japanese data
def _url_part(s):
    return quote(s, safe="")


def record(card_id):
    """The card's TCGdex Japanese record (cached); a set TCGdex does not list yet: the official database's
    (jaofficial.py), in TCGdex's shape."""
    from . import jaofficial
    if jaofficial.is_local(set_of(card_id)):
        return jaofficial.record(card_id)
    try:
        data = cache.fetch_json(f"{JA}/cards/{_url_part(tcgdex_id(card_id))}", cache.path("data", f"{card_id}.json"))
    except cache.DownloadError:
        data = None
    if not isinstance(data, dict) or not data.get("id"):
        extra = _extra().get(tcgdex_id(card_id))      # a card TCGdex lacks, written by hand in jaextra.json
        if extra is None:
            raise ValueError(f"TCGdex has no Japanese card {tcgdex_id(card_id)!r}")
        return copy.deepcopy(extra)
    return data


def _extra():
    """jaextra.json: hand-written TCGdex-shaped records of cards TCGdex does not list yet (their scans: Limitless's)."""
    return json.loads(Path(__file__).with_name("jaextra.json").read_text(encoding="utf-8"))


def set_record(set_id):
    """The Japanese set's TCGdex record (cached), or jaofficial's for a set TCGdex does not list yet."""
    from . import jaofficial
    if jaofficial.is_local(set_id):
        return jaofficial.set_record(set_id)
    data = cache.fetch_json(f"{JA}/sets/{_url_part(set_id)}", cache.path("data", f"set-ja-{set_id}.json"))
    if not isinstance(data, dict) or not data.get("id"):
        raise ValueError(f"TCGdex has no Japanese set {set_id!r}")
    return data


def all_sets():
    """TCGdex's Japanese sets (refreshed daily, as tcg._fresh_json does the English ones), and the sets jaofficial
    reads (their cards from the official database, whether TCGdex lists them or not)."""
    from . import jaofficial, tcg
    try:
        listed = tcg._fresh_json(f"{JA}/sets", "sets-ja.json")
    except cache.DownloadError:
        listed = []
    local = jaofficial.set_briefs()
    ids = {s["id"] for s in local}
    return [s for s in listed if s.get("id") not in ids] + local


def era(card_id):
    """The English era the card's frame is: "me", "sv", "swsh", "sm", ... ("" when not known)."""
    try:
        serie = (set_record(set_of(card_id)).get("serie") or {}).get("id", "")
    except (ValueError, cache.DownloadError):
        return ""
    return ERAS.get(serie, "")


def is_modern(card_id):
    """A Scarlet & Violet or Mega Evolution era print (its frame is the English prints')."""
    return is_japanese(card_id) and era(card_id) in MODERN_ERAS


def normalise(text):
    """The card id for what the user typed: ja-M6-080, M6-080, M6 080, m6-80, M6/80 -> ja-M6-080 (the set as TCGdex
    writes it, the number as its set lists it). None when no Japanese set has it."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    if s.lower().startswith(PREFIX):
        s = s[len(PREFIX):]
    m = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9.+]*(?:-P)?)[-\s/_]+([A-Za-z0-9]{1,10})", s)
    if not m:
        return None
    want_set, want_no = m.groups()
    try:
        sets = all_sets()
    except cache.DownloadError:
        return None
    set_id = next((x["id"] for x in sets if x["id"] == want_set), None) \
        or next((x["id"] for x in sets if x["id"].lower() == want_set.lower()), None)
    if not set_id:
        return None
    try:
        cards = set_record(set_id).get("cards") or []
    except (ValueError, cache.DownloadError):
        return None
    for c in cards:
        local = c.get("localId", "")
        if local == want_no or (local.isdigit() and want_no.isdigit() and int(local) == int(want_no)) \
                or local.lower() == want_no.lower():
            return f"{PREFIX}{set_id}-{local}"
    return None


# ---------------------------------------------------------------- scans
def limitless_url(card_id):
    set_id, local = split(card_id)
    code = LIMITLESS_SETS.get(set_id, set_id)
    number = str(int(local)) if local.isdigit() else local
    return f"{LIMITLESS}/{code}/{code}_{number}_R_JP.png"


def own_scan_path(card_id):
    """Where a scan of your own of the card goes (the editor's upload): used before Limitless's."""
    return cache.path("jp-scans", "own", f"{card_id}.png")


def raw_scan(card_id):
    """The card's scan as it came (RGBA uint8): your own if there is one, else Limitless's (cached)."""
    from . import jaofficial
    own = own_scan_path(card_id)
    if own.exists():
        return np.asarray(Image.open(own).convert("RGBA"))
    if jaofficial.is_local(set_of(card_id)):          # the official image (the set guide's, else the database's)
        with Image.open(jaofficial.scan_file(card_id)) as img:
            return np.asarray(img.convert("RGBA"))
    dest = cache.path("jp-scans", f"{card_id}.png")
    try:
        cache.fetch(limitless_url(card_id), dest, retries=2)
    except cache.DownloadError as e:
        raise cache.DownloadError(f"{tcgdex_id(card_id)}: no scan of the Japanese card ({e}); put one of your own "
                                  f"(PNG, the whole card) at {own}") from e
    return np.asarray(Image.open(dest).convert("RGBA"))


def _peak(profile, lo, hi):
    """Sub-pixel place of the edge in profile[lo:hi]: the centroid of the steps within EDGE_SPREAD of the strongest,
    over the window's median (a border's inner edge is a bevel 2-3 px wide: its strongest step alone jumps a pixel
    with the bevel's shading)."""
    seg = profile[lo:hi].astype(np.float64)
    i = int(np.argmax(seg))
    a, b = max(0, i - EDGE_SPREAD), min(len(seg), i + EDGE_SPREAD + 1)
    weight = np.clip(seg[a:b] - np.median(seg), 0, None)
    at = float((np.arange(a, b) * weight).sum() / weight.sum()) if weight.sum() > 0 else float(i)
    return lo + at + 0.5                         # profile[i] is the step from pixel i to i + 1


def border_edges(rgb, kind="regular"):
    """{"L", "R", "T", "B"}: the inner edges of the card's silver border (px, between pixels), each the strongest
    edge within EDGE_REACH of where it lies on a card of the scan's size, its strength averaged along the border
    (EDGE_ALONG / EDGE_ACROSS). B is None for an ex frame (EDGES)."""
    g = rgb[..., :3].astype(np.float32)
    h, w = g.shape[:2]
    kx, ky = w / W, h / H
    dx = np.abs(np.diff(g, axis=1)).sum(-1)
    dy = np.abs(np.diff(g, axis=0)).sum(-1)
    cols = dx[int(EDGE_ALONG[0] * ky):int(EDGE_ALONG[1] * ky)].mean(0)
    rows = dy[:, int(EDGE_ACROSS[0] * kx):int(EDGE_ACROSS[1] * kx)].mean(1)

    def find(profile, at):
        lo = int(round(at - EDGE_REACH - 0.5))
        return _peak(profile, max(0, lo), min(len(profile), lo + 2 * EDGE_REACH + 1))

    target = EDGES[kind]
    out = {"L": find(cols, target["L"] * kx), "R": find(cols, target["R"] * kx),
           "T": find(rows, target["T"] * ky), "B": None}
    if target["B"] is not None:
        out["B"] = find(rows, target["B"] * ky)
    return out


def registration(rgb, kind="regular"):
    """(sx, sy, ox, oy): the scan's border edges moved onto the English prints' (EDGES), x' = sx * x + ox in edge
    coordinates; an ex frame's height scale is its width's times ASPECT. On a Limitless scan an edge found off its
    usual place (LIMITLESS_EDGES) is taken there. A scaling outside SCALE_RANGE means the edges were not found: the
    scan is only resized."""
    e = border_edges(rgb, kind)
    if tuple(rgb.shape[1::-1]) in PRIORS:          # a Limitless scan, an official image: where its edges usually are
        usual = PRIORS[tuple(rgb.shape[1::-1])][kind]
        e = {k: (usual[k] if v is not None and abs(v - usual[k]) > EDGE_TRUST else v) for k, v in e.items()}
    t = EDGES[kind]
    sx = (t["R"] - t["L"]) / (e["R"] - e["L"])
    sy = (t["B"] - t["T"]) / (e["B"] - e["T"]) if e["B"] is not None else sx * ASPECT
    h, w = rgb.shape[:2]
    if not (SCALE_RANGE[0] <= sx * w / W <= SCALE_RANGE[1] and SCALE_RANGE[0] <= sy * h / H <= SCALE_RANGE[1]):
        warnings.warn(f"the scan's border was not found (scale {sx * w / W:.3f} x {sy * h / H:.3f}): "
                      "it is only resized onto the card")
        return W / w, H / h, 0.0, 0.0
    return sx, sy, t["L"] - e["L"] * sx, t["T"] - e["T"] * sy


def frame_kind(card_id):
    """"ex" for a Pokemon ex print (its frame's border sits otherwise, EDGES), else "regular"."""
    try:
        name = record(card_id).get("name") or ""
    except (ValueError, cache.DownloadError):
        return "regular"
    return "ex" if re.search(r"(ex|EX)$", name) else "regular"


def register(img, kind="regular"):
    """img (RGBA uint8, any size) moved onto the English layout: 733x1024 RGBA float32, the printed card's rounded
    corners (tcg.CORNER_REF's alpha)."""
    from . import tcg
    sx, sy, ox, oy = registration(img, kind)
    # edge coordinates (pixel i spans i..i+1) to pixel centres
    m = np.array([[sx, 0, ox + 0.5 * sx - 0.5], [0, sy, oy + 0.5 * sy - 0.5]], np.float32)
    rgb = cv2.warpAffine(img[..., :3].astype(np.float32), m, (W, H), flags=cv2.INTER_LANCZOS4,
                         borderMode=cv2.BORDER_REPLICATE)
    alpha = tcg.corner_alpha()
    return np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.float32)


def printed(card_id):
    """The Japanese print registered onto the English layout: float32 RGBA 733x1024 (cached)."""
    from .imaging import load_rgba, save_rgba
    own = own_scan_path(card_id)
    tag = f"-own{int(own.stat().st_mtime)}" if own.exists() else ""
    dest = cache.path("scans", f"{card_id}-v{SCAN_VERSION}{tag}.png")
    if dest.exists():
        return load_rgba(dest)
    out = register(raw_scan(card_id), frame_kind(card_id))
    save_rgba(out, dest)
    return out


# ---------------------------------------------------------------- English names (PokeAPI)
SUFFIXES = (("VSTAR", " VSTAR"), ("VMAX", " VMAX"), ("ex", " ex"), ("EX", "-EX"), ("GX", "-GX"), ("V", " V"))
REGIONS = (("ガラル", "Galarian"), ("アローラ", "Alolan"), ("ヒスイ", "Hisuian"), ("パルデア", "Paldean"))
# Trainer's Pokemon ("<Trainer>'s <Pokemon>"): the Trainers whose Pokemon Scarlet & Violet and Mega Evolution print
OWNERS = {"ロケット団": "Team Rocket", "ダイゴ": "Steven", "シロナ": "Cynthia", "マリィ": "Marnie", "N": "N",
          "Ｎ": "N", "ホップ": "Hop", "リーリエ": "Lillie", "ナンジャモ": "Iono", "エリカ": "Erika", "ヒビキ": "Ethan",
          "カスミ": "Misty", "タケシ": "Brock", "ペパー": "Arven", "アオキ": "Larry", "サトシ": "Ash", "レッド": "Red",
          "ブルー": "Blue", "グリーン": "Green", "アカギ": "Cyrus", "ゲーチス": "Ghetsis", "リラ": "Anabel"}
# words a Japanese name sets with its Pokemon's (forms the English name sets before it)
FORMS = {"みどりのめん": "Teal Mask", "いどのめん": "Wellspring Mask", "かまどのめん": "Hearthflame Mask",
         "いしずえのめん": "Cornerstone Mask", "アカツキ": "Bloodmoon", "れんげきの": "Rapid Strike",
         "いちげきの": "Single Strike", "れんげき": "Rapid Strike", "いちげき": "Single Strike",   # M7: no の "オリジン": "Origin Forme", "くろうま": "Shadow Rider", "しろうま": "Ice Rider",
         "ヒート": "Heat", "ウォッシュ": "Wash", "フロスト": "Frost", "スピン": "Fan", "カット": "Mow"}
MEGA = "メガ"
OWNED = "の"


@functools.lru_cache(maxsize=512)
def species(dex):
    return cache.fetch_json(f"{POKEAPI}/pokemon-species/{int(dex)}", cache.path("pokeapi", f"species-{int(dex)}.json"))


def species_names(dex):
    """{"en": name, "ja": [its Japanese names: katakana, and kanji / kana where PokeAPI has another]}."""
    sp = species(dex)
    names = {n["language"]["name"]: n["name"] for n in sp.get("names", [])}
    return {"en": names.get("en", ""), "ja": [v for k, v in names.items() if k in ("ja-Hrkt", "ja") and v]}


def _named_mega(name, dex_ids):
    """Whether name starts with the Japanese name of one of its Pokemon that itself starts with メガ."""
    for dex in dex_ids or ():
        try:
            names = species_names(dex)["ja"]
        except cache.DownloadError:
            return False
        if any(ja.startswith(MEGA) and name.startswith(ja) for ja in names):
            return True
    return False


def english_name(ja_name, dex_ids=()):
    """The English name of a Japanese Pokemon card name ("メガレックウザex" -> "Mega Rayquaza ex", "ロケット団の
    ミュウツーex" -> "Team Rocket's Mewtwo ex"), from PokeAPI's names of its Pokedex numbers; None when a part of it
    is not known (a Trainer's name not in OWNERS, a form not in FORMS)."""
    name = re.sub(r"\s+", "", ja_name or "")
    suffix = ""
    for ja, en in SUFFIXES:
        if name.endswith(ja) and len(name) > len(ja):
            name, suffix = name[:-len(ja)], en
            break
    owner = ""
    for ja, en in OWNERS.items():
        if name.startswith(ja + OWNED):
            name, owner = name[len(ja) + 1:], f"{en}’s "
            break
    # メガ is a Mega Evolution's mark, unless the Pokemon's own name starts with it (メガヤンマ Yanmega, M7-005;
    # メガニウム Meganium)
    mega = name.startswith(MEGA) and not _named_mega(name, dex_ids)
    if mega:
        name = name[len(MEGA):]
    region = ""
    for ja, en in REGIONS:
        if name.startswith(ja):
            name, region = name[len(ja):], en + " "
            break
    letter = ""
    m = re.fullmatch(r"(.+?)([XYZＸＹＺ])", name)        # Mega Charizard X, Mega Lucario Z (Aura Seeker's Mega Z ex)
    for dex in dex_ids or ():
        try:
            names = species_names(dex)
        except cache.DownloadError:
            return None
        for ja in names["ja"]:
            rest = name
            if m and m.group(1) == ja:
                rest, letter = ja, " " + m.group(2).translate(str.maketrans("ＸＹＺ", "XYZ"))
            if rest == ja:
                return f"{owner}{'Mega ' if mega else ''}{region}{names['en']}{letter}{suffix}"
            for form_ja, form_en in FORMS.items():
                if rest in (form_ja + ja, ja + form_ja):
                    return f"{owner}{'Mega ' if mega else ''}{region}{form_en} {names['en']}{suffix}"
    return None


# ---------------------------------------------------------------- the English card that says the same
def _damage(d):
    return str(d if d is not None else "").replace("x", "×").replace("X", "×").replace("−", "-").strip()


def _sides(sides):
    return tuple((s.get("type"), _damage(s.get("value"))) for s in sides or [])


def signature(rec):
    """What two prints of the same card share, whatever their language: category, HP, types, stage, its moves in order
    (an Ability as a move of no cost and no damage: TCGdex files some cost-free attacks under Abilities, Delta Reign's
    Azurill's Bouncy-Bounce Charge, me06-080), weakness, resistance and retreat."""
    moves = tuple([((), "")] * len(rec.get("abilities") or []) +
                  [(tuple(a.get("cost") or []), _damage(a.get("damage"))) for a in rec.get("attacks") or []])
    return (rec.get("category"), rec.get("hp"), tuple(rec.get("types") or []), rec.get("stage"), moves,
            _sides(rec.get("weaknesses")), _sides(rec.get("resistances")), int(rec.get("retreat") or 0))


def moves(rec):
    """The record's Abilities then attacks, as one list (signature's order)."""
    return [*(rec.get("abilities") or []), *(rec.get("attacks") or [])]


def _en_candidates(en_name, hp=None):
    """English TCGdex records of cards named en_name (with that HP: asked of TCGdex, Pikachu has hundreds of cards),
    newest set first."""
    from . import tcg
    if hp is None:
        briefs = tcg.search("name", en_name)
    else:
        name = en_name.replace("’", "'")
        url = f"{tcg.TCGDEX}/cards?name=eq:{quote(name)}&hp=eq:{int(hp)}"
        slug = re.sub(r"[^\w-]+", "_", f"{name}-{hp}")
        briefs = cache.fetch_json(url, cache.path("data", f"search-name-hp-{slug}.json")) or []
        briefs = [b for b in tcg._local_briefs() if b["name"] == name] + briefs   # sets TCGdex lacks yet
    out = []
    for b in briefs:
        try:
            rec = tcg.card(b["id"])
        except (ValueError, cache.DownloadError):
            continue
        if hp is None or rec.get("hp") == hp:
            out.append(rec)
    try:
        order = {s["id"]: i for i, s in enumerate(tcg._all_sets())}
    except cache.DownloadError:
        order = {}
    from . import livedata
    for i, s in enumerate(livedata.LOCAL_SETS):
        order.setdefault(s, len(order) + i)
    out.sort(key=lambda r: -order.get((r.get("set") or {}).get("id", ""), -1))
    return out


# Two English effects say the same: plainly (the same numbers and SAME_WORDS of their words shared, Jaccard), else as
# Claude judges them (cached). TPCi's wording against Claude's of the Japanese shares 0.72-0.89 on Brock's Scouting
# and Iris's Fighting Spirit but 0.42-0.48 on the Stadiums Postwick and N's Castle (sv09-152/154), which other cards of
# a name reach (0.26: Aura Seeker's Crasher Wake M7-076 against Forbidden Light's, sm6-104): words alone cannot tell.
# Without Claude: the same numbers and FALLBACK_WORDS.
SAME_WORDS, FALLBACK_WORDS = 0.6, 0.3
SAME = """You compare two Pokémon Trading Card Game card effects in English. A is a translation of a Japanese card; B is
an English card's printed text. Answer "yes" if they are the same card text (the same effect, worded otherwise), "no"
if they do anything different. Answer with one word."""


def _words(text):
    t = re.sub(r"\{(\w)\}", r" sym\1 ", (text or "").lower().replace("’", "'"))
    return re.findall(r"[a-z0-9']+", t)


def _overlap(wa, wb):
    sa, sb = set(wa), set(wb)
    return len(sa & sb) / max(1, len(sa | sb))


def says_the_same(a, b, ask=None):
    """Whether two English effects say the same (a: Claude's English of a Japanese card, b: an English print's). True
    when there is nothing to compare (no translation, no printed text)."""
    from . import wording
    if not a or not b:
        return True
    wa, wb = _words(a), _words(b)
    numbers = sorted(w for w in wa if w.isdigit()) == sorted(w for w in wb if w.isdigit())
    if numbers and _overlap(wa, wb) >= SAME_WORDS:
        return True
    path = cache.path("data", "same-" + hashlib.sha256(f"{a}\n{b}".encode()).hexdigest()[:16] + ".json")
    if path.exists():
        return bool(json.loads(path.read_text(encoding="utf-8")).get("same"))
    try:
        reply = (ask or wording.ask)(SAME, f"A: {a}\nB: {b}", max_tokens=5)
    except wording.SuggestionError:
        return numbers and _overlap(wa, wb) >= FALLBACK_WORDS
    same = (reply or "").strip().lower().startswith("yes")
    path.write_text(json.dumps({"same": same}), encoding="utf-8")
    return same


def counterparts(card_id):
    """English records that say what the card says (signature), the same regulation mark first, then the newest. A
    Trainer: the English Trainers of its name (Claude's English of it, translation()) and kind."""
    ja = record(card_id)
    if ja.get("category") == "Trainer":
        tr = _translated(card_id, warn=False)
        name = (tr.get("name") or "").strip()
        if not name:
            return []
        # of its name and kind, and saying what Claude's English of it says (Aura Seeker's Crasher Wake M7-076 is no
        # reprint of Forbidden Light's, sm6-104)
        same = [r for r in _en_candidates(name.replace("’", "'"))
                if r.get("category") == "Trainer" and r.get("trainerType") == ja.get("trainerType")
                and says_the_same(tr.get("effect"), r.get("effect"))]
        mark = ja.get("regulationMark")
        return sorted(same, key=lambda r: r.get("regulationMark") != mark)
    if ja.get("category") != "Pokemon":
        return []
    name = english_name(ja.get("name"), ja.get("dexId") or ())
    if not name:
        return []
    want = signature(ja)
    same = [r for r in _en_candidates(name.replace("’", "'"), ja.get("hp")) if signature(r) == want]
    mark = ja.get("regulationMark")
    return sorted(same, key=lambda r: r.get("regulationMark") != mark)


# Twins: the art compared at a quarter size, blurred, on the art window of a regular frame (meframe.ART) or the
# middle of a full art (under the name bar, above the attacks), as normalised cross-correlation. Same art: 0.9 and up
# (different colour grading, the frame's foil on the scans); different art of the same Pokemon: under 0.5.
TWIN_MATCH = 0.8
TWIN_BOX = {"regular": (59, 100, 674, 484), "full": (60, 120, 672, 540)}


def _art(img, box):
    x0, y0, x1, y1 = box
    g = cv2.cvtColor(np.clip(img[y0:y1, x0:x1, :3], 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.resize(cv2.GaussianBlur(g, (0, 0), 2.0), ((x1 - x0) // 4, (y1 - y0) // 4), interpolation=cv2.INTER_AREA)
    g -= g.mean()
    return g / max(float(np.linalg.norm(g)), 1e-6)


TRAINER_BOX = (58, 144, 675, 529)       # a Scarlet & Violet Trainer's art window (trainerframe.ART)


def art_match(a, b, boxes=None):
    """How alike two prints' art is (-1..1): the better of the art-window and the full-art comparison (boxes)."""
    return max(float((_art(a, box) * _art(b, box)).sum()) for box in (boxes or TWIN_BOX.values()))


def twin_of(card_id):
    """The English id of the print of this Japanese card with the same art (and card text), or None."""
    path = cache.path("data", f"{card_id}-twin-v{DATA_VERSION}.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")).get("twin")
    from . import tcg
    scan = printed(card_id)
    best, score = None, TWIN_MATCH
    boxes = (TRAINER_BOX,) if record(card_id).get("category") == "Trainer" else None
    for rec in counterparts(card_id):
        try:
            other = tcg.printed(rec["id"])
        except (ValueError, cache.DownloadError):
            continue
        s = art_match(scan, other, boxes)
        if s >= score:
            best, score = rec["id"], s
    path.write_text(json.dumps({"twin": best, "match": round(score, 3) if best else None}), encoding="utf-8")
    return best


# ---------------------------------------------------------------- flavour text
def _bare(text):
    return re.sub(r"[\s　]+", "", text or "")


def ja_flavor(card_id):
    """The card's Japanese flavour text: its own record's, else that of another print of the same Pokemon in its set
    (an Art Rare prints its regular card's Pokedex entry; TCGdex leaves some out)."""
    rec = record(card_id)
    if rec.get("description"):
        return rec["description"]
    if rec.get("category") != "Pokemon":
        return ""
    try:
        cards = set_record(set_of(card_id)).get("cards") or []
    except (ValueError, cache.DownloadError):
        return ""
    for c in cards:
        if c.get("name") == rec.get("name") and c.get("id") != rec.get("id"):
            try:
                other = record(PREFIX + c["id"])
            except (ValueError, cache.DownloadError):
                continue
            if other.get("description") and other.get("dexId") == rec.get("dexId"):
                return other["description"]
    return ""


def game_flavor(ja_text, dex_ids):
    """The English Pokedex entry of the game whose Japanese entry the card prints (PokeAPI), or ""."""
    want = _bare(ja_text)
    if not want:
        return ""
    for dex in dex_ids or ():
        try:
            entries = species(dex).get("flavor_text_entries") or []
        except cache.DownloadError:
            return ""
        versions = [e["version"]["name"] for e in entries
                    if e["language"]["name"] in ("ja", "ja-Hrkt") and _bare(e["flavor_text"]) == want]
        for v in versions:
            en = next((e["flavor_text"] for e in entries if e["language"]["name"] == "en"
                       and e["version"]["name"] == v), None)
            if en:
                return re.sub(r"\s+", " ", en.replace("­", "")).strip()
    return ""


# ---------------------------------------------------------------- Claude's translation (what nothing else gives)
TRANSLATE = """You translate Japanese Pokémon Trading Card Game cards into the exact English printed on English cards.
Give each Japanese string the wording TPCi prints: the official English name of a Pokémon, attack, Ability, Trainer
card or Energy when the card exists in English, otherwise a translation in the same register. Never add, drop or change
what the card does, its numbers or its timing.

House rules of printed text:
- Fixed terms in capitals: Active Pokémon, Benched Pokémon, Bench, Active Spot, Energy, Energy card, Basic Energy,
  Special Energy, Prize card, Knocked Out, Special Condition, Asleep/Burned/Confused/Paralyzed/Poisoned, Ability,
  Pokémon Tool, Supporter, Item, Stadium, Trainer card, Evolution card, Stage 1, Stage 2, Lost Zone, Weakness,
  Resistance, Retreat Cost, Pokémon Checkup. Lower-case: attack, damage counter, heads, tails, deck, hand, discard pile.
- Energy types are symbols in braces: {G} grass, {R} fire, {W} water, {L} lightning, {P} psychic, {F} fighting,
  {D} darkness, {M} metal, {N} dragon, {C} colorless ("a Basic {W} Energy card"). The Japanese marks a symbol [W]:
  keep every one as the symbol in braces, never a word ("自分の[W]ポケモン" -> "your {W} Pokémon").
- Templates: "Flip a coin. If heads, ..." / "If tails, this attack does nothing." / "Search your deck for ..., reveal
  it, and put it into your hand. Then, shuffle your deck." / "This attack does 30 more damage for each ..." / "This
  attack also does 20 damage to 1 of your opponent's Benched Pokémon. (Don't apply Weakness and Resistance for
  Benched Pokémon.)" / "Once during your turn, you may ..." / "during your next turn".
- The Japanese reminder text in brackets is English reminder text in parentheses: "(Don't apply Weakness and
  Resistance for Benched Pokémon.)".
- Numbers as digits. A Pokédex entry (flavor) is one or two plain sentences, no line breaks.
- Leave out nothing; an empty string stays empty.

You get the card as JSON. Answer with JSON only: the same keys, every Japanese string in English."""


def translation(card_id, ask=None):
    """Claude's English for the parts of the card nothing else gives (name, Pokemon it evolves from, Abilities,
    attacks, Trainer or Energy text, flavour), cached per card: {key: English}. ask: wording.ask (tests)."""
    from . import wording
    path = cache.path("data", f"{card_id}-translation-v{DATA_VERSION}.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rec = record(card_id)
    query = {"kind": rec.get("category"), "name": rec.get("name", "")}
    if rec.get("evolveFrom"):
        query["evolveFrom"] = rec["evolveFrom"]
    for key in ("abilities", "attacks"):
        if rec.get(key):
            query[key] = [{k: b.get(k) for k in ("name", "effect", "cost", "damage") if b.get(k) not in (None, "")}
                          for b in rec[key]]
    if rec.get("effect"):
        query["effect"] = rec["effect"]
    flavor = ja_flavor(card_id)
    if flavor:
        query["flavor"] = flavor
    if rec.get("trainerType"):
        query["trainerType"] = rec["trainerType"]
    known = english_name(rec.get("name"), rec.get("dexId") or ()) if rec.get("category") == "Pokemon" else None
    hint = f"\nThe card's English name is {known!r}." if known else ""
    if rec.get("_en"):                          # a set guide's fan translation (jaofficial.py): a hint, not the text
        hint += ("\nA fan site's unofficial English of this card, for reference only (the Japanese is what the card "
                 "says; word it as TPCi prints it, by the house rules): "
                 + json.dumps(rec["_en"], ensure_ascii=False))
    reply = (ask or wording.ask)(TRANSLATE, json.dumps(query, ensure_ascii=False) + hint, max_tokens=1500)
    m = re.search(r"\{.*\}", reply or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        raise wording.SuggestionError("the translation was not JSON")
    _keep_symbols(query, data)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


TYPE_WORDS = {"G": "Grass", "R": "Fire", "W": "Water", "L": "Lightning", "P": "Psychic", "F": "Fighting",
              "D": "Darkness", "M": "Metal", "N": "Dragon", "C": "Colorless", "Y": "Fairy"}


def _symbol_fix(ja, en):
    """en with each energy symbol the Japanese marks ([W]) that en wrote as a word ("Water Pokémon") as the symbol
    ("{W} Pokémon"), as the English prints set it."""
    if not isinstance(ja, str) or not isinstance(en, str):
        return en
    for letter in sorted(set(re.findall(r"\[([GRWLPFDMNCY])\]", ja))):
        if "{" + letter + "}" not in en:
            en = re.sub(rf"\b{TYPE_WORDS[letter]}(?:-type)?(?= (?:Pokémon|Energy))", "{" + letter + "}", en)
    return en


def _keep_symbols(query, data):
    """Claude's English (data) with the energy symbols of the Japanese (query) kept (_symbol_fix), in place."""
    for key in ("abilities", "attacks"):
        for ja, en in zip(query.get(key) or [], data.get(key) or []):
            if isinstance(ja, dict) and isinstance(en, dict) and en.get("effect"):
                en["effect"] = _symbol_fix(ja.get("effect"), en["effect"])
    if data.get("effect"):
        data["effect"] = _symbol_fix(query.get("effect"), data["effect"])


def _translated(card_id, warn=True):
    """translation() or {} (with a warning) when Claude cannot be had."""
    from . import wording
    try:
        return translation(card_id)
    except wording.SuggestionError as e:
        if warn:
            warnings.warn(f"{tcgdex_id(card_id)}: no English translation ({e}); the Japanese text is kept: type the "
                          "English in the editor")
        return {}


# ---------------------------------------------------------------- the rarity the print says
# The Japanese footer prints the rarity as letters after the card number ("080/076 AR"): bold capitals as tall as the
# digits, on their baseline, dark (with a white keyline over art). They are read in NUMBER_BOX: dark shapes with
# light round them (a panel, a keyline) the height of a digit (GLYPH_H) on the line's baseline, grouped into words
# where RARITY_GAP px of nothing parts them; the word after the number (the first word holding NUMBER_GLYPHS shapes
# or more: digits and slash) is the rarity. Each code's letters set in Gill Sans Bold at its size are matched with it
# (IoU).
NUMBER_BOX = (100, 962, 360, 1000)   # x0, y0, x1, y1 of the number and its rarity letters (registered scan)
GLYPH_H = (11, 21)                   # px: a digit's or capital's height there
INK_DARK, INK_LIFT, INK_AROUND = 100, 60, 3   # a glyph pixel's luminance under, one this much lighter within this
RARITY_GAP = 4                       # px of no glyph between the number and the letters (6 and more; digits: 0-2)
NUMBER_GLYPHS = 5
RARITY_MIN = 0.5                     # IoU under which nothing is read


def _footer_glyphs(scan, box):
    """[(x0, x1, y0, y1, mask)]: the glyph-sized dark shapes on the footer line's baseline in box, left to right."""
    x0, y0, x1, y1 = box
    rgb = np.clip(scan[y0:y1, x0:x1, :3], 0, 255).astype(np.uint8)
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
    around = cv2.dilate(lum.astype(np.uint8), np.ones((2 * INK_AROUND + 1,) * 2, np.uint8)).astype(np.int16)
    ink = (lum < INK_DARK) & (around - lum >= INK_LIFT)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    shapes = [i for i in range(1, n) if GLYPH_H[0] <= stats[i, cv2.CC_STAT_HEIGHT] <= GLYPH_H[1]
              and stats[i, cv2.CC_STAT_WIDTH] <= 2 * GLYPH_H[1] and stats[i, cv2.CC_STAT_AREA] >= 12]
    if not shapes:
        return []
    bottoms = np.array([stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in shapes])
    values, counts = np.unique(bottoms, return_counts=True)
    base = values[np.argmax([(np.abs(bottoms - v) <= 1).sum() for v in values])]
    out = []
    for i, b in zip(shapes, bottoms):
        if abs(b - base) <= 2:
            sx, sy, sw, sh = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                                                         cv2.CC_STAT_HEIGHT))
            out.append((sx, sx + sw, sy, sy + sh, labels == i))
    return sorted(out, key=lambda s: s[0])


def printed_rarity(card_id, scan=None):
    """The rarity code the Japanese print sets after its number ("AR", "R", "SAR", ...), or None."""
    from PIL import ImageDraw
    from . import typeset as ts
    scan = printed(card_id) if scan is None else scan
    words = []
    for g in _footer_glyphs(scan, NUMBER_BOX):
        if words and g[0] - words[-1][-1][1] <= RARITY_GAP:
            words[-1].append(g)
        else:
            words.append([g])
    number = next((i for i, w in enumerate(words) if len(w) >= NUMBER_GLYPHS), None)
    if number is None or number + 1 >= len(words):
        return None
    best = None
    f = ts.font(ts.BOLD, 40)
    for k in range(1, min(3, len(words[number + 1])) + 1):      # art may run on after the letters: the first k
        score = RARITY_MIN                                          # (the most letters that still read as a code)
        letters = words[number + 1][:k]
        x0, x1 = letters[0][0], max(g[1] for g in letters)
        y0, y1 = min(g[2] for g in letters), max(g[3] for g in letters)
        word = np.zeros((y1 - y0, x1 - x0), bool)
        for _, _, _, _, m in letters:
            word |= m[y0:y1, x0:x1]
        h, w = word.shape
        for code in RARITIES:
            if len(code) != k:
                continue
            img = Image.new("L", (int(f.getlength(code)) + 40, 400))
            ImageDraw.Draw(img).text((10, 10), code, font=f, fill=255)
            a = np.asarray(img) > 127
            ys, xs = np.nonzero(a)
            a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            if not 0.7 < (a.shape[1] / a.shape[0]) / (w / h) < 1.4:
                continue
            a = cv2.resize(a.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_AREA) > 127
            iou = (a & word).sum() / max(1, (a | word).sum())
            if iou > score:
                best, score = code, float(iou)
    return best


# ---------------------------------------------------------------- the English record
# Japanese rarity codes (printed after the number) -> the English rarity TCGdex writes
RARITIES = {"C": "Common", "U": "Uncommon", "R": "Rare", "RR": "Double rare", "RRR": "Double rare",
            "AR": "Illustration rare", "SAR": "Special illustration rare", "SR": "Ultra Rare", "UR": "Hyper rare",
            "MUR": "Mega Hyper Rare", "MA": "Mega Attack Rare", "ACE": "ACE SPEC Rare", "S": "Shiny rare",
            "SSR": "Shiny Ultra Rare", "CHR": "Character Rare", "CSR": "Character Super Rare", "K": "Rare",
            "PR": "None", "BWR": "Black White Rare"}


def set_info(set_id):
    """The Japanese set ("ja-M6") as tcg.set_info gives a set: its code as the footer prints it, its count."""
    s = set_record(set_id[len(PREFIX):] if set_id.startswith(PREFIX) else set_id)
    return {"id": PREFIX + s["id"], "name": f"{s['id']} (Japanese: {s.get('name', '')})",
            "cardCount": s.get("cardCount") or {}, "releaseDate": s.get("releaseDate") or "",
            "serie": s.get("serie") or {}, "abbreviation": {"official": s["id"].replace("-", "")},
            "legal": s.get("legal") or {}, "cards": [{**c, "id": PREFIX + c["id"]} for c in s.get("cards") or []]}


def _blocks(ja_blocks, en_blocks, tr_blocks):
    """The English Abilities or attacks: each Japanese one's numbers with the counterpart's words, else Claude's."""
    out = []
    for i, b in enumerate(ja_blocks or []):
        en = (en_blocks or [])[i] if i < len(en_blocks or []) else None
        tr = (tr_blocks or [])[i] if i < len(tr_blocks or []) and isinstance(tr_blocks[i], dict) else {}
        words = en or tr
        new = {k: v for k, v in b.items() if k not in ("name", "effect")}
        new["name"] = (words or {}).get("name") or b.get("name", "")
        effect = (words or {}).get("effect") or ("" if en else b.get("effect", ""))
        if effect:
            new["effect"] = effect
        out.append(new)
    return out


def _evolves_dex(ja):
    """Pokedex numbers the Pokemon the card evolves from may have: PokeAPI's, the species before the card's."""
    try:
        sp = species((ja.get("dexId") or [None])[0])
        pre = (sp.get("evolves_from_species") or {}).get("url", "")
    except (cache.DownloadError, TypeError, ValueError):
        return ()
    m = re.search(r"/pokemon-species/(\d+)/?$", pre)
    return (int(m.group(1)),) if m else ()


def card(card_id):
    """The card as TCGdex's English /cards/<id> would give it (cached): a twin's record as is (but its id); else
    the Japanese record's numbers with the counterpart's words, or Claude's where there is none. "japanese" says
    where each part came from."""
    from . import tcg
    path = cache.path("data", f"{card_id}-en-v{DATA_VERSION}.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ja = record(card_id)
    twin = twin_of(card_id) if ja.get("category") in ("Pokemon", "Trainer") else None
    if twin:
        out = dict(tcg.card(twin), id=card_id, japanese={"id": tcgdex_id(card_id), "name": ja.get("name", ""),
                                                          "twin": twin, "counterpart": twin, "translated": []})
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return out
    found = counterparts(card_id)
    en = found[0] if found else None
    translated = []
    tr = {} if en else _translated(card_id)
    name = english_name(ja.get("name"), ja.get("dexId") or ()) if ja.get("category") == "Pokemon" else None
    if not name and en and ja.get("category") != "Pokemon":
        name = en.get("name")                   # a Trainer's English name as its English print has it
    if not name:
        tr = tr or _translated(card_id)
        name = tr.get("name") or ja.get("name", "")
        translated.append("name")
    out = {k: v for k, v in ja.items() if k not in ("name", "description", "abilities", "attacks", "effect",
                                                   "evolveFrom", "set", "id", "variants_detailed", "pricing",
                                                   "updated", "image") and not k.startswith("_")}   # jaofficial's own
    s = set_info(set_of(card_id))
    out.update(id=card_id, name=name, source="ja", set={k: s[k] for k in ("id", "name", "cardCount")})
    if ja.get("evolveFrom"):
        evolves = (en or {}).get("evolveFrom")
        if not evolves:
            pre = _evolves_dex(ja)
            evolves = english_name(ja["evolveFrom"], pre) if pre else None
        if not evolves:
            tr = tr or _translated(card_id)
            evolves = tr.get("evolveFrom") or ja["evolveFrom"]
            translated.append("evolveFrom")
        out["evolveFrom"] = evolves
    # the counterpart's words move by move in card order (its moves may be filed otherwise: signature), the Japanese
    # record's Abilities and attacks kept as they are
    en_moves = moves(en or {})
    first = {"abilities": 0, "attacks": len(ja.get("abilities") or [])}
    for key in ("abilities", "attacks"):
        if ja.get(key):
            if not en:
                translated.append(key)
            words = en_moves[first[key]:first[key] + len(ja[key])] if en else None
            out[key] = _blocks(ja[key], words, tr.get(key))
    if ja.get("effect"):
        if en and en.get("effect"):
            out["effect"] = en["effect"]
        else:
            tr = tr or _translated(card_id)
            out["effect"] = tr.get("effect") or ja["effect"]
            translated.append("effect")
    flavor = (en or {}).get("description") or game_flavor(ja_flavor(card_id), ja.get("dexId") or ())
    if not flavor and ja_flavor(card_id):
        tr = tr or _translated(card_id)
        flavor = tr.get("flavor") or ""
        translated.append("flavor")
    if flavor:
        out["description"] = flavor
    for side in ("weaknesses", "resistances"):
        out[side] = [{"type": x.get("type"), "value": _damage(x.get("value"))} for x in ja.get(side) or []]
    out["rarity"] = RARITIES.get(printed_rarity(card_id) or "", ja.get("rarity") or "")
    out["japanese"] = {"id": tcgdex_id(card_id), "name": ja.get("name", ""), "twin": None,
                       "counterpart": en["id"] if en else None, "translated": translated}
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def summary(card_id):
    """For the editor: where a Japanese card's English came from ({id, name, set, counterpart, translated}), or None
    for an English card."""
    if not is_japanese(card_id):
        return None
    info = card(card_id).get("japanese") or {}
    try:
        set_name = set_record(set_of(card_id)).get("name", "")
    except (ValueError, cache.DownloadError):
        set_name = ""
    return {"id": tcgdex_id(card_id), "name": info.get("name", ""), "set": set_name,
            "counterpart": info.get("counterpart"), "translated": info.get("translated") or []}
