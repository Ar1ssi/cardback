"""Japanese sets TCGdex does not list yet (Aura Seeker, M7), read from the official Japanese card database and a set
guide that shows the official card images at full size.

- The official database (www.pokemon-card.com's card search) lists a set's cards by its product id (LOCAL_SETS
  "pg") and gives each card's Japanese text as printed: name, Stage, HP, type, Abilities, attacks (costs, damage,
  effects), special rule, weakness, resistance, retreat, Pokedex line and entry, illustrator, number and rarity.
- The set guide (Keef's Cards' blog post for the set: LOCAL_SETS "guide") shows every card revealed so far as the
  official 868x1212 image with the card's rounded corners (webp), and in a pop-up per card: the regulation mark, the
  Pokedex number (ex cards print none) and a fan translation of the card into English (a hint for the translation:
  japanese.translation). It lists secret rares the database does not have yet (113/078, Crasher Wake's SAR): those
  take the text of the card of the same Japanese name in the set (a Trainer's full art says what its regular print
  says) with the guide's number, rarity and illustrator.

The records come out in TCGdex's Japanese shape (japanese.record: energy in text as [W], weakness "x2"), so
japanese.py treats the set as any other. Scans: the guide's image, else the database's (the same image as a JPEG).
To add a set: one line on LOCAL_SETS (its product id is on the search page's product list, pg=...).
"""
import html
import json
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

from . import cache

OFFICIAL = "https://www.pokemon-card.com"
SEARCH = OFFICIAL + "/card-search/resultAPI.php?keyword=&regulation_sidebar_form=all&pg={pg}&page={page}"
DETAIL = OFFICIAL + "/card-search/details.php/card/{no}/regu/all"
VERSION = 1                 # bump when record() makes its records differently (the parsed records are cached)

# TCGdex set id -> the set. pg: the official database's product id; guide: the set guide page; mark: the regulation
# mark its cards print when the guide does not say; serie: TCGdex's Japanese series (japanese.ERAS).
LOCAL_SETS = {
    "M7": {"pg": 964, "name": "ハドウシーカー", "official": 78, "releaseDate": "2026-11-27", "mark": "J",
           "serie": {"id": "M", "name": "ポケモンカードゲーム MEGA"},
           "guide": "https://keefscards.com/blogs/news/pokemon-aura-seeker-m7-japanese-guide"},
}

# the database's type icons (class icon-<name>) -> TCGdex's types; [X] in text as TCGdex writes it
ICONS = {"grass": "Grass", "fire": "Fire", "water": "Water", "electric": "Lightning", "psychic": "Psychic",
         "fighting": "Fighting", "dark": "Darkness", "steel": "Metal", "dragon": "Dragon", "fairy": "Fairy",
         "none": "Colorless", "colorless": "Colorless"}
LETTERS = {"Grass": "G", "Fire": "R", "Water": "W", "Lightning": "L", "Psychic": "P", "Fighting": "F",
           "Darkness": "D", "Metal": "M", "Dragon": "N", "Fairy": "Y", "Colorless": "C"}
# the guide's type icons (<i class="e G">): TCGdex's letters
GUIDE_TYPES = {v: k for k, v in LETTERS.items()}
TRAINER_KINDS = {"グッズ": "Item", "サポート": "Supporter", "ポケモンのどうぐ": "Tool", "スタジアム": "Stadium"}
ENERGY_KINDS = {"基本エネルギー": "Normal", "特殊エネルギー": "Special"}
STAGES = {"たね": "Basic", "1進化": "Stage1", "2進化": "Stage2"}
# a Trainer's rule line under its effect (every card of its kind prints it): not part of the effect
KIND_RULES = ("サポートは、", "ポケモンのどうぐは、", "スタジアムは、", "グッズは、", "ACE SPEC")
SECTION = re.compile(r'<h2 class="mt20">(.*?)</h2>(.*?)(?=<h2 class="mt20">|<table|</div>)', re.S)


def is_local(set_id):
    return set_id in LOCAL_SETS


def _fresh(url, dest, days=1):
    """cache.fetch that fetches again once the saved copy is days old (new cards are revealed); the old copy stands
    in when the site cannot be reached."""
    old = None
    if dest.exists() and time.time() - dest.stat().st_mtime > days * 86400:
        old = dest.read_bytes()
        dest.unlink()
    try:
        cache.fetch(url, dest, retries=2)
    except cache.DownloadError:
        if old is None:
            raise
        dest.write_bytes(old)
    return dest.read_text(encoding="utf-8")


# ---------------------------------------------------------------- the official database
def listing(set_id):
    """[the database's card numbers] of the set's cards (refreshed daily)."""
    pg = LOCAL_SETS[set_id]["pg"]
    out, page, pages = [], 1, 1
    while page <= pages:
        text = _fresh(SEARCH.format(pg=pg, page=page), cache.path("ja-official", f"list-{pg}-{page}.json"))
        data = json.loads(text)
        pages = int(data.get("maxPage") or 1)
        for c in data.get("cardList") or []:
            if c.get("cardID") and c["cardID"] not in out:
                out.append(c["cardID"])
        page += 1
    return out


def detail_html(no):
    """The database's page of a card (cached: a printed card's text does not change)."""
    dest = cache.path("ja-official", f"card-{int(no)}.html")
    cache.fetch(DETAIL.format(no=int(no)), dest, retries=3)
    return dest.read_text(encoding="utf-8")


def _text(fragment):
    """Plain text of an HTML fragment: type icons as [X], tags out, entities in, spaces squeezed."""
    s = re.sub(r'<span class="icon-(\w+) icon"></span>', lambda m: f"[{LETTERS[ICONS.get(m[1], 'Colorless')]}]",
               fragment or "")
    s = re.sub(r"<br\s*/?>", "\n", s)
    s = html.unescape(re.sub(r"<[^>]+>", "", s)).replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", s).strip()


def _icons(fragment):
    return [ICONS.get(m, "Colorless") for m in re.findall(r'class="icon-(\w+) icon"', fragment or "")]


def _damage(s):
    """TCGdex's damage: a number, or the number and its sign ("120+", "30×", "50-")."""
    s = (s or "").translate(str.maketrans("＋－×ｘＸ", "+-×××")).replace(" ", "")
    return int(s) if s.isdigit() else s


def _side(td):
    """[{"type", "value"}] of a weakness or resistance cell ("--": none)."""
    kinds = _icons(td)
    value = _text(re.sub(r"<span[^>]*></span>", "", td)).translate(str.maketrans("－×", "-x"))
    if not kinds or value in ("", "--", "-", "—"):
        return []
    return [{"type": kinds[0], "value": value}]


def parse_detail(page):
    """A card of the database (its page's HTML) as a TCGdex Japanese record, without set or id: name, category,
    number ("localId", "official"), rarity code ("_rarity"), illustrator; a Pokemon's stage, HP, types, dexId,
    description, abilities, attacks, rule, weaknesses, resistances, retreat; a Trainer's or Energy's kind and
    effect; the image ("_image")."""
    rec = {}
    m = re.search(r'<h1 class="Heading1[^"]*">(.*?)</h1>', page, re.S)
    rec["name"] = _text(m[1]) if m else ""
    m = re.search(r'<img class="fit" src="([^"]+)"', page)
    rec["_image"] = OFFICIAL + m[1] if m else None
    m = re.search(r"&nbsp;(\w+)&nbsp;/&nbsp;(\w+)&nbsp;", page)
    if m:
        rec["localId"], rec["_official"] = m[1], m[2]
    m = re.search(r"rarity/ic_rare_([a-z]+?)(?:_c)?\.gif", page)
    rec["_rarity"] = m[1].upper() if m else None
    m = re.search(r'<div class="author">.*?<a [^>]*>(.*?)</a>', page, re.S)
    rec["illustrator"] = _text(m[1]) if m else ""
    hp = re.search(r'<span class="hp-num">(\d+)</span>', page)
    sections = [(_text(h), body) for h, body in SECTION.findall(page)]
    if hp:
        rec["category"] = "Pokemon"
        rec["hp"] = int(hp[1])
        m = re.search(r'<span class="hp-type">.*?</span>\s*((?:<span class="icon-\w+ icon"></span>\s*)+)', page, re.S)
        rec["types"] = _icons(m[1]) if m else []
        m = re.search(r'<span class="type">(.*?)</span>', page, re.S)
        rec["stage"] = STAGES.get(re.sub(r"\s+", "", _text(m[1])) if m else "", "Basic")
        m = re.search(r'<div class="card[^"]*">\s*<h4>No\.(\d+)\s*(.*?)</h4>(.*?)</div>', page, re.S)
        if m:
            rec["dexId"] = [int(m[1])]
            rec["_genus"] = _text(m[2])
            parts = m[3].split("<hr />")
            flavor = _text(parts[-1]) if len(parts) > 1 else ""
            if flavor:
                rec["description"] = flavor
        if rec["name"].endswith("ex"):
            rec["suffix"] = "EX"
        for title, body in sections:
            if title == "特性":
                rec["abilities"] = [{"type": "Ability", "name": _text(n), "effect": _text(e)}
                                    for n, e in re.findall(r"<h4>(.*?)</h4>\s*<p>(.*?)</p>", body, re.S)]
            elif title == "ワザ":
                rec["attacks"] = []
                for head, effect in re.findall(r"<h4>(.*?)</h4>\s*(?:<p>(.*?)</p>)?", body, re.S):
                    dmg = re.search(r'<span class="f_right[^"]*">(.*?)</span>', head, re.S)
                    name = re.sub(r'<span class="f_right[^"]*">.*?</span>', "", head, flags=re.S)
                    move = {"cost": _icons(name), "name": _text(re.sub(r'<span class="icon-\w+ icon"></span>', "",
                                                                         name))}
                    if _text(effect):
                        move["effect"] = _text(effect)
                    if dmg and _text(dmg[1]):
                        move["damage"] = _damage(_text(dmg[1]))
                    rec["attacks"].append(move)
            elif title == "特別なルール":
                rec["_rule"] = _text(body)
        cells = re.search(r"<tr>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*<td class=\"escape\">(.*?)</td>", page, re.S)
        if cells:
            rec["weaknesses"], rec["resistances"] = _side(cells[1]), _side(cells[2])
            rec["retreat"] = len(_icons(cells[3]))
        return rec
    for title, body in sections:
        if title in TRAINER_KINDS or title in ENERGY_KINDS:
            paragraphs = [_text(p) for p in re.findall(r"<p>(.*?)</p>", body, re.S)]
            rec["category"] = "Trainer" if title in TRAINER_KINDS else "Energy"
            if title in TRAINER_KINDS:
                rec["trainerType"] = TRAINER_KINDS[title]
            else:
                rec["energyType"] = ENERGY_KINDS[title]
            effect = [p for p in paragraphs if p and not p.startswith(KIND_RULES)]
            if effect:
                rec["effect"] = "\n".join(effect)
            break
    rec.setdefault("category", "Trainer")
    return rec


# ---------------------------------------------------------------- the set guide
def guide(set_id):
    """{localId: what the guide's pop-up says}: "image" (the card's image), "name" (English), "ja" (Japanese name),
    "rarity" (code), "illustrator", "dex", "mark" (regulation mark), "evolves" (English), "moves" ([{"name",
    "ja", "effect"}]), "rule"; {} when the set has no guide or it cannot be had."""
    url = LOCAL_SETS[set_id].get("guide")
    if not url:
        return {}
    try:
        page = _fresh(url, cache.path("ja-official", f"guide-{set_id}.html"))
    except cache.DownloadError as e:
        warnings.warn(f"{set_id}: the set guide cannot be had ({e}): the database's images are used")
        return {}
    out = {}
    starts = [(m.start(), m[1]) for m in re.finditer(r'<div id="[a-z0-9]+-(\w+)" popover class="kp">', page)]
    for i, (at, local) in enumerate(starts):
        block = page[at:starts[i + 1][0] if i + 1 < len(starts) else at + 20000]
        info = {}
        m = re.search(r'<img src="([^"?]+)', block)
        info["image"] = ("https:" + m[1]) if m and m[1].startswith("//") else (m[1] if m else None)
        m = re.search(r"<h3>(.*?)<span>", block, re.S)
        info["name"] = _text(m[1]) if m else ""
        m = re.search(r'<p class="kj">(.*?)</p>', block, re.S)
        info["ja"] = _text(m[1]) if m else ""
        m = re.search(r'<p class="ks">.*?</span><span>(.*?)</span>', block, re.S)
        stage = _text(m[1]) if m else ""
        info["evolves"] = stage.split(" from ", 1)[1].strip() if " from " in stage else ""
        info["moves"] = []
        for head, effect in re.findall(r"<h4>(.*?)</h4>\s*((?:<p>.*?</p>\s*)?)", block, re.S):
            head = re.sub(r"<i [^>]*></i>", "", head)
            ja = re.search(r"<small>(.*?)</small>", head, re.S)
            name = re.sub(r"<small>.*?</small>|<b>.*?</b>", "", head, flags=re.S)
            info["moves"].append({"name": re.sub(r"^ABILITY\s*", "", _text(name)), "ja": _text(ja[1]) if ja else "",
                                  "effect": _text(effect)})
        m = re.search(r'<p class="kr">(.*?)</p>', block, re.S)
        info["rule"] = _text(m[1]) if m else ""
        fields = {_text(dt): _text(dd) for dt, dd in re.findall(r"<dt>(.*?)</dt>\s*<dd>(.*?)</dd>", block, re.S)}
        code = re.search(r"\(([A-Z]+)\)\s*$", fields.get("Rarity", ""))
        info["rarity"] = code[1] if code else None
        info["illustrator"] = fields.get("Illustrator", "")
        dex = re.search(r"\d+", fields.get("Pokédex", ""))
        info["dex"] = int(dex[0]) if dex else None
        info["mark"] = fields.get("Regulation mark", "").strip() or None
        out[local] = info
    return out


# ---------------------------------------------------------------- the records
def _english_hint(info):
    """The guide's fan translation of a card, for the translation prompt (japanese.translation): {"name",
    "evolveFrom", "moves": [{"name", "effect"}]}."""
    if not info:
        return None
    moves = [{k: m[k] for k in ("name", "effect") if m.get(k)} for m in info.get("moves") or []]
    hint = {"name": info.get("name") or "", "moves": moves}
    if info.get("evolves"):
        hint["evolveFrom"] = info["evolves"]
    return hint


def _evolves_from(rec):
    """The Japanese name of the Pokemon a Stage card evolves from: PokeAPI's species before the card's."""
    from . import japanese
    if rec.get("stage") not in ("Stage1", "Stage2") or not rec.get("dexId"):
        return None
    try:
        pre = (japanese.species(rec["dexId"][0]).get("evolves_from_species") or {}).get("url", "")
        m = re.search(r"/pokemon-species/(\d+)/?$", pre)
        if not m:
            return None
        names = japanese.species_names(int(m[1]))["ja"]
    except (cache.DownloadError, KeyError, TypeError, ValueError):
        return None
    return names[0] if names else None


def _official_records(set_id):
    """{localId: parsed record} of every card the database lists for the set (pages fetched four at a time)."""
    numbers = listing(set_id)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(detail_html, numbers))
    out = {}
    for page in pages:
        rec = parse_detail(page)
        if rec.get("localId"):
            out[rec["localId"]] = rec
    return out


def records(set_id):
    """{localId: TCGdex Japanese record} of the set: the database's cards, and the guide's it does not list yet
    (cached per day: the guide and the database add cards as they are revealed)."""
    dest = cache.path("ja-official", f"records-{set_id}-v{VERSION}.json")
    if dest.exists() and time.time() - dest.stat().st_mtime < 86400:
        return json.loads(dest.read_text(encoding="utf-8"))
    info = LOCAL_SETS[set_id]
    official = _official_records(set_id)
    shown = guide(set_id)
    by_name = {}
    for local, rec in sorted(official.items()):
        by_name.setdefault(rec["name"], rec)
    out = {}
    for local in sorted(set(official) | set(shown), key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s)):
        g = shown.get(local) or {}
        rec = dict(official.get(local) or {})
        if not rec:                                  # revealed in the guide only: the same card's text in the set
            same = by_name.get(g.get("ja"))
            if not same:
                warnings.warn(f"{set_id}-{local} ({g.get('name')}): the database does not list it yet and the set "
                              "has no card of its name: left out")
                continue
            rec = {k: v for k, v in same.items() if k not in ("illustrator", "_rarity", "_image", "localId")}
            rec.update(localId=local, illustrator=g.get("illustrator") or "", _rarity=g.get("rarity"))
            rec["_from"] = same.get("localId")
        if not rec.get("dexId") and g.get("dex"):
            rec["dexId"] = [g["dex"]]
        if rec.get("category") == "Pokemon" and rec.get("stage") != "Basic":
            evolves = _evolves_from(rec)
            if evolves:
                rec["evolveFrom"] = evolves
        rec["regulationMark"] = g.get("mark") or info["mark"]
        rec["_scans"] = [u for u in (g.get("image"), rec.pop("_image", None)) if u]
        hint = _english_hint(g)
        if hint:
            rec["_en"] = hint
        out[local] = rec
    total = len(out)
    for local, rec in out.items():
        rec["id"] = f"{set_id}-{local}"
        rec["set"] = {"cardCount": {"official": info["official"], "total": total}, "id": set_id, "name": info["name"]}
        rec["rarity"] = _rarity_name(rec.get("_rarity"))
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def _rarity_name(code):
    from . import japanese
    return japanese.RARITIES.get(code or "", "")


def record(card_id):
    """The card's record (japanese.record's shape) by its Japanese id (ja-M7-057)."""
    from . import japanese
    set_id, local = japanese.split(card_id)
    recs = records(set_id)
    rec = recs.get(local) or next((r for k, r in recs.items() if k.isdigit() and local.isdigit()
                                   and int(k) == int(local)), None)
    if rec is None:
        raise ValueError(f"{set_id}-{local}: not in the official database nor the set guide yet")
    return rec


def set_record(set_id):
    """The set as TCGdex's /ja/sets/<id> gives one."""
    info = LOCAL_SETS[set_id]
    recs = records(set_id)
    return {"id": set_id, "name": info["name"], "releaseDate": info["releaseDate"], "serie": info["serie"],
            "cardCount": {"official": info["official"], "total": len(recs)}, "legal": {},
            "cards": [{"id": r["id"], "localId": r["localId"], "name": r["name"]} for r in recs.values()]}


def set_briefs():
    """The local sets as TCGdex's /ja/sets lists sets."""
    return [{"id": s, "name": info["name"], "cardCount": {"official": info["official"]}}
            for s, info in LOCAL_SETS.items()]


def scan_file(card_id):
    """The card's image file (cached): the guide's, else the database's."""
    rec = record(card_id)
    last = None
    for url in rec.get("_scans") or []:
        ext = url.rsplit(".", 1)[-1].lower()
        dest = cache.path("jp-scans", f"{card_id}.{ext if ext in ('webp', 'jpg', 'png') else 'img'}")
        try:
            return cache.fetch(url, dest, retries=2)
        except cache.DownloadError as e:
            last = e
    raise cache.DownloadError(f"{card_id}: no image of the card ({last or 'none listed'})")
