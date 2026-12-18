"""Custom sets for ptcg-sim: every card of the editor's list as one set the simulator plays.

The zip holds one folder, ready to drop into the simulator's client/src/assets/custom-sets/:

    <set id>/set.json            the set and its cards, in TCGdex's record shape (the simulator's proxy serves
                                 them as TCGdex records, so its deck builder, enrichment and rules engine read
                                 them like any published card)
    <set id>/<nnn>/high.webp     the rendered card, 733x1024
    <set id>/<nnn>/low.webp      the same at 245x342 (the simulator's grid tiles)
    <set id>/CHANGELOG.md        every card's changes from its printed card
    <set id>/foil.json           the TCG Live holofoil of the cards that wear it (the simulator's foil.json, one row
    <set id>/foil/<nnn>-<kind>.webp   per card) and its textures: made with each render, so the foil shows the edits

Set code: 2-5 capital letters or digits, as a decklist prints it ("4 Tyranitar HBW 1"); set id "custom" + the code
in lower case, card id "<set id>-<nnn>", numbered in list order. The set.json keeps, per card, the TCGdex card it
was made from with its edits and options (`custom`), so this editor opens the export again (import_set_data).

write_set_dir puts the same files straight into the simulator's custom-sets folder instead of a zip ("Send to
ptcg-sim"): the simulator watches that folder and reloads the set while it runs. A card whose source and options
match the copy already there keeps its record, images and holofoil, so a push after one edit renders that one card.
A card flagged for holofoil is kept only when its foil is the one its record names (custom.files.foil), so a foil
made outside a push (import-foil.py) is made again by the first push that meets it. It reports its progress and can
be cancelled until it starts writing (a cancel leaves the folder as it was).
existing_cards and dropped_cards tell what a push would take out of the set already there.

The simulator checks a set against its custom-set schema (shared/custom-sets/custom-set-schema.mjs), which lists the
Energy types it takes (ENERGY_TYPES): a card with a type it does not list (Fairy, before the simulator lists it) makes
it reject the whole set, and a set published so vanishes from the site. So write_set_dir refuses such cards, before
rendering, when the simulator's checkout says which types its schema takes (unsupported_types).
"""
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import time
import warnings
import zipfile
from pathlib import Path

from PIL import Image

from . import cache, edit, hybrid, tcg

FORMAT = "ptcg-sim.custom-set-data"
VERSION = 1
SET_CODE = re.compile(r"[A-Z0-9]{2,5}")
IMAGE_ROOT = "/src/assets/custom-sets"
LOW_SIZE = (245, 342)
FOIL_KINDS = ("front", "etch", "wp", "cf")
FOIL_FILE = re.compile(r"(?:[0-9]{3}|[1-9][0-9]{3})-[a-z]+\.webp")
NO_FOIL = "none"                  # custom.files.foil of a card whose render had no holofoil to make: kept as it is
STAGE_NAMES = {0: "Basic", 1: "Stage1", 2: "Stage2"}
V_LAYOUT = "v"                    # a Pokemon V kept a V (vedit.LAYOUT): its record's custom.layout
POKEMON_EX = re.compile(r"[\s-]EX$")       # a Pokemon-EX's name (Black & White, XY): "Mewtwo-EX", "Charizard EX"
RARITY = {"common": "Common", "uncommon": "Uncommon", "rare": "Rare"}
MAX_CARDS = 5000                  # the simulator's cap (custom-set-schema.mjs); numbers past 999 are four digits
SCHEMA = ("shared", "custom-sets", "custom-set-schema.mjs")      # the simulator's custom-set schema, in its checkout
SCHEMA_TYPES = re.compile(r"ENERGY_TYPES\s*=\s*Object\.freeze\(\[(.*?)\]\)", re.S)
# The schema takes hybrid attack costs ("Fire|Water", hybrid.py) when it exports this (the simulator's engine pays
# them, either type, from the same change).
SCHEMA_HYBRID = re.compile(r"\bHYBRID_COST_SEPARATOR\b")


class Cancelled(Exception):
    """The caller asked a build to stop (its `cancelled` callback said so): nothing was written."""


def set_id_for(code):
    if not isinstance(code, str) or not SET_CODE.fullmatch(code):
        raise ValueError("set code: 2 to 5 capital letters or digits, like HBW")
    return "custom" + code.lower()


def is_ex(card, layout):
    """An ex card: the Pokemon V or GX -> ex restyle, an XY Mega Evolution Pokemon-EX restyled as Mega ex (xymega), a
    Scarlet & Violet / Mega Evolution ex edited in place, or an Illustration Rare made ex (irex.py)."""
    return layout in ("ex", "xymega") or (layout == "modern" and (card.get("family") == "ex"
                                                                    or bool(card.get("make_ex"))))


EX_AGAIN = "ex"      # write_set_dir's force: render the ex cards again
V_AGAIN = "v"       # ... the Pokemon V kept a V (custom.layout V_LAYOUT) again


def is_ex_record(rec):
    """Whether a set's card record is an ex (card_name puts " ex" at the end of the name of every one)."""
    return str(rec.get("name", "")).endswith(" ex")


def card_name(card, layout="me"):
    """The card's name as the set names it: an ex's with " ex" after it, a V kept a V (vedit.py) with " V"."""
    name = f"{card.get('prefix', '')} {card['name']}".strip()
    if edit.is_v_print(card):
        return f"{name} V"
    return f"{name} ex" if is_ex(card, layout) else name


def straight(text):
    """TCGdex writes a straight apostrophe (the card prints a curly one, which edit.printed makes); the simulator's
    parsers read TCGdex text, so the export writes TCGdex's."""
    return (text or "").replace("’", "'")


def _attack(a):
    damage = a.get("damage") or ""
    return {"cost": list(a.get("cost") or []), "name": straight(a.get("name", "")), "effect": straight(a.get("effect")),
            "damage": int(damage) if isinstance(damage, str) and damage.isdigit() else damage}


def _ability(a):
    return {"type": "Ability", "name": straight(a.get("name", "")), "effect": straight(a.get("effect", ""))}


def _side(v):
    return [{"type": v["type"], "value": v.get("value") or "×2"}] if v else []


def mega_stage(card):
    """A Mega's (or Tera's) TCGdex stage is the slot it evolves into (me01-003 Mega Venusaur ex: Stage2, evolveFrom
    Ivysaur): one above the pre-evolution's own stage; Stage1 when that cannot be found."""
    pre = (card.get("evolves_from") or "").strip()
    if POKEMON_EX.search(pre):          # a Pokemon-EX (an XY Mega's: "Charizard-EX") is a Basic; TCGdex spells them
        return "Stage1"                 # "Charizard EX" and "Mewtwo-EX" alike
    try:
        hits = tcg.search("name", pre) if pre else []
    except Exception as e:                       # noqa: BLE001 - a lookup failure is a note, not a lost export
        warnings.warn(f"{card_name(card)}: could not look up {pre!r} on TCGdex ({e}); stage set to Stage1")
        return "Stage1"
    stages = set()
    for hit in hits[:5]:
        try:
            stages.add(tcg.card(hit["id"]).get("stage"))
        except Exception:                        # noqa: BLE001
            continue
    if "Stage1" in stages or "Stage2" in stages:
        return "Stage2"
    if "Basic" in stages:
        return "Stage1"
    warnings.warn(f"{card_name(card)}: no TCGdex Pokémon named {pre!r}; stage set to Stage1")
    return "Stage1"


def tcgdex_record(card, layout, set_id, local_id, source):
    """One card of the editor (edit.apply's result) as a TCGdex card record for the simulator.
    source: {id, edits, style, attacks, foil} - what made it, kept under "custom" for re-import."""
    if edit.is_v_print(card):
        layout = V_LAYOUT                        # a V its edits keep a V (vedit.py), read as the ex restyle's
    rec = {"id": f"{set_id}-{local_id}", "localId": local_id, "name": straight(card_name(card, layout)),
           "image": f"{IMAGE_ROOT}/{set_id}/{local_id}", "illustrator": card.get("illustrator") or "",
           "regulationMark": card.get("reg_mark") or "", "legal": {"standard": False, "expanded": False},
           "custom": {"source": source["id"], "layout": layout, "edits": card_options(source)["edits"],
                      "style": source.get("style", "hybrid"), "attacks": bool(source.get("attacks", True)),
                      "foil": bool(source.get("foil"))}}
    if edit.is_energy(card):
        rec.update(category="Energy", energyType="Special" if card["energy"] == "special" else "Normal",
                   rarity=card.get("rarity_name") or RARITY.get(card.get("rarity"), "Common"))
        if card["energy"] == "special":
            rec["effect"] = "\n\n".join(straight(p) for p in card.get("effect", "").split("\n") if p.strip())
        return rec
    if edit.is_trainer(card):
        from . import zgx
        card = zgx.worded(card)          # a Z-Crystal's GX attack named "... GX" (damage-parser.mjs isGxAttack)
        rec.update(category="Trainer", trainerType=card["kind"],
                   effect="\n\n".join(straight(p) for p in card.get("effect", "").split("\n") if p.strip()),
                   rarity="ACE SPEC Rare" if card.get("ace") or card.get("ace_convert")
                   else RARITY.get(card.get("rarity"), "Uncommon"))
        if card.get("hp"):
            rec["hp"] = int(card["hp"])
        if card.get("attacks"):
            rec["attacks"] = [_attack(a) for a in card["attacks"]]
        if card.get("abilities"):
            rec["abilities"] = [_ability(a) for a in card["abilities"]]
        return rec
    stage = card.get("stage", 0)
    rec.update(category="Pokemon", hp=int(card["hp"]), types=[t for t in (card["type"], card.get("type2")) if t],
               stage=STAGE_NAMES.get(stage) or mega_stage(card),
               attacks=[_attack(a) for a in card.get("attacks") or []],
               abilities=[_ability(a) for a in card.get("abilities") or []],
               weaknesses=_side(card.get("weakness")), resistances=_side(card.get("resistance")),
               retreat=int(card.get("retreat") or 0),
               rarity="Double rare" if is_ex(card, layout) else RARITY.get(card.get("rarity"), "Rare"))
    if stage:
        rec["evolveFrom"] = straight(card.get("evolves_from"))
    if layout == "vmax":
        # a VMAX kept as printed (vmaxedit.py): it says VMAX and plays as one (the simulator reads a name ending VMAX:
        # a Pokemon V, three Prize cards). Its stage is the Stage 1 slot over the V it evolves from (the custom-set
        # schema has no VMAX stage; the simulator matches "X VMAX" to "X V" by name).
        rec.update(name=straight(f"{card_name(card, 'me')} VMAX"), suffix="VMAX",
                   rarity=card.get("rarity_name") or "Holo Rare VMAX")
    elif layout == "vstar":
        # a VSTAR kept as printed (vstaredit.py): it says VSTAR and plays as one (card-classify.mjs isVstarCard reads a
        # name ending VSTAR: a Pokemon V, two Prize cards; its VSTAR Power by the reminder its text ends with). Its stage
        # is the Stage 1 slot over the V it evolves from, as a VMAX's.
        rec.update(name=straight(f"{card_name(card, 'me')} VSTAR"), suffix="VSTAR",
                   rarity=card.get("rarity_name") or "Holo Rare VSTAR")
    elif layout == V_LAYOUT:
        # a V kept as printed (vedit.py): it says V (card_name) and plays as one (card-classify.mjs isVCard reads a
        # name ending V: a Pokemon V, two Prize cards), a Basic as printed
        rec.update(suffix="V", rarity=card.get("rarity_name") or "Holo Rare V")
    elif layout == "gx":
        # a GX kept as printed (gxprint.py): it says GX and plays as one, its GX attack among its attacks
        rec.update(name=straight(f"{card_name(card, 'me')} GX"), rarity="Ultra Rare",
                   suffix="TAG TEAM-GX" if card.get("tag_team") else "GX")
    elif layout == "ex" and source.get("style") == "border":
        # a GX kept as printed (only its border made Mega Evolution's): it still says GX and plays as one, its GX
        # attack too (the restyles leave it off: compose.read_card)
        rec.update(name=straight(f"{card_name(card, 'me')} GX"), rarity="Ultra Rare",
                   suffix="TAG TEAM-GX" if card.get("tag_team") else "GX",
                   attacks=rec["attacks"] + [_attack(a) for a in card.get("gx_attacks") or []])
    elif is_ex(card, layout):
        rec["suffix"] = "ex"
        if card.get("tera"):
            # a Tera ex keeps its rule (no damage on the Bench): TCGdex has no field for it, so the simulator reads it
            # from subtypes, which stand in for the ones it makes of the suffix (rules-state.mjs, subtypesFromSuffix)
            rec["subtypes"] = ["ex", "Tera"]
        elif card.get("tag_team"):
            # a TAG TEAM GX made ex: three Prize cards, as its rule box says (card-classify.mjs prizesForKO reads the
            # TAG TEAM subtype); its GX attack stays one by its name (damage-parser.mjs isGxAttack)
            rec["subtypes"] = ["ex", "TAG TEAM"]
    if card.get("flavor"):
        rec["description"] = straight(card["flavor"])
    return rec


TRAINER_ORDER = ("Item", "Supporter", "Stadium", "Tool")
POKEMON_STAGES = ("Basic", "Stage1", "Stage2")
# Cards listed in an evolution line their record does not name (a V restyled as ex, or kept a V, is a Basic with no
# evolveFrom): name (lowercase) -> (the line's first card, lowercase; the stage it sorts at, 0-2)
LINE_MEMBERS = {"gallade ex": ("ralts", 2), "gallade v": ("ralts", 2)}


def is_ace_record(rec):
    """Whether a record is an ACE SPEC card: its TCGdex rarity says so."""
    return "ace spec" in str(rec.get("rarity") or "").lower()


def display_order(records, is_ace=None):
    """The records in the order the simulator lists a set: Pokemon (by the card's own type A-Z, then evolution line A-Z by its first card, each line
    Basic, Stage 1, Stage 2), then Trainers (Item, Supporter, Stadium, Tool, each A-Z; the ACE SPEC Trainers after them, A-Z), then
    Energy (basic first, then special, each in card-number order; an ACE SPEC Energy stays among it). Only the order of the list: ids and numbers stay. is_ace(source card id) -> bool
    says whether a Trainer whose record does not call itself ACE SPEC is one (records made before it did)."""
    def ace(rec):
        source = _source_of(rec)
        return is_ace_record(rec) or bool(is_ace and source and is_ace(source))

    def stage_of(rec):
        member = LINE_MEMBERS.get(str(rec.get("name") or "").casefold())
        if member:
            return member[1]
        stage = rec.get("stage")
        return POKEMON_STAGES.index(stage) if stage in POKEMON_STAGES else len(POKEMON_STAGES)

    pokemon = [r for r in records if r.get("category") == "Pokemon"]
    # Within a type an evolution line sits together: a Pokemon's line is named by the first card it evolves from.
    # Cards that share a name but not a type (a Fairy Ralts beside a Psychic one) are told apart by that type, so each keeps its own line: a card evolves from the card of its own type when
    # there is one, else from the lowest-numbered card of that name.
    def first_type(rec):
        types = rec.get("types") or []
        return str(types[0]).casefold() if types else ""

    def plain(rec):
        return str(rec.get("name") or "").casefold()

    types_of_name = {}
    for r in pokemon:
        types_of_name.setdefault(plain(r), set()).add(first_type(r))

    def qname(rec):
        return f"{plain(rec)}|{first_type(rec)}" if len(types_of_name[plain(rec)]) > 1 else plain(rec)

    by_plain = {}
    for r in sorted(pokemon, key=number_of):
        by_plain.setdefault(plain(r), []).append(r)

    parent = {}
    for r in pokemon:
        if r.get("evolveFrom"):
            from_name = str(r["evolveFrom"]).casefold()
            options = by_plain.get(from_name)
            if options:
                chosen = next((o for o in options if first_type(o) == first_type(r)), options[0])
                parent[qname(r)] = qname(chosen)
            else:
                parent[qname(r)] = from_name

    def line_of(rec):
        member = LINE_MEMBERS.get(plain(rec))
        if member:
            roots = by_plain.get(member[0])
            return line_of(roots[0]) if roots else member[0]
        name, seen = qname(rec), set()
        while name in parent and name not in seen:
            seen.add(name)
            name = parent[name]
        return name

    def key(rec):
        number = number_of(rec)
        name = str(rec.get("name") or "").casefold()
        category = rec.get("category")
        if category == "Pokemon":
            line = line_of(rec)
            types = rec.get("types") or []                  # each card sits in the section of its own type
            return (0, (0, str(types[0]).casefold()) if types else (1, ""), line, stage_of(rec), name, number)
        if category == "Trainer":
            if ace(rec):
                return (1, 1, 0, name, number)
            kind = rec.get("trainerType")
            return (1, 0, TRAINER_ORDER.index(kind) if kind in TRAINER_ORDER else len(TRAINER_ORDER), name, number)
        if category == "Energy":                      # the basic Energy first, the special ones after, each by number
            return (2, 1 if rec.get("energyType") == "Special" else 0, 0, "", number)
        return (3, 0, 0, "", number)
    return sorted(records, key=key)


def order_key(rec):
    """What a set's own order names a card by: the card it was made from (stays when the card takes another number),
    else its id in the set."""
    return _source_of(rec) or str(rec.get("id") or "")


def arranged(records, order=None, is_ace=None):
    """The records in the set's own order when it has one (order: [order_key], as arranged by hand), else in display
    order. A card the order does not name (added since it was arranged) goes where display order puts it: right after
    the card display order lists before it, the first of the set when none is. Names of cards no longer in the set
    are passed over."""
    standard = display_order(records, is_ace)
    if not order:
        return standard
    queues = {}
    for rec in standard:
        queues.setdefault(order_key(rec), []).append(rec)
    out, placed = [], set()
    for key in order:
        for rec in queues.pop(key, []) if isinstance(key, str) else []:
            out.append(rec)
            placed.add(id(rec))
    previous = None
    for rec in standard:
        if id(rec) not in placed:
            at = 0 if previous is None else next(i for i, r in enumerate(out) if r is previous) + 1
            out.insert(at, rec)
            placed.add(id(rec))
        previous = rec
    return out


def set_record(set_id, code, title, cards, today=None):
    date = (today or datetime.date.today()).isoformat()
    return {"format": FORMAT, "version": VERSION, "id": set_id, "code": code, "name": title or code,
            "releaseDate": date, "cards": cards}


def _webp(png_bytes, size=None):
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    if size:
        img = img.resize(size, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "WEBP", quality=90, method=4)
    return buf.getvalue()


def card_options(item):
    """What a card's render and record depend on besides its source card: compared to reuse an earlier export. A 30th
    Celebration card's edits name its logo (edit.logo_default): one exported before they could is made again; an XY
    Mega's name its stage (mega_default); a card made from a Lost Zone print's name its ribbons (edit.lost_zone_default:
    one exported before they could be set was made without them, and is made again)."""
    edits = mega_default(item.get("id"), edit.logo_default(item.get("id"), item.get("edits") or {}))
    edits = edit.lost_zone_default(item.get("id"), edits)
    if edits.get("keep_v") is True and edits.get("stage") not in (None, 0, 1, 2):
        # a V kept a V is a Basic, Stage 1 or 2 (vstage.py): the ex restyle's Mega or Tera stays in the project, not in
        # the set (the simulator plays custom.edits.stage 3 / 4 as its homebrew Mega / Tera, whatever the record says)
        edits = {k: v for k, v in edits.items() if k != "stage"}
    return {"edits": edits, "style": item.get("style", "hybrid"),
            "attacks": bool(item.get("attacks", True)), "foil": bool(item.get("foil"))}


XY_MEGA_ID = re.compile(r"(?:xy[a-z0-9.]*|g1)-")   # the sets XY Mega Evolution Pokemon-EX are in (xymega.py)


def mega_default(card_id, edits):
    """edits naming an XY Mega's stage when they do not. Restyled as Mega ex (xymega.py) it is at the custom MEGA stage
    (stage.MEGA), which the simulator reads from the record's edits only (custom.edits.stage 3: its homebrew Mega, the
    turn ending, two Prize cards), so an XY Mega exported unedited plays as it prints too."""
    if "stage" in edits or not isinstance(card_id, str) or not XY_MEGA_ID.match(card_id):
        return edits
    from . import stage, xymega
    try:
        if not xymega.is_xy_mega(tcg.card(card_id)):
            return edits
    except Exception:                            # noqa: BLE001 - a record that will not load: its edits as they are
        return edits
    return {**edits, "stage": stage.MEGA}


def _comparable(opts):
    """opts with what reads the same taken out: an empty second type ("type2": "", which the editor saves for every
    card since dual types came in) is no second type, as in records pushed before (a printed card has none); a
    Trainer's medallion kept ("medallion": true) is the print's, as in records pushed before it could come off; no Lost
    Zone ribbons ("lost_zone": false, which the editor saves for every card that can take them) is how every card was
    made before they could be set (a Lost Zone print's card_options names them); a Pokemon V restyled as ex
    ("keep_v": false, which the editor saves for every V) is how every V was made before it could be kept a V."""
    edits = opts.get("edits") or {}
    if "type2" in edits and not edits["type2"]:
        edits = {k: v for k, v in edits.items() if k != "type2"}
    if edits.get("medallion") is True:
        edits = {k: v for k, v in edits.items() if k != "medallion"}
    if edits.get("lost_zone") is False:
        edits = {k: v for k, v in edits.items() if k != "lost_zone"}
    if edits.get("keep_v") is False:
        edits = {k: v for k, v in edits.items() if k != "keep_v"}
    return {**opts, "edits": edits}


def same_options(old, item):
    """Whether a record's options (old: {edits, style, attacks, foil} as its custom keeps them) are the ones
    card_options(item) gives: the card would be made the same."""
    a, b = _comparable(old), _comparable(card_options(item))
    if a == b:
        return True
    return {**a, "edits": None} == {**b, "edits": None} and _same_gx(item.get("id"), a["edits"], b["edits"])


def _same_gx(card_id, old, new):
    """Whether a Pokemon-GX kept as printed reads the same with either edits: since its attacks and stats can be edited
    the editor saves every field of one (edit.GX_EDITS), its type alone before, so a record pushed then differs from a
    card opened since in shape only. Both are applied to the print and the cards compared. A record whose edits name
    more than the type without GX_EDITS was pushed when GX cards were restyled as ex: its image is not the print's."""
    old, new = old or {}, new or {}
    if edit.GX_EDITS not in old and edit.GX_EDITS not in new:
        return False
    if any(edit.GX_EDITS not in e and set(e) - {"type"} for e in (old, new)):
        return False
    from . import cache, gxprint
    try:
        card = gxprint.read_card(card_id)
        return edit.editable(edit.apply(card, old)) == edit.editable(edit.apply(card, new))
    except (SystemExit, ValueError, KeyError, cache.DownloadError):
        return False


def build_set(items, title, code, *, read, render, apply, changelog, today=None, reuse=None, progress=None,
              cancelled=None, is_ace=None, numbers=None, order=None):
    """-> (set id, {path in the set folder: bytes}, {"rendered": n, "reused": n}): set.json, the cards' WebPs and
    CHANGELOG.md. items: [{id, edits?, style?, attacks?, foil?}] in set order (the first is card 001).
    read / render / apply / changelog: gui.read, gui.render, edit.apply, gui.changelog (passed in: no import cycle).
    reuse(item) -> (record, high webp, low webp, foil) | None: a card exported before with the same options, kept
    instead of rendered and numbered like the others (foil: foil_from_holo's shape, None without holofoil).
    numbers: one card number ("001") per item (stable_numbers), or None to number the cards 001, 002, ... in list
    order, as a download does.
    A card flagged for holofoil also gets its foil textures under foil/ and a row in foil.json.
    progress("rendering", cards done, cards in all, id of the card being made) is called before each card and once
    at the end; cancelled() -> True before a card stops the build (Cancelled).
    set.json lists the cards in display order (display_order; is_ace: its callback), or in the set's own order
    (order: [order_key], arranged))."""
    set_id = set_id_for(code)
    if not isinstance(items, list) or not items:
        raise ValueError("items: a non-empty list")
    if len(items) > MAX_CARDS:
        raise ValueError(f"items: at most {MAX_CARDS} cards in a set")
    if numbers is not None and (len(numbers) != len(items) or len(set(numbers)) != len(numbers)):
        raise ValueError("numbers: one distinct number per item")
    records, files, counts, foil_rows = [], {}, {"rendered": 0, "reused": 0}, {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i, item in enumerate(items):
            if cancelled and cancelled():
                raise Cancelled
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                raise ValueError("items: expected objects with an id")
            if progress:
                progress("rendering", i, len(items), item["id"])
            local_id = numbers[i] if numbers else f"{i + 1:03d}"
            kept = reuse(item) if reuse else None
            if kept:
                record, high, low, foil = kept
                records.append({**record, "id": f"{set_id}-{local_id}", "localId": local_id,
                                "image": f"{IMAGE_ROOT}/{set_id}/{local_id}"})
                counts["reused"] += 1
            else:
                layout, original = read(item["id"])
                card = apply(original, item["edits"]) if item.get("edits") else original
                records.append(tcgdex_record(card, layout, set_id, local_id, item))
                made = render(item["id"], item.get("edits"), item.get("style", "hybrid"), item.get("attacks", True),
                              bool(item.get("foil")))
                high, low = _webp(made[0]), _webp(made[0], LOW_SIZE)
                digests, foil = {"high": _digest(high), "low": _digest(low)}, None
                if item.get("foil"):
                    foil = foil_from_holo(made[3] if len(made) > 3 else None)
                    digests["foil"] = foil_digest(foil) if foil else NO_FOIL
                    if not foil:
                        warnings.warn(f"{records[-1]['name']}: no holofoil could be made; the card is set without it")
                records[-1]["custom"]["files"] = digests
                counts["rendered"] += 1
            files[f"{local_id}/high.webp"], files[f"{local_id}/low.webp"] = high, low
            if foil:
                foil_rows[local_id] = foil_row(foil, local_id)
                for kind, data in foil["textures"].items():
                    files[f"foil/{local_id}-{kind}.webp"] = data
    if progress:
        progress("rendering", len(items), len(items), "")
    notes = sorted({str(w.message) for w in caught if "torch.jit" not in str(w.message)})
    record = set_record(set_id, code, title, arranged(records, order, is_ace), today)
    files["CHANGELOG.md"] = (changelog(items, title) + (
        "\n\n## Export notes\n" + "".join(f"- {n}\n" for n in notes) if notes else "")).encode()
    if foil_rows:
        files["foil.json"] = (json.dumps({"v": 1, "cards": foil_rows}, indent=1) + "\n").encode()
    files["set.json"] = json.dumps(record, indent=1, ensure_ascii=False).encode()
    return set_id, files, counts


def export_zip(items, title, code, *, read, render, apply, changelog, today=None, is_ace=None):
    """-> zip bytes: build_set's files under one <set id>/ folder."""
    set_id, files, _ = build_set(items, title, code, read=read, render=render, apply=apply, changelog=changelog,
                                 today=today, is_ace=is_ace)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(f"{set_id}/{name}", data, zipfile.ZIP_STORED if name.endswith(".webp") else zipfile.ZIP_DEFLATED)
    return buf.getvalue()


CARD_DIR = re.compile(r"[0-9]{3}|[1-9][0-9]{3}")      # "001"…"999", then "1000"…


def _digest(data):
    return hashlib.sha1(data).hexdigest()[:16]


class Kept:
    """A file of the set already in the folder that a push keeps as it is: where it is and its digest, its bytes read
    only when something needs them (a card that takes another number). A push of one edited card into a set of a
    thousand keeps five thousand files: they are neither read nor compared."""
    __slots__ = ("path", "key", "digest")

    def __init__(self, path, key, digest):
        self.path, self.key, self.digest = path, key, digest

    def read(self):
        return self.path.read_bytes()


_digests = {}                     # file path -> (cache.file_key, digest): files hashed once, until they change


def _kept_file(path):
    """Kept for the file at path, or None when it cannot be read. Its digest is worked out once and kept while the
    file's time and size stay (cache.settled: not for a file written a moment ago)."""
    path = Path(path)
    key = cache.file_key(path)
    if key is None:
        return None
    held = _digests.get(key[0])
    if held is None or held[0] != key:
        try:
            held = (key, _digest(path.read_bytes()))
        except OSError:
            return None
        if cache.settled(key) and cache.file_key(path) == key:
            if len(_digests) > 200_000:
                _digests.clear()
            _digests[key[0]] = held
    return Kept(path, key, held[1])


def _digest_of(data):
    return data.digest if isinstance(data, Kept) else _digest(data)


def _bytes(data):
    return data.read() if isinstance(data, Kept) else data


def _foil_webp(png, kind):
    img = Image.open(io.BytesIO(png))
    img.load()
    buf = io.BytesIO()
    if kind == "front":
        img.convert("RGB").save(buf, "WEBP", quality=80, method=4)       # lossy is invisible at 1024 px
    else:
        img.save(buf, "WEBP", quality=92, method=4)                      # the plates are soft shader inputs
    return buf.getvalue()


def foil_from_holo(holo):
    """What a set keeps of a render's holofoil. holo: gui.Render's fourth part, (foil.json record, {file name: PNG
    bytes}, ...) or None. -> {tcgl, shader, material, cc, textures: {kind: WebP bytes}}: the base printing when TCG
    Live foils the card, else its reverse holo's (the choice import-foil.py makes). None when there is no foil, or
    the record names a texture the render did not write."""
    if not holo:
        return None
    record, written = holo[0], holo[1]
    chosen = next((record[key] for key in ("base", "reverse") if isinstance(record.get(key), dict)), None)
    if not chosen or not chosen.get("shader") or not chosen.get("material"):
        return None
    names = {"front": record.get("front"), **{kind: chosen.get(kind) for kind in FOIL_KINDS if kind != "front"}}
    textures = {}
    for kind in FOIL_KINDS:
        if not names.get(kind):
            continue
        if names[kind] not in written:
            return None
        textures[kind] = _foil_webp(written[names[kind]], kind)
    if "front" not in textures:
        return None
    return {"tcgl": record.get("tcglive") or "", "shader": chosen["shader"], "material": chosen["material"],
            "cc": chosen.get("cc") or None, "textures": textures}


def foil_digest(foil):
    """Names a card's foil in custom.files.foil: its shader, material, pattern and every texture's bytes."""
    return _digest(json.dumps([foil["tcgl"], foil["shader"], foil["material"], foil["cc"],
                               sorted((kind, _digest_of(data)) for kind, data in foil["textures"].items())]).encode())


def foil_row(foil, local_id):
    """The card's row in foil.json: the simulator's shape, its textures named <nnn>-<kind>.webp."""
    row = {"tcgl": foil["tcgl"], "shader": foil["shader"], "material": foil["material"]}
    for kind in FOIL_KINDS:
        if kind in foil["textures"]:
            row[kind] = f"{local_id}-{kind}.webp"
    if foil["cc"]:
        row["cc"] = foil["cc"]
    return row


def _read_foil(set_dir, local_id, rows):
    """The foil kept for card `local_id` of set_dir (foil_from_holo's shape, its textures as Kept), or None when its
    row is missing or incomplete, or a texture it names is gone."""
    row = rows.get(local_id)
    if not isinstance(row, dict) or not row.get("shader") or not row.get("material"):
        return None
    textures = {}
    for kind in FOIL_KINDS:
        if not row.get(kind):
            continue
        textures[kind] = _kept_file(Path(set_dir) / "foil" / f"{local_id}-{kind}.webp")
        if textures[kind] is None:
            return None
    if "front" not in textures:
        return None
    return {"tcgl": row.get("tcgl") or "", "shader": row["shader"], "material": row["material"],
            "cc": row.get("cc") or None, "textures": textures}


def _foil_rows(set_dir):
    try:
        data = json.loads((Path(set_dir) / "foil.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    rows = data.get("cards") if isinstance(data, dict) else None
    return rows if isinstance(rows, dict) else {}


def exported_cards(set_dir, left_out=None):
    """{source card id: (record, high webp, low webp, foil)} for the cards of a set this module wrote into set_dir
    that a push can keep instead of rendering; {} when there is no such set or it cannot be read (the push then
    renders every card). foil is the card's holofoil as foil_from_holo shapes it, None for a card without.
    A card whose images are not the ones its record names (custom.files: a push that stopped half way, a hand edit)
    is left out, so it is rendered again. So is a card flagged for holofoil whose foil is not the one its record names
    (custom.files.foil): a foil made outside a push (import-foil.py) is not known to match the card's edits. A record
    with no custom.files (a set exported before records kept them) has its images taken as they are, and comes back
    with their digests, so the next push checks them. left_out, a dict, is filled with {source id: "images" | "foil"}
    for the cards left out."""
    out = {}
    for source, (rec, high, low, foil) in _kept_cards(set_dir, left_out).items():
        try:
            out[source] = (rec, high.read(), low.read(),
                           foil and {**foil, "textures": {k: _bytes(v) for k, v in foil["textures"].items()}})
        except OSError:                                 # gone since it was looked at
            continue
    return out


def _kept_cards(set_dir, left_out=None):
    """exported_cards with every file as a Kept (its digest known, its bytes not read): what a push and its plan go
    by."""
    try:
        data = json.loads((Path(set_dir) / "set.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not is_set_data(data):
        return {}
    rows = _foil_rows(set_dir)
    out = {}
    for rec in data["cards"]:
        custom = rec.get("custom") if isinstance(rec, dict) else None
        local_id = rec.get("localId") if isinstance(rec, dict) else None
        if not isinstance(custom, dict) or not isinstance(local_id, str) or not CARD_DIR.fullmatch(local_id):
            continue
        source = custom.get("source")
        if not isinstance(source, str):
            continue
        high = _kept_file(Path(set_dir) / local_id / "high.webp")
        low = _kept_file(Path(set_dir) / local_id / "low.webp")
        if high is None or low is None:
            continue
        digests = {"high": high.digest, "low": low.digest}
        files = custom.get("files")
        if not isinstance(files, dict):
            files = digests
            rec = {**rec, "custom": {**custom, "files": digests}}
        elif {k: files.get(k) for k in digests} != digests:
            if left_out is not None:
                left_out.setdefault(source, "images")
            continue
        foil = None
        if custom.get("foil") and files.get("foil") == NO_FOIL and custom.get("layout") in ("gx", "vmax", "vstar") \
                and not tcg.own_print(source):     # those have no TCG Live printing to make one from
            # a GX or VMAX pushed before its print's holofoil was made (foil.build_gx, build_vmax): made again, with it
            if left_out is not None:
                left_out.setdefault(source, "foil")
            continue
        if custom.get("foil") and files.get("foil") != NO_FOIL:
            foil = _read_foil(set_dir, local_id, rows)
            if not foil or files.get("foil") != foil_digest(foil):
                if left_out is not None:
                    left_out.setdefault(source, "foil")
                continue
        out.setdefault(source, (rec, high, low, foil))
    for source in out:                                  # a source listed twice: its kept copy counts
        if left_out is not None:
            left_out.pop(source, None)
    return out


def stable_numbers(items, set_dir):
    """The card number ("001") of each item of a push into the set already in set_dir. A card the set holds keeps its
    number whatever its place in the list, so taking a card out or reordering the list never renumbers the others:
    decks name cards by number. A new card takes the number after the highest one the set holds now (a number is not
    given out again while the set still holds a card with it); only a set that has run out of numbers fills the
    gaps. A set with cards that name no source (not written by this module) cannot be matched: its cards are numbered
    in list order, as dropped_cards compares them by position. -> [number] parallel to `items`."""
    held, taken = {}, set()
    existing = (_set_json(set_dir) or {"cards": []})["cards"]
    if not all(_source_of(rec) for rec in existing):
        return [f"{i + 1:03d}" for i in range(len(items))]
    for rec in existing:
        local = rec.get("localId") if isinstance(rec, dict) else None
        if not (isinstance(local, str) and CARD_DIR.fullmatch(local) and 1 <= int(local) <= MAX_CARDS):
            continue
        taken.add(int(local))
        if _source_of(rec):
            held.setdefault(_source_of(rec), []).append(int(local))
    numbers, used = [], set()
    for item in items:
        n = next((n for n in held.get(item.get("id"), ()) if n not in used), None)
        numbers.append(n)
        used.add(n)
    top = max(taken | used - {None}, default=0)
    for i, n in enumerate(numbers):
        if n is not None:
            continue
        if top < MAX_CARDS:
            top += 1
            numbers[i] = top
        else:
            numbers[i] = next(k for k in range(1, MAX_CARDS + 1) if k not in used)
        used.add(numbers[i])
    return [f"{n:03d}" for n in numbers]


def _write_if_changed(path, data, attempts=5):
    """-> whether the file was written. Written whole to a temporary name, then renamed over the old one, so a
    reader never sees half a file; Windows refuses the rename while another program holds the file, so it retries."""
    try:
        if path.read_bytes() == data:
            return False
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
    except OSError:
        tmp.unlink(missing_ok=True)              # disk full: no half file left behind
        raise
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            if attempt == attempts - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.1 * (attempt + 1))
    return True


def number_of(rec):
    """A record's card number (its localId), or a number past every card's when it has none."""
    local = rec.get("localId") if isinstance(rec, dict) else None
    return int(local) if isinstance(local, str) and local.isdigit() else MAX_CARDS + 1


def by_number(cards):
    """The records in card-number order (a stable sort: records without a number keep their places at the end). The
    set.json lists them in display order (display_order); numbers, and the position logic of a push, follow the
    numbers."""
    return sorted(cards, key=number_of)


def _set_json(set_dir):
    """The set.json in set_dir as a dict with a "cards" list in card-number order, or None when there is none that can
    be read."""
    try:
        data = json.loads((Path(set_dir) / "set.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not (isinstance(data, dict) and isinstance(data.get("cards"), list)):
        return None
    return {**data, "cards": by_number(data["cards"])}


def _source_of(rec):
    custom = rec.get("custom") if isinstance(rec, dict) and isinstance(rec.get("custom"), dict) else {}
    return custom.get("source") if isinstance(custom.get("source"), str) else None


def existing_cards(set_dir):
    """[(source card id or None, card name)] of the set.json already in set_dir, in its order; None when there is
    none that can be read. Any custom set counts, not only one this module wrote (its cards then name no source)."""
    data = _set_json(set_dir)
    if data is None:
        return None
    return [(_source_of(rec), str(rec.get("name") or rec.get("id") or "?") if isinstance(rec, dict) else "?")
            for rec in data["cards"]]


def unlisted_items(set_dir, ids):
    """[(place, item)] of the cards in the set already in set_dir that `ids` (source card ids) do not name, in the
    set's order, each as an item a push can send again: the card it was made from with the edits and options its
    record keeps (custom). A card that names no source (a set this module did not write) cannot be sent again and is
    not listed. place: where the card is in the set now (0-based)."""
    data = _set_json(set_dir)
    held, listed = [], set(ids)
    for place, rec in enumerate(data["cards"] if data else []):
        source = _source_of(rec)
        if not source or source in listed:
            continue
        custom = rec["custom"]
        held.append((place, {"id": source, "edits": custom.get("edits") or {}, "style": custom.get("style") or "hybrid",
                             "attacks": custom.get("attacks") is not False, "foil": bool(custom.get("foil"))}))
        listed.add(source)
    return held


def dropped_cards(existing, ids):
    """[(source, name)] of the cards in `existing` (existing_cards) that a push of the list `ids` (the cards' source
    ids) would not carry over. Cards are matched by the card they were made from; when some name none (a set this
    module did not write) the two are compared by position alone: whatever lies past the end of the list goes."""
    keep = set(ids)
    if all(source for source, _ in existing):
        return [(source, name) for source, name in existing if source not in keep]
    return existing[len(ids):]


def plan_set(items, set_dir):
    """What a push of `items` (in set order) would change in the set already in set_dir: nothing is rendered or
    written. -> {existing: cards there (None: no set), added: [item], changed: [(item, the options its card was pushed
    with, whether its images are not the ones its record names)], removed: [(source, name)], moved: 0 (a card keeps
    its number, stable_numbers), unchanged: n}. A card is unchanged when the push keeps it (exported_cards: the same test, so the
    plan is what the push does) and its options (card_options) are the ones its record keeps; any other card the push
    renders is changed. The third part of a changed card is False when its options changed, True when its images in
    the set are not the ones its record names, "foil" when its holofoil is not known to match it."""
    data = _set_json(set_dir)
    left_out = {}
    kept = _kept_cards(set_dir, left_out)
    records = {}
    for place, rec in enumerate(data["cards"] if data else []):
        if _source_of(rec):
            records.setdefault(_source_of(rec), (place, rec))
    plan = {"existing": len(data["cards"]) if data else None, "added": [], "changed": [], "removed": [], "moved": 0,
            "unchanged": 0}
    for item in items:
        if item["id"] not in records:
            plan["added"].append(item)
            continue
        _, rec = records[item["id"]]
        custom = rec["custom"]
        old = {k: custom.get(k) for k in ("edits", "style", "attacks", "foil")}
        if item["id"] not in kept:
            plan["changed"].append((item, old, "foil" if left_out.get(item["id"]) == "foil" else True))
        elif same_options(old, item):
            plan["unchanged"] += 1
        else:
            plan["changed"].append((item, old, False))
    if data:
        plan["removed"] = dropped_cards(existing_cards(set_dir), [item["id"] for item in items])
    return plan


def existing_title(set_dir):
    """The name of the set already in set_dir ("My Custom Set"), or "" when there is none."""
    data = _set_json(set_dir)
    return data["name"] if data and isinstance(data.get("name"), str) else ""


def schema_types(root):
    """The Energy types the simulator's custom-set schema takes, read from its checkout (root: its custom-sets folder,
    client/src/assets/custom-sets); None when the checkout's schema is not there."""
    text = _schema_text(root)
    m = SCHEMA_TYPES.search(text) if text is not None else None
    return set(re.findall(r"['\"](\w+)['\"]", m.group(1))) if m else None


def _schema_text(root):
    path = Path(root).resolve().parents[3].joinpath(*SCHEMA) if len(Path(root).resolve().parents) > 3 else None
    return path.read_text(encoding="utf-8") if path is not None and path.is_file() else None


def schema_hybrid(root):
    """Whether the simulator's custom-set schema (its checkout, as schema_types) takes hybrid attack costs."""
    text = _schema_text(root)
    return bool(text and SCHEMA_HYBRID.search(text))


def _cost_types(card):
    return {t for a in card.get("attacks") or [] for s in a.get("cost") or [] for t in [s, *hybrid.halves(s)]}


def card_types(card):
    """Every Energy type a card's record names that the simulator's schema checks: a Pokemon's types (a second one
    too), costs, weakness and resistance; a Trainer's attack costs (Technical Machines). A hybrid cost ("Fire|Water")
    is named whole and by each of its types. An Energy card's record names none (its type and what it provides stay
    in its text), and a Basic Energy is not exported."""
    if edit.is_energy(card) or edit.is_trainer(card):
        return _cost_types(card)
    return ({t for t in (card["type"], card.get("type2")) if t}
            | _cost_types(card)
            | {v["type"] for v in (card.get("weakness"), card.get("resistance")) if v})


def unsupported_types(items, root, *, read, apply):
    """Cards of items naming an Energy type the simulator's schema does not take: [(card name, [types])], or []
    when the schema takes them all or cannot be read (an older checkout's set is checked by the simulator itself).
    A hybrid cost ("Fire|Water") is listed whole when the schema takes no hybrid costs (schema_hybrid)."""
    taken = schema_types(root)
    if taken is None:
        return []
    hybrids = schema_hybrid(root)
    out = []
    for item in items:
        layout, card = read(item["id"])
        card = apply(card, item.get("edits")) if item.get("edits") else card
        missing = sorted(t for t in card_types(card) if (not hybrids if hybrid.is_hybrid(t) else t not in taken))
        if missing:
            out.append((card_name(card, layout), missing))
    return out


def write_set_dir(items, title, code, root, *, read, render, apply, changelog, force=False, today=None, progress=None,
                  cancelled=None, is_ace=None, order=None):
    """The list as a custom set written straight into the simulator's custom-sets folder (root): <root>/<set id>/.
    A card whose source and options (card_options) match the set already there keeps its record, images and
    holofoil, unless force (True: every card is rendered again; EX_AGAIN: every ex card is, V_AGAIN: every Pokemon V
    kept a V is, the others are kept as they are, for a change to how those cards are made). Only files whose bytes changed are written, set.json last (the simulator reloads on it);
    card folders past the end of the list are removed, and so are foil.json and the foil/ textures no card of the
    list uses any more (the foil rows follow the cards: a row left for a number would put its foil on another card).
    Anything else in the folder is left. order: the set's own order, as build_set's.
    progress / cancelled: as build_set's, and progress("writing", files done, files in all, path written) while the
    files go out. A cancel counts until the first file is written (Cancelled: the folder is as it was); then the
    push finishes.
    A card naming an Energy type the simulator's schema does not take (unsupported_types) is refused (ValueError)
    before anything is rendered: the simulator would reject the whole set.
    -> {setId, rendered, reused, written: [path], unchanged: n, removed: [card folder]}"""
    refused = unsupported_types(items, root, read=read, apply=apply)
    if any(hybrid.is_hybrid(t) for _, missing in refused for t in missing):
        names = "; ".join(f"{name} ({', '.join(t for t in missing if hybrid.is_hybrid(t))})"
                          for name, missing in refused if any(map(hybrid.is_hybrid, missing)))
        raise ValueError(f"the simulator's custom-set schema does not take hybrid costs yet and would reject the whole "
                         f"set: {names}. Deploy the simulator's hybrid-cost change (its schema exports "
                         "HYBRID_COST_SEPARATOR, its engine pays either type) and update its checkout before "
                         "publishing, or give these attacks plain costs")
    if refused:
        types = ", ".join(sorted({t for _, missing in refused for t in missing}))
        names = "; ".join(f"{name} ({', '.join(missing)})" for name, missing in refused[:5])
        more = " …" if len(refused) > 5 else ""
        raise ValueError(f"the simulator's custom-set schema does not take {types} yet and would reject the whole set: "
                         f"{names}{more}. Add it to ENERGY_TYPES in the simulator's {'/'.join(SCHEMA)} (and deploy "
                         "that before publishing), or change these cards' types")
    set_dir = Path(root) / set_id_for(code)
    before = {} if force is True else _kept_cards(set_dir)

    def reuse(item):
        kept = before.get(item.get("id"))
        if not kept:
            return None
        if force == EX_AGAIN and is_ex_record(kept[0]):
            return None
        if force == V_AGAIN and (kept[0].get("custom") or {}).get("layout") == V_LAYOUT:
            return None
        custom = kept[0]["custom"]
        return kept if same_options({k: custom.get(k) for k in ("edits", "style", "attacks", "foil")}, item) else None

    set_id, files, counts = build_set(items, title, code, read=read, render=render, apply=apply,
                                      changelog=changelog, today=today, reuse=reuse, progress=progress,
                                      cancelled=cancelled, is_ace=is_ace, numbers=stable_numbers(items, set_dir), order=order)
    if cancelled and cancelled():
        raise Cancelled
    written, unchanged = [], 0
    if progress:
        progress("writing", 0, len(files), "")
    # A kept file that goes somewhere else than it lies (its card takes another number) is read before anything is
    # written: where it lies may be written over. One that stays where it lies is the file itself: nothing to write.
    for name, data in files.items():
        if isinstance(data, Kept) and data.path != set_dir / name:
            files[name] = data.read()
    for done, name in enumerate(sorted(files, key=lambda n: n == "set.json"), 1):
        if not isinstance(files[name], Kept) and _write_if_changed(set_dir / name, files[name]):
            written.append(name)
        else:
            unchanged += 1
        if progress:
            progress("writing", done, len(files), name)
    keep = {name.split("/")[0] for name in files if "/" in name}
    removed = sorted(d.name for d in set_dir.iterdir() if d.is_dir() and CARD_DIR.fullmatch(d.name) and d.name not in keep)
    for name in removed:
        shutil.rmtree(set_dir / name)
    _prune_foil(set_dir, files)
    return {"setId": set_id, **counts, "written": written, "unchanged": unchanged, "removed": removed}


def _prune_foil(set_dir, files):
    """Removes what a push's foil left behind: foil/ textures no row names, and foil.json when no card has foil."""
    if "foil.json" not in files:
        (set_dir / "foil.json").unlink(missing_ok=True)
    foil_dir = set_dir / "foil"
    if not foil_dir.is_dir():
        return
    named = {name[len("foil/"):] for name in files if name.startswith("foil/")}
    for path in foil_dir.iterdir():
        if path.is_file() and FOIL_FILE.fullmatch(path.name) and path.name not in named:
            path.unlink()
    if not any(foil_dir.iterdir()):
        foil_dir.rmdir()


def remove_cards(set_dir, keys):
    """Takes the cards `keys` (order_key) out of the set already in set_dir: their records out of set.json (written
    first: the simulator reloads on it and then names none of their files), then their card folders, foil.json rows
    and foil/ textures, and their parts of CHANGELOG.md. Every other card keeps its number and its files (decks name
    cards by number): a removed card's number is left empty. -> [removed record], in the set's order. LookupError when
    set_dir holds no set; ValueError when a key names no card of it, or when no card would be left."""
    set_dir = Path(set_dir)
    path = set_dir / "set.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise LookupError(f"no set in {set_dir}") from e
    if not isinstance(data, dict) or not isinstance(data.get("cards"), list):
        raise LookupError(f"{path} has no cards")
    gone = set(keys)
    cards = [rec for rec in data["cards"] if isinstance(rec, dict)]
    unknown = sorted(gone - {order_key(rec) for rec in cards})
    if unknown:
        raise ValueError(f"not in the set (removed since it was loaded?): {', '.join(unknown[:5])}")
    removed = [rec for rec in cards if order_key(rec) in gone]
    left = [rec for rec in data["cards"] if not (isinstance(rec, dict) and order_key(rec) in gone)]
    if not any(isinstance(rec, dict) for rec in left):
        raise ValueError("a set keeps one card at least: it cannot lose every card")
    _write_if_changed(path, json.dumps({**data, "cards": left}, indent=1, ensure_ascii=False).encode())
    held = {rec.get("localId") for rec in left if isinstance(rec, dict)}
    numbers = sorted({rec.get("localId") for rec in removed if isinstance(rec.get("localId"), str)
                      and CARD_DIR.fullmatch(rec["localId"])} - held)
    for number in numbers:
        _remove_tree(set_dir / number)
    _drop_foil_rows(set_dir, numbers)
    sources = {_source_of(rec) for rec in removed} - {None}
    log = set_dir / "CHANGELOG.md"
    if sources and log.is_file():
        text = log.read_text(encoding="utf-8")
        _write_if_changed(log, changelog_without(text, sources).encode())
    return removed


def _remove_tree(path, attempts=5):
    """A card folder removed; Windows refuses while another program (the simulator's server) holds a file, so it
    retries."""
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1 * (attempt + 1))


def _drop_foil_rows(set_dir, numbers):
    """The foil.json rows and foil/ textures of the card numbers taken out; foil.json goes when no row is left."""
    if not numbers:
        return
    path = Path(set_dir) / "foil.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    rows = data.get("cards") if isinstance(data, dict) else None
    if isinstance(rows, dict) and any(n in rows for n in numbers):
        rows = {k: v for k, v in rows.items() if k not in numbers}
        if rows:
            _write_if_changed(path, (json.dumps({**data, "cards": rows}, indent=1) + "\n").encode())
        else:
            path.unlink(missing_ok=True)
    foil_dir = Path(set_dir) / "foil"
    if not foil_dir.is_dir():
        return
    for item in foil_dir.iterdir():
        if item.is_file() and FOIL_FILE.fullmatch(item.name) and item.name.split("-")[0] in numbers:
            item.unlink()
    if not any(foil_dir.iterdir()):
        foil_dir.rmdir()


def changelog_without(text, sources):
    """A set's CHANGELOG.md (gui.changelog's) without the cards made from `sources`: a card's "## Name (id)" section,
    or its line under "## Unchanged"."""
    out, skipping, unchanged = [], False, False
    ends = tuple(f"({s})" for s in sources)
    for line in text.split("\n"):
        if line.startswith("## "):
            skipping = line.rstrip().endswith(ends)
            unchanged = line.rstrip() == "## Unchanged"
        elif unchanged and line.startswith("- ") and line.rstrip().endswith(ends):
            continue
        if not skipping:
            out.append(line)
    return "\n".join(out)


def is_set_data(data):
    return isinstance(data, dict) and data.get("format") == FORMAT and isinstance(data.get("cards"), list)


def import_set_data(data, entry):
    """A set.json this module wrote -> the editor's list with each card's edits and options restored.
    entry(card_id, name, supertype) -> the list entry (gui._set_entry). -> {name, code, cards, edits, options}."""
    if data.get("version") != VERSION:
        raise ValueError(f"custom set version {data.get('version')!r} is not one this editor reads")
    cards, edits, options, seen = [], {}, {}, set()
    for c in by_number(data["cards"]):                    # the list keeps the numbers' order, not the display order
        custom = c.get("custom") if isinstance(c, dict) else None
        source = custom.get("source") if isinstance(custom, dict) else None
        if not edit.valid_card_id(source) or source in seen:
            continue
        seen.add(source)
        supertype = "Trainer" if c.get("category") == "Trainer" else "Pokémon" if c.get("category") == "Pokemon" else c.get("category")
        cards.append(entry(source, c.get("name", ""), supertype))
        if isinstance(custom.get("edits"), dict) and custom["edits"]:
            edits[source] = custom["edits"]
        options[source] = {"style": custom.get("style", "hybrid"), "attacks": bool(custom.get("attacks", True))}
    code = data.get("code") if isinstance(data.get("code"), str) and SET_CODE.fullmatch(data.get("code", "")) else ""
    return {"name": data.get("name", ""), "code": code, "cards": cards, "edits": edits, "options": options,
            "foil": any(bool((c.get("custom") or {}).get("foil")) for c in data["cards"] if isinstance(c, dict))}
