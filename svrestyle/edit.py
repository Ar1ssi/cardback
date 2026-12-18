"""The part of a card the GUI lets you change, and the checks on it.

A card dict comes from compose.read_card (ex layout), mecompose.read_card (Mega Evolution layout),
trainer.read_card (Trainers: they have a "kind" and no retreat) or energy.read_card (Energy: an "energy" of "basic" or
"special"). editable() picks the fields shown in the editor;
apply() writes edited values back onto a copy after checking them, so the composers only ever see well-formed data.
Regular Pokemon (family "regular": one Prize, no rule box) can change type, and so can the cards whose reader says so
("retype": a Pokemon V restyled as ex, a Mega ex print megaretype recolours, a Pokemon-GX kept as printed on a regular
GX frame); other ex cards keep theirs. A Pokemon-GX (gxprint.read_card: "gx_print") is kept as printed and edited on
its print (gxedit.py): its name and HP, type (any print: a frame that cannot be recoloured swaps its icon), abilities,
attacks (its GX attack too), weakness, resistance and retreat, and its Stage (Basic, Stage 1 or 2), what it evolves
from and its portrait (gxstage.py; a TAG TEAM stays Basic); no rule or second type. A Pokemon VMAX (vmaxedit.read_card: "vmax_print") is kept as printed and
edited on its print the same way (vmaxedit.py): its type changes its name-bar icon alone. So is a Pokemon VSTAR
(vstaredit.read_card: "vstar_print"), its VSTAR Power too ("vstar_power": "ability" or "attack", the kind of block its
VSTAR Power panel holds: the last Ability or the last attack). A Pokemon V the editor
restyles as ex (compose.read_card) has "keep_v": False; True keeps it a Pokemon V, edited on its print as a VMAX is
(vedit.py): apply() then gives vedit.read_card's card ("v_print") with the edits that apply to it (name, HP, type:
its band recoloured or its icon swapped, abilities, attacks, weakness, resistance, retreat, and its Stage 1 or 2 with
what it evolves from and its portrait, set as Sword & Shield Stage cards set them: vstage.py; the ex restyle's second
type, rule and illustrator are left as they are, for when the switch is turned off again). The same
cards can take a second type ("type2", dual.py: both icons in the name bar, the frame split between the two types).
Effect text (abilities, attacks, Trainer text) also gets the TCG's fixed terms in their printed capitals
(wording.fix_terms); names and flavour text are kept as typed. A 30th Celebration card has "logo": its Pikachu "30"
logo kept on (True) or taken off (False, the default; logo30.py). A Trainer's Pokemon that prints its Trainer's
medallion has "medallion": kept on (True, the default) or taken off (False; medallion.py). A Scarlet & Violet
Illustration Rare has "make_ex": False as printed, True made a Pokemon ex in the Special Illustration Rare ex's frame
(irex.py). A card whose frame can take Lost Origin's Lost Zone ribbons round its art has "lost_zone" (lostzone.py):
True on a card made from a Lost Zone print (kept, as printed), False on the others (offered). A Z-Crystal (a Trainer
that lends a GX attack, zgx.py) has two switches: "gx", its attack set as a GX attack in the Sun & Moon GX banner (True,
the default) or a plain one (False). A Trainer set on a Gen 9 frame (not an ACE SPEC already) has "ace_spec": the
Scarlet & Violet ACE SPEC frame of its kind, Item, Pokemon Tool or Stadium (True; ace.convert_card, the pink ACE SPEC
star) or the Gen 9 Trainer one (False, the default). There is no ACE SPEC Supporter.
"""
import copy
import re

from . import hybrid, wording

ENERGY = ("Grass", "Fire", "Water", "Lightning", "Psychic", "Fighting", "Darkness", "Metal", "Fairy", "Dragon",
          "Colorless")
MAX_ABILITIES, MAX_ATTACKS, MAX_COST, MAX_RETREAT = 2, 4, 5, 5
STAGES = (0, 1, 2, 3, 4)                             # Basic, Stage 1, Stage 2, Mega, Tera (custom: stage.MEGA, TERA)
GX_STAGES = (0, 1, 2)                                # what a Pokemon-GX print's tab can read (gxstage.py)
MAX_NAME, MAX_EFFECT, MAX_FLAVOR = 40, 400, 220
# Trainers: their kind (the Gen 9 frame), and their text, paragraphs a line apart (the longest old ones, fossils,
# run to 500 characters).
TRAINER_KINDS = ("Item", "Supporter", "Stadium", "Tool")
MAX_TRAINER_TEXT, MAX_PARAGRAPHS = 800, 6
ACE_FIXED = ("kind", "character", "hp", "abilities", "attacks")      # what an ACE SPEC card cannot change (ace.py)
ACE_KINDS = ("Item", "Tool", "Stadium")     # the ACE SPEC frames a converted card can take (aceframe.KINDS)
TRAINER_SCALAR = {"name": 60, "character": MAX_NAME, "illustrator": MAX_NAME}
Z_SWITCHES = {"gx": "GX attack", "ace_spec": "ACE SPEC"}      # a Z-Crystal's (zgx.py); ace_spec on any Trainer
# A Trainer made from scratch (scratch.py) also takes what a print has from its set (its footer), where its picture
# sits in the art window ("art_box": left, top, width, height in the window's px, dragged and resized in the editor)
# and how it is scaled ("art_smooth": false, nearest neighbour).
SCRATCH_RARITIES = ("common", "uncommon", "rare")
SCRATCH_BOX_SIDE = (1.0, 20000.0)          # px a side of the picture's box
SCRATCH_BOX_PLACE = 20000.0                # px its corner may sit off the window's
SCRATCH_FOOTER = {"reg_mark": re.compile(r"[A-Z]?"), "set_code": re.compile(r"[A-Z0-9]{0,5}"),
                  "number": re.compile(r"[A-Za-z0-9/-]{0,12}")}
SCRATCH_ART = ("art_box", "art_smooth")
# Energy: a Special Energy's name, text, illustrator, the Energy it provides (the name bar's icons) and its frame.
ENERGY_SCALAR = {"name": 60, "illustrator": MAX_NAME}
ENERGY_FRAMES = ("regular", "full", "typed")
# The typed frame: the Mega Evolution typed Special Energy (Telepathic Psychic Energy and its like, energy.py) of the one
# type the card provides, graded as they are.
TYPED_TYPES = ("Grass", "Fire", "Water", "Lightning", "Psychic", "Fighting", "Darkness", "Metal", "Fairy")
TYPED_RARITY = "Rare"
# An older Basic Energy: the Mega Evolution Basic Energy of its type, or its type's gold Hyper Rare one (energy.py).
BASIC_FRAMES, GOLD_RARITY = ("basic", "gold"), "Hyper rare"
MAX_PROVIDED = 3

DAMAGE = re.compile(r"(\d{1,4})?([+×x-])?")        # 120, 30+, 50×, 10-, or empty (no damage printed)
WEAKNESS = re.compile(r"[×x+]\d{1,3}")              # ×2 (current), +20 (older cards)
RESISTANCE = re.compile(r"[-−]\d{1,3}")              # -30
# What cards print, offered as choices in the editor (any value the patterns accept still works).
WEAKNESS_VALUES = ("×2", "+10", "+20", "+30", "+40")
RESISTANCE_VALUES = ("-10", "-20", "-30", "-40")
CARD_ID = re.compile(r"(?:[a-z]{2,6}[0-9.]*[a-z]{0,2}|30th(?:-c)?)-[A-Za-z0-9]{1,10}")   # swsh6-99, sv03.5-065, sma-SV33, swsh4.5sv-SV001, swshp-SWSH055, 30th-053, 30th-c-001

SCALAR = {"prefix": MAX_NAME, "name": MAX_NAME, "hp": 4, "illustrator": MAX_NAME, "evolves_from": MAX_NAME,
          "flavor": MAX_FLAVOR}
# Sets whose prints carry the 30th Celebration logo (logo30.py). A card of them has "logo": whether it keeps it on
# (True) or has it taken off (False, the default: a card whose edits do not say is made without it).
LOGO_SETS = ("30th",)
LOGO_DEFAULT = False
# A Pokemon-GX's edits made since its print can be edited (gxedit.py) say so: editable() gives it, the page sends it
GX_EDITS = "gx_edits"
VSTAR_POWER = "vstar_power"                          # a Pokemon VSTAR's: which block its VSTAR Power panel holds
VSTAR_POWER_KINDS = ("ability", "attack")            # (the last Ability, the last attack)


def valid_card_id(card_id):
    """A card id the editor takes: an English TCGdex one (CARD_ID), a Japanese one, "ja-" and its TCGdex Japanese
    id (ja-M6-080: japanese.py), or a Trainer made from scratch (SCRATCH_ID: scratch.py)."""
    return isinstance(card_id, str) and (CARD_ID.fullmatch(card_id) is not None or JA_CARD_ID.fullmatch(card_id) is not None
                                         or SCRATCH_ID.fullmatch(card_id) is not None)


def is_scratch_id(card_id):
    return isinstance(card_id, str) and SCRATCH_ID.fullmatch(card_id) is not None


JA_CARD_ID = re.compile(r"ja-[A-Za-z0-9][A-Za-z0-9.+]*(?:-P)?-[A-Za-z0-9]{1,10}")   # ja-M6-080, ja-SV-P-001, ja-SM1+-001
# A Trainer made from scratch from an uploaded picture (scratch.py): no TCGdex set is 7 letters, so never a TCGdex id
SCRATCH_ID = re.compile(r"scratch-[0-9a-f]{12}")


def logo_default(card_id, edits):
    """edits saying the 30th Celebration logo's default (taken off) when they do not say: what a card of LOGO_SETS is
    made with (edits from before the logo could be taken off do not name it)."""
    edits = edits if isinstance(edits, dict) else {}
    if isinstance(card_id, str) and card_id.rpartition("-")[0] in LOGO_SETS and "logo" not in edits:
        return {**edits, "logo": LOGO_DEFAULT}
    return edits


POKEMON = re.compile(r"\b(pok)e(mon)", re.IGNORECASE)   # Pokemon, POKEMON, Pokemon's, Pokemon-ex


def printed(text):
    """Cards print a curly apostrophe and an accented Pokémon."""
    text = POKEMON.sub(lambda m: m[1] + ("É" if m[0][3] == "E" else "é") + m[2], text or "")
    return text.replace("'", "’")


def is_trainer(card):
    return "kind" in card


def is_energy(card):
    return "energy" in card


def is_gx_print(card):
    return bool(card.get("gx_print"))


def is_vmax_print(card):
    return bool(card.get("vmax_print"))


def is_vstar_print(card):
    """A Pokemon VSTAR kept as printed and edited on its print (vstaredit.py)."""
    return bool(card.get("vstar_print"))


def is_v_print(card):
    """A Pokemon V kept a V and edited on its print (vedit.py: its "Keep it a Pokémon V" switch on)."""
    return bool(card.get("v_print"))


def is_kept_print(card):
    """A card kept as printed and edited on its print: a Pokemon-GX (gxedit.py), a Pokemon VMAX (vmaxedit.py), a
    Pokemon VSTAR (vstaredit.py) or a Pokemon V kept a V (vedit.py)."""
    return is_gx_print(card) or is_vmax_print(card) or is_vstar_print(card) or is_v_print(card)


def keeps_v(card, edits):
    """Whether the edits turn a Pokemon V the editor restyles as ex (compose.read_card: "keep_v" in it) back into the
    V as printed."""
    return "keep_v" in card and not is_v_print(card) and isinstance(edits, dict) and edits.get("keep_v") is True


def retypes(card):
    """Whether the card's type can be changed: regular Pokemon, a Pokemon V restyled as ex (set on its new type's
    frame), the Mega ex prints megaretype recolours and a GX print on a regular GX frame ("retype"); a Scarlet &
    Violet ex's frame is its own."""
    return card.get("family") == "regular" or bool(card.get("retype"))


def editable(card):
    """The editor's view of a card (plain JSON)."""
    if is_energy(card):
        return _energy_editable(card)
    if is_trainer(card):
        return _trainer_editable(card)
    if is_kept_print(card):
        return _gx_editable(card)
    out = {k: card.get(k, "") for k in SCALAR if k in card}
    if retypes(card):
        out["type"] = card["type"]
        out["type2"] = card.get("type2") or ""          # "": one type
    out["abilities"], out["attacks"] = _blocks_view(card)
    for side in ("weakness", "resistance"):
        v = card.get(side)
        out[side] = {"type": v["type"], "value": v.get("value", "")} if v else None
    out["retreat"] = card["retreat"]
    out["stage"] = card.get("stage", 0)
    out["portrait"] = card.get("portrait", "")
    out["mega_rule"] = bool(card.get("mega_rule"))
    if "logo" in card:
        out["logo"] = bool(card["logo"])
    if "medallion" in card:
        out["medallion"] = bool(card["medallion"])
    if "make_ex" in card:
        out["make_ex"] = bool(card["make_ex"])
    if "lost_zone" in card:
        out["lost_zone"] = bool(card["lost_zone"])
    if "keep_v" in card:
        out["keep_v"] = bool(card["keep_v"])
    return out


def _blocks_view(card):
    return ([{"name": a.get("name", ""), "effect": a.get("effect", "")} for a in card["abilities"]],
            [{"cost": list(a.get("cost") or []), "name": a.get("name", ""), "damage": str(a.get("damage") or ""),
              "effect": a.get("effect") or ""} for a in card["attacks"]])


def _trainer_editable(card):
    out = {k: card.get(k, "") for k in TRAINER_SCALAR}
    out.update(kind=card["kind"], hp=card.get("hp", ""), effect=card.get("effect", ""))
    out["abilities"], out["attacks"] = _blocks_view(card)
    if "logo" in card:
        out["logo"] = bool(card["logo"])
    if "lost_zone" in card:
        out["lost_zone"] = bool(card["lost_zone"])
    for key in Z_SWITCHES:
        if key in card:
            out[key] = bool(card[key])
    if card.get("scratch"):
        out.update({k: card.get(k, "") for k in SCRATCH_FOOTER}, rarity=card.get("rarity", "common"),
                   art_box=list(card["art_box"]), art_smooth=bool(card.get("art_smooth", True)))
    return out


def _energy_fixed(card):
    """Energy with nothing to edit: a Basic Energy (the type's own, only its footer is set) and Energy that is in the
    look already (frame "print")."""
    return card["energy"] == "basic" or card["frame"] == "print"


def _print_text(card):
    """A Scarlet & Violet / Mega Evolution Special Energy whose text can be set again on its own print (energy.in_place):
    its text is all that changes."""
    return card["energy"] == "special" and card["frame"] == "print" and bool(card.get("text_edit"))


def _energy_editable(card):
    if _energy_fixed(card):
        out = {"energy": card["energy"], "frame": card["frame"]}
        if "type" in card:
            out["type"] = card["type"]
        if _print_text(card):
            out["effect"] = card.get("effect", "")
        return out
    out = {k: card.get(k, "") for k in ENERGY_SCALAR}
    out.update(energy="special", effect=card.get("effect", ""), cost=list(card.get("cost") or []),
               frame=card["frame"])
    return out


def _text(value, field, limit, required=False):
    if not isinstance(value, str):
        raise ValueError(f"{field}: expected text")
    value = " ".join(value.split())
    if len(value) > limit:
        raise ValueError(f"{field}: at most {limit} characters")
    if required and not value:
        raise ValueError(f"{field}: required")
    return printed(value)


def _cost_symbol(value, field):
    """An attack cost symbol: an energy type, or a hybrid of two that either pays ("Fire|Water", hybrid.py)."""
    if hybrid.is_hybrid(value):
        return hybrid.check(value, ENERGY, field)
    return _energy(value, field)


def _energy(value, field):
    if value not in ENERGY:
        raise ValueError(f"{field}: unknown energy type {value!r} (use one of {', '.join(ENERGY)})")
    return value


def _list(value, field, limit):
    if not isinstance(value, list):
        raise ValueError(f"{field}: expected a list")
    if len(value) > limit:
        raise ValueError(f"{field}: at most {limit}")
    return value


def _ability(a, i):
    if not isinstance(a, dict):
        raise ValueError(f"ability {i + 1}: expected an object")
    return {"name": _text(a.get("name", ""), f"ability {i + 1} name", MAX_NAME, required=True),
            "effect": wording.fix_terms(_text(a.get("effect", ""), f"ability {i + 1} text", MAX_EFFECT, required=True))}


def _attack(a, i):
    if not isinstance(a, dict):
        raise ValueError(f"attack {i + 1}: expected an object")
    field = f"attack {i + 1}"
    cost = [_cost_symbol(t, f"{field} cost") for t in _list(a.get("cost", []), f"{field} cost", MAX_COST)]
    damage = str(a.get("damage", "") or "").strip().replace("x", "×").replace("−", "-")
    m = DAMAGE.fullmatch(damage)
    if not m or (m.group(2) and not m.group(1)):
        raise ValueError(f"{field} damage: a number with an optional +, × or - after it (e.g. 120, 30+, 50×)")
    return {"cost": cost, "name": _text(a.get("name", ""), f"{field} name", MAX_NAME, required=True),
            "damage": damage, "effect": wording.fix_terms(_text(a.get("effect", "") or "", f"{field} text", MAX_EFFECT))}


def _side(v, field, pattern, example):
    if v in (None, "", {}):
        return None
    if not isinstance(v, dict):
        raise ValueError(f"{field}: expected an object or none")
    value = str(v.get("value", "")).strip().replace("x", "×").replace("−", "-")
    if not pattern.fullmatch(value):
        raise ValueError(f"{field} value: like {example}")
    return {"type": _energy(v.get("type"), f"{field} type"), "value": value}


def _paragraphs(value, field):
    """Text of paragraphs a line apart (a blank line or a line break): each one's spacing tidied, empty ones out."""
    if not isinstance(value, str):
        raise ValueError(f"{field}: expected text")
    if len(value) > MAX_TRAINER_TEXT:
        raise ValueError(f"{field}: at most {MAX_TRAINER_TEXT} characters")
    paragraphs = [wording.fix_terms(printed(" ".join(p.split()))) for p in value.splitlines() if p.strip()]
    if len(paragraphs) > MAX_PARAGRAPHS:
        raise ValueError(f"{field}: at most {MAX_PARAGRAPHS} paragraphs")
    return "\n".join(paragraphs)


def _logo(out, edits):
    """The 30th Celebration logo kept on (True) or taken off (False), on a card whose print carries it ("logo" in it);
    other cards leave it (logo_default names it for every card of LOGO_SETS, the RGB Rare Mew's too)."""
    if "logo" in edits and "logo" in out:
        if not isinstance(edits["logo"], bool):
            raise ValueError("30th Celebration logo: true (kept) or false (taken off)")
        out["logo"] = edits["logo"]


def _medallion(out, edits):
    """A Trainer's Pokemon's medallion kept on (True) or taken off (False), on a card whose print carries one
    ("medallion" in it); other cards leave it."""
    if "medallion" in edits and "medallion" in out:
        if not isinstance(edits["medallion"], bool):
            raise ValueError("Trainer's medallion: true (kept) or false (taken off)")
        out["medallion"] = edits["medallion"]


def _make_ex(out, edits):
    """An Illustration Rare made a Pokemon ex (True) or kept as printed (False), on a card that can be ("make_ex" in
    it: irex.carries); other cards leave it."""
    if "make_ex" in edits and "make_ex" in out:
        if not isinstance(edits["make_ex"], bool):
            raise ValueError("make ex: true (made a Pokémon ex) or false (as printed)")
        out["make_ex"] = edits["make_ex"]


def _lost_zone(out, edits):
    """The Lost Zone ribbons round the art on (True) or off (False), on a card whose frame takes them ("lost_zone" in
    it: lostzone.py); other cards leave it."""
    if "lost_zone" in edits and "lost_zone" in out:
        if not isinstance(edits["lost_zone"], bool):
            raise ValueError("Lost Zone ribbons: true (round the art) or false (none)")
        out["lost_zone"] = edits["lost_zone"]


def lost_zone_default(card_id, edits):
    """edits saying a card made from a Lost Zone print keeps its ribbons when they do not say (edits from before the
    ribbons could be set leave them out, and a card pushed then was made without them)."""
    from . import lostzone
    edits = edits if isinstance(edits, dict) else {}
    if isinstance(card_id, str) and lostzone.carries(card_id) and "lost_zone" not in edits:
        return {**edits, "lost_zone": True}
    return edits


def _z_switches(out, edits):
    """A Z-Crystal's switches (zgx.py): its GX attack set as one or plain, the ACE SPEC frame or the Pokemon Tool
    one; the ACE SPEC frame converts it (ace.convert_card) and prints its star, the Tool frame the print's rarity."""
    for key, label in Z_SWITCHES.items():
        if key in edits and key in out:
            if not isinstance(edits[key], bool):
                raise ValueError(f"{label}: true or false")
            out[key] = edits[key]
    if "ace_spec" in out:
        out["ace_convert"] = out["ace_spec"]
        out["rarity"] = "rare" if out["ace_spec"] else out.get("printed_rarity", out.get("rarity"))


def _apply_trainer(out, edits):
    card = copy.deepcopy(out)
    _logo(out, edits)
    _lost_zone(out, edits)
    _z_switches(out, edits)
    for key, limit in TRAINER_SCALAR.items():
        if key in edits:
            out[key] = _text(edits[key], key, limit, required=key == "name")
    if "kind" in edits:
        if edits["kind"] not in TRAINER_KINDS:
            raise ValueError(f"kind: one of {', '.join(TRAINER_KINDS)}")
        out["kind"] = edits["kind"]
    if "hp" in edits:
        out["hp"] = _text(edits["hp"], "hp", 4)
        if out["hp"] and not re.fullmatch(r"\d{1,3}0", out["hp"]):
            raise ValueError("hp: empty, or a multiple of 10 up to 9990 (fossils and dolls)")
    if "effect" in edits:
        out["effect"] = _paragraphs(edits["effect"], "text")
    if "abilities" in edits:
        out["abilities"] = [_ability(a, i) for i, a in enumerate(_list(edits["abilities"], "abilities",
                                                                        MAX_ABILITIES))]
    if "attacks" in edits:
        out["attacks"] = [_attack(a, i) for i, a in enumerate(_list(edits["attacks"], "attacks", MAX_ATTACKS))]
    if out.get("scratch"):
        _scratch(out, edits)
    if out.get("ace") and any(out[k] != card[k] for k in ACE_FIXED):
        raise ValueError("an ACE SPEC card keeps its own frame: only its name, text and illustrator can change")
    if out.get("ace_convert") and out["kind"] not in ACE_KINDS:
        raise ValueError(f"kind: an ACE SPEC card is an {', '.join(ACE_KINDS[:-1])} or {ACE_KINDS[-1]} "
                         "(there is no ACE SPEC Supporter)")
    return out


def _number(value, field, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{field}: a number from {low:g} to {high:g}")
    return round(float(value), 3)


def _scratch(out, edits):
    """A Trainer made from scratch: its footer (regulation mark, set code, number, rarity) and where its picture sits."""
    labels = {"reg_mark": "regulation mark (one capital letter, or empty)",
              "set_code": "set code (up to 5 capitals and digits, or empty)",
              "number": "number (like 001/165, or empty)"}
    for key, pattern in SCRATCH_FOOTER.items():
        if key in edits:
            value = edits[key].strip() if isinstance(edits[key], str) else None
            if key != "number" and value is not None:
                value = value.upper()
            if value is None or not pattern.fullmatch(value):
                raise ValueError(labels[key])
            out[key] = value
    if "rarity" in edits:
        if edits["rarity"] not in SCRATCH_RARITIES:
            raise ValueError(f"rarity: one of {', '.join(SCRATCH_RARITIES)}")
        out["rarity"] = out["printed_rarity"] = edits["rarity"]
    if out.get("ace_spec"):                    # the ACE SPEC frame prints its pink star whatever rarity is typed
        out["rarity"] = "rare"
    if "art_box" in edits:
        box = edits["art_box"]
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("picture box: [left, top, width, height] in px")
        out["art_box"] = [_number(box[0], "picture left", -SCRATCH_BOX_PLACE, SCRATCH_BOX_PLACE),
                          _number(box[1], "picture top", -SCRATCH_BOX_PLACE, SCRATCH_BOX_PLACE),
                          _number(box[2], "picture width", *SCRATCH_BOX_SIDE),
                          _number(box[3], "picture height", *SCRATCH_BOX_SIDE)]
    if "art_smooth" in edits:
        if not isinstance(edits["art_smooth"], bool):
            raise ValueError("smooth scaling: true or false (false: nearest neighbour)")
        out["art_smooth"] = edits["art_smooth"]


def _apply_energy(out, edits):
    """Edits the editor sends back include the card's "energy" and a Basic Energy's "type", as editable() gave them."""
    if edits.get("energy", out["energy"]) != out["energy"]:
        raise ValueError("energy: a Basic Energy cannot become a Special Energy, or the other way round")
    if _print_text(out):
        if "effect" in edits:
            out["effect"] = _paragraphs(edits["effect"], "text")
        if any(k not in ("energy", "frame", "effect") or (k != "effect" and edits[k] != out[k]) for k in edits):
            raise ValueError("a Scarlet & Violet / Mega Evolution Special Energy keeps its print: only its text can "
                             "change")
        return out
    if _energy_fixed(out):
        frame = edits.get("frame", out["frame"])
        if out["energy"] == "basic" and out["frame"] in BASIC_FRAMES and frame in BASIC_FRAMES:
            out["frame"] = frame                    # an older Basic Energy: the Mega Evolution one or the gold one
            if frame == "gold":                     # named and graded as the gold prints are (Basic Psychic Energy)
                out["rarity_name"] = GOLD_RARITY
                out["prefix"], out["name"] = "", f"Basic {out['type']} Energy"
            edits = {k: v for k, v in edits.items() if k != "frame"}
        if any(k not in ("energy", "type", "frame") or edits[k] != out[k] for k in edits):
            raise ValueError("this Energy has nothing to edit: a Basic Energy prints only its set code and number (on "
                             "the Mega Evolution or the gold frame), and Scarlet & Violet / Mega Evolution Energy keeps "
                             "its print")
        return out
    for key, limit in ENERGY_SCALAR.items():
        if key in edits:
            out[key] = _text(edits[key], key, limit, required=key == "name")
    if "effect" in edits:
        out["effect"] = _paragraphs(edits["effect"], "text")
    if "cost" in edits:
        out["cost"] = [_energy(t, "provides") for t in _list(edits["cost"], "provides", MAX_PROVIDED)]
    if "frame" in edits:
        if edits["frame"] not in ENERGY_FRAMES:
            raise ValueError(f"frame: one of {', '.join(ENERGY_FRAMES)}")
        out["frame"] = edits["frame"]
    if out["frame"] == "typed":
        provided = set(out.get("cost") or [])
        if len(provided) != 1 or not provided <= set(TYPED_TYPES):
            raise ValueError("frame typed: the Mega Evolution typed Special Energy shows one type: set it to provide "
                             f"one of {', '.join(TYPED_TYPES)}")
        out["rarity_name"], out["rarity"] = TYPED_RARITY, "rare"
    return out


def apply(card, edits):
    """A copy of card with the edits applied. Raises ValueError (with a message for the user) on bad input."""
    if not isinstance(edits, dict):
        raise ValueError("edits: expected an object")
    out = copy.deepcopy(card)
    if is_energy(card):
        return _apply_energy(out, edits)
    if is_trainer(card):
        return _apply_trainer(out, edits)
    if is_kept_print(card):
        return _apply_gx(out, edits)
    if keeps_v(card, edits):                    # a V the editor restyles as ex, kept the V as printed (vedit.py)
        from . import vedit
        return _apply_gx(vedit.read_card(card["id"]), edits)
    for key, limit in SCALAR.items():
        if key in edits and key in card:
            out[key] = _text(edits[key], key, limit, required=key == "name")
    if "hp" in edits:
        if not re.fullmatch(r"\d{1,3}0", out["hp"]):
            raise ValueError("hp: a multiple of 10, up to 9990")
    if "type" in edits and edits["type"] != card["type"]:
        if not retypes(card):
            raise ValueError("type: this card keeps its type (regular Pokémon, Pokémon V restyled as ex and Mega "
                             "Evolution ex can change theirs)")
        out["type"] = _energy(edits["type"], "type")
    if edits.get("type2") not in (None, "", card.get("type2") or ""):
        if not retypes(card):
            raise ValueError("second type: this card keeps its one type (regular Pokémon, Pokémon V restyled as ex "
                             "and Mega Evolution ex can take a second)")
    if "type2" in edits:
        out["type2"] = _energy(edits["type2"], "second type") if edits["type2"] else ""
        if not out["type2"]:
            out.pop("type2")
    if out.get("type2") and out["type2"] == out["type"]:
        raise ValueError(f"second type: {out['type']} is the card's type already (pick another, or none)")
    if "abilities" in edits:
        out["abilities"] = [_ability(a, i) for i, a in enumerate(_list(edits["abilities"], "abilities",
                                                                        MAX_ABILITIES))]
    if "attacks" in edits:
        out["attacks"] = [_attack(a, i) for i, a in enumerate(_list(edits["attacks"], "attacks", MAX_ATTACKS))]
    if "weakness" in edits:
        out["weakness"] = _side(edits["weakness"], "weakness", WEAKNESS, "×2 or +20")
    if "resistance" in edits:
        out["resistance"] = _side(edits["resistance"], "resistance", RESISTANCE, "-30")
    if "retreat" in edits:
        r = edits["retreat"]
        if not isinstance(r, int) or isinstance(r, bool) or not 0 <= r <= MAX_RETREAT:
            raise ValueError(f"retreat: a whole number from 0 to {MAX_RETREAT}")
        out["retreat"] = r
    if "stage" in edits:
        s = edits["stage"]
        if not isinstance(s, int) or isinstance(s, bool) or s not in STAGES:
            raise ValueError("stage: 0 (Basic), 1 (Stage 1), 2 (Stage 2), 3 (Mega) or 4 (Tera)")
        out["stage"] = s
    if "portrait" in edits:
        out["portrait"] = _portrait(edits["portrait"])
    if "mega_rule" in edits:
        if not isinstance(edits["mega_rule"], bool):
            raise ValueError("mega rule: true or false")
        out["mega_rule"] = edits["mega_rule"]
    _logo(out, edits)
    _medallion(out, edits)
    _make_ex(out, edits)
    _lost_zone(out, edits)
    _keep_v(out, edits)
    if out.get("stage") and not out.get("evolves_from"):
        raise ValueError("evolves from: a Stage 1, Stage 2, Mega or Tera card names what it evolves from")
    return out


def _keep_v(out, edits):
    """A Pokemon V restyled as ex ("keep_v" False, as read) or kept a V (True: apply() hands it to vedit.py before it
    gets here), on a card that can be ("keep_v" in it); other cards leave it."""
    if "keep_v" in edits and "keep_v" in out and not isinstance(edits["keep_v"], bool):
        raise ValueError("keep it a Pokémon V: true (kept as printed) or false (restyled as ex)")


def _portrait(value):
    p = value.strip() if isinstance(value, str) else value
    if p and not valid_card_id(p):
        raise ValueError("portrait: a TCGdex card id (like sv03.5-064), or empty to find one by name")
    return p or ""


def _gx_editable(card):
    """A Pokemon-GX, VMAX or VSTAR print's editable fields (gxedit.py, vmaxedit.py, vstaredit.py edit them on the
    print; a VSTAR's VSTAR_POWER too), with GX_EDITS: the
    edits the page sends back carry it, which tells a GX's from a project's edits saved when GX cards were restyled as
    ex (_apply_gx). A Pokemon-GX's Stage too (gxstage.py), but a TAG TEAM's (Basic, its banner where the strip would
    go)."""
    out = {GX_EDITS: True, "prefix": card.get("prefix", ""), "name": card["name"], "hp": card["hp"]}
    if is_v_print(card):
        out["keep_v"] = True                     # the switch that keeps it a V (vedit.py), on
    if is_vstar_print(card):
        out[VSTAR_POWER] = card.get(VSTAR_POWER) or "attack"     # the kind of block its VSTAR Power panel holds
    if retypes(card):
        out["type"] = card["type"]
    if (is_gx_print(card) and not card.get("tag_team")) or is_v_print(card):
        out.update(stage=card.get("stage", 0), evolves_from=card.get("evolves_from", ""),
                   portrait=card.get("portrait", ""))
    out["abilities"], out["attacks"] = _blocks_view(card)
    for side in ("weakness", "resistance"):
        v = card.get(side)
        out[side] = {"type": v["type"], "value": v.get("value", "")} if v else None
    out["retreat"] = card["retreat"]
    return out


def _apply_gx(out, edits):
    """A Pokemon-GX kept as printed: its type (the print is recoloured, or its icon swapped: gxprint.py), and with
    GX_EDITS its name and HP, abilities, attacks (the GX attack too: an attack whose name ends in GX), weakness,
    resistance and retreat, set on its print (gxedit.py), and its Stage, what it evolves from and its portrait
    (gxstage.py). Edits without GX_EDITS (a project saved when GX cards were restyled as ex, its attacks without the GX
    attack) change the type alone: the print says what it says. A Pokemon VMAX (vmaxedit.py) and a Pokemon VSTAR
    (vstaredit.py; its VSTAR_POWER: which block is its VSTAR Power) the same (its type: the
    name bar's icon), its Stage kept. A Pokemon V kept a V (vedit.py) takes them all without GX_EDITS (its edits are
    the ex restyle's, which name every one), and its Stage: Basic, Stage 1 or 2 (vstage.py; the ex restyle's Mega or
    Tera, which no V can print, reads as Basic)."""
    if "type" in edits and edits["type"] != out["type"]:
        if not retypes(out):
            raise ValueError("type: this print keeps its type (no GX print shows that type's frame or icon)")
        out["type"] = _energy(edits["type"], "type")      # every type prints a regular GX frame (gxprint.SOURCES)
    if edits.get(GX_EDITS) is not True and not is_v_print(out):
        return out
    for key in ("prefix", "name", "hp"):
        if key in edits:
            out[key] = _text(edits[key], key, SCALAR[key], required=key in ("name", "hp"))
    if "hp" in edits and not re.fullmatch(r"\d{1,3}0", out["hp"]):
        raise ValueError("hp: a multiple of 10, up to 9990")
    if "abilities" in edits:
        out["abilities"] = [_ability(a, i) for i, a in enumerate(_list(edits["abilities"], "abilities",
                                                                        MAX_ABILITIES))]
    if "attacks" in edits:
        out["attacks"] = [_attack(a, i) for i, a in enumerate(_list(edits["attacks"], "attacks", MAX_ATTACKS))]
    if "weakness" in edits:
        out["weakness"] = _side(edits["weakness"], "weakness", WEAKNESS, "×2 or +20")
    if "resistance" in edits:
        out["resistance"] = _side(edits["resistance"], "resistance", RESISTANCE, "-30")
    if "retreat" in edits:
        r = edits["retreat"]
        if not isinstance(r, int) or isinstance(r, bool) or not 0 <= r <= MAX_RETREAT:
            raise ValueError(f"retreat: a whole number from 0 to {MAX_RETREAT}")
        out["retreat"] = r
    if is_gx_print(out):
        _gx_stage(out, edits)
    elif is_v_print(out):
        _v_stage(out, edits)
    if is_vstar_print(out) and VSTAR_POWER in edits:
        if edits[VSTAR_POWER] not in VSTAR_POWER_KINDS:
            raise ValueError("VSTAR Power: \"ability\" (the last Ability) or \"attack\" (the last attack)")
        out[VSTAR_POWER] = edits[VSTAR_POWER]
    return out


def _v_stage(out, edits):
    """A Pokemon V kept a V's Stage (vstage.py: Basic, Stage 1 or 2; the ex restyle's Mega or Tera reads as Basic),
    what it evolves from and its portrait."""
    if "stage" in edits:
        s = edits["stage"]
        if not isinstance(s, int) or isinstance(s, bool) or s not in STAGES:
            raise ValueError("stage: 0 (Basic), 1 (Stage 1) or 2 (Stage 2) on a Pokémon V")
        out["stage"] = s if s in GX_STAGES else 0
    if "evolves_from" in edits:
        out["evolves_from"] = _text(edits["evolves_from"], "evolves_from", SCALAR["evolves_from"])
    if "portrait" in edits:
        out["portrait"] = _portrait(edits["portrait"])
    if out.get("stage") and not out.get("evolves_from"):
        raise ValueError("evolves from: a Stage 1 or Stage 2 card names what it evolves from")


def _gx_stage(out, edits):
    """A Pokemon-GX's Stage (Basic, Stage 1 or 2: the tab Sun & Moon prints), what it evolves from and its portrait."""
    if "stage" in edits:
        s = edits["stage"]
        if not isinstance(s, int) or isinstance(s, bool) or s not in GX_STAGES:
            raise ValueError("stage: 0 (Basic), 1 (Stage 1) or 2 (Stage 2) on a Pokémon-GX")
        if s and out.get("tag_team"):
            raise ValueError("stage: a TAG TEAM is a Basic Pokémon (its TAG TEAM banner is where a Stage card's "
                             "\"Evolves from\" strip goes)")
        out["stage"] = s
    if "evolves_from" in edits:
        out["evolves_from"] = _text(edits["evolves_from"], "evolves_from", SCALAR["evolves_from"])
    if "portrait" in edits:
        out["portrait"] = _portrait(edits["portrait"])
    if out.get("stage") and not out.get("evolves_from"):
        raise ValueError("evolves from: a Stage 1 or Stage 2 card names what it evolves from")


# ---------------------------------------------------------------- what changed
STAGE_NAMES = ("Basic", "Stage 1", "Stage 2", "Mega", "Tera")
LETTER = {"Grass": "G", "Fire": "R", "Water": "W", "Lightning": "L", "Psychic": "P", "Fighting": "F",
          "Darkness": "D", "Metal": "M", "Fairy": "Y", "Dragon": "N", "Colorless": "C"}     # as typed in effect text


def _cost(cost):
    return "".join(hybrid.letters(t, LETTER) for t in cost) or "no cost"


def _quote(text):
    return f"“{text}”" if text else "none"


def _was(field, old, new):
    return f"{field}: {old} → {new}"


def _ability_diff(old, new):
    out = [_was("name", old["name"], new["name"])] if old["name"] != new["name"] else []
    if old["effect"] != new["effect"]:
        out.append(_was("text", _quote(old["effect"]), _quote(new["effect"])))
    return out


def _attack_diff(old, new):
    out = [_was("name", old["name"], new["name"])] if old["name"] != new["name"] else []
    if old["cost"] != new["cost"]:
        out.append(_was("cost", _cost(old["cost"]), _cost(new["cost"])))
    if old["damage"] != new["damage"]:
        out.append(_was("damage", old["damage"] or "none", new["damage"] or "none"))
    if old["effect"] != new["effect"]:
        out.append(_was("text", _quote(old["effect"]), _quote(new["effect"])))
    return out


def _attack_line(a):
    damage = f" {a['damage']}" if a["damage"] else ""
    return f"{_cost(a['cost'])} {a['name']}{damage}" + (f": {_quote(a['effect'])}" if a["effect"] else "")


def _blocks(kind, old, new, diff, line):
    """Abilities or attacks: paired by name, then what is left by position (a rename); the rest added or removed."""
    key = lambda b: b["name"].casefold()
    left, right, pairs = list(range(len(old))), list(range(len(new))), []
    for j in list(right):
        i = next((i for i in left if key(old[i]) == key(new[j])), None)
        if i is not None:
            pairs.append((i, j))
            left.remove(i)
            right.remove(j)
    while left and right:
        pairs.append((left.pop(0), right.pop(0)))
    pairs.sort(key=lambda p: p[1])
    out = []
    for i, j in pairs:
        d = diff(old[i], new[j])
        if d:
            out.append(f"{kind} {old[i]['name']}: " + "; ".join(d))
    out += [f"{kind} removed: {line(old[i])}" for i in left]
    out += [f"{kind} added: {line(new[j])}" for j in right]
    order = [i for i, _ in pairs]
    if order != sorted(order):
        out.append(f"{kind} order: " + ", ".join(new[j]["name"] for _, j in pairs))
    return out


def _logo_change(a, b):
    if "logo" in a and "logo" in b and a["logo"] != b["logo"]:
        return ["30th Celebration logo: " + ("kept" if b["logo"] else "taken off")]
    return []


def _medallion_change(a, b):
    if "medallion" in a and "medallion" in b and a["medallion"] != b["medallion"]:
        return ["Trainer's medallion: " + ("kept" if b["medallion"] else "taken off")]
    return []


def _lost_zone_change(a, b):
    if "lost_zone" in a and "lost_zone" in b and a["lost_zone"] != b["lost_zone"]:
        return ["Lost Zone ribbons: " + ("added round the art" if b["lost_zone"] else "taken off")]
    return []


def _make_ex_change(a, b):
    if "make_ex" in a and "make_ex" in b and a["make_ex"] != b["make_ex"]:
        return ["Made a Pokémon ex" if b["make_ex"] else "Kept as printed (not ex)"]
    return []


def _z_changes(a, b):
    out = []
    if "gx" in a and "gx" in b and a["gx"] != b["gx"]:
        out.append("Attack: " + ("made a GX attack" if b["gx"] else "made a plain attack (not GX)"))
    if "ace_spec" in a and "ace_spec" in b and a["ace_spec"] != b["ace_spec"]:
        out.append("Frame: " + ("ACE SPEC" if b["ace_spec"] else "Trainer (not ACE SPEC)"))
    return out


def _trainer_changes(a, b):
    out = _logo_change(a, b) + _lost_zone_change(a, b) + _z_changes(a, b)
    for key, label in (("name", "Name"), ("character", "Character"), ("kind", "Trainer type"), ("hp", "HP")):
        if a.get(key) != b.get(key):
            out.append(_was(label, a.get(key) or "none", b.get(key) or "none"))
    if a["effect"] != b["effect"]:
        out.append(_was("Text", _quote(a["effect"].replace("\n", " / ")), _quote(b["effect"].replace("\n", " / "))))
    out += _blocks("Ability", a["abilities"], b["abilities"], _ability_diff,
                   lambda x: f"{x['name']}: {_quote(x['effect'])}")
    out += _blocks("Attack", a["attacks"], b["attacks"], _attack_diff, _attack_line)
    if a.get("illustrator") != b.get("illustrator"):
        out.append(_was("Illustrator", _quote(a.get("illustrator")), _quote(b.get("illustrator"))))
    for key, label in (("reg_mark", "Regulation mark"), ("set_code", "Set code"), ("number", "Number"),
                       ("rarity", "Rarity")):              # a Trainer made from scratch (scratch.py)
        if key in a and a.get(key) != b.get(key):
            out.append(_was(label, a.get(key) or "none", b.get(key) or "none"))
    if "art_box" in a and a["art_box"] != b.get("art_box"):
        out.append("Picture moved or resized in the art window")
    if "art_smooth" in a and a["art_smooth"] != b.get("art_smooth"):
        out.append("Picture scaled " + ("smoothly" if b.get("art_smooth") else "by nearest neighbour"))
    return out


def _energy_changes(a, b):
    out = []
    if a.get("name") != b.get("name"):
        out.append(_was("Name", a.get("name"), b.get("name")))
    if a.get("effect") != b.get("effect"):
        out.append(_was("Text", _quote(a["effect"].replace("\n", " / ")), _quote(b["effect"].replace("\n", " / "))))
    if a.get("cost") != b.get("cost"):
        out.append(_was("Provides", _cost(a["cost"]), _cost(b["cost"])))
    if a.get("frame") != b.get("frame"):
        out.append(_was("Frame", a.get("frame"), b.get("frame")))
    if a.get("illustrator") != b.get("illustrator"):
        out.append(_was("Illustrator", _quote(a.get("illustrator")), _quote(b.get("illustrator"))))
    return out


_VSTAR_KIND = {"ability": "the last Ability", "attack": "the last attack"}


def changes(before, after):
    """What differs between two card dicts, one line per change, in the order the card prints it."""
    a, b = editable(before), editable(after)
    if is_energy(before):
        return _energy_changes(a, b)
    if is_trainer(before):
        return _trainer_changes(a, b)
    out = []
    name = lambda c: f"{c.get('prefix', '')} {c.get('name', '')}".strip()
    if name(a) != name(b):
        out.append(_was("Name", name(a), name(b)))
    if a.get("hp") != b.get("hp"):
        out.append(_was("HP", a.get("hp"), b.get("hp")))
    types = lambda c: " / ".join(t for t in (c.get("type"), c.get("type2")) if t)     # Fire / Water
    if types(a) != types(b):
        out.append(_was("Type", types(a), types(b)))
    if a.get("stage", 0) != b.get("stage", 0):
        out.append(_was("Stage", STAGE_NAMES[a.get("stage", 0)], STAGE_NAMES[b.get("stage", 0)]))
    if b.get("stage") and a.get("evolves_from") != b.get("evolves_from"):
        out.append(_was("Evolves from", a.get("evolves_from") or "none", b.get("evolves_from")))
    if b.get("stage") and a.get("portrait") != b.get("portrait"):
        out.append(f"Portrait: from {b['portrait']}" if b.get("portrait") else "Portrait: found by name")
    if a.get("mega_rule") != b.get("mega_rule"):
        out.append("Mega Evolution rule: " + ("added" if b.get("mega_rule") else "taken off"))
    out += _logo_change(a, b)
    out += _medallion_change(a, b)
    out += _make_ex_change(a, b)
    out += _lost_zone_change(a, b)
    if a.get(VSTAR_POWER) != b.get(VSTAR_POWER) and b.get(VSTAR_POWER):
        out.append(_was("VSTAR Power", _VSTAR_KIND.get(a.get(VSTAR_POWER), "none"), _VSTAR_KIND[b[VSTAR_POWER]]))
    out += _blocks("Ability", a["abilities"], b["abilities"], _ability_diff, lambda x: f"{x['name']}: {_quote(x['effect'])}")
    out += _blocks("Attack", a["attacks"], b["attacks"], _attack_diff, _attack_line)
    for side in ("weakness", "resistance"):
        old, new = a.get(side), b.get(side)
        if old != new:
            show = lambda v: f"{v['type']} {v['value']}" if v else "none"
            out.append(_was(side.capitalize(), show(old), show(new)))
    if a["retreat"] != b["retreat"]:
        out.append(_was("Retreat", a["retreat"], b["retreat"]))
    for key, label in (("illustrator", "Illustrator"), ("flavor", "Flavour text")):
        if a.get(key) != b.get(key):
            out.append(_was(label, _quote(a.get(key)), _quote(b.get(key))))
    return out
