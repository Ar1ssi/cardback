"""Pokemon whose forms are told apart as different Pokemon, although all their cards print the same name.

Zygarde: 10% Forme, 50% Forme and Complete Forme all print "Zygarde". Here they are an evolution line: 10% Forme
Basic, 50% Forme Stage 1, Complete Forme Stage 2, each later one "Evolves from Zygarde"; Mega Zygarde ex, set as the
custom Mega stage (stage.MEGA, the simulator's Stage 3), evolves from Complete Forme. The stage and the "Evolves
from" line are set in the editor; this module only tells which form a card shows, so that the evolution portrait
shows the form one step below it, and the Pokedex line prints that form's height and weight.

A card's form is read from its Pokedex entry (the flavour text): each form has its own entries in the games, and the
prints carry them (sm6-71 "...when about 10% of its cells have been gathered", sm3-100 Complete Forme's "...uses its
overwhelming power to suppress..."). A card without an entry (Zygarde-EX, -GX, ex) has no form of its own; its stage
then stands for it (Stage 1: 50% Forme, Stage 2: Complete Forme). A Mega is told by its name ("Mega Zygarde ex").
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Form:
    label: str
    slug: str                 # PokeAPI pokemon name: the form's HOME render and artwork, height and weight
    entries: tuple = ()       # words only this form's Pokedex entries use (lowercase, straight apostrophes)
    prefix: str = ""          # a name prefix that alone tells this form ("Mega")


# species (lowercase) -> its forms, lowest stage first; FALLBACK: the form an entry with none of the words shows
LINES = {
    "zygarde": (
        Form("10% Forme", "zygarde-10", ("10%",)),
        Form("50% Forme", "zygarde-50"),
        Form("Complete Forme", "zygarde-complete",
             ("perfected form", "all of zygarde's cells", "overwhelming power to suppress")),
        Form("Mega", "zygarde-mega", prefix="Mega"),
    ),
}
FALLBACK = {"zygarde": 1}


def species(name):
    """Zygarde, Zygarde-EX, Zygarde-GX, Zygarde ex, Mega Zygarde ex -> zygarde."""
    name = re.sub(r"^mega\s+", "", (name or "").strip(), flags=re.I)
    return re.sub(r"[\s-]+(ex|gx|v|vmax|vstar)$", "", name, flags=re.I).casefold()


def _prefixed(name, forms):
    """Index of the form whose prefix name starts with, or None."""
    words = (name or "").strip().casefold()
    return next((i for i, f in enumerate(forms) if f.prefix and words.startswith(f.prefix.casefold() + " ")), None)


def line(name):
    """The forms of the Pokemon called name, or None if it is not one of LINES."""
    return LINES.get(species(name))


def form_of(name, entry):
    """Index in its line of the form a card of `name` with Pokedex entry `entry` shows; None if name is not one of
    LINES or the card has no entry."""
    forms = line(name)
    if not forms:
        return None
    prefixed = _prefixed(name, forms)
    if prefixed is not None:
        return prefixed
    text = (entry or "").replace("’", "'").casefold()
    if not text.strip():
        return None
    for i, form in enumerate(forms):
        if any(word in text for word in form.entries):
            return i
    return FALLBACK[species(name)]


def own_form(name, entry):
    """The Form a card of name with Pokedex entry `entry` shows, or None."""
    i = form_of(name, entry)
    return None if i is None else line(name)[i]


def pre_form(card, entry):
    """The Form card evolves from, when it evolves from an earlier form of its own Pokemon (Zygarde made to evolve from
    Zygarde); else None. entry: the card's Pokedex entry. Without one, the card's stage gives its own form."""
    pre = card.get("evolves_from") or ""
    forms = line(pre)
    if not forms or species(card.get("name")) != species(pre):
        return None
    own = form_of(card.get("name"), entry)
    if own is None:
        stage = card.get("stage")
        own = stage if isinstance(stage, int) and 0 < stage < len(forms) else None
    return forms[own - 1] if own else None
