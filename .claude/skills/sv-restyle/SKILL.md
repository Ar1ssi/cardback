---
name: sv-restyle
description: Re-make older Pokemon cards in the current look. A Sword & Shield Pokemon V (any type) becomes a Scarlet & Violet "ex" card (SV frame, Gill Sans lettering, ex logo, rule box, footer; full-art "hybrid" or translucent-panel layout, with or without attack text). A regular Sun & Moon or Sword & Shield Pokemon (Basic/Stage 1/Stage 2) becomes a Mega Evolution regular card (its art in the Mega Evolution frame of its type, evolution portrait, Pokedex line, attacks, flavour text). An older Trainer (Item, Supporter, Stadium, Pokemon Tool, Sword & Shield back to Base Set) becomes a Scarlet & Violet Trainer (its art in the Gen 9 frame of its kind, text without the old rule sentences). An older Energy card (Basic Energy of the eight types and Fairy, or Special Energy such as Double Colorless Energy) becomes a Mega Evolution Energy (Basic: the type's Mega Evolution Basic Energy with the card's set code and number; Special: its art in the Mega Evolution Special Energy frame, text reworded, with its holofoil). Fairy cards (Sun & Moon, XY Basic Energy) get a Fairy look made from Psychic's, and in the editor a card can change type (regular Pokemon, restyled ex, Mega Evolution ex, Scarlet & Violet ex; Fairy included) with its costs and weakness following. An XY Pokemon-EX (Generation 6, Water so far) becomes a Scarlet & Violet ex like a V, its XY frame taken off its art; the other way round, `--xy` sets a Scarlet & Violet / Mega Evolution Pokemon ex as an XY (Generation 6) Pokemon-EX. Use when the user names such cards (by name or TCGdex id like swsh6-99, sm10-19) and wants them restyled, made uniform with Scarlet & Violet / Mega Evolution cards, converted to ex, or their text or attacks removed in that style.
---

# SV restyle: older cards -> Scarlet & Violet ex / Mega Evolution regular

Everything is done by `python -m svrestyle` in this repo. Card text comes from TCGdex, the Pokedex line from
PokeAPI, scans from pokemontcg.io (733x1024) or, when the user has one, a Pokemon TCG Live extract (`--tcglive DIR`
or `SVRESTYLE_TCGLIVE`: the game's own 1024x1024 card fronts, cropped to the same 733x1024). The layout follows the card: Pokemon V -> SV ex (frame built from the SV
scans in `svrestyle/refs.py`); regular Pokemon -> Mega Evolution regular card (frame built from me1/me2 scans listed
in `svrestyle/meframe.py`); Trainer -> Scarlet & Violet Trainer (frame per kind from SV / ME prints,
`svrestyle/trainerframe.py`; old art windows per era in `svrestyle/trainer.py`, registered on pre-HGSS scans by
`svrestyle/oldwindow.py`); Energy -> Mega Evolution Energy (frames from me02.5-217, me02-124 and mee-001..008,
`svrestyle/energy.py`). Cards already from Scarlet & Violet or Mega Evolution need nothing. In the editor, a
regular (one-Prize) Pokemon, a V restyled as ex, a Mega Evolution ex and a Scarlet & Violet ex (not Tera) can change
type: restyled cards take the new type's frame, SV / ME regular cards are recoloured on their own print
(`svrestyle/retype.py`), Mega ex and SV ex too (`svrestyle/megaretype.py`, TCG Live extract needed); "Follow the type"
sets the costs, weakness and resistance that go
with it (`svrestyle/follow.py`), and Energy that only changes type is swapped where printed (`svrestyle/inplace.py`).
Fairy, which neither Scarlet & Violet nor Mega Evolution prints, has a look made from Psychic's (`svrestyle/fairy.py`,
TCG Live extract needed): Sun & Moon / XY-layout Fairy cards restyle onto a pink Fairy frame, any retypable card can be
made Fairy, and Fairy works as a weakness, resistance, cost, `{Y}` in text and a Basic Energy.

## 1. Setup (once per machine/session)
1. `pip install numpy pillow opencv-python-headless` and `pip install torch --index-url https://download.pytorch.org/whl/cpu`
2. Fonts: Gill Sans is licensed and NOT in the repo. Ask the user for their Gill Sans zip if `SVRESTYLE_FONTS`
   is unset; unzip it into its own empty folder outside the repo and `export SVRESTYLE_FONTS=<folder>`.
   Needed faces (the tool names any that are missing): Gill Sans, Gill Sans Medium, Gill Sans Medium Italic,
   Gill Sans Bold, Gill Sans Bold Italic, Gill Sans Heavy Italic, GillSans Condensed Bold.
3. `python -m svrestyle prepare` - downloads the LaMa model (205 MB, checksum-verified) and the reference scans,
   and builds the frame assets into `~/.cache/svrestyle` (about a minute). Later runs reuse the cache.
4. If the user has a Pokemon TCG Live extract (a folder with `cardart/bundles/<set>_en_<NNN>` and/or
   `WebApp/assets/cards/<set>_<N>.webp`), set `SVRESTYLE_TCGLIVE=<folder>` (or pass `--tcglive <folder>` to every
   command, prepare included). Bundles are decoded with UnityPy when it is installed, else the .webp copies are used.
   Scans, assets and cleaned art from it are cached under `<cache>/tcglive/`, apart from the web ones.

## 2. Find the card id
TCGdex ids: `curl -s "https://api.tcgdex.net/v2/en/cards?name=<name>"` and pick the `swsh*`/`sm*` entry with a
regular number (not a TG/SV/full-art number). When the user gives a deck or custom-set export (JSON with card ids),
use exactly those ids - a promo there has different art from the set print. Otherwise the regular print is the
lowest local number in the main set. Supported: Basic Pokemon **V** (no VMAX/VSTAR) and regular Basic/Stage 1/
Stage 2 Pokemon, and regular Trainers; GX, ex and BREAK cards are refused (Energy is supported, see section 3c), and so are full-art / gold
Trainers, older ACE SPEC (Scarlet & Violet ones are edited in place: name, text and illustrator only), Prism Star, GX-attack Z-Crystals, Team Flare Hyper Gear, Chaos Tower, Classic Collection and TCG
Pocket cards (the tool says why).

## 3. Render
```
python -m svrestyle card <id> [<id> ...] --out <dir> [--style hybrid|panel] [--no-attacks] [--debug]
```
- Output names end `-ex-<style>.png` (V cards), `-me.png` (regular cards) or `-trainer.png` (Trainers; `--style`,
  `--no-attacks`, `--foil` and `--debug` are for Pokemon only).
- `--style hybrid` (default, ex only): the art runs behind the text, white text with a dark outline. `panel`: the SV
  translucent type panel behind the attacks, text in the type's ink.
- `--no-attacks`: no abilities or attacks (names, text, energy costs, damage). Weakness/resistance/retreat stay.
- `--debug` (ex only): also writes `<name>-mask.png` (what was removed from the original, in green) and a JSON report.
- The first render of a card runs LaMa (~15 s on CPU); its cleaned art is cached for later style changes.

## 3b. Editor
When the user wants to change a card's attacks, abilities, energy costs, damage, weakness, resistance, retreat, name
or HP, or wants a point-and-click tool: `python -m svrestyle gui` (serves http://127.0.0.1:8765/; `--no-browser` in a
headless session). The same edits go through `svrestyle.edit.apply` if you script them instead:
`compose.compose(id, opts, card=edit.apply(compose.read_card(id), edits))` (ex) or
`mecompose.compose_card(id, card=edit.apply(mecompose.read_card(id), edits))` (Mega Evolution) or
`trainer.compose_card(id, card=edit.apply(trainer.read_card(id), edits))` (Trainers: name, character, kind, hp,
illustrator, effect, abilities, attacks).
`{"mega_rule": true}` (the editor's "Mega Evolution rule") sets XY's Mega Evolution rule the Gen 9 way
(`svrestyle/megarule.py`): a Tera-style panel under the "Evolves from" strip, labelled by the Mega badge (a Mega ex
print's own, else one rebuilt from the Mega ex prints with the Pokemon's name). Abilities and attacks are not moved.

## 3c. Energy
`python -m svrestyle card <id>` takes Energy ids (`sm3.5-69`, `sm2-166`, `base1-99`); output names end `-energy.png`
and `--foil` (needs the TCG Live extract) also writes the foil files. A Basic Energy of Grass, Fire, Water,
Lightning, Psychic, Fighting, Darkness, Metal or Fairy becomes that type's Mega Evolution Basic Energy with its set code and
number set again; a Special Energy keeps its art in a Mega Evolution Special Energy frame (regular: art and text panel;
full art for Secret Rare and up), its text reworded and the Energy it provides as the name bar's icons. Refused: SV /
ME Energy (already this look), TCG Pocket, Dragon / Colorless Basic Energy, frames whose art window is not
found on the scan (the tool says the size it found). Say so when a warning reports no icons could be read from the
text (set them in the editor: "Provides"). In the editor a Special Energy has name, illustrator, text, Provides
and Frame; a Basic Energy has nothing to edit but its Frame (Mega Evolution or gold Hyper Rare). A Special Energy that
provides one type can take Frame "Mega Evolution typed": that type's Mega Evolution typed Special Energy (Telepathic
Psychic Energy and its like, Fairy's made from Psychic's) with the card's name, text and footer, graded Rare; name it
"<Word> <Type> Energy" and the type prints as its symbol, as the prints do. A custom set takes Basic and Special
Energy.
The simulator's deployed site must run the schema that accepts Energy before an Energy card is published there.

## 3d. XY (Generation 6) Pokemon-EX: `--xy`
`python -m svrestyle card <id> --xy` takes a Scarlet & Violet / Mega Evolution Pokemon ex (TCGdex `sv*`, `svp-*`,
`me*`; not a Mega ex) and sets it as an XY-era Pokemon-EX; output names end `-xy-ex.png`. Use it when the user asks for
a card "in Gen 6 / XY / Pokemon-EX style". Only Water has XY references (`xyframe.REFS`); another type is refused with
what is missing (adding one means listing that type's regular XY EX prints of one scan colouring there). A Stage ex
keeps its stage on the XY Mega EX bar (portrait ring, gold "Evolves from" strip) with an XY Stage card's portrait and
STAGE lettering. Abilities are not set yet (warned). The first run builds the XY assets (about a minute: consensus of
the prints and LaMa). Say so when showing one: XY never printed a Stage EX, promos get "SV054"-style numbers beside
the Black Star mark, and no regulation mark is printed. See README "XY Pokémon-EX".

## 3e. XY (Generation 6) Pokemon-EX -> Scarlet & Violet ex
`python -m svrestyle card <xy id>` (e.g. `xyp-XY133`, `xy5-54`) takes an XY Pokemon-EX (XY sets, Generations, XY
Black Star Promos) and sets it as a Scarlet & Violet ex with the same composer as a V (`xyex.py` takes the XY frame off
the art by matching the type's XY layers, `xyframe.py`). It defaults to the panel style (the regular ex look);
`--style hybrid` puts the art behind the text, where most of it is rebuilt by LaMa. Its panel maps the rebuilt art's
brightness as it is and its text breaks as a paragraph (a V's ranks and line-by-line breaks look dirty there). What
ran over the XY frame (the Pokemon reaching out of the window, its legs over the window bar, bubbles at the card's
edge) is set over the SV border, window bar and panel, under the name bar, rule box and text, as svp-054's splash is
(`xyex.popout_layer`; where the rules fall short, an outline traced by hand in `xyex.HAND`, as XY133's legs
are; what is traced to lie behind the panel, as XY133's drops under its hand, shows through it at half strength,
`xyex.behind_by_hand`), and the border round the panel carries the water a Scarlet & Violet Water print splashes
over its own (svp-054's, `frame.border_splash`), which shows faintly through the panel too in the panel style
(`xyex.panel_water`). Only Water; Mega and
Primal EX are refused; no holofoil yet. Promos print "XYP EN" and a three-figure number with the Black Star mark,
their copyright year read off the print. Check the art's edges (the XY window's frame should be gone), what runs over
the border and window bar (whole shapes: legs across the bar to their tips with clean outlines, no bar showing
through them, feet whole with their pale soles, a bubble a leg holds whole; no scraps on the panel), the water round
the panel (no hard edge where it comes in or round the copyright line; faint behind the text), what is traced behind
the panel (XY133's drops: seen through it, muted with their highlights, not grey specks) and the footer.

## 4. Check before handing over
Holofoil: add `--foil` (needs the TCG Live extract) for `<card>-front.png`, `<card>-wp.png`, `<card>-wp-ph.png` and
`<card>-foil.json` (see README "Holofoil"). Check the plates next to the front: black where the HP, icons, Ability
badge and footer are, the Pokemon black inside the art. The reverse plate (`-wp-ph`) of a 1-prize Pokemon or a
Trainer (not ACE SPEC) is the Gen 8 reverse holo: Sword & Shield's chevrons with the card's type's symbol in each
tile (Fairy: the Fairy symbol; Trainers: Poké Balls), whether the old print had a reverse holo or not. A holo
printing, a print's own non-generic reverse, ex cards and Energy keep their foil.

Open the PNG and zoom (2-3x) on: the name bar, the text block, the weakness row and the area right under the
name bar. Things to look for, and what to do:
- Leftover old text or icon ghosts in the art: rerun with `--debug`; the mask overlay shows what was missed
  (detection thresholds are at the top of `svrestyle/swsh.py`).
- A warning that the name was squeezed, or that the text block is too tall: say so to the user.
- A warning that a reference scan differs from the one measured: the frame may be misaligned; check it.
Report failures verbatim. Send the PNG to the user (SendUserFile) rather than just naming its path.

## Limits (tell the user when they apply)
- Mega Evolution layout: regular cards keep their attack text (as real regular cards print it) unless asked;
  `--no-attacks` drops it. Old art and its stamps (Ultra Beast banner, Rapid/Single Strike) are kept as printed.
  Dragon has one Mega Evolution reference (Latios), so its blank frame relies more on inpainting.
  Promos print no set code. Sub-sets without their own code (Shiny Vault) use the main set's (`SUBSET_CODES`).
- Fairy's frames, icons and Basic Energy are Psychic's made Fairy's (no real card prints them): say so when showing
  one. They need the TCG Live extract. The simulator's custom-set schema must list Fairy before a Fairy card goes into
  a set (Send / Publish refuse it otherwise; the deployed site must run that schema before publishing).
- Mega ex type change: a Darkness Mega ex's panel red is rebuilt from green and blue (its art's true red is not on
  the card); Ultra Rare / Special Illustration Rare / Mega Hyper Rare change only their icon (their frames carry no
  type colour). Promos of their own frame design (not the Double Rare's) cannot change type.
- SV ex type change: the band below the panel is the card's own art under the type's colour, so art reaching over it
  keeps its colours on the new type (a light streak on Metal stays light on Darkness); Tera ex cannot change type.
- Dragon uses Raging Bolt ex's bar.
- Types TCGdex spells out in effect text print as energy symbols where the newer cards print one.
- Trainers: Gill Sans has no Greek letters, so "Miracle Sphere α" warns and prints an empty box for the letter (edit
  the text). A Trainer TCGdex gives no type and whose text holds no rule is set as an Item, with a warning: offer to
  switch its kind in the editor. A layout warning that a frame "matches poorly" means check the art crop.
- The footer is set as an ex would print it: two stars (Double Rare), the card's own regulation mark, set
  code, number and copyright year.
- The Single/Rapid/Fusion Strike stamps are part of the art and are kept.

## Changing the look
Layout constants live at the top of `svrestyle/compose.py` (type sizes, positions), `svrestyle/frame.py`
(SV frame geometry), `svrestyle/mecompose.py` and `svrestyle/meframe.py` (Mega Evolution); each says which scan it
was measured on. Delete `~/.cache/svrestyle/assets` after editing a frame module so the assets rebuild, and
`~/.cache/svrestyle/art` after changing how art is cleaned. Run `python -m unittest discover tests` after any change.
