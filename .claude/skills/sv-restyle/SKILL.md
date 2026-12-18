---
name: sv-restyle
description: Re-make older Pokemon cards in the current look. A Sword & Shield Pokemon V (any type) becomes a Scarlet & Violet "ex" card (SV frame, Gill Sans lettering, ex logo, rule box, footer; full-art "hybrid" or translucent-panel layout, with or without attack text). An XY Mega Evolution Pokemon-EX ("M Charizard-EX") becomes a Mega Evolution era Mega ex (its 5ban illustration cleaned of the XY frame and set on the Mega ex frame at the MEGA stage, Mega badge, Mega Evolution rule). A regular Sun & Moon or Sword & Shield Pokemon (Basic/Stage 1/Stage 2) becomes a Mega Evolution regular card (its art in the Mega Evolution frame of its type, evolution portrait, Pokedex line, attacks, flavour text). An older Trainer (Item, Supporter, Stadium, Pokemon Tool, Sword & Shield back to Base Set) becomes a Scarlet & Violet Trainer (its art in the Gen 9 frame of its kind, text without the old rule sentences). An older Energy card (Basic Energy of the eight types and Fairy, or Special Energy such as Double Colorless Energy) becomes a Mega Evolution Energy (Basic: the type's Mega Evolution Basic Energy with the card's set code and number; Special: its art in the Mega Evolution Special Energy frame, text reworded, with its holofoil). Fairy cards (Sun & Moon, XY Basic Energy) get a Fairy look made from Psychic's, and in the editor a card can change type (regular Pokemon, restyled ex, Mega Evolution ex, Scarlet & Violet ex; Fairy included) with its costs and weakness following, or take a second type (dual type, set as XY's Steam Siege set Volcanion-EX: both icons in the name bar, the frame split along a slant). An XY Pokemon-EX (Generation 6, Water so far) becomes a Scarlet & Violet ex like a V, its XY frame taken off its art; the other way round, `--xy` sets a Scarlet & Violet / Mega Evolution Pokemon ex as an XY (Generation 6) Pokemon-EX. Japanese cards (by set and number, e.g. M6-080, or a Limitless scan name) are made English: the English print of the same art when there is one, else the Japanese print with its words set again in English, with a holofoil learnt from TCG Live's. Use when the user names such cards (by name or TCGdex id like swsh6-99, sm10-19) and wants them restyled, made uniform with Scarlet & Violet / Mega Evolution cards, converted to ex, or their text or attacks removed in that style.
---

# SV restyle: older cards -> Scarlet & Violet ex / Mega Evolution regular

Everything is done by `python -m svrestyle` in this repo. Card text comes from TCGdex, the Pokedex line from
PokeAPI, scans from pokemontcg.io (733x1024) or, when the user has one, a Pokemon TCG Live extract (`--tcglive DIR`
or `SVRESTYLE_TCGLIVE`: the game's own 1024x1024 card fronts, cropped to the same 733x1024). The layout follows the card: Pokemon V and Pokemon-GX (TAG TEAM too, `svrestyle/gx.py`) -> SV ex (frame built from the SV
scans in `svrestyle/refs.py`); XY Mega Evolution Pokemon-EX ("M ... EX", `svrestyle/xymega.py`) -> Mega Evolution Mega ex
(the Mega ex frame of `svrestyle/megaex.py`); regular Pokemon -> Mega Evolution regular card (frame built from me1/me2 scans listed
in `svrestyle/meframe.py`); Trainer -> Scarlet & Violet Trainer (frame per kind from SV / ME prints,
`svrestyle/trainerframe.py`; old art windows per era in `svrestyle/trainer.py`, registered on pre-HGSS scans by
`svrestyle/oldwindow.py`); Energy -> Mega Evolution Energy (frames from me02.5-217, me02-124 and mee-001..008,
`svrestyle/energy.py`). Cards already from Scarlet & Violet or Mega Evolution need nothing. In the editor, a
regular (one-Prize) Pokemon, a V restyled as ex, a Mega Evolution ex and a Scarlet & Violet ex (Tera ex too) can change
type: restyled cards take the new type's frame, SV / ME regular cards are recoloured on their own print
(`svrestyle/retype.py`), Mega ex and SV ex too (`svrestyle/megaretype.py`, TCG Live extract needed); "Follow the type"
sets the costs, weakness and resistance that go
with it (`svrestyle/follow.py`), and Energy that only changes type is swapped where printed (`svrestyle/inplace.py`).
The same cards can take a second type (`svrestyle/dual.py`): the card is set on each type and the two put together
along XY's slant (first type left, second right), both icons in the single icon's place, the holofoil too.
Fairy, which neither Scarlet & Violet nor Mega Evolution prints, has a look made from Psychic's (`svrestyle/fairy.py`,
TCG Live extract needed): Sun & Moon / XY-layout Fairy cards restyle onto a pink Fairy frame, any retypable card can be
made Fairy, and Fairy works as a weakness, resistance, cost, `{Y}` in text and a Basic Energy.
30th Celebration cards (`30th-NNN`) come without their Pikachu "30" logo (`svrestyle/logo30.py`: the frame under it from
the blank frame, the art by LaMa, a Pikachu Rare's panel set again; its holofoil too); the editor's "Keep the 30th
Celebration logo" (edit `"logo": true`) puts it back as printed.
Trainer's Pokémon (Steven's Metagross ex, Cynthia's Garchomp ex, Team Rocket's ...: sv09, sv10, me02.5 and promos) keep
their Trainer's medallion (portrait in a silver ring over the art's lower right corner) unless the editor's "Remove the
Trainer's medallion" (edit `"medallion": false`) takes it off (`svrestyle/medallion.py`: its shape read against other
prints of the same portrait, the frame under it from the blank / voted ex frame, the art by LaMa; its holofoil too).
Lost Origin's Lost Zone ribbons (blue, pink and purple, round the art window: `svrestyle/lostzone.py`, read off the 17
Lost Zone prints) stay on a card made from a Lost Zone print (Comfey swsh11-079, Mirage Gate swsh11-163...) and can be
added to any other card whose frame takes them: the editor's "Lost Zone ribbons round the art" (edit `"lost_zone": true`)
on regular Pokemon restyled or kept as printed, Trainers (not ACE SPEC) and Pokemon V restyled as ex; not on ex prints,
full arts, GX / VMAX prints, XY Megas or Energy (say so if asked).
Scarlet & Violet and Mega Evolution era Illustration Rares (one-Prize full arts: Paradox Rift's Groudon sv04-199, Delta Reign's me06-111), and Japanese Art Rares of either made English (M6-080), can be made Pokémon ex
(`svrestyle/irex.py`): the editor's "Make it a Pokémon ex" (edit `"make_ex": true`) or `python -m svrestyle card <id>`
(`<id>-<name>-ex.png`) lays the Ultra / Special Illustration Rare ex frame on the art (name-bar slash and under-bar, the
rule box over the flavour text, darker border; built from the prints' per-pixel median, registered to a fraction of a
pixel), sets the name with the ex logo and two gold stars; HP stays as printed unless edited. Its type change (made ex
or not) changes only the icon.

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
lowest local number in the main set. Supported: Basic Pokemon **V** (no VSTAR; a **VMAX** is not restyled: the editor keeps it as printed and edits it on its print, `svrestyle/vmaxedit.py`, README "Pokemon VMAX kept as printed"), **Pokemon-GX** (any stage, TAG TEAM, Ultra Beast) and regular Basic/Stage 1/
Stage 2 Pokemon, **XY Mega Evolution Pokemon-EX** (`xy*`, `g1`, `xyp` "M ... EX"; not Primal Reversion, not Evolutions'
retro-layout `xy12` prints), and regular Trainers; other EX, ex and BREAK cards are refused (Energy is supported, see section 3c), and so are full-art / gold
Trainers, XY ACE SPEC (Scarlet & Violet ones are edited in place: name, text and illustrator only; Black & White ones and the GX-attack Z-Crystals sm11-195, sm11-203, sm12-190 convert to the Scarlet & Violet ACE SPEC frame, the Z-Crystals' GX attack made a plain attack), Prism Star, Team Flare Hyper Gear, Chaos Tower, Classic Collection and TCG
Pocket cards (the tool says why).

## 3. Render
```
python -m svrestyle card <id> [<id> ...] --out <dir> [--style hybrid|panel] [--no-attacks] [--debug]
```
- Output names end `-ex-<style>.png` (V and GX cards; a GX's default style is `mega`; `--style border` keeps a GX as
  printed with only the Mega Evolution border, no LaMa), `-mega-<style>.png` (XY Megas: `hybrid` default, `panel`),
  `-me.png` (regular cards) or `-trainer.png` (Trainers; `--style`,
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
`{"type2": "Water"}` (the editor's "Second type") makes a card that can change type dual-type (`svrestyle/dual.py`):
render it through `gui.pokemon(card_id, layout, card, original, style, attacks, holo)` (or `gui.render`), which sets it
once per type (`dual.renders`) and puts the two together (`dual.blend`, `dual.blend_built` for the foil).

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

## 3d. Japanese cards
`python -m svrestyle card M6-080 [--foil]` (or `ja-M6-080`, `M6 80`, a Limitless scan name `M6_80_R_JP.png`; the
editor's id box takes the same) makes a Japanese card English (`svrestyle/japanese.py`, `japrint.py`; README
"Japanese cards"): data from TCGdex's Japanese API, the scan from Limitless (or `<cache>/jp-scans/own/<id>.png`). A card
printed in English with the same art loads as that English card (`M6-018` -> `me06-026`, a note says so). Otherwise a
Scarlet & Violet / Mega Evolution regular card or Art Rare is converted: its words as the English card that says the
same prints them (PokeAPI for names and flavour, Claude for what nothing gives: the editor's hint says which parts are
machine-translated; tell the user to check them), set on its own print. A Double Rare ex (Mega ex, Mega Z ex) is
converted in place too (`japex.py`: name and logo, attacks, labels, footer, rule box and Mega badge in English).
Sets TCGdex lacks (Aura Seeker `M7-001`...`M7-078`, `M7-113`) come from the official Japanese database and a set guide's
images (`jaofficial.py`, one line on `LOCAL_SETS` per set). A Japanese Trainer goes through the Trainer
restyle (its English the English Trainer of the same name that says the same, Claude giving the name). Refused for now
(say why): Japanese full-art ex and other full-art rarities, full-art Trainers and Energy with no English print of the
same art; older eras only through the
"me" / "ex" / Trainer restyles. Holofoil: the plates are learnt from TCG Live's (`python -m svrestyle plates`, ~45 min once;
without it the foil covers the Pokemon too, with a warning). Look at the converted card before handing it over: no
Japanese left (furigana included), the art under the old words rebuilt cleanly.

## 3e. XY (Generation 6) Pokemon-EX: `--xy`
`python -m svrestyle card <id> --xy` takes a Scarlet & Violet / Mega Evolution Pokemon ex (TCGdex `sv*`, `svp-*`,
`me*`; not a Mega ex) and sets it as an XY-era Pokemon-EX; output names end `-xy-ex.png`. Use it when the user asks for
a card "in Gen 6 / XY / Pokemon-EX style". Only Water has XY references (`xyframe.REFS`); another type is refused with
what is missing (adding one means listing that type's regular XY EX prints of one scan colouring there). A Stage ex
keeps its stage on the XY Mega EX bar (portrait ring, gold "Evolves from" strip) with an XY Stage card's portrait and
STAGE lettering. Abilities are not set yet (warned). The first run builds the XY assets (about a minute: consensus of
the prints and LaMa). Say so when showing one: XY never printed a Stage EX, promos get "SV054"-style numbers beside
the Black Star mark, and no regulation mark is printed. See README "XY Pokémon-EX".

## 3f. XY (Generation 6) Pokemon-EX -> Scarlet & Violet ex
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
(`xyex.panel_water`). Only Water; a Mega EX takes the Mega ex restyle instead
(`xymega.py`) and a Primal EX is refused; no holofoil yet. Promos print "XYP EN" and a three-figure number with the Black Star mark,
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
  keeps its colours on the new type (a light streak on Metal stays light on Darkness). Its panel tint comes from the
  type's median panel colour, not its top (sparkles made it near white and the panel kept the old colour; fixed
  2026-11-02, SV assets v2). Tera ex change type like other SV ex (their streaks over the panel and band take the new
  colour); a Stellar Tera ex (rainbow border) keeps its crystal panel,
  dark words and dark HP on every type: only its bar, band and icon change.
- Dragon uses Raging Bolt ex's bar.
- Illustration Rare made ex: its own name bar kept (no ex swoosh/under-bar/slash), the ex logo the full arts' own;
  holofoil its own plate with the ex frame's laid on. The HP stays the one-Prize card's unless edited: say so (an ex usually
  has more).
- Dual type: no Gen 9 card is dual-type, so its look is XY's (Steam Siege) carried over: say so when showing one. The
  HP stays put (the bar's swoosh leaves no room), so the two icons are a little smaller than an attack cost icon. On a
  card with Darkness and another type, words the split line crosses change ink there (white on Darkness's side).
  "Follow the type" follows the first type.
- Types TCGdex spells out in effect text print as energy symbols where the newer cards print one.
- Trainers: Gill Sans has no Greek letters, so "Miracle Sphere α" warns and prints an empty box for the letter (edit
  the text). A Trainer TCGdex gives no type and whose text holds no rule is set as an Item, with a warning: offer to
  switch its kind in the editor. A layout warning that a frame "matches poorly" means check the art crop.
- The footer is set as an ex would print it: two stars (Double Rare), the card's own regulation mark, set
  code, number and copyright year.
- The Single/Rapid/Fusion Strike stamps are part of the art and are kept.

- Pokemon-GX: default style `mega` = the Mega Evolution era's Mega ex frame (no badge; rule box re-lettered "Pokémon
  ex rule ... 2 Prize cards", lettering lifted off the ME sets' own ex; frame rebuilt clean by `svrestyle/megaclean.py`).
  The GX attack is left off (user's call: the text then fits the window as an ex's does). TAG TEAM: banner kept, rule
  says 3 Prize cards, export subtypes ["ex", "TAG TEAM"]. Other styles: `panel` / `hybrid` (SV ex frame), `border` (GX
  print kept, Mega Evolution border only, GX attack and GX rules kept in the export). No holofoil for `mega` yet. The
  ME sets' non-Mega ex print a different variant (dark name, teal logo, silver rule pill): say so if the user wants it.
- In the editor a Pokemon VMAX is kept as printed (`svrestyle/vmaxedit.py`, layout "vmax"): name, HP, type (the
  name-bar icon only), abilities, attacks, weakness, resistance and retreat edited on its print in Sword & Shield's
  typography; its stage box, Evolves-from strip, Gigantamax/Dynamax tag and VMAX rule stay as printed. No holofoil yet.
  An HP with a figure 5-9 is set in Gill Sans (the prints only show 300-340): say so if the user looks closely.
  Exported as "<Name> VMAX", stage Stage1 from "<Name> V" (3 Prize cards in the simulator).
- In the editor a Pokemon-GX is kept as printed (`svrestyle/gxprint.py`) and edited on its print (`svrestyle/gxedit.py`,
  README "Pokemon-GX kept as printed"): type, name, HP, abilities, attacks (the GX attack is the one whose name ends in
  GX: set in the banner, its text blue under it; renamed without GX the banner comes off), weakness, resistance and
  retreat, in Sun & Moon's own typography (lifted icons, HP, badge and logos); its Stage (Basic / Stage 1 / Stage 2),
  "Evolves from" and portrait (`svrestyle/gxstage.py`: pieces lifted from the prints, portrait from a Sun & Moon card
  evolving from it; a TAG TEAM stays Basic). Any print can change type: a regular frame is recoloured, a full art /
  rainbow / gold / Shiny Vault / Ultra Beast print swaps its icon only. No second type. Its own holofoil follows.
  A fan-made GX (an image a user links, not in TCGdex) is added on `svrestyle/fancards.py` (set `fan`: record as
  TCGdex would give it, image URL + SHA-256; README "Fan-made cards") and edited the same way: icon-only type change,
  no holofoil. Check the image lines up with a real print of its layout first (the GX editor's places are fixed).
- XY Mega Evolution Pokemon-EX (`svrestyle/xymega.py`, README "XY Mega Evolution Pokemon-EX"): "Mega <Name> ex" (Charizard
  and Mewtwo get X / Y), MEGA stage (simulator: homebrew Mega, turn ends, 2 Prize cards; the export writes
  `custom.edits.stage` 3), "Evolves from <Name>-EX", Mega badge, Mega Evolution rule panel on, rule box "takes 2 Prize
  cards" (3 again if the editor makes it Stage 1/2). Default style `hybrid` (user's calls 2026-11-17: the panel style
  looked "way too empty"; with XY's attack window taken off as well, "the attack window is just getting erased"): Mega ex
  frame top and bottom with XY's own attack window between (its silver window bar put back as printed, its type glow,
  rule box gone), text centred in it in XY's ink (dark; white keylined on Darkness / Dragon). `panel` still available. Ancient Traits print without
  the Ability badge, name in XY's trait colour, Greek letter in Segoe UI Bold. The rule box's middle band is LaMa'd
  (soft where katakana crosses it). No holofoil yet. Refused: Primal Reversion, Evolutions (xy12), Classic Collection.

## Changing the look
Layout constants live at the top of `svrestyle/compose.py` (type sizes, positions), `svrestyle/frame.py`
(SV frame geometry), `svrestyle/mecompose.py` and `svrestyle/meframe.py` (Mega Evolution); each says which scan it
was measured on. Delete `~/.cache/svrestyle/assets` after editing a frame module so the assets rebuild, and
`~/.cache/svrestyle/art` after changing how art is cleaned. Run `python -m unittest discover tests` after any change.
