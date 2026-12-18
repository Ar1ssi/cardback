# textless-card-art

Tools for re-making Pokemon TCG card scans.

## svrestyle: older cards -> Scarlet & Violet / Mega Evolution look

Give it TCGdex card ids; it picks the layout from the card:
- **Pokemon V** (Sword & Shield Basic V) -> **Scarlet & Violet ex**: the old frame and text are removed and the art
  rebuilt (LaMa inpainting), then the SV frame for the card's type, Gill Sans lettering, ex logo, rule box and footer
  are set from the card's real data. In the editor its "Keep it a Pokémon V" switch keeps it **as printed** instead,
  edited on its print as a VMAX is (`vedit.py`, see Pokemon V kept a V below).
- **Pokemon-GX** (Sun & Moon: Basic, Stage 1 and Stage 2 GX, TAG TEAM): in the editor, **kept as printed**, its type
  the one thing to change (`gxprint.py`, see Pokemon-GX kept as printed below). The command line can still restyle one
  as a **Scarlet & Violet ex** the same way as a V: the GX frame, text and GX attack banner are removed, the card keeps
  its stage, its GX attack and, on a TAG TEAM, its three Prize cards (see Pokemon-GX below).
- **Pokemon VMAX** (Sword & Shield, every printing: regular, promo, Shiny Vault, rainbow, alternate art): in the
  editor, **kept as printed** and edited on its print: name, HP, type icon, abilities, attacks, weakness, resistance
  and retreat (`vmaxedit.py`, see Pokemon VMAX kept as printed below). It stays a VMAX (3 Prize cards). The command
  line does not restyle one.
- **XY Mega Evolution Pokemon-EX** ("M Charizard-EX", XY to Steam Siege, Generations, XY promos) -> **Mega
  Evolution Mega ex**: the 5ban illustration, cleaned of the XY frame and text, set on the Mega ex frame at the MEGA
  stage, with the Mega badge, the Mega Evolution rule and a rule box saying 2 Prize cards (see XY Mega Evolution
  Pokemon-EX below).
- **Regular Pokemon** (Sun & Moon, Sword & Shield; Basic, Stage 1, Stage 2) -> **Mega Evolution regular card**: the art
  window moves over as is (it sits in the same place in all three eras), a Stage card's old evolution portrait is
  inpainted out and its pre-evolution picture moved into the Mega Evolution portrait ring, and the card is set on a
  blank Mega Evolution frame of its type with name, HP, Pokedex line, abilities/attacks, weakness row, flavour text
  and footer.
- **Trainers** (Item, Supporter, Stadium, Pokemon Tool; Sword & Shield back to Base Set) -> **Scarlet & Violet
  Trainer**: the old art moves into the Gen 9 window and the card is set on the Gen 9 frame of its kind (see
  Trainers below).
- **Energy** (Basic and Special, Sun & Moon to Black & White frames) -> **Mega Evolution Energy**: a Basic Energy
  becomes the Mega Evolution Basic Energy of its type with its own set code and number in the footer; a Special Energy
  keeps its art in the window of a Mega Evolution Special Energy, with its text reworded as the new cards say it (see
  Energy below).
- **Japanese cards** (by set and number: `M6-080`, Storm Emeralda's Kyogre Art Rare; `M7-057`, Aura Seeker's Mega
  Lucario Z ex) -> **English**: a card printed in English with the same art is that English card; a Scarlet & Violet or
  Mega Evolution print no English card prints (regular cards, Art Rares, Double Rare ex and Mega ex) is set in English
  on its own print, its card text as the English card that says the same prints it (else Claude's translation), with
  a holofoil learnt from TCG Live's (see Japanese cards below).
- **XY Pokemon-EX** (XY, Generations, XY Black Star Promos; Water so far) -> **Scarlet & Violet ex**, as a V is: the XY
  frame is taken off its art (see XY Pokémon-EX -> Scarlet & Violet ex below).
- And the other way: **Scarlet & Violet / Mega Evolution Pokemon ex** -> **XY (Generation 6) Pokemon-EX** with `--xy`
  (see XY Pokémon-EX below; Water so far).

```sh
pip install -r requirements.txt            # torch: --index-url https://download.pytorch.org/whl/cpu
export SVRESTYLE_FONTS=/path/to/gill-sans  # licensed fonts, not in this repo
export SVRESTYLE_TCGLIVE=/path/to/TCGLive_Extract   # optional: scans from Pokemon TCG Live (see below)
python -m svrestyle prepare                # once: model + reference scans + frame assets (~/.cache/svrestyle)
python -m svrestyle card swsh6-99 --no-attacks          # Galarian Slowking V -> ex, full art, no attacks
python -m svrestyle card sm3-20 sm9-33                  # Charizard-GX, Pikachu & Zekrom-GX -> ex
python -m svrestyle card xy2-13 xy4-35                  # M Charizard-EX, M Gengar-EX -> Mega Charizard Y ex, Mega Gengar ex
python -m svrestyle card swsh9-040 swsh1-138 --style panel
python -m svrestyle card swsh3-88 sm10-19 sma-SV33      # Tyranitar, Kartana, Shiny Vault Kartana -> Mega Evolution
python -m svrestyle card base1-91 ex3-87 dp1-114 swsh1-156   # Bill, Mr. Briney's Compassion, Speed Stadium, Air Balloon
python -m svrestyle card M6-080 --foil                 # Japanese Kyogre (Art Rare) in English, with its holofoil
python -m svrestyle plates                              # once: learn holofoil plates for Japanese-only art (~45 min)
python -m svrestyle card svp-054 svp-132 --xy            # Greninja ex (SV promos) -> XY Pokémon-EX
python -m svrestyle card xyp-XY133                        # Ash-Greninja-EX (XY promo) -> Scarlet & Violet ex
python -m unittest discover tests
```

### Scans from Pokemon TCG Live

By default scans come from pokemontcg.io. With `--tcglive DIR` (any command) or `SVRESTYLE_TCGLIVE=DIR`, they are
taken from a Pokemon TCG Live extract instead: the game's 1024x1024 card fronts, decoded from
`DIR/cardart/bundles/<set>_en_<NNN>` (needs `pip install UnityPy`) or read from `DIR/WebApp/assets/cards/<set>_<N>.webp`.
A front is the 733x1024 card at the same scale plus 145 px of bleed on each side, so it is cropped, given the printed
card's rounded corners and used with the same layout constants; the reference cards the frames are built from come
from it too. TCGdex ids map to TCG Live ids by rule (`swsh6-99` -> `swsh6_99`, `sv03.5-065` -> `sv3-5_65`) plus
`tcg.TCGLIVE_SETS` (`sma-SV33` -> `sm11-5_102`, `swshp-SWSH055` -> `swshbsp_55`, `mep-013` -> `mebsp_13`,
`30th-053` -> `me5-5_53`) and, card by card, `tcg.TCGLIVE_CARDS` (the 30th Celebration's RGB Rare Mew `30th-R/G/B` ->
`me5-5m_1..3`; its Classic Collection `30th-c-001..030` -> `me5-5c`, in TCG Live's own order). A card the extract lacks falls back
to pokemontcg.io with a warning. Everything built from these scans is cached under `<cache>/tcglive/`.

### Sets TCGdex does not have yet (`livedata.py`)

A set on `livedata.LOCAL_SETS` (Delta Reign, `me06`, TCG Live `me6`, code DLR) gets its card data from TCG Live's own
card text database while TCGdex's set list lacks it: `card-database-<set>_*_en_0.0.json` in the game's config cache
(`%USERPROFILE%\AppData\LocalLow\pokemon\Pokemon TCG Live\config-cache`, or `SVRESTYLE_TCGLIVE_DB`), a base64 .NET
DataTable decoded here and turned into TCGdex card and set records (`me06-084` is TCG Live's `me6_84`). Card reads,
set info, search (`find`, newest set first, thumbnails from `/api/original/<id>.png`), name lookups and the set list
use it; once TCGdex lists the set, TCGdex answers again. Scans come from the TCG Live extract as for any set. The
database has no illustrator, flavour text or Pokedex number: Trainers and Energy, whose footer is set again, print
"Illus." alone and warn until the illustrator is set in the editor. Another set: one line in `LOCAL_SETS` (its
TCGdex id, TCG Live set, name and footer code - TCG Live's `deckImportData` maps codes to its sets).

### Japanese cards (`japanese.py`, `japrint.py`, `plates.py`)

A Japanese card's id is `ja-` and its TCGdex Japanese id: `ja-M6-080` (Storm Emeralda's Kyogre Art Rare). The editor and
`card` take it typed as `M6-080`, `M6 80`, `ja-M6-80`, or as a Limitless scan's name or address (`M6_80_R_JP.png`,
`gui.canonical`); the prefix keeps Japanese ids apart from English ones (`neo1-1` is both; Windows disks ignore case).
- **Data**: TCGdex's Japanese record (`api.tcgdex.net/v2/ja`): its numbers (HP, types, costs, damage, weakness, retreat,
  illustrator, regulation mark, Pokedex number). Its words in English, in this order: the English card that says the
  same (`japanese.counterparts`: TCGdex's English cards of that Pokemon with the same HP, type, stage, costs, damage,
  weakness and retreat; Storm Emeralda's Kyogre Art Rare says what Delta Reign's Kyogre `me06-026` says: Waterfall,
  Brutal Whirlpool); the Pokemon's name from PokeAPI (its Japanese names; Mega, regional forms, Trainers' Pokemon
  `OWNERS`, forms `FORMS`: "ロケット団のミュウツーex" -> "Team Rocket’s Mewtwo ex"); the flavour text from that card,
  else PokeAPI's English entry of the game whose Japanese entry the card prints (an Art Rare's own TCGdex record lacks
  it: the regular print's of the same set is taken); what nothing gives is asked of Claude (`wording.ask`, as "Suggest
  wording" asks it, cached per card; the editor says which parts are machine-translated). TCGdex's Japanese rarity is
  wrong for new sets (every M6 secret rare "Mega Hyper Rare"): the rarity is read off the print, its footer's letters
  after the number matched with each code set in Gill Sans Bold (`japanese.printed_rarity`: AR, SAR, SR, RR, MUR...).
- **Scans**: Limitless's copies of the official images (`tpc/<SET>/<SET>_<n>_R_JP.png`, 736x1024; promos `SVP`, `MP`), or
  a scan of your own as `<cache>/jp-scans/own/<id>.png`. They are registered onto the English layout: the inner edges
  of the silver border, each the centroid of the strongest edge averaged down the border (a holo print's rainbow border
  does not move it; the edge is a 3-px bevel, its strongest row alone jumps a pixel), moved onto the English prints'
  (medians of 40 regular and Illustration Rare TCG Live fronts, and of 40 ex fronts, whose bevel sits half a pixel
  further in; an ex's bottom edge is not the strongest there, so its height scale is its width's times the scans' own
  aspect, 1.0012). On a Limitless scan an edge more than a pixel off where those scans have it (a Mega ex's art at its
  border) takes that place. Japanese scans sit 0.3% larger and a pixel off.
- **Sets TCGdex does not list yet** (`jaofficial.py`: Aura Seeker, `M7`, released 2026-11-27): their records come from
  the official Japanese card database (www.pokemon-card.com's card search: the set by its product id, `pg=964`; every
  card's Japanese text, Pokedex line and entry, illustrator, number, rarity), in TCGdex's Japanese shape, so the rest
  works as on any set; their images from a set guide that shows the official images at full size (Keef's Cards'
  Aura Seeker guide: 868x1212 webp with the rounded corners; else the database's own JPEG of the same image). The guide
  also gives the regulation mark, ex cards' Pokedex numbers (they print none), cards the database does not list yet
  (`M7-113`, Crasher Wake's SAR: the text of the card of its Japanese name, with the guide's number, rarity and
  illustrator) and a fan translation, handed to Claude as a hint. A Stage card's "Evolves from" is PokeAPI's species
  before it. Both are fetched again once a day (new cards revealed). The official images register with their own
  prior (`japanese.OFFICIAL_EDGES`, medians of M7's 72 Pokemon; a Trainer's frame and Mega Absol Z ex's art move one
  edge). To add a set: a line on `jaofficial.LOCAL_SETS`.
- **English prints revealed before their set is out** (`reveals.py`: Flowing Fists, `me07`, the English Aura Seeker,
  out 2027-02-05; TCGdex and TCG Live's card database have none of it yet): Mega Lucario Z ex `me07-058`, Mega Garchomp
  Z ex `me07-068`, Mega Absol Z ex `me07-031`, each written out as TCGdex would give it, its words read off its
  official image by hand (Serebii's transcriptions drift from the print), its image Serebii's copy (660x920)
  registered as a scan. `tcg.py` asks there while TCGdex's set list lacks the set. The Japanese prints `M7-057`,
  `M7-067`, `M7-030` say the same and share the art, so they load as these (twins). Their foil is made as a Japanese
  Double Rare ex's (`japex.plate`, no TCG Live plate exists yet). To add a revealed card: its record on
  `reveals.CARDS`.
- **Twins**: an English print of the same card with the same art (`japanese.twin_of`: the counterparts' art against the
  scan's, normalised cross-correlation at a quarter size: 0.98 for the same art, under 0.1 for another) is the card:
  `M6-018` (Kyogre) loads as `me06-026`, `M6-084` (Groudon's Art Rare) as Delta Reign's Illustration Rare `me06-111`,
  with a note; everything (edits, holofoil, export) is that English card's.
- **Converted** (no twin; `tcg.scan` gives the English print, `tcg.printed` the Japanese one, the editor's Original view):
  measured on Storm Emeralda against Delta Reign, the two languages print the same frame, art, HP, icons, the weakness
  row's values and the illustrator line; the Stage tab's word, the "Evolves from" line, the name, the Pokedex line, the
  abilities and attacks (the English blocks stack by their own rule), the weakness row's labels, the set box (English
  adds "EN"), the number's rarity (letters -> the English mark: an Illustration Rare's gold star), the flavour text and
  the copyright line differ.
  - A regular card (Common, Uncommon, Rare; `japrint.frame_of`: its panel's sides are its type's English frame's) is
    set again on that frame (`meframe.template`), as `mecompose` sets an older card: the Japanese art window and
    evolution portrait, everything else the English print's (the Japanese images of holo cards print their foil's
    rainbow on the border).
  - A full art (Art Rare) is edited in place: every word on a Scarlet & Violet / Mega Evolution full art is dark in a
    white keyline, in both languages (Groudon `M6-084` / `me06-111` part by part; over dark art the white halo reads as
    white letters at a glance), so the Japanese words are where those two meet (`japrint.text`): their pixels joined
    into shapes, none with dark pixels far from the white (art), and in the abilities and attacks, where art stands
    round the words, most of their dark pixels letters the white rings all round (Kyogre's teeth by its first attack,
    white against its dark mouth, are not). The cost icons are found as circles, the Ability badge as its red pill.
    LaMa rebuilds what they cover; the copyright line on the border is filled down each column. The English is set in
    the English prints' ink: dark, in a white keyline as wide as Delta Reign's Illustration Rares set it (name 2.45,
    attacks 2.4, labels 2.1, flavour 2.25 px); the text block in the Mega Evolution layout, with its effect text in its
    own ink (`compose.text_block(body_ink=)`).
  - A Trainer goes through the Trainer restyle (its art window on its kind's Gen 9 frame, every word set again: see
    Trainers), from its Japanese print; its English is the English Trainer of the same name and kind (Claude gives
    the name: "リーリエの決心" -> Lillie's Determination, `me02.5-192`) when it says the same (`says_the_same`: the
    same numbers and most words, else Claude judges; Aura Seeker's Crasher Wake `M7-076` is not Forbidden Light's
    `sm6-104`), else Claude's translation. Most Japanese Trainers have an English print of the same art (Mega Rayquaza
    Cap `M6-066` -> `me06-100`, the promo Counter Gain `M-P-006` -> `me02.5-186`), which is then the card.
  - A Pokemon ex Double Rare (Mega ex and Aura Seeker's Mega Z ex too) is edited in place by `japex.py`: the ex frame
    is the same in both languages piece for piece, and so is each word's ink, which is not a full art's: the name dark
    (a Mega's yellow in a 2 px dark outline), abilities, attacks and the row's labels dark without a keyline (a
    Darkness ex's white: read off the print, `japex.text_ink`), the footer dark in a white keyline. The words over the
    art are strokes of that ink standing out from the panel round them, in lines of letters (art's shapes stand
    taller; on a line, or an attack's cost-icon row, every stroke of the ink is taken: a figure touching light art);
    the logo is found by matching the English one and set again after the English name; the strip's letters go to
    LaMa with the rest (the Mega prints bake glitter into it). The rule box's words come off along its rows (each
    row's span of the box's silver, yellow or black: the Japanese glyphs touch its rims) and the English rule's
    lettering, lifted off the English prints (`exrule.lettering`; the Mega rule off me02's Mega ex), is set in the box's
    own inks. A Mega's badge is the English one ("The Mega-Evolved form of Lucario": `megarule.rebuilt_badge`).
  - Not converted yet (refused with the reason, `japrint.refusal`): ex of other rarities (full arts), other full-art
    rarities, full-art Trainers (`M7-113`) and Energy, unless printed in English. An older Japanese print goes through
    its restyle (as a Mega Evolution card, a V made ex, a Trainer), which sets every word again; one kept as printed
    (a GX) would stay Japanese and is refused. A Japanese promo's stamp over the art window (Pokémon Card Gym) stays
    on the art.
  The English print and what was set on it (`layers`) are cached per card (`art/japrint-v<N>-...`); the editor edits
  it in place like any Scarlet & Violet / Mega Evolution print (`modern.py`). A converted Art Rare changes type as an
  English Illustration Rare does: its name-bar icon alone (`japrint.full_art`, `irex.retyped`).
- **Holofoil**: the converted card's printings are made as TCG Live would print its English one (`japrint.printings`),
  and `foil.build_modern` takes them as the card's own, so an edit takes its old ink off them and cuts the new in as on
  any English print. A full art (Illustration Rare) is SunPillar; a regular card has the Mega Evolution frame's reverse
  holo with the Gen 8 pattern (as every 1-prize Pokemon), and a Rare SvHolo on its art window. Their plates are learnt
  (`plates.py`): TPCi draws each plate by hand, but by rules (the card's Pokemon left out of the foil, the rest lit by
  the art, the words cut out; a Rare's art window but its Pokemon), so a small network (a U-Net on torchvision's
  MobileNetV3-Large, its ImageNet weights; the kind a fourth input plane; DeepLabV3's head, tried first, predicts at a
  sixteenth of the card and gave blocks) is fitted on the extract's 847 Illustration Rare and 461 holo Rare fronts and
  plates of sv01 to me06, at 256x352, and its plate brought back to the card's size along the front's own edges (a
  guided filter). A plate of an edited card is made from that render (`japrint.build_foil`), cut where its words and
  icons are now (with their white keyline), unfoiled on the border, its gold rarity star lit, as TPCi's. `python -m
  svrestyle plates` builds it (about 45 minutes on a CPU; dataset under `assets/plates-data-v<N>/`, model under
  `assets/plates-v<N>/`); without it the art is foiled all over, its Pokemon too, with a warning. Prints held out of the
  fit check it (`plates.HELD_OUT`, Delta Reign's Groudon and Masquerain Illustration Rares, two holo Rares).
  A Double Rare ex (`japex.plate`) is SvUltra without an etch, as `foil.build_modern` gives any ex edited in place: its
  frame's plate from the English Double Rares' of its Stage (their per-pixel median where 60% agree within 25 levels;
  regular ex and Mega ex apart, 44 and 48 prints of me01-me06: `japex.SOURCES`), the text panel one value (183) and the
  name band one (dark), the learnt full-art plate on the art, the logo lit where it is set (170; a Mega's yellow name
  too), the words, icons and badge cut out. The Japanese ex images bake their foil's sparkles into the art; those stay.
- Custom sets: a Japanese card exports as any card (its id stays in `custom` for import); its record is the English
  record above.
Tests: `tests/test_japanese.py`, `tests/test_jaofficial.py`, `tests/test_japex.py` (the real cards' checks need the
network, `SVRESTYLE_TCGLIVE` and `SVRESTYLE_FONTS`; Aura Seeker's also `SVRESTYLE_LIVE_M7=1`).

### The 30th Celebration logo (`logo30.py`)

Every 30th Celebration card (`30th`, TCG Live `me5-5`) but the three RGB Rare Mew prints the anniversary logo, Pikachu's
face with "30" on its cheeks: a small one over the art window's lower right corner (its top left at x 551, y 384 on
regular and ex cards; lower on the Trainers and illustration rares, x 17 on Pikachu ex 054 and Umbreon ex 092),
yellow or, on the two Futuristic Rares, in rainbow stripes; the thirty Pikachu Rares print a big one behind their
attack. It is taken off by default and the editor's "Keep the 30th Celebration logo" puts it back (the card's
`"logo"`: `true` keeps it).

- `tcg.scan` gives a 30th Celebration card's print without its logo (`logo30.taken_off`, cached per print under
  `<cache>/art/logo30-v<N>-...`), so every restyle, edit and holofoil starts from it; `tcg.printed` is the print as it
  is (the editor's "Original" view). A card that keeps the logo has it set back on top when composed
  (`logo30.put_back`): the logo over everything, its soft white keyline only where the card is still the print.
- Found by matching its look (`logo30.look`: what twelve prints share round it, the rainbow one from the two
  Futuristic Rares) over the whole print; anything else differs from it by 57+ levels RMS, the prints by 0-8.
- Taken off: under its frame part, the card's blank frame where that frame is the print's round the logo (a regular
  card: its type's Mega Evolution frame, `meframe.template`; a Trainer: its kind's, `trainerframe.template`): the
  window's corner, the Pokedex bar's end and the border come back exact. An ex shows only some of its frame there (its
  art runs over the bar and the border, each its own way): the bar and border most Mega Evolution ex prints show there
  (a vote over 28 of them) are set where the print shows them just beside the logo along the row or column. The art
  under it is rebuilt by LaMa on a 512 px crop at half size (at full size LaMa fills a hole this big with a yellow ghost
  of the logo). A Pikachu Rare's panel is the blank Lightning one, its abilities and attacks set again on it in the
  print's ink; an edited block there leaves the big logo off (warned).
- Holofoil: the plates cut the small logo out of the foil and make the big one all foil; without the logo the cut-out
  takes the frame's plate under the frame and LaMa's plate under the art, and the big one's foil goes.
- Custom sets: edits that do not name the logo take it off (`edit.logo_default`), so a 30th card pushed before this
  is made again on the next push ("30th Celebration logo: taken off" in the push plan).
- TCGdex writes some of the set's reminder text in `<em>` tags: `tcg.card` takes such markup out.

### The Trainer's medallion (`medallion.py`)

Trainer's Pokémon (Journey Together `sv09`, Destined Rivals `sv10`, Ascended Heroes `me02.5` and their promos: Steven's
Metagross ex, Cynthia's Garchomp ex, Team Rocket's Mewtwo ex...) print their Trainer's medallion on regular cards and
Double Rare ex (182 prints): the Trainer's portrait in a silver ring over the art window's lower right corner, the head
reaching out of it over the art and the border. Full arts print none. In the editor such a card shows "Remove the
Trainer's medallion"; the card's `"medallion"` is `true` (kept, as printed, the default) or `false` (taken off).

- Found by its ring (`medallion.look`: what 23 prints of different Trainers share there, regular and ex, at most 3 px
  off its place; the prints match it within 18 levels RMS, everything else 51+), on a Pokemon named "<Trainer>'s ...".
- Its shape: what the print shares, pixel for pixel, with two thirds at least of up to six other prints of the same
  portrait (the Trainer's other cards with the ring, the card's own set first, moved onto it to a fraction of a pixel;
  a reprint of the same art is no peer), joined to the ring; then what they share, or what stands out from the blank
  frame, within 8 px of it (a hair's tip over the border, Marnie's ribbons, drawn half see-through), and the notches
  in its outline closed. On a regular card the peers share the frame too, so there the medallion's part over the
  frame is what stands out from the type's blank frame. Below the art window's foot only what touches the ring is
  its. Cached per print under `<cache>/assets/medallion-v<N>/`.
- Taken off as the 30th Celebration logo is: on a regular card the blank frame of its type goes under its frame part
  (the window's corner, the Pokedex bar's end with its hook, the border); on an ex the frame 17 ex Double Rares of the
  same frame show there (the bar's tip, the border; `medallion.ex_frame`), moved onto the print, where the print shows
  it just beside the hole; the art under it is rebuilt by LaMa on a 512 px crop at half size. Cached per print under
  `<cache>/art/medallion-v<N>-...`.
- `modern.print_of` hands every edit the print without it, so name, attacks, type changes (a Mega / SV ex is
  recoloured first, then the medallion comes off the recoloured print) and dual types all start from it.
- Holofoil: the plates cut the portrait out and print the ring dim; without it a plate takes the frame's plate beside
  the hole under its frame part (the nearest pixel: a border's or panel's edge runs on through), and under its art part
  what the plate shows round the hole when that is flat (a reverse holo's dark art window), else LaMa (a holo's art).
- Custom sets: a kept medallion reads the same as edits that do not name it (`export._comparable`), so the cards pushed
  before it could come off are not made again.

### The Lost Zone ribbons (`lostzone.py`)

Lost Origin's Lost Zone cards (and two of Crown Zenith's) print blue, pink and purple ribbons round their art window: 17
prints (`lostzone.CARRIES`), eleven Pokemon (Shiftry, Magcargo, Cramorant, Sableye, Banette, Comfey, Barbaracle,
Stonjourner, Porygon2, Bouffalant; Crown Zenith's Absol) and six Trainers (Colress's Experiment, Fantina, Lost City, Lost
Vacuum twice, Mirage Gate). The ribbons run down the frame either side of the window and along it below, behind its
rim and Pokedex strip. In the editor every card whose frame takes them shows "Lost Zone ribbons round the art"; the
card's `"lost_zone"` is `true` on a card made from a Lost Zone print (kept, as printed, the default) and `false` on the
others (offered).

- Read off the prints (`lostzone.ribbon`, cached as `<cache>/assets/lostzone-v<N>.png`): every Lost Zone Pokemon sets the
  same ribbons in the same place over its type's frame, so with seven types' frames under them (each type's plain frame:
  the median of nine Basic regular prints of the same sets, `lostzone.POOL`) each pixel's colour and coverage come out
  of `C = a F + (1 - a) B` by least squares (triangulation matting), from the fit leaving out the print the others agree
  best without, then the prints within 0.06 of it. Left out where they set something else: a Stage card's portrait
  corner, an Ability's badge and lines in the band below. Where the frame is the same on every type (rim, strip,
  border) there is nothing to read: none there, except beside and under the strip (its ends and lower edge), where the
  ribbons are filled in from round it (cv2 inpainting), as a frame without the strip (the Trainers') shows them.
- Moved onto another frame (`lostzone.moved`, `FRAMES`): the source window onto the frame's own (the margin beside it
  and the band below it keep their size), clipped to the frame's body, none over the window. The Trainers' are the
  Pokemon's 22 px lower (`TRAINER_DROP`), as Lost Origin's Trainers print them.
- Where they go: the Mega Evolution regular frame (`mecompose`: every regular Pokemon restyled, laid after the art,
  under the Stage pieces and words; what the frame sets the same on every type, rim, strip and border, stays over
  them), the Scarlet & Violet Trainer frame (`trainer`: every Trainer but an ACE SPEC, whose frame is its own), the
  Scarlet & Violet ex frame of a Pokemon V restyled as ex (`compose`, both styles: laid on the art before the border
  and window bar, beside the art over it and fading in towards its middle over 8 px), and a Scarlet & Violet / Mega
  Evolution regular print kept as printed (`modern`, rarities in `REGULAR_RARITIES`: under what stands out from its
  type's blank frame, `meframe.template`; a print whose frame beside the window is not that frame, an Ancient or
  Future print's texture, is given none, with a warning).
- Not offered: Scarlet & Violet / Mega Evolution ex prints and full arts, Pokemon-GX and VMAX kept as printed, XY Megas
  made Mega ex, Energy. On an ex print the panel lets the art through, so its words cannot be told from the art's
  sparkles where the band lies (tried: the ribbons came out holed), and a Mega ex's window bar lies elsewhere.
- Holofoil: the plates are left as they are (the ribbons lie on the frame, foiled with it on a reverse holo).
- Custom sets: no ribbons (`"lost_zone": false`) reads the same as edits that do not name them (`export._comparable`);
  a Lost Zone print's edits that do not name them keep them (`edit.lost_zone_default`), so one pushed before they
  could be set is made again with them.

### Illustration Rares made ex (`irex.py`)

A Scarlet & Violet or Mega Evolution era Illustration Rare (a one-Prize full art, like Paradox Rift's Groudon `sv04-199`
or Delta Reign's, `me06-111`), and a Japanese Art Rare of either made English (Storm Emeralda's Kyogre `M6-080`, see
Japanese cards), can be made a Pokémon ex in the frame the Ultra Rare and Special Illustration Rare ex print over their
art. In the editor it shows
"Make it a Pokémon ex" (the card's `"make_ex"`: `false` as printed, the default; `true` made ex);
`python -m svrestyle card <id>` on an Illustration Rare writes `<id>-<name>-ex.png`. Every other edit (name, HP,
attacks, Stage, type, a second type) is made on the Illustration Rare first, then the ex frame goes on.

- The frame is the prints' own: the per-pixel median of 45 ex full arts per stage (Basic, Stage 1, Stage 2; the weakness
  row, rule box and bottom border from all 135), where they agree (median absolute spread under 4-10 levels) the
  frame, elsewhere the art. Each print is first registered on its weakness row and rule box (some sets, sv03.5 and sv06,
  print 0.5-1 px off the others; phase correlation, refined by least squares, since its sub-pixel part is half a pixel
  out here), and so is the card on the Illustration Rares' median before the frame is laid on it. Assets under
  `<cache>/assets/irex-v<N>/` (a minute or two to build; `prepare` builds them).
- Laid on: the name bar's slash and silver under-bar (a Stage card's longer "Evolves from" strip, its line set again),
  the Stage tab, the weakness row's lines and slash, the Pokémon ex rule box (solid: it covers the flavour text) and the
  darker ex border. Kept: the art, the type icon, a Stage card's portrait, the weakness row's labels, icons and values
  (its Retreat cost), the footer and the copyright line (its year; set on the ex border by its ink). Taken off by LaMa:
  the old name and HP, what the Illustration Rares' frame prints that the ex frame does not, the flavour text, the star.
- Set again: the name with the ex logo and the HP, dark in a white keyline as every ex full art prints them, and the
  two gold stars of a Special Illustration Rare in the old star's gold.
- The HP stays as printed (change it in the editor), the export names it "<name> ex" and plays it as one (two Prize
  cards, rarity Double rare).
- Type change on an Illustration Rare, made ex or not, changes only its icon (`irex.retyped`): the frame carries no
  type colour. (Before, it was recoloured as a regular card, which painted the type's panel over the art.)
- Mega Evolution era (`irex.ERA["me"]`): its frame is read off its own prints the same way, the non-Mega ex full arts of
  me02 to me06 (Ultra Rare and Special Illustration Rare: 20, 9 and 7 by stage, the bottom pooled over all 36; Mega ex
  print another bar and badge) and its 115 Illustration Rares, registered on Delta Reign's Raikou ex and Groudon. It is
  Scarlet & Violet's frame (2 levels apart where both are laid; the rule box's black pill too: the silver-pill variant
  is the Double Rare's), its name set the same, its HP's keyline wider (2.75 px on 11 of 14 prints). The era is the
  card's id's; a Japanese card's, its set's (`irex.era_of`).
- The name bar is the card's own (asked 2026-11-21): the ex frame's swoosh, under-bar and slash are not laid there
  (`irex.NAME_BAR`), so its Stage tab (a Stage card's ring, "Evolves from" strip and line, as printed or edited) stays.
- The ex logo is the ex full arts' own (`irex.ex_logo`): each print's logo matched to their median on its shape, the
  median the logo in its white keyline (Absol ex's, from a dark name bar, had a dark jagged rim). Per era.
- The border is the ex print's darker silver all round: the boxes the card keeps (name, icon) stop at its inner edge
  (`irex.INNER`; they reached onto it, a lighter strip over the name and a block over the icon showed).
- Holofoil (`irex.build_foil`; GUI, zip, publish, `--foil`): the Illustration Rare's own plate (its foil: SunPillar, no
  etch), edited as the card is (`foil.build_modern`; a Japanese Art Rare's learnt plates), with the ex frame's plate
  laid where the frame is: the median of the ex full arts' plates, each print's name, logo, HP and line left out
  (`irex.plate_assets`, per era and stage). The name and HP are cut out, the ex logo set as those plates print it (grey in
  a lit keyline), the two stars as the card's plate printed its one.
- Check renders: `python -m tests.test_irex <out_dir>` (each test card next to its print, Scarlet & Violet and Mega
  Evolution).

### Holofoil (`--foil`)

With a TCG Live extract, `card ... --foil` also writes the card's holofoil the way TCG Live draws it: a 1024x1024
`<card>-front.png` (the card plus bleed, the game's texture layout), white plates `<card>-wp.png` (base printing)
and `<card>-wp-ph.png` (reverse holo), and `<card>-foil.json` naming the shader, material and pattern for each
(`foil.py`). The foil is the new era's: ex cards get Mega ex's foil (SvUltra, `foil.EX_ULTRA`; a Scarlet & Violet ex's SunPillar is swapped for it); Mega
Evolution cards get SvHolo on the art window if the old card's base printing was foil, and every one gets the Gen 8
reverse holo (below). Plates start from the game's own: the old card's plate for the art (the Pokemon stays out of the
foil), Absol ex's or me1 Abra's / Meganium's for the frame; the composers record every stamp and sprite by kind
(`layers.py`), so the HP, icons, badges and footer drawn on the card are cut out of the plate exactly.

Every card's foil starts from its own plate in the extract. `foil.field` takes what is printed off it (text, icons,
figure): the same set's printings of the same kind with the same foil shapes - a Sword & Shield Darkness reverse
holo's symbols on chevrons, a Sun & Moon Grass reverse's leaves - show the foil under this card's text, and each is
fitted to this card's own tone around every gap. What no card shows (the art window) is bridged smoothly. A
restyled reverse holo is not: it is the Gen 8 one.

The Gen 8 (Sword & Shield) reverse holo is the standard on every 1-prize Pokemon and every Trainer but ACE SPEC
(`foil.gen8_plate`, `foil.gen8_trainer_plate`): FlatSilver on TCG Live's chevron pattern with the card's type's
symbol in each tile (Trainers: Poké Balls), taken from a Basic of each type whose plate prints it with the fewest
marks (`GEN8_REFS`; Ultra Ball for Trainers), its cut-outs filled from the pattern one tile (120 px) up or down. Fairy,
which Sword & Shield does not print, is Psychic's pattern with the Fairy symbol set in each tile (`foil.gen8_swapped`).
The pattern shows where the card's own reverse plate shows foil: a restyled card's Mega Evolution plate (me1 Abra's
or Meganium's, this card's icons, badge and footer cut out), a Scarlet & Violet or Mega Evolution print's own plate,
a Trainer's Gen 9 plate of its kind (sv01-168 Item, sv01-166 Supporter, sv01-167 Stadium, sv01-169 Tool: its header
lettering and rule pill stay, the chevrons fill its pattern field). Every such card gets it, whether the old print
had a reverse holo or not (a print with no foil at all takes its era's frame from a reference print: Sprigatito /
Floragato, Abra / Meganium). What stays: a holo (a card whose base printing is foil keeps it; the set uses the holo),
a print's own reverse that is not the generic FlatSilver one (`foil.generic_reverse`), ACE SPEC Trainers' AceFoil
(`build_ace`), ex cards and Energy. A push turns holofoil on for every card that takes it (`gui.standard_foil`).

### Scarlet & Violet / Mega Evolution cards: edited in place

In the editor, a Scarlet & Violet or Mega Evolution Pokemon (regular or ex) keeps its own card: only what you edit is
taken off and set again (`modern.py`). Name/HP and the weakness row are found by setting the printed values again
with the composers (they match these prints within a few pixels) and taking what stands out there, each printed
shape whole; abilities and attacks by what stands out from the panel in the text zone. LaMa rebuilds what was taken
off, except the weakness row, which is blended along its pixel rows (LaMa copies the labels into it). On a plain
panel, a blot LaMa makes up in a hole is covered with the panel beside it. New blocks follow the Mega Evolution
layout (regular cards; Scarlet & Violet regulars share it) or the Absol ex layout (ex; its effect text broken for the
paragraph as a whole like the Mega Evolution layout's, which gives the line breaks of 42 of 46 SV ex and Mega ex
paragraphs measured, where filling each line in turn gave 20 and spread the rest loose), in the ink the old block
was printed in, read from its lines of glyphs where the old text is printed (dark or white, and its keyline when
outlined: over full art, and on Ancient and Future Pokémon, whose dark text is outlined in white); an edited ex name
keeps the card's own ex logo. A Trainer's Pokémon's name is set as the prints set it, the Trainer's name ("Steven’s",
"Team Rocket’s") the size of a regional prefix and the Pokémon's name full size (`compose.name_parts`); regular cards
print that smaller part (a regional prefix too) narrower than ex cards do. Set whole, it lay off the print's letters,
so the ink read off them was the name bar's and the name came out hollow, outlined in the letters' colour.
Ancient and Future prints texture the text panel (rock, rows of lit dots): there only
the old text is taken off, each line to where its print ends, so the texture stays as printed. With holofoil on, the card's own TCG Live printings are re-made: the
same shaders and the card's own plates, edited the way each plate prints that kind of ink: ink the plate shows (a
cut-out name, an ex name's lit letters, the Stage tab's letters) is taken off and set again at the printed value;
ink the plate runs through (most reverse holos' names and "Evolves from") leaves it as printed. In abilities and
attacks the old block is looked for where the print has it: ex prints do not stack their blocks by the composers' rule
(Mega Dragonite ex prints its Ability 53 px above where they would set it), so the composers' layout of the old block
is moved onto the print, move by move and then line by line (`modern.moves_as_printed`). Its cut-out shapes (energy
circles, white text's letters, a cut-out badge) take the card's own foil field, so a dropped cost leaves no circle and
old text no ghost behind; its lit or dark print (an ex's white Ability badge, a dark Ability name) takes the plate round
it. New icons and text are cut like the printed ones, at the printed value; a white badge is the print's own, moved,
or on an ex given an Ability, Mega Dragonite ex's. Dark shapes that are not the block's stay: the art, the frame's
glitter, a panel an SvHolo print leaves dark all over. In the weakness row the old cut-outs take the foil field too,
and what every printing cuts (the row's lines) stays cut. The etch is carried over, and the front keeps the game's
real bleed. In effect text, {G} {R} {W} {L} {P} {F} {D} {M} {N} {C} print as energy symbols (any
layout).

### Black White Rares (`bwr.py`)

Black Bolt and White Flare (`sv10.5b`, `sv10.5w`) print four Black White Rares, each one design in one palette:
Victini in red (`sv10.5b-171`, `sv10.5w-172`), Zekrom ex in black (`sv10.5b-172`) and Reshiram ex in white
(`sv10.5w-173`). The art is an engraving in the card's shades over a woven ground, under every word; the frame carries
no type colour, only the name-bar icon does. Everything printed on it is in one ink with a keyline of the contrasting
shade, measured on each print (`bwr.look`): words white on black and red, grey on white, keyline about 2 px (black,
white, deep red); energy icons are discs in that ink with the type's symbol knocked out in the keyline's colour, ringed
by the keyline. They are edited in place as other Scarlet & Violet cards are, keeping that palette:
- Taking print off: LaMa smears a hole the size of the text zone into a blur, so only the print's own glyphs come off
  (its pixels in the ink near where the composers set the printed card, each shape whole, and the icons' discs, grown
  by the keyline), group by group (name, abilities and attacks, weakness row, type icon). The print with all of them
  off is made once and cached (`bwr.blank`, `<cache>/assets/bwr-v<N>/`); LaMa sees the weakness row's labels as holes
  too, or it copies their letters into the row. An edit takes its groups' pixels from it.
- Where words cross the art's edge, LaMa alone cuts the art square along the hole (a block of foot, claws hanging
  under it). The white plate knows the art's silhouette (no foil there) round the text and between its letters, so it
  is completed under the text (LaMa on the black-on-white shape), each hole filled from its own side only, and the
  edge's outline (Zekrom's navy line, Victini's deep red) set along the new edge, as the print draws it elsewhere.
- On the woven ground LaMa leaves a darker blur in the shape of each line of text (Victini's red weave shows it most):
  the weave repeats, so those holes take the ground's own pixels from the nearest place it matches itself (a peak of
  its correlation with itself; Reshiram's faint lines on white match too weakly and keep LaMa's fill).
- The white plate and the etch are filled the same way, per side of the edge (LaMa: it continues the etch's lines and
  Reshiram's plate's stripes), so under the foil no old words show through the new ones.
- `prepare`, and the GUI in the background when it starts, make all of this ahead (`bwr.warm`: about 80 s for the four
  prints once, cached on disk), so a first edit takes about a second.
- Setting: words in the print's ink and keyline. Inside `compose.styled`, the composers draw icons, the Ability badge
  and Ability names in the print's style: icons as above (the symbols are the Scarlet & Violet icons' black, lifted
  from the ex Double Rares' name-bar icons, Fairy's from its TCG Live coin); the badge (no Black White Rare prints
  one) a pill in the ink with "Ability" knocked out; Ability names in the ink. Lifted figures (HP, damage, the row's
  values) are set crisp, as these prints set theirs (their soft insides read grey over a dark keyline).
- Type: every one of them (the ex too) can change type, and take a second one: the new icon, or the pair, is set where
  the print's icon was; nothing else changes. "Follow the type" works as on other cards. Costs and damage alone
  changing are made in place (`inplace.py`), matched with the print's own icons and filled from the blank.
- TCGdex leaves their printed weakness out; it is read off the print (its row icon matched with each type's icon in
  the print's style: Water, Fighting, Water), so the editor and a custom set show it.
- Stage pieces and the Mega Evolution rule, which none prints, are set as on any Scarlet & Violet card and taken into
  the card's shades (each pixel the print's own colour at its luminance; the Scarlet & Violet ring, not the Mega
  Evolution sprite's with its silver border); the tab keeps its own lettering's colours, BASIC becoming the stage's
  word.
- Holofoil: the print's own Rainbow foil. Its white plate and etch print the card's text by role, whatever the
  palette (plate: words light, keylines dark, icon discs light and symbols dark; etch the other way round), so each is
  edited as the front: what comes off the front comes off it (its own blank, filled from round each hole), and what
  is drawn is set at its value for the role each pixel plays on the front. Stage pieces and the rule are cut out.

### Fairy

Neither Scarlet & Violet nor Mega Evolution prints Fairy, so its look is made from Psychic's (`fairy.py`; needs the TCG
Live extract). TCG Live gives every type a default Energy coin, one design in each type's colours with the symbol
artwork the cards' icons print (`cosmetics/.../CN_TCGL_default_<type>-d`):
- colours: Psychic's turned into Fairy's the way the Psychic coin's turn into the Fairy coin's pixel for pixel (in
  Oklab, a lightness shift, a chroma gain and a hue turn, each fitted per step of lightness). The coin holds the
  glossy disc's mid and dark tones: past them (a frame's pastel panel) only the hue turns, or the panel goes hot pink
  and its mottling washes out. Greys (silver, white, the icons' black) stay; a colour turned out of sRGB loses chroma;
- the symbol: the Fairy coin's, solid (the coin shades it in 3-D), at the scale the Psychic coin's eye lands on the
  Psychic icons' (an icon of radius r prints the coin's art at r / 164; the same on Grass's); in effect text the bare
  symbol sits where the lifted Psychic, Grass and Darkness symbols do (15.1 px art radius at full size);
- icons: the Psychic Mega Evolution icon with its eye matched (the Psychic coin's eye, fitted to the print) and taken
  off with the light ring every icon prints round its symbol, filled from the disc round it, recoloured (keeping the
  disc's own light and shade: the coin's flatter disc would dull its gloss), and the Fairy symbol set in its place in
  the icon's black, ringed with the light the Psychic print has round its eye (read off it: about +0.13 lightness over
  2.5 px on the name-bar icon);
- frames: Psychic's recoloured with Fairy's icon: the Mega Evolution regular frame (a Sun & Moon or XY-era layout
  Fairy card restyled, a Scarlet & Violet / Mega Evolution card retyped), the Scarlet & Violet ex bar and panel, the
  Mega ex frame (name bar, panel tint, glitter);
- Basic Energy: the Mega Evolution Psychic Energy (`mee-005`) recoloured, its four symbols (the ball's, the name line's
  bare one, the icons top right and in the footer) made Fairy's; its reverse plate is Psychic's (the ball prints as
  a plain disc there);
- Fairy as a weakness, resistance, cost, `{Y}` in text, and a Special Energy's icons, everywhere the other types go.
  "Follow the type" gives Fairy Sun & Moon's weakness and resistance: Metal, and Darkness at the new era's -30.
The simulator's custom-set schema (`shared/custom-sets/custom-set-schema.mjs`, `ENERGY_TYPES`) must list Fairy before
a Fairy card goes into a set: a type it does not take makes it reject the whole set (and a published set vanishes from
the site). Send to ptcg-sim, Publish and Push all refuse such cards, before rendering anything, while the simulator
checkout's schema leaves the type out; deploy the schema change before publishing.

### Pokemon-GX kept as printed (`gxprint.py`, `gxedit.py`, the editor's)

The editor no longer restyles a Pokemon-GX: it shows the GX scan as printed (layout `gx`, badge "Pokémon-GX, kept as
printed") and edits it on its print, as a Scarlet & Violet card is (below): its type, and its name and HP, abilities,
attacks (its GX attack too: cost, name, damage, text), weakness, resistance and retreat, and its Stage, what it evolves
from and its portrait (below, `gxstage.py`); no second type or Mega Evolution rule. The export keeps it a GX ("Tapu Lele GX", suffix GX or TAG TEAM-GX, rarity Ultra Rare, every attack
with its edits, its GX attack too). Holofoil (`foil.build_gx`): the print's own TCG Live printing (every GX has one,
`HoloFoil_SunLava` with its white plate; no reverse holo). Its plate cuts out everything printed, keyline and all (the
plate's median under each kind the composers draw, 16 prints: 0 for name, HP, icons, Ability name and text, 16 for the
banner's white name), lights the Ability badge (208, its word cut out) and the name bar's GX logo (246). An edited GX's
plate is its own with what the edits take off rebuilt by LaMa (as the art is: the Pokemon's edge, which the foil leaves
out, carries on through), the new print cut out, the badge and logo taken from the print's own plate where they are set
now; a type change leaves it. A GX pushed with holofoil on before this (recorded without foil) is made again by the next
push. A project saved while GX cards were restyled as ex, or
while only their type could change, opens with them as printed (only its type is kept: `edit.GX_EDITS` marks the edits
made since, which the page sends back).

#### Its edits (`gxedit.py`)

Only what an edit changes is taken off and set again; the rest keeps the print's pixels (an unedited GX is its scan,
retyped or not). Measured on the 128 regular GX and 31 TAG TEAM prints in the TCG Live extract:
- Name: Gill Sans Bold 49.5 px at 0.90 width, pen at x 137.4 on baseline 77.5 (104 prints), black in a white keyline
  (2.3 px), the GX logo 2.8 px after it (the print's own logo moved; a TAG TEAM's smaller one found by its own match,
  its names run together, "Pikachu&Zekrom"); a long name is set narrower, then smaller. A regional prefix is set
  smaller. HP: the GX prints' own figures and label (lifted as `lifted.py` lifts Scarlet & Violet's, off every print).
- Attacks: Sun & Moon's cost icons (each type's the median of up to 60 of its prints' icons, aligned; a free attack's
  empty grey disc too) on slots 40.7 px apart from x 70.7, 16 px above the name's baseline; the name GillSans
  Condensed Bold 41 px at 0.885 width from x 236.3 (276.3 when an attack costs five), every attack's name in that column
  (53 fits on the prints); the damage in the Scarlet & Violet damage figures, which GX prints share (correlation 0.94-0.99). An
  Ability: the prints' red badge (their median), its name dark red (156, 22, 27) in the same column.
- Effect text: Gill Sans Medium 26.3 px from x 58, 617 px wide, justified by word spacing: a line takes a word while it
  fits with its spaces squeezed to 0.4 (the line counts of 129 of 165 printed blocks; at natural spacing 111), the last
  line natural; reminder text in parentheses italic; a type spelled out before Energy or Pokémon prints as its symbol
  (`trainer.symbols`, as the prints do). Lines 28.6 px apart, the first 34.25 px under its name. A block set again with
  its text as printed (the stack moved: the GX attack taken off, another block edited) breaks it as the print does
  (`Printed.lines`): the prints break a line about where its words stop fitting at full spacing, squeezing harder only
  to save a line, so it takes the loosest squeeze (1.2 down to 0.1) giving the print's number of lines (counted from
  its first to its last baseline), unless its letters lie on the print's worse than the 0.4 squeeze's (F1 of the letters
  and the print's dark strokes, the block moved and its lines spread together); a short last line too faint to count
  is caught by that fit (0.05 better). On sm8-132, sm9-33, sm2-100, sm7-66, sm12-110 and sm10-57 every block breaks as
  printed (at 0.4 alone, 8 of their 10 blocks with text did not: "attach them / to" for "attach / them to").
- The blocks stack up from the GX banner: the last baseline (a line of text or a name alone) 12 px over the banner's
  top (23 prints), 66 px from a block's last baseline to the next name (52 of 69 gaps measured; 12 prints set 49-58),
  72 from a name alone. A stack that would reach over y 400 is set smaller. The print's own body size is read off it
  and kept (133 of 159 prints set 26.3, the rest 23.5-25.6).
- The GX attack: its icons in the banner (no white ring), 28.5 px under its top; its name the attack names' face
  leant 0.2, white, baseline 44.75 px under the top, the banner's white GX logo 6 px after it (both lifted); a TAG TEAM's
  "+" after its icons; its damage white. Its text in blue (6, 93, 173) under the banner in Gill Sans Medium at the
  print's own size and breaks (`Printed.gx_set`): the text set again at every size from 20 to 26.25 px (a quarter px
  apart) and every squeeze, each compared line by line with the print's letters (normalised cross-correlation, blurred;
  the letters are the dark pixels the white keyline encloses: the art's dark edge round the keyline, which "dark near
  white" also holds on dark art, made larger letters fit better). On the 558 GX prints: 269 at the body's size
  (26.25), most of the rest 25-26, long texts down to 20 (sm10-163's four lines: 22.25); 369 break at full spacing
  (squeeze 1.0). Its lines 28.6 px apart at the body's size (in proportion below it; closed up to 0.91 of that to end
  above y 872, as the prints set four small lines). An edited text is set at the print's size and squeeze, broken
  tighter (to 0.4) and then smaller only if it would not end above y 872, a word alone on the last line taken up by a
  tighter break; one shorter than the print's (fewer lines at its size) set larger, as large as fits in the print's
  count of lines (sm5-63's 20 px for three lines made one sentence). The GX reminder in Medium Italic at 0.715 of the
  text's size with the blue GX logo (lifted, its keyline round it). (Until 2026-12-08 every edited GX text was set at
  24.6 px and squeezed to 0.4: sm10-140's "up to 5 cards" made 3 came out smaller and on two crammed lines.)
- Weakness row: Sun & Moon's small icons (x 138, 350; retreat from x 560 every 29.5 px), the values in the prints' own
  glyphs (×2, -20; other figures in Gill Sans where Scarlet & Violet sets them, moved to the GX row). Every card's
  resistance is -30 (`tcg.RESISTANCE_DEFAULT`; the editor page fills in -30 for a GX too), and the prints show their
  era's -20: an edit is set against the print's own values (`gxedit.as_printed`, from `tcg.as_printed`), so a GX
  card's resistance is set again at -30 whether it was edited to -30 or left alone, and kept as printed only when set
  back to -20. (Until 2026-12-09 it was set against tcg.card's -30, so a -30 that kept the printed type left the
  print's -20 on the card.)

Taking off (`gxedit.Printed`): the original is set again by the same composers and each piece moved onto the print, as
`modern.moves_as_printed` moves an ex's blocks: each block up or down to where the print's ink lies under it (231 of
290 blocks within 3 px, the rest where a print sets its gap tighter: sm11-79's Ability lies 11 px lower), the GX
text's size and place read off the print's own lines. What comes off is the print's letters as Sun & Moon prints them,
dark (black, blue, red) strokes keyed in white, each with its keyline (`gx.strokes`), on the rows those blocks and the
print's own lines of text lie on (a line broken or spaced otherwise than the composers' is taken whole), the cost
icons found on their slots and the Ability badges; the art between the letters stays for LaMa to go on from. The
name's letters are taken off the name bar, not the Stage tab or "Evolves from" line, with the GX logo. The banner's
content (icons, white name and logo, damage, plus) is set back to the banner as the prints show it without
(`banner_template`: per pixel the median of the prints printing nothing there, twice; moved onto the card's banner and
shaded as it is round the hole); a GX attack taken off (or renamed without GX) takes the banner off: the card's border
filled down its columns first (LaMa, rebuilding the art beside it, carried the banner's dark navy end on otherwise), then
LaMa over the art and every letter of the GX attack's text (a print may wrap its reminder onto a line the composers'
does not: sm12-110's "a game.)"); the blocks above stack down to where the card's text ended, the last baseline at
y 838 (`NO_GX_LAST`: the GX attack's text's last baseline on 126 of the 128 prints, median 837, quartiles 814 and 838),
not on the weakness row (878). The weakness row is filled along its
rows (`modern.fill_band`). Cleanups are cached per print and edit (`art/gxedit-v<N>-...`); the lifted pieces under
`assets/gxedit-v<N>/` (a few minutes on first use). Full art, rainbow and Shiny Vault GX print the same text and
banner, and are edited the same way.

Known limits: what LaMa rebuilds under a block taken off is softer than the art round it (a GX's text lies over busy
art); a stack set again lies where the composers set it (66 px gaps), not where a print set it tighter; a TAG TEAM's
new name is set on one line (the prints set some on two); the GX attack's text lies a px or two off the print's
(its reminder's GX logo a little wider); some Sun & Moon base set prints set the reminder larger (sm1-15), or on a
line of its own (sm1-110), which the composers do not; finding a print's GX text size takes about a second (once per print and server).
Tests: `tests/test_gxedit.py` (the Prints ones need SVRESTYLE_TCGLIVE).

A regular GX frame prints its type in three places, measured on the 128 regular GX prints of sm1-sm12, Shining Legends,
Dragon Majesty and Hidden Fates (`gxprint.SOURCES`, their TCG Live scans):
- the name bar (y 29 to about 95): the type's colour and grain over the art, which shows through a little (opacity,
  row by row: 1 - the prints' spread there over the art's own; about 0.9 in the bar, fading out from y 95 to 120);
- the type icon at its right end (a disc, r 24, at x 669, y 62);
- the band under the weakness row (y 910-1000) round the rule box and the footer: opaque, the type's own texture;
  the footer's words are dark on every type but Darkness (white), the set symbol (white disc) and star (white) alike.

Each type's template (`gxprint.template`) is what most of its prints show per pixel; under the name, the HP and the
footer, where most prints have letters, the prints without letters there next to what was found round it (grown
inwards); what no print shows (the first letters of every name, the HP's digits) is filled by LaMa; the bar's core is
then smoothed along its rows (median over 41 px, the template's own grain put back) to drop the Pokemon reaching over
the bar on many prints. The GX logo is found by matching and left out. A type change (`gxprint.retype`) splits every
bar and band pixel into the template under it and what is printed over it (how far it lies from the template towards
the nearest pixel that is all print: letters, the logo, the art over the bar, the frame's pieces), and moves the
template part to the new type's: in the bar by the templates' difference (below the bar's core, that row's difference
times the opacity), in the band to the new type's texture plus the card's own shading. A colour of the old type's bar
or band (its palette, from its prints) counts as the bar or band. The icon is replaced by the new type's (found within
4 px). To or from Darkness the footer's words take the other ink, read by luminance; the symbol and the star stay.
The BASIC / STAGE tab, a Stage card's strip and portrait box, and a TAG TEAM's yellow pieces, banner and rule box are
the same on every card that has them (`tab`, `stage_pieces`, `tag_pieces`) and are kept.

Prints in another frame are not recoloured (`gxprint.fits`: the band above the illustrator, blurred, more than 30
from the type's template): full art, rainbow, gold and Shiny Vault GX (70 and more), the few on a flat band (Ultra
Beasts' red rule box: sm3-136, sm3.5-29, sm5-142, sm5-144, sm6-122), and promos from pokemontcg.io, which do not line
up with the templates. Their frame carries no type colour: a type change swaps the name bar's icon alone
(`gxprint.swap_icon`, card flag `recolour` false; the icon sits within 4 px of x 669, y 62 on all 587 GX prints, gold
ones too, which print the type's own colours). Known limits: where the art reaching over
the bar is the bar's own colours (Charizard-GX's orange wing on the Fire bar), part of it is taken for the bar and
recoloured; the art seen through the bar keeps a trace of the old colour along the bar's lower fade.
Templates are built on first use from the TCG Live scans (about three minutes) and cached under
`assets/gxprint-v<N>/`. Tests: `tests/test_gxprint.py` (the Retype ones need SVRESTYLE_TCGLIVE).

#### Its Stage (`gxstage.py`)

Every Sun & Moon print (GX or not; regular, full art, rainbow, Shiny Vault) sets the same Stage pieces in the same
place: the tab (BASIC / STAGE 1 / STAGE 2), and on a Stage card the octagon (a silver bevel round a light, vertically
striped disc the pre-evolution stands on) and the "Evolves from" strip, its end cut by one slanted stripe on a Stage 1,
two on a Stage 2. On the 209 Stage GX prints of the sm sets every one lies within a level or two of their median and
none is shifted (three pokemontcg.io promo scans are 1 px off). The pieces are lifted from `gxprint.SOURCES` by stage
(58 Basic, 43 Stage 1, 27 Stage 2, TCGdex's stage): what the Stage prints agree on and the Basic ones do not show, the
octagon and strip each the convex hull of it, their edge as soft as the prints' spread says; the disc as most prints
show it round their portraits (one print per portrait: the many Eevee would outvote it), inset 7 px from the octagon's
edge; the strip's ground under its words the median of the prints whose own letters leave each pixel bare, what every
print covers ("Evolves from") filled along its rows; the drop shadow the octagon and strip cast down and right (a dark
line 1-2 px out, a short soft tail) from the Stage prints' median luminance over the Basic ones'. Gold prints (Ultra
Prism's Lunala and Solgaleo, Hidden Fates' and Dragon Majesty's gold, 9 in all) print the pieces gold: the silver
pieces are recoloured by what the print's own tab makes of the silver one (luminance to colour); the figure keeps its
colours and the line stays black, as on sm5-172.

The "Evolves from" line is Segoe UI Semibold Italic 14.25 px at 1.085 width from x 128.1 on baseline 111 (fitted on 10
prints' whole lines, Eevee to Unidentified Fossil; best of Gill Sans Bold / Medium / Heavy Italic, Segoe UI Italic /
Bold Italic, Calibri), black; on held-out prints its ink starts and ends within 2 px of theirs. A portrait is lifted
whole from a Sun & Moon card evolving from the Pokemon (main sets first; its octagon checked against the pieces, within
2 px), from a named card (Portrait from card: a Sun & Moon Stage card's octagon, any other card's portrait or art on
the disc), else the Pokemon's HOME render (then its official artwork) on the disc, its longer side 0.82 of it.

What changes, only where the edits change it: a Basic made a Stage card takes the pieces whole and their shadow; a Stage
1 made Stage 2 (or back) its tab and the strip's end; a new "Evolves from" name the strip's words (cleared, set again)
and the portrait. A Stage card made Basic loses its octagon, strip and shadow: LaMa rebuilds the art and name bar under
them at half size (full size it fills a hole this big with a grey smear), the card's frame they covered set as the
Basic prints show it, then the BASIC tab. A TAG TEAM stays Basic (its banner is where the strip goes); the editor
offers Basic, Stage 1 and Stage 2 (no Mega or Tera on a GX). The export writes the stage and evolveFrom as edited.
Holofoil: each GX foil sets the pieces alike on every print (8 prints of each foil and stage): SunLava (regular) leaves
the tab dark, its letters and the outlines lit; SunPillar (full art) and Rainbow light them, outlines grey; on every
foil the disc is lit and its figure cut out, and the full arts' etches black out the octagon. Pieces set again take
their foil's pattern (`gxstage.foil_pieces`: the median of `FOIL_REFS`, the disc their 90th percentile), the new
figure cut out; pieces taken off are rebuilt on the plate and etch as the words are. Assets under
`assets/gxstage-v<N>/` (a minute on first use); erased cards under `art/gxstage-v<N>-...`.

Known limits: Segoe's italic "f" has a short descender the print's has not; a name's letters can fall a pixel or two
off where the print sets them (it spaces some names its own way); what LaMa rebuilds under a removed octagon is softer
than the art round it; a portrait drawn from a HOME render is a little plainer than the prints' inked figures; the
three promo scans 1 px off get their pieces 1 px off. Tests: `tests/test_gxstage.py` (the Prints ones need
SVRESTYLE_TCGLIVE and SVRESTYLE_FONTS).

#### Fan-made cards (`fancards.py`)

Cards no company printed, drawn by fans on a real card's layout, are added like a set TCGdex lacks: set `fan`
("Fan-made", listed after every real set in the search and the set filter), each card's record on `fancards.CARDS` as
TCGdex would give it (words read off its image by hand), its image's URL and SHA-256 on `fancards.IMAGES` (fetched once
into `<cache>/fan-scans/`, resized to 733x1024, the printed corners' alpha). So far: RushforTacos's Thanos & Mewtwo-GX,
`fan-54` (a TAG TEAM on the Unified Minds layout). A fan-made GX loads as a GX kept as printed and every edit above
works on it; where its layout is the fan's own the editor reads it off the image: the GX banner where it is drawn
(`gx.find_banner`: Thanos & Mewtwo's is 10 px higher than the prints'), the TAG TEAM GX logo at the size drawn (tried at
0.9-1.1 when it matches the prints' size below 0.85: this one is 95 %), the Retreat circles where printed (found within
12 px of the composers' places; a kept circle is left out of what is taken off and of what the fill samples, as a
fan's touch). Its frame is the fan's colours, so a type change swaps the name-bar icon only; its text is broken by
Gill Sans's widths, not matched to the fan's narrower font's breaks. TCG Live has no printing of it: no holofoil, as
`tcg.ALT_PRINTS` (`tcg.own_print`). Tests: `tests/test_fancards.py`.

### Pokemon VMAX kept as printed (`vmaxedit.py`, the editor's)

The editor shows a Pokemon VMAX as printed (layout `vmax`, badge "Pokémon VMAX, kept as printed") and edits it on its
print as a Pokemon-GX is edited (above): its name and HP, its type, abilities, attacks (cost, name, damage, text),
weakness, resistance and retreat; no Stage pieces, rule or second type. Only what an edit changes is taken off and set
again; an unedited VMAX is its scan. Its VMAX stage box, "Evolves from ... V" strip, Gigantamax / Dynamax tag, Strike
stamp, VMAX rule and footer stay as printed (the strip keeps naming the printed V when the name changes). A type change
swaps the name bar's type icon only: a VMAX's art carries no type colour (Fairy, which no VMAX prints, takes the Sun &
Moon GX icon). No holofoil is made for it yet (asked for, the editor says so and renders the card without). The export
keeps it a VMAX: "Umbreon VMAX", suffix VMAX, the print's rarity, stage `Stage1` evolving from "Umbreon V" (the
custom-set schema has no VMAX stage; the simulator matches "X VMAX" to "X V" by name and gives three Prize cards for a
name ending VMAX). "Follow the type" is refused, as for a GX.

Every VMAX prints its text on one template (regular Holo Rare VMAX, promos, Shining Fates' Shiny Vault, Crown Zenith,
rainbow and alternate-art Secret Rares). Measured on the 81 regular prints of swsh1 to swsh12.5 in the TCG Live extract
(`vmaxedit.SOURCES`):
- Name: Gill Sans Bold 50.5 px at 0.88 width, pen at x 139.5 on baseline 78.5, black in a white keyline; the print's
  own VMAX logo (lifted where every print agrees) on row 30, its box 2.5 px after the name's pen end (median of 103
  prints, +-3 with the letters' side bearings). A name is set narrower to end by x 403.5 (the longest prints'); a
  regional or form prefix ("Galarian", "Single Strike", "Ice Rider") at 0.6 the size and 0.72 width, 6 px before it.
- HP: white figures and label in a dark keyline (the reverse of a GX's), the prints' own lifted glyphs. VMAX prints
  only HP 300 to 340 (figures 0 to 4): an HP with another figure is set in GillSans Condensed Bold 64 px at 0.89 width
  (F1 0.85 on the lifted "330"), the print's label 4 px before it.
- Abilities and attacks: set by gxedit's composers, which land on VMAX prints as well as on GX prints (median 0.48
  both): the names GillSans Condensed Bold 41 at 0.885 from x 236.3; the damage in the Scarlet & Violet figures; the
  text Gill Sans Medium 26.3 px from x 58, 617 wide, justified, lines 28.6 px apart. What differs, measured the same
  way on both: cost icons 44 px apart from x 72 (GX: 40.7 from 70.7), centred 16.8 px over the name's baseline; past a
  five-icon cost the names start at x 280; the first line of text 34.8 px under its name (GX 34.25); 65 px from a
  block's last baseline to the next name (67 from a name alone). The stack's last baseline lies 12 px over y 863. The
  Ability badge is the prints' red pill (their median), its name red (148, 16, 16).
- Weakness row: white words on a black bar; type icons at x 127.5 and 319.5, Retreat circles 28 px apart from x 540.5,
  all on row 895.5; the values (x2, -30) in the prints' own white glyphs. A value they never print in Gill Sans Bold.
  What an edit takes off the row is filled along each pixel row from either side, past the print beside it
  (`fill_rows`: a Retreat circle kept next to one taken off; Shining Fates prints its circles a px or two lower).
- Type icon: centred at (669.5, 61.5), each type's the median of its prints' icons.

### Pokemon V kept a V (`vedit.py`, the editor's)

A Pokemon V is restyled as a Scarlet & Violet ex unless its "Keep it a Pokémon V" switch is on (edit `"keep_v"`,
offered on every English V: `compose.read_card` gives it off). On, `edit.apply` hands the card to `vedit.read_card`
and the editor edits it on its own print as a VMAX is edited (its layout `v`, badge "Pokémon V, kept as printed"): its
name and HP, type, abilities, attacks, weakness, resistance and retreat, and its Stage (Basic, Stage 1 or 2, what it
evolves from, its portrait: below); what the ex restyle alone sets (second type, Mega rule, illustrator; a Mega or Tera
Stage reads as Basic) stays in the edits for when the switch goes off again, and is not set on the V. An unedited V is
its scan. Its V rule and footer stay as printed. The export keeps it a V: "Galarian Cursola V", suffix V, the print's
rarity, its stage (Basic, or Stage1 / Stage2 with its evolveFrom; the simulator gives a name ending V two Prize cards);
the ex's Mega or Tera stage is left out of the set's edits (the simulator would play custom.edits.stage 3 / 4 as its
homebrew Mega / Tera); a set pushed before the switch existed reads the same (`export._comparable`: `"keep_v": false`
is how every V was made then).

No Sword & Shield V prints a Stage, so a V at Stage 1 or 2 is set as the regular Sword & Shield Stage cards set theirs
(`vstage.py`, measured on 160 regular Stage 1 and Stage 2 prints of swsh1 to swsh7, which share the V's frame round the
name bar): the tab's silver pill (the same as the BASIC one, in the same place to the px) lettered STAGE1 or STAGE2;
under it the rounded silver portrait box, taken whole from a Sword & Shield print evolving from the same Pokemon (any
the user names, else the newest regular one in the TCG Live extract), else the Pokemon's HOME render (or official
artwork) set in the prints' empty box; and the "Evolves from" strip (the prints' median with its words taken out), its
words Gill Sans Bold Italic 18.5 px at 0.96 width from x 129, set 3 px lower than on a regular card (a V's band ends 3
px lower than their name bar). The pieces are laid over the print; on the holofoil they are cut out of the plate and
black on the etch (`vedit.FOIL_CUT`).

Every V prints its text on the VMAX's Sword & Shield template, so the blocks, the weakness row, the icons and the HP's
place are `vmaxedit.py`'s, the blocks spaced as the 226 regular Holo Rare V of swsh1 to swsh12.5 space them
(`vedit.GAPS`, `BOTTOM`: the first text line 34.6 px under its name, the last baseline at 850, 70 px from a text-less
attack to the next name). A V print squeezes a line to keep a word on it even where that saves no line, so its
paragraphs are broken as the best-fitting way in the print's lines (`vedit.Printed.pick_break`; a VMAX takes the
loosest). What is a V's own, measured on those prints:
- The name bar: on a regular print an opaque band of its type's colour (`band_templates`: each type's the median of
  its prints with their letters and logo left out; where every print has a letter, filled with the grain the bands
  share, the same texture on every type). Name: Gill Sans Bold 48.5 px at 0.915 width, pen at x 139 on baseline 77.5
  (F1 0.87 on 30 prints), black (33, 28, 33) without a keyline on a regular band, white on a Darkness one, black in a
  white keyline over a full art; a prefix at 0.62 the size, 0.81 width ("Galarian", "Hisuian", "Alolan"), a two-word
  one narrower as each prints it ("Single Strike" 0.653, "Origin Forme" 0.76), 6 px before the name.
- The V logo: the prints' median where they agree (its shape their grey and black pixels: the band round it is a
  different colour on each), found on a print by matching its own pixels (rms 18-41 on V prints, 97 and more on cards
  without one), its box 4 px before the name's pen end.
- HP: white figures on the bar's black end, lifted off the V prints (every figure 0-9; the rare ones from the full
  arts and promos of `HP_EXTRA`). The type icon where a VMAX's is (to the half px), each type's the median of its V
  prints' icons.

A type change on a regular print (its band within 9 levels of its type's template; 74 of 76 prints need no shift to
match it, the rest 1 px) recolours the band: every band pixel moves by the difference of the two types' templates, so
the print's own grain and shading stay; the name's letters and the logo's rim are unmixed from the old band (each
pixel's share of ink) and set on the new one, the letters in the new type's ink (white on Darkness, black from it); a
px-wide highlight along the band's rim, sharper on the print than on its template, carries over within 12 levels.
A full art, alternate art, Shiny Vault or Secret Rare, whose band shows the art or a foil, swaps its type icon alone.
A new name on a regular print comes off its band, filled with the band again (the type's template and the print's
shading), and is set in the band's ink; on the other prints it comes off keyed in white and LaMa rebuilds the art
(the logo with 3 px round it: its soft rim, left in, guides LaMa into a ghost of it). The holofoil is the print's own
TCG Live plate and etch, edited as a VMAX's (`foil.build_vmax(..., editor=vedit)`: SunPillar on the regular, full art
and promo prints, SWSecret on the Secret Rares). Assets under `assets/vedit-v<N>/` (a minute on first use); cleaned
prints under `art/vedit-v<N>-...`.

Known limits: a two-word prefix TCGdex names that no regular V prints is set at 0.70 width; Fairy, which no V prints,
takes the Sun & Moon GX icon and keeps the band's colour (a warning says so); what LaMa rebuilds under a full art's
name is softer than the art round it. Tests: `tests/test_vedit.py` (the Prints ones need SVRESTYLE_TCGLIVE and
SVRESTYLE_FONTS).

### Pokemon-GX restyled as ex (`gx.py`, the command line's)

A Pokemon-GX is restyled as a Scarlet & Violet ex like a V: its art is cleaned of the GX frame and set on the ex frame
of its type. Every Sun & Moon GX prints the same frame (measured as the per-pixel spread of the 172 regular GX and TAG
TEAM prints): art at x 28-703, y 28-877, then the weakness bar and a band of the type holding the rule box and footer,
all masked with the name, HP, Stage pieces and border. The GX attack's banner sits at a fixed height (y 722; a TAG
TEAM's at 693), found by matching the banner those prints show and masked across the card. The text above it is found
as its letters: dark (the GX attack's blue, an Ultra Beast's red) with a white keyline, row by row, only from the card's
first block down - the blocks stack up from the banner, so the first block is found by its anchor (cost icons on the
first slot, the red Ability badge; only as many as the card has, lowest first) and a block that shows none is allowed
for by estimate. Only the letters are masked, not their lines' boxes: a stroke's ink within 3 px of its white keyline,
the keyline within 3 px of the ink, closed counters, 1 px more; the Ability badge as its pill, cost icons as their
circles. The art between letters and lines stays for LaMa to go on from (masking whole text boxes left the text
area a blurred smear: GX text sits on busy art, a V's on its type gradient). LaMa rebuilds what is masked (cached
as `art/gx-v<N>-<id>.png`); the GX banner and the bottom band, opaque on the print, stay the softest parts.

- Name: TCGdex's "Tapu Lele GX" / "Guzzlord-GX" becomes "Tapu Lele ex". A TAG TEAM's names are set smaller before
  they are squeezed narrower (down to three quarters of the size, then a warning).
- Stage: TCGdex gives most GX no stage, only what they evolve from: a GX is Stage 1 when that Pokemon's cards are
  Basic (a fossil Item counts as one), Stage 2 when they evolve themselves. A Stage GX gets the modern Stage pieces;
  its portrait is the Scarlet & Violet / Mega Evolution one of what it evolves from, else its own old portrait (the
  box where the Sun & Moon regular cards print it), moved into the ring.
- The GX attack is left off (`compose.read_card`; kept aside as `gx_attacks`): no Gen 9 card has one, and without it
  the text takes the window an ex card's does - all 172 regular prints fit the Mega ex layout as printed (171 at full
  text size, one at 0.95) and the Scarlet & Violet one (166 at full size). The changelog notes it ("GX attack left
  off: ..."). Mewtwo & Mew-GX, whose only attack is its GX attack, keeps its Ability alone.
- TAG TEAM: its TAG TEAM banner is taken off with the rest and set again under the name bar (each frame where its
  under-bar leaves room: `gx.put_banner`), as an Ultra Beast's banner stays on the art; its rule box says "takes 3
  Prize cards". The custom-set export gives it `subtypes: ["ex", "TAG TEAM"]`, which the simulator counts three Prize
  cards for.
- Style (`--style`, the editor's "Style"; a GX defaults to `mega`):
  - `mega`: the Mega Evolution era's Mega ex frame (`compose.mega_card` -> `megaex.compose_card(..., badge=False,
    rule=("ex", prizes), clean=True)`): no "Mega-Evolved form of" badge (the under-bar and hairline the Mega Evolution
    sets' other ex print there instead: `megaclean.underbar`), its rule box re-lettered as the Pokemon ex rule
    (`exrule.py`: "Pokemon ex rule" / "When your Pokemon ex / is Knocked Out, your opponent takes 2 Prize cards.",
    lifted off those sets' own ex - me02 Oricorio ex and the like, 18 prints - in the frame's own inks, the Mega box's
    words taken off within each run's ground only; a TAG TEAM's "2" swapped for the Mega box's own "3"), and the
    frame made clean (`megaclean.py`, below). No holofoil is made for it yet.
  - `panel`: the Scarlet & Violet ex frame with the type's translucent panel the SV ex prints have (`frame.sv_panel`).
  - `hybrid`: the Scarlet & Violet ex frame, white keylined text over the art (a V's default).
  - `border`: the GX kept as printed, only its border made the Mega Evolution card's (below).
- An attack name that would run into its damage is set narrower (to 0.62 width), as on the ex prints.
- Footer: Double Rare, the set's code and number as Mega Evolution cards print them (promos SM60, Shiny Vault
  SV49/SV94 with Hidden Fates' code), no regulation mark (Sun & Moon printed none).
- Holofoil (Scarlet & Violet styles): Scarlet & Violet ex foil over the GX's own plate, moved and filled as the art is.
- Refused: Classic Collection reprints (cel25cc, 30th-c).
- Full art, rainbow and Shiny Vault GX print the same layout and convert too (their art is the textured one).
- `--style border` (editor: "GX as printed, Mega Evolution border"): no LaMa, nothing re-set: the GX print is kept
  as it is and only its border is made the Mega Evolution card's plain silver (`gx.reborder`, from
  `meframe.template`), its chamfered inner corners filled with that silver, the STAGE tab's left end kept. Edits are
  not shown (warned), no holofoil is re-made, and the custom-set export keeps it a GX ("Charizard GX", suffix GX or
  TAG TEAM-GX, its GX attack too: the simulator plays its GX rule).

#### The Mega ex frame made clean (`megaclean.py`)

`megaex.frame_of` reads the frame off the Mega ex Double Rares per pixel, where they agree; their splashes and own
words cover much of it, so it left smears where the names were, blotches in the HP area, splash colours in the band,
the border and the window bar, holes on types with few prints (Lightning). For a card set on it whole, the parts are
made again from what the 57 prints show of them:
- name bar, HP area, glitter band and the strip left of the panel: where each lies (the band: what the prints' white
  plates leave dark, the pixels every type prints alike left out; the bar: `megaretype.bar_alpha`, edges evened), a
  smooth field per type and part (a penalised tensor spline fitted to every print pixel that shows the part, splashes
  trimmed), its grain made (noise at the prints' measured fine and coarse spread; the HP area is a smooth tint, no
  grain). Fairy is Psychic's in Fairy's colours. The name-bar icon stays the prints' own.
- pieces under the prints' names (the swoosh's foot, under long names' logos): the median of the prints that leave
  them uncovered.
- border: the median of the prints showing it grey (per layout: a Basic's shows no Stage ring), smoothed.
- the lower edge under the name bar: as the prints have it, column by column (the frame to the last row they agree
  on, its straight runs made one row), with the drop shadow they print under it.
- the window bar: its body one colour per row along its length; its two ends (the rounded left, the slanted right) as
  one real print each has them (the sharp print nearest the value most prints agree on), their outline snapped to
  the bar's straight edges; it ends at row 518 and the panel starts under it (row 519) in its drop shadow (38, 32, 25,
  18, 11, 6, 3, 2 % black, measured on 1564 columns of 57 prints).
- the weakness row's upper rule: its top row the panel's (the prints' splashes left red dashes there), the band
  wrapping round its right end.
Assets: `<cache>/megaclean-v<N>/` (fits, frames per type, layout, printing and badge). Build them with the TCG Live
extract set (the white plates tell the band); they serve without it afterwards.

### XY Mega Evolution Pokemon-EX restyled as Mega ex (`xymega.py`)

An XY "M ... EX" card (TCGdex stage MEGA: XY to Steam Siege, Generations, the XY promos; 72 prints) becomes a
Mega Evolution era Mega ex. Every one of them is a 5ban Graphics illustration over the whole card with the XY frame laid
on it (measured as the per-pixel spread of the prints), as the Mega ex Double Rare is, so the illustration is kept
whole, in its place, and set on the Mega ex frame (`megaex.compose_card`, clean, the Mega badge on):
- What XY lays on it is taken off and rebuilt by LaMa (cached as `art/xymega-v<N>-<id>.png`): the name bar, MEGA tab,
  gold portrait disc and its silver piece and the "Evolves from" strip (rows 0-122, the top left to x 150, y 210); an
  Ancient Trait's band under the strip (to row 175, Roaring Skies and Ancient Origins); the Mega Evolution rule's window
  bar and box (rows 548-702 where most prints set it, 22 px lower on the Ancient Trait cards: found by matching the box
  every print shows alike, built from 21 prints); the attacks between that box and the bottom; the bottom from row 855
  (weakness row, Pokemon-EX rule box, footer). The attacks are found as their letters: dark ones (white on Darkness
  and Dragon, whose panels are dark), thinner than the art's shapes, in rows of text; a line of dark text is masked as
  its box (the light glow round XY's letters, left alone, came out of LaMa as rows of letter-shaped smudges), white
  text as its strokes (the stars of a dark panel run its lines together); the cost icons as circles on their slots;
  only as many lines as the card's text runs to, and any further one holding letter-sized marks enough.
- The art reaching over the XY frame (5ban's illustrations do here and there) goes with it, and the glow XY sets
  behind its attacks stays: no print shows the art under it.
- Style (`--style`, the editor's "ex layout"): `hybrid`, the default, is the two frames together: the Mega ex frame's
  top and bottom (name bar, badge, Stage pieces, weakness row, rule box, footer) with XY's own attack window between:
  its silver window bar put back as printed (rows 548-599 of the print over the cleaned art) and the glow of the
  type's colour under it, the Mega Evolution rule box gone from it, the attacks centred in it (`xymega.window_layout`,
  rows 614-862) in XY's own ink for its glow (dark; white with a dark keyline on Darkness and Dragon). The Mega ex
  frame's own window bar, panel and the glitter strip beside the panel are left off. `panel`: the Mega ex Double Rare's
  window bar and translucent type panel over the art (over XY's glow it leaves the lower half a flat wash). The user's
  calls (2026-11-17): the panel "way too empty"; a hybrid with XY's window taken off too looked "like the attack window
  is just getting erased".
- Name: "Mega <Name> ex"; Mega Charizard and Mega Mewtwo with their X or Y (`xymega.FORMS`, by print: XY names both
  "M Charizard-EX"). Ancient Origins' Ancient Traits come from TCGdex without their names (`{title}`): put back
  (`xymega.TRAIT_NAMES`).
- Stage: the custom MEGA stage (the simulator's homebrew Mega: it evolves from the Pokemon it names, ends the turn and
  gives 2 Prize cards), evolving from the Pokemon-EX the print names ("Evolves from Charizard-EX"); the badge reads "The
  Mega-Evolved form of Charizard". The portrait is found as any other (the Pokemon's HOME render; "Portrait from card"
  set to the XY card's own id gives its gold disc's figure).
- Rules: XY's Mega Evolution rule is on (`mega_rule`: the Tera-style panel under the strip, labelled by the badge),
  and the rule box keeps the Mega Evolution ex rule with its "3" made "2" (`exrule.reletter(..., "mega", 2)`: the Pokemon
  ex rule's own "2", lifted off the Mega Evolution sets' other ex, set where the "3" stood). A card made Stage 1 or 2
  in the editor is a Mega ex as Gen 9 prints it: its rule box says 3. The custom-set export gives an XY Mega's record
  `custom.edits.stage` 3 even when it was not edited (`export.mega_default`): the simulator plays it at its MEGAHB stage.
- Ancient Traits (Δ Wild, Δ Evolution, θ Stop, θ Double, θ Max) are set where Gen 9 sets an Ability, without the
  Ability badge (they are no Abilities), the name in the colour XY printed its label in (Δ green, θ purple), its Greek
  letter in Segoe UI Bold (Gill Sans has none). The export keeps the letter in the name: the simulator tells a trait by
  it.
- Type: changes as a GX restyled as ex does (set on the new type's frame); Steam Siege's dual-type Megas (M Steelix-EX,
  M Gardevoir-EX) are set dual-type (`type2`, see Dual type). Fairy needs the TCG Live extract.
- Footer: Double Rare, the set's code and number (`013/106`, promos `XY168` after XYP), no regulation mark.
- No holofoil is made for it yet.
- Refused: Primal Reversion (Primal Kyogre-EX, Primal Groudon-EX: Gen 9 prints no Primal), Evolutions (`xy12`: its M
  Pokemon-EX print a retro layout of their own; M Slowbro-EX and M Pidgeot-EX are only there), Classic Collection.
- Limits: the Mega Evolution rule's box sits across the illustration's middle: LaMa rebuilds it from round about, so a
  katakana title or a shape crossing it comes out soft there.
Tests: `tests/test_xymega.py` (the render check: `SVRESTYLE_XYMEGA_GATE=1`).

### Stage: Basic, Stage 1, Stage 2, Mega

Every card in the editor (restyled ex, restyled Mega Evolution, edited in place) can be made Basic, Stage 1 or
Stage 2 (`stage.py`). A Stage card gets the modern pieces top left: the STAGE tab, the silver ring with the
pre-evolution's portrait, and the "Evolves from" strip (regular cards also the swoosh in the name bar); they sit at the
same place on every SV / ME card, regular and ex. The portrait is lifted whole from a SV / ME card TCGdex lists as
evolving from that Pokemon (they all print the same picture on the same disc); name a card id under "Portrait from
card" to choose: a SV / ME Stage card gives its portrait, any other card the middle of its art. Mega is a custom stage: the
Stage 1 pieces (ring, portrait, "Evolves from") with the tab reading MEGA, set in Verdana Bold widened and slanted
forward to match the printed BASIC / STAGE lettering (`verdanab.ttf`; without it Tahoma Bold, then Gill Sans Bold),
letter by letter with the printed tabs' 2 px gaps and centred where they centre theirs, on the card's own tab with its
lettering taken off. Tera is a custom stage set the same way, its tab reading TERA. When no SV / ME card evolves from the Pokemon (none does from a Stage 2, so a Mega Charizard ex
made to evolve from Charizard has none), the portrait is the Pokemon's Pokemon HOME render (PokeAPI): the prints'
portraits are those renders in the same poses, so it is set as they are (its canvas 0.9 of the disc wide, the figure
centred) and inked like them (a dark line round the figure and along its sharpest shading, colours a little richer
and deeper). After it come, in order: the XY "M ... EX" card of the Pokemon (the figure keyed off its gold disc), the
Pokemon's official artwork (PokeAPI), and the middle of one of its cards' art. A card made Basic
gets the BASIC tab and the pieces taken off (LaMa; the plain left border is blended top to bottom). A Stage card
keeps its own strip (Mega ex cards end it under their "Mega-Evolved form of" badge): only the old line is taken off.
Each of the strip's rows runs flat along its body, one picture on every print, so the line is filled with each row's
own shade read round its letters and past them (`modern.strip_body`), up to where the body ends (an ex card's slanted
end at x 390-416, a regular card's curl into its swoosh); the old line's window used to run on past a Trainer's
Pokémon's long line into the ex end's darker shading. Where a line runs onto the slanted end (Team Rocket's ex), the
end's edge is fitted where it shows and followed under the line, each row blended from body to end piece by the
edge's own profile (`modern.fill_slant`). The line is set like the print, which is not Gill Sans: Segoe UI Semibold
Italic widened and tightened matches its 2 px strokes (`seguisbi.ttf`, looked up in the fonts folder and the system
font folders; then Segoe UI Bold Italic, as first fitted, which reads bolder than the print; then Gill Sans Bold
Italic). An ex card's line is squeezed to end by x 396, before the slanted end, as the prints squeeze Team Rocket's
lines. Only the tab's
lettering is swapped, so each card keeps its own tab and border. On the holofoil plates the ring and strip take the
SV ex frame's silver value on ex cards and are left out elsewhere; the portrait, lettering and "Evolves from" line
are cut out.

### Mega Evolution rule

Tick "Mega Evolution rule" in the editor (edit field `mega_rule`) and any Pokemon card - a Mega ex print, a card made
Mega, a restyled card - carries the rule every XY "M ... EX" card printed in a box of its own: "When 1 of your Pokémon
becomes a Mega Evolution Pokémon, your turn ends." It is set the way Gen 9 sets a rule about how a card plays
(`megarule.py`). Gen 9 keeps prize rules (ex, Mega ex) in the box at the bottom right and hangs Tera's rule under the
name bar, over the art: a pearl panel with an iridescent rim under the "Evolves from" strip, labelled by a tab on the
bar above it (Charizard ex sv03-125; Teal Mask Ogerpon ex sv06-025 shows the same place on a Basic). Mega Evolution
prints its Mega mark at that place, the "The Mega-Evolved form of ..." badge, so the Mega rule is that panel with the
badge as its label: the badge sits on the panel's top-right corner, the rule's first line beside it and its second
under it, the way the bottom rule box sets its first line beside its pill.

- Panel: fitted on Tera's: hung from the strip (y 117.5-166), left end rounded and clear of the portrait ring (the
  ring stays on top of it), right end leaning like the strip's and tucked under the badge's lobe, as long as its two
  lines (the rule is shorter than Tera's, which fills the width). Text Gill Sans Bold at Tera's size and line places.
- Colours: its rim takes the badge lettering's colours (pink, violet, blue, green) laid along its own length, its
  pearl body a tenth of the badge's band; both are read off the card's own badge, so a Mega Hyper Rare's is gold.
- Badge: a Mega ex print (every rarity and promo prints it) keeps its own, on top of the panel. Any other card gets
  one rebuilt from 16 Mega ex Double Rares of me01 and me02: their median (`prepare` builds it), its lettering taken off
  the band (the band's colour along x times its shading down y), "The Mega-Evolved form of", which every print sets
  alike, put back as printed, and the Pokemon's name set in Gill Sans Heavy Italic, white with an outline in the
  lettering's colours: what a card made Mega evolves from, else its name without "Mega". A card that is not a Mega
  gets "Mega Evolution rule" on the badge instead.

Nothing under it is taken off or moved: abilities and attacks keep their places (a print edited in place keeps its
own). The holofoil plates leave the panel and a rebuilt badge out; a printed badge keeps its foil. The simulator does
not read the rule: a card exported with it plays as it did.

### Type

A regular Pokemon (one Prize: no ex, V or other rule), a Pokemon V or GX restyled as ex, a Mega Evolution ex, a
Scarlet & Violet ex (a Tera ex too) and a Black White Rare (its icon alone, above) can change type in the editor. A
card restyled as a Mega Evolution card or as ex is simply set on the new type's frame; a Mega ex or Scarlet & Violet ex is recoloured on its own print (below). A V's art keeps the
V frame's type gradient behind its text, so a V made another type has that gradient moved to the new type's colour
(`swsh.retint`): the frame lays its type's colour over
the art from none at y 721 to all of it at the weakness row's band (y 876), straight in between, measured on the 226
regular V prints in the TCG Live extract (each type's colour is its prints' at the bottom; Fairy's is Psychic's in
Fairy's colours).

Attack costs, weakness and resistance stay as they are when the type changes. "Follow the type" (beside the type) sets
them as the new type's cards print them (`follow.py`): the card's own type's Energy in its costs and effect text becomes
the new type's, and it takes the weakness and resistance most of that type's cards print (the Mega ex Double Rares' for
a Mega ex, the Mega Evolution regular cards' for the rest), its weakness keeping the card's own value. Dragon pays with
other types' Energy: a card made Dragon keeps its costs and prints no weakness, and a Dragon card made another type
pays that type's for every coloured Energy. Each click starts from the card as printed, so changing type again maps
the printed costs, not the last ones.

Energy and damage alone changing (costs, `{X}` in effect text, an attack's damage, whatever the reason) keep the
print of a Scarlet & Violet or Mega Evolution card (`inplace.py`): each printed cost icon of a type that changes is
found in the cost column and covered with the new type's at the same place and size (the old one filled from round it
first: its rim reaches half a pixel past the sprite's, and would ring the new one); each printed symbol in the text is
found by our symbol's shape on the print's ink, filled, and set again in the block's own ink; every attack's printed
damage is found by its figures in the attacks' order down the card (a "30" also matches the end of a "130" below
it), and a changed one rebuilt by LaMa round it and set again at its right edge and baseline. Setting the block again
would wipe a full art's picture under the words. A print on which not all of it is found is set again as before. An
outlined print's keyline (full art) is as wide as the print's own, measured ring by ring round its glyphs.

**Mega ex** (`megaretype.py`; needs the TCG Live extract: the white plates tell the panel, the glitter and what lies
over them apart). Measured on every Mega ex Double Rare of me01 to me05 and the promos printed on their frame:
- the name bar is opaque, one gradient per type, the same on each of its cards: the bar under the card's own print is
  moved from the card's own bar (fitted smooth from its print-free pixels) to the new type's (fitted on the type's
  cards whose bars agree); a pixel's share of bar against the frame's silver pieces is measured per layout and, along
  the pieces' edges, per card. The name and ex logo are yellow on every type; the HP dark, white on Darkness;
- the text panel is the type's colour multiplied over the faded art, the same top colour on each of a type's cards: a
  change there is a ratio per channel, the words re-inked (white on Darkness, dark elsewhere). Darkness prints no red
  under its panel, so a Darkness card's art red is read from its green and blue (a table learnt on every other type's
  panels; about 13 levels off the print, and no better from the card's own art above the panel, which shows other
  colours than under it);
- the glitter frame (the strip left of the panel, the weakness row's band, the footer, a sliver by the portrait) is
  the type's own glitter texture: pixels in the old type's glitter colours take the new type's; the row's icons keep
  theirs;
- Ultra Rare and Special Illustration Rare frames (white lettering over the art) and the Mega Hyper Rare's gold carry
  no type colour: their name-bar icon changes, and a Mega Hyper Rare's etch, which carries the icon's symbol.

**Scarlet & Violet ex** (the same module; Double Rares of sv01 to sv10.5 and the non-Mega ex of me02 to me05): the
same name bar (its name and HP dark, white on Darkness; the ex logo the same on every type) and the same panel,
except for its tint: light streaks and sparkles lie over an SV ex's panel, so the top of its colours is near white on
every type, and the tint is read from the median of the type's panels instead (`PANEL_FADED`; spread under 15 levels a
type). The art under a panel can lean a hue over the whole of it (Dragapult ex's desert yellow): a ratio would keep the
lean, gold on Dragon but brown on Psychic, while a type's own cards lean little, so the panel's broad colour (60 px
smooth) keeps a quarter of its lean off the new type's panel colour, its light and its detail whole (`megaretype._cast`). Below the panel, round the weakness row, the rule box and the footer, and in the strips beside it, is no glitter
but a band: the type's colour, lighter or darker from place to place, with grain, and the card's own art reaching over
it. It is not the same pixels on each of a type's cards (the sets render it up to some 20 levels apart, and art runs
over it anywhere), so the print's own band colour is fitted from its pixels near the type's (the median of its cards
where they show band, smooth); a pixel it explains (within its grain) moves by the change of colour, its grain scaled
down to the new type's, and a shade of it (a shadow under the rule box) takes the same shade of the new colour; on
Darkness's dark band any darker shade is band, except on the frame's pieces made whole (the rule box with its letters,
closed and filled) and a pixel round them, whose dark letters and outline keep the print's. Light streaks over the band
are screened onto the new colour, as over the panel. The frame's pieces on the band (the rules, the rule box and its pill, the footer's boxes, and
their dark outline) are found where every type's cards agree and kept (not the weakness row's icon places, where every
card prints a retreat icon or two: a card with fewer has band there), as are the row's icons, art unlike the band, and
the footer's print: dark with a white keyline on every type (on Darkness told by the keyline, its letters being the
band's colour). The weakness row's words are re-inked when Darkness is involved. Its Ultra Rare, Special Illustration
Rare, Hyper Rare and Shiny Ultra Rare change their icon alone.

**Tera ex** (their Tera rule in a silver box under the name bar; the 65 Double Rares of sv01 to me02.5 measured) are
Scarlet & Violet ex with Tera crystals and light streaks over the art and the panel: the same frame (each type's panel
within the SV ex's spread of its tint), recoloured the same way; the rule box stays. The streaks are light screened
over the panel's colour, so they take the new panel's (`megaretype._lit`); Darkness prints them at about half the
light types' opacity (measured on the Tera Double Rares), so its white words stay legible over them (`LIT_DARK`). Words the plate does not tell from the art
(over a streak, a crystal, a splash) are found as the print's letters (in its own ink, read off the panel: some sets
print black, not the composers' dark grey) in lines of text and take the new ink too when
Darkness is involved (Mega ex too). A **Stellar Tera ex** (Stellar Crown on: a rainbow border down the card's sides)
has its own frame (`megaretype.STELLAR`): the Scarlet & Violet ex's bar, but a pearl strip behind the HP that is the
same on every type, the HP dark on it; a light crystal panel the same on every type, its words dark (Darkness too),
so panel and words stay; the Scarlet & Violet ex's band, with rainbow crystals over its sides. A Tera ex exported to
the simulator says it is one (`subtypes: ["ex", "Tera"]`: TCGdex has no field for it), so its rule plays on whatever
type it is. Ogerpon's masks ("Teal Mask" ...) are set as the prints set them, small before the name.

The holofoil follows: the white plate cuts re-inked white words out (to Darkness) or closes them (from it). Every
other edit then starts from the recoloured print, which is cached (`modern.cleaned` keys its LaMa cleanup on the print
itself). The etch of an ex whose abilities, attacks or weakness row are set again follows them too: the old icons'
etched rings and the Ability badge's pill go from where the print has them, the new ones get the card's own etch of
them (or Mega Dragonite ex's badge), on plain etch: not the art's etch that runs up to them. Words are never etched:
the etch cuts them out of the art's etch they run over, so the old words' holes in it close (where solid etch lies
either side of them) and the new words are cut out. An edited HP is etched again too: a Mega ex's etch etches it black
on a white box, so the old figures go and the new ones are etched.

**Regular Scarlet & Violet / Mega Evolution cards** keep their own print too
(`retype.py`): every regular card of a type prints the same frame (`meframe.template`), so what the card prints that
its type's frame does not (words, numbers, icons, the footer's boxes, the Stage pieces, a Trainer's medallion) is
found against its own background and set on the new type's frame. Words take the new type's ink, each pixel at its
share of ink (Darkness prints white, the others dark); everything else keeps its colours, its rim blended onto the new
ground by its contrast. Energy icons are found from the card's data (its costs matched in the cost column, the
weakness row's icons where the composers set them); the Ability badge and red Ability names by their red, the names
in a white keyline on a dark panel and none on a light one, as the Mega Evolution layout sets them. Silver parts
(border, Pokedex strip, the row's rules, the Stage tab) stay as printed. Attack costs, weakness and resistance are
left as they are ("Follow the type" changes them). With holofoil on, the reverse holo follows the ink:
TCG Live's plates cut white lettering out (Darkness) and run the foil through dark lettering (every other type),
so a card going to or from Darkness has its name, HP, text and the row's labels cut out, or filled with the foil
around them (`foil.lettering_cutouts`); energy symbols, the badge, the rules and the footer stay as printed.

Fit to the print: a Scarlet & Violet print sits up to a pixel off the Mega Evolution templates, so it is moved onto
its template first (matched on the borders and the row's rules) and back after, and each Stage piece is matched where
the print has it (a Scarlet & Violet swoosh sits a few pixels right). The background under the print is the old
template, shaded like the print round it. Energy icons are discs fitted to the print's own rim, covered whole (a
Colorless icon's white on a light panel too) with a geometric anti-aliased edge; the footer boxes are found on the
print and their edges unmixed against the box's dark outline or white ring, the white kept neutral.

The Mega Evolution frame templates take the weakness row's lower rule and the panel's bottom rim from the median of
the type's prints (every card's print reaches over them, and the fills blurred them away), the Pokedex strip and its
shadow from the prints too (each pixel from the prints with no dex text there), and fill the weakness row's value
boxes with the row's own grain from further along it; the rebuilt templates are cached as `me-v4`.

### Dual type

The cards that can change type (a regular Pokemon, a V restyled as ex, a Mega ex, a Scarlet & Violet ex, a Black
White Rare) can also take a second type in the editor ("Second type", edit field `type2`): a dual-type Pokemon (`dual.py`). No Scarlet & Violet or
Mega Evolution card is dual-type; the last ones were printed in XY's Steam Siege era (Volcanion-EX, Fire and Water,
`xy11-26` / `xyp-XY173`), and the card is set the way they were, on the new frames:
- Frame: every part the type colours (name bar, panel, a Mega ex's glitter or a Scarlet & Violet ex's band, weakness
  row, footer, a V's gradient behind its text, the translucent panel) splits along XY's slant (0.483 px left per px
  down, measured on Volcanion-EX's panel): the first type left of the line, the second right of it. The line runs
  through the first icon's centre, so the name and HP stay on the first type's side and the second type shows in the
  bar's corner behind its own icon. Each side is the card as its type prints it, words included: Darkness prints
  them white, so on a card with Darkness and another type the words the line crosses change ink with the panel under
  them. The card is set once on each type, exactly as a type change sets it, and the two are put together.
- Icons: both types' icons take the single icon's place right of the HP, as on XY: the second behind, the first in
  front of it with a quarter of the second hidden. The HP stays where it is printed (an ex's HP sits 18 px from the
  bar's silver swoosh, a Stage card's too: there is no room to move it), so each icon is a little smaller than an
  attack cost icon (radius 17.5 px; the second 2.5 px inside the bar's right end, the first 5 px clear of the HP). The
  single icon is taken off first (LaMa on the bar's end); an Ultra Rare's or Special Illustration Rare's icon sits in a
  white ring, and each icon of the pair gets that ring.
- Holofoil: the plates and the etch are put together along the same line (the Gen 8 reverse holo shows each type's
  symbol on its side). The single icon comes off each plate and etch the same way and the pair is set as that plate
  or etch prints its icon, scaled: a cut-out disc, a full-art icon's dark ring, a Double Rare etch's rings, a Mega Hyper
  Rare etch's symbol in its ring (each icon its own type's).
- "Follow the type" follows the first type (XY's dual-type cards print one weakness). A ptcg-sim custom set lists both
  types (`types`); the simulator applies Weakness and Resistance to either, and Send / Publish check both against its
  schema.

### Hybrid costs (`hybrid.py`)

An attack cost symbol can be a hybrid of two types, paid by an Energy of either: the editor's "Either…" button under an
attack's energies, then two energies (Colorless cannot be half of one; edit field: the cost entry `"Fire|Water"`, the
simulator's spelling for an either-type Energy). It is drawn as one cost icon cut on its 45° diagonal, the first type's
icon in the top-left half and the second's in the bottom-right, with no line between them, in every layout's own icons
(Mega Evolution / Scarlet & Violet, a Black White Rare's, Sun & Moon GX, Sword & Shield VMAX and V); a print edited in
place swaps its printed icon for it. "Follow the type" maps each half; the change list writes it {R/W}. Special Energy
"provides" and retreat costs take no hybrids. The custom set keeps `"Fire|Water"` in the attack's `cost`: Send /
Publish refuse a hybrid until the simulator's schema exports `HYBRID_COST_SEPARATOR` (its engine then pays either
type), since the simulator would reject the whole set.

### Energy

Old Energy becomes Mega Evolution Energy (`energy.py`; its frames are cut from TCG Live scans, so `--tcglive` is the way to run it).
- **Basic Energy** (Grass, Fire, Water, Lightning, Psychic, Fighting, Darkness, Metal, Fairy): the type's own Mega Evolution
  Basic Energy (`mee-001`..`008`), whose art is the type's. Only the footer (set code, number) is set again; there is
  nothing to edit but the frame. Fairy's is Psychic's made Fairy's (see Fairy below); Dragon and Colorless have no
  Mega Evolution Basic Energy and are refused.
- **Gold Basic Energy** (the editor's Frame: "Gold Hyper Rare"): the type's gold Hyper Rare Basic Energy instead
  (Paldea Evolved's Grass `sv02-278` and Water `sv02-279`; Lightning `sv01-257`, Fighting `sv01-258`, Fire `sv03-230`,
  Psychic `sv03.5-207`, Darkness `sv06.5-098`, Metal `sv06.5-099`), its footer set again the same way with the print's
  three gold stars moved after the number, and the card marked Hyper Rare. Fairy's is Psychic's gold print made
  Fairy's (`fairy.gold_energy`): its art window and the header's swoosh in Fairy's colours, the gold as printed, the
  title line's symbol, the ball's and both icons Fairy's (the same places as on the Mega Evolution Basic Energy). Its
  foil is the gold print's own (SvUltra, plate and etch, `energy._gold_foil`): the plate leaves the new set box out and
  foils the stars where they now stand; the etch's lines run on under the old footer print (taken from the other gold
  prints, whose etches share them there, and one line period along the row where all print) and round the title
  symbol, and the new box, number, stars and Fairy's symbol are etched as the print etches its own.
- **Special Energy**: the old art goes into the window of Team Rocket's Energy (`me02.5-217`: art, text panel), or, for
  a full-art print (Secret Rare and up), under the text as on Ignition Energy (`me02-124`). The art window is found on
  the old scan from its frame's edges (Sun & Moon, Sword & Shield, XY and Black & White frames; others are refused
  with the size found); a full-art print's old text is painted out of its usual place. The text is reworded ("Double
  Colorless Energy provides {C}{C} Energy." -> "As long as this card is attached to a Pokémon, it provides {C}{C}
  Energy."), set tighter than the Trainers' (29 px lines, 50 px between paragraphs), and the Energy it provides are the
  name bar's icons (up to three; set them in the editor when the text names none, e.g. "every type"). Name and icons
  sit where the Mega Evolution Special Energy prints set them (the footer's icons at the attack cost icons' size).
- **Typed Special Energy** (the editor's Frame: "Mega Evolution typed"): a Special Energy that provides one type takes
  that type's Mega Evolution typed Special Energy whole (Telepathic Psychic Energy `me03-088`, Growing Grass Energy
  `me03-086` and the other six: `energy.TYPED_TEMPLATES`): its art (the type's symbol on a glass sphere), Rare grade
  and foil (SvHolo on the swirl round the sphere), with the card's name, text and footer. The type before "Energy" in
  the name prints as its symbol, as on the prints ("Charming Fairy Energy" -> "Charming {Y} Energy"; `energy.typed_name`,
  the symbol lifted off the print's own name). Fairy's is Telepathic Psychic Energy made Fairy's (`fairy.typed_energy`):
  the eye painted out of the sphere (LaMa), Fairy's symbol inked in the eye's own gloss under the print's glare, then
  Fairy's colours; built once and cached. Made for the Fairy one: Wonder Energy (`xy5-144`) named Charming Fairy Energy.
- **Foil** (`energy.build_foil`): a full-art Special Energy keeps its old print's foil on the art and takes Ignition
  Energy's round it; a regular one gets SvHolo on the art when the old print was foil and the template's reverse holo
  (header lettering, text panel) when it had one; a Basic Energy the template's reverse holo when the old print had one.
  TCG Live has no foil for some old Basic Energy: the card is set without, with a warning.
- **Scarlet & Violet and Mega Evolution Special Energy** keep their print, but their text can be edited
  (`energy.in_place`): on a regular print (the panel of Team Rocket's Energy, which the Scarlet & Violet ones share) the
  dark text is taken off and the brushed silver bridged along each row; on an ACE SPEC Energy's pink panel the white
  text is taken off as on the ACE SPEC Trainers. The new text is centred where the print centres its own. The print's
  foil follows (`foil.reprinted_ink`): where its plate cuts the text out (ACE SPEC), the old cut-outs are filled from
  round them and the new text cut. Full-art and gold prints keep their text.
- **Refused**: TCG Pocket cards, and an Energy whose TCGdex record has no text. A custom set takes Basic and Special
  Energy.

### Trainers

Older Items, Supporters, Stadiums and Pokemon Tools become Scarlet & Violet / Mega Evolution Trainers
(`trainer.py`). Technical Machines are Tools, as they are from Sword & Shield on; a card TCGdex types Item but whose
text is a Tool's (attaching itself, or lending an attack: Curse Powder, the e-Card Cubes) is a Tool too. The first sets
print no type: the kind comes from the rule the text holds, else Item (with a warning).

- **Frame**: every SV / ME Trainer of a kind prints the same frame, so `trainerframe.py` builds each kind's from the
  median of real prints (name, text and footer taken off; the rule pill and tabs kept). `prepare` builds them.
- **Art**: Sun & Moon to HeartGold SoulSilver cards have one art window per era (`trainer.ERA_ART`). Older scans are
  photographs that sit a few px off and a few percent larger or smaller, so `oldwindow.py` registers each card's frame
  to its layout's mean frame (Base Set, e-Card, EX, Diamond & Pearl, and XY Evolutions' redrawn Base Set layout) and
  carries the layout's window over. The art is scaled to cover the Gen 9 window. Era marks over the art (Single /
  Rapid / Fusion Strike, TAG TEAM, Team Plasma) are found by their learned masks and painted out with LaMa
  (`badges.py`).
- **Text** from TCGdex: the old rule sentences the Gen 9 pill prints instead are taken out (a Supporter whose text
  needs its place beside the Active Pokemon keeps it); spelled-out types print as energy symbols; a choice's options
  print as hanging bullets; straight quotes become curly. The effect is justified as the prints justify it (see
  `typeset.spread` below) and broken for the paragraph as a whole, its first baseline on the prints' grid. Fossils and
  dolls get their HP in the bar and "a N-HP Basic {C} Pokemon" in the text, their Ability's text set as the effect's
  (size, spacing, breaks: all seven Fossil prints' line counts); Technical Machines their attacks, set like the Mega
  Evolution cards'.
- **ACE SPEC** (Scarlet & Violet, 30 Trainers): edited in place, `svrestyle/ace.py`. Their pink frame with the ACE SPEC
  banners differs set to set, so no template: the card keeps its own scan, and only the name, text and illustrator can
  change (not the kind). What changed is found as white print in its zone, rebuilt by LaMa and set again in white; the
  text sits where the print has it. Their holofoil (AceFoil, `foil.build_ace`) keeps the card's own plate: the old print's cut-outs are filled from the card's foil field and the new text is cut at the value the plate gives it. The ex and V logos in text print as plain "ex" and "V". Black & White's ACE SPEC Trainers (13) are converted to this frame (`ace.convert_card`, `aceframe.py`: the frame
  per kind built from the Scarlet & Violet prints, the old art moved into its window, name and text white). The two
  that lend Genesect-EX an attack (G Booster, G Scope) print it as the Technical Machines do, between the banners;
  TCGdex gives only the attack's text, so card text, cost and damage are read off their scans (`trainer.LENT_ATTACKS`).
  Their holofoil (`foil.build_ace_convert`) is AceFoil as the prints of their kind carry it: the frame's plate (the
  kind's prints' median, the words taken off the name bar and panel), the art window foiled the more the darker the
  art (`ACE_GROUND`, fitted on 10 prints) with the item itself left bare (found by GrabCut; a Stadium's art has none),
  and the new name and text cut out at the prints' values. XY's ACE SPEC cards are refused.
  The three Z-Crystals that give a GX attack (sm11-195 Flyinium Z, sm11-203 Normalium Z, sm12-190 Dragonium Z)
  have two switches in the editor (`zgx.py`): **GX attack** (on by default) and **ACE SPEC** (off by default).
  With GX on, the attack is set in the Sun & Moon GX banner the prints set it in. The banner is the Z-Crystals'
  own, lifted from their three scans (they print it on the same rows), its rim drawn from the measured outline.
  What goes in it is gxedit's GX attack: cost icons without their ring, the name leant and white, the banner's GX logo,
  white damage. Under it the text runs at the GX size with the one-a-game reminder and its GX logo. The text is blue
  on the Pokemon Tool frame and white on the ACE SPEC frame, where the banner is fitted between the two side banners.
  The card lends "the GX attack on this card", as printed. With GX off, the attack is a plain one set as the Technical
  Machines set theirs ("GX" off its name, the reminder off its text, "the attack on this card" in the card's text).
  With ACE SPEC on, the card is set on the ACE SPEC Pokemon Tool frame (`ace.convert_card`, star in the footer). Off,
  it is set on the Gen 9 Pokemon Tool frame with the print's rarity. The card's data holds the attack plain;
  `zgx.worded` words the card by its switches for the composers and the export. In a custom set the GX attack is
  named "... GX", so the simulator plays it as one a game. TCGdex writes two of the attacks into the card's text;
  `trainer.gx_attacks` reads them out. The banner is cut from the holofoil plates (`gx_banner`).
  A converted card's record in a custom set is "ACE SPEC Rare", so the simulator holds it to one a deck.
- **Refused**: full-art, gold and other special prints (no art window to move), XY's ACE SPEC and Prism Star cards,
  and Team Flare Hyper Gear (rules no Gen 9 frame prints), Chaos Tower (played either way up), Classic
  Collection reprints, TCG Pocket cards, and sets of no known layout.

Gill Sans has no Greek letters: a name like "Miracle Sphere α" renders with a warning and an empty box for the letter;
edit the text in the editor.

### XY Pokémon-EX (`--xy`)

The other way round: `python -m svrestyle card svp-054 --xy` sets a Scarlet & Violet or Mega Evolution Pokémon ex as an
XY-era Pokémon-EX (`xycompose.py`, frame assets in `xyframe.py`). Water only so far (the XY Water EX prints are listed
in `xyframe.REFS`; another type needs its own prints there). Output names end `-xy-ex.png`.

- **The XY EX look**, read off the prints: the illustration over the whole card; over it the name bar, the window's
  bottom bar (a black tube with a gold line and a silver sleeve) and a panel in the type's colour under the window (x
  30-702, down to y 995) holding the attacks, the weakness row, the "Pokémon-EX rule" box and the footer; the Pokémon's
  effects pop out over the panel. Every print of a type shares those pieces pixel for pixel, so they are each pixel's
  value most of the type's prints agree on (`xyframe.consensus`), each print's own name, HP, attacks, row values and
  footer masked first, and LaMa rebuilds what every print covers. pokemontcg.io scans come in two colourings 15-20 levels
  apart (BREAKpoint, Generations and some promos are the other one): the references are all of one, and the name bar's
  are the six prints whose bar is the same picture (XY20's frosted plate differs). The window bar is set from the
  colour most prints show on each of its rows.
- **The art**: the SV frame and print come off (name bar, Stage pieces, the border's silver, window bar, the attacks'
  dark print and cost icons, weakness row, rule box, footer) and LaMa rebuilds what they covered; the art inside the
  SV border is then zoomed to the card's width (the XY window lands where the SV one was), so the card's own art runs to
  its edges. The splash an SV print draws over its translucent panel (light strokes over the panel) is set over the XY
  panel again, the rule box over it. Busy art under the text (full art, illustration rares: `xycompose.busy`) has its
  outlined text taken off as well and no pop-out: the panel covers the lower card.
- **Text**, measured on Greninja-EX (XY20): Gill Sans Bold names (cap 25.5) on XY's tab stops for the widest cost
  (x 203 up to three Energy, 240 for four, 289 for five), Gill Sans body text (cap 19, 30 px lines) justified by its
  word spaces, reminder text in Gill Sans Italic (Gill Sans Medium Italic if the fonts folder has no italic), damage
  right at x 683. "ex" becomes "-EX" (also "Pokémon ex" in effect text) and the rule the XY Pokémon-EX rule. A
  reference print with the same name lends its own lettering (Greninja: XY20's), else Gill Sans Bold; the EX logo,
  the cost and weakness-row icons, the Black Star promo mark and the row's labels are XY20's (the Lightning icon
  BREAKpoint Gyarados-EX's). HP is set in XY's own figures, lifted off four prints (`hp_glyphs`: Glaceon-EX's 170,
  Kyogre-EX's 180, Wailord-EX's 250, Hawlucha-EX's 130), with Gill Sans Condensed Bold for a figure none prints.
- **Stage**: no XY Pokémon-EX was a Stage card, so a Stage ex takes the XY Mega EX bar (the portrait ring and gold
  "Evolves from" strip on the EX bar) with the regular XY Stage pieces: the pre-evolution's portrait and the STAGE
  lettering of an XY card that evolves from the same Pokémon (Greninja: Frogadier from xy1-41).
- **Footer**: "©year Pokémon", "Illus. …" in italic and the number; a promo prints its series and number as XY promos
  do (svp-054 → SV054) beside the Black Star promo mark. No regulation mark (XY prints none).
- **Not yet**: Abilities (warned and left out), Mega ex (XY's M EX layout), types other than Water, holofoil.

### XY Pokémon-EX -> Scarlet & Violet ex

An XY Pokémon-EX id (`xy*`, `xyp-XY*`, `g1-*`, `dc1-*`; Water so far) given to `card` is set as a Scarlet & Violet ex
the way a V is (`compose.py`; the panel style by default, the regular ex look: `--style hybrid` puts the rebuilt
lower art behind the text), from its own art (`xyex.py`):
- **The XY frame off the art**: the type's XY layers (`xyframe.py`: the name bar, and the panel with the window's
  bottom bar, the weakness row and the rule box) are the frame pixel for pixel, so what on the print matches them
  (within 16 levels) is frame and what differs is art popping out over it (the Pokémon's legs, bubbles), which stays.
  The print's own words, numbers and icons (`xyframe.own_print`), the rule box, and the window bar's black, gold and
  silver go too; LaMa rebuilds the rest (mostly the lower card, which the SV panel covers again). `--debug` writes the
  mask.
- **The art window laid over the SV one**: the art is zoomed 8.5% about the window's middle, so the XY window (x 53-678
  inside its side strips, y 110-506) fills the SV one (a pixel under the border either side, under the name bar to
  under the window bar) and the XY window's own frame goes under the SV border and bars.
- **The art over the border**: what ran over the XY frame runs over the SV one, as svp-054's splash runs over its own
  (`xyex.popout_layer`). The XY window's side strips go under the SV border, so the Pokémon reaching out over them,
  and a bubble coming in from the card's edge, are set over the border; a shape on a strip counts when it goes on into
  the art past the strip's edge, not when it is art seen through the strip. So does a foot over the panel's edge left
  of its words (XY prints nothing of its own there: XY133's left foot, its toe), which the cleaning also keeps now
  (`xyex.OWN_MARGIN`: the art there is as dark against the panel as words are). A leg over the XY window bar is followed
  up across the SV one, which lies higher on the art, and down to its tip, through the leg's own colours (not the sky
  behind it, the water round it or the water's streaks); GrabCut then redraws its outline there (`xyex.cut_legs`: a
  cut for each leg in a box round it, its colours learned from its own surroundings, keeping only what joins it), as
  colour alone takes a leg's pale side for the sky and leaves the bar showing through its highlights; what stood out from the print's frame next to a leg may be leg too (XY133's left foot's pale sole, taken
  off with the bar's colours), and a clear
  bubble a leg holds across the bar comes whole (`xyex.held_bubbles`: a Hough circle, clear inside, its rim on a leg;
  XY133's left foot holds one over its own bar), with the hand round it closed up to the leg (its white cuff).
  Where a print's shapes beat any rule, its outline is traced by hand (`xyex.HAND`, SV coordinates, laid over what
  the rules found by `xyex.by_hand`): shapes added, shapes that alone decide within 14 px of them (from the window bar
  down, inside the border), shapes cleared, and zones where the pop-out takes the print's own colours (a traced shape's
  even where the print's ink test took it for words). XY133's left foot (its sole, the band under it and its toe, the
  cup under the bubble down to its rim, the water past them cleared), its other leg (the middle foot and the right
  leg down to its point) and its hand's connector (the stem, its rounded foot and the arm on to the middle foot,
  which the SV window bar lying higher than the XY one hid) are traced so: the cleaning had taken the cuff and the
  rim for the bar's and the print's. It all goes over the border, window bar and panel, under the
  name bar, rule box and words; nothing lying alone on the panel is taken (the art seen through it, bubbles the text
  and rule box would cut into scraps). Shapes traced to lie behind the panel (`xyex.behind_by_hand`; XY133's two water
  drops under its hand, which the cleaning took off with the print) are laid back from the print over the panel at
  half strength (`xyex.BEHIND_SHOW`: seen through it, muted and tinted with their highlights, as svp-054's panel shows
  the drops behind it; the panel's own mapping by brightness left only their darkest ink, as grey specks), under the
  art popping out and the words; the hybrid style shows them whole.
- **Water round the panel**: Scarlet & Violet Water ex prints splash water over their border round the panel, and the
  XY print's own lies past the SV card's edge (the zoom), so the border round the panel is dressed with a Water print's
  (`frame.border_splash`, `refs.SPLASH`: svp-054's). It is lifted off that print against the plain border (its border
  pixels as they are, by how far they stand from ours; a shade of the print's own border stays out), from the window
  bar's ends down, its copyright line's letters filled from the water round them; the Pokémon's own pop-out lies over
  it, the rule box and words over both. In the panel style the print's water shows faintly through the panel too
  (`xyex.panel_water`; the XY panel came off over LaMa's near-flat fill): the art behind its panel, its frame and print
  rebuilt by LaMa, under ours as brightness (all the panel maps), its swing boosted 1.8x against the panel's
  contrast; in full by the panel's edges, where the splash comes in off the border, 45% behind the text, none in the
  art window.
- **A clean panel and text**: what lay under the XY panel is LaMa's near-flat fill, so the SV panel maps its brightness
  as it is (`compose.panel`'s contrast, 0.8) rather than rank for rank, which stretches that fill into blotches; and
  the effect text is broken as a paragraph (`compose_paragraph`, down to -0.6 px a letter) rather than line by line,
  which spaced XY133's lines out by 2-3 px a letter (now 0.4-1.0). V conversions are set as before.
- **The card**: "EX" becomes "ex" (and "Pokémon-EX" in effect text "Pokémon ex"); the name as the card prints it
  (`xyex.PRINTED_NAMES`: Ash-Greninja, which TCGdex writes without its hyphen); no regulation mark (XY printed none).
  A promo prints its set box and a three-figure number as Scarlet & Violet promos do ("XYP EN" 133) with the Black
  Star promo mark (`frame.promo_mark`, cut off svp-054's footer) for its rarity, and its copyright year read off the
  print (`xyex.printed_year`: the year's last figure matched against prints of 2014-2016; TCGdex dates every XY
  promo 2013); a set card prints its number over the set's count and two stars.
- **Not yet**: Primal EX (their bar; a Mega EX takes the Mega ex restyle instead, `xymega.py`), types other than
  Water, holofoil (`--foil` says so and makes none).
  Abilities are set as any ex's (the XY print's red badge and name go with its text).

### Editor (GUI)

```sh
python -m svrestyle gui            # opens http://127.0.0.1:8765/ in your browser (--port, --no-browser)
```

On Windows, `start-site.bat` starts the editor (in its own "svrestyle server" window, unless something already
serves the port) and shares it through a Cloudflare quick tunnel (needs `cloudflared`). The
`https://….trycloudflare.com` address prints in its window and is written to `SVRESTYLE_CACHE\tunnel.log`; it
changes every time the tunnel starts.

Load a card by its TCGdex id (a Japanese card by its set and number, `M6-080`: see Japanese cards), or import a ptcg-sim custom-set export to get every older card in it listed. "Search cards…" finds cards on TCGdex by name and filters (card type, Pokemon type, stage, rule box, Trainer type,
regulation mark, rarity, set, HP range) and adds the ones you pick to the list, no ids needed; it offers Pokemon and
Trainer and Energy cards the editor takes (no TCG Pocket or promo sets whose ids it cannot read). For each
card you can change the name (and regional prefix), HP, type (regular Pokemon, restyled ex, Mega ex, Scarlet & Violet ex; "Follow the type" sets the costs, weakness and resistance that go with it) and a second type (Dual type above), stage, "Evolves from" and portrait, illustrator and flavour
text, add, remove and
reorder abilities and attacks, pick each attack's energy cost from the type icons, set its damage (a number with an
optional +, × or −) and text, and set weakness (type and ×2 / +10…+40), resistance (type and −10…−40) and
retreat (click + / −, or a retreat symbol to remove it). With `--tcglive DIR`, tick Holofoil to re-make the card's
TCG Live foil with every render: the plates follow the edits (costs, Ability badge, weakness, resistance and retreat
icons are cut out where they are drawn); preview the foil on the card or the white plate itself, per printing (holo /
reverse holo), and download the card with its foil textures as a zip (the custom-set zip includes them too). The preview re-renders as you
edit, in exactly the card layout the command line produces; download one PNG, or every card of an imported set as a
zip (your edits included). The server only listens on 127.0.0.1 and needs no packages beyond requirements.txt.
A Trainer has its own fields: name, a Supporter's character, kind (Item, Supporter, Stadium or Tool), HP (fossils and
dolls), illustrator and effect text (a paragraph per line), and its Abilities or attacks; holofoil works too (below). A Scarlet & Violet or Mega Evolution Trainer is edited too: it keeps its art and is set again, text and
all, on its kind's Gen 9 frame (an inline ex logo in its text prints as plain "ex").
**New Trainer from image…** makes a Trainer from scratch (`scratch.py`): pick a picture (PNG, JPEG, WebP, GIF or BMP;
the page sends it at most 2400 px a side) and it is kept on the server as `SVRESTYLE_CACHE/scratch/<id>.png`, the card's
id `scratch-` and 12 hex digits. The card starts as a blank Item, its picture covering the art window, and takes the
Trainer fields above plus its footer (regulation mark, set code, number, rarity: left empty, left off). The picture
editor shows the art window with room round it: drag the picture to move it, drag one of its 8 handles to resize it
(freely, stretching it), or hold Shift while resizing to keep the picture's proportions, which also switches to
nearest-neighbour scaling (the "Nearest neighbour" box, which can be unticked for smooth scaling). Ctrl + wheel (or a
pinch) resizes about the pointer, arrow keys move it 1 px (Shift: 10 px); Fill window, Fit inside and 1:1 place it
centred. The edits hold the picture's box (`art_box`: left, top, width, height in the window's px) and `art_smooth`;
window the box leaves bare prints white. The original view shows the picture as uploaded. A card made from scratch
renders, exports, pushes and takes holofoil like any other Trainer (the Gen 8 reverse holo), named by its typed name;
its picture must be on the server that renders it.
A Special Energy has its name, illustrator, text, the Energy it provides (the name bar's icons) and its frame
(art and text panel, or full art); a Scarlet & Violet or Mega Evolution one only its text (not on full-art or gold
prints); a Basic Energy only its frame (Mega Evolution, or gold Hyper Rare). Holofoil works on Energy too.

The foil preview is TCG Live's own: its TPCi/Cards3D shaders (the extract's WebApp translation to WebGL,
`WebApp/web/data/foil/`) and MAT_Cards3D_* materials, with their spectrum, shine, glitter and pattern textures
from the extract's shaders bundle (`pokemon_Pokemon TCG Live/shadersbundle/Texture2D/`, lossless), drawing the
render's front, plates, etch and cold foil (`svrestyle/static/foil.js`, the same port the ptcg-sim client runs).
The card turns with the pointer for the light, else sways slowly. three.js 0.185.0 is vendored in
`svrestyle/static/three/` (MIT, LICENSE.txt there); the page needs WebGL2.

Changes: every render lists what differs from the printed card (the restyle itself, name, HP, type, stage, "Evolves
from", portrait, each ability and attack by name: cost, damage, text, added, removed, reordered; weakness,
resistance, retreat, illustrator, flavour text); the card list counts them per card. View the card edited, as
printed, or both side by side. "Changelog (.md)" writes every card's changes as Markdown, and each zip download
holds the same CHANGELOG.md.

Projects: every card you load joins the card list; the Cards panel adds several by id at once (commas or spaces;
those TCGdex does not know, or that are not Pokémon, stay in the box with the reason) and × takes one out with its
edits (Undo puts it back); the find box above the list narrows it to the cards whose name or id holds what you type
(Enter opens the first). Drag a row to move it, or right click it to send it to the top or bottom; the list's
order is the order Render all, the zip and the change log use. The page saves itself 0.3 s after each change - the list, every
card's edits and options, the card open and the holofoil switch - and opens it again on its own next time. Work
with no name yet is saved as "<set> <date time>" (or "Untitled <date time>"); type a name and Save to rename it. New starts an empty project (the open one is saved first and stays in the list);
it saves itself with its first change, or under the name typed and Save. Saved projects (`SVRESTYLE_CACHE/projects/*.json`) can be opened
or deleted from the same bar, from any browser that reaches the server. History lists the project's earlier versions
and the deleted projects, each with Restore. A version is kept every 10 minutes while you work, when work starts again
after a break, and before each Save over a project or Restore, so a Restore can be undone the same way; the newest 100
of each project stay (`projects/.history/<project>/`). Delete moves a project to `projects/.trash/` (the newest 100
stay); restoring one puts it back under its name, or "<name> (restored)" if another project has that name now.
All projects (.zip) merges every saved project into one list (a card in several projects comes from the most
recently saved one, edits included; Energy is left out) and downloads it as the usual zip of renders. The server builds
it in the background and the page shows the progress (a first render takes 10-20 s a card; tunnels cut a long request),
so the 60-card limit of the other downloads does not apply; a card that cannot be rendered is listed in
`NOT-INCLUDED.txt` and the rest still come. While the page follows the build the button reads Cancel: the build stops
after the card it is rendering and nothing is downloaded. Reloading the page and clicking again joins a build still
running. Finished zips
wait in `SVRESTYLE_CACHE/exports/` (the last 3).

Wording help: effect text (abilities, attacks, Trainer text) gets the TCG's fixed terms in their printed capitals as
you type - "active pokemon" becomes "Active Pokémon", "knocked out" "Knocked Out", "energy card" "Energy card" - and
the server does the same to every saved edit (`svrestyle/wording.py`; the list is the terms the ptcg-sim card corpora
print capitalised, counted by `scripts/wording_terms.py`). Names and flavour text are left as typed. "Suggest wording"
under each effect field asks Claude (model `claude-haiku-5-5`) for the same effect in printed-card wording; the
suggestion shows with its notes and nothing changes until you click Use. With `ANTHROPIC_API_KEY` in the server's
environment it calls the Anthropic Messages API (the key never reaches the page). Without a key it runs the server
machine's Claude Code CLI headless (`claude -p`, on that machine's Claude Code login): no tools, no MCP servers, and
`--safe-mode`, so the machine's CLAUDE.md, hooks and plugins stay out; at most 2 at once and 20 a minute, since the
tunnel makes the site public. `SVRESTYLE_CLAUDE` names the `claude` executable if it is not on `PATH`. With neither,
the button is disabled.

Working together: everyone with the same project open edits one copy. Each change goes to the server as a patch of
only the cards and fields that changed, and the others' pages take it in about half a second (long polls, which
pass through Cloudflare quick tunnels; event streams do not). Two people editing different fields, or different
cards, both keep their work; the same field at once, the later one wins. Text being typed is never overwritten
while it is unsent. The header shows how many people have the project open.

Speed: a card set again after an edit redoes only what the edit changed. Text and shapes are drawn on the part of the
card they cover, and the lines, boxes and stars drawn before are kept (`typeset.py`); scans, built assets and cleaned
art stay decoded, and the plates' fills are kept by plate and hole (`cache.Recent`); what the editor finds on a print
is kept for the card being edited (a GX's or VMAX's words: `gxedit.printed_of`; a Scarlet & Violet card's old text:
`modern.moves_as_printed`). LaMa's fills are kept by picture and hole, in memory and in `SVRESTYLE_CACHE/fills/` (a
fill is its hole's pixels, some tens of KB; the newest 3000 stay), so torch and the model load only when a fill has
to be made. Measured on the editor's own projects, holofoil on, a render after an edit takes about a quarter of a
second for a Mega Evolution card or a Trainer (1.1 s and 0.8 s before), 0.6 s for an ex (2 s), 0.6 s for a GX or
VMAX (8 s and more) and 0.6-1 s for a Scarlet & Violet card edited in place (2-5 s); a dual-type card is set twice,
once per type, and a dual-type Mega ex still takes about 3 s (5 s). The first render of a card still takes 10-20 s
(LaMa, and the assets built once). None of it changes a pixel: `tests/test_speed.py` holds the new drawing to the
old, and the renders of 47 cards of the projects (card, front, plates, etch, the same card set again and edited) came
out the same before and after.
The page asks for a render 0.35 s after the last key and 0.12 s after a click (0.7 s before); a render the page no
longer waits for is not made (the server answers it 409), a card opened again shows at once from the last 12 answers
the page holds while the server says in a few bytes whether its answer still stands, and the browser keeps the
icons, scripts, printed cards and foil textures (ETags; addresses naming the server's run are kept for good).
A card's record is read once and kept while its files stay as they are (20 minutes at most, with the warnings its
reading gave), and a send knows the files it keeps by their time and size: a send that changes nothing takes about a
second on a set of a thousand cards (7 s and more before; the first one after the server starts reads and hashes
the set once), "Push all"'s plan half a second (5 s), and the page hears of each step of a send or publish as it
happens instead of asking every 1.2 s. What is kept in memory goes when the server is restarted; the fills, like
the scans and the cleaned art, stay in the cache folder.

### Custom sets for ptcg-sim

The list is also a custom set the simulator (Ar1ssi/vibecodepokemontcg2) plays. Type a set code (2-5 capitals or
digits, the code a decklist prints: `4 Tyranitar HBW 1`) above the list and click "Download for ptcg-sim (.zip)". The
zip holds one folder, `custom<code>/` (`customhbw/`): `set.json` with every card in TCGdex's record shape (name, HP,
type, stage, attacks, Abilities, weakness, resistance, retreat, Trainer text; your edits applied), each card as
`<nnn>/high.webp` (733x1024) and `low.webp`, numbered in list order (a push into the simulator's folder keeps the numbers the set already has), and the CHANGELOG. `set.json` always lists the cards in the standard set order, whatever order they were added in (numbers and ids stay put): Pokemon by type A-Z, then evolution line A-Z (a line sits together, Basic, Stage 1, Stage 2; each card sits in the section of its own type), then Trainers (Item, Supporter, Stadium, Tool, each A-Z; ACE SPEC last), then Energy (`export.display_order`). Unzip it into the simulator's
`client/src/assets/custom-sets/` (the running simulator picks it up, no restart): the set shows under the deck builder's Custom pill, its cards
import from a decklist by that code, and the rules engine reads their text like any printed card's (the simulator's
TCGdex proxy serves the folder as TCGdex records). Each card in `set.json` also keeps the TCGdex card it was made from
with your edits (`custom`), so "Import custom set…" opens the `set.json` again with everything restored. A Mega card's
stage is the slot it evolves into (one above its pre-evolution, looked up on TCGdex; Stage 1 when that fails, noted in
the CHANGELOG). A card with Holofoil on (needs `--tcglive`) also brings its TCG Live foil: `foil.json` and
`foil/<nnn>-front.webp` with the white plates, the files the simulator's `import-foil.py` makes, so the simulator's
holofoil shows your edits (its foil layer draws the card from that front texture, not from `high.webp`).
`svrestyle/export.py` is the code.

With the simulator on the same machine, skip the zip: set `SVRESTYLE_PTCG_SIM` to its checkout (or start the GUI with
`--ptcg-sim DIR`; `start-site.bat` sets it when the simulator is in `Downloads\vibecodepokemontcg2-main`) and "Send to
ptcg-sim" appears under the set code. It writes the same files straight into the simulator's
`client/src/assets/custom-sets/<set id>/`; the simulator watches that folder, reloads the set while it runs and
refreshes open deck builders. Only cards whose edits or options changed since the last send are rendered (Shift+click
renders all of them: do that once after updating the editor, whose new rendering a kept card would not show; a set
exported before records kept image digests has its images taken as they are, and the next send adds them; a card's
holofoil is kept only when it is the one the record names, so a foil put in the set another way, with `import-foil.py`,
is made again by the first send that meets it, about 4 s a card), only changed files are written, card folders past the
end of the list are removed, and so are the `foil.json` rows and `foil/` textures no card uses any more. "Keep ptcg-sim in sync" sends after
every render of a card in the list. Games already running keep the cards they loaded. The button shows, and the route
answers, only in a browser on the machine running the editor: visitors through the Cloudflare tunnel cannot write
into the simulator, unless the server has a publish key. Set `SVRESTYLE_PUBLISH_TOKEN` to a random string of 16 or
more characters (`python -c "import secrets; print(secrets.token_urlsafe(24))"`, then `setx SVRESTYLE_PUBLISH_TOKEN
<it>` and restart the site); a tunnel visitor then sees a "Publish key" field, and once the key is typed there the
browser keeps it and sends it with each request (`X-Svrestyle-Key`), so Send to ptcg-sim and Publish to site work
from that browser too. Give the key only to people you would let change the hosted site.

The hosted simulator (Render) cannot see that folder, so "Publish to site" sends the set as above and then runs the
simulator's `scripts/custom-sets/publish.mjs`, which uploads it to the site's R2 bucket with rclone (only files the
bucket lacks go up); the site checks the bucket every 10 s and refreshes open deck builders, no deploy needed. The
button shows when `CUSTOM_SETS_R2_REMOTE` names the bucket's rclone remote (`start-site.bat` sets
`r2:ptcg-foil/custom-sets` when rclone is installed), Node.js is on PATH, and the simulator checkout has the script.
Credentials stay in rclone's config. To take a set off the site: `node scripts/custom-sets/publish.mjs --unpublish
<set id>` in the simulator.

Send and Publish run as jobs on the server that the page follows (a first render takes 10-20 s a card, an upload minutes,
and a tunnel cuts any one request at about 100 s): the status line shows the card being made, then the files going out,
then the upload, and Cancel stops the job. Nothing changes if you cancel before the first file is written; cancelling a
publish stops the upload and the site keeps the copy it had (ptcg-sim already has the new one). A page reloaded
meanwhile gets the job back by clicking the same button again.

A send or publish never takes a card out of a set that is already there: the cards the list does not name stay in the
set (the set often holds more than the open project, since it is every project merged), each with its number, edits
and files as it was. Deleting a card from the list does not delete it from the set; remove its folder in the
simulator's `custom-sets` folder (and its entry in `set.json`) for that. Only a set whose cards this editor did not
write (they name no card they were made from, so a push cannot send them again) and a site copy longer than the list
are refused until you say so: "HB has 299 cards in ptcg-sim; this list has 88: 211 would be removed (Pinsir ex, ...)".
"Keep ptcg-sim in sync" never asks: it stops and says why, and the Send button does the replacing.

A card keeps its number (its id, `customhb-123`) whatever its place in the list: the list's order is only how it looks
in the editor. `set.json` lists the cards in the order the simulator should show them (`export.display_order`):
Pokemon (by type: Grass, Fire, Water, Lightning, Psychic, Fighting, Darkness, Metal, Dragon, Colorless; within a type
Basic, Stage 1, Stage 2, each A-Z), then Trainers (Item, Supporter, Stadium, Tool, each A-Z, the ACE SPEC Trainers last,
A-Z), then Energy by number (ACE SPEC Energy among it). The simulator's set browser shows custom sets in that order.

"Push all" (top right) pushes every saved project, merged like "All projects (.zip)", as one set. It asks for the set
code, works out what would change without rendering anything and lists it: the cards that are new, the ones changed
since they were pushed (with what changed: HP, an attack's damage, its options), and the ones no saved project has,
which the push removes. Cards already in the set keep their numbers (a deck names a card by its number), the new ones
go on after the highest number the set holds; taking a card out leaves its number empty and the others keep theirs
(`export.stable_numbers`; the number is not given out again while the set holds a card with it). "Push to
ptcg-sim" sends exactly the list shown, rendering only the cards listed (the list is built with the test the send
makes, so it cannot promise a card is unchanged that the send will render); Shift+click renders every card again.
"Push and publish to site" then uploads it.

### The simulator's rules engine (`engine.py`, `enginecheck.mjs`)

The simulator plays a custom card by reading its text with its rules engine. Whether the engine will run a card made
here is checked with the simulator's own oracle (`scripts/custom-sets/engine-check.mjs`: its attack, Ability and
Trainer classifiers; `enginecheck.mjs` adds its Special Energy parser), run on a clean checkout of the simulator's
`origin/main` kept for it (`<simulator>/.claude/worktrees/cardback-engine-check`, fetched at most every 5 minutes). A
part (an attack with text, an Ability, a Trainer's or Special Energy's effect) is **to test** when the oracle reads a
gap in it, or when its text (with the attack's damage) is not one the card it was made from prints. The oracle reads
text the way the parsers do, so reworded text can pass it and still do nothing in a game (a homebrew Crushing Hammer
did). A part an engine session already proved is not asked about again (`engine/handled.json` in the cache).

- **In the editor** each render is followed by the card's check, under the preview: "Engine: runs all 3 parts", or the
  parts to test and why, with **Test in the engine**. "Check the list in the engine" (by Send to ptcg-sim) checks
  every card of the list and offers to test what needs it.
- **Send to ptcg-sim / Publish to site** with "Teach the engine new card text" on (the default, remembered per
  browser) check the cards whose text is new to the set, compared with the set as it was before the push. Anything to
  test goes to a session at once. A send nobody clicked ("Keep ptcg-sim in sync") checks but starts none.
- **Command line**: `python -m svrestyle engine check sm9-95` (cards as printed), `python -m svrestyle engine check
  --set customhb 532 620` (cards of a set in the simulator's folder, as pushed; `--all`: every card), and `engine fix`
  with the same arguments, which runs the session and prints its progress (Ctrl+C cancels; `--no-land` keeps its
  commits on their branch).

A session is a job. One runs at a time, the others wait behind it, and new parts join the waiting job (up to 40 parts
a session). The editor's dock (bottom right) is a chat with it, and the terminal prints the same events:
1. **worktree**: a new branch `claude/engine-<card>-<id>` from `origin/main` in the simulator's `.claude/worktrees/`,
   the cards' set.json records in `.agent/scratch/engine-fix/cards.json`. Nothing is installed.
2. **Claude Code**: a headless session (`claude -p`, Sonnet 5.5 at high effort, permission mode auto, the simulator's
   own CLAUDE.md, project settings and hooks; no user hooks or MCP servers). It reads how the engine runs each part,
   makes it run what it does not (the oracle corrected where it misreads), commits, and ends with `RESULT: done |
   partial | blocked`. For speed it writes and runs **no tests, audits or reviews**: the brief overrides the
   simulator's CLAUDE.md on that, and CI's run on the pull request is the first test of the change. It cannot push
   (`git push`, `gh`, rclone and the publish script are denied).
3. **checks**: the tree must be clean and hold commits; uncommitted work goes back to the session once.
4. **pull request**: rebased onto `origin/main` (a conflict goes back to the session), the branch pushed and a pull
   request to `main` opened with `gh`. The parts go into the ledger with it. Merging it, and the site deploy that
   follows, are yours. The worktree and local branch are removed.

**The chat.** The dock shows what the session says (left), your messages (right), each step, and its tool calls
("Tool calls" hides them). Type in the box and Enter sends (Shift+Enter: a new line); the message reaches the session
at once, through its open input (`--input-format stream-json`), and joins the turn under way. A message sent before
the session starts goes into its brief. **Wait for me** (remembered per browser; any message turns it on for that
session): when the session ends a turn it waits for you instead of finishing, and the dock says so. Reply to give it
more to do, or **Go on** to let it finish, after which the job checks and opens the pull request. Cancel stops it at
any point. A session run from the command line takes no messages.

A session that finds every part already runs commits nothing and lands nothing. A blocked or failed one lands nothing
either: work it committed stays on its branch, and the dock says where. The session's own notes are in
`engine/jobs/<id>.log` in the cache. Settings (environment): `SVRESTYLE_ENGINE_MODEL` (`claude-sonnet-5-5`),
`SVRESTYLE_ENGINE_EFFORT` (`high`), `SVRESTYLE_ENGINE_PERMISSION` (`auto`), `SVRESTYLE_ENGINE_TIMEOUT` (s, 3 h, waiting
for you included), `SVRESTYLE_ENGINE_BUDGET` (USD, `--max-budget-usd`). Anyone can check a card. Only this machine's
browser, or one holding the publish key, can start, follow or talk to a session.

Options: `--style hybrid` (a V's default, art behind the text), `panel` (the window bar and the type's translucent
panel the SV ex prints have, `frame.sv_panel`: the art under it a + b * art per channel, fitted per type on the SV ex
Double Rares' plain panel against their art window, as `megaex.panel_params` does for Mega ex), `mega` (a GX's default:
the Mega ex frame, Pokemon ex rule) or `border` (a GX kept as printed, Mega Evolution border) - ex only;
`--no-attacks`; `--debug` (ex: mask overlay + JSON report); `--out DIR`.

Supported types: Grass, Fire, Water, Lightning, Psychic, Fighting, Darkness, Metal, Fairy, Dragon, Colorless (Fairy,
which neither target era prints, needs the TCG Live extract: see Fairy below). Tested on the ex side with swsh6-99, swsh9-040, swsh1-138, swsh4-43, swsh3-19,
swsh7-110, swsh8-113, swsh1-1, swsh1-141, swsh10-078, swsh3-99, swsh12.5-065, swshp-SWSH055, swsh10-101, swsh6-58,
swsh6-80, swsh6-97; on the Mega Evolution side with 22 Sun & Moon / Sword & Shield cards (all types but Lightning),
and checked against real me1 cards re-set by the same code (within 1-4 px).

How it works, module by module:
- `swsh.py` - masks the V frame regions; finds the text block by its white glyphs with a black keyline, the
  Ability badge by colour, and cost icons by circle detection on their fixed slots; LaMa rebuilds the art.
- `gx.py` - the same for a Pokemon-GX: the GX frame, its GX attack banner (matched), its dark keylined text from the
  first block's anchor down; also the GX card data (name, stage, TAG TEAM) (see Pokemon-GX above).
- `megaclean.py` - the Mega ex frame (megaex) made clean for a card set on it whole; `exrule.py` - its rule box
  re-lettered as the Pokemon ex rule (see Pokemon-GX above).
- `frame.py` - builds the SV frame from real scans (`refs.py`): border, window bar, weakness row and rule box
  (type-independent), and per type the name bar (name/HP removed), energy icon, panel palette and ink colour; a
  Water print's splash over its border round the panel (`border_splash`).
- `compose.py` / `typeset.py` - lays out name, HP, abilities, attacks (justified effect text, italic reminder
  text, damage), weakness row and footer, with constants measured on SV scans. Justified lines are spread as the SV /
  ME prints spread them (`typeset.spread`, word positions on 95 full lines of 220 prints): a tight line gives up its
  word spaces first (to -1.8 px each), then its letters; a loose line spreads its letters and its word spaces, a space
  taking 1.5 times a letter-space's share, the letters at most 1.2 px past natural. Spreading the letters alone set a
  tight line's letters up to 2 px a letter closer than a loose line's next to it.
- `lifted.py` - HP, damage and weakness-row values, and the energy symbols in effect text, in the print's own
  glyphs: SV / ME figures are proportional and unlike any Gill Sans face, and the symbols print bare in the text's
  ink, so each glyph is lifted off scans (cut out, aligned, averaged at 4x) and placed as fitted on them (figures by
  their advances; symbols from their gap, found by matching the words either side to our layout of the card's own
  text). Built once by `prepare` or the first render (about a minute from the TCG Live extract); a value with a glyph
  never printed (+20) falls back to Gill Sans, a symbol to the icon's symbol in a disc.
  "ex" in effect text ("Pokémon ex", "Beedrill ex", reminder text too) is the bold italic ex mark the prints set in
  the text's ink (Delta Reign's Wimpod me06-010, Norman sv04-168), lifted the same way (kind `ex`, off the SV / ME
  Pokemon printing it; a comma or full stop after it left out) and placed in a gap of `typeset.EX_ADVANCE` (1.64 x
  the text's size, fitted on where the words either side print). Every layout that sets effect text again takes it:
  Pokemon blocks, Trainers, Special Energy, GX edits. "Pokémon-EX" and words with "ex" in them stay letters.
- Energy icons (attack costs, weakness, resistance, retreat, and the ex name-bar type icon) are the Mega Evolution
  ones on both layouts, lifted from real me1 scans (`meframe.COST_ICONS`, `meframe.ICON`); on the Mega Evolution
  layout they also take Mega Evolution's sizes and positions. An attack costing nothing prints an empty grey disc in
  the first cost slot, as SV / ME do (`meframe.FREE`, me01-071 Tyrogue's; a BW Rare's in its own palette).
- `meframe.py` - blank Mega Evolution frames: Mega Evolution cards of one type share the same bar, panel and footer
  texture, so each printed pixel of a base card is taken from another card of the type that has nothing printed
  there (LaMa only for what every card covers); plus the silver Stage 1 / Stage 2 pieces from Kadabra and Alakazam.
- `megaretype.py` - a Mega ex's or Scarlet & Violet ex's print recoloured on another type (see Type above); `inplace.py` - Energy that
  changes type swapped where the print has it; `follow.py` - the costs, weakness and resistance that go with a type.
- `fairy.py` - Fairy's colours, symbol, icons and frames, made from Psychic's (see Fairy above).
- `japanese.py` - Japanese cards: TCGdex's Japanese data, Limitless's scans registered onto the English layout, the
  English print with the same art (twin), the English words (the counterpart card, PokeAPI, Claude); `japrint.py` - the
  English print of one no English card prints, and its holofoil printings; `plates.py` - holofoil plates learnt from
  TCG Live's (see Japanese cards above).
- `retype.py` - a Scarlet & Violet / Mega Evolution regular card's print lifted off its type's frame and set on
  another's (see Type above).
- `stage.py` - Stage pieces, evolution portrait (found on TCGdex) and "Evolves from" line, for every layout.
- `megarule.py` - the Mega Evolution rule as Gen 9 sets such a rule: the panel under the "Evolves from" strip and
  the Mega badge (lifted from the Mega ex prints) that labels it.
- `edit.py` / `gui.py` / `gui.html` - the editor: which fields can change and the checks on them, the local HTTP
  server, and the page.
- `mecompose.py` - the Mega Evolution layout: art window, portrait, Pokedex line (PokeAPI), the vertical spacing of
  abilities and attacks fitted on 45 me1 cards, flavour text; text drawing is shared with `compose.py`.
- `xyex.py` - XY Pokémon-EX -> Scarlet & Violet ex: the XY frame matched off the print and LaMa, the art window laid
  onto the SV one, the art that ran over the XY frame set over the SV one, the card read for `compose.py`.
- `xyframe.py` / `xycompose.py` - Scarlet & Violet / Mega Evolution ex -> XY Pokémon-EX (`--xy`): the XY frame read
  off XY prints (consensus of the type's prints, their own print masked), the SV print taken off the art, the XY layout
  measured on Greninja-EX XY20 (see XY Pokémon-EX above).

For Claude Code sessions on this repo the `sv-restyle` skill (`.claude/skills/sv-restyle/SKILL.md`) runs this.

## Older one-off scripts
`mask-alakazam-ex-mew-065.py` + `lama-inpaint.py`: text removal for Alakazam ex (151 #065); see `HANDOFF.md`.
