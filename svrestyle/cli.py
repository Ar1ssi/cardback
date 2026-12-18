"""svrestyle command line.

  python -m svrestyle prepare --fonts DIR            check dependencies and fonts, download and build every asset
  python -m svrestyle gui [--port 8765] --fonts DIR  editor in the browser: edit attacks, abilities, weakness...
  python -m svrestyle card ID [ID ...] --fonts DIR   render cards (TCGdex ids, e.g. swsh6-99)
      Pokemon V, Pokemon-GX and XY Pokemon-EX become Scarlet & Violet ex cards; XY Mega Evolution Pokemon-EX
      ("M Charizard-EX") become Mega Evolution Mega ex cards; regular Sun & Moon / Sword & Shield Pokemon become Mega
      Evolution regular cards; Trainers before Scarlet & Violet (Items, Supporters, Stadiums, Pokemon Tools)
      become Scarlet & Violet Trainers; Energy before Scarlet & Violet (Basic Energy, Special Energy) becomes Mega
      Evolution Energy (--style, --no-attacks and --debug are for Pokemon only; --foil also works on Energy).
      --style hybrid|panel|border|mega   ex only. hybrid (a V's default): art runs behind the text; panel (an XY
                             Pokemon-EX's default, whose lower art is rebuilt): SV translucent panel, as the ex prints
                             have; mega (a GX's default): the Mega ex frame with the Pokemon ex rule;
                             border: a Pokemon-GX kept as printed, only its border made Mega Evolution's;
                             an XY Mega takes hybrid (its default: the art behind the text) or panel (the Mega ex panel)
      --no-attacks           leave out abilities and attacks (names, text, costs, damage)
      --out DIR              where PNGs go (default ./out); --debug also writes the art-cleaning mask overlay
      --foil                 also write the card's TCG Live holofoil: 1024x1024 front, white plate(s), foil.json
      --xy                   the other way: a Scarlet & Violet / Mega Evolution Pokemon ex becomes an XY
                             (Generation 6) Pokemon-EX (xycompose.py; Water so far)
  python -m svrestyle engine check|fix ID [ID ...] [--set SET_ID] [--all] [--no-land]
      whether the simulator's rules engine runs the cards' text (check), and a headless Claude Code session that tests
      what it may not run, implements it and lands it on the simulator's main, its progress printed (fix; engine.py).
      --set customhb 532 620: those cards of a custom set in the simulator's folder, as pushed (--all: every card)
  every command: --tcglive DIR   take scans from a Pokemon TCG Live extract (its 1024x1024 card fronts) instead of
                                 pokemontcg.io; or set SVRESTYLE_TCGLIVE. Cached apart from web scans.
"""
import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

from . import (badges, cache, energy, fairy, foil, frame, gx, inpaint, layers, lifted, megaretype, megarule, meframe,
               oldwindow, refs, swsh, tcg, trainer, trainerframe, xyex, xyframe)
from . import typeset as ts
from .imaging import save_rgba


def fonts_dir(arg):
    d = arg or os.environ.get("SVRESTYLE_FONTS")
    if not d:
        raise SystemExit("pass --fonts DIR (or set SVRESTYLE_FONTS): a folder of Gill Sans .otf files")
    ts.configure(d)
    return d


def cmd_prepare(a):
    fonts_dir(a.fonts)
    for mod in ("numpy", "PIL", "cv2", "torch"):
        try:
            __import__(mod)
        except ImportError:
            raise SystemExit(f"missing Python package for {mod}: pip install -r requirements.txt")
    print("cache:", cache.CACHE)
    print("model:", inpaint.model_file())
    frame.build_all()
    with_fairy = ["Fairy"] if fairy.available() else []
    print("ex assets built for:", ", ".join(list(refs.TYPES) + with_fairy))
    meframe.build_all()
    print("Mega Evolution assets built for:", ", ".join(list(meframe.POOL) + with_fairy))
    megarule.badge()
    print(f"Mega badge (Mega Evolution rule) lifted from {len(megarule.SOURCES)} Mega ex prints")
    from . import irex
    irex.build_all()
    print("Illustration Rare -> ex frames built for Basic, Stage 1 and Stage 2")
    if tcg.TCGLIVE:
        megaretype.build_all()
        print("Mega ex type change assets built for:", ", ".join(t for t in megaretype.TYPES
                                                               if t in megaretype.SOURCES or with_fairy))
        from . import bwr
        print("Black White Rares made ready to edit:", ", ".join(bwr.warm()) or "none")
    if not with_fairy:
        print("Fairy needs the TCG Live extract (its Energy coins): not built")
    trainerframe.build_all()
    print("Energy frames are built when first used (Team Rocket's Energy, Ignition Energy, Mega Evolution Basic Energy)")
    for layout in oldwindow.LAYOUTS:
        oldwindow.reference(layout)
    for badge, (era, _) in badges.POOL.items():
        badges.look(badge, trainer.ERA_ART[era])
    print("Trainer frames built for:", ", ".join(trainerframe.KINDS), "; older layouts:", ", ".join(oldwindow.LAYOUTS),
          "; badges:", ", ".join(badges.POOL))
    xyframe.build_all()
    print("XY Pokemon-EX frames (--xy) built for:", ", ".join(xyframe.REFS))
    kinds = [k for k in lifted.SOURCES if lifted.load(k) is not None]
    print("print glyphs lifted for:", ", ".join(kinds) or "none (set in Gill Sans)")
    from . import plates
    print("holofoil plates for Japanese cards: " + ("learnt" if plates.available() else
                                                    "not learnt yet: python -m svrestyle plates (about 45 minutes)"))


def default_style(card_id):
    """A Pokemon-GX starts on the Mega ex frame (its rule the Pokemon ex rule); a V in the full art."""
    return "mega" if gx.is_gx(tcg.card(card_id)) else "hybrid"


def is_v(card_id):
    """Whether the card is restyled as a Scarlet & Violet ex: a Pokemon V or a Pokemon-GX (compose.restyles)."""
    from . import compose
    return compose.restyles(tcg.card(card_id))


def is_xy_mega(card_id):
    """Whether the card is an XY Mega Evolution Pokemon-EX, restyled as Mega ex (a Primal Reversion is refused there)."""
    from . import xymega
    c = tcg.card(card_id)
    return c.get("category") == "Pokemon" and xymega.takes_name(c.get("name"))


def render_xy_mega(card_id, out, attacks=True, debug=False, style="hybrid"):
    """-> PNG path of the XY Mega restyled as Mega ex (xymega.py) in style (xymega.STYLES). debug: also its mask
    overlay and a JSON report."""
    from . import xymega
    img, report = xymega.render(card_id, attacks=attacks, style=style)
    stem = f"{card_id}-{file_slug(report['card']['name'])}-mega-{style}" + ("" if attacks else "-no-attacks")
    path = out / f"{stem}.png"
    save_rgba(img, path)
    if debug:
        scan = tcg.scan(card_id)
        mask, det = xymega.text_mask(scan, tcg.card(card_id))
        save_rgba(swsh.overlay(scan, mask), out / f"{stem}-mask.png")
        (out / f"{stem}-report.json").write_text(json.dumps({**report, "art_detection": det}, default=str, indent=1,
                                                            ensure_ascii=False))
    return path


def is_vmax(card_id):
    """Whether the card is a Pokemon VMAX (kept as printed, vmaxedit.py: the editor edits it)."""
    from . import vmaxedit
    return vmaxedit.is_vmax(tcg.card(card_id))


def is_vstar(card_id):
    """Whether the card is a Pokemon VSTAR (kept as printed, vstaredit.py: the editor edits it)."""
    from . import vstaredit
    return vstaredit.is_vstar(tcg.card(card_id))


def is_illustration_rare(card_id):
    """Whether the card is a Scarlet & Violet Illustration Rare, made a Pokemon ex (irex.py)."""
    from . import irex
    return irex.carries(card_id)


def render_illustration_ex(card_id, out, want_foil=False):
    """-> (PNG path, foil.json path or None) of the Illustration Rare made ex: its own print, the Special Illustration
    Rare ex frame laid on; its holofoil its own plates with the ex frame's laid on (irex.build_foil)."""
    from . import irex, modern
    card = modern.read_card(card_id)
    made = dict(card, make_ex=True)
    img, _ = modern.compose_card(card_id, made, card)
    stem = f"{card_id}-{file_slug(card['prefix'] + ' ' + card['name'])}-ex"
    path = out / f"{stem}.png"
    save_rgba(img, path)
    built = irex.build_foil(card_id, made, img, card) if want_foil else None
    return path, (foil.save(built, out, stem, card_id) if built else None)


def is_trainer(card_id):
    return tcg.card(card_id).get("category") == "Trainer"


def file_slug(name):
    """'Type: Null' -> 'type-null': a colon would name an NTFS stream, not a file."""
    return re.sub(r"[^\w-]+", "-", name.strip().lower()).strip("-")


def is_energy(card_id):
    return tcg.card(card_id).get("category") == "Energy"


def render_energy(card_id, out, want_foil=False):
    """-> (PNG path, foil.json path or None)."""
    with layers.recording() as drawn:
        img, report = energy.compose_card(card_id)
    card = report["card"]
    stem = f"{card_id}-{file_slug(card['name'])}-energy"
    path = out / f"{stem}.png"
    save_rgba(img, path)
    foil_path = None
    if want_foil:
        built = energy.build_foil(card, img, drawn)
        if built["base"] or built["reverse"]:
            foil_path = foil.save(built, out, stem, card_id)
    return path, foil_path


def render_trainer(card_id, out, want_foil=False):
    """-> (PNG path, foil.json path or None)."""
    with layers.recording() as drawn:
        img, report = trainer.compose_card(card_id)
    card = report["card"]
    stem = f"{card_id}-{file_slug(card['name'])}-trainer"
    path = out / f"{stem}.png"
    save_rgba(img, path)
    foil_path = None
    if want_foil:
        if card.get("ace"):
            built = foil.build_ace(card_id, card, img, drawn, trainer.read_card(card_id))
        elif card.get("ace_convert"):
            built = foil.build_ace_convert(card, img, drawn)
        else:
            built = foil.build_trainer(card_id, card, img, drawn)
        if built["base"] or built["reverse"]:
            foil_path = foil.save(built, out, stem, card_id)
    return path, foil_path


def render_xy(card_id, out):
    """Scarlet & Violet / Mega Evolution ex -> XY Pokemon-EX. -> PNG path."""
    from . import xycompose
    img, report = xycompose.compose(card_id)
    path = out / f"{card_id}-{file_slug(report['card']['name'])}-xy-ex.png"
    save_rgba(img, path)
    return path


def cmd_card(a):
    from . import mecompose
    from .compose import Options, compose
    fonts_dir(a.fonts)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.xy:
        failed = 0
        for card_id in a.ids:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    path = render_xy(card_id, out)
                notes = [str(w.message) for w in caught if "torch.jit" not in str(w.message)]
                print(f"{card_id}: {path}" + "".join(f"\n  warning: {n}" for n in notes))
            except (SystemExit, ValueError, cache.DownloadError) as e:
                failed += 1
                print(f"{card_id}: FAILED: {e}", file=sys.stderr)
        if failed:
            raise SystemExit(1)
        return
    failed = 0
    for card_id in a.ids:
        try:
            japanese_id = _japanese(card_id)
            if japanese_id:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    path, foil_path = render_japanese(japanese_id, out, a.foil)
                notes = [str(w.message) for w in caught if "torch.jit" not in str(w.message)]
                print(f"{card_id}: {path}" + (f"\n{card_id}: foil {foil_path}" if foil_path else "")
                      + "".join(f"\n  warning: {n}" for n in notes))
                continue
            if is_energy(card_id):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    path, foil_path = render_energy(card_id, out, a.foil)
                notes = [str(w.message) for w in caught if "torch.jit" not in str(w.message)]
                print(f"{card_id}: {path}" + (f"\n{card_id}: foil {foil_path}" if foil_path else "")
                      + "".join(f"\n  warning: {n}" for n in notes))
                continue
            if is_trainer(card_id):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    path, foil_path = render_trainer(card_id, out, a.foil)
                notes = [str(w.message) for w in caught if "torch.jit" not in str(w.message)]
                print(f"{card_id}: {path}" + (f"\n{card_id}: foil {foil_path}" if foil_path else "")
                      + "".join(f"\n  warning: {n}" for n in notes))
                continue
            if is_xy_mega(card_id):
                from . import xymega
                if a.style not in (None,) + xymega.STYLES:
                    raise SystemExit(f"an XY Mega takes --style {' or '.join(xymega.STYLES)}, not {a.style}")
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    path = render_xy_mega(card_id, out, not a.no_attacks, a.debug, a.style or "hybrid")
                notes = [str(w.message) for w in caught if "torch.jit" not in str(w.message)]
                print(f"{card_id}: {path}" + (f"\n{card_id}: no holofoil for the Mega ex frame (its plates are not "
                                              f"made yet)" if a.foil else "") + "".join(f"\n  warning: {n}" for n in notes))
                continue
            if is_vmax(card_id):
                raise SystemExit(f"{card_id} is a Pokemon VMAX: it is kept as printed and edited in the editor "
                                 "(python -m svrestyle gui; vmaxedit.py), not restyled")
            if is_vstar(card_id):
                raise SystemExit(f"{card_id} is a Pokemon VSTAR: it is kept as printed and edited in the editor "
                                 "(python -m svrestyle gui; vstaredit.py), not restyled")
            if is_illustration_rare(card_id):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    path, foil_path = render_illustration_ex(card_id, out, a.foil)
                notes = [str(w.message) for w in caught if "torch.jit" not in str(w.message)]
                print(f"{card_id}: {path}" + (f"\n{card_id}: foil {foil_path}" if foil_path else "")
                      + "".join(f"\n  warning: {n}" for n in notes))
                continue
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                xy = xyex.is_xy_ex(card_id)            # an XY Pokemon-EX: set as ex like a V, from its own art
                v = xy or is_v(card_id)
                style = a.style or ("panel" if xy else default_style(card_id))   # an XY EX's lower art is LaMa's
                if xy and style not in ("hybrid", "panel"):
                    raise SystemExit(f"an XY Pokemon-EX takes --style hybrid or panel, not {style}")
                opts = Options(style=style, attacks=not a.no_attacks)
                suffix = style + ("" if opts.attacks else "-no-attacks")
                with layers.recording() as drawn:
                    if xy:
                        img, report = xyex.compose_card(card_id, opts)
                    else:
                        img, report = compose(card_id, opts) if v else mecompose.compose_card(card_id, opts.attacks)
            c = report["card"]
            slug = file_slug(c["prefix"] + " " + c["name"])
            stem = f"{card_id}-{slug}-ex-{suffix}" if v else f"{card_id}-{slug}-me" + ("" if opts.attacks else "-no-attacks")
            path = out / f"{stem}.png"
            save_rgba(img, path)
            if a.foil and xy:
                print(f"{card_id}: no holofoil for an XY Pokemon-EX yet (not made)")
            elif a.foil and v and style in ("border", "mega"):
                print(f"{card_id}: no holofoil for the {style} style (its plates are not made yet)")
            elif a.foil:
                built = foil.build(card_id, "ex" if v else "me", img, drawn, c)
                print(f"{card_id}: foil {foil.save(built, out, stem, card_id)}")
            if a.debug and xy:
                scan = tcg.scan(card_id)
                _, mask = xyex.clean_art(card_id)
                save_rgba(swsh.overlay(scan, mask), out / f"{stem}-mask.png")
            elif a.debug and v:
                scan = tcg.scan(card_id)
                record = tcg.card(card_id)
                mask, det = gx.text_mask(scan, record) if gx.is_gx(record) else swsh.text_mask(scan)
                save_rgba(swsh.overlay(scan, mask), out / f"{stem}-mask.png")
                (out / f"{stem}-report.json").write_text(json.dumps({**report, "art_detection": det}, default=str,
                                                                   indent=1, ensure_ascii=False))
            notes = [str(w.message) for w in caught if "torch.jit" not in str(w.message)]
            print(f"{card_id}: {path}" + "".join(f"\n  warning: {n}" for n in notes))
        except (SystemExit, ValueError, cache.DownloadError) as e:
            failed += 1
            print(f"{card_id}: FAILED: {e}", file=sys.stderr)
    if failed:
        raise SystemExit(1)


def _japanese(text):
    """The id the editor would load for what was typed, when it is a Japanese card (gui.canonical: ja-M6-080, or
    the English card printing its art), else None."""
    from . import edit, gui
    if edit.CARD_ID.fullmatch(text or ""):
        return None
    card_id, _ = gui.canonical(text)
    return card_id if card_id != text or edit.JA_CARD_ID.fullmatch(card_id) else None


def render_japanese(card_id, out, with_foil):
    """A Japanese card in English, as the editor renders it (gui.render: its English print, or the English card
    printing its art), and with_foil its holofoil textures. -> (png path, foil json path or None)"""
    from . import gui
    try:
        made = gui.render(card_id, None, holo=bool(with_foil))
    except gui.UserError as e:
        raise SystemExit(str(e)) from e
    png, _, layout, holo = made
    stem = f"{card_id}-english"
    path = out / f"{stem}.png"
    path.write_bytes(png)
    foil_path = None
    if holo:
        record, written, _, _ = holo
        for name, data in written.items():
            (out / name).write_bytes(data)
        foil_path = out / f"{card_id}-{layout}-foil.json"
    return path, foil_path


def cmd_plates(a):
    from . import plates
    plates.main(["--epochs", str(a.epochs)])


def _engine_cards(a):
    """The cards `engine` works on -> engine.check_* result: TCGdex ids as printed, or (--set) a custom set's records
    in the simulator's folder as they were pushed (the ids are then card numbers; --all: every card)."""
    from . import edit, engine, export, gui
    if not a.set:
        if not a.ids:
            raise SystemExit("engine: name TCGdex card ids, or --set SET with card numbers (or --all)")
        return engine.check_items([{"id": i} for i in a.ids], read=gui.read, apply=edit.apply)
    root = gui.sim_sets_dir()
    data = export._set_json(root / a.set) if root else None
    if not data:
        raise SystemExit(f"engine: no set {a.set!r} in the simulator's custom-sets folder (SVRESTYLE_PTCG_SIM)")
    wanted = {n.zfill(3) for n in a.ids}
    records = [r for r in data["cards"] if a.all or r.get("localId") in wanted]
    if not records:
        raise SystemExit("engine: none of those card numbers is in the set (or pass --all)")
    return engine.check_set_records(records, read=gui.read)


def cmd_engine(a):
    from . import engine
    if a.ptcg_sim:
        os.environ["SVRESTYLE_PTCG_SIM"] = a.ptcg_sim
    try:
        result = _engine_cards(a)
    except engine.EngineError as e:
        raise SystemExit(f"engine: {e}") from e
    for card in result["cards"]:
        parts = card.get("parts") or []
        if card.get("error"):
            print(f"{card['id']}: not checked ({card['error']})")
            continue
        print(f"{card['id']} {card['name']}: " + (f"{card['toTest']} of {len(parts)} parts to test" if card["toTest"]
                                                  else f"runs all {len(parts)} parts" if parts else "no text to check"))
        for p in parts:
            print(f"   {'to test' if p['test'] else 'runs   '}  {engine.describe(p)}")
    note = result["engine"]["note"]
    print(f"engine: {engine.REMOTE}/{engine.MAIN} {result['engine']['commit']}" + (f" ({note})" if note else ""))
    if a.action == "check" or not result["toTest"]:
        if a.action == "fix":
            print("nothing to test")
        return
    try:
        job = engine.start_fix(result["cards"], origin="the command line", land=not a.no_land)
    except engine.EngineError as e:
        raise SystemExit(f"engine: {e}") from e
    print(f"engine job {job['id']}: {sum(len(c['parts']) for c in job['cards'])} parts; Ctrl+C cancels")
    after = 0
    try:
        while True:
            view = engine.job_view(job["id"], after)
            for ev in view["events"]:
                lead = "    " if ev["sub"] else ""
                print(f"[{int(ev['t']) // 60:3d}:{int(ev['t']) % 60:02d}] {ev['kind']:<6} {lead}{ev['text']}", flush=True)
            after = view["next"]
            if view["state"] not in ("queued", "running"):
                break
            time.sleep(1)
    except KeyboardInterrupt:
        print("cancelling…", flush=True)
        engine.cancel(job["id"])
        view = engine.wait(job["id"])
    if view.get("pr"):
        pr = view["pr"]
        print(f"pull request to {engine.MAIN}: {pr['url']}" if pr.get("url")
              else f"{view['branch']} pushed, no pull request opened ({pr.get('why')})")
    if view["state"] != "done":
        raise SystemExit(f"engine job {view['state']}: {view.get('error') or ''}".strip())


def cmd_textless(a):
    from . import textless
    fonts_dir(a.fonts)
    textless.main(a.ids + (["--force"] if a.force else []) + (["--regular"] if a.regular else [])
                  + (["--rebanner"] if a.rebanner else []) + (["--seed", str(a.seed)] if a.seed is not None else []))


def cmd_gui(a):
    from . import gui
    fonts_dir(a.fonts)
    if a.ptcg_sim:
        os.environ["SVRESTYLE_PTCG_SIM"] = a.ptcg_sim
    gui.serve(a.port, open_browser=not a.no_browser)


def main(argv=None):
    p = argparse.ArgumentParser(prog="svrestyle", description="Restyle older cards: V and GX -> Scarlet & Violet ex, "
                                                           "XY Mega EX -> Mega ex, regular -> Mega Evolution, "
                                                           "Trainers -> Scarlet & Violet, Energy -> Mega Evolution")
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare", help="check dependencies, download the model, build frame assets")
    pp.add_argument("--fonts")
    pp.set_defaults(func=cmd_prepare)
    pc = sub.add_parser("card", help="render one or more cards")
    pc.add_argument("ids", nargs="+", help="TCGdex card ids, e.g. swsh6-99; Japanese cards by set and number, "
                                           "e.g. M6-080 (made English)")
    pc.add_argument("--fonts")
    pc.add_argument("--style", choices=("hybrid", "panel", "border", "mega"), default=None,
                    help="ex only; default: mega for a Pokemon-GX, panel for an XY Pokemon-EX, hybrid for a V")
    pc.add_argument("--no-attacks", action="store_true")
    pc.add_argument("--out", default="out")
    pc.add_argument("--debug", action="store_true", help="also write the art mask overlay and a JSON report")
    pc.add_argument("--foil", action="store_true", help="also write TCG Live holofoil textures (needs --tcglive): "
                                                         "1024x1024 front, white plates, <card>-foil.json")
    pc.add_argument("--xy", action="store_true", help="Scarlet & Violet / Mega Evolution Pokemon ex -> XY (Generation 6) "
                                                       "Pokemon-EX (Water so far)")
    pc.set_defaults(func=cmd_card)
    pl = sub.add_parser("plates", help="learn holofoil plates from the TCG Live extract's own (for Japanese "
                                       "cards no English card prints: plates.py; about 45 minutes)")
    pl.add_argument("--epochs", type=int, default=16)
    pl.set_defaults(func=cmd_plates)
    pt = sub.add_parser("textless", help="make GX prints' textless art the editor sets their words on: the shiny "
                                         "full arts and the regular prints (Qwen-Image-Edit in a local ComfyUI, "
                                         "start-comfy.py: SVRESTYLE_COMFY)")
    pt.add_argument("ids", nargs="*", help="TCGdex card ids (default: the 36 shiny prints)")
    pt.add_argument("--regular", action="store_true", help="no ids: every regular GX print, newest set first")
    pt.add_argument("--force", action="store_true", help="make them again")
    pt.add_argument("--rebanner", action="store_true", help="only remake the GX prints from the kept no-GX ones")
    pt.add_argument("--seed", type=int, help="Qwen's seed: another try at a print (with --force)")
    pt.add_argument("--fonts")
    pt.set_defaults(func=cmd_textless)
    pg = sub.add_parser("gui", help="open the editor in your browser (served on 127.0.0.1)")
    pg.add_argument("--fonts")
    pg.add_argument("--port", type=int, default=8765)
    pg.add_argument("--no-browser", action="store_true", help="just print the address")
    pg.add_argument("--ptcg-sim", metavar="DIR", help="the ptcg-sim checkout \"Send to ptcg-sim\" writes custom sets "
                                                      "into (or set SVRESTYLE_PTCG_SIM)")
    pg.set_defaults(func=cmd_gui)
    pe = sub.add_parser("engine", help="check cards in the simulator's rules engine (check), and teach it what it may "
                                       "not run (fix: a headless Claude Code session tests it there, implements it, "
                                       "and the change lands on the simulator's main)")
    pe.add_argument("action", choices=("check", "fix"))
    pe.add_argument("ids", nargs="*", help="TCGdex card ids (the cards as printed); with --set, card numbers in the set")
    pe.add_argument("--set", metavar="SET_ID", help="a custom set in the simulator's custom-sets folder (customhb): "
                                                    "its cards as they were pushed, edits and all")
    pe.add_argument("--all", action="store_true", help="with --set: every card of the set")
    pe.add_argument("--no-land", action="store_true", help="fix: no push or pull request: the session's commits stay on its local branch")
    pe.add_argument("--ptcg-sim", metavar="DIR", help="the simulator's git checkout (or set SVRESTYLE_PTCG_SIM)")
    pe.set_defaults(func=cmd_engine)
    for sp in (pp, pc, pg, pl, pe, pt):
        sp.add_argument("--tcglive", metavar="DIR", help="take card scans from this Pokemon TCG Live extract "
                                                         "(1024x1024 fronts; or set SVRESTYLE_TCGLIVE)")
    a = p.parse_args(argv)
    if a.tcglive:
        tcg.TCGLIVE, cache.SOURCE = a.tcglive, "tcglive"
    a.func(a)
