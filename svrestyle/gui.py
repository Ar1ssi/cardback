"""Local web GUI: load a card, edit its name, HP, abilities, attacks (costs, damage, text), weakness, resistance and
retreat, and render it in the ex or Mega Evolution layout (Scarlet & Violet and Mega Evolution cards: edited in
place, see modern.py), with its TCG Live holofoil re-made to fit the edits; or load a Trainer (Item, Supporter,
Stadium, Pokemon Tool), edit its name, type and text, and render it as a Scarlet & Violet Trainer (trainer.py;
a Scarlet & Violet or Mega Evolution Trainer keeps its art and is set again on its kind's frame); or load an Energy card (older Basic or Special Energy is set on a Mega Evolution Energy frame, a Special one with its
name, text, the Energy it provides and frame to edit; Scarlet & Violet / Mega Evolution Energy is kept as printed,
energy.py); or load a Pokemon-GX, kept as printed, its type, name, HP, abilities, attacks and weakness row edited on
its print (gxprint.py, gxedit.py); or a Pokemon VMAX, kept as printed and edited on its print the same way
(vmaxedit.py), or a Pokemon VSTAR (vstaredit.py: its VSTAR Power too); a Pokemon V is restyled as ex, or with its "Keep it a Pokémon V" switch ("keep_v") kept as printed and
edited on its print the same way (vedit.py; it renders and exports as layout "v"); or load an XY Mega
Evolution Pokemon-EX ("M Charizard-EX"), restyled as a Mega Evolution era Mega ex (xymega.py); or import a custom-set
export and restyle or edit every Pokemon, Trainer and Energy card in it. Standard library
only; serves on 127.0.0.1.

  python -m svrestyle gui [--port 8765] [--fonts DIR] [--tcglive DIR] [--ptcg-sim DIR] [--no-browser]

API (JSON in and out unless noted):
  GET  /                      the page (gui.html)
  GET  /api/meta              energy types, limits, weakness/resistance values, whether holofoil is available,
                              the wording terms the page capitalises as you type, whether /api/suggest works,
                              whether a ptcg-sim folder is set for /api/push-set (ptcgSim), whether
                              /api/publish-set can upload to the site's bucket (ptcgSite), whether a publish
                              key (SVRESTYLE_PUBLISH_TOKEN, sent as X-Svrestyle-Key) would unlock both from a
                              browser elsewhere (publishKey), and boot: this run of the server (an address given
                              ?v=<boot> is answered for the browser to keep for good: the icons)
  POST /api/suggest           {text, kind: "attack"|"ability"|"trainer", card?: {name, type, stage, hp}} ->
                              {text, notes: [str]}: the text rewritten in printed-card wording by Claude
                              (wording.suggest: ANTHROPIC_API_KEY, else the Claude Code CLI's login)
  GET  /api/card?id=ID        {id, layout: "ex"|"me"|"modern"|"gx"|"vmax"|"vstar"|"xymega"|"trainer"|"energy", name, card: editable
                              fields}
  GET  /api/find/options      {sets: [{id, name}] newest first, rarities: [str]}: what the card search filters by
  POST /api/find              {name?, filters?: {category|types|stage|suffix|trainerType|regulationMark|rarity|set:
                              [str], hpMin?, hpMax?}, offset?, limit?} -> {total, cards: [{id, name, localId, set,
                              thumb}]}: a TCGdex search (tcg.find), Pokemon and Trainer cards, newest set first
  POST /api/render            {id, edits?, style?, attacks?, foil?, client?, seq?, have?} -> {png: base64, warnings,
                              layout, changes, tag, foil?: {front: URL, base, reverse: {png: base64 white plate (card
                              size), shader, material, cc, textures: {wp, etch?, cf?: URL}} | null}}
                              changes: what differs from the printed card, one line each (edit.changes)
                              client, seq: the page and the number of this render among its own: once the page has
                              asked for a newer one, a render still waiting its turn is not made (409 {superseded})
                              have: the tag of the answer the page holds for this very request: when it still
                              stands the answer is {same: true, tag} alone
                              staged: true (with foil): when the holofoil needs a fill made (LaMa, 2 s and more: a
                              card's first render) the answer is the card alone, with foilPending: true; the page
                              shows it and asks again without `staged` for the holofoil
                              ahead: true: the card is set ahead for a page that does not wait (a card just added
                              to its list): the answer is {ahead: true}, or 409 {gaveWay} when a render somebody
                              waits for came (what it made by then is kept)
                              {hold: true} alone: somebody is at work on the page (its first key or click after a
                              pause): cards being set ahead give way, and none is set for AHEAD_HOLD s
  GET  /api/foil/file/T/NAME  a texture of the render whose foil answer gave token T (1024x1024 PNG)
  GET  /api/foil/shaders.json the game's TPCi/Cards3D shaders as GLSL ES 3.00 (from the extract's WebApp)
  GET  /api/foil/materials.json  its MAT_Cards3D_* materials, texture URLs under /api/foil/tex/
  GET  /api/foil/tex/NAME.png the materials' textures (spectrum, shine, glitter, patterns), lossless
  GET  /api/original/ID.png   the printed card (the scan the render starts from), for comparing
  GET  /api/icon/TYPE.png     the energy icon used on cards (PNG)
  POST /api/follow            {id, edits} -> {abilities, attacks, weakness, resistance}: the card's costs, effect
                              text, weakness and resistance following its edited type (follow.follow), as edits
  POST /api/set               a ptcg-sim custom-set export ({cards: [{id, name, supertype}]}) -> {name, cards:
                              [{id, name, layout | skip}]}; or a set.json this editor exported (export.py) ->
                              also {code, edits, options, foil}: the cards with their edits restored
  POST /api/export-set        {items: [{id, edits?, style?, attacks?, foil?}], title?, code} -> application/zip:
                              the set for ptcg-sim (<set id>/set.json, <nnn>/high.webp + low.webp, CHANGELOG.md;
                              see export.py)
  POST /api/push-set          {items, title?, code, force? (true | "ex" | "v"), allowShrink?} -> a job (GET /api/set-job): the same set
                              written into the simulator's custom-sets folder (SVRESTYLE_PTCG_SIM), which the
                              running simulator reloads; only cards changed since the last push are rendered
                              (export.write_set_dir), every card with force. A push never takes a card out of the
                              set: the cards it holds that the list does not name stay (keep_unlisted). Only cards
                              that cannot be sent again (a set this editor did not write) would be lost: refused,
                              409 {error, drops: {setId, code, incoming, copies, names, message}}, unless allowShrink:
                              the page asks, then sends again with it
  POST /api/publish-set       {items, title?, code, force?, allowShrink?} -> a job: the set pushed as above, then
                              uploaded to the site's bucket by the simulator's scripts/custom-sets/publish.mjs
                              (rclone remote CUSTOM_SETS_R2_REMOTE); the site (Render) picks it up within ~10 s.
                              Fewer cards than the site's copy is refused like fewer than the simulator's
  GET  /api/set-job?job=ID&mark=M  a send or publish job: {id, kind: "push"|"publish", code, setId, state: "running"|
                              "done"|"failed"|"cancelled", phase: "rendering"|"writing"|"uploading", done, total,
                              current, elapsed (s), cancelling, result, error, pushed, mark}. With mark (the mark of
                              the answer the page has) the answer waits, SET_JOB_WAIT s at most, until the job has
                              moved on from it: the page hears of each step as it happens. result (state done) is the push's
                              answer {setId, rendered, reused, written: [path], unchanged, removed: [card folder]},
                              plus published: {sets: [{setId, uploaded, uploadedBytes, reused, skipped, unchanged}],
                              deleted} for a publish. pushed is that answer once the files are in the simulator's
                              folder (a publish that then failed or was cancelled has it). Jobs run in the
                              background (a render takes 10-20 s a card, an upload minutes, tunnels cut a request at
                              ~100 s): the page polls. Asking to start the job a running one is doing follows it
  POST /api/push-plan         {code} -> what pushing every saved project, merged, as that set would change in the
                              simulator's folder, without rendering: {setId, code, title, projects, repeats, incoming,
                              existing, added: [{id, name, lines}], changed: [{id, name, lines}], removed: [{id, name}],
                              moved, unchanged, items}. items is the list to send to /api/push-set or /api/publish-set
                              to push exactly this ("Push all"); cards already in the set keep their numbers
  POST /api/set-job/cancel    {job} -> its progress (cancelling: true). Before the first file is written nothing
                              changes; a publish stops its upload (the site keeps the copy it had); a send that is
                              writing finishes. The three /api/set-job routes need what push-set needs: this
                              machine's browser, or the publish key.
                              push-set and publish-set take engineFix: true to teach the engine the cards whose text
                              is new to the set (below); the job's answer then has engine: {checked, toTest, cards:
                              [{id, name, parts: [line]}], job: engine job id | null, engine, error}
  POST /api/engine-check      {items} -> whether the simulator's rules engine runs the cards' text (engine.py): {engine:
                              {commit, note}, cards: [{id, name, category, parts: [{kind, name, text, verdict, detail,
                              edited, handled, test}], toTest, error?}], toTest}. Anyone may ask
  POST /api/engine-fix        {items} -> an engine job (a headless Claude Code session tests the parts to test in the
                              engine, implements what does not run, and the job opens a pull request to the simulator's main), or
                              {none: true, check} when nothing is to test. Trusted only, like push-set
  GET  /api/engine-job?job=ID&after=N  the job: {id, state: "queued"|"running"|"done"|"failed"|"cancelled"|
                              "interrupted", phase, cards, commits, pr, result, resultText, stats, error,
                              events: [{n, t, kind, text, sub}] from number N on, next, elapsed, position}; no job: the
                              running one, else the next waiting, else the newest ({none: true} when there is none)
  POST /api/engine-job/cancel {job} -> its view: a waiting job is dropped, a running one's process stopped (work the
                              session committed stays on its branch)
  POST /api/engine-job/say    {job, text} -> its view: a message from the user to the session (engine.say); it joins the
                              session's turn, or waits for its brief when it has not started. Turns hold on
  POST /api/engine-job/hold   {job, hold} -> its view: hold on, the session waits for the user (phase "yours") when its
                              turn ends; off ("Go on"), the job carries on. The view has hold and waiting
  POST /api/zip              {items: [{id, edits?, style?, attacks?, foil?}], title?} -> application/zip (with foil
                              also the 1024x1024 front, the white plates and <card>-foil.json, see foil.files), and
                              CHANGELOG.md
  POST /api/changelog         {items, title?} -> text/markdown: every card's changes from its printed card
  GET  /api/projects          {projects: [{name, saved, cards}]}, newest first
  GET  /api/projects?name=N   {name, saved, rev, data}: a saved project (the page's card list, edits and options)
  POST /api/projects          {name, data, client?} -> {name, saved, rev}: save (overwrites a project of that name)
  POST /api/projects/patch    {name, patch, client?} -> {name, saved, rev}: change only what the patch names (see
                              apply_patch), making the project if there is none
  POST /api/projects/delete   {name, renamed?, client?} -> {deleted: name}
  GET  /api/projects/poll?name=N&after=SEQ&client=C  long poll for what happens to the project: answers when there
                              is news past SEQ (or after POLL_WAIT s with none) -> {seq, viewers, events: [{event,
                              data}]}: patch {rev, client, patch}, replaced {rev, client}, renamed {to, client},
                              deleted {client}, viewers {viewers}. after=-1 (or a SEQ it no longer has) -> {seq,
                              viewers, events: [], hello: {rev}} at once: the page reads the project again if its
                              rev differs. (Long polls, not an event stream: Cloudflare quick tunnels hold streams.)
  POST /api/projects/merged   {} -> {id, state: "running"|"done"|"failed"|"cancelled", done, total, current, projects, repeats,
                              failed: [{id, why}], error}: start building every saved project, merged into one list
                              (a card in several: the newest project's copy), as one zip in the background; a build
                              already running is joined. Poll with GET /api/projects/merged?job=ID (same answer)
  POST /api/projects/merged/cancel  {job} -> its progress (cancelling: true): the build stops after the card it is
                              rendering, state "cancelled", and its zip is removed
  GET  /api/projects/merged/file?job=ID  the finished zip (application/zip, as a download): the renders,
                              CHANGELOG.md, and NOT-INCLUDED.txt for cards that could not be rendered
  POST /api/projects/leave    {name, client}: the page is closing (it stops counting as a viewer at once)
  GET  /api/projects/history?name=N  {name, versions: [{id, saved, rev, cards}]}: the project's kept versions,
                              newest first
  POST /api/projects/restore  {name, version, client?} -> {name, saved, rev}: the project as it was in that version
                              (what it is now is kept as a version first)
  GET  /api/projects/trash    {trash: [{id, name, deleted, saved, cards}]}: deleted projects, newest first
  POST /api/projects/undelete {id} -> {name, saved, rev}: a deleted project back, under its name (or "<name>
                              (restored)" when another project has it now)

What the browser may keep: the page, the scripts, the printed cards, the icons and the foil data carry an ETag and
are sent again only when they changed (304 otherwise); an address naming this run (?v=<boot>) or a render's token
(/api/foil/file/) is kept for good; every other answer is of the moment (no-store).

Projects are JSON files under the cache folder (SVRESTYLE_CACHE/projects), so work resumes after a restart. Each
save or patch raises the project's rev; a page that missed some (reconnecting) reads the project again. Before a
project is written over, its file is copied to projects/.history/<project>/: always before a whole save or a
restore, and while patches come in once every HISTORY_EVERY s and once more when work starts again after a break
(the newest HISTORY_KEEP stay). Delete moves the file to projects/.trash/ (the newest TRASH_KEEP stay).
"""
import base64
import contextlib
import copy
import datetime
import functools
import hashlib
import hmac
import importlib
import io
import itertools
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import threading
import time
import warnings
import webbrowser
import zipfile
from collections import OrderedDict, deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image

from . import (bwr, cache, compose, dual, edit, energy, engine, export, foil, follow, gx, gxprint, hybrid, inpaint, irex, japanese, japrint, layers,
               mecompose, meframe, modern, scratch, tcg, trainer, vedit, vmaxedit, vstaredit, wording, xymega)

PAGE = Path(__file__).with_name("gui.html")
STATIC = Path(__file__).with_name("static")
STATIC_TYPES = {".js": "text/javascript; charset=utf-8", ".txt": "text/plain; charset=utf-8"}
# The extract's foil data: the WebApp's translated shaders and materials, and the shaders bundle's textures as
# lossless PNGs (the WebApp's own copies, lossy WebP, when those are missing).
FOIL_DATA = ("WebApp", "web", "data", "foil")
FOIL_TEX = ("pokemon_Pokemon TCG Live", "shadersbundle", "Texture2D")
FOIL_TEX_WEB = ("WebApp", "web", "assets", "foil", "tex")
TEXTURE_NAME = re.compile(r"[A-Za-z0-9_]{1,80}")
FILE_NAME = re.compile(r"[\w.-]{1,120}\.png")
MAX_BODY = 8 << 20
MAX_ZIP_ITEMS = 60
STYLES = ("hybrid", "panel", "border", "mega")     # border: a GX as printed, Mega Evolution border; mega: GX on the
#                                                   Mega ex frame (its rule the Pokemon ex rule)
PROJECT_NAME = re.compile(r"\w[\w .,'()&+#-]{0,59}")
MAX_PROJECT = 4 << 20                 # bytes of one saved project
POLL_WAIT = 20                        # s a poll waits for news before answering with none (tunnels cut at ~100 s)
VIEWER_GONE = POLL_WAIT + 25          # s without a poll after which a page no longer counts as having it open
EVENT_LOG = 200                       # events each project keeps for pages catching up
HISTORY_EVERY = 600                   # s between versions kept while patches come in; also the break that keeps one
HISTORY_KEEP = 100                    # versions kept of each project
TRASH_KEEP = 100                      # deleted projects kept
MERGED_KEEP = 3                       # finished all-projects downloads kept on disk (exports/)
VERSION_ID = re.compile(r"\d{8}-\d{6}-r\d{6,9}")
TRASH_ID = re.compile(r"\d{8}-\d{6}-[\w-]{1,80}")

SIM_SETS = ("client", "src", "assets", "custom-sets")   # where the simulator keeps custom sets, in its checkout
LOOPBACK = ("127.0.0.1", "localhost", "::1")
PUBLISH_SCRIPT = ("scripts", "custom-sets", "publish.mjs")    # the simulator's bucket uploader, in its checkout
PUBLISH_TIMEOUT = 20 * 60             # s: past the script's own 15-minute upload limit, so it reports first
PUBLISH_KEY_HEADER = "X-Svrestyle-Key"  # a custom header: a page elsewhere cannot send it without a CORS preflight
MIN_PUBLISH_KEY = 16                  # characters; a shorter SVRESTYLE_PUBLISH_TOKEN is ignored, it could be guessed
SET_JOB_KEEP = 8                      # finished sends and publishes kept for a page that asks late
CANCEL_POLL = 0.5                     # s between looks at a cancel while the publish script runs
SITE_CHECK_TIMEOUT = 20               # s the bucket's index may take to read before a publish is checked without it
CARD_FILE = re.compile(r"([0-9]{3}|[1-9][0-9]{3})/high\.webp")    # a card of a published set, among the files of the bucket's index

_render_lock = threading.Lock()       # LaMa, fonts and the asset builders are not thread-safe
_push_lock = threading.Lock()         # one write into the simulator's folder at a time
_set_jobs = OrderedDict()             # job id -> a send or publish in the background: the last SET_JOB_KEEP
_set_jobs_lock = threading.Lock()
_renders = OrderedDict()              # request key -> Render; the last few, for zip downloads
_RENDER_CACHE = 48
PNG_LEVEL = 2                         # zlib level of the PNGs made for the page (see _png)
BOOT = secrets.token_hex(4)           # names this run of the server: an address that carries it never changes its
#                                       answer, so a browser may keep that answer for good (icons, foil textures)
FOREVER = "public, max-age=31536000, immutable"
SET_JOB_WAIT = 1.0                    # s a look at a send or publish waits for news of it before answering with none
_latest_render = {}                   # page (its client id) -> the number of the newest render it asked for
_originals = cache.Recent(24 << 20)   # original_png's last answers, by card and its scan file


class UserError(ValueError):
    """A problem with the request, shown to the user as is."""


class PublishError(Exception):
    """The upload to the site's bucket failed (rclone, the network, the bucket), or timed out."""


class DropsCards(Exception):
    """A send or publish would take cards out of a set that is already there: `info` says which copies and how many
    (drops_for). The page asks the user, and asks the server again with allowShrink; a 409."""
    def __init__(self, info):
        super().__init__(info["message"])
        self.info = info


class Superseded(Exception):
    """The page that asked for a render has asked for a newer one since: this one is not made (nobody would see it)."""


class FillNeeded(BaseException):
    """A fill has to be made (LaMa, 2 s and more) for the holofoil of a render asked to answer with the card first
    (render's callers: /api/render with `staged`). Not an Exception: nothing between the fill and the render takes it
    for a fill that failed."""


class GaveWay(BaseException):
    """A render made ahead (nobody waits for it) left the renderer to one somebody waits for."""


# How a card's first render goes: nearly all of it is LaMa's fills (inpaint.py: 2 s each, kept for good once made).
# A render is told by _mode, per thread, what to do when a fill has to be made (inpaint.before_fill, _before_fill):
#   defer: the page asked for the card first (`staged`): a fill for the holofoil (one asked for outside the card's own
#          setting, _setting) is not waited for: FillNeeded, and the page gets the card, then asks for the holofoil
#   ahead: the render is made ahead for a card just added to the list (`ahead`): it stops at a fill, or at the next
#          setting, when a render somebody waits for is queued (_queued) or a page has said somebody is at work
#          (hold_ahead: the page says so at the first key or click, before its render is asked for, so the fill in
#          hand, which cannot be stopped, is over by then): GaveWay; the fills it made are kept
# (The renderer is not handed over during a fill: the asset builders hold locks of their own round theirs.)
_mode = threading.local()
_queued = 0                           # renders somebody waits for that are waiting their turn at the renderer
_queued_lock = threading.Lock()
_held_until = 0.0                     # time.monotonic() until which no card is set ahead (hold_ahead)
AHEAD_HOLD = 5.0                      # s a page's word that somebody is at work holds


def hold_ahead(seconds=AHEAD_HOLD):
    """Somebody is at work on a page: cards being set ahead give way at their next fill, and none is set for
    `seconds`."""
    global _held_until
    _held_until = max(_held_until, time.monotonic() + seconds)


def _wanted():
    """Whether the renderer is wanted by somebody who waits: a card set ahead gives way."""
    return bool(_queued) or time.monotonic() < _held_until


def _queue(n):
    global _queued
    with _queued_lock:
        _queued += n


def _before_fill():
    if getattr(_mode, "ahead", False) and _wanted():
        raise GaveWay("a render somebody waits for came")
    if getattr(_mode, "defer", False) and not getattr(_mode, "setting", 0):
        raise FillNeeded("the holofoil needs a fill")


inpaint.before_fill = _before_fill


@contextlib.contextmanager
def _setting():
    """Round the setting of the card itself (not its holofoil): a fill asked for in here is waited for even by a
    render that answers with the card first: there is no card without it."""
    if getattr(_mode, "ahead", False) and _wanted():
        raise GaveWay("a render somebody waits for came")
    _mode.setting = getattr(_mode, "setting", 0) + 1
    try:
        yield
    finally:
        _mode.setting -= 1


@contextlib.contextmanager
def _deferring():
    """Round a render that is to leave (FillNeeded) rather than wait for a fill for its holofoil."""
    _mode.defer = True
    try:
        yield
    finally:
        _mode.defer = False


class Render(tuple):
    """(png bytes, warnings, layout, holo). holo, when asked for: (foil.json record, {file name: bytes} as
    foil.files writes them, {"base" | "reverse": white plate PNG at card size, for the preview}, the token its
    texture URLs carry)."""
    def __new__(cls, png, notes, layout, holo=None):
        return super().__new__(cls, (png, notes, layout, holo))


# ---------------------------------------------------------------- cards
def layout_of(card_id):
    if scratch.is_scratch(card_id):             # a Trainer made from scratch (scratch.py)
        return "trainer"
    if not edit.valid_card_id(card_id):
        raise UserError(f"{card_id!r} is not a TCGdex card id (like swsh6-99 or sm10-19)")
    try:
        data = tcg.card(card_id)
    except (ValueError, cache.DownloadError) as e:
        raise UserError(str(e)) from e
    if data.get("category") == "Trainer":       # a Scarlet & Violet Trainer too: set again on its own kind's frame
        return "trainer"
    if data.get("category") == "Energy":        # read_card refuses Scarlet & Violet and Mega Evolution Energy
        return "energy"
    if modern.is_modern(card_id):
        return "modern"
    return _pokemon_layout(data.get("name", ""))


def _pokemon_layout(name):
    """An older Pokemon's layout by its name: a Pokemon-GX is kept as printed ("gx", gxprint.py), so is a Pokemon
    VMAX ("vmax", vmaxedit.py) and a Pokemon VSTAR ("vstar", vstaredit.py), an XY Mega
    Evolution Pokemon-EX becomes a Mega ex ("xymega", xymega.py; a Primal Reversion is refused there), a Pokemon V is
    restyled as ex, the rest as Mega Evolution cards."""
    if xymega.takes_name(name):
        return "xymega"
    if gx.SUFFIX.search(str(name)):
        return "gx"
    if vmaxedit.takes_name(name):
        return "vmax"
    if vstaredit.takes_name(name):
        return "vstar"
    return "ex" if compose.takes_name(name) else "me"


READ_KEEP = 600                       # s an answer of read() is kept at least, and up to twice that (not all at once)
_reads = {}                           # card id -> {files, until, serial, layout, card, warnings}: read()'s answers
_reads_lock = threading.Lock()
_read_serials = itertools.count(1)


def _read_files(card_id):
    """What a kept answer of read() stands on, or None for a card whose answer is not kept. A card TCGdex gave is
    read from its record in the cache and, some, its scan (a GX's frame is looked at), and from which sets TCGdex
    lists: while those three files stay as they are the answer is the same. Any other card (Japanese, from TCG
    Live's card database, revealed early, a print TCGdex lacks) has no record there and is read each time."""
    if not edit.valid_card_id(card_id) or japanese.is_japanese(card_id) or scratch.is_scratch(card_id):
        return None
    record = cache.file_key(cache.where("data", f"{card_id}.json"))
    if record is None:
        return None
    return (record, cache.file_key(cache.where("scans", f"{card_id}.png")),
            cache.file_key(cache.where("data", "sets.json")), tcg.TCGLIVE, id(tcg.card), id(tcg.scan))


def _read_kept(card_id):
    """read()'s kept answer for the card, if what it stands on is as it was (and it is not too old); else None."""
    files = _read_files(card_id) if isinstance(card_id, str) else None
    if files is None:
        return None, None
    with _reads_lock:
        held = _reads.get(card_id)
    if held and held["files"] == files and time.monotonic() < held["until"]:
        return held, files
    return None, files


def _read_again(card_id):
    """-> (the kept answer that stands in for a read of the card now, or None; what a new answer would stand on).
    A read may warn (a Trainer's kind guessed, its text missing), and a render or a set's build records those
    warnings as its notes (cache.recording): a kept answer gives them again here, and one kept while nobody recorded
    (its warnings not known) does not stand in while somebody does."""
    log = cache.recording()
    if log is False:
        return None, None
    held, files = _read_kept(card_id)
    if held and (held["warnings"] is not None or log is None):
        for message in held["warnings"] or ():
            warnings.warn(message)
        return held, files
    return None, files


def read(card_id):
    """(layout, card): the card as printed, in the shape its composer and the editor take. Reading some cards takes a
    while (a Pokemon-GX's scan is decoded and its frame compared, 40 ms), and a send, a push plan or a changelog reads
    every card of a set, some twice: an answer is kept while the files it was read from stay as they are
    (_read_files), READ_KEEP s or so, with the warnings the read gave (_read_again). Each caller gets its own copy."""
    held, files = _read_again(card_id)
    if held:
        return held["layout"], copy.deepcopy(held["card"])
    caught = cache.recording()
    caught = caught if isinstance(caught, list) else None
    start = len(caught) if caught is not None else 0
    layout, card = _read(card_id)
    # (the read itself may have fetched its files: kept from the next one on; files just written are not gone by yet)
    if files is not None and files == _read_files(card_id) and all(cache.settled(k) for k in files[:3] if k):
        entry = {"files": files, "until": time.monotonic() + READ_KEEP * (1 + random.random()),
                 "serial": next(_read_serials), "layout": layout, "card": copy.deepcopy(card),
                 "warnings": [w.message for w in caught[start:]] if caught is not None else None}
        with _reads_lock:
            if len(_reads) > 20000:
                _reads.clear()
            was = _reads.get(card_id)
            if was and (was["files"], was["layout"], was["card"]) == (files, layout, card):
                entry["serial"] = was["serial"]      # read again (for its warnings) and the same: the same answer
            _reads[card_id] = entry
    return layout, card


def _read(card_id):
    layout = layout_of(card_id)
    if japanese.is_japanese(card_id):           # a Japanese card the editor cannot make English yet
        from . import japrint
        try:
            why = japrint.refusal(card_id, layout)
        except cache.DownloadError as e:
            raise UserError(str(e)) from e
        if why:
            raise UserError(why)
    if scratch.is_scratch(card_id):             # read each time: a blank Item and its picture's place on disk
        try:
            return layout, scratch.read_card(card_id)
        except SystemExit as e:
            raise UserError(str(e)) from e
    reader = {"ex": compose.read_card, "me": mecompose.read_card, "modern": modern.read_card, "gx": gxprint.read_card,
              "vmax": vmaxedit.read_card, "vstar": vstaredit.read_card,
              "xymega": xymega.read_card, "trainer": trainer.read_card, "energy": energy.read_card}[layout]
    try:
        card = reader(card_id)
    except SystemExit as e:                     # the composers refuse unsupported cards this way
        raise UserError(str(e)) from e
    except cache.DownloadError as e:
        raise UserError(str(e)) from e
    return layout, card


def new_scratch(body):
    """A Trainer made from scratch (scratch.py): {"image": the picture, base64 (a data: URL's too)} -> card_summary of
    the new card, its picture kept on the server."""
    data = body.get("image") if isinstance(body, dict) else None
    if not isinstance(data, str) or not data:
        raise UserError("image: send the picture as base64")
    data = data.split(",", 1)[1] if data.startswith("data:") else data
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError as e:
        raise UserError("image: not base64") from e
    card_id = scratch.save_image(raw)
    return card_summary(card_id)


def find_cards(body):
    """A card search on TCGdex (tcg.find): {"name", "filters", "offset", "limit"} -> {"total", "cards"}."""
    try:
        return tcg.find(body.get("name"), body.get("filters"), body.get("offset", 0), body.get("limit", 48))
    except (ValueError, TypeError, cache.DownloadError) as e:
        raise UserError(str(e)) from e


def find_options():
    """What the search offers to filter by, from TCGdex: the sets (newest first) and the rarities."""
    try:
        return {"sets": tcg.sets(), "rarities": tcg.rarities()}
    except cache.DownloadError as e:
        raise UserError(str(e)) from e


def canonical(card_id):
    """(the id the editor works with, a note or None): an English id as typed; a Japanese card typed as its set and
    number ("M6-080", "M6 80", "ja-M6-80", Limitless's file name "M6_80_R_JP.png" or its address) as its id
    (ja-M6-080); a Japanese card printed in English with the same art as that English card (japanese.twin_of)."""
    text = (card_id or "").strip() if isinstance(card_id, str) else ""
    if edit.CARD_ID.fullmatch(text) or scratch.is_scratch(text):
        return text, None
    m = re.search(r"(?:/tpc/[^/]+/)?([A-Za-z0-9.+-]+?)_(\w+?)_R_JP(?:_\w+)?(?:\.png)?$", text)
    if m:                                              # a Limitless scan's name or address
        text = f"{m.group(1)}-{m.group(2)}"
    ja = text if edit.JA_CARD_ID.fullmatch(text) and japanese.split(text) else None
    ja = japanese.normalise(ja or text)
    if not ja:
        return text, None
    try:
        twin = japanese.twin_of(ja)
    except (ValueError, cache.DownloadError) as e:
        raise UserError(str(e)) from e
    if twin:
        return twin, (f"{japanese.tcgdex_id(ja)} is printed in English with the same art: {twin} "
                      f"({tcg.card(twin).get('set', {}).get('name', '')}), its English print is used")
    return ja, None


def card_summary(card_id):
    card_id, note = canonical(card_id)
    layout, card = read(card_id)
    name = f"{card['prefix']} {card['name']}".strip() + {"gx": " GX", "vmax": vmaxedit.SUFFIX,
                                                           "vstar": vstaredit.SUFFIX}.get(layout, "")
    return {"id": card_id, "note": note, "japanese": japanese.summary(card_id), "layout": layout, "name": name,
            "scratch": bool(card.get("scratch")),
            "type": card.get("type", card.get("kind")), "gen9": modern.is_modern(card_id),
            "energy": card.get("energy"),
            "ace": bool(card.get("ace")), "ace_convert": bool(card.get("ace_convert")),
            "gx": layout == "gx", "vmax": layout == "vmax", "vstar": layout == "vstar", "card": edit.editable(card)}


def _png(arr, mode=None):
    buf = io.BytesIO()
    # (zlib level 2 of 9: the same pixels in half the time of the default 6, the file 5 % larger)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode).save(buf, "PNG", compress_level=PNG_LEVEL)
    return buf.getvalue()


def render(card_id, edits=None, style="hybrid", attacks=True, holo=False, stale=None, ahead=False):
    """-> Render; cached by request. holo: also re-make the card's TCG Live holofoil for this render: the plates
    follow every edit (HP, costs, Ability badge, weakness, resistance and retreat icons are cut out where drawn).
    stale: () -> True once nobody waits for this render any more (the page asked for a newer one): asked when its
    turn comes, after the renders before it, and then it is not made (Superseded).
    ahead: nobody waits for this render (a card just added, set while the page is idle): it gives way (GaveWay) to
    any render somebody does wait for, when its turn comes and before each fill."""
    if style not in STYLES:
        raise UserError(f"style: one of {', '.join(STYLES)}")
    if holo and not tcg.TCGLIVE:
        raise UserError("holofoil needs a Pokemon TCG Live extract: start the GUI with --tcglive DIR "
                        "(or set SVRESTYLE_TCGLIVE)")
    key = json.dumps([card_id, edits, style, bool(attacks), bool(holo)], sort_keys=True, ensure_ascii=False)
    if key in _renders:
        _renders.move_to_end(key)
        return _renders[key]
    waits = not ahead                           # counted while it waits its turn: a render made ahead gives way to it
    _mode.ahead = bool(ahead)
    if waits:
        _queue(1)
    try:
        with _render_lock, warnings.catch_warnings(record=True) as caught, layers.recording() as drawn:
            if waits:
                _queue(-1)
                waits = False
            if key in _renders:                 # made while this one waited its turn (another page, a send)
                return _renders[key]
            if stale and stale():
                raise Superseded("a newer render was asked for")
            if ahead and _wanted():
                raise GaveWay("a render somebody waits for came")
            warnings.simplefilter("always")
            layout, original = read(card_id)    # its warnings shown too (a Trainer's kind guessed, its text missing)
            ace = layout == "trainer" and original.get("ace")
            card = edit.apply(original, edits) if edits else original
            layout, original = kept_v(card_id, layout, original, card)
            if layout == "energy":
                with _setting():
                    img, _ = energy.compose_card(card_id, card=card)
                built = energy.build_foil(card, img, drawn) if holo else None
            elif layout == "trainer":
                with _setting():
                    img, _ = trainer.compose_card(card_id, card=card)
                built = (foil.build_ace(card_id, card, img, drawn, original) if ace
                         else foil.build_ace_convert(card, img, drawn) if card.get("ace_convert")
                         else foil.build_trainer(card_id, card, img, drawn)) if holo else None
            else:
                img, built = pokemon(card_id, layout, card, original, style, attacks, holo)
    finally:
        _mode.ahead = False
        if waits:
            _queue(-1)
    # a dual-type card is set twice (once per type): its warnings once
    notes = list(dict.fromkeys(str(w.message) for w in caught if "torch.jit" not in str(w.message)))
    made = None
    if built:
        record, written = foil.files(built, f"{card_id}-{layout}", card_id)
        plates = {k: _png(foil.card_space(built[k][1]), "L") for k in ("base", "reverse") if built[k]}
        made = (record, written, plates, hashlib.sha256((BOOT + key).encode()).hexdigest()[:20])
    result = Render(_png(img), notes, layout, made)
    _renders[key] = result
    while len(_renders) > _RENDER_CACHE:
        _renders.popitem(last=False)
    return result


def kept_v(card_id, layout, original, card):
    """(layout, original) a card is set by: a Pokemon V its edits keep a V (edit.apply gave vedit's card) is set on
    its print (vedit.LAYOUT, the V as vedit reads it); any other card as read()."""
    if edit.is_v_print(card) and not edit.is_v_print(original):
        return vedit.LAYOUT, vedit.read_card(card_id)
    return layout, original


def pokemon(card_id, layout, card, original, style="hybrid", attacks=True, holo=False):
    """A Pokemon card set ("ex", "me" or "modern" layout, an XY Mega made Mega ex: "xymega", or a GX kept as
    printed: "gx", a VMAX kept as printed: "vmax", a V kept a V: "v") and, with holo, its holofoil: (RGBA, foil.build's
    dict or None: a GX, VMAX or V keeps its print's own, edited (foil.build_gx, foil.build_vmax); none is made yet for
    an XY Mega). A dual-type card (dual.py) is set on each of its types and the two put together along its split,
    foil too."""
    if layout == "vmax":                        # edited on its own print (vmaxedit.py), its own holofoil too
        with layers.recording() as drawn, _setting():
            img = vmaxedit.compose_card(card_id, card, original)[0]
        return img, foil.build_vmax(card_id, card, img, drawn, original) if holo else None
    if layout == vstaredit.LAYOUT:              # a VSTAR: edited on its print (vstaredit.py) as a VMAX is
        with layers.recording() as drawn, _setting():
            img = vstaredit.compose_card(card_id, card, original)[0]
        return img, foil.build_vmax(card_id, card, img, drawn, original, vstaredit) if holo else None
    if layout == vedit.LAYOUT:                  # a V kept a V: edited on its print (vedit.py) as a VMAX is
        with layers.recording() as drawn, _setting():
            img = vedit.compose_card(card_id, card, original)[0]
        return img, foil.build_vmax(card_id, card, img, drawn, original, vedit) if holo else None
    if layout == "gx":                          # edited on its own print (gxedit.py), its own holofoil too
        with layers.recording() as drawn, _setting():
            img = gxprint.compose_card(card_id, card, original)[0]
        return img, foil.build_gx(card_id, card, img, drawn, original) if holo else None

    def one(c):
        with layers.recording() as drawn:
            if layout == "xymega":             # no holofoil made for the Mega ex frame yet
                look = style if style in xymega.STYLES else "hybrid"
                with _setting():
                    return xymega.compose_card(card_id, c, bool(attacks), look)[0], None
            if layout == "modern":
                with _setting():
                    img, _ = modern.compose_card(card_id, c, original)
                if irex.makes(c):               # an Illustration Rare made ex: its own plates, the ex frame's laid on
                    return img, irex.build_foil(card_id, c, img, original) if holo else None
                return img, foil.build_modern(card_id, c, img, drawn, original) if holo else None
            with _setting():
                if layout == "ex":
                    img, _ = compose.compose(card_id, compose.Options(style=style, attacks=bool(attacks)), card=c)
                else:
                    img, _ = mecompose.compose_card(card_id, bool(attacks), card=c)
            if layout == "ex" and style in ("border", "mega"):
                return img, None                # no holofoil re-made for these (border: the print kept)
            return img, foil.build(card_id, layout, img, drawn, c) if holo else None

    if not dual.types(card):
        return one(card)
    if layout == "modern" and (bwr.carries(card_id) or irex.carries(card_id) or japrint.full_art(card_id)):   # no type colour to split: the pair
        return one(dict(card, dual=dual.types(card)))
    (first, first_foil), (second, second_foil) = (one(c) for c in dual.renders(card))
    return dual.blend(first, second), dual.blend_built(first_foil, second_foil)


def follow_type(card_id, edits):
    """What goes with the card's edited type (follow.follow): its costs, effect text, weakness and resistance, as
    edits for the page to take."""
    layout, original = read(card_id)
    if layout in ("trainer", "energy") or not edit.retypes(original):
        raise UserError("only a Pokémon that can change type has a type to follow")
    if layout == "gx":
        raise UserError("a Pokémon-GX is kept as printed: its costs, weakness and resistance stay")
    if layout == "vmax":
        raise UserError("a Pokémon VMAX is kept as printed: its costs, weakness and resistance stay")
    if layout == "vstar":
        raise UserError("a Pokémon VSTAR is kept as printed: its costs, weakness and resistance stay")
    if edits and edit.keeps_v(original, edits):
        raise UserError("a Pokémon V kept as printed: its costs, weakness and resistance stay")
    return follow.follow(original, edit.apply(original, edits) if edits else original)


LAYOUT_NOTES = {"ex": "Restyled as a Scarlet & Violet ex card", "me": "Restyled as a Mega Evolution card",
                "gx": "Kept as printed (Pokémon-GX)", "vmax": "Kept as printed (Pokémon VMAX)",
                "vstar": "Kept as printed (Pokémon VSTAR)",
                vedit.LAYOUT: "Kept as printed (Pokémon V)", "xymega": "Restyled as a Mega Evolution ex card",
                "trainer": "Restyled as a Scarlet & Violet Trainer", "energy": "Restyled as a Mega Evolution Energy"}


_changes = cache.Recent(16 << 20)     # card_changes' last answers


def card_changes(card_id, edits=None, style="hybrid", attacks=True):
    """-> (printed name, [what differs from the printed card]): the restyle itself, then edit.changes. A set's
    changelog asks this of every card at every send: the answer is kept while read()'s answer for the card is (the
    card as printed) and the edits and options are the same."""
    def key(kept):
        try:
            return kept and (card_id, kept["serial"], json.dumps(edits, sort_keys=True, ensure_ascii=False), style,
                             bool(attacks), id(read), id(tcg.card))
        except (TypeError, ValueError):
            return None
    asked = key(_read_again(card_id)[0])         # (with the warnings of the read the kept answer stands in for)
    held = _changes.get(asked) if asked else None
    if held is not None:
        return held[0], list(held[1])
    name, lines = _card_changes(card_id, edits, style, attacks)
    asked = key(_read_kept(card_id)[0])          # (the first read of the card is the one that numbers it)
    if asked:
        _changes.put(asked, (name, tuple(lines)), 200 + len(name) + sum(len(line) for line in lines))
    return name, lines


def _card_changes(card_id, edits=None, style="hybrid", attacks=True):
    layout, original = read(card_id)
    card = edit.apply(original, edits) if edits else original
    layout, original = kept_v(card_id, layout, original, card)    # a V kept a V: its changes from the V as printed
    notes = []
    ja = japanese.summary(card_id)
    if ja:                                     # a Japanese card set in English (japrint.py)
        notes.append(f"Set in English from the Japanese print {ja['id']} ({ja['name']})" +
                     (f": card text as {ja['counterpart']} prints it" if ja["counterpart"] else "") +
                     (f"; machine-translated: {', '.join(ja['translated'])}" if ja["translated"] else ""))
    if layout in LAYOUT_NOTES and not modern.is_modern(card_id):     # a Gen 9 Trainer is set again, not restyled
        if layout == "ex" and style == "border":
            notes.append("Kept as printed with a Mega Evolution border")
        elif layout == "ex" and style == "mega":
            notes.append("Restyled as a Mega Evolution ex card (Pokémon ex rule)")
        else:
            notes.append(LAYOUT_NOTES[layout] + (" (translucent type panel)" if layout in ("ex", "xymega")
                                                 and style == "panel" else ""))
        if layout == "ex" and style != "border" and original.get("gx_attacks"):
            notes.append("GX attack left off: " + ", ".join(a.get("name", "") for a in original["gx_attacks"]))
        if layout == "xymega" and xymega.rule_of(card):
            notes.append("MEGA stage, as XY played it: its rule box says 2 Prize cards")
        if not attacks and layout not in ("trainer", "energy", "gx", "vmax", "vstar", vedit.LAYOUT):
            notes.append("Abilities and attacks left off")
    printed = dict(original, logo=True) if "logo" in original else original     # the print carries its logo
    if original.get("scratch"):                # no print: what it says is all typed in the editor
        return card["name"], ["Made from scratch: own picture on the Scarlet & Violet Trainer frame"] + [
            c for c in edit.changes(printed, card) if not c.startswith("Picture ")]
    return tcg.card(card_id).get("name", card_id), notes + edit.changes(printed, card)


def changelog(items, title=""):
    """Markdown: per card what was changed; cards left as printed listed together at the end."""
    if not isinstance(items, list) or not items:
        raise UserError("items: a non-empty list")
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines, unchanged = [f"# {title.strip() if isinstance(title, str) and title.strip() else 'Cards'}: changelog", "",
                        f"Changes from each printed card, {stamp}.", ""], []
    for it in items:
        if not isinstance(it, dict):
            raise UserError("items: expected objects")
        name, changed = card_changes(it.get("id"), it.get("edits"), it.get("style", "hybrid"), it.get("attacks", True))
        if changed:
            lines += [f"## {name} ({it['id']})", "", *[f"- {c}" for c in changed], ""]
        else:
            unchanged.append(f"{name} ({it['id']})")
    if unchanged:
        lines += ["## Unchanged", "", *[f"- {u}" for u in unchanged], ""]
    return "\n".join(lines)


def original_png(card_id):
    """The printed card as a PNG. Kept while its scan file stays as it is: the page asks for it again at each look
    at the printed card, and making it waits its turn among the renders. A card made from scratch: its picture."""
    if scratch.is_scratch(card_id):
        if not scratch.has_image(card_id):
            raise UserError(f"{card_id}: its picture is not on this server")
        return scratch.original_png(card_id)
    if not edit.valid_card_id(card_id):
        raise UserError(f"{card_id!r} is not a TCGdex card id")
    scan = cache.where("scans", f"{card_id}.png")
    held = _originals.get((card_id, cache.file_key(scan)))
    if held is not None:
        return held
    with _render_lock:                   # the first scan of a card is written to the cache
        try:
            arr = tcg.printed(card_id)   # as printed (a 30th Celebration card with its logo)
        except (ValueError, cache.DownloadError) as e:
            raise UserError(str(e)) from e
    png = _png(arr, "RGBA")
    key = cache.file_key(scan)           # (a Japanese card, a reveal: no scan here, made each time)
    if cache.settled(key):
        _originals.put((card_id, key), png, len(png))
    return png


def render_tag(result):
    """Names a render's answer to the page: a page that holds the answer with this tag (sent as `have`) is told it is
    the same instead of sent it again. Carries BOOT: a server started again (other code) gives every answer anew."""
    png, _, _, made = result
    return f"{BOOT}-{hashlib.sha1(png).hexdigest()[:16]}-{made[3] if made else ''}"


def holo_json(made):
    """The foil part of /api/render's answer: the front's URL and per printing its plate (base64 PNG, card size),
    shader, material, cast-and-cure pattern and texture URLs (for the page's TCG Live shader preview), or null."""
    record, _, plates, token = made
    url = lambda name: f"/api/foil/file/{token}/{name}" if name else None
    out = {"front": url(record["front"])}
    for k in ("base", "reverse"):
        r = record[k]
        out[k] = None if not r else {
            "png": base64.b64encode(plates[k]).decode(), "shader": r["shader"], "material": r["material"],
            "cc": r.get("cc"), "textures": {t: url(r.get(t)) for t in ("wp", "etch", "cf")}}
    return out


def foil_file(token, name):
    """A texture of a recent render's holofoil, by the token its foil answer carried."""
    if not FILE_NAME.fullmatch(name or ""):
        raise UserError("bad texture name")
    for result in reversed(_renders.values()):
        made = result[3]
        if made and made[3] == token and name in made[1]:
            return made[1][name]
    raise LookupError(f"{name}: not among the recent renders (render the card again)")


def _extract_path(*parts):
    if not tcg.TCGLIVE:
        raise UserError("holofoil needs a Pokemon TCG Live extract (--tcglive DIR or SVRESTYLE_TCGLIVE)")
    return Path(tcg.TCGLIVE, *parts)


@functools.lru_cache(maxsize=1)
def foil_shaders():
    path = _extract_path(*FOIL_DATA, "shaders.json")
    if not path.exists():
        raise LookupError(f"{path}: the extract has no WebApp foil shaders")
    return path.read_bytes()


@functools.lru_cache(maxsize=1)
def foil_materials():
    """The extract's materials.json with its texture URLs pointing at /api/foil/tex/."""
    path = _extract_path(*FOIL_DATA, "materials.json")
    if not path.exists():
        raise LookupError(f"{path}: the extract has no WebApp foil materials")
    data = json.loads(path.read_text(encoding="utf-8"))
    for name, meta in data.get("textures", {}).items():
        meta["url"] = f"/api/foil/tex/{name}.png"
    return json.dumps(data).encode()


def foil_texture(name):
    """-> (bytes, content type) of a material texture named in materials.json."""
    if not TEXTURE_NAME.fullmatch(name or "") or name not in json.loads(foil_materials())["textures"]:
        raise UserError(f"unknown foil texture {name!r}")
    png = _extract_path(*FOIL_TEX, f"{name}.png")
    if png.exists():
        return png.read_bytes(), "image/png"
    webp = _extract_path(*FOIL_TEX_WEB, f"{name}.webp")
    if webp.exists():
        return webp.read_bytes(), "image/webp"
    raise LookupError(f"{name}: not in the extract")


def _etag(body):
    """An etag for bytes sent: their digest (a megabyte takes a millisecond)."""
    return hashlib.blake2b(body, digest_size=12).hexdigest()


def _this_run(url):
    """Whether the address carries this run's BOOT (?v=...): its answer can be kept for good."""
    return (parse_qs(url.query).get("v") or [""])[0] == BOOT


def newest_render(client, seq):
    """Notes that the page `client` asked for its render number `seq` -> stale(): whether it has asked for a newer
    one since (render then leaves this one unmade). None for a request that does not say (it is always made)."""
    if not isinstance(client, str) or not 1 <= len(client) <= 80 or not isinstance(seq, int) or isinstance(seq, bool):
        return None
    with _reads_lock:
        if len(_latest_render) > 2000:
            _latest_render.clear()
        _latest_render[client] = max(seq, _latest_render.get(client, seq))
    return lambda: _latest_render.get(client, seq) > seq


def static_file(rel):
    """-> (bytes, content type) of a file under static/ (the page's scripts: three.js, the foil preview)."""
    path = (STATIC / rel).resolve()
    if STATIC.resolve() not in path.parents or path.suffix not in STATIC_TYPES or not path.is_file():
        raise LookupError(f"/static/{rel}: not found")
    return path.read_bytes(), STATIC_TYPES[path.suffix]


@functools.lru_cache(maxsize=64)
def icon_png(type_name):
    """The icon of an energy type, or of a hybrid cost ("Fire|Water": the two cut along the 45° line, hybrid.py)."""
    if hybrid.is_hybrid(type_name):
        try:
            hybrid.check(type_name, edit.ENERGY, "icon")
        except ValueError as e:
            raise UserError(str(e)) from e
    elif type_name not in edit.ENERGY:
        raise UserError(f"unknown energy type {type_name!r}")
    (crop, alpha, *_), _ = meframe.icon(type_name)
    rgba = np.dstack([np.clip(crop, 0, 255), alpha * 255]).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return buf.getvalue()


def import_set(data):
    """Cards of a ptcg-sim custom-set export that need restyling, with the layout each gets; a set.json this editor
    exported comes back with its edits and options too."""
    if not isinstance(data, dict) or not isinstance(data.get("cards"), list):
        raise UserError("expected a custom-set export (a JSON object with a \"cards\" list)")
    if export.is_set_data(data):
        try:
            return export.import_set_data(data, _set_entry)
        except ValueError as e:
            raise UserError(str(e)) from e
    out, seen = [], set()
    for c in data["cards"]:
        cid = c.get("id") if isinstance(c, dict) else None
        if not edit.valid_card_id(cid) or cid in seen:
            continue
        seen.add(cid)
        out.append(_set_entry(cid, c.get("name", ""), c.get("supertype")))
    return {"name": data.get("name", ""), "cards": out}


def _is_ace(cid):
    """Whether a Scarlet & Violet Trainer is an ACE SPEC card (its holofoil can be made); False when TCGdex cannot say."""
    if not modern.is_modern(cid):
        return False
    try:
        return trainer.ACE_RARITY in (tcg.card(cid).get("rarity") or "").lower()
    except (ValueError, cache.DownloadError):
        return False


def _set_entry(cid, name, supertype):
    """A set list's entry: the layout the card gets, or why it is skipped. supertype: the export's or TCGdex's."""
    entry = {"id": cid, "name": name}
    if supertype == "Trainer":
        entry.update(layout="trainer", gen9=modern.is_modern(cid), ace=_is_ace(cid))
    elif supertype == "Energy":
        entry["layout"] = "energy"           # a Scarlet & Violet / Mega Evolution one is kept as printed
    elif supertype not in (None, "Pokémon", "Pokemon"):
        entry["skip"] = "not a Pokémon, Trainer or Energy card"
    elif modern.is_modern(cid):
        entry["layout"] = "modern"
    else:
        entry["layout"] = _pokemon_layout(name)
    return entry


def _current_entries(cards):
    """A saved list as this version sorts it: projects keep each card's entry from their import, so a card once
    skipped (Trainers were, before they could be edited) is looked at again. A card TCGdex can't give stays as saved."""
    out = []
    for c in cards:
        if isinstance(c, dict) and c.get("skip") and edit.valid_card_id(c.get("id")):
            try:
                c = _set_entry(c["id"], c.get("name", ""), tcg.card(c["id"]).get("category"))
            except (ValueError, cache.DownloadError):
                pass
        elif isinstance(c, dict) and c.get("layout") == "ex" and gx.SUFFIX.search(str(c.get("name", ""))):
            c = {k: v for k, v in c.items() if k != "gx"} | {"layout": "gx"}   # saved when GX cards became ex
        elif isinstance(c, dict) and c.get("layout") == "trainer" and ("gen9" not in c or "ace" not in c):
            c = {**c, "gen9": modern.is_modern(c.get("id")), "ace": _is_ace(c.get("id"))}
        out.append(c)
    return out


def export_set(items, title, code):
    """The list as a ptcg-sim custom set (export.py), rendering any card not rendered yet."""
    if not isinstance(items, list) or not items:
        raise UserError("items: a non-empty list")
    if len(items) > MAX_ZIP_ITEMS:
        raise UserError(f"items: at most {MAX_ZIP_ITEMS} per download")
    try:
        return export.export_zip(items, title, code, read=read, render=render, apply=edit.apply, changelog=changelog,
                                 is_ace=_is_ace)
    except ValueError as e:
        raise UserError(str(e)) from e


def sim_sets_dir():
    """The simulator's custom-sets folder, from SVRESTYLE_PTCG_SIM: the simulator's checkout (its
    client/src/assets/custom-sets is used, made if missing) or that folder itself; None when unset or neither."""
    raw = os.environ.get("SVRESTYLE_PTCG_SIM", "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if (path / "client" / "src").is_dir():
        return path.joinpath(*SIM_SETS)
    if path.name == SIM_SETS[-1] and path.is_dir():
        return path
    return None


def _sim_root():
    """The simulator's custom-sets folder; a UserError saying how to set it when it is not known."""
    root = sim_sets_dir()
    if root is None:
        raise UserError("no ptcg-sim folder: start the GUI with SVRESTYLE_PTCG_SIM set to the simulator's folder "
                        "(start-site.bat sets it when the simulator is in Downloads)")
    return root


def _force(value):
    """The request's force: True (render every card again), export.EX_AGAIN (every ex card), export.V_AGAIN (every
    Pokemon V kept a V) or False."""
    return value if value in (export.EX_AGAIN, export.V_AGAIN) else bool(value)


def _write_set(items, title, code, root, force, progress=None, cancelled=None):
    """export.write_set_dir into `root`; the caller holds _push_lock."""
    try:
        return export.write_set_dir(items, title, code, root, read=read, render=render, apply=edit.apply,
                                    changelog=changelog, force=_force(force), progress=progress, cancelled=cancelled,
                                    is_ace=_is_ace, order=saved_order(export.set_id_for(code)))
    except ValueError as e:
        raise UserError(str(e)) from e


def publish_key():
    """SVRESTYLE_PUBLISH_TOKEN: the key that lets a browser outside this machine (through the tunnel) send and
    publish sets, or None when unset or shorter than MIN_PUBLISH_KEY."""
    key = os.environ.get("SVRESTYLE_PUBLISH_TOKEN", "").strip()
    if not key:
        return None
    if len(key) < MIN_PUBLISH_KEY:
        warnings.warn(f"SVRESTYLE_PUBLISH_TOKEN ignored: shorter than {MIN_PUBLISH_KEY} characters", stacklevel=2)
        return None
    return key


def site_remote():
    """The rclone remote of the site's bucket (CUSTOM_SETS_R2_REMOTE, e.g. r2:ptcg-foil/custom-sets), or None."""
    return os.environ.get("CUSTOM_SETS_R2_REMOTE", "").strip() or None


def sim_checkout():
    """The simulator's checkout holding its publish script, or None (sim_sets_dir is <checkout>/client/src/...)."""
    root = sim_sets_dir()
    if root is None:
        return None
    checkout = root.parents[len(SIM_SETS) - 1]
    return checkout if checkout.joinpath(*PUBLISH_SCRIPT).is_file() else None


def _kill_tree(proc):
    """Stops the publish script and the rclone it started: killing node alone would leave rclone uploading."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    proc.communicate()


def _run_publish(node, checkout, set_id, remote, cancelled=None):
    """The publish script's --json report; PublishError on a failure, a timeout or no report. cancelled() -> True
    stops the script and the rclone under it (export.Cancelled): the bucket's index is replaced only when the upload
    is over, so the site keeps the copy it had."""
    proc = subprocess.Popen([node, str(checkout.joinpath(*PUBLISH_SCRIPT)), set_id, "--remote", remote, "--json"],
                            cwd=checkout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
                            errors="replace")
    deadline = time.monotonic() + PUBLISH_TIMEOUT
    while True:
        try:
            out, err = proc.communicate(timeout=CANCEL_POLL)
            break
        except subprocess.TimeoutExpired:
            if cancelled and cancelled():
                _kill_tree(proc)
                raise export.Cancelled from None
            if time.monotonic() > deadline:
                _kill_tree(proc)
                raise PublishError(f"publishing gave no answer in {PUBLISH_TIMEOUT} s; stopped it") from None
    if proc.returncode != 0:
        lines = (err or out or "").strip().splitlines()
        raise PublishError("publishing failed: " + (" | ".join(lines[-5:]) or f"exit status {proc.returncode}"))
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as e:
        raise PublishError(f"the publish script gave no report: {out.strip()[-300:]!r}") from e


# ---------------------------------------------------------------- send and publish, in the background
def site_card_count(remote, set_id):
    """How many cards the site's copy of `set_id` has (the card folders among the files of the bucket's index.json),
    or None: it is not published, or the bucket could not be read in SITE_CHECK_TIMEOUT s (a publish then reports a
    bucket out of reach by itself)."""
    rclone = shutil.which("rclone")
    if rclone is None:
        return None
    try:
        done = subprocess.run([rclone, "cat", f"{remote}/index.json"], capture_output=True, encoding="utf-8",
                              errors="replace", timeout=SITE_CHECK_TIMEOUT)
        index = json.loads(done.stdout) if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    sets = index.get("sets") if isinstance(index, dict) else None
    entry = sets.get(set_id) if isinstance(sets, dict) else None
    files = entry.get("files") if isinstance(entry, dict) else None
    if not isinstance(files, dict):
        return None
    return len({m.group(1) for name in files if (m := CARD_FILE.fullmatch(name))})


def _list_of(names, shown=5):
    return ", ".join(names[:shown]) + (f" and {len(names) - shown} more" if len(names) > shown else "")


def drops_for(kind, items, code, set_id):
    """What sending (kind "push") or publishing (kind "publish") this list would take out of the copies of the set
    that are already there, or None when it takes nothing out. The simulator's copy is compared card by card (the
    cards it was made from, export.dropped_cards); the site's, for a publish, by size: the folders past the end of
    the list go. -> {setId, code, incoming, copies: [{where, cards, dropped}], names: [first few], message}"""
    ids = [it["id"] for it in items]
    existing = export.existing_cards(sim_sets_dir() / set_id)
    names = [name for _, name in export.dropped_cards(existing, ids)] if existing is not None else []
    site = site_card_count(site_remote(), set_id) if kind == "publish" else None
    site_drops = site - len(ids) if site is not None and site > len(ids) else 0
    if not names and not site_drops:
        return None
    copies, lines = [], []
    if names:
        copies.append({"where": "ptcg-sim", "cards": len(existing), "dropped": len(names)})
        lines.append(f"{code} has {len(existing)} cards in ptcg-sim; this list has {len(ids)}: "
                     f"{len(names)} would be removed ({_list_of(names)}).")
    if site_drops:
        copies.append({"where": "the site", "cards": site, "dropped": site_drops})
        lines.append(f"The site has {site} cards of {code}" + ("" if names else f"; this list has {len(ids)}")
                     + f": {site_drops} would be removed" + (" there too." if names else "."))
    return {"setId": set_id, "code": code, "incoming": len(ids), "copies": copies, "names": names[:5],
            "message": " ".join(lines)}


# ---------------------------------------------------------------- the simulator's rules engine (engine.py)
def engine_check(items):
    """Whether the simulator's engine runs the cards' text (engine.check_items) -> the check, for the page."""
    try:
        return engine.public(engine.check_items(items, read=read, apply=edit.apply))
    except engine.EngineError as e:
        raise UserError(str(e)) from e


def engine_fix(items, origin="the editor"):
    """An engine job for what the check of items finds to test -> its view, or {none: true, check} when nothing is."""
    try:
        result = engine.check_items(items, read=read, apply=edit.apply)
        if not result["toTest"]:
            return {"none": True, "check": engine.public(result)}
        return engine.start_fix(result["cards"], origin=origin)
    except engine.EngineError as e:
        raise UserError(str(e)) from e


def engine_job(job_id, after):
    try:
        after = int(after or 0)
    except ValueError:
        after = 0
    return engine.job_view(job_id or None, after) or {"none": True}


def cancel_engine_job(job_id):
    if not isinstance(job_id, str) or not job_id:
        raise UserError("job: the id of an engine job")
    return engine.cancel(job_id)


def say_to_engine_job(job_id, text):
    if not isinstance(job_id, str) or not job_id:
        raise UserError("job: the id of an engine job")
    if not isinstance(text, str):
        raise UserError("text: the message")
    try:
        return engine.say(job_id, text)
    except engine.EngineError as e:
        raise UserError(str(e)) from e


def hold_engine_job(job_id, on):
    if not isinstance(job_id, str) or not job_id:
        raise UserError("job: the id of an engine job")
    return engine.hold(job_id, bool(on))


def _rules_by_id(set_dir):
    """{card id: its text as the engine reads it (engine.rules_of)} of the set already in set_dir."""
    data = export._set_json(set_dir)
    return {rec.get("id"): engine.rules_of(rec) for rec in (data["cards"] if data else []) if isinstance(rec, dict)}


def _engine_after_push(job, set_dir, before, start_fix):
    """The cards of a push whose text is new (not the text the set held before) checked in the engine, and an engine
    job started for what is to test when start_fix -> {checked, toTest, cards: [{id, name, parts: [line]}], job,
    engine, error}. Never fails the push."""
    try:
        data = export._set_json(set_dir)
        new = [rec for rec in (data["cards"] if data else [])
               if isinstance(rec, dict) and engine.rules_of(rec) != before.get(rec.get("id"))]
        out = {"checked": len(new), "toTest": 0, "cards": [], "job": None, "engine": None, "error": None}
        if not new or not engine.available()["check"]:
            return out
        job.update(phase="engine", done=0, total=len(new), current="")
        result = engine.check_set_records(new, read=read)
        out.update(toTest=result["toTest"], engine=result["engine"],
                   cards=[{"id": c["id"], "source": c.get("source"), "name": c["name"],
                           "parts": [engine.describe(p) for p in c["parts"] if p["test"]]}
                          for c in result["cards"] if c.get("toTest")])
        if result["toTest"] and start_fix and engine.available()["fix"]:
            what = "publish" if job["kind"] == "publish" else "send"
            out["job"] = engine.start_fix(result["cards"], origin=f"the {what} of {job['code']}")["id"]
        return out
    except Exception as e:                       # noqa: BLE001 - the push is done; the page shows why the check is not
        return {"checked": 0, "toTest": 0, "cards": [], "job": None, "engine": None, "error": f"{e}"}


def _running_set_job():
    return next((j for j in _set_jobs.values() if j["state"] == "running"), None)


def _set_job_mark(job):
    """Changes whenever the job's progress does (what the page shows of it but the time gone by)."""
    return f"{job['state']}-{job['phase']}-{job['done']}-{job['total']}-{job['cancel']}-{job['current']}"


def _set_job_view(job):
    end = job.get("ended") or time.time()
    return {"id": job["id"], "kind": job["kind"], "code": job["code"], "setId": job["setId"], "state": job["state"],
            "phase": job["phase"], "done": job["done"], "total": job["total"], "current": job["current"],
            "elapsed": int(end - job["started"]), "cancelling": job["cancel"], "result": job["result"],
            "error": job["error"], "pushed": job["pushed"], "engine": job.get("engine"), "mark": _set_job_mark(job)}


def start_set_job(kind, items, title, code, force=False, allow_shrink=False, engine_fix=False):
    """Send (kind "push": export.write_set_dir into the simulator's folder, which the running simulator reloads) or
    publish (kind "publish": that, then the simulator's publish script uploads the set to the site's bucket) in the
    background: a first render takes 10-20 s a card, an upload minutes, and tunnels cut a request at ~100 s, so the
    page polls set_job_progress. Only cards changed since the last send are rendered (all of them with force, every ex
    card with force "ex"). A
    set that would lose cards is refused (DropsCards) unless allow_shrink. A job already running for the same set and
    kind is joined, not started again; another set's is a UserError: one write into the folder at a time. -> its
    progress"""
    root = _sim_root() if kind == "push" else sim_sets_dir()
    remote = checkout = node = None
    if kind == "publish":
        remote = site_remote()
        if remote is None:
            raise UserError("set CUSTOM_SETS_R2_REMOTE to the site's bucket (e.g. r2:ptcg-foil/custom-sets) to publish")
        checkout = sim_checkout()
        if checkout is None:
            raise UserError("no ptcg-sim checkout with scripts/custom-sets/publish.mjs: set SVRESTYLE_PTCG_SIM to it")
        node = shutil.which("node")
        if node is None:
            raise UserError("node not found on PATH: the publish script runs on Node.js")
    if not isinstance(items, list) or not items:
        raise UserError("items: a non-empty list")
    if len(items) > export.MAX_CARDS:
        raise UserError(f"items: at most {export.MAX_CARDS} cards in a set")
    if not all(isinstance(it, dict) and isinstance(it.get("id"), str) for it in items):
        raise UserError("items: expected objects with an id")
    try:
        set_id = export.set_id_for(code)
    except ValueError as e:
        raise UserError(str(e)) from e
    with _set_jobs_lock:
        running = _running_set_job()
        if running:
            return _joined_or_refused(running, kind, set_id)
    set_dir = sim_sets_dir() / set_id
    # The list's order is only how it looks here: a card in the set keeps its number whatever its place in the list, and
    # a push never takes a card out of the set. set.json lists the cards in display order (export.display_order).
    # Every 1-prize Pokemon and Trainer goes with its holofoil (standard_foil).
    items = standard_foil(keep_unlisted(keep_numbers(items, export.existing_cards(set_dir)), set_dir))
    if len(items) > export.MAX_CARDS:
        raise UserError(f"items: at most {export.MAX_CARDS} cards in a set")
    if not allow_shrink:
        info = drops_for(kind, items, code, set_id)
        if info:
            raise DropsCards(info)
    with _set_jobs_lock:
        running = _running_set_job()
        if running:                                  # another page started one while the check ran
            return _joined_or_refused(running, kind, set_id)
        job = {"id": secrets.token_hex(8), "kind": kind, "code": code, "setId": set_id, "state": "running",
               "phase": "rendering", "done": 0, "total": len(items), "current": "", "started": time.time(),
               "ended": None, "cancel": False, "result": None, "error": None, "pushed": None, "engine": None,
               "engineFix": bool(engine_fix)}
        _set_jobs[job["id"]] = job
        while len(_set_jobs) > SET_JOB_KEEP:
            _set_jobs.popitem(last=False)
        threading.Thread(target=_run_set_job, args=(job, items, title, code, force, (root, checkout, node, remote)),
                         daemon=True).start()
        return _set_job_view(job)


def _joined_or_refused(running, kind, set_id):
    if (running["kind"], running["setId"]) == (kind, set_id):
        return _set_job_view(running)
    raise UserError(f"a {'publish' if running['kind'] == 'publish' else 'send'} of {running['code']} is still "
                    "running: wait for it, or cancel it")


def _run_set_job(job, items, title, code, force, plan):
    """The job's thread: the push, then for a publish the upload, with the push lock held through both so no other
    write changes the files while they go up. The job always ends in state done, failed or cancelled."""
    root, checkout, node, remote = plan

    def cancelled():
        return job["cancel"]

    def progress(phase, done, total, current):
        job.update(phase=phase, done=done, total=total, current=current)
    try:
        with _push_lock:
            before = _rules_by_id(root / job["setId"])
            pushed = _write_set(items, title, code, root, force, progress, cancelled)
            job["pushed"] = pushed
            if job["kind"] == "publish":
                if cancelled():
                    raise export.Cancelled
                job.update(phase="uploading", done=0, total=0, current="")
                report = _run_publish(node, checkout, pushed["setId"], remote, cancelled)
                job["result"] = {**pushed, "published": report}
            else:
                job["result"] = pushed
        # Cards whose text is new to the set: checked in the simulator's engine, and taught to it (engine.py) when
        # the page asked for that (an explicit send or publish, not "Keep ptcg-sim in sync").
        job["engine"] = _engine_after_push(job, root / job["setId"], before, job.get("engineFix"))
        job["state"] = "done"
    except export.Cancelled:
        job["state"] = "cancelled"
    except PublishError as e:
        job["error"], job["state"] = f"sent to ptcg-sim, but {e}", "failed"
    except UserError as e:
        job["error"], job["state"] = str(e), "failed"
    except (Exception, SystemExit) as e:                                    # noqa: BLE001 - the page shows it
        job["error"], job["state"] = f"{type(e).__name__}: {e}", "failed"
    finally:
        job["ended"] = time.time()


def set_job_progress(job_id, mark=None, wait=SET_JOB_WAIT):
    """The job's progress. mark: the mark of the progress the page has: the answer waits (up to `wait` s) until the
    job has moved on from it, so the page hears of each step, and of the end, as it happens, without asking over and
    over."""
    with _set_jobs_lock:
        job = _set_jobs.get(job_id)
    if not job:
        raise LookupError("no such send or publish (the server restarted since?): start it again")
    deadline = time.monotonic() + wait
    while mark and job["state"] == "running" and _set_job_mark(job) == mark and time.monotonic() < deadline:
        time.sleep(0.03)
    return _set_job_view(job)


def cancel_set_job(job_id):
    """Stop a send or publish. Before the first file is written nothing changes; a publish stops its upload (the site
    keeps the copy it had); a send already writing finishes. Cancelling a job that is over changes nothing. -> its
    progress"""
    with _set_jobs_lock:
        job = _set_jobs.get(job_id)
        if not job:
            raise LookupError("no such send or publish (the server restarted since?)")
        if job["state"] == "running":
            job["cancel"] = True
    return _set_job_view(job)


# ---------------------------------------------------------------- a set's own order, arranged by hand
# A set lists its cards in display order (export.display_order) until its order is arranged by hand: that order is
# kept here (by export.order_key, so it holds when cards take other numbers) and every later send or publish follows
# it; a card added since lands where display order puts it.
SET_IMAGE = re.compile(r"(custom[a-z0-9]{2,5})/(\d{3,4})\.webp")


def _order_file(set_id):
    return cache.CACHE / "set-order" / f"{set_id}.json"


def saved_order(set_id):
    """The set's order as arranged by hand ([export.order_key]), or None when it follows display order."""
    try:
        order = json.loads(_order_file(set_id).read_text(encoding="utf-8")).get("order")
    except (OSError, ValueError, AttributeError):
        return None
    return [k for k in order if isinstance(k, str)] if isinstance(order, list) and order else None


def _set_file(set_id):
    """The simulator's set.json of set_id as written (its own order, not by number) -> (path, dict); LookupError."""
    path = _sim_root() / set_id / "set.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise LookupError(f"no set {set_id} in ptcg-sim to arrange: send it first") from e
    if not isinstance(data, dict) or not isinstance(data.get("cards"), list):
        raise LookupError(f"{path} has no cards")
    return path, data


def _code_to_id(code):
    try:
        return export.set_id_for(code)
    except ValueError as e:
        raise UserError(str(e)) from e


def _order_kind(rec):
    if rec.get("category") == "Pokemon":
        return (rec.get("types") or [""])[0]
    return rec.get("trainerType") or rec.get("energyType") or rec.get("category") or ""


def _projects_by_card():
    """{card id: [names of the saved projects that list it]}, the newest saved first."""
    out = {}
    for listed in list_projects()["projects"]:
        try:
            data = load_project(listed["name"]).get("data") or {}
        except (UserError, OSError, ValueError):
            continue
        for c in data.get("cards") or []:
            if isinstance(c, dict) and isinstance(c.get("id"), str) and listed["name"] not in out.get(c["id"], ()):
                out.setdefault(c["id"], []).append(listed["name"])
    return out


def set_order_view(code):
    """The cards of the set in ptcg-sim, in the order it lists them, for arranging -> {setId, code, title, manual,
    cards: [{key, localId, name, category, kind, projects: [the saved projects that list it]}], standard: [key]}."""
    set_id = _code_to_id(code)
    _, data = _set_file(set_id)
    cards = [rec for rec in data["cards"] if isinstance(rec, dict)]
    projects = _projects_by_card()
    return {"setId": set_id, "code": code, "title": data.get("name") or code, "manual": saved_order(set_id) is not None,
            "cards": [{"key": export.order_key(rec), "localId": str(rec.get("localId") or ""), "name": rec.get("name"),
                       "category": rec.get("category"), "kind": _order_kind(rec),
                       "projects": projects.get(export._source_of(rec), [])} for rec in cards],
            "standard": [export.order_key(rec) for rec in export.display_order(cards, _is_ace)]}


def _drop_from_projects(ids):
    """The cards `ids` taken out of every saved project that lists them, with their edits and options (as the page's
    Remove takes them), so no later push puts them back in the set; each project keeps the version before in its
    history. Pages with the project open follow at once. -> [{name, cards: n}]"""
    gone, out = set(ids), []
    for listed in list_projects()["projects"]:
        try:
            data = load_project(listed["name"]).get("data") or {}
        except (UserError, OSError, ValueError):
            continue
        hit = [c["id"] for c in data.get("cards") or [] if isinstance(c, dict) and c.get("id") in gone]
        if not hit:
            continue
        with _project_lock:
            _keep_version(project_file(listed["name"]), always=True)
        patch_project(listed["name"], {"cards": {"removed": hit}, "edits": dict.fromkeys(hit),
                                       "options": dict.fromkeys(hit)})
        out.append({"name": listed["name"], "cards": len(hit)})
    return out


def save_set_order(code, order, publish=False, removed=None):
    """Keep `order` ([key], or None: back to display order) as the set's own order and list the simulator's set.json
    in it at once (only the order of its cards changes); with publish, upload the set to the site too (a job, as
    start_set_job's). removed: [key] of cards taken out of the set first (export.remove_cards: their numbers are left
    empty) and out of every saved project that lists them (_drop_from_projects), so a later push does not put them
    back. -> {setId, manual, changed, removed: [{key, name, localId}], projects: [{name, cards}], job}."""
    set_id = _code_to_id(code)
    if order is not None and not (isinstance(order, list) and all(isinstance(k, str) for k in order)):
        raise UserError("order: a list of card keys, or null for the standard order")
    if removed is not None and not (isinstance(removed, list) and all(isinstance(k, str) for k in removed)):
        raise UserError("removed: a list of card keys")
    removed = list(dict.fromkeys(removed or []))
    if order and removed:
        order = [k for k in order if k not in set(removed)]
    tools = _publish_tools() if publish else None
    with _set_jobs_lock:
        if _running_set_job():
            raise UserError("a send or publish is running: arrange the set when it is over")
    with _push_lock:
        path, data = _set_file(set_id)
        gone = []
        if removed:
            try:
                gone = export.remove_cards(path.parent, removed)
            except ValueError as e:
                raise UserError(str(e)) from e
            path, data = _set_file(set_id)
        file = _order_file(set_id)
        if order:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps({"order": order, "saved": datetime.datetime.now().isoformat(timespec="seconds")},
                                       indent=1), encoding="utf-8")
        else:
            file.unlink(missing_ok=True)
        cards = [rec for rec in data["cards"] if isinstance(rec, dict)]
        listed = export.arranged(cards, saved_order(set_id), _is_ace)
        changed = [r.get("id") for r in listed] != [r.get("id") for r in cards]
        if changed:
            export._write_if_changed(path, json.dumps({**data, "cards": listed}, indent=1, ensure_ascii=False).encode())
    projects = _drop_from_projects([s for s in map(export._source_of, gone) if s])
    job = _start_upload_job(code, set_id, len(listed), tools) if publish else None
    return {"setId": set_id, "manual": saved_order(set_id) is not None, "changed": changed or bool(gone),
            "removed": [{"key": export.order_key(r), "name": r.get("name"), "localId": r.get("localId")} for r in gone],
            "projects": projects, "job": job}


def _publish_tools():
    """(checkout, node, remote) a publish needs; UserError when one is missing."""
    remote = site_remote()
    if remote is None:
        raise UserError("set CUSTOM_SETS_R2_REMOTE to the site's bucket (e.g. r2:ptcg-foil/custom-sets) to publish")
    checkout = sim_checkout()
    if checkout is None:
        raise UserError("no ptcg-sim checkout with scripts/custom-sets/publish.mjs: set SVRESTYLE_PTCG_SIM to it")
    node = shutil.which("node")
    if node is None:
        raise UserError("node not found on PATH: the publish script runs on Node.js")
    return checkout, node, remote


def _start_upload_job(code, set_id, cards, tools):
    """A publish job that renders nothing: the set in ptcg-sim as it is, uploaded to the site's bucket."""
    checkout, node, remote = tools
    with _set_jobs_lock:
        running = _running_set_job()
        if running:
            return _joined_or_refused(running, "publish", set_id)
        job = {"id": secrets.token_hex(8), "kind": "publish", "code": code, "setId": set_id, "state": "running",
               "phase": "uploading", "done": 0, "total": 0, "current": "", "started": time.time(), "ended": None,
               "cancel": False, "result": None, "error": None, "engine": None, "engineFix": False,
               "pushed": {"setId": set_id, "rendered": 0, "reused": cards, "written": [], "unchanged": 0, "removed": []}}
        _set_jobs[job["id"]] = job
        while len(_set_jobs) > SET_JOB_KEEP:
            _set_jobs.popitem(last=False)

    def run():
        try:
            with _push_lock:
                report = _run_publish(node, checkout, set_id, remote, lambda: job["cancel"])
            job["result"], job["state"] = {**job["pushed"], "published": report}, "done"
        except export.Cancelled:
            job["state"] = "cancelled"
        except (Exception, SystemExit) as e:                                # noqa: BLE001 - the page shows it
            job["error"], job["state"] = str(e) if isinstance(e, PublishError) else f"{type(e).__name__}: {e}", "failed"
        finally:
            job["ended"] = time.time()
    threading.Thread(target=run, daemon=True).start()
    return _set_job_view(job)


def set_image(path):
    """A card's small image in the simulator's set (path "<set id>/<number>.webp") -> bytes; LookupError."""
    m = SET_IMAGE.fullmatch(path)
    root = sim_sets_dir()
    if not m or root is None:
        raise LookupError("no such card image")
    try:
        return (root / m.group(1) / m.group(2) / "low.webp").read_bytes()
    except OSError as e:
        raise LookupError("no such card image") from e


def zip_renders(items, title=""):
    if not isinstance(items, list) or not items:
        raise UserError("items: a non-empty list")
    if len(items) > MAX_ZIP_ITEMS:
        raise UserError(f"items: at most {MAX_ZIP_ITEMS} per download")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for it in items:
            if not isinstance(it, dict):
                raise UserError("items: expected objects")
            png, _, layout, made = render(it.get("id"), it.get("edits"), it.get("style", "hybrid"),
                                          it.get("attacks", True), bool(it.get("foil")))
            z.writestr(f"{it['id']}-{layout}.png", png)
            for name, data in (made[1].items() if made else ()):
                z.writestr(name, data)
        z.writestr("CHANGELOG.md", changelog(items, title))
    return buf.getvalue()


# ---------------------------------------------------------------- projects
_project_lock = threading.Lock()


def projects_dir():
    return cache.CACHE / "projects"


def project_file(name):
    if not isinstance(name, str) or not PROJECT_NAME.fullmatch(name.strip()):
        raise UserError("project name: 1-60 letters, digits, spaces or . , ' ( ) & + # -")
    slug = re.sub(r"[^\w-]+", "-", name.strip().lower()).strip("-")
    return projects_dir() / f"{slug}.json"


def _cards(p):
    return len((p.get("data") or {}).get("cards") or [])


def list_projects():
    out = []
    for f in projects_dir().glob("*.json") if projects_dir().exists() else ():
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        out.append({"name": p.get("name", f.stem), "saved": p.get("saved", ""), "cards": _cards(p)})
    return {"projects": sorted(out, key=lambda p: p["saved"], reverse=True)}


def load_project(name):
    f = project_file(name)
    if not f.exists():
        raise UserError(f"no saved project {name.strip()!r}")
    p = json.loads(f.read_text(encoding="utf-8"))
    p.setdefault("rev", 0)
    if isinstance(p.get("data"), dict) and isinstance(p["data"].get("cards"), list):
        p["data"]["cards"] = _current_entries(p["data"]["cards"])
    return p


def _check_data(data):
    if not isinstance(data, dict) or not isinstance(data.get("cards", []), list) \
            or not isinstance(data.get("edits", {}), dict) or not isinstance(data.get("options", {}), dict):
        raise UserError("project data: an object with a \"cards\" list and \"edits\" and \"options\" objects")


def _rev(f):
    try:
        return int(json.loads(f.read_text(encoding="utf-8")).get("rev", 0))
    except (OSError, ValueError, AttributeError):
        return 0


def _write(f, name, data, rev):
    """Write the project atomically (a half-written file would lose the work it was saving). Under _project_lock."""
    saved = datetime.datetime.now().isoformat(timespec="seconds")
    text = json.dumps({"name": name, "saved": saved, "rev": rev, "data": data}, ensure_ascii=False)
    if len(text.encode()) > MAX_PROJECT:
        raise UserError(f"project too large (over {MAX_PROJECT >> 20} MB)")
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, f)
    return {"name": name, "saved": saved, "rev": rev}


def save_project(name, data, client=None):
    _check_data(data)
    f = project_file(name)
    with _project_lock:
        _keep_version(f, always=True)
        out = _write(f, name.strip(), data, _rev(f) + 1 if f.exists() else 1)
        HUB.publish(f.stem, "replaced", {"rev": out["rev"], "client": client})
    return out


def apply_patch(data, patch):
    """The project data with a page's changes made. patch: {cards?: {removed: [id], added: [{index, card}],
    order?: [id]}, edits?: {id: {field: value} | null}, options?: {id: object | null}, setName?, foil?, current?}.
    code: the set code for the ptcg-sim export (export.py).
    A card's edits change field by field, so two people editing different fields of one card both keep theirs; null
    drops a card's edits or options. order is the list as the page has it: the cards it names take the places those
    cards hold, in its order, and cards it does not name (someone else's, just added) keep theirs. The page's
    applyPatch does the same."""
    if not isinstance(patch, dict):
        raise UserError("patch: an object")
    out = json.loads(json.dumps(data))
    out.setdefault("cards", [])
    cards = patch.get("cards")
    if cards is not None:
        if not isinstance(cards, dict) or not isinstance(cards.get("removed", []), list) \
                or not isinstance(cards.get("added", []), list) or not isinstance(cards.get("order", []), list):
            raise UserError("patch cards: {removed: [id], added: [{index, card}], order: [id]}")
        gone = set(cards.get("removed", []))
        out["cards"] = [c for c in out["cards"] if c.get("id") not in gone]
        for add in cards.get("added", []):
            card = add.get("card") if isinstance(add, dict) else None
            if not isinstance(card, dict) or not isinstance(card.get("id"), str):
                raise UserError("patch cards added: {index, card: {id, ...}}")
            if any(c.get("id") == card["id"] for c in out["cards"]):
                continue
            index = add.get("index") if isinstance(add.get("index"), int) else len(out["cards"])
            out["cards"].insert(max(0, min(index, len(out["cards"]))), card)
        out["cards"] = reorder(out["cards"], cards.get("order", []))
    for key in ("edits", "options"):
        changes = patch.get(key)
        if changes is None:
            continue
        if not isinstance(changes, dict):
            raise UserError(f"patch {key}: an object by card id")
        held = out.setdefault(key, {})
        for card_id, value in changes.items():
            if value is None:
                held.pop(card_id, None)
            elif not isinstance(value, dict):
                raise UserError(f"patch {key} {card_id}: an object or null")
            elif key == "edits":
                held[card_id] = {**(held.get(card_id) or {}), **value}
            else:
                held[card_id] = value
    for key in ("setName", "foil", "current", "code"):
        if key in patch:
            out[key] = patch[key]
    return out


def reorder(cards, order):
    rank = {card_id: i for i, card_id in enumerate(order) if isinstance(card_id, str)}
    named = iter(sorted((c for c in cards if c.get("id") in rank), key=lambda c: rank[c["id"]]))
    return [next(named) if c.get("id") in rank else c for c in cards]


def patch_project(name, patch, client=None):
    f = project_file(name)
    with _project_lock:
        held = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"data": {"version": 1}}
        data = apply_patch(held.get("data") or {}, patch)
        _check_data(data)
        _keep_version(f)
        out = _write(f, name.strip(), data, int(held.get("rev", 0)) + 1)
        HUB.publish(f.stem, "patch", {"rev": out["rev"], "client": client, "patch": patch})
    return out


def delete_project(name, renamed=None, client=None):
    """renamed: the name the work was saved under instead, so the others with it open move there, and its
    history with them. A plain delete moves the project to the trash."""
    f = project_file(name)
    to = project_file(renamed) if renamed is not None else None      # checks the name
    with _project_lock:
        if not f.exists():
            raise UserError(f"no saved project {name.strip()!r}")
        if to is not None:
            _move_history(f, to)
            f.unlink()
            HUB.publish(f.stem, "renamed", {"to": renamed.strip(), "client": client})
        else:
            _to_trash(f)
            HUB.publish(f.stem, "deleted", {"client": client})
    return {"deleted": name.strip()}


# ---------------------------------------------------------------- project history and trash
def _history_dir(f):
    return projects_dir() / ".history" / f.stem


def _trash_dir():
    return projects_dir() / ".trash"


def _stamp(t):
    return datetime.datetime.fromtimestamp(t).strftime("%Y%m%d-%H%M%S")


def _time_of(file_id):
    """The time a version's or a trashed project's id starts with (_stamp), or None."""
    try:
        return datetime.datetime.strptime(file_id[:15], "%Y%m%d-%H%M%S")
    except ValueError:
        return None


def _prune(folder, keep):
    for old in sorted(folder.glob("*.json"))[:-keep]:
        old.unlink(missing_ok=True)


def _saved(f):
    """(time, rev) the project file was saved with; its file time when it does not say (a copy has the copy's)."""
    try:
        p = json.loads(f.read_text(encoding="utf-8"))
        return datetime.datetime.fromisoformat(p["saved"]).timestamp(), int(p.get("rev", 0))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return f.stat().st_mtime, _rev(f)


def _keep_version(f, always=False):
    """Copy the project file into its history before it is written over. Pages patch 0.3 s after each change, so
    not each time: when `always` (a whole save, a restore), when the newest version is HISTORY_EVERY older than the
    project, or when the project has not changed for HISTORY_EVERY (the work a break ended on). Versions are named
    by the project's saved time and rev, so their names sort oldest first. Under _project_lock."""
    if not f.exists():
        return
    folder = _history_dir(f)
    versions = sorted(folder.glob("*.json")) if folder.exists() else []
    changed, rev = _saved(f)
    newest = _time_of(versions[-1].stem) if versions else None
    if not (always or newest is None or changed - newest.timestamp() >= HISTORY_EVERY
            or time.time() - changed >= HISTORY_EVERY):
        return
    to = folder / f"{_stamp(changed)}-r{rev:06d}.json"
    if to.exists():                              # kept already (a restore right after another)
        return
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, to)
    _prune(folder, HISTORY_KEEP)


def _move_history(f, to):
    """A renamed project's versions join those of its new name."""
    src, dst = _history_dir(f), _history_dir(to)
    if src == dst or not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for v in src.glob("*.json"):
        if not (dst / v.name).exists():
            os.replace(v, dst / v.name)
    shutil.rmtree(src, ignore_errors=True)
    _prune(dst, HISTORY_KEEP)


def _to_trash(f):
    folder = _trash_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = _stamp(time.time())
    to = folder / f"{stamp}-{f.stem}.json"
    for n in itertools.count(2):
        if not to.exists():
            break
        to = folder / f"{stamp}-{f.stem}-{n}.json"
    os.replace(f, to)
    _prune(folder, TRASH_KEEP)


def list_versions(name):
    f = project_file(name)
    folder = _history_dir(f)
    out = []
    for v in sorted(folder.glob("*.json"), reverse=True) if folder.exists() else ():
        try:
            p = json.loads(v.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        out.append({"id": v.stem, "saved": p.get("saved", ""), "rev": p.get("rev", 0), "cards": _cards(p)})
    return {"name": name.strip(), "versions": out}


def restore_version(name, version, client=None):
    f = project_file(name)
    if not isinstance(version, str) or not VERSION_ID.fullmatch(version):
        raise UserError("version: an id from the project's history")
    v = _history_dir(f) / f"{version}.json"
    with _project_lock:
        if not v.exists():
            raise UserError(f"no version {version} of {name.strip()!r}")
        data = json.loads(v.read_text(encoding="utf-8")).get("data")
        _check_data(data)
        _keep_version(f, always=True)
        out = _write(f, name.strip(), data, _rev(f) + 1 if f.exists() else 1)
        HUB.publish(f.stem, "replaced", {"rev": out["rev"], "client": client})
    return out


def list_trash():
    out = []
    for t in sorted(_trash_dir().glob("*.json"), reverse=True) if _trash_dir().exists() else ():
        deleted = _time_of(t.stem)
        try:
            p = json.loads(t.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        out.append({"id": t.stem, "name": p.get("name", t.stem[16:]), "saved": p.get("saved", ""),
                    "deleted": deleted.isoformat() if deleted else "", "cards": _cards(p)})
    return {"trash": out}


def _free_name(name):
    """name, or "name (restored)", "name (restored 2)"... when a project has it now."""
    if not project_file(name).exists():
        return name
    for n in itertools.count(1):
        tail = " (restored)" if n == 1 else f" (restored {n})"
        free = name[:60 - len(tail)].rstrip() + tail
        if not project_file(free).exists():
            return free


def undelete_project(trash_id):
    if not isinstance(trash_id, str) or not TRASH_ID.fullmatch(trash_id):
        raise UserError("id: a deleted project's id")
    t = _trash_dir() / f"{trash_id}.json"
    with _project_lock:
        if not t.exists():
            raise UserError("no such deleted project (restored already, or emptied from the trash)")
        held = json.loads(t.read_text(encoding="utf-8"))
        _check_data(held.get("data"))
        name = _free_name(str(held.get("name") or "").strip())
        out = _write(project_file(name), name, held["data"], int(held.get("rev", 0)) + 1)
        t.unlink()
    return out


# ---------------------------------------------------------------- every project as one download
_exports = {}                         # job id -> progress of an all-projects zip: the last MERGED_KEEP
_exports_lock = threading.Lock()


def exports_dir():
    return cache.CACHE / "exports"


def merged_items():
    """Every saved project's cards as one list of zip items (like the page's own, see zip_renders). A card in
    several projects comes from the most recently saved one, with that project's edits and options; cards a project
    lists as skipped stay out. -> (items, projects read, repeats left out)"""
    items, seen, projects, repeats = [], set(), 0, 0
    for listed in list_projects()["projects"]:                       # newest saved first
        try:
            data = load_project(listed["name"]).get("data") or {}
        except (UserError, OSError, ValueError):
            continue
        projects += 1
        foil = bool(data.get("foil")) and bool(tcg.TCGLIVE)
        for c in data.get("cards") or []:
            if not isinstance(c, dict) or c.get("skip") or not edit.valid_card_id(c.get("id")):
                continue
            if c["id"] in seen:
                repeats += 1
                continue
            seen.add(c["id"])
            opt = (data.get("options") or {}).get(c["id"]) or {}
            items.append({"id": c["id"], "edits": (data.get("edits") or {}).get(c["id"]),
                          "style": opt.get("style", "hybrid"), "attacks": opt.get("attacks", True),
                          "foil": foil})
    return items, projects, repeats


class _Cancelled(Exception):
    pass


def _export_view(job):
    return {**{k: job[k] for k in ("id", "state", "done", "total", "current", "projects", "repeats")},
            "failed": list(job["failed"]), "error": job.get("error"), "cancelling": job["cancel"]}


def start_merged_zip():
    """Build every saved project, merged (merged_items), as one zip in the background: a card takes 10-20 s to
    render the first time and tunnels cut a request at ~100 s, so the page polls merged_progress. A build already
    running is joined, not started again. -> its progress"""
    with _exports_lock:
        for job in _exports.values():
            if job["state"] == "running" and not job["cancel"]:
                return _export_view(job)
        items, projects, repeats = merged_items()
        if not items:
            raise UserError("no saved project has a card to download")
        job = {"id": secrets.token_hex(8), "state": "running", "done": 0, "total": len(items), "current": "",
               "projects": projects, "repeats": repeats, "failed": [], "file": None, "cancel": False}
        _exports[job["id"]] = job
        while len(_exports) > MERGED_KEEP:
            old = _exports.pop(next(iter(_exports)))
            if old["file"]:
                old["file"].unlink(missing_ok=True)
        for f in exports_dir().glob("*.zip") if exports_dir().exists() else ():       # left by an earlier run
            if f.stem not in _exports:
                f.unlink(missing_ok=True)
        threading.Thread(target=_build_merged, args=(job, items), daemon=True).start()
        return _export_view(job)


def _build_merged(job, items):
    """Render each card and zip it (renders are cached, so a card done before is quick). A card that fails does
    not stop the others: it is listed in NOT-INCLUDED.txt and in the progress."""
    path = exports_dir() / f"{job['id']}.zip"
    made = []
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for it in items:
                if job["cancel"]:
                    raise _Cancelled
                job["current"] = it["id"]
                try:
                    png, _, layout, holo = render(it["id"], it["edits"], it["style"], it["attacks"], it["foil"])
                except (Exception, SystemExit) as e:             # noqa: BLE001 - keep the cards that do render
                    job["failed"].append({"id": it["id"], "why": str(e) or type(e).__name__})
                else:
                    z.writestr(f"{it['id']}-{layout}.png", png)
                    for name, data in (holo[1].items() if holo else ()):
                        z.writestr(name, data)
                    made.append(it)
                job["done"] += 1
            if not made:
                raise UserError("no card could be rendered: " + "; ".join(f"{f['id']}: {f['why']}" for f in job["failed"][:3]))
            z.writestr("CHANGELOG.md", changelog(made, "All projects"))
            if job["failed"]:
                z.writestr("NOT-INCLUDED.txt", "These cards could not be rendered:\n\n"
                           + "\n".join(f"{f['id']}: {f['why']}" for f in job["failed"]) + "\n")
        job["file"], job["state"] = path, "done"
    except _Cancelled:
        job["state"] = "cancelled"
        path.unlink(missing_ok=True)
    except Exception as e:                                       # noqa: BLE001 - the page shows it
        job["error"], job["state"] = (str(e) if isinstance(e, UserError) else f"{type(e).__name__}: {e}"), "failed"
        path.unlink(missing_ok=True)


def merged_progress(job_id):
    with _exports_lock:
        job = _exports.get(job_id)
    if not job:
        raise LookupError("no such download (the server restarted since?): start it again")
    return _export_view(job)


def cancel_merged_zip(job_id):
    """Stop a build: it ends after the card being rendered (a render cannot be stopped halfway) and its zip is
    removed. Cancelling a build that is over changes nothing. -> its progress"""
    with _exports_lock:
        job = _exports.get(job_id)
        if not job:
            raise LookupError("no such download (the server restarted since?)")
        if job["state"] == "running":
            job["cancel"] = True
    return _export_view(job)


def merged_file(job_id):
    with _exports_lock:
        job = _exports.get(job_id)
    if not job or job["state"] != "done" or not job["file"].exists():
        raise LookupError("that download is not ready, or was removed: start it again")
    return job["file"]


# ---------------------------------------------------------------- push all: what it would change
def keep_unlisted(items, set_dir):
    """`items` with the cards the set already in set_dir holds that the list does not name put back where they are in
    the set (export.unlisted_items): a push adds and changes cards, it never takes one out. A card made by hand in
    the simulator's folder, or sent from another list, stays with its number and its files."""
    out = list(items)
    for place, item in export.unlisted_items(set_dir, {it["id"] for it in items}):
        out.insert(min(place, len(out)), item)
    return out


MULTI_PRIZE = (" ex", " EX", " GX", " V", " VMAX", " VSTAR")   # name endings of Pokemon worth more than 1 prize


def takes_reverse(card_id):
    """Whether a card always gets the Gen 8 reverse holo (foil.gen8_plate): a 1-prize Pokemon, a Trainer but an ACE
    SPEC card (its own foil). Energy and multi-prize Pokemon keep the holofoil switch's choice."""
    if scratch.is_scratch(card_id):             # a Trainer, never an ACE SPEC one
        return True
    try:
        layout = layout_of(card_id)
        name = tcg.card(card_id).get("name") or ""
    except (UserError, ValueError, cache.DownloadError):
        return False
    if layout == "trainer":
        return not _is_ace(card_id)
    return layout in ("me", "modern") and not name.endswith(MULTI_PRIZE)


def standard_foil(items):
    """`items` with holofoil on for every card that takes the Gen 8 reverse holo as standard (takes_reverse): a
    push sets it whatever the holofoil switch says. A card the old print made holo keeps its holo."""
    return [it if it.get("foil") or not takes_reverse(it["id"]) else {**it, "foil": True} for it in items]


def keep_numbers(items, existing):
    """`items` in the order of the set already there (export.existing_cards): a card that is in it keeps its number,
    the others follow in the order they came. The merge of the projects lists the newest project first, so its own
    order would renumber the set whenever another project is saved."""
    place = {}
    for i, (source, _) in enumerate(existing or []):
        if source:
            place.setdefault(source, i)
    return (sorted((it for it in items if it["id"] in place), key=lambda it: place[it["id"]])
            + [it for it in items if it["id"] not in place])


def _push_changes(original, after, layout, old, new, stale=False):
    """What differs between a card as it was pushed (its options `old`) and as the list has it now (`new`, from
    export.card_options): the edits' changes, then the options'. stale: True when its images on disk are not the ones
    the set's record names, "foil" when its holofoil there is not known to match it (made outside a push, or its files
    differ from the record): rendered again whatever changed."""
    try:
        before = edit.apply(original, old["edits"]) if old.get("edits") else original
    except ValueError:                                   # edits this version no longer takes
        before = original
    if "logo" in before and "logo" not in (old.get("edits") or {}):
        before = dict(before, logo=True)                 # pushed before the 30th Celebration logo came off: with it
    if edit.is_v_print(before) != edit.is_v_print(after):     # a V's switch turned: the card is set again whole
        lines = [LAYOUT_NOTES[vedit.LAYOUT] if edit.is_v_print(after) else LAYOUT_NOTES["ex"]]
    else:
        lines = edit.changes(before, after)
    if layout in ("ex", "xymega") and (old.get("style") or "hybrid") != new["style"]:
        lines.append(f"Style: {old.get('style') or 'hybrid'} → {new['style']}")
    if bool(old.get("attacks", True)) != new["attacks"]:
        lines.append("Abilities and attacks: " + ("shown" if new["attacks"] else "left off"))
    if bool(old.get("foil")) != new["foil"]:
        lines.append("Holofoil: " + ("on" if new["foil"] else "off"))
    if stale == "foil":
        lines.append("Its holofoil in the set is not known to match the card: made again")
    elif stale:
        lines.append("Its images in the set are not the ones its record names: rendered again")
    return lines or ["Set again (its options changed, the card reads the same)"]


def _plan_card(item, old=None, stale=False):
    """A card of the push plan: {id, name (as the set will name it), lines}. lines: for a new card what differs from
    the printed card (card_changes); for a changed one (old: the options it was pushed with) what differs from that
    push. A card that cannot be read is listed with the reason: the push would fail on it."""
    try:
        layout, original = read(item["id"])
        card = edit.apply(original, item["edits"]) if item.get("edits") else original
        opts = export.card_options(item)
        lines = (card_changes(item["id"], item.get("edits"), opts["style"], opts["attacks"])[1] if old is None
                 else _push_changes(original, card, layout, old, opts, stale))
        return {"id": item["id"], "name": export.card_name(card, layout), "lines": lines}
    except (UserError, ValueError) as e:
        return {"id": item["id"], "name": item["id"], "lines": [f"cannot be read: {e}"]}


def push_all_plan(code):
    """What pushing every saved project, merged (merged_items; the cards already in the set keep their numbers), as
    the set `code` would change in the simulator's folder, worked out from its set.json without rendering anything.
    -> {setId, code, title (the set's name now), projects, repeats, incoming, existing (cards there, None: no set yet),
    added / changed: [{id, name, lines}], removed: [{id, name}] (cards no list can send again: none in a set this editor
    wrote), kept: [{id, name}] (in the set, in no saved project: they stay), moved (cards that get another number),
    unchanged,
    items (what to send to /api/push-set or /api/publish-set to push exactly this)}"""
    root = _sim_root()
    try:
        set_id = export.set_id_for(code)
    except ValueError as e:
        raise UserError(str(e)) from e
    items, projects, repeats = merged_items()
    if not items:
        raise UserError("no saved project has a card to push")
    set_dir = root / set_id
    listed = {it["id"] for it in items}
    items = standard_foil(keep_unlisted(keep_numbers(items, export.existing_cards(set_dir)), set_dir))
    plan = export.plan_set(items, set_dir)
    names = {source: name for source, name in reversed(export.existing_cards(set_dir) or []) if source}
    kept = [{"id": it["id"], "name": names.get(it["id"], it["id"])} for it in items if it["id"] not in listed]
    return {"setId": set_id, "code": code, "title": export.existing_title(set_dir), "projects": projects,
            "repeats": repeats, "incoming": len(items), "existing": plan["existing"],
            "added": [_plan_card(it) for it in plan["added"]],
            "changed": [_plan_card(it, old, stale) for it, old, stale in plan["changed"]],
            "removed": [{"id": source, "name": name} for source, name in plan["removed"]],
            "kept": kept, "moved": plan["moved"], "unchanged": plan["unchanged"], "items": items}


class Room:
    def __init__(self):
        self.seq = 0
        self.log = deque(maxlen=EVENT_LOG)    # (seq, event, data)
        self.viewers = {}                     # client -> time of its last poll


class Hub:
    """What happens to each open project (by project file stem), for the pages polling it."""

    def __init__(self):
        self._cond = threading.Condition()
        self._rooms = {}

    def _room(self, key):
        return self._rooms.setdefault(key, Room())

    def _append(self, room, event, data):
        room.seq += 1
        room.log.append((room.seq, event, data))
        self._cond.notify_all()

    def _viewers(self, room, client=None):
        """Count the pages polling, `client` now one of them; a change in the count is news too."""
        now = time.monotonic()
        before = len(room.viewers)
        for c, seen in list(room.viewers.items()):
            if now - seen > VIEWER_GONE:
                del room.viewers[c]
        if client is not None:
            room.viewers[client] = now
        if len(room.viewers) != before:
            self._append(room, "viewers", {"viewers": len(room.viewers)})
        return len(room.viewers)

    def publish(self, key, event, data):
        with self._cond:
            self._append(self._room(key), event, data)

    def leave(self, key, client):
        with self._cond:
            room = self._room(key)
            if room.viewers.pop(client, None) is not None:
                self._append(room, "viewers", {"viewers": len(room.viewers)})

    def poll(self, key, after, client, rev, wait=POLL_WAIT):
        """-> {seq, viewers, events} once there are events past `after` or `wait` s pass; with hello {rev: rev()}
        at once when `after` is not a point this log can go on from (a new page, a restarted server, a page that
        was away longer than the log is long)."""
        deadline = time.monotonic() + wait
        with self._cond:
            room = self._room(key)
            self._viewers(room, client)
            oldest = room.log[0][0] if room.log else room.seq + 1
            if after < 0 or after > room.seq or after < oldest - 1:
                return {"seq": room.seq, "viewers": len(room.viewers), "events": [], "hello": {"rev": rev()}}
            while True:
                news = [{"event": e, "data": d} for n, e, d in room.log if n > after]
                left = deadline - time.monotonic()
                if news or left <= 0:
                    break
                self._cond.wait(left)
            room.viewers[client] = time.monotonic()
            return {"seq": room.seq, "viewers": len(room.viewers), "events": news}


HUB = Hub()


def poll_project(name, after, client):
    if not isinstance(client, str) or not 1 <= len(client) <= 80:
        raise UserError("poll: a client id")
    try:
        after = int(after)
    except (TypeError, ValueError):
        raise UserError("poll: after=SEQ") from None
    f = project_file(name)
    return HUB.poll(f.stem, after, client, lambda: _rev(f) if f.exists() else 0)


def leave_project(name, client):
    HUB.leave(project_file(name).stem, client)
    return {"left": name.strip()}


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "svrestyle-gui"

    def log_message(self, fmt, *args):          # quiet: one line per error only
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def _send(self, status, body, ctype, etag=None, forever=False):
        """etag: names these bytes (a digest of them): the browser keeps them and asks with the name it holds
        (If-None-Match), and is told they are the same (304) instead of sent them again. forever: the address names
        the bytes (it carries BOOT, or a render's token): the browser never asks again. Anything else is not kept
        (no-store): it is the answer of the moment."""
        tag = f'"{etag}"' if etag else None
        held = [t.strip().removeprefix("W/") for t in (self.headers.get("If-None-Match") or "").split(",")]
        same = bool(tag) and status == HTTPStatus.OK and tag in held
        self.send_response(HTTPStatus.NOT_MODIFIED if same else status)
        if not same:
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", FOREVER if forever else "no-cache" if tag else "no-store")
        if tag:
            self.send_header("ETag", tag)
        self.end_headers()
        if not same:
            self.wfile.write(body)

    def _file(self, path, filename):
        """Send a (large) file in chunks, as a download."""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                shutil.copyfileobj(f, self.wfile, 1 << 20)
        except (BrokenPipeError, ConnectionResetError):          # the page gave up on it
            pass

    def _json(self, obj, status=HTTPStatus.OK):
        self._send(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise UserError("request too large")
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError as e:
            raise UserError(f"invalid JSON: {e}") from e

    def _from_this_machine(self):
        """Whether the request comes from a browser on this machine. The site is often shared through a Cloudflare
        tunnel (start-site.bat), whose requests carry Cf-Connecting-Ip and the tunnel's host name; a DNS-rebinding
        page carries its own host name; a page elsewhere posting here carries its own Origin."""
        if self.headers.get("Cf-Connecting-Ip") or self.headers.get("Cf-Ray"):
            return False
        host, origin = self.headers.get("Host"), self.headers.get("Origin")
        if not host or urlparse(f"//{host}").hostname not in LOOPBACK:
            return False
        return origin is None or urlparse(origin).hostname in LOOPBACK

    def _has_publish_key(self):
        """Whether the request carries SVRESTYLE_PUBLISH_TOKEN in PUBLISH_KEY_HEADER (compared in constant time)."""
        key, sent = publish_key(), self.headers.get(PUBLISH_KEY_HEADER)
        return bool(key and sent) and hmac.compare_digest(sent.strip().encode(), key.encode())

    def _trusted(self):
        """Whether the request may write outside the editor: this machine's browser, or one holding the key."""
        return self._from_this_machine() or self._has_publish_key()

    def _refused(self, what):
        """Answers 403 and returns True unless the request may write outside the editor (_trusted)."""
        if self._trusted():
            return False
        self._json({"error": f"{what} works only in a browser on the machine running the editor or with the publish "
                             "key"}, HTTPStatus.FORBIDDEN)
        return True

    def _can_push(self):
        """/api/push-set writes into the simulator checkout: only for a trusted request, and only when the checkout
        is known."""
        return self._trusted() and sim_sets_dir() is not None

    def _engine_meta(self):
        """/api/meta's engine: {check, fix, why}. Anyone may check a card; an engine session (it lands on the
        simulator's main) is only for a trusted request."""
        state = engine.available()
        return {**state, "fix": state["fix"] and self._trusted()}

    def _can_publish(self):
        """/api/publish-set: as push-set, and the bucket remote and the simulator's publish script are known."""
        return self._can_push() and site_remote() is not None and sim_checkout() is not None

    def _guard(self, fn):
        try:
            fn()
        except UserError as e:
            self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        except ValueError as e:                  # edit.apply's messages
            self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        except LookupError as e:
            self._json({"error": str(e)}, HTTPStatus.NOT_FOUND)
        except Exception as e:                   # noqa: BLE001 - report, keep serving
            self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_GET(self):
        url = urlparse(self.path)

        def go():
            if url.path in ("/", "/index.html"):
                page = PAGE.read_bytes()
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8", _etag(page))
            elif url.path == "/api/meta":
                self._json({"energy": list(edit.ENERGY), "styles": list(STYLES), "ptcgSim": self._can_push(),
                            "ptcgSite": self._can_publish(),
                            "publishKey": publish_key() is not None and sim_sets_dir() is not None,
                            "terms": [term for term, _ in wording.TERMS], "suggest": wording.available(),
                            "limits": {"abilities": edit.MAX_ABILITIES, "attacks": edit.MAX_ATTACKS,
                                       "cost": edit.MAX_COST, "retreat": edit.MAX_RETREAT},
                            "weakness": list(edit.WEAKNESS_VALUES), "resistance": list(edit.RESISTANCE_VALUES),
                            "foil": bool(tcg.TCGLIVE), "engine": self._engine_meta(), "boot": BOOT,
                            "ahead": True, "setRemove": True})
            elif url.path == "/api/find/options":
                self._json(find_options())
            elif url.path == "/api/card":
                self._json(card_summary((parse_qs(url.query).get("id") or [""])[0].strip()))
            elif url.path == "/api/projects":
                name = (parse_qs(url.query).get("name") or [None])[0]
                self._json(load_project(name) if name is not None else list_projects())
            elif url.path.startswith("/api/set-image/"):
                img = set_image(url.path[len("/api/set-image/"):])
                self._send(HTTPStatus.OK, img, "image/webp", _etag(img))
            elif url.path == "/api/set-job":
                if not self._refused("Following a send or publish"):
                    q = parse_qs(url.query)
                    self._json(set_job_progress((q.get("job") or [""])[0], (q.get("mark") or [None])[0]))
            elif url.path == "/api/engine-job":
                if not self._refused("Following an engine session"):
                    q = parse_qs(url.query)
                    self._json(engine_job((q.get("job") or [""])[0], (q.get("after") or ["0"])[0]))
            elif url.path == "/api/projects/merged":
                self._json(merged_progress((parse_qs(url.query).get("job") or [""])[0]))
            elif url.path == "/api/projects/merged/file":
                self._file(merged_file((parse_qs(url.query).get("job") or [""])[0]), "all-projects.zip")
            elif url.path == "/api/projects/poll":
                q = parse_qs(url.query)
                self._json(poll_project((q.get("name") or [""])[0], (q.get("after") or ["-1"])[0],
                                        (q.get("client") or [""])[0]))
            elif url.path == "/api/projects/history":
                self._json(list_versions((parse_qs(url.query).get("name") or [""])[0]))
            elif url.path == "/api/projects/trash":
                self._json(list_trash())
            elif url.path.startswith("/api/original/") and url.path.endswith(".png"):
                png = original_png(url.path[len("/api/original/"):-4])
                self._send(HTTPStatus.OK, png, "image/png", _etag(png))
            elif url.path.startswith("/api/icon/") and url.path.endswith(".png"):
                png = icon_png(unquote(url.path[len("/api/icon/"):-4]))
                self._send(HTTPStatus.OK, png, "image/png", _etag(png), forever=_this_run(url))
            elif url.path.startswith("/api/foil/file/"):         # the token is the render's, of this run: for good
                token, _, name = url.path[len("/api/foil/file/"):].partition("/")
                self._send(HTTPStatus.OK, foil_file(token, name), "image/png", forever=True)
            elif url.path == "/api/foil/shaders.json":
                self._send(HTTPStatus.OK, foil_shaders(), "application/json", _etag(foil_shaders()))
            elif url.path == "/api/foil/materials.json":
                self._send(HTTPStatus.OK, foil_materials(), "application/json", _etag(foil_materials()))
            elif url.path.startswith("/api/foil/tex/") and url.path.endswith(".png"):
                body, ctype = foil_texture(url.path[len("/api/foil/tex/"):-4])
                self._send(HTTPStatus.OK, body, ctype, _etag(body))
            elif url.path.startswith("/static/"):
                body, ctype = static_file(url.path[len("/static/"):])
                self._send(HTTPStatus.OK, body, ctype, _etag(body), forever=_this_run(url))
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        self._guard(go)

    def do_POST(self):
        url = urlparse(self.path)

        def go():
            body = self._body()
            if url.path == "/api/render":
                if body.get("hold") is True:                 # somebody is at work on the page: nothing set ahead
                    hold_ahead()
                    self._json({"held": True})
                    return
                stale = newest_render(body.get("client"), body.get("seq"))
                more = {"stale": stale} if stale else {}
                asked = (body.get("id"), body.get("edits"), body.get("style", "hybrid"), body.get("attacks", True))
                holo, pending = bool(body.get("foil")), False
                try:
                    if body.get("ahead") is True:            # set ahead: nobody waits, and nothing is sent back
                        render(*asked, holo, ahead=True, **more)
                        self._json({"ahead": True})
                        return
                    if holo and body.get("staged") is True:  # the card first, when its holofoil needs a fill
                        try:
                            with _deferring():
                                result = render(*asked, True, **more)
                        except FillNeeded:
                            result, pending = render(*asked, False, **more), True
                    else:
                        result = render(*asked, holo, **more)
                except Superseded as e:
                    self._json({"error": str(e), "superseded": True}, HTTPStatus.CONFLICT)
                    return
                except GaveWay as e:
                    self._json({"error": str(e), "gaveWay": True}, HTTPStatus.CONFLICT)
                    return
                png, notes, layout, made = result
                tag = render_tag(result)
                if body.get("have") == tag:                  # the page holds this answer: not sent again
                    self._json({"same": True, "tag": tag})
                    return
                out = {"png": base64.b64encode(png).decode(), "warnings": notes, "layout": layout, "tag": tag,
                       "changes": card_changes(body.get("id"), body.get("edits"), body.get("style", "hybrid"),
                                               body.get("attacks", True))[1]}
                if made:
                    out["foil"] = holo_json(made)
                if pending:                                  # the page asks again, without `staged`, for the holofoil
                    out["foilPending"] = True
                self._json(out)
            elif url.path == "/api/scratch":
                self._json(new_scratch(body))
            elif url.path == "/api/find":
                self._json(find_cards(body))
            elif url.path == "/api/follow":
                self._json(follow_type(body.get("id"), body.get("edits")))
            elif url.path == "/api/set":
                self._json(import_set(body))
            elif url.path == "/api/suggest":
                try:
                    self._json(wording.suggest(body.get("text"), body.get("kind", "attack"), body.get("card")))
                except wording.SuggestionError as e:
                    self._json({"error": str(e)}, HTTPStatus.BAD_GATEWAY)
            elif url.path == "/api/zip":
                self._send(HTTPStatus.OK, zip_renders(body.get("items"), body.get("title", "")), "application/zip")
            elif url.path == "/api/export-set":
                self._send(HTTPStatus.OK, export_set(body.get("items"), body.get("title", ""), body.get("code")),
                           "application/zip")
            elif url.path in ("/api/push-set", "/api/publish-set"):
                kind = "publish" if url.path == "/api/publish-set" else "push"
                if self._refused("Publish to site" if kind == "publish" else "Send to ptcg-sim"):
                    return
                try:
                    self._json(start_set_job(kind, body.get("items"), body.get("title", ""), body.get("code"),
                                             body.get("force"), body.get("allowShrink") is True,
                                             body.get("engineFix") is True))
                except DropsCards as e:
                    self._json({"error": str(e), "drops": e.info}, HTTPStatus.CONFLICT)
            elif url.path == "/api/set-job/cancel":
                if not self._refused("Cancelling a send or publish"):
                    self._json(cancel_set_job(body.get("job")))
            elif url.path == "/api/engine-check":
                self._json(engine_check(body.get("items")))
            elif url.path == "/api/engine-fix":
                if not self._refused("Teaching the engine"):
                    self._json(engine_fix(body.get("items")))
            elif url.path == "/api/engine-job/cancel":
                if not self._refused("Cancelling an engine session"):
                    self._json(cancel_engine_job(body.get("job")))
            elif url.path == "/api/engine-job/say":
                if not self._refused("Talking to an engine session"):
                    self._json(say_to_engine_job(body.get("job"), body.get("text")))
            elif url.path == "/api/engine-job/hold":
                if not self._refused("Holding an engine session"):
                    self._json(hold_engine_job(body.get("job"), body.get("hold")))
            elif url.path == "/api/set-order":
                if not self._refused("Arranging a set"):
                    self._json(set_order_view(body.get("code")))
            elif url.path == "/api/set-order/save":
                if not self._refused("Arranging a set"):
                    self._json(save_set_order(body.get("code"), body.get("order"), body.get("publish") is True,
                                              body.get("removed")))
            elif url.path == "/api/push-plan":
                if not self._refused("Push all"):
                    self._json(push_all_plan(body.get("code")))
            elif url.path == "/api/changelog":
                self._send(HTTPStatus.OK, changelog(body.get("items"), body.get("title", "")).encode(),
                           "text/markdown; charset=utf-8")
            elif url.path == "/api/projects":
                self._json(save_project(body.get("name"), body.get("data"), body.get("client")))
            elif url.path == "/api/projects/merged":
                self._json(start_merged_zip())
            elif url.path == "/api/projects/merged/cancel":
                self._json(cancel_merged_zip(body.get("job")))
            elif url.path == "/api/projects/patch":
                self._json(patch_project(body.get("name"), body.get("patch"), body.get("client")))
            elif url.path == "/api/projects/delete":
                self._json(delete_project(body.get("name"), body.get("renamed"), body.get("client")))
            elif url.path == "/api/projects/leave":
                self._json(leave_project(body.get("name"), body.get("client")))
            elif url.path == "/api/projects/restore":
                self._json(restore_version(body.get("name"), body.get("version"), body.get("client")))
            elif url.path == "/api/projects/undelete":
                self._json(undelete_project(body.get("id")))
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        self._guard(go)


def make_server(port=8765):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def warm_ahead():
    """Make ahead, in the background, what the Black White Rares' first edits would wait for (bwr.warm, one print at
    a time under the render lock); with the TCG Live extract only (their scans come from it)."""
    if tcg.TCGLIVE:
        threading.Thread(target=bwr.warm, kwargs={"lock": _render_lock}, name="bwr-warm", daemon=True).start()


def load_ahead():
    """What the first render of a run of the editor would wait for, loaded in a thread of its own when it starts
    (serve): torch and LaMa's model, run in (inpaint.preload: 3 s the first fill would take on top of its own 2), and
    UnityPy (1 s at the first scan read from the extract)."""
    inpaint.preload()
    if tcg.TCGLIVE:
        try:
            importlib.import_module("UnityPy")
        except ImportError:
            pass


def serve(port=8765, open_browser=True):
    server = make_server(port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"svrestyle GUI at {url}  (Ctrl+C to stop)")
    warm_ahead()
    threading.Thread(target=load_ahead, name="load-ahead", daemon=True).start()
    if open_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
