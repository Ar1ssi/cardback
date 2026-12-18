"""The simulator's rules engine and the cards made here (engine.py, enginecheck.mjs, the editor's /api/engine-* and the
check after a send): which parts are to test, the oracle wrapper on a stand-in simulator, the job queue, and whole jobs
run against a throwaway git origin with a stand-in Claude Code CLI (prepare, session, verify, pull request, clean up).
Needs git and node. Run: python -m unittest discover tests"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from svrestyle import engine, gui

HAVE_TOOLS = bool(shutil.which("git") and shutil.which("node"))
GIT_ID = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
          "GIT_COMMITTER_EMAIL": "t@example.com"}

# A stand-in simulator: the oracle reads an attack or Trainer whose text says GAP as partial, unless engine-fixed.txt
# is in the checkout (what the stand-in session "fixes"); a Special Energy provides when its text says so.
ENGINE_CHECK = textwrap.dedent("""\
    import fs from 'node:fs';
    const fixed = fs.existsSync(new URL('../../engine-fixed.txt', import.meta.url));
    export function engineCheck(set) {
      const findings = [];
      for (const card of set.cards) {
        for (const a of card.attacks || []) {
          if (!fixed && /GAP/.test(a.effect || '')) findings.push({ card, kind: 'attack', name: a.name, verdict: 'partial', detail: 'stub gap' });
        }
        if (!fixed && card.category === 'Trainer' && /GAP/.test(card.effect || '')) {
          findings.push({ card, kind: 'trainer', name: card.name, verdict: 'gap', detail: 'stub' });
        }
      }
      return { findings, parts: 0 };
    }
""")
SPECIAL_ENERGY = textwrap.dedent("""\
    export function parseSpecialEnergyEffects(card) {
      return { name: card.name, steps: /provides/i.test(card.text) ? [{ type: 'provide' }] : [] };
    }
""")
# A stand-in `claude -p --input-format stream-json`: reads the brief as the first user message, prints stream-json,
# does what FAKE_CLAUDE_MODE says in its worktree, then answers each further message (the user's chat) until its
# input closes.
FAKE_CLAUDE = textwrap.dedent(r'''
    import json, os, subprocess, sys, tempfile
    args = sys.argv[1:]
    resume = "--resume" in args
    def read_msg():
        line = sys.stdin.readline()
        return json.loads(line)["message"]["content"] if line.strip() else None
    prompt = read_msg()
    mode = os.environ.get("FAKE_CLAUDE_MODE", "fix")
    cwd = os.getcwd()
    log = os.environ.get("FAKE_CLAUDE_LOG")
    def log_call(text, chat=False):
        if log:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"resume": resume, "args": args, "prompt": text, "chat": chat}) + "\n")
    log_call(prompt)
    def out(msg):
        print(json.dumps(msg), flush=True)
    def git(*a, cwd=cwd):
        subprocess.run(["git", "-C", cwd, *a], check=True, capture_output=True)
    def write(rel, text):
        path = os.path.join(cwd, rel)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    def result(text, error=False):
        out({"type": "result", "subtype": "success", "is_error": error, "num_turns": 2, "total_cost_usd": 0.5,
             "duration_ms": 60000, "result": text})
    out({"type": "system", "subtype": "init", "session_id": "s", "model": "fake", "permissionMode": "auto", "cwd": cwd})
    out({"type": "assistant", "message": {"content": [{"type": "text", "text": "Testing the parts."},
        {"type": "tool_use", "name": "Bash", "input": {"command": "node --test x"}}]}})
    out({"type": "assistant", "parent_tool_use_id": "t1", "message": {"content": [{"type": "text", "text": "Looking."}]}})
    passing = "import test from 'node:test';\ntest('runs', () => {});\n"
    test_file = "shared/engine/__tests__/customhb-fake.test.mjs"
    if mode == "blocked":
        result("Cannot.\nRESULT: blocked — needs a new design")
    elif mode == "covered":
        result("Every part runs already.\nRESULT: done — every listed part runs as written, with its test")
    elif mode == "dirty" and not resume:
        write(test_file, passing)
        result("Done.\nRESULT: done — every listed part runs as written, with its test")
    else:
        if mode == "move-main" and not resume:
            other = tempfile.mkdtemp()
            subprocess.run(["git", "clone", "-q", os.environ["FAKE_ORIGIN"], other], check=True, capture_output=True)
            with open(os.path.join(other, "other.txt"), "w") as f:
                f.write("someone else")
            git("add", "other.txt", cwd=other); git("commit", "-qm", "other work", cwd=other)
            git("push", "-q", "origin", "HEAD:main", cwd=other)
        write(test_file, passing)
        write("engine-fixed.txt", "x")
        git("add", "-A")
        if subprocess.run(["git", "-C", cwd, "diff", "--cached", "--quiet"]).returncode:
            git("commit", "-qm", "patch: fake fix")
        result("Fixed.\nRESULT: done — every listed part runs as written, with its test")
    while True:
        text = read_msg()
        if text is None:
            break
        log_call(text, chat=True)
        out({"type": "assistant", "message": {"content": [{"type": "text", "text": "You said: " + text}]}})
        result("Noted.\nRESULT: done — every listed part runs as written")
''')


def pokemon(local, attacks=(), abilities=(), **extra):
    return {"id": f"customhbw-{local}", "localId": local, "name": f"Mon {local}", "category": "Pokemon", "hp": 100,
            "types": ["Fire"], "stage": "Basic",
            "attacks": [{"name": n, "cost": ["Fire"], "damage": d, "effect": e} for n, e, d in attacks],
            "abilities": [{"type": "Ability", "name": n, "effect": e} for n, e in abilities], **extra}


class Parts(unittest.TestCase):
    def test_pokemon_parts_are_abilities_and_attacks_with_text(self):
        rec = pokemon("001", attacks=[("Tackle", "", 20), ("Burn", "Your opponent's Active Pokémon is now Burned.", 30)],
                      abilities=[("Warm", "Heal 10 damage.")])
        self.assertEqual([(p["kind"], p["name"]) for p in engine.parts_of(rec)],
                         [("ability", "Warm"), ("attack", "Burn")])

    def test_trainer_and_special_energy_are_one_part_and_basic_energy_none(self):
        trainer = {"category": "Trainer", "name": "Potion", "effect": "Heal 30 damage."}
        special = {"category": "Energy", "energyType": "Special", "name": "Twin", "effect": "It provides {C}{C}."}
        basic = {"category": "Energy", "energyType": "Normal", "name": "Fire Energy"}
        self.assertEqual([p["kind"] for p in engine.parts_of(trainer)], ["trainer"])
        self.assertEqual([p["kind"] for p in engine.parts_of(special)], ["energy"])
        self.assertEqual(engine.parts_of(basic), [])
        self.assertEqual(engine.parts_of(None), [])

    def test_key_is_the_text_and_damage_not_the_name(self):
        a = {"kind": "attack", "name": "Brave Bird", "text": "This Pokémon does 20 damage to itself.", "damage": 90}
        self.assertEqual(engine.part_key(a), engine.part_key({**a, "name": "Flare Blitz"}))
        self.assertNotEqual(engine.part_key(a), engine.part_key({**a, "damage": 100}))
        self.assertEqual(engine.part_key({**a, "text": "Your opponent’s Pokémon."}),
                         engine.part_key({**a, "text": "your opponent's  Pokémon"}))

    def test_rules_change_with_text_only(self):
        rec = pokemon("001", attacks=[("Burn", "Burned.", 30)])
        self.assertEqual(engine.rules_of(rec), engine.rules_of({**rec, "hp": 200, "illustrator": "x"}))
        self.assertNotEqual(engine.rules_of(rec), engine.rules_of(pokemon("001", attacks=[("Burn", "Asleep.", 30)])))
        self.assertIsNone(engine.rules_of(None))

    def test_result_line(self):
        found = engine.RESULT.findall("notes\nRESULT: partial — Derail still discards any Energy\n")
        self.assertEqual(found[-1], ("partial", "Derail still discards any Energy"))
        self.assertEqual(engine.RESULT.findall("RESULT: done — every listed part runs")[-1][0], "done")
        self.assertEqual(engine.RESULT.findall("no result here"), [])

    def test_tool_lines(self):
        wt = Path(tempfile.gettempdir()) / "wt"
        self.assertEqual(engine.tool_line("Edit", {"file_path": str(wt / "shared" / "a.mjs")}, wt), "Edit shared/a.mjs")
        self.assertEqual(engine.tool_line("Bash", {"command": "node --test a\nmore"}, wt), "$ node --test a …")
        self.assertEqual(engine.tool_line("Agent", {"subagent_type": "general-purpose", "description": "review"}, wt),
                         "Agent (general-purpose): review")
        todos = [{"status": "completed", "content": "a"}, {"status": "in_progress", "content": "b", "activeForm": "Doing b"}]
        self.assertEqual(engine.tool_line("TodoWrite", {"todos": todos}, wt), "Plan 1/2 done: now Doing b")

    def test_part_line_names_cost_damage_and_why(self):
        card = {"id": "customhb-532", "name": "Yveltal", "source": "sm9-95"}
        part = {"kind": "attack", "name": "Derail", "text": "Discard a Special Energy.", "cost": ["Darkness", "Colorless"],
                "damage": 30, "verdict": "partial", "detail": "discard-opp-energy", "edited": True}
        self.assertEqual(engine.part_line(card, part),
                         '- customhb-532 Yveltal: attack "Derail" ({D}{C}, 30): "Discard a Special Energy." '
                         '[oracle: partial (discard-opp-energy); text not as printed on sm9-95]')


class Check(unittest.TestCase):
    """_check with the oracle stood in for: what is to test."""

    def run_check(self, pairs, answers, ledger=None):
        with mock.patch.object(engine, "_repo", return_value=Path(".")), \
                mock.patch.object(engine, "_check_tree", return_value=(Path("."), "a" * 40, None)), \
                mock.patch.object(engine, "oracle", return_value=answers), \
                mock.patch.object(engine, "handled", return_value=ledger or {}):
            return engine._check(pairs)

    def test_gap_or_edited_text_is_to_test_unless_proved(self):
        rec = pokemon("001", attacks=[("Burn", "Burned.", 30), ("Snore", "Asleep.", 10), ("Glow", "Heal 10.", 0)])
        base = pokemon("001", attacks=[("Burn", "Burned.", 30), ("Glow", "Heal 10.", 0)])
        answers = [{"parts": [{"kind": "attack", "name": "Burn", "text": "Burned.", "damage": 30, "verdict": "partial",
                               "detail": "d"},
                              {"kind": "attack", "name": "Snore", "text": "Asleep.", "damage": 10, "verdict": "ok"},
                              {"kind": "attack", "name": "Glow", "text": "Heal 10.", "damage": 0, "verdict": "ok"}]}]
        result = self.run_check([(rec, base, "sm1-1", None)], answers)
        parts = {p["name"]: p for p in result["cards"][0]["parts"]}
        self.assertTrue(parts["Burn"]["test"] and not parts["Burn"]["edited"])       # printed text, oracle gap
        self.assertTrue(parts["Snore"]["test"] and parts["Snore"]["edited"])         # edited text, oracle fine
        self.assertFalse(parts["Glow"]["test"])                                      # printed, runs
        self.assertEqual(parts["Burn"]["cost"], ["Fire"])
        self.assertEqual(result["toTest"], 2)
        proved = {parts["Snore"]["key"]: {"commit": "b" * 40}}
        again = self.run_check([(rec, base, "sm1-1", None)], answers, proved)
        self.assertFalse({p["name"]: p for p in again["cards"][0]["parts"]}["Snore"]["test"])
        self.assertEqual(again["toTest"], 1)

    def test_no_base_counts_everything_as_edited_and_errors_are_cards(self):
        rec = pokemon("001", attacks=[("Burn", "Burned.", 30)])
        answers = [{"parts": [{"kind": "attack", "name": "Burn", "text": "Burned.", "damage": 30, "verdict": "ok"}]}]
        result = self.run_check([(rec, None, None, None), (None, None, "sm1-2", "not a card")], answers)
        self.assertTrue(result["cards"][0]["parts"][0]["edited"])
        self.assertEqual(result["cards"][1], {"id": "sm1-2", "source": "sm1-2", "name": "sm1-2", "error": "not a card",
                                              "parts": [], "toTest": 0})
        self.assertNotIn("record", engine.public(result)["cards"][0])

    def test_check_items_compares_with_the_card_as_read(self):
        original = {"name": "Potion", "kind": "Item", "effect": "Heal 30 damage from 1 of your Pokémon."}

        def apply(card, edits):
            return {**card, **edits}
        seen = []

        def fake_check(pairs):
            seen.extend(pairs)
            return {"cards": [], "toTest": 0, "engine": {}}
        with mock.patch.object(engine, "_check", fake_check):
            engine.check_items([{"id": "sm1-131", "edits": {"effect": "Heal 60 damage."}}, {"id": "bad"}],
                               read=lambda cid: ("trainer", original) if cid == "sm1-131" else (_ for _ in ()).throw(
                                   ValueError("no such card")), apply=apply)
        (rec, base, source, err), (rec2, _, source2, err2) = seen
        self.assertEqual((rec["effect"], base["effect"], source, err), ("Heal 60 damage.", original["effect"],
                                                                         "sm1-131", None))
        self.assertEqual((rec2, source2, err2), (None, "bad", "no such card"))

    def test_items_are_checked(self):
        for bad in (None, [], [{"no": "id"}], [{"id": "x"}] * (engine.MAX_ITEMS + 1)):
            with self.assertRaises(engine.EngineError):
                engine._items(bad)


@unittest.skipUnless(HAVE_TOOLS, "needs git and node")
class Wrapper(unittest.TestCase):
    """enginecheck.mjs on a stand-in simulator."""

    def test_verdicts_by_place_and_special_energy(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim = Path(tmp)
            (sim / "scripts" / "custom-sets").mkdir(parents=True)
            (sim / "scripts" / "custom-sets" / "engine-check.mjs").write_text(ENGINE_CHECK, encoding="utf-8")
            (sim / "shared" / "engine" / "rules").mkdir(parents=True)
            (sim / "shared" / "engine" / "rules" / "special-energy-parse.mjs").write_text(SPECIAL_ENERGY, encoding="utf-8")
            records = [pokemon("001", attacks=[("Burn", "GAP here", 30), ("Tackle", "", 10)]),
                       {**pokemon("001", attacks=[("Burn", "fine", 30)]), "id": "other-001"},     # same number
                       {"id": "x-3", "localId": "003", "name": "Odd", "category": "Energy", "energyType": "Special",
                        "effect": "Does a thing."},
                       {"id": "x-4", "localId": "004", "name": "Twin", "category": "Energy", "energyType": "Special",
                        "effect": "This card provides {C}."}]
            cards = engine.oracle(sim, records)
        self.assertEqual([(p["name"], p["verdict"]) for p in cards[0]["parts"]], [("Burn", "partial")])
        self.assertEqual([(p["name"], p["verdict"]) for p in cards[1]["parts"]], [("Burn", "ok")])
        self.assertEqual(cards[2]["parts"][0]["verdict"], "unrecognized")
        self.assertEqual(cards[3]["parts"][0]["verdict"], "ok")


class Queue(unittest.TestCase):
    """start_fix: jobs wait one behind the other; what a job has is not asked again; big asks are split."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        jobs = Path(self.tmp.name)
        self.patches = [mock.patch.object(engine, "_jobs_dir", return_value=jobs),
                        mock.patch.object(engine, "available", return_value={"check": True, "fix": True, "why": None}),
                        mock.patch.object(engine, "_worker", {"thread": mock.Mock(is_alive=lambda: True)})]
        for p in self.patches:
            p.start()
        engine._jobs.clear()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        engine._jobs.clear()
        self.tmp.cleanup()

    def card(self, name, n, prefix=""):
        parts = [{"kind": "attack", "name": f"A{i}", "text": f"{prefix}{name} {i}", "verdict": "ok", "edited": True,
                  "test": True, "key": f"{prefix}{name}-{i}"} for i in range(n)]
        return {"id": name, "source": name, "name": name, "parts": parts, "record": {"id": name}}

    def test_waiting_job_takes_new_parts_and_skips_known_ones(self):
        first = engine.start_fix([self.card("a", 2)], origin="x")
        engine._jobs[first["id"]]["state"] = "running"
        again = engine.start_fix([self.card("a", 2)], origin="y")              # all in the running job
        self.assertEqual(again["id"], first["id"])
        second = engine.start_fix([self.card("b", 1)], origin="y")
        third = engine.start_fix([self.card("c", 1), self.card("b", 1)], origin="z")
        self.assertNotEqual(second["id"], first["id"])
        self.assertEqual(third["id"], second["id"])
        self.assertEqual([c["name"] for c in engine._jobs[second["id"]]["cards"]], ["b", "c"])

    def test_more_than_max_parts_is_split(self):
        cards = [self.card(f"c{i}", 15) for i in range(4)]                     # 60 parts, 40 a job
        engine.start_fix(cards, origin="x")
        sizes = [len(j["parts_todo"]) for j in engine._jobs.values()]
        self.assertEqual(sizes, [30, 30])

    def test_nothing_to_test_and_cancel_of_a_waiting_job(self):
        with self.assertRaises(engine.EngineError):
            engine.start_fix([{**self.card("a", 1), "parts": [{"test": False, "key": "k"}]}], origin="x")
        job = engine.start_fix([self.card("a", 1)], origin="x")
        self.assertEqual(engine.cancel(job["id"])["state"], "cancelled")
        self.assertEqual(engine.job_view()["id"], job["id"])                   # the newest, nothing else
        with self.assertRaises(LookupError):
            engine.job_view("nope")

    def test_a_job_another_process_runs_is_followed_from_the_cache(self):
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            jobs = Path(self.tmp.name)
            for job_id, pid in (("alive", other.pid), ("gone", 999999)):
                (jobs / f"{job_id}.json").write_text(json.dumps({
                    "id": job_id, "state": "running", "phase": "testing", "pid": pid, "created": time.time(),
                    "cards": [{"id": "c", "name": "c", "parts": [{"key": f"k-{job_id}"}]}]}), encoding="utf-8")
                (jobs / f"{job_id}.log").write_text(
                    "".join(json.dumps({"n": n, "t": n, "kind": "info", "text": f"e{n}", "sub": False}) + "\n"
                            for n in range(500, 503)), encoding="utf-8")
            self.assertEqual(engine.job_view()["id"], "alive")
            alive = engine.job_view("alive", after=501)
            self.assertEqual((alive["state"], [e["text"] for e in alive["events"]], alive["next"]),
                             ("elsewhere", ["e501", "e502"], 503))
            self.assertEqual(engine.job_view("gone")["state"], "interrupted")
            with self.assertRaises(engine.EngineError):
                engine.cancel("alive")
            asked = {**self.card("c", 1), "parts": [{"test": True, "key": "k-alive", "kind": "attack", "name": "A",
                                                     "text": "t"}]}
            self.assertEqual(engine.start_fix([asked], origin="x")["id"], "alive")     # not asked twice
            with (jobs / "alive.log").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"n": 503, "t": 9, "kind": "info", "text": "e503", "sub": False}) + "\n")
            self.assertEqual([e["text"] for e in engine.job_view("alive", after=503)["events"]], ["e503"])
        finally:
            other.kill()
            other.wait()

    def test_events_are_kept_from_a_number_on(self):
        job = engine.start_fix([self.card("a", 1)], origin="x")
        n = engine._jobs[job["id"]]
        for i in range(5):
            engine._event(n, "info", f"e{i}")
        tail = engine.job_view(job["id"], after=job["next"] + 3)
        self.assertEqual([e["text"] for e in tail["events"]], ["e3", "e4"])
        self.assertEqual(tail["next"], job["next"] + 5)


class Stream(unittest.TestCase):
    def test_stream_json_becomes_events_and_stats(self):
        job = {"events": [], "base_n": 0, "created": time.time(), "started": time.time(), "listeners": [],
               "stats": None, "id": "t"}
        lines = [{"type": "assistant", "message": {"content": [{"type": "text", "text": "Found it."},
                                                               {"type": "tool_use", "name": "Read",
                                                                "input": {"file_path": "x/a.mjs"}}]}},
                 {"type": "assistant", "parent_tool_use_id": "p", "message": {"content": [{"type": "text",
                                                                                           "text": "Review ok."}]}},
                 {"type": "user", "message": {"content": [{"type": "tool_result", "is_error": True,
                                                           "content": "Permission denied: git push"}]}},
                 {"type": "result", "num_turns": 7, "total_cost_usd": 1.234, "duration_ms": 120000, "result": "r"}]
        with mock.patch.object(engine, "_jobs_dir", return_value=Path(tempfile.gettempdir())), \
                mock.patch.object(engine, "_save"):
            final = [engine._stream_event(job, json.dumps(m), "x") for m in lines]
            engine._stream_event(job, "not json", "x")
        self.assertEqual([(e["kind"], e["text"], e["sub"]) for e in job["events"]],
                         [("say", "Found it.", False), ("tool", "Read a.mjs", False), ("say", "Review ok.", True),
                          ("warn", "Permission denied: git push", False)])
        self.assertEqual(final[-1]["num_turns"], 7)
        self.assertEqual(job["stats"], {"turns": 7, "cost": 1.23, "minutes": 2.0})


@unittest.skipUnless(HAVE_TOOLS, "needs git and node")
class Jobs(unittest.TestCase):
    """Whole jobs: a throwaway origin, the user's checkout cloned from it, a stand-in Claude Code."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.origin, self.sim = root / "origin.git", root / "sim"
        env = {**os.environ, **GIT_ID}
        self.env_patch = mock.patch.dict(os.environ, {**GIT_ID, "FAKE_ORIGIN": str(self.origin),
                                                      "FAKE_CLAUDE_LOG": str(root / "claude.log"),
                                                      "SVRESTYLE_PTCG_SIM": str(self.sim)})
        self.env_patch.start()
        run = lambda *a, cwd=root: subprocess.run(a, cwd=cwd, check=True, capture_output=True, env=env)  # noqa: E731
        run("git", "init", "-q", "--bare", "-b", "main", str(self.origin))
        seed = root / "seed"
        run("git", "init", "-q", "-b", "main", str(seed))
        (seed / "scripts" / "custom-sets").mkdir(parents=True)
        (seed / "scripts" / "custom-sets" / "engine-check.mjs").write_text(ENGINE_CHECK, encoding="utf-8")
        (seed / "shared" / "engine" / "rules").mkdir(parents=True)
        (seed / "shared" / "engine" / "rules" / "special-energy-parse.mjs").write_text(SPECIAL_ENERGY, encoding="utf-8")
        (seed / ".gitignore").write_text(".claude/worktrees/\n.agent/scratch/*\n", encoding="utf-8")
        run("git", "add", "-A", cwd=seed)
        run("git", "commit", "-qm", "seed", cwd=seed)
        run("git", "remote", "add", "origin", str(self.origin), cwd=seed)
        run("git", "push", "-q", "origin", "main", cwd=seed)
        run("git", "clone", "-q", str(self.origin), str(self.sim))
        fake = root / "fake_claude.py"
        fake.write_text(FAKE_CLAUDE, encoding="utf-8")
        self.claude_log = root / "claude.log"
        self.patches = [mock.patch.object(engine, "claude_command", return_value=[sys.executable, str(fake)]),
                        mock.patch.object(engine, "gh_cli", return_value=None),
                        mock.patch.object(engine, "_jobs_dir", return_value=root),
                        mock.patch.object(engine, "_ledger_file", return_value=root / "handled.json")]
        for p in self.patches:
            p.start()
        engine._jobs.clear()
        engine._fetched["at"] = 0.0

    def tearDown(self):
        deadline = time.time() + 30
        while engine._worker["thread"] and engine._worker["thread"].is_alive() and time.time() < deadline:
            time.sleep(0.1)
        for p in self.patches:
            p.stop()
        self.env_patch.stop()
        engine._jobs.clear()
        engine._fetched["at"] = 0.0
        self.tmp.cleanup()

    def git(self, *args, cwd=None):
        return subprocess.run(["git", "-C", str(cwd or self.sim), *args], capture_output=True, text=True).stdout.strip()

    def run_job(self, mode, land=True, text="Discard GAP Energy."):
        os.environ["FAKE_CLAUDE_MODE"] = mode
        rec = pokemon("532", attacks=[("Derail", text, 30)])
        result = engine._check([(rec, None, "sm9-95", None)])
        self.assertEqual(result["toTest"], 1)
        job = engine.start_fix(result["cards"], origin="the test", land=land)
        deadline = time.time() + 120
        while time.time() < deadline:
            view = engine.job_view(job["id"])
            if view["state"] not in ("queued", "running"):
                return view
            time.sleep(0.2)
        self.fail("the job did not end")

    def texts(self, view):
        return [e["text"] for e in view["events"]]

    def test_a_fix_pushes_its_branch_and_leaves_main_alone(self):
        view = self.run_job("fix")
        self.assertEqual(view["state"], "done", self.texts(view))
        self.assertEqual(self.git("rev-parse", "main", cwd=self.origin), view["base"])     # main untouched
        head = self.git("rev-parse", view["branch"], cwd=self.origin)
        self.assertEqual(view["pr"], {"url": None, "number": None, "commit": head, "why": "no gh CLI"})
        self.assertEqual(self.git("log", "-1", "--format=%s", view["branch"], cwd=self.origin), "patch: fake fix")
        self.assertEqual(self.git("rev-parse", "HEAD"), view["base"])                      # the user's checkout too
        self.assertFalse(Path(view["worktree"]).exists())
        self.assertEqual(self.git("branch", "--list", view["branch"]), "")               # it is on origin
        ledger = json.loads((Path(self.tmp.name) / "handled.json").read_text(encoding="utf-8"))
        self.assertEqual([v["commit"] for v in ledger.values()], [head])
        prompt = json.loads(self.claude_log.read_text(encoding="utf-8").splitlines()[0])
        self.assertIn("Do not write or run tests", prompt["prompt"])
        self.assertEqual(prompt["args"][prompt["args"].index("--input-format") + 1], "stream-json")
        self.assertEqual(prompt["args"][prompt["args"].index("--model") + 1], engine.MODEL)
        self.assertFalse(any("Running the" in t for t in self.texts(view)))       # no tests run by the job
        self.assertIn('customhbw-532 Mon 532: attack "Derail" ({R}, 30): "Discard GAP Energy."', prompt["prompt"])
        self.assertIn("pull request", prompt["prompt"])
        self.assertIn("Bash(git push:*)", prompt["args"])
        self.assertIn("Bash(gh:*)", prompt["args"])
        self.assertEqual(engine._check([(pokemon("532", attacks=[("Derail", "Discard GAP Energy.", 30)]), None, "x",
                                         None)])["toTest"], 0)                 # proved: not asked again

    def test_a_fix_opens_a_pull_request_with_gh(self):
        calls = []

        def fake_gh(args, cwd):
            calls.append(args)
            if args[:2] == ["pr", "view"]:
                return 1, "no pull requests found for branch"
            return 0, "https://github.com/someone/sim/pull/7\n"
        with mock.patch.object(engine, "gh_cli", return_value="gh"), \
                mock.patch.object(engine, "_github", return_value="someone/sim"), \
                mock.patch.object(engine, "_gh", side_effect=fake_gh):
            view = self.run_job("fix")
        self.assertEqual(view["state"], "done", self.texts(view))
        self.assertEqual(view["pr"]["url"], "https://github.com/someone/sim/pull/7")
        self.assertEqual(view["pr"]["number"], 7)
        create = calls[-1]
        self.assertEqual(create[:2], ["pr", "create"])
        self.assertEqual(create[create.index("--base") + 1], "main")
        self.assertEqual(create[create.index("--head") + 1], view["branch"])
        self.assertIn("Mon 532", create[create.index("--title") + 1])
        self.assertIn("patch: fake fix", create[create.index("--body") + 1])
        self.assertEqual(self.git("rev-parse", "main", cwd=self.origin), view["base"])
        ledger = json.loads((Path(self.tmp.name) / "handled.json").read_text(encoding="utf-8"))
        self.assertEqual([v["pr"] for v in ledger.values()], ["https://github.com/someone/sim/pull/7"])
        part = engine._check([(pokemon("532", attacks=[("Derail", "Discard GAP Energy.", 30)]), None, "x", None)])
        self.assertEqual(part["cards"][0]["parts"][0]["pr"], "https://github.com/someone/sim/pull/7")

    def test_main_moving_on_is_rebased_before_the_push(self):
        view = self.run_job("move-main")
        self.assertEqual(view["state"], "done", self.texts(view))
        self.assertEqual(self.git("log", "--format=%s", "-2", view["branch"], cwd=self.origin).splitlines(),
                         ["patch: fake fix", "other work"])
        self.assertEqual(self.git("log", "-1", "--format=%s", "main", cwd=self.origin), "other work")

    def test_uncommitted_work_goes_back_to_the_session(self):
        view = self.run_job("dirty")
        self.assertEqual(view["state"], "done", self.texts(view))
        calls = [json.loads(ln) for ln in self.claude_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([c["resume"] for c in calls], [False, True])
        self.assertIn("customhb-fake.test.mjs", calls[1]["prompt"])

    def wait_for(self, job_id, test, what, limit=60):
        deadline = time.time() + limit
        while time.time() < deadline:
            view = engine.job_view(job_id)
            if test(view):
                return view
            time.sleep(0.1)
        self.fail(f"the job never {what}: {self.texts(engine.job_view(job_id))}")

    def start(self, mode):
        os.environ["FAKE_CLAUDE_MODE"] = mode
        rec = pokemon("532", attacks=[("Derail", "Discard GAP Energy.", 30)])
        return engine.start_fix(engine._check([(rec, None, "sm9-95", None)])["cards"], origin="the test")

    def test_a_held_session_waits_for_the_user_and_answers_in_the_chat(self):
        job = self.start("fix")
        engine.hold(job["id"], True)
        view = self.wait_for(job["id"], lambda v: v["waiting"] or v["state"] not in ("queued", "running"), "waited")
        self.assertEqual((view["state"], view["phase"]), ("running", "yours"), self.texts(view))
        engine.say(job["id"], "Also check the Energy it discards.")
        view = self.wait_for(job["id"], lambda v: "You said: Also check the Energy it discards." in self.texts(v)
                             and v["waiting"], "answered")
        kinds = [(e["kind"], e["text"]) for e in view["events"]]
        self.assertLess(kinds.index(("user", "Also check the Energy it discards.")),
                        kinds.index(("say", "You said: Also check the Energy it discards.")))
        engine.hold(job["id"], False)                                  # Go on
        view = self.wait_for(job["id"], lambda v: v["state"] not in ("queued", "running"), "ended")
        self.assertEqual(view["state"], "done", self.texts(view))
        self.assertEqual(self.git("log", "-1", "--format=%s", view["branch"], cwd=self.origin), "patch: fake fix")
        calls = [json.loads(ln) for ln in self.claude_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(c["resume"], c["chat"]) for c in calls], [(False, False), (False, True)])  # one session

    def test_a_message_before_the_session_starts_goes_in_its_brief(self):
        gate, real = threading.Event(), engine._prepare

        def held_prepare(job, repo):
            gate.wait(10)
            return real(job, repo)
        with mock.patch.object(engine, "_prepare", held_prepare):
            job = self.start("fix")
            engine.say(job["id"], "Keep it small.")
            gate.set()
            view = self.wait_for(job["id"], lambda v: v["waiting"] or v["state"] not in ("queued", "running"), "waited")
        self.assertTrue(view["hold"])                                  # a message turns hold on
        first = json.loads(self.claude_log.read_text(encoding="utf-8").splitlines()[0])
        self.assertIn("- Keep it small.", first["prompt"])
        engine.hold(job["id"], False)
        self.assertEqual(self.wait_for(job["id"], lambda v: v["state"] != "running", "ended")["state"], "done")

    def test_a_job_without_hold_never_waits_and_a_finished_one_refuses_messages(self):
        view = self.run_job("fix")
        self.assertEqual(view["state"], "done", self.texts(view))
        self.assertNotIn("yours", [e["text"] for e in view["events"] if e["kind"] == "phase"])
        with self.assertRaises(engine.EngineError):
            engine.say(view["id"], "too late")

    def test_blocked_lands_nothing_and_cleans_up(self):
        view = self.run_job("blocked")
        self.assertEqual(view["state"], "failed")
        self.assertIn("needs a new design", view["error"])
        self.assertFalse(Path(view["worktree"]).exists())
        self.assertEqual(self.git("rev-parse", "main", cwd=self.origin), view["base"])

    def test_already_covered_marks_the_parts_without_a_commit(self):
        view = self.run_job("covered")
        self.assertEqual(view["state"], "done", self.texts(view))
        self.assertIsNone(view["landed"])
        self.assertTrue((Path(self.tmp.name) / "handled.json").is_file())

    def test_no_land_keeps_the_branch(self):
        view = self.run_job("fix", land=False)
        self.assertEqual(view["state"], "done", self.texts(view))
        self.assertIsNone(view["landed"])
        self.assertEqual(self.git("rev-parse", "main", cwd=self.origin), view["base"])
        self.assertTrue(Path(view["worktree"]).exists())
        self.git("worktree", "remove", "--force", view["worktree"])


class AfterPush(unittest.TestCase):
    """gui._engine_after_push: only cards whose text is new to the set are checked; a job starts when asked."""

    def test_only_new_text_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            set_dir = Path(tmp)
            old = [pokemon("001", attacks=[("Burn", "Burned.", 30)]), pokemon("002", attacks=[("Snore", "Asleep.", 10)])]
            before = {r["id"]: engine.rules_of(r) for r in old}
            new = [{**old[0], "hp": 200}, pokemon("002", attacks=[("Snore", "Asleep twice.", 10)]),
                   pokemon("003", attacks=[("Glow", "Heal.", 0)])]
            (set_dir / "set.json").write_text(json.dumps({"cards": new}), encoding="utf-8")
            checked = []

            def fake_check(records, read):
                checked.extend(r["id"] for r in records)
                return {"toTest": 1, "engine": {"commit": "abc"}, "cards": [
                    {"id": "customhbw-002", "source": "s2", "name": "Mon 002", "toTest": 1,
                     "parts": [{"kind": "attack", "name": "Snore", "verdict": "ok", "edited": True, "test": True}]}]}
            job = {"kind": "push", "code": "HBW"}
            with mock.patch.object(engine, "available", return_value={"check": True, "fix": True, "why": None}), \
                    mock.patch.object(engine, "check_set_records", fake_check), \
                    mock.patch.object(engine, "start_fix", return_value={"id": "j1"}) as start:
                off = gui._engine_after_push(dict(job), set_dir, before, False)
                on = gui._engine_after_push(dict(job), set_dir, before, True)
        self.assertEqual(checked, ["customhbw-002", "customhbw-003"] * 2)
        self.assertEqual((off["checked"], off["toTest"], off["job"]), (2, 1, None))
        self.assertEqual(on["job"], "j1")
        self.assertEqual(start.call_args.kwargs["origin"], "the send of HBW")
        self.assertEqual(on["cards"][0]["parts"], ["attack Snore: text not as printed"])

    def test_a_failing_check_never_fails_the_push(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "set.json").write_text(json.dumps({"cards": [pokemon("001")]}), encoding="utf-8")
            with mock.patch.object(engine, "available", return_value={"check": True, "fix": True, "why": None}), \
                    mock.patch.object(engine, "check_set_records", side_effect=engine.EngineError("node broke")):
                out = gui._engine_after_push({"kind": "push", "code": "HBW"}, Path(tmp), {}, True)
        self.assertEqual(out["error"], "node broke")


if __name__ == "__main__":
    unittest.main()
