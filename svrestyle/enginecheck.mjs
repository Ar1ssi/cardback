#!/usr/bin/env node
// cardback's engine check (svrestyle/engine.py): card records run through the simulator's own oracle, from a checkout
// of the simulator: scripts/custom-sets/engine-check.mjs (its attack, ability and Trainer classifiers) and, for
// Special Energy, which that script leaves out, shared/engine/rules/special-energy-parse.mjs with the buckets of
// scripts/audit-all-special-energy.mjs.
//
//   node enginecheck.mjs <simulator checkout> <cards.json> [--text]
//
// cards.json: {cards: [set.json card records]}. Prints JSON {parts, cards: [{localId, name, category, parts: [{kind,
// name, text, damage, verdict, detail}]}]}: one part per attack with text, Ability, Trainer effect and Special Energy
// effect. verdict "ok": the oracle reads the part as one the rules engine runs; anything else is the oracle's own word
// for what is missing (partial, ran-no-effect, unconsumed, gap, unrecognized). --text prints the same for a person.

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [root, file, ...flags] = process.argv.slice(2);
if (!root || !file) {
  console.error('usage: node enginecheck.mjs <simulator checkout> <cards.json> [--text]');
  process.exit(2);
}
const load = (rel) => import(pathToFileURL(path.resolve(root, rel)).href);
const { engineCheck } = await load('scripts/custom-sets/engine-check.mjs');
const { parseSpecialEnergyEffects } = await load('shared/engine/rules/special-energy-parse.mjs');

const data = JSON.parse(fs.readFileSync(file, 'utf8'));
const records = Array.isArray(data.cards) ? data.cards : [];
const norm = (s) => String(s || '').replace(/\s+/g, ' ').trim().toLowerCase();

// scripts/audit-all-special-energy.mjs: a Special Energy is unrecognized when it parses to no step, provides nothing,
// or its text hints at an effect that produced no effect step.
const STRUCTURAL_STEP_TYPES = new Set(['provide', 'attachRestriction', 'attachCost', 'deckLimit']);
const EFFECT_HINT_RE =
  /\+\d+ hp|do \d+ more damage|do \d+ less damage|reduced by \d+|no weakness|no retreat cost|retreat cost is|can't retreat|special condition|prevent all|knocked out|discard .*end of|discarded (from play|by)|draw (a card|\d+)|search your deck|heal \d+|damage counter|switch|fewer prize|face-down prize|previous evolutions|isn't affected by resistance|return a basic energy|put 1 damage counter/i;

function specialEnergy(rec) {
  const text = rec.effect || '';
  const parsed = parseSpecialEnergyEffects({ name: rec.name, text, subtypes: ['Special'] });
  const types = parsed ? parsed.steps.map((s) => s.type) : [];
  const effects = types.filter((t) => !STRUCTURAL_STEP_TYPES.has(t));
  const unrecognized = !parsed || !types.length || !types.includes('provide') ||
    (EFFECT_HINT_RE.test(text) && effects.length === 0);
  return { verdict: unrecognized ? 'unrecognized' : 'ok', detail: types.length ? `steps: ${types.join(', ')}` : 'no steps' };
}

function partsOf(rec) {
  if (rec.category === 'Pokemon') {
    return [
      ...(rec.abilities || []).map((a) => ({ kind: 'ability', name: String(a.name || '').trim(), text: a.effect || '' })),
      ...(rec.attacks || [])
        .filter((a) => String(a.effect || '').trim())
        .map((a) => ({ kind: 'attack', name: String(a.name || '').trim(), text: a.effect || '', damage: a.damage ?? '' })),
    ];
  }
  if (rec.category === 'Trainer' && String(rec.effect || '').trim()) return [{ kind: 'trainer', name: rec.name, text: rec.effect }];
  if (rec.category === 'Energy' && rec.energyType === 'Special' && String(rec.effect || '').trim()) {
    return [{ kind: 'energy', name: rec.name, text: rec.effect }];
  }
  return [];
}

// Findings carry their record: matched by its place in the list, so two sets' cards of one number stay apart.
const { findings } = engineCheck({ name: data.name || 'cardback engine check', cards: records });
const place = new Map(records.map((rec, i) => [rec, i]));
const gapOf = new Map();
for (const f of findings) gapOf.set(`${place.get(f.card)}|${f.kind}|${norm(f.name)}`, f);

let count = 0;
const cards = records.map((rec, i) => ({
  id: rec.id,
  localId: rec.localId,
  name: rec.name,
  category: rec.category,
  parts: partsOf(rec).map((part) => {
    count += 1;
    if (part.kind === 'energy') return { ...part, ...specialEnergy(rec) };
    const gap = gapOf.get(`${i}|${part.kind}|${norm(part.name)}`);
    return { ...part, verdict: gap ? gap.verdict : 'ok', detail: gap ? gap.detail || '' : '' };
  }),
}));

if (flags.includes('--text')) {
  for (const card of cards) {
    for (const p of card.parts) {
      console.log(`${card.id || card.localId} ${card.name} — ${p.kind} ${p.name}: ${p.verdict}${p.detail ? ` (${p.detail})` : ''}`);
    }
    if (!card.parts.length) console.log(`${card.id || card.localId} ${card.name} — no text to check`);
  }
} else {
  console.log(JSON.stringify({ parts: count, cards }));
}
