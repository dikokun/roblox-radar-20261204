// Undervisited Radar: rank the next Roblox breakout.
//
// Reads every snapshot (*.in) in the input directory, and for each one
// writes {"ranked": [...]} to <id>.out in the output directory.
//
// Method: a gradient-boosted-tree ensemble (3 seeds x 260 depth-3 trees,
// fitted in model.json) regresses log1p(visits gained in the 30 days
// after the snapshot) from 22 per-game features: level, recent means,
// log-linear growth slopes over 14 and 7 days, spike shape, favourite
// share, session length, age, and snapshot-relative versions of the
// same. Games are ranked by predicted total (predicted gain + current
// visits); every game predicted to reach 55,000 total visits is picked
// (at most 10, else the single best). One exception: when the
// established games (25,000+ visits) are shrinking as a group — their
// last-3-days visits under 0.93x their first-3-days — the week is a
// "nothing broke out" week and the answer is the empty list.

import { readFileSync, writeFileSync, readdirSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type TreeNode = {
  f?: number;
  t?: number;
  l?: TreeNode;
  r?: TreeNode;
  v: number;
};

type Model = { base: number; trees: TreeNode[] };
type ModelFile = { lr: number; models: Model[] };

const HERE = dirname(fileURLToPath(import.meta.url));
const MODEL: ModelFile = JSON.parse(
  readFileSync(join(HERE, 'model.json'), 'utf8'),
);

const ELIGIBLE_UNDER = 25000;
const DRIFT_GATE = 0.93;
const PICK_TOTAL = 55000;
const MAX_PICKS = 10;

// Least-squares slope of ys over xs = 0..n-1 (what numpy.polyfit
// returns for a degree-1 fit).
function slope(ys: number[]): number {
  const n = ys.length;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += i;
    sy += ys[i];
  }
  const mx = sx / n;
  const my = sy / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// The game's 14 daily counts, oldest first; shorter records (the
// brief's example carries 7) are left-padded with zeros.
function days14(g: Game): number[] {
  const d = g.daily_visits.map((x) => Number(x));
  if (d.length >= 14) return d.slice(d.length - 14);
  return [...new Array<number>(14 - d.length).fill(0), ...d];
}

function slope14Of(d: number[]): number {
  return slope(d.map((x) => Math.log1p(x)));
}

function slope7Of(d: number[]): number {
  return slope(d.slice(7).map((x) => Math.log1p(x)));
}

// The 22 features, in the exact order the model was fitted on.
function features(
  g: Game,
  ctx: number,
  medSlope14: number,
  medLast3: number,
): number[] {
  const d = days14(g);
  const last1 = d[13];
  const sumLast3 = d[11] + d[12] + d[13];
  const last3 = sumLast3 / 3;
  const first3 = (d[0] + d[1] + d[2]) / 3;
  let sumLast7 = 0;
  let sumPrev7 = 0;
  let sum14 = 0;
  let mx = d[0];
  let argmx = 0;
  for (let i = 0; i < 14; i++) {
    sum14 += d[i];
    if (i >= 7) sumLast7 += d[i];
    else sumPrev7 += d[i];
    if (d[i] > mx) {
      mx = d[i];
      argmx = i;
    }
  }
  const last7 = sumLast7 / 7;
  const prev7 = sumPrev7 / 7;
  const mean14 = sum14 / 14;
  const s14 = slope14Of(d);
  const s7 = slope7Of(d);
  let varSum = 0;
  for (let i = 0; i < 14; i++) varSum += (d[i] - mean14) * (d[i] - mean14);
  const cv = Math.sqrt(varSum / 14) / (mean14 + 1.0);
  const fav = g.favorites / Math.max(1, g.visits);
  return [
    Math.log1p(g.visits),
    Math.log1p(last3),
    Math.log1p(last7),
    Math.log1p(last1),
    Math.log((last3 + 1) / (first3 + 1)),
    Math.log((last7 + 1) / (prev7 + 1)),
    s14,
    s7,
    mx / (mean14 + 1.0),
    13 - argmx,
    cv,
    fav,
    g.avg_session_min,
    Math.log1p(g.days_since_release),
    sumLast3 / Math.max(1.0, sum14),
    last1 / (last3 + 1.0),
    s7 * fav * 100,
    s7 * g.avg_session_min,
    ctx,
    s7 - medSlope14,
    Math.log((last3 + 1) / (medLast3 + 1)),
    s7,
  ];
}

function treePredict(node: TreeNode, x: number[]): number {
  let n = node;
  while (n.f !== undefined) {
    n = x[n.f] <= (n.t as number) ? (n.l as TreeNode) : (n.r as TreeNode);
  }
  return n.v;
}

function predictLogFuture(x: number[]): number {
  let total = 0;
  for (const model of MODEL.models) {
    let pred = model.base;
    for (const tree of model.trees) {
      pred += MODEL.lr * treePredict(tree, x);
    }
    total += pred;
  }
  return total / MODEL.models.length;
}

// Established games' recent momentum, from the raw daily counts:
// sum of the last 3 days over sum of the first 3 days, across every
// game at 25,000+ visits. No established games -> 1 (no gate).
function establishedDrift(games: Game[]): number {
  let last = 0;
  let first = 0;
  let seen = false;
  for (const g of games) {
    if (g.visits < ELIGIBLE_UNDER) continue;
    seen = true;
    const d = g.daily_visits;
    for (let i = 0; i < Math.min(3, d.length); i++) first += d[i];
    for (let i = Math.max(0, d.length - 3); i < d.length; i++) last += d[i];
  }
  if (!seen) return 1;
  return last / Math.max(1, first);
}

function rankSnapshot(games: Game[]): string[] {
  if (establishedDrift(games) < DRIFT_GATE) return [];
  const eligible = games.filter((g) => g.visits < ELIGIBLE_UNDER);
  if (eligible.length === 0) return [];

  const slopes14: number[] = [];
  const last3s: number[] = [];
  for (const g of eligible) {
    const d = days14(g);
    slopes14.push(slope14Of(d));
    last3s.push((d[11] + d[12] + d[13]) / 3);
  }
  const ctx = median(slopes14);
  const medSlope14 = median(slopes14);
  const medLast3 = median(last3s);

  const scored = eligible.map((g) => {
    const x = features(g, ctx, medSlope14, medLast3);
    const predFuture = Math.expm1(predictLogFuture(x));
    return { id: g.id, total: predFuture + g.visits };
  });
  scored.sort((a, b) =>
    b.total - a.total || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  const picks: string[] = [];
  for (const s of scored) {
    if (s.total >= PICK_TOTAL && picks.length < MAX_PICKS) picks.push(s.id);
  }
  if (picks.length === 0) picks.push(scored[0].id);
  return picks;
}

function main(): void {
  const inDir = process.argv[2] ?? '/input';
  const outDir = process.argv[3] ?? '/output';
  mkdirSync(outDir, { recursive: true });
  const files = readdirSync(inDir)
    .filter((f) => f.endsWith('.in'))
    .sort();
  for (const file of files) {
    const raw = readFileSync(join(inDir, file), 'utf8').replace(/^\uFEFF/, '');
    const snapshot = JSON.parse(raw) as { games: Game[] };
    const ranked = rankSnapshot(snapshot.games);
    const id = file.slice(0, -'.in'.length);
    writeFileSync(join(outDir, `${id}.out`), JSON.stringify({ ranked }));
  }
}

main();
