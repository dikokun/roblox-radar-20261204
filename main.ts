// Undervisited Radar: rank sub-25,000-visit games by their likelihood of
// passing 100,000 total visits within 30 days of the snapshot.
//
// The ranker is a fitted gradient-boosted-tree ensemble shipped as
// model.json (3 seeds x 260 depth-3 trees) that regresses log1p of each
// eligible game's 30-day visit gain from 22 features of its snapshot
// record. Games are ranked by predicted total visits (current visits
// plus predicted gain). Every game predicted to reach 55,000 total
// visits is picked (at most ten); if none qualifies, the single best
// game is picked. A drift gate over established games (>= 25,000
// visits) answers an empty list for no-breakout weeks.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface TreeNode {
  v: number;
  f?: number;
  t?: number;
  l?: TreeNode;
  r?: TreeNode;
}

interface SeedModel {
  base: number;
  trees: TreeNode[];
}

interface Ensemble {
  lr: number;
  models: SeedModel[];
}

const ELIGIBLE_MAX_VISITS = 25000;
const PICK_THRESHOLD = 55000;
const MAX_PICKS = 10;
const DRIFT_GATE = 0.93;

// ---------- small numeric helpers ----------

function mean(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

// Least-squares slope of y on x = 0..n-1.
function slopeOf(ys: number[]): number {
  const n = ys.length;
  if (n < 2) return 0;
  const xbar = (n - 1) / 2;
  const ybar = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - xbar) * (ys[i] - ybar);
    den += (i - xbar) * (i - xbar);
  }
  return den === 0 ? 0 : num / den;
}

function popStd(xs: number[], mu: number): number {
  let s = 0;
  for (const x of xs) s += (x - mu) * (x - mu);
  return Math.sqrt(s / xs.length);
}

function argmaxFirst(xs: number[]): number {
  let best = 0;
  for (let i = 1; i < xs.length; i++) {
    if (xs[i] > xs[best]) best = i;
  }
  return best;
}

// ---------- features ----------

// Pad daily_visits on the left with zeros to exactly 14 entries.
function pad14(daily: number[]): number[] {
  const d = daily.map((x) => Number(x) || 0);
  while (d.length < 14) d.unshift(0);
  return d.slice(d.length - 14);
}

interface Prepared {
  game: Game;
  d: number[];
  slope14: number;
  last3: number;
}

function prepare(game: Game): Prepared {
  const d = pad14(Array.isArray(game.daily_visits) ? game.daily_visits : []);
  const logs = d.map((x) => Math.log1p(x));
  return {
    game,
    d,
    slope14: slopeOf(logs),
    last3: mean(d.slice(11, 14)),
  };
}

function features(
  p: Prepared,
  ctx: number,
  medSlope: number,
  medLast3: number,
): number[] {
  const g = p.game;
  const d = p.d;
  const last1 = d[13];
  const last3 = p.last3;
  const first3 = mean(d.slice(0, 3));
  const last7 = mean(d.slice(7, 14));
  const prev7 = mean(d.slice(0, 7));
  const mean14 = mean(d);
  const slope14 = p.slope14;
  const slope7 = slopeOf(d.slice(7, 14).map((x) => Math.log1p(x)));
  const favRatio = g.favorites / Math.max(1, g.visits);
  const sumD = d.reduce((a, b) => a + b, 0);
  const maxD = Math.max(...d);
  return [
    Math.log1p(g.visits), // 1
    Math.log1p(last3), // 2
    Math.log1p(last7), // 3
    Math.log1p(last1), // 4
    Math.log((last3 + 1) / (first3 + 1)), // 5
    Math.log((last7 + 1) / (prev7 + 1)), // 6
    slope14, // 7
    slope7, // 8
    maxD / (mean14 + 1), // 9
    13 - argmaxFirst(d), // 10
    popStd(d, mean14) / (mean14 + 1), // 11
    favRatio, // 12
    g.avg_session_min, // 13
    Math.log1p(g.days_since_release), // 14
    (d[11] + d[12] + d[13]) / Math.max(1, sumD), // 15
    last1 / (last3 + 1), // 16
    slope7 * favRatio * 100, // 17
    slope7 * g.avg_session_min, // 18
    ctx, // 19
    slope7 - medSlope, // 20
    Math.log((last3 + 1) / (medLast3 + 1)), // 21
    slope7, // 22
  ];
}

// ---------- model ----------

function treeValue(node: TreeNode, x: number[]): number {
  let n = node;
  while (n.f !== undefined && n.l !== undefined && n.r !== undefined) {
    n = x[n.f] <= (n.t as number) ? n.l : n.r;
  }
  return n.v;
}

function predictTotal(ens: Ensemble, x: number[], visits: number): number {
  let pred = 0;
  for (const m of ens.models) {
    let p = m.base;
    for (const t of m.trees) p += ens.lr * treeValue(t, x);
    pred += p;
  }
  pred /= ens.models.length;
  return visits + (Math.exp(pred) - 1);
}

// ---------- ranking ----------

function rankGames(games: Game[], ens: Ensemble): string[] {
  // Established-games drift: recent daily traffic vs the first days.
  let recent = 0;
  let early = 0;
  for (const g of games) {
    if (g.visits >= ELIGIBLE_MAX_VISITS) {
      const d = pad14(Array.isArray(g.daily_visits) ? g.daily_visits : []);
      recent += d[11] + d[12] + d[13];
      early += d[0] + d[1] + d[2];
    }
  }
  const drift = early === 0 ? 1 : recent / early;
  if (drift < DRIFT_GATE) return [];

  const eligible = games.filter((g) => g.visits < ELIGIBLE_MAX_VISITS);
  if (eligible.length === 0) return [];

  const prepared = eligible.map(prepare);
  const medSlope = median(prepared.map((p) => p.slope14));
  const medLast3 = median(prepared.map((p) => p.last3));
  const ctx = medSlope;

  const scored = prepared.map((p) => ({
    id: String(p.game.id),
    total: predictTotal(ens, features(p, ctx, medSlope, medLast3), p.game.visits),
  }));

  const byRank = (a: { id: string; total: number }, b: { id: string; total: number }) =>
    b.total - a.total || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

  const candidates = scored.filter((s) => s.total >= PICK_THRESHOLD).sort(byRank);
  if (candidates.length > 0) {
    // Pick cap: in a week whose eligible games are trending down on
    // median (ctx < 0), marginal picks are more likely noise than
    // breakouts, so keep only the five surest names.
    const cap = ctx < 0 ? 5 : MAX_PICKS;
    return candidates.slice(0, cap).map((s) => s.id);
  }
  const best = [...scored].sort(byRank)[0];
  return best ? [best.id] : [];
}

// ---------- entrypoint ----------

function loadEnsemble(): Ensemble {
  const here = new URL("./model.json", import.meta.url);
  return JSON.parse(readFileSync(here, "utf8")) as Ensemble;
}

function main(): void {
  const inputDir = process.argv[2] ?? "/input";
  const outputDir = process.argv[3] ?? "/output";
  mkdirSync(outputDir, { recursive: true });
  const ens = loadEnsemble();

  let files: string[] = [];
  try {
    files = readdirSync(inputDir).filter((f) => f.endsWith(".in")).sort();
  } catch {
    return;
  }

  for (const file of files) {
    const id = file.slice(0, -3);
    let ranked: string[] = [];
    try {
      const raw = JSON.parse(readFileSync(join(inputDir, file), "utf8"));
      const games: Game[] = Array.isArray(raw?.games) ? raw.games : [];
      ranked = rankGames(games, ens);
    } catch {
      ranked = [];
    }
    writeFileSync(join(outputDir, `${id}.out`), JSON.stringify({ ranked }));
  }
}

main();
