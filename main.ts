// Undervisited Radar: rank the Roblox games most likely to break out.
//
// Reads every snapshot file <id>.in in the input directory, where a snapshot
// is one JSON object {"snapshot_date": ..., "games": [...]}, and writes
// <id>.out containing {"ranked": [...]} with at most 10 eligible game ids
// (visits < 25000), most likely to pass 100,000 total visits within the
// 30 days after the snapshot first.
//
// The forecaster is a small gradient-boosted ensemble (three models of 260
// depth-limited trees each) fitted on the kit's practice snapshots. It
// predicts log1p of a game's visits over the next 30 days from 22 features
// describing the game's recent daily-visits shape, its staying power
// (favorites share, session length) and the snapshot's own momentum.
// A drift gate over the established games detects dead weeks, where the
// correct answer is an empty list.
//
// Deterministic: no network, no randomness, no clock reads.

import { readFileSync, readdirSync, writeFileSync, mkdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

// ---------------------------------------------------------------- model types

type TreeNode = {
  v: number;
  f?: number;
  t?: number;
  l?: TreeNode;
  r?: TreeNode;
};

type EnsembleModel = {
  base: number;
  trees: TreeNode[];
};

type ModelFile = {
  lr: number;
  models: EnsembleModel[];
};

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily: number[]; // always length 14 after padding
};

// ------------------------------------------------------------------- helpers

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  if (s.length % 2 === 1) return s[mid];
  return (s[mid - 1] + s[mid]) / 2;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (const v of values) sum += v;
  return sum / values.length;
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
  if (den === 0) return 0;
  return num / den;
}

// Population standard deviation.
function popStd(values: number[]): number {
  if (values.length === 0) return 0;
  const m = mean(values);
  let acc = 0;
  for (const v of values) acc += (v - m) * (v - m);
  return Math.sqrt(acc / values.length);
}

// Index of the first maximum.
function argmaxFirst(values: number[]): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}

function expm1(z: number): number {
  return Math.exp(z) - 1;
}

// ------------------------------------------------------------ snapshot intake

// Coerce one raw record into a Game, or return null when it is unusable.
function coerceGame(raw: unknown): Game | null {
  if (typeof raw !== "object" || raw === null) return null;
  const g = raw as Record<string, unknown>;
  if (typeof g.id !== "string") return null;
  const num = (v: unknown): number =>
    typeof v === "number" && Number.isFinite(v) ? v : 0;
  const rawDaily = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  let daily = rawDaily.map(num);
  if (daily.length > 14) daily = daily.slice(daily.length - 14);
  while (daily.length < 14) daily.unshift(0); // left-pad with zeros
  return {
    id: g.id,
    visits: num(g.visits),
    favorites: num(g.favorites),
    avg_session_min: num(g.avg_session_min),
    days_since_release: num(g.days_since_release),
    daily,
  };
}

// ------------------------------------------------------------------ features

type GameStats = {
  slope14: number;
  slope7: number;
  last3: number;
};

function gameStats(g: Game): GameStats {
  const d = g.daily;
  const logd = d.map((v) => Math.log1p(v));
  const slope14 = slopeOf(logd);
  const slope7 = slopeOf(logd.slice(7));
  const last3 = (d[11] + d[12] + d[13]) / 3;
  return { slope14, slope7, last3 };
}

// The 22 features, in the exact order the fitted model expects.
function features(
  g: Game,
  st: GameStats,
  ctx: number,
  medSnapLast3: number,
): number[] {
  const d = g.daily;
  const visits = g.visits;
  const last1 = d[13];
  const last3 = st.last3;
  const first3 = (d[0] + d[1] + d[2]) / 3;
  const last7 = mean(d.slice(7, 14));
  const prev7 = mean(d.slice(0, 7));
  const mean14 = mean(d);
  const sum14 = d.reduce((a, b) => a + b, 0);
  const favShare = g.favorites / Math.max(1, visits);
  const sess = g.avg_session_min;
  return [
    Math.log1p(visits), // 1
    Math.log1p(last3), // 2
    Math.log1p(last7), // 3
    Math.log1p(last1), // 4
    Math.log((last3 + 1) / (first3 + 1)), // 5
    Math.log((last7 + 1) / (prev7 + 1)), // 6
    st.slope14, // 7
    st.slope7, // 8
    Math.max(...d) / (mean14 + 1), // 9
    13 - argmaxFirst(d), // 10
    popStd(d) / (mean14 + 1), // 11
    favShare, // 12
    sess, // 13
    Math.log1p(g.days_since_release), // 14
    (d[11] + d[12] + d[13]) / Math.max(1, sum14), // 15
    last1 / (last3 + 1), // 16
    st.slope7 * favShare * 100, // 17
    st.slope7 * sess, // 18
    ctx, // 19
    st.slope7 - ctx, // 20 (ctx is the median of snap_slopes)
    Math.log((last3 + 1) / (medSnapLast3 + 1)), // 21
    st.slope7, // 22
  ];
}

// ---------------------------------------------------------------- prediction

function treeValue(node: TreeNode, x: number[]): number {
  let cur = node;
  while (cur.f !== undefined && cur.l !== undefined && cur.r !== undefined) {
    cur = x[cur.f] <= (cur.t as number) ? cur.l : cur.r;
  }
  return cur.v;
}

function predict(model: ModelFile, x: number[]): number {
  let total = 0;
  for (const m of model.models) {
    let pred = m.base;
    for (const tree of m.trees) pred += model.lr * treeValue(tree, x);
    total += pred;
  }
  return total / model.models.length;
}

// --------------------------------------------------------------- decision rule

function rankSnapshot(model: ModelFile, games: Game[]): string[] {
  // Drift gate over the established games (visits >= 25000): the ratio of
  // their last three days to their first three days. A platform sliding
  // backwards means a dead week — answer with an empty list.
  let driftNum = 0;
  let driftDen = 0;
  let bigCount = 0;
  for (const g of games) {
    if (g.visits >= 25000) {
      bigCount++;
      driftNum += g.daily[11] + g.daily[12] + g.daily[13];
      driftDen += g.daily[0] + g.daily[1] + g.daily[2];
    }
  }
  const drift = bigCount === 0 || driftDen === 0 ? 1 : driftNum / driftDen;
  if (drift < 0.93) return [];

  const eligible = games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];

  // Snapshot context over eligible games only.
  const stats = eligible.map(gameStats);
  const ctx = median(stats.map((s) => s.slope14));
  const medSnapLast3 = median(stats.map((s) => s.last3));

  const scored = eligible.map((g, i) => {
    const x = features(g, stats[i], ctx, medSnapLast3);
    const pred = predict(model, x);
    return { id: g.id, total: g.visits + expm1(pred) };
  });

  const byTotalDesc = (a: { id: string; total: number }, b: { id: string; total: number }) =>
    b.total - a.total || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

  const candidates = scored.filter((s) => s.total >= 55000).sort(byTotalDesc);
  // Pick-cap experiment: in a week whose eligible games are, on median,
  // sliding (ctx < 0), extra picks mostly dilute the score — cap at 5.
  const cap = ctx < 0 ? 5 : 10;
  if (candidates.length > 0) return candidates.slice(0, cap).map((s) => s.id);

  // Nothing clears the bar: fall back to the single best-looking game.
  const best = [...scored].sort(byTotalDesc)[0];
  return best ? [best.id] : [];
}

// ---------------------------------------------------------------------- main

function loadModel(): ModelFile {
  const here = dirname(fileURLToPath(import.meta.url));
  const raw = readFileSync(join(here, "model.json"), "utf8");
  return JSON.parse(raw) as ModelFile;
}

function main(): void {
  const inputDir = process.argv[2] ?? "/input";
  const outputDir = process.argv[3] ?? "/output";
  const model = loadModel();
  mkdirSync(outputDir, { recursive: true });

  let entries: string[] = [];
  try {
    entries = readdirSync(inputDir).filter((f) => f.endsWith(".in")).sort();
  } catch {
    return; // no readable input directory: nothing to do
  }

  for (const file of entries) {
    const id = file.slice(0, -".in".length);
    let ranked: string[] = [];
    try {
      const text = readFileSync(join(inputDir, file), "utf8");
      const snap = JSON.parse(text) as { games?: unknown[] };
      const rawGames = Array.isArray(snap.games) ? snap.games : [];
      const games: Game[] = [];
      for (const raw of rawGames) {
        const g = coerceGame(raw);
        if (g !== null) games.push(g);
      }
      ranked = rankSnapshot(model, games);
    } catch {
      ranked = []; // a malformed snapshot must not stop the other files
    }
    writeFileSync(join(outputDir, `${id}.out`), JSON.stringify({ ranked }));
  }
}

main();
