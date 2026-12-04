# UNDERVISITED RADAR

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dikokun/roblox-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dikokun/roblox-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## What it does

Undervisited Radar reads one snapshot of Roblox game records and ranks the
games still under 25,000 visits by how likely each is to pass 100,000 total
visits within the 30 days after the snapshot. The answer is a ranked list of
at most ten game ids, most likely first — or an empty list when the week
looks like one in which nothing breaks out.

## How it works

The ranker is a gradient-boosted-tree ensemble shipped as `model.json`:
3 seeds × 260 depth-3 trees, averaged, regressing log1p of each eligible
game's 30-day visit gain. It was fitted on the twelve public practice
snapshots from the bounty kit (2,325 eligible games whose 30-day outcomes
are known). Each game is described by 22 features of its snapshot record:
visit level, recent daily means (last day, last 3, last 7), week-over-week
and 3-day growth ratios, log-scale trend slopes over 14 and 7 days, spike
height, days since the peak day, daily volatility, favorites share, average
session length, days since release, and three snapshot-context features
(the median trend slope and median last-3 mean across eligible games) that
let the same game score differently in a quiet week than in a viral one.

Games are ranked by predicted total visits — current visits plus the
predicted gain. The picks are every game predicted to reach 55,000 total
visits, at most ten; if no game clears that bar, the single best game is
picked instead. Before ranking, an established-games drift gate compares
the recent three days of daily traffic against the first three days across
games already at or above 25,000 visits; when that ratio falls below 0.93
the platform is cooling and the program answers an empty list, which is
the correct answer for no-breakout weeks.

## Validation

Leave-one-snapshot-out over the twelve practice snapshots (train on
eleven, score the held-out week, repeat): mean score 0.701, all twelve
weeks at or above the 0.4 bar, and the three no-breakout weeks answered
with an empty list at 1.00 each. The fitted ensemble scores a mean of
0.754 across the twelve practice snapshots with the kit's official
checker.

## Layout

- `main.ts` — the entrypoint. It scans the input directory (`/input`, or
  the first CLI argument) for `*.in` snapshot files and writes one
  `<id>.out` per snapshot to the output directory (`/output`, or the
  second CLI argument), each containing `{"ranked": [...]}`.
- `model.json` — the fitted ensemble (learning rate, per-seed base
  scores, and the serialized trees) that `main.ts` loads at runtime.
