# UNDERVISITED RADAR

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dikokun/roblox-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dikokun/roblox-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for the make.fun bounty *Undervisited Radar: Rank the Next
Roblox Breakout*. For each weekly snapshot it ranks the games under
25,000 visits most likely to pass 100,000 visits within 30 days.

## How it works

- A gradient-boosted-tree ensemble (3 seeds × 260 depth-3 trees) regresses
  log1p(visits gained over the next 30 days) from 22 per-game features:
  level, recent means, log-linear growth slopes over 14 and 7 days, spike
  shape, favourite share, session length, age, and snapshot-relative
  versions of the same. The ensemble was fitted on the twelve public
  practice snapshots and ships as `model.json`.
- Games are ranked by predicted total (predicted gain + current visits);
  every game predicted to reach 55,000 total visits is picked, at most
  ten, otherwise the single best.
- A week-kind gate watches the established games (25,000+ visits): when
  their last-3-days visits fall under 0.93× their first-3-days, the week
  is a "nothing broke out" week and the program answers with an empty
  list.

Leave-one-snapshot-out validation on the practice snapshots scored a
mean of 0.701, with all twelve snapshots at or above the 0.4 bar and the
three no-breakout weeks at 1.00.

## Layout

- `main.ts` — the entrypoint: reads every `*.in` snapshot in `/input`
  (or the directory named by the first argument) and writes
  `{"ranked": [...]}` to the matching `*.out` in `/output` (or the
  directory named by the second argument).
- `model.json` — the fitted ensemble: per-seed base value and trees.
