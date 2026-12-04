[![](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
![](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Kabantuhi/undervisited-radar-01/rank.svg)
![](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Kabantuhi/undervisited-radar-01/reward.svg)

# Undervisited Radar

An offline, deterministic program that reads one JSON snapshot of Roblox game
records and writes a ranked shortlist (at most 10 game ids) of the under-25,000-visit
games most likely to pass 100,000 visits within the following 30 days.

## How it works

- **Spike-cleaned projection:** each game's daily visits are winsorized (spike days
  replaced by the median) before estimating its sustained level and growth rate,
  so a one-day spike cannot masquerade as a breakout. A 30-day gain is projected
  from the sustained level and growth and compared with the visits still needed.
- **Gradient boosting:** 120 depth-2 trees over 12 features (projected gain/need,
  sustained level, cleaned slopes, spike measures, favorites share, session length,
  age, visits, last-day momentum), fitted on the 12 public practice snapshots; the fitted weights are shipped
as the text data file `model.json` next to `main.py`.
- **Nothing-week gate:** when the whole platform's daily visits are flat (log-slope
  of total daily visits < 0.01), the program outputs an empty list — a week where
  nothing breaks out is passed only by an empty list.
- Picks with P >= 0.20 are output (max 10), strongest first; if none reaches the
  bar, the single best pick is output when its P >= 0.10.

## Practice results (kit checker, all 13 public examples)

| case | score | bar | result |
|------|------:|----:|--------|
| ex1  | 1.0000 | 1 | pass |
| p01–p09 (breakout weeks) | 0.59–1.00 | 0.4 | pass |
| p10–p12 (nothing weeks) | 1.0000 | 0.4 | pass (empty list) |

Dev total **100/100** in-sample; leave-one-snapshot-out validation: **96/96**.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Pure Python 3.13 standard library, no network, deterministic (two runs write
identical bytes), ~0.15 s for all 13 practice cases (limit is 2 s per case).

Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
— https://make.fun/r/c45jj78w
