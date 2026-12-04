# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-7C3AED)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://img.shields.io/badge/built%20for-make.fun-111827)](https://make.fun)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Entry for the [make.fun bounty **"Undervisited Radar: Rank the Next Roblox Breakout"**](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) — a $500 pot, 15 paid places.

## What it does

`main.py` (Python 3.13, stdlib only, no network) reads one snapshot of Roblox
games from `/input/<id>.in` and writes a ranked shortlist of the eligible
games (under 25,000 total visits) most likely to pass 100,000 visits within
the next 30 days to `/output/<id>.out`. At most 10 ids, likeliest first; an
empty list when the week looks like a nothing week.

## How it works

1. **Spike-robust level.** A log-linear fit on log daily visits, iteratively
   dropping days that sit far above the trend — one-day spikes (10–40× the
   usual level) fade within days and must not be mistaken for growth.
   The level is the trend value at the last day; young games get their slope
   shrunk by `npts/(npts+3)` because a steep slope from 2–4 days is noise.
2. **Two-model forecaster, blended 0.65/0.35.** An OLS regression of
   log(future 30-day visits) turned into P(breakout) with a normal CDF, plus
   a logistic regression on breakout, over feasibility (level vs. visits
   still needed), growth slope, favorites share and session length (staying
   power), age, new-launch flag, platform drift, and spike features.
   Weights were fitted on the 12 public practice snapshots.
3. **Nothing-week gate.** Outputs `[]` only when the platform itself is
   shrinking on all three drift measures (established games' last-3/first-3
   ratio < 0.93, their log-slope < −0.007, all-games log-slope < 0.008).
   Practice nothing weeks sit at ratio 0.85–0.88; every breakout week is
   ≥ 0.98.
4. **Pick count by seeded Monte Carlo** over the expected nDCG-like score,
   sampling the total breakout count from the rules' stated ranges
   (12 viral / 5 normal / 2 quiet). In viral weeks picks are nearly free
   (denominator capped at 10 breakouts); in quiet weeks extra picks are
   expensive, so few are taken.

## How it is scored

A pick at rank *i* earns `1/log2(i+1)` if it breaks out; the score divides
by the weights over `max(#picks, #breakouts capped at 10)`. A nothing week
passes only with an empty list. Hidden tests: 15 breakout weeks at bars
0.2/0.4/0.6 (6 points each) and 2 nothing weeks (5 points each).

## Results on the public examples

| case | kind | score | bar 0.4 |
|------|------|-------|---------|
| ex1  | example | 1.000 | pass |
| p01  | quiet | 0.387 | miss |
| p02  | quiet | 0.553 | pass |
| p03  | quiet | 0.765 | pass |
| p04  | normal | 0.509 | pass |
| p05  | normal | 0.509 | pass |
| p06  | normal | 0.429 | pass |
| p07  | viral | 0.638 | pass |
| p08  | viral | 0.870 | pass |
| p09  | viral | 0.675 | pass |
| p10  | nothing | 1.000 | pass |
| p11  | nothing | 1.000 | pass |
| p12  | nothing | 1.000 | pass |

Dev grade: **92/100** (12 of 13 cases). Leave-one-snapshot-out validation:
mean 0.69, 9–10 of 12 at/above the 0.4 bar. Naive baselines on the same
practice set: top-10 by last-day visits 0.064, top-10 by total visits 0.046,
empty list 0.250. Runtime 0.05–0.4 s per case (cap 2 s), byte-identical
output across runs.

## Run it

```bash
python3 main.py /input/p01.in /output/p01.out
# or, as the grader runs it: reads /input/*.in, writes /output/*.out
python3 main.py
```

See [SUBMISSION.md](SUBMISSION.md) for the full design, validation, and
second-opinion panel notes.
