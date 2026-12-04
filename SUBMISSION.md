# Undervisited Radar — submission notes

## What the program does

`main.py` reads one snapshot per run (the harness names the case
directories via `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`; the sandbox
layout `/input` → `/output` is the fallback) and writes
`{"ranked": [...]}` with at most 10 eligible game ids (visits < 25,000),
likeliest breakout first. It is deterministic, standard-library only,
and runs a case in ~20 ms against the 2 s cap.

## Approach

1. **Features (29 per game).** From the 14 daily counts: a log-linear
   fit of level and growth over the game's active days and over the
   last 7 days; exponential projections of the next 30 days of visits
   under full persistence, last-7 slope, and growth that halves after
   day 10 — each expressed against the visits the game still needs to
   reach 100,000; staying-power proxies (favorites share, average
   session minutes) and their interactions with growth; spike/fade
   shape terms (peak/mean, last/peak, trailing zero days); age terms;
   and snapshot-relative (median-centred) level, growth, fit and
   favorites share.
2. **Model.** A gradient-boosted ensemble of 150 depth-2 trees
   (learning rate 0.08, min 40 samples per leaf, row subsample 0.9)
   fitted on all 12 public practice snapshots (2,325 eligible games,
   68 breakouts). The fitted trees ship as `weights.json`, a text data
   file the rules explicitly allow, and `main.py` walks them with a
   small interpreter; the interpreter's probabilities were verified to
   match the fitting library's outputs exactly on every practice game.
3. **Pick count.** Games are ranked by predicted probability; prefixes
   of the ranking are scored by expected contest score with the summed
   probabilities plugged in as the expected breakout count in the DCG
   denominator, and the best prefix is submitted.
4. **Nothing-week gate.** A week where nothing broke out passes only
   with an empty list. The gate uses the signal the rules describe:
   the platform's total daily visits in the second half of the window
   against the first half. When that log ratio is below 0.07 the
   program answers empty. On the practice snapshots the three nothing
   weeks sit at −0.018 / 0.030 / 0.059 and every breakout week at
   0.084 or above.

## Validation

- **Leave-one-snapshot-out** over the 12 practice snapshots (the
  honest, out-of-sample estimate): mean contest score 0.757; breakout
  weeks average 0.676 with 9/9 at or above the 0.4 bar and 7/9 at or
  above 0.6; the three nothing weeks are all answered empty (3/3).
- **Dev grade (kit `grade-local`, process driver, worktree): 100 of
  100 points, 13/13 cases passed** — ex1 at 1.000, practice scores
  0.72–1.00 — with the two executions reproducing byte for byte.
- The in-sample fit is not quoted as evidence; the LOSO figures above
  are the estimate that generalises to the hidden weeks.

## Panel review

Three independent second-opinion models were asked for blind spots in
the feature set and the gate. Their main suggestions — acceleration
(second-difference) slopes, growth streaks, snapshot percentile ranks,
required-velocity hurdles, and an escape hatch that re-opens the gate
when one game looks very strong — were each implemented and tested
under the same leave-one-out protocol. The added features lowered the
out-of-sample breakout-week mean (0.676 → 0.554) and the escape hatch
misfired on nothing weeks (the model is sometimes confident about a
single game in a dead week), so both were rejected on the evidence and
the simpler model and drift-only gate were kept.

## Files

- `main.py` — the entry (feature computation, tree interpreter, gate,
  pick selection).
- `weights.json` — fitted ensemble: initial log-odds, learning rate,
  feature order, and the 150 trees' split arrays.
