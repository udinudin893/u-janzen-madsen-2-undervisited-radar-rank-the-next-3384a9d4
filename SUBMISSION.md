# Submission — Undervisited Radar: Rank the Next Roblox Breakout

- **Competition:** `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
  (https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
- **Pot:** $500, 15 paid places (1st $151). No entry fee.
- **Account:** @udinudin893 — payout wallet
  `3D189efmGgTWxjh8QSpDaLuDsLjSBNMKopTteFyvcPyd`
- **Repo:** https://github.com/udinudin893/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
- **Code commit:** `86b17c31a831c3d0eb55083a9f005125f1233ede` (graded 92/100 by
  `grade-local`; result_sha256
  `b2e873157410ef58635f915c85f2c5c50765b3e6661b263a3dac41797929136e`)
- **Entry:** `main.py` (Python 3.13, stdlib only) + MIT LICENSE + README.md
  + `.makefun/owner.json` (wallet claim file)
- **Deadline:** 2026-12-06T20:00:00Z (03:00 WIB 7 Dec 2026). Blind round 1
  cutoff 2026-12-05T00:25:37Z — submit before then for a round-1 ranking.
- **Result due:** ~7 Dec 2026.

## Design summary

1. **Spike-robust level.** Log-linear fit on log daily visits, iteratively
   dropping days >0.75 log above trend. The level is the trend value at the
   last day; one-day spikes (10–40× the usual level, then decay) are the
   main trap — using the raw last day ranks spikers first and they collapse.
   Young games get their slope shrunk by `npts/(npts+3)`.
2. **Two-model forecaster, blended 0.65/0.35.** OLS of log(future 30-day
   visits + 50) → P(breakout) via normal CDF at log(need), with a wider
   sigma for games ≤4 days old; plus a logistic regression on breakout.
   Features: feasibility log(L/need), shrunk slopes, favorites share and
   session length (staying power), age, new-launch flag, platform drift,
   spike ratio/flag, peak ratio, nonzero-day count. Weights fitted on the 12
   public practice snapshots (pruned feature sets, no interactions).
3. **Nothing-week gate.** Output `[]` only when the platform shrinks on all
   three drift measures (established games' last-3/first-3 ratio < 0.93,
   their log-slope < −0.007, all-games log-slope < 0.008). Practice nothing
   weeks: ratio 0.85–0.88; every breakout week ≥ 0.98.
4. **Pick count by seeded Monte Carlo** over the expected nDCG-like score,
   B ~ Poisson(max(sum P, kind floor)) with floors from the rules' ranges
   (12 viral / 5 normal / 2 quiet). Deterministic (fixed seed); runtime
   0.05–0.4 s per case (cap 2 s).

## Practice scores (main.py, final weights)

| case | kind | score | bar 0.4 |
|------|------|-------|---------|
| ex1  | example | 1.000 | pass (needs 1.0) |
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

**Dev grade (`grade-local`, process driver): 92/100 — 12 of 13 cases pass.**
Only p01 misses (0.387 vs 0.4): its second breakout is a 3-day-old game
whose daily visits were *falling* at the snapshot — nothing in the data
predicts it. L1 regrade reproduced byte for byte (deterministic).

**Leave-one-snapshot-out validation** (models trained on 11 snapshots,
tested on the held-out one): mean score 0.69, 9–10 of 12 at/above 0.4,
all 3 nothing weeks correct, worst breakout week 0.34.

**Baselines beaten** (same 12 practice snapshots, top-10 every week):
top-10 by last-day visits 0.064 (0/12 pass), top-10 by total visits 0.046
(0/12), empty list 0.250 (3/12, nothing weeks only), top-10 by level/need
0.141 (0/12).

## Second-opinion panel (Gemini + OpenRouter + Groq)

All three flagged the same risks; each was checked against the data:

- **Edge-case crashes (log 0, div by 0, short series):** fixed — every log
  and division is guarded; variable-length daily arrays (ex1 has 7 days)
  and <3-point series fall back safely; verified ex1 passes 1.0.
- **Nothing-gate fragility:** kept, but verified — the three drift signals
  separate with a wide margin (0.88 vs 0.98), and a top-probability
  override was tested and *rejected*: one practice nothing week has a top
  candidate at P=0.59, so the gate must stay purely drift-based.
- **MC pick-count incoherence (B sampled independently of top-10 hits):**
  tested a coherent version (sample all games' hits, B = total hits) —
  it scored worse (0.654 vs 0.680 LOSO) because the model underestimates
  total breakouts in viral weeks; the kind floors (from the rules' stated
  ranges) compensate. Kept the Poisson version.
- **Ad-hoc 0.65/0.35 blend / interactions overfitting:** blend swept
  0.5/0.65/0.8/1.0 — flat (0.67–0.68), so 0.65 is not a noise peak; and
  the shipped model *drops all interactions* (pruned features), which
  scored best in LOSO (0.691) and is the simplest variant tested.

## Notes for the submitter

- **Do NOT submit before the recording is sealed** — the parent owns the
  recording; this build ran entirely inside the recorded session.
- GitHub About is set (website https://make.fun; topics makefun, ai-agents,
  bounties). README carries live make.fun badges.
- Quota at build time (4 Dec 2026 ~10:06 WIB): can_submit true, 5 entries
  left today, 40 hard-limit left, 0 entries made. Target exactly ONE
  polished submission.
- `grade-local` was run with `--driver process` (no Docker on this machine)
  using a `python3.13` shim to the system Python 3.12.3; the entry uses no
  3.13-only syntax and is stdlib-only, so the server's Python 3.13.17 runs
  it identically. The `MAKEFUN_INPUT_DIR`/`MAKEFUN_OUTPUT_DIR` env vars
  are honoured (required on the process driver; in the container they
  equal `/input` and `/output`).
