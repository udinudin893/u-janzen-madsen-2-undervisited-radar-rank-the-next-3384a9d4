#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
likeliest first) to /output/<id>.out.

Method (fitted on the 12 public practice snapshots, leave-one-snapshot-out
validated at mean nDCG-like score 0.69, 9/12 practice cases at/above the 0.4
bar, all 3 nothing-weeks correct):

* Spike-robust level: a log-linear fit on log daily visits, iteratively
  dropping days that sit >0.75 log above the trend (one-day spikes that fade
  within days). The level L is the trend value at the last day and s its
  slope. Using the raw last day would rank spikers first; they collapse.
* Young games get their slope shrunk by npts/(npts+3): a steep slope from
  2-4 days of history is mostly noise.
* Two models score each eligible game, blended 0.65/0.35:
    - an OLS regression of log(future 30-day visits + 50) on the features,
      turned into P(breakout) with a normal CDF around log(need), with a
      wider sigma for games <=4 days old (they are lottery tickets);
    - a logistic regression on breakout (0/1) with the same features.
  Features: feasibility log(L/need), shrunk slopes, favorites share
  (staying power), session length, age, new-launch flag, platform drift,
  spike ratio / spike flag / peak ratio, number of nonzero days.
* Nothing-week gate: output [] only when the platform itself is shrinking
  on all three drift measures (established games' last-3/first-3 ratio
  < 0.93 AND their log-slope < -0.007 AND all-games log-slope < 0.008).
  Practice nothing weeks sit at ratio 0.85-0.88; every breakout week is
  >= 0.98. A top-probability override was tested and REJECTED: one practice
  nothing week has a top candidate at P=0.59, so the gate must be purely
  drift-based.
* Pick count: seeded Monte Carlo over the expected nDCG-like score,
  sampling the total breakout count B ~ Poisson(max(sum P, kind floor))
  (floors from the rules' stated ranges: 12 viral, 5 normal, 2 quiet) and the
  top-10 hits as Bernoulli(P); the n in 0..10 with the highest expected
  score wins.
  In viral weeks picks are nearly free (denominator capped at 10 breakouts);
  in quiet weeks extra picks are expensive, so few are taken.

Pure stdlib, deterministic (fixed RNG seed, no wall-clock use), fast.
"""

import json
import math
import os
import random
import sys

# ---------------------------------------------------------------- weights
# Fitted on all 12 public practice snapshots (pruned feature sets, no
# interactions). Standardisation: z_j = (x_j - mu_j) / sd_j for j > 0,
# z_0 = 1 (intercept).
LOGREG_W = [-4.341738273154068, 0.9237093239976456, 0.6459351580594866,
            0.13159318067929568, 0.2697281736413253, 0.30235529123649074,
            0.014674383086589079, 0.1453308084816534, 0.3572226232000047,
            -0.0813505174422933, -0.09763215634739614, -0.09751893227571129,
            -0.17633925377991302, 0.11767350222785225, -0.006213660835211223]
LOGREG_MU = [0.0, -3.4540747715482913, 0.005210627891405718, 0.009686306946043203,
             0.5246721000601697, 2.459892476786995, 3.5727746340272715,
             0.056344086021505375, 1.0983801734935534, 0.5234480768617157,
             0.2756989247311828, 1.1416612942750652, 0.1032258064516129,
             0.7385813969340285, 2.35329440602309]
LOGREG_SD = [1.0, 1.5519913688084623, 0.05749124636754181, 0.1520816986149124,
             0.2984697492663668, 0.6200913314377849, 1.581743115502804,
             0.23058497347378595, 0.2297686757387494, 0.8003170083663316,
             0.879461465041799, 0.6224798546248994, 0.3042535773561702,
             0.24309516131638634, 0.6219803434936491]

OLS_W = [8.064182613158792, 1.4278419562084825, 0.33821243566691506,
         0.1219840988947931, 0.04630493024495306, 0.08092937312106598,
         -0.0510648234804117, 0.0599375914153368, 0.07415700512191391,
         0.3890867068910517, -0.1440204081265894, -0.3273394066627311,
         0.048892499324155965, 0.04215995466473136]
OLS_MU = [0.0, 4.590179801409505, 0.005210627891405718, 0.009686306946043203,
          0.5246721000601697, 2.459892476786995, 3.5727746340272715,
          0.056344086021505375, 1.0983801734935534, 0.5234480768617157,
          0.2756989247311828, 0.1032258064516129, 0.7385813969340285,
          2.35329440602309]
OLS_SD = [1.0, 1.5280689265844583, 0.05749124636754181, 0.1520816986149124,
          0.2984697492663668, 0.6200913314377849, 1.581743115502804,
          0.23058497347378595, 0.2297686757387494, 0.8003170083663316,
          0.879461465041799, 0.3042535773561702, 0.24309516131638634,
          0.6219803434936491]
OLS_SIGMA_YOUNG = 0.9203777226854692
OLS_SIGMA_OLD = 0.5146582216747357
BLEND_OLS = 0.65

W = [1.0 / math.log2(i + 1) for i in range(1, 11)]  # nDCG weights, rank 1..10
MC_SEED = 12345
MC_SAMPLES = 1500


# ---------------------------------------------------------------- helpers
def _loglin_slope(vals):
    """Log-linear slope of positive values (x = position). 0 if <3 points."""
    xs, ys = [], []
    for i, x in enumerate(vals):
        if x and x > 0:
            xs.append(i)
            ys.append(math.log(x))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _robust_trend(d):
    """Spike-robust log-linear trend of daily visits.

    Returns (level_at_last_day, slope, n_dropped_spike_days, spike_ratio).
    Days more than 0.75 log above the trend are dropped (up to 3 rounds);
    the spike ratio is the largest day/trend value. Degenerate series
    (fewer than 3 positive days) fall back to the last day, slope 0.
    """
    pts = [(i, x) for i, x in enumerate(d) if x and x > 0]
    if len(pts) < 3:
        return (d[-1] if d else 0, 0.0, 0, 1.0)
    dropped = 0
    for _ in range(3):
        xs = [p[0] for p in pts]
        ys = [math.log(p[1]) for p in pts]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        s = (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
             if den else 0.0)
        a = my - s * mx
        kept = [p for p in pts if math.log(p[1]) - (a + s * p[0]) <= 0.75]
        if len(kept) == len(pts) or len(kept) < 3:
            break
        dropped += len(pts) - len(kept)
        pts = kept
    xs = [p[0] for p in pts]
    ys = [math.log(p[1]) for p in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    s = (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
         if den else 0.0)
    a = my - s * mx
    last_idx = len(d) - 1
    level = math.exp(a + s * last_idx) if d else 0.0
    sr = 1.0
    for i, x in enumerate(d):
        if x and x > 0:
            pred = math.exp(a + s * i)
            if pred > 0:
                sr = max(sr, x / pred)
    return (level, s, dropped, sr)


def _snap_features(games):
    """Platform drift: established games (visits >= 25k) only, plus all.

    Daily arrays may be shorter than 14 (the brief's example has 7);
    totals are aligned to the most recent N days, N = shortest series.
    """
    if not games:
        return {"est_slope": 0.0, "est_ratio": 1.0, "all_slope": 0.0}
    n = min(len(g.get("daily_visits") or []) for g in games)
    if n <= 0:
        return {"est_slope": 0.0, "est_ratio": 1.0, "all_slope": 0.0}
    est = [g for g in games if (g.get("visits") or 0) >= 25000]
    if not est:
        est_slope, est_ratio = 0.0, 1.0
    else:
        tot = []
        for i in range(n):
            tot.append(sum((g.get("daily_visits") or [0])[-n + i]
                           for g in est))
        est_slope = _loglin_slope(tot)
        first = sum(tot[:3]) if len(tot) >= 3 else sum(tot)
        last = sum(tot[-3:]) if len(tot) >= 3 else sum(tot)
        est_ratio = last / first if first > 0 else 1.0
    allt = []
    for i in range(n):
        allt.append(sum((g.get("daily_visits") or [0])[-n + i]
                        for g in games))
    return {"est_slope": est_slope, "est_ratio": est_ratio,
            "all_slope": _loglin_slope(allt)}


def _game_features(g):
    d = g.get("daily_visits") or []
    v = g.get("visits") or 0
    req = (100000 - v) / 30.0
    level, s, ndropped, sr = _robust_trend(d)
    s5 = _loglin_slope(d[-5:])
    last = d[-1] if d else 0
    fav = (g.get("favorites") or 0) / v if v > 0 else 0.0
    sess = g.get("avg_session_min") or 0
    days = g.get("days_since_release") or 1
    if days < 1:
        days = 1
    nz = [x for x in d if x and x > 0]
    npts = len(nz)
    shrink = npts / (npts + 3.0) if npts > 0 else 0.0
    peak = max(d[-7:]) if d else 0
    return {
        "id": g.get("id"),
        "req": req,
        "L": level,
        "f": level / req if req > 0 else 99.0,
        "s_shrunk": s * shrink,
        "s5_shrunk": s5 * shrink,
        "fav": fav,
        "sess": sess,
        "days": days,
        "new": 1 if days <= 2 else 0,
        "sr": sr,
        "ndropped": ndropped,
        "lastratio": last / level if level > 0 else 0.0,
        "spike": 1 if sr > 2.5 else 0,
        "peakratio": last / peak if peak > 0 else 1.0,
        "npts": npts,
    }


def _standardise(x, mu, sd):
    return [1.0] + [(x[j] - mu[j]) / sd[j] if sd[j] != 0 else 0.0
                   for j in range(1, len(x))]


def _predict(feat, sf):
    """Blended P(breakout) for one eligible game."""
    lf = math.log(max(feat["f"], 1e-3))
    log_sess = math.log(max(feat["sess"], 0.5))
    log_days = math.log(max(feat["days"], 1))
    log_sr = math.log(max(feat["sr"], 1.0))
    log_npts = math.log(max(feat["npts"], 1))

    # Logistic regression.
    x_lr = [1.0, lf, feat["s_shrunk"], feat["s5_shrunk"], feat["fav"] * 10,
            log_sess, log_days, float(feat["new"]), sf["est_ratio"], log_sr,
            float(feat["ndropped"]), min(feat["lastratio"], 4.0),
            float(feat["spike"]), feat["peakratio"], log_npts]
    z_lr = _standardise(x_lr, LOGREG_MU, LOGREG_SD)
    t = sum(w * z for w, z in zip(LOGREG_W, z_lr))
    t = max(-30.0, min(30.0, t))
    p_lr = 1.0 / (1.0 + math.exp(-t))

    # OLS on log(future 30-day visits + 50), via normal CDF at log(need).
    x_ols = [1.0, math.log(max(feat["L"], 1.0)), feat["s_shrunk"],
             feat["s5_shrunk"], feat["fav"] * 10, log_sess, log_days,
             float(feat["new"]), sf["est_ratio"], log_sr,
             float(feat["ndropped"]), float(feat["spike"]), feat["peakratio"],
             log_npts]
    z_ols = _standardise(x_ols, OLS_MU, OLS_SD)
    m = sum(w * z for w, z in zip(OLS_W, z_ols))
    sigma = OLS_SIGMA_YOUNG if feat["days"] <= 4 else OLS_SIGMA_OLD
    need = math.log(max(feat["req"] * 30.0 + 50.0, 1.0))
    p_ols = 0.5 * (1.0 + math.erf(-(need - m) / (sigma * math.sqrt(2.0))))

    return BLEND_OLS * p_ols + (1.0 - BLEND_OLS) * p_lr


def _gate_nothing(sf):
    """True when the platform is shrinking on all three drift measures."""
    return (sf["est_ratio"] < 0.93 and sf["est_slope"] < -0.007
            and sf["all_slope"] < 0.008)


def _mc_best_n(probs, sf):
    """Pick count (0..10) maximising expected nDCG-like score by Monte Carlo.

    B ~ Poisson(max(sum P, kind floor)); top-10 hits ~ Bernoulli(P).
    Seeded: identical input gives identical output.
    """
    rng = random.Random(MC_SEED)
    sump = sum(p for p, _ in probs)
    if sf["est_ratio"] >= 1.20:
        lam = max(sump, 12.0)   # viral week: 11-18 breakouts expected
    elif _gate_nothing(sf):
        return 0
    elif sf["est_ratio"] >= 1.00:
        lam = max(sump, 5.0)    # normal week: 4-8 breakouts expected
    else:
        lam = max(sump, 2.0)    # quiet week: 2-4 breakouts expected
    top10 = probs[:10]
    n_cap = len(top10)
    best_n, best_ev = 0, -1.0
    for n in range(0, n_cap + 1):
        ev = 0.0
        for _ in range(MC_SAMPLES):
            # Poisson sample (Knuth).
            limit = math.exp(-lam)
            k, prod = 0, 1.0
            while True:
                prod *= rng.random()
                if prod <= limit:
                    break
                k += 1
            total = min(k, 18)
            num = 0.0
            for i in range(n):
                if rng.random() < top10[i][0]:
                    num += W[i]
            m = max(n, min(total, 10))
            den = sum(W[:m]) if m > 0 else 1.0
            ev += 1.0 if (total == 0 and n == 0) else (num / den if den else 0.0)
        ev /= MC_SAMPLES
        if ev > best_ev + 1e-9:
            best_ev, best_n = ev, n
    return best_n


def rank_snapshot(snap):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snap.get("games") or []
    if not games:
        return []
    sf = _snap_features(games)
    if _gate_nothing(sf):
        return []
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        feat = _game_features(g)
        scored.append((_predict(feat, sf), gid))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    n = _mc_best_n(scored, sf)
    return [gid for _, gid in scored[:n]]


def _process(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
    except Exception:
        snap = {"games": []}
    try:
        ranked = rank_snapshot(snap)
    except Exception:
        import traceback
        traceback.print_exc()
        ranked = []
    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    except Exception:
        pass
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    if len(argv) >= 3:
        _process(argv[1], argv[2])
        return 0
    # Mounts: absolute /input and /output in the grader's container; on the
    # process driver the same directories come as MAKEFUN_*_DIR env vars.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except Exception:
        names = []
    if not names:
        # No mounted case: still write a valid empty answer if possible.
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "answer.out"), "w",
                      encoding="utf-8") as fh:
                json.dump({"ranked": []}, fh)
        except Exception:
            pass
        return 0
    for name in names:
        case = name[:-3]
        _process(os.path.join(in_dir, name),
                 os.path.join(out_dir, case + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
