"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of small games from /input/<id>.in and writes a ranked
shortlist of at most 10 eligible games (visits < 25,000) judged most likely
to reach 100,000 total visits within 30 days, to /output/<id>.out.

Method
------
Each eligible game is described by features of its 14-day visit window:
a log-linear fit of level and growth over its active days and over the
last 7 days, exponential projections of its next-30-days visits under
full, recent and decayed growth (each compared with the visits it still
needs), staying-power proxies (favorites share, session length) and
their interactions with growth, spike/fade shape terms, age terms, and
snapshot-relative versions of level, growth, fit and favorites share.

A gradient-boosted ensemble of 150 depth-2 trees over those features,
fitted on the twelve public practice snapshots, estimates each game's
breakout probability; the trees ship as fitted weights in weights.json
beside this file and are walked by a small interpreter below. Games are
ranked by probability and the list length is chosen greedily: prefixes
of the ranking are scored by their expected contest score, using the
summed probabilities as the expected number of breakouts in the DCG
denominator, and the best prefix is kept.

A week where nothing breaks out is passed only by an empty list, so a
gate watches the whole platform: when total daily visits in the second
half of the window have drifted down against the first half (log ratio
below 0.07), the snapshot is treated as a dead week and the answer is
empty. On the practice snapshots that threshold sits between the three
nothing weeks (at most 0.059) and every breakout week (at least 0.084).

The program is deterministic, uses only the standard library, and runs
one snapshot in a fraction of the 2 second cap.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------- weights

def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (here, os.getcwd(), "."):
        path = os.path.join(base, "weights.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
    raise FileNotFoundError("weights.json")


WEIGHTS = load_weights()
FEATURE_ORDER = WEIGHTS["features"]
TREES = WEIGHTS["trees"]
INIT_LOG_ODDS = WEIGHTS["init"]
LEARNING_RATE = WEIGHTS["lr"]

# ------------------------------------------------------------- primitives

def lin_fit(xs, ys):
    """Least-squares slope and the fitted value at the last x."""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[-1] if ys else 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return slope, my + slope * (xs[-1] - mx)


def proj_future(level, slope, days=30):
    """Visits over the next `days` days if `level` grows daily at `slope`."""
    b = max(-0.35, min(0.30, slope))
    base = max(level, 0.0)
    q = math.exp(b)
    if abs(q - 1.0) < 1e-9:
        return base * days
    return base * q * (q ** days - 1.0) / (q - 1.0)


def median(vals):
    s = sorted(vals)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return (s[m // 2 - 1] + s[m // 2]) / 2.0

# --------------------------------------------------------------- features

def game_features(game):
    """Feature dict for one game, from its record alone."""
    d = list(game.get("daily_visits") or [])
    if not d:
        d = [0]
    n = len(d)
    visits = game.get("visits", 0)
    favorites = game.get("favorites", 0)
    sess = game.get("avg_session_min", 0.0)
    age = max(game.get("days_since_release", 1), 1)

    first_nz = next((i for i, v in enumerate(d) if v > 0), n)
    if first_nz < n:
        xs = list(range(first_nz, n))
        ys = [math.log(v + 1.0) for v in d[first_nz:]]
        slope_act, lev_fit = lin_fit(xs, ys) if len(xs) >= 2 else (0.0, ys[-1])
    else:
        slope_act, lev_fit = 0.0, 0.0
    slope_all, _ = lin_fit(list(range(n)), [math.log(v + 1.0) for v in d])
    k7 = min(7, n)
    slope7, _ = lin_fit(list(range(n - k7, n)),
                        [math.log(v + 1.0) for v in d[n - k7:]])

    last3 = sum(d[-3:]) / 3.0
    med3 = sorted(d[-3:])[len(d[-3:]) // 2]
    last7 = sum(d[-k7:]) / k7
    mean_all = sum(d) / n
    peak = max(d)
    needed = 100000 - visits
    level_fit = math.exp(lev_fit) - 1.0
    log_level_fit = math.log1p(max(level_fit, 0.0))
    favsh = favorites / max(visits, 1)
    half = n // 2

    f = {}
    f["lv"] = math.log1p(visits)
    f["llast"] = math.log1p(d[-1])
    f["l3"] = math.log1p(last3)
    f["lmed3"] = math.log1p(med3)
    f["l7"] = math.log1p(last7)
    f["lfit"] = log_level_fit
    f["slope14"] = slope_all
    f["slope_act"] = slope_act
    f["slope7"] = slope7
    f["g73"] = math.log((sum(d[half:]) + 10.0) / (sum(d[:half]) + 10.0))
    f["spike"] = peak / (mean_all + 1.0)
    f["last_over_max"] = d[-1] / (peak + 1.0)
    f["favsh"] = favsh
    f["sess"] = sess
    f["lage"] = math.log(age)
    f["young"] = 1.0 if age <= 3 else 0.0
    f["active_frac"] = sum(1 for v in d if v > 0) / float(n)
    trail0 = 0
    for v in reversed(d):
        if v == 0:
            trail0 += 1
        else:
            break
    f["trail0"] = trail0
    f["log_need"] = math.log(needed)
    f["proj_full"] = math.log1p(proj_future(level_fit, slope_act)) - math.log(needed)
    f["proj_s7"] = math.log1p(proj_future(level_fit, slope7)) - math.log(needed)
    # growth that halves after day 10: a fading-growth scenario
    total, cur = 0.0, level_fit
    for day in range(1, 31):
        step = slope_act if day <= 10 else slope_act * 0.5
        cur = cur * math.exp(max(-0.35, min(0.30, step)))
        total += cur
    f["proj_dec"] = math.log1p(total) - math.log(needed)
    f["slope_x_fav"] = slope_act * favsh * 10.0
    f["slope_x_sess"] = slope_act * sess / 10.0
    f["lfit_x_slope"] = log_level_fit * slope_act
    return f


def snapshot_probs(games):
    """Breakout probability for each eligible game, in input order."""
    elig = [g for g in games if g.get("visits", 0) < 25000]
    feats = [game_features(g) for g in elig]
    for key in ("l7", "slope_act", "lfit", "favsh"):
        med = median([ft[key] for ft in feats])
        for ft in feats:
            ft["rel_" + key] = ft[key] - med
    probs = []
    for ft in feats:
        x = [ft[name] for name in FEATURE_ORDER]
        raw = INIT_LOG_ODDS
        for tree in TREES:
            node = 0
            left = tree["l"]
            while left[node] != -1:
                if x[tree["f"][node]] <= tree["t"][node]:
                    node = left[node]
                else:
                    node = tree["r"][node]
            raw += LEARNING_RATE * tree["v"][node]
        probs.append(1.0 / (1.0 + math.exp(-raw)))
    return elig, probs


def platform_drift(games):
    """Log ratio of total daily visits, second half vs first half."""
    first = 0.0
    second = 0.0
    for g in games:
        d = g.get("daily_visits") or []
        h = len(d) // 2
        first += sum(d[:h])
        second += sum(d[h:])
    return math.log((second + 1.0) / (first + 1.0))

# ----------------------------------------------------------------- picks

# 1 / log2(i + 1) for rank i, and its prefix sums, for the score formula.
GAIN = [0.0] + [1.0 / math.log2(i + 1) for i in range(1, 25)]
GAIN_CUM = [0.0]
for _i in range(1, 25):
    GAIN_CUM.append(GAIN_CUM[-1] + GAIN[_i])

DRIFT_GATE = 0.07


def choose_picks(elig, probs, drift):
    if drift < DRIFT_GATE:
        return []
    ranked = sorted(zip([g["id"] for g in elig], probs),
                    key=lambda t: -t[1])
    expected = sum(probs)
    denom_n = max(0, min(int(round(expected)), 10))
    gained = 0.0
    best_score = 0.0
    best = []
    for i, (gid, p) in enumerate(ranked[:10]):
        gained += p * GAIN[i + 1]
        score = gained / GAIN_CUM[max(i + 1, denom_n)]
        if score > best_score:
            best_score = score
            best = [g for g, _ in ranked[:i + 1]]
    return best


def answer_for_snapshot(snap):
    games = snap.get("games", [])
    elig, probs = snapshot_probs(games)
    drift = platform_drift(games)
    return choose_picks(elig, probs, drift)

# ------------------------------------------------------------------- main

def main(argv):
    # The harness names the case directories in its environment; the
    # sandbox layout mounts them at /input and /output; explicit
    # arguments win, for local runs.
    in_dir = argv[1] if len(argv) > 1 else os.environ.get(
        "MAKEFUN_INPUT_DIR", "/input")
    out_dir = argv[2] if len(argv) > 2 else os.environ.get(
        "MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        try:
            picks = answer_for_snapshot(snap)
        except Exception:
            picks = []
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            json.dump({"ranked": picks}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
