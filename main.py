#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Offline program, Python 3 standard library only. Reads one JSON snapshot
per *.in file from MAKEFUN_INPUT_DIR (default /input) and writes a ranked
shortlist to MAKEFUN_OUTPUT_DIR (default /output) as {"ranked": [...]}.

Method: spike-cleaned daily series -> 12 features per eligible game
(visits < 25,000) -> gradient-boosted trees (120 depth-2 trees, weights in
model.json) -> breakout probability. A platform log-slope week gate
returns an empty list on nothing-weeks. Picks are P >= 0.20 (max 10),
falling back to the single best pick when its P >= 0.10.
"""
import json
import math
import os
import statistics

BASE = os.path.dirname(os.path.abspath(__file__))
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


def load_model():
    with open(os.path.join(BASE, "model.json"), encoding="utf-8") as fh:
        return json.load(fh)


def least_squares_slope(xs, ys):
    """Slope of the least-squares line of ys against xs."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx


def clean_series(daily):
    """Winsorize spike days to the median.

    Median of the whole series; when it is 0, median of the nonzero days.
    Days above 3x the median are replaced by the median.
    Returns (cleaned, spike_count, spike_ratio).
    """
    m = statistics.median(daily)
    if m == 0:
        nonzero = [v for v in daily if v > 0]
        m = statistics.median(nonzero) if nonzero else 0
    threshold = 3 * max(m, 1)
    cleaned = [v if v <= threshold else m for v in daily]
    spikes = sum(1 for v in daily if v > threshold)
    ratio = (max(daily) / max(m, 1)) if m else 0.0
    return cleaned, spikes, ratio


def game_features(game):
    """The 12 features, in the order the fitted model expects."""
    daily = game["daily_visits"]
    cleaned, spikes, spike_ratio = clean_series(daily)
    nonzero = [v for v in cleaned if v > 0]
    # Sustained level: median of the last three nonzero cleaned days.
    tail = nonzero[-3:]
    level = statistics.median(tail) if tail else 0.0
    days = list(range(len(cleaned)))
    log_days = [math.log(v + 1) for v in cleaned]
    slope = least_squares_slope(days, log_days)
    # Slope over nonzero days only (0 when fewer than three nonzero days).
    nz_days = [i for i, v in enumerate(cleaned) if v > 0]
    if len(nz_days) >= 3:
        nz_slope = least_squares_slope(
            nz_days, [math.log(cleaned[i] + 1) for i in nz_days])
    else:
        nz_slope = 0.0
    visits = game["visits"]
    fav_share = game["favorites"] / visits if visits else 0.0
    # Projected 30-day gain: grow at the cleaned slope (capped) for 21 days,
    # then flat for 9 days; ratio against the visits still needed.
    growth = min(max(math.exp(slope) - 1, 0.0), 0.35)
    if growth > 0.005:
        gain = level * (((1 + growth) ** 21 - 1) / growth
                        + 9 * (1 + growth) ** 21)
    else:
        gain = level * 30
    need = BREAKOUT_VISITS - visits
    ratio = gain / max(need, 1)
    session = game["avg_session_min"]
    age = game["days_since_release"]
    return [
        math.log(ratio + 0.01),
        math.log10(level + 1),
        slope,
        nz_slope,
        float(spikes),
        math.log(spike_ratio + 1),
        fav_share,
        math.log(session) if session > 0 else 0.0,
        math.log(age) if age > 0 else 0.0,
        float(len(nonzero)),
        math.log(visits + 1),
        # Momentum: the raw most-recent day against the sustained level.
        # (The last day is deliberately NOT spike-cleaned here: a spike on
        # the final day is itself momentum signal.)
        math.log((daily[-1] + 1) / max(level, 1)),
    ]


def platform_slope(snapshot):
    """Log-linear slope of total daily visits across all games."""
    games = snapshot["games"]
    if not games:
        return 0.0
    n = len(games[0]["daily_visits"])
    totals = [0] * n
    for game in games:
        for i, v in enumerate(game["daily_visits"]):
            totals[i] += v
    return least_squares_slope(
        list(range(n)), [math.log(v + 1) for v in totals])


def predict(model, features):
    """Breakout probability from the fitted gradient-boosted trees."""
    mu = model["mu"]
    sd = model["sd"]
    z = [(x - mu[i]) / sd[i] for i, x in enumerate(features)]
    total = model["F0"]
    for tree in model["trees"]:
        node = tree
        while node[0] == "s":
            node = node[3] if z[node[1]] <= node[2] else node[4]
        total += model["lr"] * node[1]
    # Stable sigmoid: never overflows math.exp.
    if total >= 0:
        return 1.0 / (1.0 + math.exp(-total))
    e = math.exp(total)
    return e / (1.0 + e)


def rank(snapshot, model):
    """Ranked shortlist of eligible game ids for one snapshot."""
    if platform_slope(snapshot) < model["gate"]:
        return []
    scored = []
    for game in snapshot["games"]:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        scored.append((predict(model, game_features(game)), game["id"]))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    picks = [gid for prob, gid in scored if prob >= model["tau"]][:10]
    if not picks and scored and scored[0][0] >= model["fallback"]:
        picks = [scored[0][1]]
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    model = load_model()
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank(snapshot, model)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
