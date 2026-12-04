# Undervisited Radar: rank the next Roblox breakout (make.fun).
# Offline, deterministic, no network. Reads every /input/<id>.in snapshot,
# writes /output/<id>.out as {"ranked": [ids]} (max 10, eligible games only).
# Model: spike-cleaned projection features + gradient boosting (120 depth-2
# trees) fitted on the 12 public practice snapshots. The fitted weights live
# in model.json next to this file (a text data file, as the rules allow).
# Picks with P >= 0.20, strongest first. A platform-slope gate outputs []
# on nothing-broke-out weeks.
import json, math, os

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "model.json"), "r", encoding="utf-8") as _fh:
    _M = json.load(_fh)
MU = _M["mu"]
SD = _M["sd"]
F0 = _M["F0"]
LR = _M["lr"]
TREES = _M["trees"]
TAU = _M["tau"]
GATE = _M["gate"]
FALLBACK = _M["fallback"]


def med(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0
    m = n // 2
    return a[m] if n % 2 else (a[m - 1] + a[m]) / 2


def logslope(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(v + 1) for v in vals]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def clean(d):
    m = med(d)
    if m == 0:
        nz = [v for v in d if v > 0]
        m = med(nz) if nz else 0
    thr = 3 * max(m, 1)
    cl = [v if v <= thr else m for v in d]
    nsp = sum(1 for v in d if v > thr)
    spr = (max(d) / max(m, 1)) if m else 0
    return cl, nsp, spr


def features(g):
    d = g.get("daily_visits") or []
    if not d:
        return None
    cl, nsp, spr = clean(d)
    nzvals = [v for v in cl if v > 0]
    S = med(nzvals[-3:]) if nzvals else 0
    sl = logslope(cl)
    nzidx = [i for i, v in enumerate(cl) if v > 0]
    if len(nzidx) >= 3:
        ys = [math.log(cl[i] + 1) for i in nzidx]
        xs = nzidx
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        slnz = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    else:
        slnz = 0.0
    visits = g.get("visits") or 0
    fav = (g.get("favorites") or 0) / visits if visits else 0
    need = 100000 - visits
    gg = min(max(math.exp(sl) - 1, 0.0), 0.35)
    if gg > 0.005:
        gain = S * (((1 + gg) ** 21 - 1) / gg + 9 * (1 + gg) ** 21)
    else:
        gain = S * 30
    ratio = gain / max(need, 1)
    return [
        math.log(ratio + 0.01),
        math.log10(S + 1),
        sl,
        slnz,
        float(nsp),
        math.log(spr + 1),
        fav,
        math.log(max(g.get("avg_session_min") or 0, 0.1)),
        math.log(max(g.get("days_since_release") or 1, 1)),
        float(len(nzvals)),
        math.log(visits + 1),
        math.log((d[-1] + 1) / max(S, 1)),
    ]


def predict(x):
    f = F0
    for t in TREES:
        node = t
        while node[0] == "s":
            node = node[3] if x[node[1]] <= node[2] else node[4]
        f += LR * node[1]
    return 1 / (1 + math.exp(-f))


def solve(snap):
    games = snap.get("games") or []
    if not games:
        return []
    nd = len(games[0].get("daily_visits") or [])
    if nd >= 2:
        plat = [sum((g.get("daily_visits") or [0] * nd)[t] for g in games) for t in range(nd)]
        if logslope(plat) < GATE:
            return []
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            continue
        x = features(g)
        if x is None:
            continue
        xs = [(v - MU[i]) / SD[i] for i, v in enumerate(x)]
        scored.append((predict(xs), str(g.get("id"))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    picks = [i for p, i in scored if p >= TAU][:10]
    if not picks and scored and scored[0][0] >= FALLBACK:
        picks = [scored[0][1]]
    return picks


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(inp, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = solve(snap)
        with open(os.path.join(out, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
