"""Deterministic, gradient-free program search. Never loads final-test audio.

The hypotheses and discrete mutations are authored here. No classifier fit,
model service, autodiff or neural output is used to synthesize either file.
"""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from assets import file_sha
from corpus import checked, encoded, load_dev, now, Data
from programs import A0, B0, GRID, START, emit, features, margins, weights
from scoring import at_threshold, threshold_grid, source_fn

TOL = .001
LIMIT = 500


def subset(data, streams):
    n = data.ends[streams-1]
    return Data(data.frames[:n], data.y[:n], data.bg[:n], data.ends[:streams],
                data.music[:n], data.snr[:n])


def structures(name):
    """Counterfactuals and local changes to the window, bands and history."""
    if name == "A":
        yield A0
        for k in (7, 10, 12, 15, 17, 20):
            yield dict(A0, k=k)
        for peak in (2, 3, 5, 7):
            yield dict(A0, peak=peak)
        for t in (0, 2):
            yield dict(A0, tilt=t)
        for l, h in [(3, 18), (4, 18), (3, 25), (5, 25), (5, 20), (4, 28), (6, 24)]:
            yield dict(A0, lo=l, hi=h)
        for dec in (4, 5, 6, 10, 12):
            yield dict(A0, dec=dec, hi=min(22, 240//dec))
        for floor in (10000000, 30000000, 100000000, 200000000):
            yield dict(A0, fl=floor)
        for hp in (500, 2000, 10000, 30000):
            yield dict(A0, hp=hp)
        for floor in (500, 1000, 2000, 4000):
            yield dict(A0, fl=floor, window=False)
    else:
        yield B0
        for k in (8, 10, 12, 14, 15, 17, 20):
            yield dict(B0, k=k)
        for peak in (2, 3, 5, 7):
            yield dict(B0, peak=peak)
        for lag in (2, 4, 5, 6):
            yield dict(B0, lag=lag)
        for l, h in [(2, 24), (3, 20), (4, 22), (4, 28), (3, 34), (4, 42), (5, 27)]:
            yield dict(B0, lo=l, hi=h)
        for floor in (50, 100, 200, 600, 1000, 2000):
            yield dict(B0, fl=floor)
        for l, h in [(3, 25), (20, 75), (30, 90), (9, 45), (55, 128), (20, 95)]:
            yield dict(B0, jl=l, jh=h)
        for l, h in [(4, 13), (5, 20), (6, 16), (6, 22), (4, 25)]:
            yield dict(B0, hp=l, lp=h)
        for m, h, end in [(70, 120, 220), (80, 150, 225), (85, 165, 210),
                          (90, 180, 240), (105, 185, 235), (120, 155, 220)]:
            yield dict(B0, mid=m, high=h, end=end)
        yield dict(B0, window=False)


def quick(data, scores):
    """Rank and cutoff proxy used for training only. Bins are 0.025 score units."""
    bins = 9600
    bucket = (scores*40 + 4000).clip(0, bins-1).astype(np.intp)
    h = np.bincount(bucket, minlength=bins)
    p = np.bincount(bucket, data.y, minlength=bins)
    bg = np.bincount(bucket, data.bg, minlength=bins)
    n = h-p
    a = float((p*(n.cumsum()-.5*n)).sum() / (n.sum()*p.sum()))
    idx = np.arange(3, bins, 4)
    f1 = 2*(p.sum()-p.cumsum()[idx]) / (p.sum()+len(scores)-h.cumsum()[idx])
    util = .40*a+.40*f1+.20*bg.cumsum()[idx]/bg.sum()
    best = int(np.argmax(util))
    return float(util[best]), float((idx[best]+1-4000)/40)


def fit(name, data, p, f, initial, passes):
    """Coordinate mutations in the program literals, retaining train improvements."""
    trials, history = 0, []

    def objective(w):
        nonlocal trials
        trials += 1
        val, cut = quick(data, margins(name, f, w))
        length = len(emit(name, p, w, cut).encode())
        return (val if length <= LIMIT else -1, -length, cut)

    w = list(initial)
    best = objective(w)
    for i in range(passes):
        before = tuple(w)
        indices = range(len(w)) if i % 2 == 0 else reversed(range(len(w)))
        for j in indices:
            for v in GRID[name][j]:
                if v == w[j]:
                    continue
                proposal = w.copy()
                proposal[j] = v
                score = objective(proposal)
                if score[:2] > best[:2]:
                    best, w = score, proposal
                    history.append([trials, j, v, round(best[0], 8)])
        if tuple(w) == before:
            break
    return {"params": p, "weights": w, "train_proxy": best[0], "bytes_at_train_cut": -best[1],
            "train_cut": best[2], "moves": history, "tested": trials, "initial": initial}


def exact(name, data, f, rec):
    """A held-out development partition chooses a cutoff with exact tie handling."""
    w, p = rec["weights"], rec["params"]
    score = margins(name, f, w)
    t = threshold_grid(data, score, np.arange(1, 1001)/10)
    if len(emit(name, p, w, t)) > LIMIT:
        t = threshold_grid(data, score, np.arange(1, 101))
    if len(emit(name, p, w, t)) > LIMIT:
        return None
    code = emit(name, p, w, t)
    val = at_threshold(data, score, t)
    return {"params": p, "weights": w, "threshold": t, "bytes": len(code.encode()),
            "sha256": sha256(code.encode()).hexdigest(), "val": val, "source": code}


def sanity(data, f, name, rec):
    fn = source_fn(rec["source"])
    pred = margins(name, f, rec["weights"], rec["threshold"])
    for part in list(data.parts())[:2]:
        state = []
        direct = [fn(x.tobytes(), state) for x in data.frames[part]]
        np.testing.assert_allclose(direct, pred[part], rtol=0, atol=2e-6)


def ablations(name, w):
    yield w
    for i in ((1, 3) if name == "A" else (1, 3, 4, 6, 7, 8)):
        if w[i]:
            yield [0 if j == i else v for j, v in enumerate(w)]


def shortlist(name, rows):
    eligible = sorted((r for r in rows if r["train_proxy"] >= 0),
                      key=lambda r: (-r["train_proxy"], r["bytes_at_train_cut"]))
    chosen = eligible[:6]
    for extra in (rows[0], min(eligible, key=lambda r: r["bytes_at_train_cut"]),
                  next((r for r in eligible if not r["params"]["window"]), None)):
        if extra and extra["train_proxy"] >= 0 and extra not in chosen:
            chosen.append(extra)
    # Try the best training-side mutation of each parameter together.
    base = A0 if name == "A" else B0
    fused = dict(base)
    used = set()
    for row in eligible:
        changes = {k: v for k, v in row["params"].items() if v != base[k]}
        if row["train_proxy"] <= rows[0]["train_proxy"] or not row["params"]["window"]:
            continue
        if used.isdisjoint(changes):
            fused.update(changes)
            used.update(changes)
    if name == "A":
        fused["hi"] = min(fused["hi"], 240//fused["dec"])
    if all(r["params"] != fused for r in chosen):
        chosen.append(dict(params=fused, weights=eligible[0]["weights"]))
    return chosen


def energy_reference(data):
    # Same causal history for both variants, for the improvement comparison.
    from programs import trailing_peak
    values = []
    for sl in data.parts():
        level = np.abs(data.frames[sl].astype(np.int32)).sum(1)
        values.append(trailing_peak(level, 7))
    score = np.concatenate(values)
    t = threshold_grid(data, score, np.arange(1000, 3000001, 1000))
    return dict(threshold=t, val=at_threshold(data, score, t))


def optimize(name, train, val, out):
    pilot = subset(train, 192)
    runs, finalists, validation = [], [], []
    for p in structures(name):
        f = features(name, pilot, p)
        record = fit(name, pilot, p, f, START[name], 1)
        runs.append(record)
        if len(runs) % 10 == 0:
            print(f"{name}: {len(runs)} structures tried on train", flush=True)
    chosen = shortlist(name, runs)
    print(f"{name}: refining {len(chosen)} structures on all training streams", flush=True)
    for i, row in enumerate(chosen):
        p = row["params"]
        f = features(name, train, p)
        rec = fit(name, train, p, f, row["weights"], 3)
        finalists.append(rec)
        if rec["train_proxy"] < 0:
            continue
        f = features(name, val, p)
        for w in ablations(name, rec["weights"]):
            test = exact(name, val, f, dict(params=p, weights=w))
            if test:
                sanity(val, f, name, test)
                validation.append(test)
        print(f"{name}: {i+1}/{len(chosen)} refined", flush=True)
    top = max(x["val"]["utility"] for x in validation)
    winner = min((x for x in validation if x["val"]["utility"] >= top-TOL),
                 key=lambda x: (x["bytes"], -x["val"]["utility"], x["sha256"]))
    tested = sum(r["tested"] for r in runs+finalists)
    info = dict(name=name, pilot_streams=192, structures=runs, refined=finalists, validation=validation,
                train_proposals=tested, top_utility=top, tie_tolerance=TOL, winner=winner)
    (out / f"search_{name.lower()}.json").write_bytes(encoded(info))
    (out / f"vad_{name.lower()}.py").write_text(winner["source"])
    print(f"{name}: {tested} proposals. {winner['bytes']} bytes, val {winner['val']}", flush=True)
    return winner


def search(cache, run):
    if (run / "freeze.json").exists() or (run / "holdout.started").exists():
        raise PermissionError("Learning is closed after freeze")
    checked(run)
    out = run / "learned"
    out.mkdir(exist_ok=True)
    metadata = dict(started=now(), manifest=file_sha(run/"manifest.json"),
                    files={s: file_sha(Path(__file__).parent/s) for s in ("learn.py", "programs.py")})
    train, val = load_dev(run, "train"), load_dev(run, "val")
    metadata["energy"] = energy_reference(val)
    print("Causal level-only reference on val:", metadata["energy"], flush=True)
    for name in ("A", "B"):
        metadata[name] = optimize(name, train, val, out)
    metadata["finished"] = now()
    (out / "selection.json").write_bytes(encoded(metadata))
