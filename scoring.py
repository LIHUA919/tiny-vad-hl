"""Comparable single-stream inference, timing and scoring. Input is always PCM bytes."""
from pathlib import Path
from time import perf_counter_ns
import gc

import numpy as np
import onnxruntime as ort
from scipy.stats import rankdata
import webrtcvad
import _webrtcvad

from assets import ROOT, file_sha
from corpus import Data, SNRS, N, RATE


def auc(y, score):
    """Mann-Whitney AUC, mid-ranks for ties (including hard binary decisions)."""
    n = int(y.sum())
    if n == 0 or n == y.size:
        return None
    r = rankdata(score, method="average")
    return float((r[y].sum() - n*(n+1)/2) / (n*(y.size-n)))


def counts(y, positive):
    return {"tp": int((positive & y).sum()), "fp": int((positive & ~y).sum()),
            "fn": int((~positive & y).sum()), "tn": int((~positive & ~y).sum())}


def ratio(a, b):
    return float(a / b) if b else None


def at_threshold(data, score, threshold, area=None, detailed=False):
    y, bg = data.y, data.bg
    if score.shape != y.shape or not np.isfinite(score).all():
        raise ValueError("A finite score is required for every frame")
    hit = score > threshold
    c = counts(y, hit)
    tp, fp, tn, fn = (c[k] for k in ("tp", "fp", "tn", "fn"))
    area = auc(y, score) if area is None else area
    f1 = ratio(2*tp, 2*tp+fp+fn)
    bg_far = ratio((hit & bg).sum(), bg.sum())
    out = dict(auc=area, f1=f1, far=ratio(fp, fp+tn), miss=ratio(fn, tp+fn),
               recall=ratio(tp, tp+fn), precision=ratio(tp, tp+fp),
               bg_far=bg_far, **c)
    if None not in (area, f1, bg_far):
        out["utility"] = .4*area + .4*f1 + .2*(1-bg_far)
    if detailed:
        for kind, mask in (("background", bg), ("music", bg & data.music),
                           ("environment", bg & ~data.music), ("pause", ~bg & ~y),
                           ("standalone", data.snr < 0)):
            n, failed = int(mask.sum()), int((hit & mask).sum())
            out[kind] = dict(far=ratio(failed, n), frames=n, fp=failed)
        out["snr"] = {}
        for level in SNRS:
            mask = data.snr == level
            if mask.any():
                sub = Data(None, y[mask], bg[mask], None, None, None)
                out["snr"][str(level)] = at_threshold(sub, score[mask], threshold)
    return out


def threshold_grid(data, scores, grid):
    """Exact evaluation at all cutoffs from one sorted array and cumulative counts."""
    order = np.argsort(scores, kind="stable")
    idx = np.searchsorted(scores[order], grid, side="right")
    pos = np.r_[0, data.y[order].cumsum()]
    bg = np.r_[0, data.bg[order].cumsum()]
    tp = pos[-1] - pos[idx]
    p = len(scores)-idx
    f1 = 2*tp/(p+pos[-1])
    no_alarm = bg[idx]/bg[-1]
    u = .4*f1+.2*no_alarm
    return float(grid[int(np.argmax(u))])


def source_fn(code):
    ns = {}
    exec(compile(code, "<tiny-vad>", "exec"), ns)
    return ns["vad"]


def tiny(fn):
    def start():
        state = []
        return lambda frames: [fn(frame, state) for frame in frames]
    return start


def web(mode):
    def start():
        model = webrtcvad.Vad(mode)
        return lambda frames: [model.is_speech(x, RATE) for x in frames]
    return start


def native_map(p, n):
    # Equal overlap goes to the block containing the half-open midpoint.
    return p[(np.arange(n) * N + N//2) // 512]


def silero(cache):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    session = ort.InferenceSession(str(cache / "silero_vad.onnx"), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("Unexpected inference provider")

    def start():
        chunk = np.zeros((1, 576), np.float32)
        feed = {"input": chunk, "sr": np.array(16000, np.int64),
                "state": np.zeros((2, 1, 128), np.float32)}

        def run(frames):
            raw = b"".join(frames)
            raw += bytes(-len(raw) % 1024)
            chunks = np.frombuffer(raw, "<i2").reshape(-1, 512)
            p = np.empty(len(chunks), np.float64)
            for i, samples in enumerate(chunks):
                np.multiply(samples, np.float32(1/32768), out=chunk[0, 64:])
                prob, feed["state"] = session.run(None, feed)
                chunk[0, :64] = chunk[0, -64:]
                p[i] = prob.item()
            return native_map(p, len(frames))
        return run
    return start


def payloads(cache):
    paths = {"A": [ROOT / "vad_a.py"], "B": [ROOT / "vad_b.py"],
             "WebRTC": [Path(_webrtcvad.__file__), Path(webrtcvad.__file__)],
             "Silero": [cache / "silero_vad.onnx"]}
    return {key: {path.name: {"bytes": path.stat().st_size, "sha256": file_sha(path)}
                  for path in files} for key, files in paths.items()}


def run_models(data, models, progress=False):
    keys = list(models)
    preds = {m: np.empty(len(data.y), np.float64) for m in keys}
    ns = {m: [] for m in keys}
    lengths = []
    for i, block in enumerate(data.parts()):
        frames = [x.tobytes() for x in data.frames[block]]
        lengths.append(len(frames))
        # Rotate the first detector to avoid a fixed ordering advantage.
        j = i % len(keys)
        for name in keys[j:]+keys[:j]:
            run = models[name]()
            gc_on = gc.isenabled()
            gc.disable()
            try:
                t = perf_counter_ns()
                scores = run(frames)
                elapsed = perf_counter_ns()-t
            finally:
                if gc_on:
                    gc.enable()
            if len(scores) != len(frames):
                raise ValueError(f"Wrong length for {name}")
            preds[name][block] = scores
            ns[name].append(elapsed)
        if progress and (i+1) % 100 == 0:
            print(f"{i+1} streams processed", flush=True)
    times = {}
    for name in keys:
        if not np.isfinite(preds[name]).all():
            raise ValueError(f"Nonfinite score from {name}")
        per_stream = np.asarray(ns[name]) / (1000*np.asarray(lengths))
        times[name] = dict(total_ns=sum(ns[name]), us_per_frame=sum(ns[name])/(1000*len(data.y)),
                           stream_median_us=float(np.median(per_stream)),
                           stream_p90_us=float(np.quantile(per_stream, .90)))
    return preds, times


def warm(data, models):
    frames = [x.tobytes() for x in data.frames[:800]]
    for start in models.values():
        a = np.asarray(start()(frames), dtype=float)
        b = np.asarray(start()(frames), dtype=float)
        if a.shape != (len(frames),) or not np.isfinite(a).all() or not np.array_equal(a, b):
            raise ValueError("Reset or finite score check failed")


def calibrate_baselines(cache, val):
    models = {"WebRTC"+str(m): web(m) for m in range(4)}
    models["Silero"] = silero(cache)
    warm(val, models)
    preds, times = run_models(val, models)
    reports = {k: at_threshold(val, preds[k], .5) for k in models}
    choice = max(range(4), key=lambda m: reports["WebRTC"+str(m)]["utility"])
    t = threshold_grid(val, preds["Silero"], np.arange(1, 100)/100)
    reports["Silero_tuned"] = at_threshold(val, preds["Silero"], t)
    return {"mode": choice, "silero_threshold": t, "val": reports, "timing": times}
