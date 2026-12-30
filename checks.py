"""Cheap preflight and negative-path checks. Uses only generated fixtures and dev."""
import ast
import io
import subprocess
import sys

import numpy as np
import soundfile as sf

from assets import ROOT, BASE, file_sha
from corpus import Data, N, RATE, aligned_audio, checked, encoded, load_dev, mix
from scoring import (at_threshold, auc, native_map, run_models, silero, source_fn,
                     threshold_grid, tiny, warm, web)


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def source_check(name, code):
    require(len(code) <= 500, "500-byte limit exceeded")
    tree = ast.parse(code)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(i.name for i in node.names)
        if isinstance(node, ast.ImportFrom):
            imports.add(node.module)
        if isinstance(node, ast.Name):
            require(node.id not in ("open", "__import__", "exec", "eval", "compile", "globals"),
                    "Model cannot load code or data dynamically")
    allowed = {"math"} if name == "A" else {"numpy", "math"}
    require(imports <= allowed, "Unexpected model import")
    return source_fn(code)


def sources():
    return {n: source_check(n, (ROOT / f"vad_{n.lower()}.py").read_bytes()) for n in ("A", "B")}


def raises(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"Expected {exc.__name__}")


def check_metrics():
    y = np.array([0, 1, 0, 1], dtype=bool)
    x = np.array([0, 0, 1, 2], dtype=float)
    require(auc(y, x) == .625 and auc(y, np.ones(4)) == .5, "Tie handling")
    bg = np.array([1, 0, 0, 0], dtype=bool)
    d = Data(None, y, bg, None, None, None)
    m = at_threshold(d, x, 0.)
    require((m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1), "Decision counts")
    require(m["far"] == .5 and m["f1"] == .5 and m["bg_far"] == 0., "Background mask")
    require(auc(y, (x>0)*1.) == (m["recall"]+1-m["far"])/2, "Hard AUC")
    grid = [-.1, 0, .5, 1, 2]
    t = threshold_grid(d, x, np.array(grid))
    require(t == max(grid, key=lambda h: at_threshold(d, x, h)["utility"]), "Threshold search")
    raises(ValueError, lambda: at_threshold(d, np.full(4, np.nan), 0))
    raises(ValueError, lambda: at_threshold(d, x[:-1], 0))


def check_mixing():
    rng = np.random.default_rng(210)
    buf = io.BytesIO()
    sf.write(buf, rng.normal(0, .07, N*8+17), RATE, format="FLAC")
    # Exact 15 ms boundary belongs to the word on its right, end is exclusive.
    x, y = aligned_audio(buf.getvalue(), {"0": dict(text="a", xmin=.015, xmax=.075),
                                          "1": dict(text="b", xmin=.120, xmax=.18)})
    require(np.array_equal(y, [1,1,0,0,1,1,0,0]), "Word timing convention or tail trim")
    scene = dict(gaps=[2,3], speech=["one"], bed=["noise"], offset=10, snr=0, level_db=-32)
    waves = {"noise": rng.standard_normal(16000)}
    for level in (0, 5, 10, 15, 20):
        scene["snr"] = level
        signal, labels, bg = mix(scene, {"one": (x, y)}, waves)
        require(signal.shape == (13, N) and signal.dtype == np.dtype("<i2"), "PCM contract")
        require(labels.sum() == 4 and bg.sum() == 5 and not (labels & bg).any(), "Mask construction")
        require(np.max(np.abs(signal.astype(int))) <= 32113, "Limiter")
        require(np.array_equal(signal, mix(scene, {"one": (x, y)}, waves)[0]), "Nondeterministic mix")
    for n in (1, 7, 8, 9, 15, 16, 17, 32, 1000):
        mapped = native_map(np.arange((n*N+511)//512), n)
        require(len(mapped)==n, "Silero temporal mapping length")
        for i, index in enumerate(mapped):
            a = i*N
            overlap = lambda j: max(0, min(a+N, j*512+512)-max(a, j*512))
            require(overlap(index) == max(overlap(a//512), overlap((a+N-1)//512)),
                    "Silero maximum-overlap mapping")


def check_nearly_constant():
    from programs import B0, features, trailing_mean
    rng = np.random.default_rng(904)
    one = rng.integers(-28000, 28000, size=N, dtype=np.int16)
    x = np.tile(one, (36, 1))
    x[1::2, 240] += 1
    d = Data(x, np.zeros(36, bool), None, np.array([36]), None, None)
    low = np.log(B0["fl"]+abs(np.fft.rfft(x*np.hanning(N))))[:,B0["lo"]:B0["hi"]]
    expected = low[-B0["k"]:].std(axis=0).mean()
    actual = -features("B", d, B0)[8, -1]
    require(expected > 0 and abs(expected-actual) < 1e-12, "One-LSB spectral changes lost")
    history = np.r_[rng.standard_normal(500), np.zeros(100), rng.standard_normal(31), np.zeros(100)]
    rolling = trailing_mean(history, 13)
    require(np.all(rolling[513:600] == 0) and np.all(rolling[-80:] == 0), "Silence tie drift")


def test(cache, run):
    require(sys.byteorder == "little", "Models accept little-endian native int16")
    checked(run)
    raises(PermissionError, lambda: load_dev(run, "holdout"))
    raises(AssertionError, lambda: source_check("A", b"import numpy\n"))
    raises(AssertionError, lambda: source_check("B", b"#"*501))
    check_metrics()
    check_mixing()
    check_nearly_constant()
    fn = sources()
    # Isolated interpreter with site disabled proves that A needs no third party module.
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c",
                    "from runpy import run_path;import sys;f=run_path(sys.argv[1])['vad'];"
                    "s=[];assert all(f(bytes(960),s)<=0 for _ in range(40))", str(ROOT/"vad_a.py")], check=True)
    synthetic = [np.zeros(N), np.full(N,-32768), np.full(N,32767),
                 np.resize([32767, -32768], N), np.resize([30000, 0, 0, 0, 0], N),
                 np.sin(np.arange(N)*.1)*12000]
    for n, f in fn.items():
        for fixture in synthetic:
            x = fixture.astype("<i2").tobytes()
            s = []
            a = np.array([f(x, s) for _ in range(80)])
            require(np.isfinite(a).all() and len(s) <= 20, f"{n} state or numerical failure")
            if not np.any(fixture):
                require((a<=0).all(), "Expected silence to be rejected")
    require(file_sha(cache/"silero_vad.onnx") == BASE["silero_vad.onnx"][1], "Silero model checksum")
    d = load_dev(run, "val")
    models = {"A":tiny(fn["A"]), "B":tiny(fn["B"]), "WebRTC":web(3), "Silero":silero(cache)}
    warm(d, models)
    k = 4
    size = d.ends[k-1]
    sample = Data(*(v[:(k if i==3 else size)] for i, v in enumerate(vars(d).values())))
    preds, times = run_models(sample, models)
    require(set(np.unique(preds["WebRTC"])) <= {0.,1.}, "WebRTC must give hard decisions")
    require(np.min(preds["Silero"])>=0 and np.max(preds["Silero"])<=1, "ONNX probability range")
    for n, sc in preds.items():
        r = at_threshold(sample, sc, 0 if n in ("A","B") else .5, detailed=True)
        encoded(r)
        require(sum(r[j] for j in ("tp","tn","fp","fn")) == size and times[n]["total_ns"] > 0,
                "Miniature dev run failed")
    print("Passed input, isolation, split, boundary, SNR, score, reset, size and four-model dev checks.", flush=True)
