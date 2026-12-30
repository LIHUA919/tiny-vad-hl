"""Development audit, immutable freeze and single-use final evaluation."""
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import json
import os
import platform
import subprocess
import sys

import numpy as np
import soundfile as sf

from assets import ROOT, download, file_sha, verify
from checks import require, sources, test
from corpus import (checked, encoded, load_dev, lock_split, now, open_final_once, prepare_dev,
                    save_once)
from programs import features, margins
from scoring import (at_threshold, calibrate_baselines, payloads, run_models,
                     silero, tiny, warm, web)

RECORD = ROOT / "record"
SCRIPTS = ("assets.py", "bench.py", "corpus.py", "scoring.py", "programs.py", "learn.py",
           "checks.py", "evaluate.py", "requirements.txt", "download.sh", "reproduce.sh",
           "sources.sha256", "vad_a.py", "vad_b.py")
RECEIPTS = ("manifest.json", "manifest.sha256", "split-lock.json", "train.sha256", "val.sha256",
            "validation.json", "freeze.json", "freeze.sha256", "holdout.started",
            "result.json", "result.sha256")
TRACES = ("selection.json", "search_a.json", "search_b.json")


def read(path):
    return json.loads(path.read_bytes())


def stamp(path):
    return f"{file_sha(path)}  {path.name}\n".encode()


def same_stamp(path):
    return path.with_suffix(".sha256").read_bytes() == stamp(path)


def fingerprint():
    return {n: file_sha(ROOT / n) for n in SCRIPTS}


def dependencies():
    locked = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, expected = line.split("==")
        locked[name] = version(name)
        require(locked[name] == expected, f"{name}=={expected} required")
    return locked


def environment():
    def sysctl(k):
        if sys.platform == "darwin":
            p = subprocess.run(["/usr/sbin/sysctl", "-n", k], text=True, capture_output=True)
            if not p.returncode:
                return p.stdout.strip()
    return {"platform": platform.platform(), "arch": platform.machine(),
            "chip": sysctl("machdep.cpu.brand_string") or platform.processor(),
            "ram": sysctl("hw.memsize"), "python": platform.python_version(),
            "packages": dependencies(), "libsndfile": sf.__libsndfile_version__,
            "onnx": "CPUExecutionProvider, sequential, intra_op=1, inter_op=1",
            "threads": {n: os.environ.get(n) for n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                        "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")}}


def adopt(cache, run):
    """Copy only selected sources, never silently replace an earlier selection."""
    require(not (run/"freeze.json").exists(), "Closed after freeze")
    sel = read(run/"learned"/"selection.json")
    require(sel["manifest"] == file_sha(run/"manifest.json"), "Wrong split at selection")
    for key in ("A", "B"):
        fname = "vad_"+key.lower()+".py"
        path = run / "learned" / fname
        require(file_sha(path) == sel[key]["sha256"], "Selection hash mismatch")
        save_once(ROOT / fname, path.read_bytes())
    sources()
    print("Adopted both selected programs.")


def make_models(cache, cfg):
    f = sources()
    return {"A": tiny(f["A"]), "B": tiny(f["B"]), "WebRTC": web(cfg["mode"]),
            "Silero": silero(cache)}


def thresholds(cfg):
    return {"A":0., "B":0., "WebRTC":.5, "Silero":cfg["silero_threshold"]}


def validate(cache, run):
    require(not (run/"freeze.json").exists() and not (run/"holdout.started").exists(), "Validation closed")
    selection = read(run / "learned"/"selection.json")
    require(selection["manifest"] == file_sha(run/"manifest.json"), "Wrong training manifest")
    for name, expected in selection["files"].items():
        require(file_sha(ROOT/name) == expected, "Search program changed")
    test(cache, run)
    started = now()
    fn = sources()
    audit = {"start": started, "manifest": file_sha(run/"manifest.json"), "files": fingerprint(),
             "search": {p: file_sha(run/"learned"/p) for p in TRACES}, "host": environment()}
    for split in ("train", "val"):
        d = load_dev(run, split)
        block = {"frames":len(d.y), "streams":len(d.ends), "pcm_and_reference":d.hash()}
        print(f"Checking actual sources on {split}, {len(d.y):,} frames", flush=True)
        preds, times = run_models(d, {k:tiny(v) for k,v in fn.items()})
        for n in ("A","B"):
            w = selection[n]
            require(file_sha(ROOT / f"vad_{n.lower()}.py") == w["sha256"], "Candidate changed")
            f = features(n, d, w["params"])
            fast = margins(n, f, w["weights"], w["threshold"])
            err = float(np.max(abs(fast-preds[n])))
            disagreements = int(((fast>0) != (preds[n]>0)).sum())
            require(err < 2e-6 and disagreements == 0, f"Source/accelerator mismatch in {split} {n}")
            scores = at_threshold(d, preds[n], 0., detailed=True)
            if split == "val":
                require(abs(scores["utility"]-w["val"]["utility"]) < 1e-6, "Reported utility mismatch")
            block[n] = {"score_error_max":err, "decision_differences":disagreements,
                        "metrics":scores, "timing":times[n]}
            print(f"  {n} AUC {scores['auc']:.6f}, F1 {scores['f1']:.6f}, {disagreements} decision differences", flush=True)
        audit[split] = block
        if split == "val":
            print("Calibrating reference baselines on validation only", flush=True)
            audit["baselines"] = calibrate_baselines(cache, d)
        del d, preds
    require(audit["files"] == fingerprint(), "Code changed during validation")
    audit["finish"] = now()
    (run/"validation.json").write_bytes(encoded(audit))
    print("Development parity complete. No final-test audio accessed.", flush=True)


def freeze(cache, run):
    checked(run)
    verify(cache)
    require(not (run/"holdout.started").exists(), "Already started")
    rec = read(run/"validation.json")
    require(rec["files"] == fingerprint(), "Code changed since validation")
    require(rec["manifest"] == file_sha(run/"manifest.json"), "Manifest changed since validation")
    require(all(file_sha(run/"learned"/name) == h for name,h in rec["search"].items()), "Search evidence changed")
    require(all(rec[s][n]["decision_differences"] == 0 for s in ("train","val") for n in ("A","B")), "Validation failed")
    cfg = {k:rec["baselines"][k] for k in ("mode","silero_threshold")}
    frozen = {"utc":now(), "manifest":rec["manifest"], "files":fingerprint(),
              "validation":file_sha(run/"validation.json"), "baseline_config":cfg, "thresholds":thresholds(cfg),
              "packages":dependencies(), "payloads":payloads(cache),
              "dev_digests":{s:rec[s]["pcm_and_reference"] for s in ("train","val")}}
    save_once(run/"freeze.json", encoded(frozen))
    save_once(run/"freeze.sha256", stamp(run/"freeze.json"))
    print("Freeze SHA-256",file_sha(run/"freeze.json"))
    for key in ("vad_a.py","vad_b.py"):
        print(key,(ROOT/key).stat().st_size,"bytes",frozen["files"][key])
    print("Baseline config", cfg)


def guard(run):
    checked(run)
    require(same_stamp(run/"freeze.json"), "Freeze receipt mismatch")
    f = read(run/"freeze.json")
    require(f["files"]==fingerprint(), "A frozen file changed")
    require(file_sha(run/"manifest.json")==f["manifest"], "Wrong manifest")
    require(f["packages"]==dependencies(), "Dependency drift")
    for s,h in f["dev_digests"].items():
        require((run/(s+".sha256")).read_text().strip()==h, "Development corpus drift")
    return f


def report(data, preds, times, cfg, sizes):
    model_rows = {}
    for key, threshold in thresholds(cfg).items():
        model_rows[key] = {"bytes":sum(v["bytes"] for v in sizes[key].values()),
                           "threshold":threshold, "metrics":at_threshold(data, preds[key], threshold, detailed=True),
                           "timing":times[key], "scores_sha256":sha256(preds[key].astype("<f8").tobytes()).hexdigest()}
    return {"frames":len(data.y), "streams":len(data.ends), "positive":int(data.y.sum()),
            "negative":int((~data.y).sum()), "background":int(data.bg.sum()),
            "data_sha256":data.hash(), "models":model_rows,
            "silero_at_0.50":at_threshold(data,preds["Silero"],.5,detailed=True)}


def verify_counts(result):
    n = result["frames"]
    require(n==result["positive"]+result["negative"] and n>0, "Frame total")
    for key, row in result["models"].items():
        m = row["metrics"]
        tp,fp,tn,fn = (m[k] for k in ("tp","fp","tn","fn"))
        require(tp+fn==result["positive"] and tn+fp==result["negative"], "Confusion total")
        require(m["f1"]==2*tp/(2*tp+fp+fn) and m["far"]==fp/(fp+tn), "F1 or FAR")
        require(m["bg_far"]==m["background"]["fp"]/result["background"], "Background FAR")
        for name in ("frames","fp"):
            require(m["music"][name]+m["environment"][name]==m["background"][name], "Breakdown")
        require(m["background"]["fp"]+m["pause"]["fp"]==fp, "Pause and noise bookkeeping")
        require(sum(sum(s[c] for c in ("tp","tn","fp","fn")) for s in m["snr"].values())+
                m["standalone"]["frames"]==n, "SNR strata")
        require(row["timing"]["us_per_frame"]==row["timing"]["total_ns"]/(1000*n), "Timing divisor")
        if key=="WebRTC":
            require(abs(m["auc"]-(m["recall"]+1-m["far"])/2)<1e-12, "Binary AUC identity")
        if key in ("A","B"):
            require(0<row["bytes"]<=500, "Program size")
    require(set(result["models"])=={"A","B","WebRTC","Silero"}, "Missing detector")


def show(result):
    print("model          bytes     ROC-AUC     F1        BG FAR    Music     Env       us/frame")
    for key in ("A","B","WebRTC","Silero"):
        row = result["models"][key]
        m = row["metrics"]
        print(f"{key:10} {row['bytes']:9d}     {m['auc']:.5f}    {m['f1']:.5f}   {m['bg_far']:7.2%}   "
              f"{m['music']['far']:7.2%}   {m['environment']['far']:7.2%}   {row['timing']['us_per_frame']:8.2f}")


def score(cache, run):
    if (run/"holdout.started").exists():
        raise FileExistsError("Already consumed. Use verify. This action will never retry the final set.")
    frozen = guard(run)
    verify(cache)
    cfg = frozen["baseline_config"]
    sizes = payloads(cache)
    env = environment()
    models = make_models(cache, cfg)
    val = load_dev(run, "val")
    warm(val, models)
    # Rehearse scoring, serialization and all count checks before acquiring the marker.
    from learn import subset
    dev = subset(val, 15)
    sample = report(dev, *run_models(dev, models), cfg, sizes)
    verify_counts(json.loads(encoded(sample)))
    del val, dev, sample
    digest = file_sha(run/"freeze.json")
    guard(run)
    print("Acquiring the one-shot marker and rendering the final streams", flush=True)
    data = open_final_once(cache, run, digest)
    preds, times = run_models(data, models, progress=True)
    result = report(data, preds, times, cfg, sizes)
    result.update(utc=now(), manifest=frozen["manifest"], freeze=digest, host=env,
                  payloads=sizes, baseline_config=cfg, marker=file_sha(run/"holdout.started"))
    # Write the aggregate receipt before any presentation step. No second pass.
    save_once(run/"result.json", encoded(result))
    save_once(run/"result.sha256", stamp(run/"result.json"))
    verify_result(cache, run)


def verify_result(cache, run):
    """Read hashes and aggregates only. Never re-render or replay final audio."""
    frozen = guard(run)
    require(same_stamp(run/"result.json"), "Result checksum")
    r = read(run/"result.json")
    marker = read(run/"holdout.started")
    require(file_sha(run/"holdout.started")==r["marker"], "Marker mismatch")
    require(file_sha(run/"freeze.json")==marker["freeze"]==r["freeze"], "Freeze mismatch")
    require(frozen["manifest"]==r["manifest"]==marker["manifest"], "Manifest mismatch")
    require(r["baseline_config"]==frozen["baseline_config"], "Baseline config drift")
    require(datetime.fromisoformat(marker["utc"])>=datetime.fromisoformat(frozen["utc"])
            and datetime.fromisoformat(r["utc"])>=datetime.fromisoformat(marker["utc"]), "Invalid chronology")
    verify_counts(r)
    for key, row in r["models"].items():
        require(row["threshold"]==frozen["thresholds"][key], "Threshold mismatch")
    show(r)
    print(f"{r['frames']:,} common frames. Result SHA-256 {file_sha(run/'result.json')}", flush=True)


def archive(cache, run):
    verify_result(cache, run)
    RECORD.mkdir(exist_ok=True)
    frozen = read(run/"freeze.json")
    require(frozen["validation"]==file_sha(run/"validation.json"), "Original validation receipt required")
    for name in RECEIPTS:
        save_once(RECORD/name, (run/name).read_bytes())
    for name in TRACES:
        save_once(RECORD/name, (run/"learned"/name).read_bytes())
    for name in RECEIPTS+TRACES:
        require(file_sha(RECORD/name)==file_sha((run/"learned" if name in TRACES else run)/name), "Archive copy")
    print("Original receipts verified and archived.")


def reproduce(cache, run, regenerate=False, only_dev=False):
    """Rebuild in a separate run directory. A repeated invocation is verification-only."""
    if (run/"holdout.started").exists():
        if not (run/"result.json").exists():
            raise FileExistsError("Final run was interrupted. Refusing to re-open it.")
        print("Reading saved aggregates only.")
        return verify_result(cache, run)
    require(run != RECORD.resolve(), "Keep original receipts immutable")
    expected = read(RECORD/"freeze.json")
    require(same_stamp(RECORD/"freeze.json") and fingerprint()==expected["files"], "Source/receipt mismatch")
    dependencies()
    download(cache)
    lock_split(cache, run)
    require(file_sha(run/"manifest.json")==expected["manifest"], "Manifest did not reproduce")
    prepare_dev(cache, run)
    test(cache, run)
    if regenerate:
        from learn import search
        search(cache, run)
        for key in ("vad_a.py","vad_b.py"):
            require(file_sha(run/"learned"/key)==expected["files"][key], "Regeneration failed: "+key)
        print("Both programs regenerated byte for byte.")
    if only_dev:
        print("Development preflight complete. No final audio was opened.")
        return
    save_once(run/"freeze.json", (RECORD/"freeze.json").read_bytes())
    save_once(run/"freeze.sha256", (RECORD/"freeze.sha256").read_bytes())
    score(cache, run)
    actual, ref = read(run/"result.json"), read(RECORD/"result.json")
    require(actual["data_sha256"]==ref["data_sha256"], "Final PCM or reference drift")
    for key in actual["models"]:
        a, b = actual["models"][key]["metrics"], ref["models"][key]["metrics"]
        print(f"{key} changes vs recorded run: AUC {a['auc']-b['auc']:+.8f}, F1 {a['f1']-b['f1']:+.8f}, BG FAR {a['bg_far']-b['bg_far']:+.8f}")
