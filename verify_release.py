"""Offline v0.1.0 receipt checks. Never invokes a detector or renders audio."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REC = ROOT / "record"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_archive():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(digest(ROOT / name) == expected, f"Distribution mismatch in {name}")
    for name in ("manifest", "freeze", "result"):
        path = REC / (name + ".json")
        require(path.with_suffix(".sha256").read_text() == f"{digest(path)}  {path.name}\n",
                f"Bad {name} receipt")
    split = load(REC / "split-lock.json")
    frozen = load(REC / "freeze.json")
    start = load(REC / "holdout.started")
    result = load(REC / "result.json")
    audit = load(REC / "validation.json")
    chosen = load(REC / "selection.json")
    for doc in (split, frozen, start, result, audit, chosen):
        require(doc["manifest"] == digest(REC / "manifest.json"), "Split mismatch")
    times = [split["utc"], chosen["started"], chosen["finished"], audit["start"],
             audit["finish"], frozen["utc"], start["utc"], result["utc"]]
    dates = [datetime.fromisoformat(t) for t in times]
    require(all(a <= b for a, b in zip(dates, dates[1:])), "Inconsistent timestamps")
    require(start["freeze"] == result["freeze"] == digest(REC / "freeze.json"), "Freeze mismatch")
    require(result["marker"] == digest(REC / "holdout.started"), "Marker mismatch")
    require(frozen["validation"] == digest(REC / "validation.json"), "Validation mismatch")
    require(result["baseline_config"] == frozen["baseline_config"], "Baseline mismatch")
    for name, sha in frozen["files"].items():
        require(digest(ROOT / name) == sha, f"Frozen file changed in {name}")
    for name, sha in audit["search"].items():
        require(digest(REC / name) == sha, f"Search trace changed in {name}")
    for key in ("A", "B"):
        code = (ROOT / f"vad_{key.lower()}.py").read_bytes()
        require(len(code) <= 500 and chosen[key]["source"].encode() == code, f"Wrong source for {key}")
        require(all(audit[s][key]["decision_differences"] == 0 for s in ("train", "val")),
                f"Development decisions differ for {key}")
    with (ROOT / "results.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 4, "Expected four result rows")
    for key, row in zip(("A", "B", "WebRTC", "Silero"), rows):
        model = result["models"][key]
        m = model["metrics"]
        tp, fn, fp, tn = (m[k] for k in ("tp", "fn", "fp", "tn"))
        require(tp + fn == result["positive"] and tn + fp == result["negative"], key)
        require(model["threshold"] == frozen["thresholds"][key], key)
        require(2 * tp / (2 * tp + fn + fp) == m["f1"] == float(row["f1"]), key)
        require(fp / (tn + fp) == m["far"] == float(row["overall_far"]), key)
        for group in ("background", "music", "environment"):
            part = m[group]
            require(part["fp"] / part["frames"] == part["far"] == float(row[group + "_far"]), key)
        ns = model["timing"]["total_ns"]
        require(ns / (1000 * result["frames"]) == float(row["us_per_frame"]), key)
        require(m["auc"] == float(row["roc_auc"]), key)
    print("Distribution, frozen sources, receipt sequence and aggregate arithmetic verified.")
    print("No network, model inference or holdout replay.")


def check_development(run):
    """Compare regenerated development arrays and source files to the frozen experiment."""
    require(not (run / "holdout.started").exists(), "Use a development-only directory")
    import numpy as np
    frozen = load(REC / "freeze.json")
    require(digest(run / "manifest.json") == frozen["manifest"], "Regenerated split differs")
    for split in ("train", "val"):
        h = hashlib.sha256()
        with np.load(run / (split + ".npz"), allow_pickle=False) as data:
            for field in ("frames", "y", "bg", "ends", "music", "snr"):
                values = np.ascontiguousarray(data[field])
                h.update(values.view("u1"))
                if field == "frames":
                    silent = ~np.any(values, axis=1)
                elif field in ("y", "bg"):
                    group = "speech" if field == "y" else "background"
                    print(f"{split} {group}: {(silent & values).sum():,}/{values.sum():,} frames all zero")
        require(h.hexdigest() == frozen["dev_digests"][split], f"{split} arrays differ")
    for key in ("a", "b"):
        for path in (ROOT / f"vad_{key}.py", REC / f"search_{key}.json"):
            require(digest(run / "learned" / path.name) == digest(path), f"{path.name} differs")
    print("Both development arrays, both search traces and both source files match.")


def check_replay(run):
    """Strict comparison for an existing full reproduction, excluding machine-specific timing."""
    expected = load(REC / "result.json")
    actual = load(run / "result.json")
    require(digest(run / "freeze.json") == expected["freeze"] == actual["freeze"], "Wrong freeze")
    require(digest(run / "holdout.started") == actual["marker"], "Wrong run marker")
    for field in ("data_sha256", "manifest", "baseline_config", "frames", "silero_at_0.50"):
        require(actual[field] == expected[field], f"Replay mismatch in {field}")
    for key, model in expected["models"].items():
        for field in ("scores_sha256", "metrics", "threshold"):
            require(actual["models"][key][field] == model[field], f"Replay mismatch in {key} {field}")
    print("All recorded score hashes and metrics match. Timing is excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--development", type=Path, help="compare a completed development search")
    group.add_argument("--replay", type=Path, help="compare an existing full run without opening audio")
    opts = parser.parse_args()
    try:
        check_archive()
        if opts.development:
            check_development(opts.development)
        if opts.replay:
            check_replay(opts.replay)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
