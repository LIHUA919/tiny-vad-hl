"""Pre-register the corpus and render independent, causal streams on a 30 ms grid."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from random import Random
import json
import tarfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from assets import ROOT, INDEX, SONGS, STRATA, digest_key, esc_rows, file_sha, verify

SPLITS = ("train", "val", "holdout")
RATE, N = 16000, 480
SNRS = (0, 5, 10, 15, 20)
PROTOCOL = {
    "version": 1, "seed_namespace": "tiny-vad-2026-v1", "rate": RATE, "frame_samples": N,
    "signal": "mono int16 little endian. 1-3 utterances from one speaker per mixed stream; new state at each stream.",
    "reference": "MFA v1.0.0, nonempty word at frame midpoint. Include all complete frames. No collar.",
    "mix": "RMS on active 30 ms frames, single peak limiter per scene, independent random speech level. Crossfade same-category clips 100 ms.",
    "snr_db": list(SNRS), "music": "one category, reserved in full. Weight two in the held-out schedule.",
    "decision": "Tiny real-valued margin > 0. WebRTC hard label. Silero native probability > frozen threshold.",
    "align": "Silero native continuous 512-sample blocks with 64-sample context; assign the block containing each 30 ms frame midpoint, zero-pad only the last partial block.",
    "auc": "P(score_positive > score_negative) + 0.5 P(tie), micro over all frames. Binary WebRTC gives balanced accuracy.",
    "far": "FP / all negative frames, plus separate background-only FAR (no LibriSpeech audio at all), pooled and by music versus environment.",
    "selection": "Train/val only. U = .40 AUC + .40 F1 + .20 (1 - background-only FAR). Optimize validation utility, favor smaller programs within .001. Also report overall FAR and recall.",
    "baselines": "Choose WebRTC mode 0..3 and Silero threshold from .01 to .99 on validation by U. Also report Silero at .50 from the same scores.",
    "timing": "Serial wall ns around per-stream inference loop, one CPU thread, warm on non-holdout. Input PCM bytes. Exclude I/O, state initialization and metrics. Include detector conversions and Silero remapping. Sum divided by frame count.",
    "size": "Raw source bytes including imports, state, constants and threshold for A/B. Installed WebRTC native extension + Python binding and Silero ONNX weights/graph for baseline payloads. Exclude harness, runtimes and general libraries.",
    "holdout": "Once after source and configuration freeze. No inspection, threshold setting or policy selection on holdout.",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode()


def save_once(path, data):
    """Allow byte-identical resume, reject silent mutation."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace {path}")
        return
    with path.open("xb") as f:
        f.write(data)


def timed_words(cache):
    with tarfile.open(cache / "timings.tar.gz", "r|gz") as t:
        for m in t:
            if m.isfile() and m.name.endswith(".json"):
                for name, item in json.load(t.extractfile(m)).items():
                    if item["words"]:
                        yield name, item["words"]


def assign_speakers(cache):
    # Only read SPEAKERS.TXT, before any FLAC member.
    with tarfile.open(cache / "dev-clean.tar.gz", "r|gz") as t:
        lines = next(t.extractfile(m) for m in t if m.name.endswith("/SPEAKERS.TXT")).read().decode().splitlines()
    groups = defaultdict(list)
    for line in lines:
        if not line.startswith(";") and "dev-clean" in line:
            key, sex, subset, *_ = (s.strip() for s in line.split("|"))
            if subset == "dev-clean":
                groups[sex].append(key)
    speakers = {s: [] for s in SPLITS}
    if sorted(map(len, groups.values())) != [20, 20]:
        raise ValueError("Unexpected speaker inventory")
    for group in groups.values():
        # The example used for alignment schema discovery is always training.
        ordered = sorted(group, key=lambda k: (k != "1272", digest_key("speaker-" + k)))
        for s, part in zip(SPLITS, (ordered[:10], ordered[10:15], ordered[15:])):
            speakers[s].extend(part)
    return speakers


def scene_recipes(split, people, by_speaker, categories):
    rnd = Random(digest_key("scenes-" + split))
    utterances = []
    for person in sorted(people):
        ids = sorted(by_speaker[person])
        rnd.shuffle(ids)
        while ids:
            count = rnd.randint(1, 3)
            utterances.append((person, ids[:count]))
            del ids[:count]
    rnd.shuffle(utterances)
    schedule = sorted(categories) + (["music"] if "music" in categories else [])
    records = []
    for kind, assignments in (("mixed", utterances), ("background", [(None, [])] * ((len(utterances)+1)//2))):
        conditions = []
        while len(conditions) < len(assignments):
            block = [(cat, snr) for cat in schedule for snr in SNRS]
            rnd.shuffle(block)
            conditions.extend(block)
        for (speaker, ids), (cat, snr) in zip(assignments, conditions):
            clips = sorted(categories[cat])
            rnd.shuffle(clips)
            pauses = ([rnd.randint(0, 140)] + [rnd.randint(12, 140) for _ in ids[1:]] +
                      [rnd.randint(0, 140)]) if ids else [rnd.randint(160, 360)]
            records.append(dict(kind=kind, speaker=speaker, speech=ids, category=cat,
                                bed=clips, offset=rnd.randrange(65536), gaps=pauses,
                                snr=snr if ids else None, level_db=rnd.randint(-33, -21)-snr))
    rnd.shuffle(records)
    return records


def build_manifest(cache):
    speakers = assign_speakers(cache)
    assign = {}
    for group in STRATA:
        for idx, target in enumerate(sorted(group, key=lambda i: digest_key("noise-" + str(i)))):
            assign[target] = ("train", "train", "val", "holdout")[idx]
    sources = {s: defaultdict(dict) for s in SPLITS}
    for row in esc_rows(cache):
        cat = row["category"]
        sources[assign[int(row["target"])]][cat][row["filename"]] = "freesound:" + row["src_file"]
    sources["holdout"]["music"] = {n: "librosa:" + n for n in SONGS}
    by_speaker = defaultdict(list)
    for name, _ in timed_words(cache):
        by_speaker[name.split("-")[0]].append(name)
    ans = dict(protocol=PROTOCOL, inputs=file_sha(INDEX), renderer=file_sha(Path(__file__)), splits={})
    for s in SPLITS:
        ans["splits"][s] = dict(speakers=sorted(speakers[s]), categories=sources[s],
                                streams=scene_recipes(s, speakers[s], by_speaker, sources[s]))
    check_disjoint(ans)
    return ans


def check_disjoint(book):
    seen = [set() for _ in range(5)]
    for s in SPLITS:
        part = book["splits"][s]
        speakers, cats = set(part["speakers"]), part["categories"]
        files = {n for group in cats.values() for n in group}
        origins = {v for group in cats.values() for v in group.values()}
        ids = [name for scene in part["streams"] for name in scene["speech"]]
        if len(set(ids)) != len(ids) or {n.split("-")[0] for n in ids} != speakers:
            raise ValueError("Duplicate utterance or speaker mismatch")
        if len(files) != len(origins) or ("music" in cats) != (s == "holdout"):
            raise ValueError("Noise source mismatch")
        for prior, current in zip(seen, (speakers, set(cats), files, origins, set(ids))):
            if prior & current:
                raise ValueError("Overlap across partitions")
            prior.update(current)
        if {scene["category"] for scene in part["streams"]} != set(cats):
            raise ValueError("Missing category")
        for scene in part["streams"]:
            if (set(scene["bed"]) != set(cats[scene["category"]]) or
                    any(n.split("-")[0] != scene["speaker"] for n in scene["speech"]) or
                    len(scene["gaps"]) != len(scene["speech"]) + 1):
                raise ValueError("Invalid stream assignment")
    if len(seen[0]) != 40 or len(seen[1]) != 37:
        raise ValueError("Unexpected partition inventory")


def lock_split(cache, run):
    verify(cache)
    run.mkdir(parents=True, exist_ok=True)
    manifest = run / "manifest.json"
    data = encoded(build_manifest(cache))
    save_once(manifest, data)
    digest = sha256(data).hexdigest()
    save_once(run / "manifest.sha256", f"{digest}  manifest.json\n".encode())
    if not (run / "split-lock.json").exists():
        save_once(run / "split-lock.json", encoded({"utc": now(), "manifest": digest,
                                                   "sources": file_sha(INDEX), "disjoint": True}))
    checked(run)
    print("Locked speaker, category, recording and utterance splits. SHA-256", digest)


def checked(run):
    h = file_sha(run / "manifest.json")
    if (run / "manifest.sha256").read_text() != f"{h}  manifest.json\n" or json.loads(
            (run / "split-lock.json").read_bytes())["manifest"] != h:
        raise ValueError("Split digest mismatch")
    manifest = json.loads((run / "manifest.json").read_bytes())
    if (manifest["protocol"] != PROTOCOL or manifest["inputs"] != file_sha(INDEX)
            or manifest["renderer"] != file_sha(Path(__file__))):
        raise ValueError("Protocol, inputs or renderer changed")
    check_disjoint(manifest)
    return manifest


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def noise_wave(cache, filename):
    a, sr = sf.read(cache / filename, dtype="float64", always_2d=True)
    a = a.mean(axis=1)
    if sr != RATE:
        a = resample_poly(a, RATE, sr)
    a -= a.mean()
    scale = rms(a)
    if not np.isfinite(scale) or scale <= 0 or len(a) < RATE:
        raise ValueError("Invalid background recording")
    return a / scale


def bed(waves, order, offset, samples):
    n = RATE // 10
    ramp = np.linspace(0., 1., n)
    x = waves[order[0]]
    start = offset * (len(x)-n) // 65536
    x = x[start:].copy()
    i = 1
    while len(x) < samples:
        y = waves[order[i % len(order)]]
        x[-n:] = x[-n:] * (1-ramp) + y[:n] * ramp
        x = np.concatenate((x, y[n:]))
        i += 1
    return x[:samples]


def aligned_audio(raw, words):
    x, sr = sf.read(BytesIO(raw), dtype="float64")
    if sr != RATE or x.ndim != 1:
        raise ValueError("Expected 16 kHz mono")
    count = len(x) // N
    y = np.zeros(count, bool)
    # Midpoint inclusion, using integer sample indices on the 16 kHz time base.
    for w in words.values():
        if w["text"].strip():
            a, b = [max(0, (round(w[key]*RATE) - N//2 + N-1)//N) for key in ("xmin", "xmax")]
            y[a:b] = True
    x = x[:count*N].reshape(-1, N)
    if not y.any() or rms(x[y]) <= 0:
        raise ValueError("Unusable active reference")
    return x/rms(x[y]), y


def mix(scene, utterances, waves):
    ref, labels, gaps = [], [], []
    for i, n in enumerate(scene["gaps"]):
        ref.append(np.zeros((n, N)))
        labels.append(np.zeros(n, bool))
        gaps.append(np.ones(n, bool))
        if i < len(scene["speech"]):
            x, y = utterances[scene["speech"][i]]
            ref.append(x)
            labels.append(y)
            gaps.append(np.zeros(len(y), bool))
    x = np.concatenate(ref)
    y = np.concatenate(labels)
    background = np.concatenate(gaps)
    noise = bed(waves, scene["bed"], scene["offset"], x.size).reshape(-1, N)
    # Guard against a nearly silent crop without discarding the scene.
    if rms(noise) == 0:
        noise = bed(waves, scene["bed"], 0, x.size).reshape(-1, N)
    noise = noise / max(rms(noise), 1e-12)
    if y.any():
        if rms(noise[y]) < 1e-4:
            noise = np.roll(noise, int(np.argmax(y)) - int(np.argmax(np.sum(noise**2, axis=1))), axis=0)
        x *= rms(noise[y]) * 10**(scene["snr"]/20)
        actual = 20*np.log10(rms(x[y])/max(1e-15, rms(noise[y])))
        if not np.isfinite(actual) or abs(actual-scene["snr"]) > 1e-7:
            raise ValueError("Failed pre-quantization SNR check")
    signal = x + noise
    gain = min(10**(scene["level_db"]/20), .98/max(1e-9, np.max(abs(signal))))
    pcm = np.rint(signal*(32768*gain)).astype("<i2")
    return pcm, y, background


@dataclass
class Data:
    frames: np.ndarray
    y: np.ndarray
    bg: np.ndarray
    ends: np.ndarray
    music: np.ndarray
    snr: np.ndarray

    def parts(self):
        start = 0
        for end in self.ends:
            yield slice(start, int(end))
            start = int(end)

    def hash(self):
        h = sha256()
        for field in vars(self).values():
            h.update(np.ascontiguousarray(field).view("u1"))
        return h.hexdigest()


def _render(cache, part):
    required = {n for scene in part["streams"] for n in scene["speech"]}
    wordmap = {n: v for n, v in timed_words(cache) if n in required}
    utterances = {}
    with tarfile.open(cache / "dev-clean.tar.gz", "r|gz") as t:
        for f in t:
            name = f.name.rsplit("/", 1)[-1]
            if f.isfile() and name in required:
                utterances[name] = aligned_audio(t.extractfile(f).read(), wordmap[name])
    if set(utterances) != required:
        raise ValueError("Missing speech inputs")
    waves = {n: noise_wave(cache, n) for group in part["categories"].values() for n in group}
    audio, labels, gaps, music, snrs = [], [], [], [], []
    for scene in part["streams"]:
        pcm, y, bg = mix(scene, utterances, waves)
        audio.append(pcm)
        labels.append(y)
        gaps.append(bg)
        music.append(np.full(len(y), scene["category"] == "music", bool))
        snrs.append(np.full(len(y), -1 if scene["snr"] is None else scene["snr"], "i1"))
    return Data(np.concatenate(audio), np.concatenate(labels), np.concatenate(gaps),
                np.cumsum([len(y) for y in labels], dtype="<i8"), np.concatenate(music), np.concatenate(snrs))


def prepare_dev(cache, run):
    book = checked(run)
    verify(cache)
    for split in ("train", "val"):
        data = _render(cache, book["splits"][split])
        filename = run / (split+".npz")
        np.savez(filename, **vars(data))
        save_once(run / (split+".sha256"), (data.hash()+"\n").encode())
        print(f"{split}: {len(data.ends)} streams, {len(data.y):,} frames, {data.y.mean():.1%} speech, {data.bg.mean():.1%} pure background", flush=True)
        del data


def load_dev(run, split):
    if split not in ("train", "val"):
        raise PermissionError("Only development data are accessible")
    checked(run)
    with np.load(run / (split+".npz"), allow_pickle=False) as archive:
        d = Data(**dict(archive))
    if d.hash() != (run / (split+".sha256")).read_text().strip():
        raise ValueError("Development cache changed")
    return d


def open_final_once(cache, run, frozen_hash):
    book = checked(run)
    verify(cache)
    if file_sha(run / "freeze.json") != frozen_hash:
        raise ValueError("Freeze mismatch")
    with (run / "holdout.started").open("xb") as f:
        f.write(encoded({"utc": now(), "freeze": frozen_hash, "manifest": file_sha(run / "manifest.json")}))
    return _render(cache, book["splits"]["holdout"])
