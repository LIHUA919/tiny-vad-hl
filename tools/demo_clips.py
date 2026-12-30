"""Regenerate the listening room fixtures from verified validation data only."""
from pathlib import Path
import hashlib
import json
import os
import sys
import wave

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import file_sha, read_index
from corpus import bed, noise_wave, N, RATE
from scoring import silero, source_fn, tiny, web

OUT = ROOT / "demo/audio"
REC = ROOT / "record"


def write_wave(name, pcm):
    with wave.open(str(OUT / (name + ".wav")), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        f.writeframes(pcm.astype("<i2").tobytes())


def mask(values):
    return "".join("1" if x else "0" for x in values)


def fixtures(run, cache):
    freeze = json.loads((REC / "freeze.json").read_bytes())
    for name, sha in freeze["files"].items():
        if file_sha(ROOT / name) != sha:
            raise ValueError("Modified frozen input: " + name)
    manifest = REC / "manifest.json"
    if file_sha(manifest) != freeze["manifest"]:
        raise ValueError("Split mismatch")
    scenes = json.loads(manifest.read_bytes())["splits"]["val"]["streams"]
    with np.load(run / "val.npz", allow_pickle=False) as data:
        pcm, truth, bg, ends, music, snr = [data[k] for k in ("frames", "y", "bg", "ends", "music", "snr")]
    h = hashlib.sha256()
    for a in (pcm, truth, bg, ends, music, snr):
        h.update(a.view("u1"))
    if h.hexdigest() != freeze["dev_digests"]["val"]:
        raise ValueError("Validation data or labels changed")
    inputs = read_index()
    for name in ["silero_vad.onnx", *scenes[163]["bed"][:3]]:
        if file_sha(cache / name) != inputs[name]:
            raise ValueError("Cache mismatch: " + name)
    cfg = freeze["baseline_config"]
    models = {"A": tiny(source_fn((ROOT / "vad_a.py").read_bytes())),
              "B": tiny(source_fn((ROOT / "vad_b.py").read_bytes())),
              "WebRTC": web(cfg["mode"]), "Silero": silero(cache)}
    output = {}

    def evaluate(key, x, y, **fields):
        frames = [row.tobytes() for row in x]
        pred = {k: mask(np.array(make()(frames)) > freeze["thresholds"][k])
                for k, make in models.items()}
        output[key] = dict(fields, reference=mask(y), decisions=pred,
                           pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest())

    for name, idx in (("wind", 209), ("steps", 69), ("saw", 163)):
        start, end = ends[idx-1:idx+1]
        x, y = pcm[start:end], truth[start:end]
        if not x.any(axis=1).all():
            raise ValueError("Unexpected digitally silent demo frame")
        write_wave(name, x)
        evaluate(name, x, y, index=idx, snr=scenes[idx]["snr"])
    # Add the same background at stronger levels, preserving the exact 20 dB clip.
    scene = scenes[163]
    order = scene["bed"][:3]
    waves = {n: noise_wave(cache, n) for n in order}
    raw = bed(waves, order, scene["offset"], x.size).reshape(x.shape)
    raw *= 32768 * 10**(scene["level_db"]/20) / np.sqrt(np.mean(raw**2))
    gaps = bg[start:end]
    if not np.array_equal(np.rint(raw[gaps]), x[gaps]):
        raise ValueError("Background reconstruction failed")
    scale = abs(raw).max()/32000
    aux = np.rint(raw/scale).astype("<i2")
    write_wave("saw-layer", aux)
    for db in (15, 10, 5, 0, None):
        factor = float(scale*(10 if db is None else 10**((20-db)/20)-1))
        mixed = (0 if db is None else x.astype(float)) + factor*aux
        gain = float(min(1., 30000/abs(mixed).max()))
        alt = np.floor(mixed*gain+.5).astype("<i2")
        if db is not None:
            voice = (x-raw)[y]
            residual = alt[y]/gain-voice
            actual = 10*np.log10(np.sum(voice**2)/np.sum(residual**2))
            if abs(db-actual) > .01:
                raise ValueError("Remix outside 0.01 dB")
        evaluate("saw-" + ("only" if db is None else str(db)), alt, y if db is not None else y & False,
                 index=163, snr=db, gain=gain, factor=factor)
    (OUT / "scenes.json").write_text(json.dumps(output, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python tools/demo_clips.py DEVELOPMENT_RUN DOWNLOAD_CACHE")
    fixtures(Path(sys.argv[1]), Path(sys.argv[2]))
