"""Fetch immutable audio inputs. No decoder, VAD or split-specific logic here."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote
import csv
import subprocess
import time

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "sources.sha256"
ESC = "https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/"
SONGS = {
    "147793__setuniman__sweet-waltz-0i-22mi.ogg": "4baff8ebf1771c33618b58aa12ac3fbac1e0462894ae74247f2fb8e649d1c63b",
    "442789__lena-orsa__happy-music-pistachio-ice-cream-ragtime.ogg": "9617c9be55c128177b13c20fbc52178ed482e3545094517efb30a7db2798991e",
    "Hungarian_Dance_number_5_-_Allegro_in_F_sharp_minor_(string_orchestra).ogg": "919b48aa4cc66a0357d2cd5728664c5ab8f15c4b3469460df4b59470d35d3e49",
    "Kevin_MacLeod_-_P_I_Tchaikovsky_Dance_of_the_Sugar_Plum_Fairy.ogg": "b5c1a3e26310e6618d3c124f458654cd235650fcb9db7d711302644566600484",
    "Kevin_MacLeod_-_Vibe_Ace.ogg": "6c23aed3dd5aa57f2b1652ecab68d15d9b82ad257f54e639eb2880ca09bc118a",
    "admiralbob77_-_Choice_-_Drum-bass.ogg": "ac644f9645e7c15174e4a4f8561e4d1448d7f6e59ff6b0556b310ebbced879bc",
    "sorohanro_-_solo-trumpet-06.ogg": "8374466fd3951d24509da6e799b132a0db0bdeda69d99c69d989a6888d3d727d",
}
BASE = {
    "dev-clean.tar.gz": (
        ["https://www.openslr.org/resources/12/dev-clean.tar.gz",
         "https://openslr.trmal.net/resources/12/dev-clean.tar.gz",
         "https://openslr.elda.org/resources/12/dev-clean.tar.gz"],
        "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3"),
    "timings.tar.gz": (
        ["https://github.com/Tom-Brenner/librispeech-vctk-phone-alignments/releases/download/v1.0.0/LibriSpeech-aligned-dev-clean.tar.gz"],
        "41d156c92c0e316b20cb9a11426e480ac05cdaf2fd34846e05bdb0423c42d792"),
    "esc50.csv": ([ESC + "meta/esc50.csv"], "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246"),
    "silero_vad.onnx": (
        ["https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx"],
        "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
    **{name: (["https://librosa.org/data/audio/" + quote(name)], digest) for name, digest in SONGS.items()},
}
# Small strata avoid putting an entire large family in only one environment split.
STRATA = ((0, 1, 2, 3), (4, 5, 6, 7), (10, 11, 16, 19), (12, 14, 15, 17),
          (18, 22, 25, 30), (32, 33, 34, 35), (36, 37, 38, 39),
          (40, 41, 42, 43), (44, 45, 46, 47))


def file_sha(path):
    with Path(path).open("rb") as f:
        return sha256_stream(f)


def sha256_stream(f):
    h = sha256()
    for block in iter(partial(f.read, 1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def digest_key(text):
    return sha256(("tiny-vad-2026-v1:" + str(text)).encode()).hexdigest()


def esc_rows(cache):
    with (cache / "esc50.csv").open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: digest_key(r["filename"]))
    seen = set()
    selected = []
    for group in STRATA:
        for target in group:
            count = 0
            for row in rows:
                if int(row["target"]) == target and row["src_file"] not in seen:
                    seen.add(row["src_file"])
                    selected.append(row)
                    count += 1
                    if count == 9:
                        break
            if count != 9:
                raise ValueError("ESC metadata or selection changed")
    return selected


def read_index():
    return {n: h for h, n in (s.split("  ", 1) for s in INDEX.read_text().splitlines())}


def retrieve(cache, job):
    name, urls, expected = job
    path = cache / name
    if path.is_file() and expected and file_sha(path) == expected:
        return
    tmp = path.with_name(name + ".part")
    for attempt in range(5):
        url = urls[attempt % len(urls)]
        cmd = ["curl", "-q", "-fLsS", "--proto", "=https", "--proto-redir", "=https",
               "--connect-timeout", "18", "--max-time", "1800", "--speed-limit", "300",
               "--speed-time", "60", "--output", str(tmp)]
        if name == "dev-clean.tar.gz" and tmp.exists():
            cmd += ["--continue-at", "-"]
        result = subprocess.run(cmd + [url], capture_output=True, text=True)
        if result.returncode == 0:
            if expected is None or file_sha(tmp) == expected:
                tmp.replace(path)
                return
            error = "SHA-256 mismatch"
            tmp.unlink()
        else:
            error = result.stderr.strip()
            if result.returncode in (33, 36):
                tmp.unlink(missing_ok=True)
        time.sleep(1 + attempt)
    raise RuntimeError(f"Could not fetch {name} ({error}). Re-run to resume.")


def verify(cache):
    entries = read_index()
    for name, expected in entries.items():
        if file_sha(cache / name) != expected:
            raise ValueError(f"Bad cache checksum for {name}")
    expected_names = set(BASE) | {r["filename"] for r in esc_rows(cache)}
    if set(entries) != expected_names or any(entries[k] != v[1] for k, v in BASE.items()):
        raise ValueError("Unexpected source list")
    return sum((cache / n).stat().st_size for n in entries)


def download(cache, bootstrap=False):
    cache.mkdir(parents=True, exist_ok=True)
    if bootstrap and INDEX.exists():
        raise FileExistsError("Refusing to replace the original checksums")
    entries = {} if bootstrap else read_index()
    retrieve(cache, ("esc50.csv", *BASE["esc50.csv"]))
    wavs = [r["filename"] for r in esc_rows(cache)]
    jobs = [(n, *v) for n, v in BASE.items() if n != "esc50.csv"]
    jobs += [(n, [ESC + "audio/" + n], None if bootstrap else entries[n]) for n in wavs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(partial(retrieve, cache), jobs), 1):
            if i % 40 == 0:
                print(f"Verified {i} / {len(jobs)} downloads", flush=True)
    if bootstrap:
        with INDEX.open("x") as f:
            for name in sorted(set(BASE) | set(wavs)):
                f.write(f"{file_sha(cache / name)}  {name}\n")
    size = verify(cache)
    print(f"All {len(jobs)+1} files verified, {size:,} bytes including ONNX.", flush=True)
