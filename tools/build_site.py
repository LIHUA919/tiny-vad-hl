"""Assemble a static, same-origin demo with optional Silero runtime assets."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
ORT = "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.22.0/"
SILERO = "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/"
BUNDLE = "onnxruntime-web-1.22.0.tgz"
ASSETS = {
    BUNDLE: ("https://registry.npmjs.org/onnxruntime-web/-/" + BUNDLE,
             "e293551f9d36d003e293d0f2937fee7b3dfdcef76d71d1449b55e2d4157c7aea"),
    "ORT-LICENSE.txt": (ORT + "LICENSE", "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c"),
    "ThirdPartyNotices.txt": (ORT + "ThirdPartyNotices.txt",
                              "e9e90971a8e75a9a8ac0c6412e29c1202d079998389915aa485f46c816c3b4cc"),
    "Silero-LICENSE.txt": (SILERO + "LICENSE",
                           "2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b"),
    "silero_vad.onnx": (SILERO + "src/silero_vad/data/silero_vad.onnx",
                         "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
}
ORT_FILES = {
    "ort.wasm.min.mjs": "6ef726f355b791129f7ddf3f62e7877a16b9b777abe87004b8ab306e6b9cf265",
    "ort-wasm-simd-threaded.mjs": "30dd851d9c00622940500f71ddd2ff8820c5cb65270816080175b958705385a8",
    "ort-wasm-simd-threaded.wasm": "71aef04959c5c1b6de461b6538e2058e306610034a85aad2742d0c7fd4533fe4",
}


def fetch(cache, name):
    url, expected = ASSETS[name]
    dst = cache / name
    if dst.is_file() and sha256(dst.read_bytes()).hexdigest() == expected:
        return dst
    with TemporaryDirectory(dir=cache) as tmp:
        part = Path(tmp) / name
        subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                        "--retry", "3", "--connect-timeout", "20", "--max-time", "300",
                        "-o", str(part), url], check=True)
        if sha256(part.read_bytes()).hexdigest() != expected:
            raise ValueError("Download checksum failed: " + name)
        part.replace(dst)
    return dst


def build(cache):
    cache.mkdir(parents=True, exist_ok=True)
    public = ROOT / ".site-build"
    vendor = public / "vendor"
    # Copy only the site files. Never publish the cache or local benchmark runs.
    public.mkdir(exist_ok=True)
    site_files = [
        ".nojekyll", "index.html", "style.css", "mark.svg", "app.mjs", "player.mjs",
        "models.mjs", "engine.worker.mjs", "tracks.mjs", "copy.mjs", "audio.mjs",
        "audio/scenes.json", "audio/wind.wav", "audio/steps.wav", "audio/saw.wav",
        "audio/saw-layer.wav", "vendor/webrtc.wasm", "vendor/WebRTC-LICENSE.txt",
    ]
    for name in site_files:
        target = public / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "demo" / name, target)
    shutil.copyfile(ROOT / "LICENSE", public / "LICENSE.txt")
    for name in ASSETS:
        path = fetch(cache, name)
        if name != BUNDLE:
            shutil.copyfile(path, vendor / name)
    with tarfile.open(cache / BUNDLE, "r:gz") as archive:
        for name, expected in ORT_FILES.items():
            data = archive.extractfile("package/dist/" + name).read()
            if sha256(data).hexdigest() != expected:
                raise ValueError("Runtime checksum failed: " + name)
            (vendor / name).write_bytes(data)
    print("Ready:", public)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/".cache"/"site")
    build(parser.parse_args().cache)
