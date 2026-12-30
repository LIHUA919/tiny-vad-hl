"""Optional rebuild of the bundled single-stream WebRTC VAD (clang and wasm-ld)."""
import hashlib
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://files.pythonhosted.org/packages/28/ba/3a8ce2cff3eee72a39ed190e5f9dac792da1526909c97a11589590b21739/webrtcvad_wheels-2.0.14.tar.gz"
SHA = "5f59c8e291c6ef102d9f39532982fbf26a52ce2de6328382e2654b0960fea397"


def linker():
    if shutil.which("wasm-ld"):
        return ["wasm-ld"]
    sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    host = next(line.split()[1] for line in subprocess.check_output(["rustc", "-vV"], text=True).splitlines()
                if line.startswith("host:"))
    return [str(sysroot / "lib/rustlib" / host / "bin/rust-lld"), "-flavor", "wasm"]


def build(tmp):
    src = tmp / "src.tgz"
    subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                    "--retry", "3", "-o", str(src), URL], check=True)
    if hashlib.sha256(src.read_bytes()).hexdigest() != SHA:
        raise ValueError("Upstream WebRTC package changed")
    with tarfile.open(src, "r:gz") as archive:
        for obj in archive:
            rel = Path(*Path(obj.name).parts[1:])
            if not obj.isfile() or ".." in rel.parts or rel.is_absolute():
                continue
            if rel == Path("LICENSE") or ("cbits" in rel.parts and rel.suffix in (".c", ".h")):
                dest = tmp / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.extractfile(obj).read())
    (tmp / "stdlib.h").write_text("#include <stddef.h>\n#define abs __builtin_abs\n")
    (tmp / "assert.h").write_text("#define assert(test) ((void)0)\n")
    (tmp / "string.h").write_text("#include <stddef.h>\nvoid *memcpy(void *,const void *,size_t);\n"
                                  "void *memset(void *,int,size_t);\n")
    audio = tmp / "cbits/webrtc/common_audio"
    sources = sorted((audio / "vad").glob("vad_*.c"))
    sources += [audio / "signal_processing" / (n + ".c") for n in
                ("division_operations", "energy", "get_scaling_square", "resample_48khz")]
    shutil.copyfile(ROOT / "tools/webrtc.c", tmp / "entry.c")
    # The upstream typedefs expose a generic 32-bit little-endian path under __pnacl__.
    subprocess.run(["clang", "--target=wasm32", "-Oz", "-mbulk-memory", "-ffreestanding",
                    "-fwrapv", "-DNDEBUG", "-D__pnacl__", "-I.", "-Icbits", "-c", "entry.c",
                    *sources], cwd=tmp, check=True)
    subprocess.run([*linker(), "--no-entry", "--export=reset", "--export=frame", "--export-memory",
                    "--strip-all", *sorted(tmp.glob("*.o")), "-o", "webrtc.wasm"], cwd=tmp, check=True)
    dest = ROOT / "demo/vendor"
    shutil.copyfile(tmp / "webrtc.wasm", dest / "webrtc.wasm")
    shutil.copyfile(tmp / "LICENSE", dest / "WebRTC-LICENSE.txt")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        build(Path(directory))
