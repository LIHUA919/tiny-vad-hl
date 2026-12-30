"""Command-line entry point. All paths are explicit, all worker counts bounded."""
import argparse
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[env] = "1"

from assets import ROOT, download


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / ".cache")
    p.add_argument("--run", type=Path, default=ROOT / ".run")
    p.add_argument("--search", action="store_true", help="regenerate sources during reproduction")
    p.add_argument("--check-only", action="store_true", help="stop reproduction after dev checks")
    p.add_argument("action", choices=("index", "download", "split", "develop", "learn", "adopt",
                                      "validate", "freeze", "test", "score", "verify", "archive", "reproduce"))
    a = p.parse_args()
    cache, run = a.cache.resolve(), a.run.resolve()
    if a.action in ("index", "download"):
        return download(cache, a.action == "index")
    if a.action == "split":
        from corpus import lock_split
        return lock_split(cache, run)
    if a.action == "develop":
        from corpus import prepare_dev
        return prepare_dev(cache, run)
    if a.action == "learn":
        from learn import search
        return search(cache, run)
    if a.action == "test":
        from checks import test
        return test(cache, run)
    from evaluate import adopt, validate, freeze, score, verify_result, archive, reproduce
    if a.action == "reproduce":
        return reproduce(cache, run, a.search, a.check_only)
    return {"validate": validate, "freeze": freeze, "score": score,
            "verify": verify_result, "adopt": adopt, "archive": archive}[a.action](cache, run)


if __name__ == "__main__":
    main()
