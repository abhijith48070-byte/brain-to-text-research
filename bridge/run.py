"""Command line: python -m bridge.run --subjects 1 2 3 --classes 2

Add --synthetic for a smoke test that needs no download (the numbers are not brain data).
"""
from __future__ import annotations

import argparse
import json

from .experiment import subject_report, summarise


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bridge.run")
    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    p.add_argument("--classes", type=int, choices=[2, 4], default=2, help="2 = left vs right hand, 4 = adds feet and tongue")
    p.add_argument("--target-risk", type=float, default=0.1)
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--chain", type=int, default=3, help="concepts per action for the chained test")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--out")
    args = p.parse_args(argv)

    reports = {}
    for s in args.subjects:
        if args.synthetic:
            from .synthetic import make_synthetic
            X, y, meta = make_synthetic(args.classes, seed=s)
        else:
            from .data import load_subject
            print(f"loading person {s} (the first time this downloads the data)...", flush=True)
            X, y, meta = load_subject(s, args.classes)
        reports[s] = subject_report(X, y, meta, args.target_risk, args.delta, args.chain, seed=s)
        print(f"person {s} done", flush=True)
    print("\n" + summarise(reports, args.target_risk))
    if args.synthetic:
        print("\nSYNTHETIC DATA: this only checks that the pipeline runs. Do not report these numbers.")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(reports, f, indent=2, default=float)
        print(f"\nfull results: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
