"""Command line entry point."""

import argparse
from datetime import datetime
from pathlib import Path

from .data import load_json, save_json


def main():
    parser = argparse.ArgumentParser(
        description="Inverse design and blind identification"
    )
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="Search, freeze predictions, score and render")
    run.add_argument(
        "--out",
        type=Path,
        default=Path("runs", datetime.now().strftime("%Y%m%d-%H%M%S")),
    )
    run.add_argument("--seed", type=int, default=1696)
    run.add_argument(
        "--quick", action="store_true", help="Use smaller sample sizes for a smoke test"
    )
    run.add_argument(
        "--backend",
        choices=("numpy", "jax", "gpu"),
        default="numpy",
        help="Pipe evaluator. gpu requires JAX with a visible GPU",
    )
    run.add_argument(
        "--portable",
        action="store_true",
        help="Allow isolated interpreters without Linux file denial. Not a blind run",
    )
    replay = actions.add_parser(
        "verify", help="Recompute scores from frozen predictions and raw data"
    )
    replay.add_argument("out", type=Path)
    replay.add_argument(
        "--report", action="store_true", help="Regenerate summary.json and report.html"
    )
    args = parser.parse_args()
    if args.action == "run":
        from .experiment import execute

        execute(
            args.out,
            seed=args.seed,
            quick=args.quick,
            backend=args.backend,
            portable=args.portable,
        )
    # Import the reference answers only after discovery workers have exited.
    from .audit import verify

    result = verify(args.out)
    cfg = load_json(args.out / "protocol.json")
    if args.action == "run" or args.report:
        from .report import render

        save_json(args.out / "summary.json", result)
        render(args.out)
        print((args.out / "report.html").resolve())
    print(
        f"{result['networks']:,} networks · {len(result['tracks'])} tracks · {cfg['isolation'][0]}"
    )
    print(
        f"Estimated power {result['exponent']} · Median held-out saving {result['unseen']['median_saving']:.2%}"
    )
    print(
        f"Largest relative time gap {max(t['relative_gap'] for t in result['tracks']):.6%}"
    )
    for key, passed in result["tests"].items():
        print(f"{'PASS' if passed else 'FAIL'}  {key}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
