"""Run the selected structures and their parent comparisons."""

import argparse
from pathlib import Path

from .collect import CASES
from .electronic import BINARY, make, relaxed
from .measure import process, run_program


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--ranks", type=int, default=6)
    parser.add_argument("--cases", nargs="+", default=CASES, choices=CASES)
    args = parser.parse_args()
    for tag in args.cases:
        print(tag, flush=True)
        if tag in BINARY:
            make(args.root, tag)
            case = args.root / ("electronic-" + tag)
            process(case, args.ranks)
        else:
            case = args.root / tag
            run_program(case, args.ranks, "pw.x", "pw")
        relaxed(case / "pw.out")


if __name__ == "__main__":
    main()
