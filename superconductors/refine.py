"""Fixed-geometry energy check with the same USPPs as for relaxation."""

import argparse
import time
from pathlib import Path

from .cells import write_input
from .electronic import relaxed
from .measure import run_program


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait
    for case in args.cases:
        f = args.root / case / "pw.out"
        while not f.exists() or "JOB DONE." not in f.read_text():
            if time.monotonic() > deadline:
                raise TimeoutError(case)
            time.sleep(5)
        a = relaxed(f)
        folder = args.root / (f"energy{args.k}-" + case)
        write_input(a, folder, args.root / "pp", grid=args.k)
        print(folder, flush=True)
        run_program(folder, args.ranks, "pw.x", "pw")


if __name__ == "__main__":
    main()
