"""Postprocess relaxations as they finish. Launch from the repository root."""

import argparse
import subprocess
import time
from pathlib import Path

from .electronic import make


def run_program(folder, ranks, program, name, pools=1):
    with (folder / f"{name}.out").open("w") as out:
        subprocess.run(
            [
                "mpiexec",
                "-n",
                str(ranks),
                program,
                *(["-nk", str(pools)] if pools > 1 else []),
                "-in",
                f"{name}.in",
            ],
            cwd=folder,
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if "JOB DONE." not in (folder / f"{name}.out").read_text():
        raise RuntimeError(f"Failed {program} in {folder}")


def process(folder, ranks, with_elf=True, pools=1):
    for program, name in [("pw.x", "pw"), ("pp.x", "pp"), ("projwfc.x", "pdos")]:
        if name == "pp" and not with_elf:
            continue
        run_program(folder, ranks, program, name, pools if name == "pw" else 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait
    todo = list(args.cases)
    while todo:
        for tag in todo.copy():
            f = args.root / tag / "pw.out"
            if not f.exists() or "JOB DONE." not in f.read_text():
                continue
            make(args.root, tag)
            process(args.root / ("electronic-" + tag), args.ranks)
            todo.remove(tag)
            print(tag, "done", flush=True)
        if todo:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Waiting on {todo}")
            time.sleep(5)


if __name__ == "__main__":
    main()
