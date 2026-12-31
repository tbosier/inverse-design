"""Launch a clean interpreter with only the sources needed for its particular role."""

import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .wire import receive, send


@contextmanager
def worker(role, portable=False):
    modules = {
        "search": ("engine", "networks", "tracks"),
        "regression": ("regression",),
    }
    with TemporaryDirectory(prefix="design-") as work:
        package = Path(work, "public")
        package.mkdir()
        (package / "__init__.py").touch()
        for name in ("worker", "wire", *modules[role]):
            shutil.copyfile(
                Path(__file__).with_name(name + ".py"), package / (name + ".py")
            )
        init = (
            "import sys, os; sys.path.insert(0,os.getcwd()); "
            "from public.worker import run; run(sys.argv[1], sys.argv[2]=='1')"
        )
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", init, role, str(int(portable))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=work,
            env={
                "PATH": os.defpath,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "LC_ALL": "C",
            },
        )
        with process:

            def call(op, oracle=None, **kwargs):
                send(process.stdin, dict(op=op, **kwargs))
                while True:
                    packet = receive(process.stdout)
                    if "query" not in packet:
                        return packet
                    if oracle is None:
                        raise RuntimeError("No oracle available for this job")
                    answer = oracle(packet["query"])
                    if isinstance(answer, tuple):
                        result = {"cost": float(answer[0]), "gradient": answer[1]}
                    else:
                        result = {"cost": answer}
                    send(process.stdin, result)

            try:
                isolation = receive(process.stdout)["isolation"]
                yield call, isolation
                send(process.stdin, {"op": "stop"})
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                raise
        if process.returncode != 0:
            raise RuntimeError(f"{role} exited with status {process.returncode}")
