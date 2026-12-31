"""Obtain the reference workbook and PBE pseudopotentials with fixed checksums."""

import sys
import tarfile
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from .survey import DIGEST, SOURCE

PSL = "https://pseudopotentials.quantum-espresso.org/upf_files/"
DOJO = "https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz"
ARCHIVE = "603d7f07d364b60b321aa5c8eb0ae809aab339c3e884e4b62f31c35370991067"


def install(path, expected, get_bytes):
    data = path.read_bytes() if path.exists() else get_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    print("verified", path)


def fetch(url):
    with urlopen(url, timeout=90) as f:
        return f.read()


def main(root):
    install(
        root / "ternary.xlsm",
        DIGEST,
        lambda: fetch(SOURCE + "/files/Database-ternary.xlsm?download=1"),
    )
    archive = root / "nc-pbe.tgz"
    install(archive, ARCHIVE, lambda: fetch(DOJO))
    with tarfile.open(archive, "r:gz") as tar:
        for line in Path(__file__).with_name("pseudos.sha256").read_text().splitlines():
            digest, filename = line.split()
            dst = root / filename
            if filename.startswith("pp/"):
                install(dst, digest, lambda name=dst.name: fetch(PSL + name))
            else:
                install(dst, digest, lambda name=dst.name: tar.extractfile(name).read())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
