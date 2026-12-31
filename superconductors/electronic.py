"""Norm-conserving electronic measurements on DFT-relaxed cells."""

from pathlib import Path

from ase.io import read, write
from ase.spacegroup import crystal

BINARY = {"H3S": (155, 10, 10), "LaH10": (170, 8, 18)}


def binary(tag):
    # Ideal starting cells. Optimize the lattice at each reference pressure.
    if tag == "H3S":
        return crystal(
            ["S", "H"],
            [(0, 0, 0), (0.5, 0, 0)],
            spacegroup=229,
            cellpar=[3.09] * 3 + [90] * 3,
            primitive_cell=True,
        )
    if tag == "LaH10":
        return crystal(
            ["La", "H", "H"],
            [(0, 0, 0), (0.25,) * 3, (0.38,) * 3],
            spacegroup=225,
            cellpar=[5.05] * 3 + [90] * 3,
            primitive_cell=True,
        )
    raise ValueError(tag)


def relaxed(path):
    log = Path(path).read_text()
    if "JOB DONE." not in log or "bfgs converged" not in log.lower():
        raise ValueError(f"Unconverged relaxation {path}")
    return read(path, format="espresso-out")


def make(base, tag, grid=5):
    base = Path(base)
    folder = base / ("electronic-" + tag)
    folder.mkdir(exist_ok=True, parents=True)
    if tag in BINARY:
        pressure, grid, bands = BINARY[tag]
        atoms = binary(tag)
    else:
        atoms = relaxed(base / tag / "pw.out")
        pressure, bands = None, 48
    pp = {s: s + ".upf" for s in set(atoms.get_chemical_symbols())}
    settings = {
        "control": {
            "calculation": "vc-relax" if pressure else "scf",
            "prefix": "metal",
            "outdir": "./scratch",
            "pseudo_dir": "../nc",
            "tstress": True,
            "tprnfor": True,
            "disk_io": "low",
            "verbosity": "high",
        },
        "system": {
            "ecutwfc": 108,
            "ecutrho": 432,
            "occupations": "smearing",
            "smearing": "mv",
            "degauss": 0.02,
            "nbnd": bands,
        },
        "electrons": {"conv_thr": 1e-7, "mixing_beta": 0.42, "electron_maxstep": 100},
    }
    if pressure:
        settings["ions"] = {"ion_dynamics": "bfgs"}
        settings["cell"] = {
            "cell_dynamics": "bfgs",
            "press": pressure * 10.0,
            "press_conv_thr": 10.0,
        }
        settings["control"].update(forc_conv_thr=0.001, etot_conv_thr=1e-4, nstep=25)
    write(
        folder / "pw.in",
        atoms,
        format="espresso-in",
        input_data=settings,
        pseudopotentials=pp,
        kpts=(grid,) * 3,
    )
    (folder / "pp.in").write_text("""&INPUTPP
  prefix='metal', outdir='./scratch', filplot='local', plot_num=8
/
&PLOT
  nfile=1, filepp(1)='local', iflag=3, output_format=6, fileout='elf.cube'
/
""")
    (folder / "pdos.in").write_text("""&PROJWFC
  prefix='metal', outdir='./scratch', filpdos='proj', filproj='weights',
  ngauss=0, degauss=0.015, Emin=-15.0, Emax=45., DeltaE=0.01
/
""")
    print(folder, atoms.get_chemical_formula(), grid, flush=True)


if __name__ == "__main__":
    import sys

    for case in sys.argv[2:]:
        make(sys.argv[1], case)
