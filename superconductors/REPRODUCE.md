# Reproduce the hydride screen

Run commands from the repository root. The archived calculations can be checked without repeating the simulations. The study has its own environment. It uses the local inverse_design package directly from the checkout.

## Offline verification

Create the environment once with a conda-compatible package manager. The YAML pins the primary packages used for this run on Linux. Quantum ESPRESSO and MPI are needed only for new electronic calculations.

```sh
conda env create -f superconductors/environment.yml
conda activate hydride-screen
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s superconductors -t . -v
python -m superconductors.verify
python -m superconductors.zero_results
python -m superconductors.check_cage
python -m superconductors.scandium_results
```

The last command replays the ambient follow-up. See the [ScYbH₁₈ and SrAuH₃ protocol](results/ambient_followup/README.md#reproduction) to regenerate the input data, compare with external sources and rerun the calculations.

The checks reconstruct energies and structures from compressed logs, repeat the finite phase optimization and basic feasible mixture enumeration, and evaluate the electronic descriptor from compact numerical arrays. They verify two zone-centre calculations and eight force projections. These consistency checks cannot establish experimental validity. Full wavefunctions, restart directories and external pseudopotentials are omitted.

## Repeat the data analysis

```sh
python -m superconductors.search
python -m superconductors.crosscheck
python -m superconductors.frontier
python -m superconductors.render
```

The adapted source data are in [literature.csv](literature.csv). The [source notes](README.md#sources-and-reuse) describe provenance. The evidence file records manual checks against the specific papers. Missing fields remain unknown. Unreviewed high-scoring pairs enter the audit with only their tabulated values.

## Repeat the simulations

Use a new scratch directory. The following commands create inputs, download the workbook and pseudopotentials, and run many CPU jobs. The Python drivers write logs and calculations there. The collection commands overwrite the corresponding results in the checkout. Run them in a separate clone if you want to preserve an untouched copy. The scientific software and MPI library must be mutually compatible. The shipped inputs and outputs are the record of the particular run. Tolerances, rounding and parallel reductions can change the relaxation path.

```sh
work="$(mktemp -d)"
python -m superconductors.fetch "$work"
python -m superconductors.survey "$work/ternary.xlsm"
python -m superconductors.search
python -m superconductors.cells "$work"
cases="CaMg32 MgMg32 CaCa32 CaNa34 NaNa34 CaCa34"
python -m superconductors.relax "$work" --cases $cases H3S LaH10
python -m superconductors.refine "$work" $cases
python -m superconductors.measure "$work" $cases
python -m superconductors.dense "$work" CaMg32 CaNa34 --ranks 5
python -m superconductors.dense "$work" LaH10 H3S --ranks 6 --pools 6
python -m superconductors.cubic "$work" --ranks 3
python -m superconductors.collect "$work"
```

The two ordered template families came from the published calcium structures. The H17 starting lattice uses the trigonal calcium prototype for all substitutions, even though the reference sodium literature value concerns another structure. Tags ending in 32 or 34 count H atoms per calculation cell. Each includes four Li atoms and the two guest sites specified in the tag. The CIF files list every atom explicitly in P1 for portability. Space groups in the results are inferred separately with spglib at 0.001 Å tolerance.

### Zero-load trial structures and competing phases

```sh
refs="LiH NaH CaH2 MgH2 H2 Li Ca Na Mg NaCaH3 LiCaH3 LiMgH3 MgH2_rutile"
python -m superconductors.ambient "$work" $refs --ranks 2 --pools 2
python -m superconductors.ambient "$work" $refs --ranks 2 --pools 2 --refine
python -m superconductors.ambient "$work" CaMg32 --stage 1
python -m superconductors.ambient "$work" CaMg32 --stage 2 --ranks 3 --pools 3
python -m superconductors.ambient "$work" CaMg32 --stage 3
python -m superconductors.ambient "$work" CaNa34 --stage 1 --pools 2
python -m superconductors.ambient "$work" CaNa34 --stage 2
python -m superconductors.ambient "$work" CaNa34 --stage 3 --ranks 5
python -m superconductors.ambient "$work" CaMg32 --stage 3 --refine
python -m superconductors.ambient "$work" CaNa34 --stage 3 --refine --ranks 6 --pools 2
python -m superconductors.zero_results "$work"
```

The first structures use the relaxed high-pressure cells expanded by 35% in each lattice direction. A fresh basis at a different volume changes the calculated stress. The magnesium calculation restarted twice to check that effect. Its third BFGS cycle met the internal convergence criterion, but a new basis changed the residual pressure again. The sodium calculation formed short H pairs. Its first trajectory was restarted from completed frame 45. The second stalled during the electronic solve following frame 19. Both preliminary trajectories were deliberately stopped. The driver now caps these two stages at the recorded snapshots. It uses the last available snapshot if another run converges earlier. For the sodium trial both energy comparisons use fixed coordinates from the second trajectory. No equilibrium claim follows from either trial.

Reference phases are fixed trial cells. The energetic test uses the same cutoff and pseudopotentials within each comparison. Electronic grids for the trials are 2³ at 72 Ry and 4³ at 96 Ry. Most references use 8³ and 10³, rutile uses 4³ and 6³, and the H₂ molecule in a 7 Å periodic box uses Γ only. All calculations are scalar relativistic and nonmagnetic. This is a static electronic energy comparison at zero applied pressure. It omits vibrational free energies, gas entropy and kinetic barriers.

### Pressure-dependent lattice check

```sh
python -m superconductors.cage "$work" 100 50
python -m superconductors.cage_results "$work"
python -m superconductors.distort "$work"
python -m superconductors.distort "$work" --odd
python -m superconductors.render
```

For LuBeH₈, the Fm-3m model starts from Wyckoff sites 4a, 4b and 32f with a guessed H coordinate 0.35. The 90 Ry norm-conserving calculation uses 4³ electronic sampling. DFPT covers all 30 Γ modes. The crystal acoustic sum rule removes the three translations. Frozen distortions with norm 0.02 Å move each H by about 0.0071 Å. Exchanging x and y reverses the distortion. Symmetry therefore relates the two signs and the stiffness estimate is −F·u / 0.02 Å for unit displacement pattern u. The odd pattern matches the first unstable optical eigenvector at the 100 GPa target. The even pattern is an orthogonal control. The higher grid uses the same coordinates. Both are screening checks. A converged dispersion requires additional electronic grids, phonon wave vectors and pressure refinements.

## Data and software

The downloader verifies a SHA-256 digest before accepting any input. It parses XML in the workbook without invoking its macros. Pseudopotentials come from [PSLibrary](https://pseudopotentials.quantum-espresso.org/) and [PseudoDojo](https://www.pseudo-dojo.org/) scalar-relativistic PBE standard v0.4. Exact filenames and checksums are in [pseudos.sha256](pseudos.sha256). The simulations use [Quantum ESPRESSO](https://www.quantum-espresso.org/), [ASE](https://ase-lib.org/) and [spglib](https://spglib.readthedocs.io/). The competing-phase solver is [HiGHS through SciPy](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html).
