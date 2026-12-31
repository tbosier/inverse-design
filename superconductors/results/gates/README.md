# Five levels for an ambient-pressure hydride search

**The first 8 DFT checks yielded no defensible room-temperature prediction.** The useful result was learning where the fast tests miss problems. We used 0 GPa external load throughout this batch. Internal pressure at a trial geometry is a diagnostic of imperfect relaxation.

[Phase decisions](decisions.csv) · [First DFT batch](queue.csv) · [Review](review.csv) · [Proposed next batch](next.csv) · [Unbuilt formulas](unbuilt.csv)

| Level | What gets computed | What advances |
|---|---|---|
| 1. Cached lookup | Look up each composition, retain its distinct crystal IDs and check previous calculations | 6,040 formulas yielded 439 records across 403 formulas. Of those records, 398 went to the model under the default policy. |
| 2. Crystal model | Estimate pressure, forces and the softest optical vibration at the zone center | 85 met the thresholds. These comprise 3 catalog structures and 82 generated cells. |
| 3. Electronic structure | Use density functional theory (DFT) to check for a band gap, then refine promising geometries and check magnetic sensitivity | Eight electronic checks. Two phases received relaxation, denser grid and spin checks. |
| 4. Stability | Look for lower-energy competing phases or unstable vibrations. Require complete thermodynamic, phonon and nuclear checks for promotion. | Two early checks, one on competing phases and one on vibrations. Neither phase cleared this level. |
| 5. Superconductivity | Require calculated electron–phonon coupling λ, logarithmic phonon frequency ωlog and a transition estimate with sensitivity tests for that phase and pressure | No entry. No new λ, ωlog or critical temperature calculation. |

The budget counts candidate structures. A relaxation, a reference phase or a vibration calculation can require many more electronic solutions. The electronic checks and two deeper investigations are separate jobs. The review records negative evidence even when an earlier check remains outstanding. It never promotes an incomplete case.

## How fast was it?

* A [101-run benchmark](benchmark.json) gave a **0.70 ms median** to match and route 6,040 preprocessed labels in memory. Reading the compressed proposals and prepared index took 294 ms on this run. These numbers exclude downloading, canonicalizing and indexing the databases.
* The [RTX 5090 run](timing.json) took **164.4 s** after model warm-up, including CPU work. Finding cubic cell sizes took 29.3 s, evaluating forces and stress took 3.5 s and 12,330 displaced structures for 376 vibration checks took 131.7 s. To examine errors we included every available geometry, **438 in total**, including controls and cases the first level would defer. Future runs skip those by default.
* The MgNiH₃ relaxation, denser electronic calculation and spin check took 10.97, 7.38 and 17.31 s in Quantum ESPRESSO. The zone-center phonon calculation alone took 140.52 s. The [pilot logs](mp-1017629/results.json) and [fixed-cell checks](fixed.json) include per-job wall times. Concurrency and host load varied, so these times do not establish a speedup factor.

## What happened to the eight?

| Crystal | Sampled gap in nonmagnetic DFT | Internal pressure | Decision |
|---|---:|---:|---|
| MgNiH₃ | 0 eV | +0.11 GPa | Hold for boundary vibrations |
| LiTiH₃ | 0 eV | −0.25 GPa | Hold for a lower-energy mixture |
| BeAlH₃ | 0 eV | +6.81 GPa | Relax the cell |
| Ca₂FeH₆ | 1.38 eV | +0.68 GPa | Defer for gap |
| Ca₂OsH₆ | 2.66 eV | −0.29 GPa | Defer for gap |
| Al₂MgH₈ | 3.70 eV | +0.38 GPa | Defer for gap |
| MgVH₃ | 0 eV | +3.30 GPa | Relax the cell |
| LiFeH₃ | 0 eV | −2.90 GPa | Relax the cell |

The first two rows use the refined geometry. All other rows are initial single-point checks. A zero sampled gap can indicate overlapping bands or partial filling. The three catalog entries prioritized by Level 2 all showed gaps. For Al₂MgH₈, symmetry analysis of the supplied coordinates gave P1 at 0.001 Å tolerance, whereas the energy table lists P-1. Keep that entry tentative.

**How reliable was the pressure estimate?** On the seven fixed starting cells, the mean absolute difference between model and DFT pressure was **3.96 GPa for four generated crystals** and **0.25 GPa for three catalog crystals**. The [review](review.csv) gives the individual differences. The MgNiH₃ pilot is excluded because it followed a different calculation sequence. This small, selected sample gives a reason to keep the DFT pressure check even when the fitted model pressure is close to zero.

The [earlier ScYbH₁₈ tests](../ambient_followup/README.md) provide two more checks. CHGNet gave −3.78 and −9.13 GPa on the relaxed hexagonal and cubic cells. DFT gave +0.68 and +0.74 GPa. The same model did flag the compressed SrAuH₃ input, giving +25.50 GPa versus +22.33 GPa from DFT. These discrepancies are another reason to reserve an audit slot.

### MgNiH₃ exposed a weakness in center-only tests

[Structure](mp-1017629/relaxed.cif) · [Electronic and vibration results](mp-1017629/results.json) · [Model sensitivity](sensitivity.json)

The [Materials Project entry](https://materialsproject.org/materials/mp-1017629) has a **4.99 meV/atom** energy above the hull in the [2025 energy export](https://ndownloader.figshare.com/files/52080797). This is a catalog value. We did not calculate a matching local hull for Mg–Ni–H. The five-site cubic Pm-3m cell relaxed from 3.32856 to 3.34121 Å. Our 10³ electronic grid gave **0 eV** sampled gap and **+0.110 GPa** internal pressure. The odd count of 31 electrons forces a partially occupied band in this nonmagnetic cell. A collinear spin calculation initialized on Ni returned zero absolute magnetization to printed precision, with an energy difference of +0.010 meV/atom. Larger magnetic cells remain untested.

The fast model gave an imaginary optical vibration at Γ, including on the DFT geometry at all three displacement sizes. Density-functional perturbation theory (DFPT) gave **12 positive optical frequencies at Γ**. Enforcing translational invariance with the crystal acoustic sum rule moved the raw 40.9 cm⁻¹ acoustic triplet to zero. A boundary probe tests whether neighboring cells prefer to move out of phase, which Γ alone cannot detect.

| Wavevector | First DFPT result | Targeted repeat on an 8³ electronic grid |
|---|---:|---:|
| Γ | +174.96 cm⁻¹ on 10³ | — |
| X | +106.31 cm⁻¹ on 6³ | — |
| M | 240.31i cm⁻¹ on 6³ | 171.13i cm⁻¹ |
| R | 140.91i cm⁻¹ on 6³ | 177.86i cm⁻¹ |

We repeated the unstable hydrogen motions at M and R with [Quantum ESPRESSO's selected-representation option](https://www.quantum-espresso.org/Doc/INPUT_PH.html). Only the selected modes from those two runs count. Other frequencies in the partial raw matrices are placeholders. The [replay](../../metal_results.py) checks the displacement patterns against the original one-dimensional M mode and the full three-dimensional R subspace. Both signs persisted, though the magnitudes changed appreciably. The 8³ runs replaced slower full repeats on an overloaded host. Incomplete runs were excluded.

A [published study](https://pubmed.ncbi.nlm.nih.gov/37858013/) reported stable phonons for MgXH₃ including Ni. The discrepancy calls for matching structures and computational settings, testing convergence with respect to smearing and electronic sampling, exploring symmetry-lowering distortions, and including quantum nuclear motion. Our probes cover only four wavevectors and cannot settle the full dispersion or the stability of a different phase.

### LiTiH₃ tested the exploration route

We generated this cell from the ABH₃ template. It was absent from our joined catalogs, although [other authors have studied LiTiH₃](https://www.sciencedirect.com/science/article/abs/pii/S0925838826035413). The model put it first among prototypes by the lowest optical frequency at Γ. With that geometry, DFT returned +2.86 GPa. A zero-load relaxation on a 6³ grid expanded the cubic edge from 3.55918 to 3.60829 Å. A fresh nonmagnetic calculation on an 8³ grid gave −0.252 GPa internal pressure and overlapping bands.

For the static comparison, [HiGHS](../../hull.py) balanced LiTiH₃ → LiH + TiH₂. All three energies use 8³ grids and the same electronic settings. We used fixed rocksalt LiH and fluorite TiH₂ with conventional edges 4.05 and 4.45 Å. Their residual pressures were −1.10 and −2.60 GPa. Lowering those reference energies by relaxation would further favor decomposition for this fixed candidate. The nonmagnetic crystal was **321.08 meV/atom above this mixture**.

We also initialized a spin-polarized calculation on Ti in the relaxed cell. The absolute magnetization fell to zero at the printed precision and the energy rose by only 0.0045 meV/atom. The comparison uses the lower of the two energies. One spin initialization cannot rule out other magnetic states.

The [energy comparison](trial-LiTiH3/results.json) checks a single reaction. It gives a lower bound on the static hull distance of the tested structure within these numerical approximations. A different LiTiH₃ geometry, magnetic order, nuclear motion or finite temperature could change the conclusion. These calculations do not give a lifetime.

## Reusing the gates

The [policy](../../gates.py) controls the DFT budget. All thresholds are adjustable screening choices or numerical diagnostics. None gives a physical upper bound on transition temperature.

1. The [index builder](../../gate_sources.py) reduces compositions and preserves separate structure IDs. It uses only the zero-pressure slice of [the earlier search](../../../quantum/search_results/) and [1,398 more proposals](../ambient_followup/formulas.csv). A database hull energy above 50 meV/atom or an older gap above 0.05 eV defers a record. Four controls, 13 high-energy records and 24 gap hints account for the 41 deferrals. The 5,637 unmatched formulas await a structure. Unknown hull energies and gaps stay blank.
2. Of 342 unlisted ABH₃ formulas we tried one Pm-3m ordering each. Nine bisection steps between 2.8 and 5.4 Å bracketed zero predicted pressure for all 342. A cubic volume fit leaves possible distortions unexplored. [CHGNet](https://chgnet.lbl.gov/) predicts forces and stress. For cells of at most 20 atoms with peak force ≤0.20 eV/Å and maximum absolute principal stress ≤3 GPa, we central-difference forces at ±0.02 Å. We symmetrize the mass-weighted force-constant matrix, project out three translations and require a lowest optical frequency above 25 cm⁻¹. These predicted curvatures at fixed coordinates are advisory, especially away from equilibrium. A signed negative value represents an imaginary frequency.
3. Per batch, reserve one eighth of the budget for auditing unfavorable model calls and one quarter for generated structures, rounding down. Favor records with a low-gap hint, then smaller known hull distances and smaller cells. For prototypes, rank the margin over the vibration cutoff. Fill unused catalog slots with prototypes and limit the batch to one structure per element set. Neither this ordering nor catalog absence implies high Tc or novelty. We chose the MgNiH₃ pilot for its size, low hull energy and metallic hint before finishing the model screen. The archived queue reconstructs that audit choice retrospectively.
4. The [review](../../gate_review.py) requests further checks for any positive sampled gap, residual pressure above 0.5 GPa in magnitude, peak force above 0.05 eV/Å, absolute moment above 0.05 μB per cell or spin energy shift above 0.5 meV/atom in magnitude. A restricted decomposition gap above the hull limit or a negative nontranslational DFPT mode puts the phase on hold. Even a favorable restricted mixture test and four positive phonon probes cannot establish stability.
5. To assess a future result, supply a reviewed phase record in `<id>/results.json` with the relaxation, dense and spin checks, plus `full_dispersion` true. A separate `pairing.json` maps IDs to [Evidence](../../frontier.py) records with the same ID in `phase`, formula and pressure. A complete stability review must cover metallicity, a consistent hull, phonons and nuclear effects. The final rule requires positive calculated λ and ωlog and a documented lower sensitivity endpoint **above 300 K**. This level checks supplied evidence. It does not compute pairing or prove superconductivity.

## Inputs and limitations

* The [Matbench Discovery catalog](https://github.com/janosh/matbench-discovery/blob/main/matbench_discovery/data-files.yml) supplies 2025 Materials Project energies and [2023 structures](https://ndownloader.figshare.com/files/40344436). There were 71 matching entries for 38 formulas. The [2018 Matminer snapshot](https://hackingmaterials.lbl.gov/matminer/dataset_summary.html#mp-nostruct-20181018) supplies older PBE gap hints. Identifier and composition matches across releases do not establish unchanged crystal structures. Never mix total energies between these sources and our calculations.
* We also used 22 structures from [HTSC-2025](https://github.com/xqh19970407/HTSC-2025), a hull value from [Pires et al., Table 1](https://pure.mpg.de/rest/items/item_3699443_1/component/file_3699444/content#page=5) and three [previously checked geometries](../ambient_followup/README.md). The Pires record lacks a local cell. The model was trained on Materials Project data, so this is a calibration exercise with possible overlap. Eight selected entries cannot establish a false-negative rate.
* We used [Quantum ESPRESSO](https://www.quantum-espresso.org/) 7.6 with PBE, [PseudoDojo](https://www.pseudo-dojo.org/) scalar-relativistic norm-conserving potentials, 90/360 Ry wavefunction/charge cutoffs and 0.015 Ry cold smearing. Initial fixed-cell tests used unshifted 6³ electronic grids for five sites and 4³ for larger cells. These finite-grid estimates omit possible spin order, spin–orbit effects and sampling errors. Stress can remain even with zero symmetry-constrained forces.

## Replay

From the repository root, the first two levels replay from cached measurements using the Python standard library. The second command carries the completed IDs forward. Use `--budget`, `--hull-meV`, `--gap-eV` and `--minimum-cm1` to examine another policy. The latter gap option governs the legacy hint only.

```sh
python -m superconductors.gates --benchmark --out runs/first
python -m superconductors.gates --completed runs/first/queue.csv --out runs/next
```

With the [study environment](../../environment.yml), replay the actual calculation outputs and run the tests. These commands use the included archive and require no new simulations.

```sh
python -m superconductors.gate_dft
python -m superconductors.metal_results
python -m superconductors.competition
python -m superconductors.gate_review
python -m unittest superconductors.test_gates
```

## Repeat the calculations

Use a fresh working directory. The index builder checks SHA-256 digests before processing the external files and requires several GB of memory for the decompressed structure archive. The model step uses a separate Python environment with ASE, NumPy, SciPy, PyTorch and CHGNet. We used CHGNet 0.4.2 with weights 0.3.0 on a GeForce RTX 5090. The default device is CPU. Omit `--calibrate` to apply Level 1 first. GPU rounding can change borderline scores.

```sh
work=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m superconductors.gate_sources "$work" --fetch
# Use the model environment for these two commands.
python -m superconductors.gate_model "$work" --device cuda --calibrate
python -m superconductors.gate_model "$work" --device cuda --compare superconductors/results/gates/mp-1017629/relaxed.cif
python -m superconductors.gates --root "$work" --out runs/recomputed
```

The following commands use the study environment with Quantum ESPRESSO on PATH. They select the archived first batch for comparison. Point `--path` at another directory with a queue to run a different set of fixed cells. The two deeper checks are specific to these two phases. The pseudo library is downloaded on first use and verified before extraction.

```sh
python -m superconductors.gate_dft --run "$work" --slots 2 3 4 5 6 7 8 --cells "$work/cells.json" --ranks 1
python -m superconductors.competition --run "$work" --ranks 1
for step in relax dense spin gamma X M R M8 R8
do
  python -m superconductors.metal_pilot "$work" --step "$step" --ranks 1
done
```

Each calculation leaves its inputs and outputs in the working directory. To replace the reference archive in a disposable checkout after successful runs, use the following commands. Processing verifies the calculation settings, convergence and phase geometry. Different MPI counts and libraries can change the computed values and timings.

```sh
python -m superconductors.gate_dft --archive "$work" --slots 2 3 4 5 6 7 8
python -m superconductors.competition --archive "$work"
python -m superconductors.metal_results --archive "$work"
python -m superconductors.gate_review --out superconductors/results/gates/review.csv
```
