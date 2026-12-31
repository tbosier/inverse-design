# ScYbH₁₈ under zero applied pressure

**Both proposed structures are poor ambient-pressure leads.** The [original formula screen](../../../quantum/README.md) returned **189.2 K** for ScYbH₁₈ at a requested pressure of **0 GPa**. A new calculation finds that either structure can lower its static energy substantially by separating into simpler hydrides and hydrogen. Neither has a calculated superconducting transition temperature.

[Download the interactive comparison](https://raw.githubusercontent.com/tbosier/inverse-design/main/superconductors/results/ambient_followup/report.html) · [Inspect the static calculations](analysis.json) · [Inspect the pressure audit](pressure_audit.json)

Save the comparison as HTML and open it locally. Switch the competing phases and electronic grids, inspect the residual pressures and download the relaxed structures.

## What the calculations show

All structures targeted 0 GPa during relaxation. The energy columns show the amount by which each trial exceeds the lowest-energy balanced mixture in our comparison set, in **meV per atom**. The last two columns show the pressure from the mean stress and the largest atomic force at the finer electronic grid, with the relaxed coordinates held fixed.

| Structure and coordinates | Space group | 64 Ry | 76 Ry | Residual GPa | Force (eV/Å) |
|---|---|---:|---:|---:|---:|
| [ScYbH₁₈, hexagonal](hex.cif) | P-6m2 (187) | 554.0 | 552.2 | +0.68 | 0.079 |
| [ScYbH₁₈, cubic](cubic.cif) | Pm-3m (221) | 769.8 | 766.2 | +0.74 | 0.128 |
| [SrAuH₃, cubic](SrAuH3.cif) | Pm-3m (221) | 112.0 | 104.6 | +0.12 | 0.000 |

**The complete convex hull is unknown.** At fixed trial energy and within the same static electronic model, adding more competitors can only maintain or increase the energy above the restricted hull. A different structure of the target composition, improved relaxation or different treatment of the electrons and nuclei can change the result in either direction. A positive gap alone says nothing about a phase's lifetime.

### Scandium, ytterbium and hydrogen

The lowest-energy mixture was **ScH₂ + YbH₂ + 7 H₂** for one 20-atom formula unit. Using fluorite YbH₂ initially gave 543.6 and 757.6 meV/atom at 76 Ry. Including the lower-energy orthorhombic YbH₂ raised both gaps. The hexagonal trial has one H–H contact of 0.787 Å after relaxation, consistent with hydrogen pairing. The shortest cubic H–H distance is 1.338 Å.

The formula model gave 75.7% of its weight to **ScYbH₁₂ at 70 GPa**. In total 95.5% came from pressures of 50 GPa or higher and only 0.27% from zero pressure. Repeating the calculation without the entire Sc–Yb–H family gave 103.6 K. This measures sensitivity to the training set. It provides neither a credible temperature range nor evidence of superconductivity. The [audit code](../../ambient_audit.py) independently recovers both estimates from the 942 training labels.

### A second lead with a published structure

[Li et al.](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.110.214504) predicted ambient-pressure superconductivity in SrAuH₃. The [HTSC-2025 dataset](https://github.com/xqh19970407/HTSC-2025) pairs a cubic cell of side 3.713 Å with a prediction of 131.9 K. At those exact input dimensions, our static PBE pressures were **22.16 and 22.33 GPa** at 64 and 76 Ry. Zero-load relaxation expanded the cell to 3.970 Å, a volume increase of 22.2%. This discrepancy concerns the supplied coordinates and our electronic model. It does not establish that the published calculation required compression.

The relaxed cell was 29.3 meV/atom above fluorite SrH₂ + Au + ½ H₂ at 76 Ry. Switching to orthorhombic SrH₂ increased that gap to 42.2 meV/atom. The lowest energy came from **½ SrAu₂ + ½ SrH₂ + H₂**. The 131.9 K label cannot be transferred to the expanded cell without recalculating its phonons and pairing.

## Continued search at ambient pressure

Of the 4,642 original proposals, 246 have a training example with the same elements at 0 GPa. Only 192 also passed the original feature-distance filter. None reached 300 K. The maximum raw estimate among those 192 was 110.2 K for SiTh₂H₂₄, another untested formula. The same-element filter does not force the regression to use only data at the target pressure.

We also compared reduced compositions against 140 structures from [Han et al., HTSC-2025](https://arxiv.org/abs/2506.03837). None of the 4,642 appeared there. To cover different stoichiometries we combined ten alkali or alkaline-earth elements with 37 potential partners in ABH₃, ABH₆, A₂BH₆ and A₃BH₈. After removing the original proposals and training compositions, [1,398 additional formulas](formulas.csv) remained. The CSV includes the external entry ID for each of the 22 matches. Blank IDs indicate missing matches, with no implication for the material's properties. This was a targeted search informed by the dataset.

The highest temperatures among those matches were 131.9 K for SrAuH₃ and 107.3 K for SrZnH₃. Both are literature predictions. Only the first received new electronic calculations here.

### Independent comparison within a single published study

We re-ranked the 64 entries in [Pires et al., Table 1](https://pure.mpg.de/rest/items/item_3699443_1/component/file_3699444/content#page=5) by maximizing predicted transition temperature and minimizing energy above the hull. Four entries survive this trade-off. Each row uses the same paper for both numbers. Its phase library and calculation methods differ from ours, so we kept the [published frontier](published_frontier.json) separate.

| Ambient structure | Predicted T_c | Hull gap (meV/atom) | λ | ω_log (K) |
|---|---:|---:|---:|---:|
| Mg₂RhH₆ | 53.8 K | 50 | 0.96 | 771 |
| Mg₂IrH₆ | 59.4 K | 85 | 1.16 | 634 |
| KInH₃ | 72.9 K | 115 | 1.70 | 487 |
| PtH₄ | 112.2 K | 147 | 1.74 | 733 |

Of the 1,398 additions, only CaAuH₆ appeared in that table, at 53.7 K and 205 meV/atom above the hull.

For scale, [Wu et al.](https://arxiv.org/abs/2608.15745) reported superconductivity in Mg₂RhH₆ at 24 K under 30 GPa. The pressure and temperature differ from the ambient prediction. A useful next test for the engine is whether it can reproduce this pressure dependence.

## Calculation details

- The two ScYbH₁₈ structures are hypotheses. We expanded a [CeH₉ cage](https://arxiv.org/pdf/1805.02060#page=7) and ordered Sc and Yb on different layers for the hexagonal trial. The cubic trial puts them at the corner and body center. The symmetry-preserving relaxations can miss distortions and lower-energy structures. The CIFs list all sites explicitly. Space groups come from spglib with a tolerance of 0.001 Å.
- We used nonmagnetic Quantum ESPRESSO 7.6, PBE, scalar-relativistic PSLibrary ultrasoft pseudopotentials and 0.012 Ry Marzari–Vanderbilt smearing in solids. Yb has a frozen 4f¹⁴ shell. Spin–orbit coupling, alternative Yb valences, vibrational zero-point energies, anharmonic effects and finite-temperature free energies were omitted. The H₂ reference uses a 0.744 Å bond in a 7 Å box at Γ with fixed occupations. A gas at finite temperature would need its own chemical potential.
- Variable-cell BFGS used 54/432 Ry for the wavefunctions and density. The two fixed-geometry checks used 64/512 and 76/608 Ry. The cutoff and sampling changed together, so their difference gives only a numerical sensitivity check. The final cells retain stress and some forces. The two ScYbH₁₈ cells have an odd electron count in the spin-degenerate model. A zero sampled electronic gap is expected there. No full phonon dispersion, electron–phonon coupling or superconducting transition calculation was performed here.
- The Sc–Yb–H comparison includes hcp Sc, fcc Yb, ScH₂, a cubic ScH₃ trial, two YbH₂ structures and H₂. The Sr–Au–H comparison includes fcc Au, two SrH₂ structures, B2 SrAu, a KHg₂-type SrAu₂ structure and H₂. We used [SrH₂ sites](https://aflowlib.org/p/4GNV/), [YbD₂ sites](https://backend.orbit.dtu.dk/ws/portalfiles/portal/12843155/ris_r_503.pdf#page=50) with [YbH₂ cell dimensions](https://www.sciencedirect.com/science/article/abs/pii/S0360319916325344), and the [reported SrAu₂ structure type](https://www.sciencedirect.com/science/article/pii/0925838895020772) with [KHg₂ starting sites](https://aflow.org/p/A2B_oI12_74_h_e-001/).
- The [HiGHS solver](../../hull.py) minimizes total energy over nonnegative amounts of the comparison cells at fixed atom counts. Independent vertex enumeration and direct reaction sums check the answer. The weights in the JSON give numbers of cells. Orthorhombic dihydride cells contain four formula units and the SrAu₂ cell contains two.

| Electronic sampling | Relaxation | 64 Ry | 76 Ry |
|---|---|---|---|
| Hexagonal ScYbH₁₈ | 3×3×2 | 4×4×3 | 6×6×4 |
| Cubic ScYbH₁₈ and SrAu₂ | 3³ | 4³ | 6³ |
| Orthorhombic dihydrides | 3×5×3 | 4×7×4 | 6×10×6 |
| Other solids | 6³ | 8³ | 12³ |

## Reproduction

Use the [study environment](../../REPRODUCE.md) and run from the repository root. The first command checks the logs, coordinates, pressure targets and mixture energies offline. The remaining commands verify the two external comparisons using checksum-pinned downloads. The published frontier also needs Poppler's `pdftotext`.

```sh
python -m superconductors.scandium_results
work="$(mktemp -d)"
python -m superconductors.ambient_audit "$work/HTSC-2025.json" --fetch
python -m superconductors.ambient_frontier "$work/pires.pdf" --fetch
```

To repeat the 46 electronic calculations in a fresh directory, use the commands below. Collection overwrites this directory's archived outputs. Quantum ESPRESSO writes restart files in the work directory. Different MPI layouts and hardware can change the optimization path.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work="$(mktemp -d)"
python -m superconductors.scandium "$work" --fetch --workers 3 --ranks 4
python -m superconductors.scandium_results --archive "$work" --render
```

The input and compressed output of each calculation appear in `sy-<phase>-<stage>`. Stage 0 is the relaxation. Stages 1 and 2 are fixed-cell calculations. The two fixed references, H₂ and the original SrAuH₃ input cell, skip stage 0. The [runner](../../scandium.py) records the pseudopotential checksums. The [analysis](../../scandium_results.py) checks each energy comparison at a common cutoff.
