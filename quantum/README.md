# Quantum simulation and hydride search

**No generated composition cleared the 300 K screen after sensitivity checks.** The search ran on an RTX 5090. It tested which entry wins under a given scoring model and how often a simulated quantum optimizer recovers it. A separate quantum calculation examined two hydrogen vibrations in one existing crystal.

[Download the search explorer](https://raw.githubusercontent.com/tbosier/inverse-design/main/quantum/search_results/report.html) · [Download the vibration explorer](https://raw.githubusercontent.com/tbosier/inverse-design/main/quantum/results/report.html) · [Inspect the rankings](search_results/winners.csv)

Save either HTML file and open it locally. Both work offline. The search explorer ranks stored results immediately as you change the pressure and temperature limits.

## What won?

We minimized operating pressure at a predicted transition temperature of at least 300 K, breaking pressure ties in favor of higher temperature. We also maximized the temperature under six pressure caps. All high pressures in the screen refer to sustained compression. There is no pressure-release model here.

| Source | Lowest pressure clearing 300 K | Value | Interpretation |
|---|---|---|---|
| Literature table | LuBeH₈ at 100 GPa | 355 K | [Published theoretical result](https://arxiv.org/pdf/2305.08058) with unresolved stability |
| Generated compositions | LiMgH₁₈ at 250 GPa | 343.0 K | Formula regression with no structure or pairing calculation |
| Generated compositions with empirical penalty | None | Maximum score 236.5 K | Sensitivity test |
| Literature with audited physical evidence and lower sensitivity endpoint | None | Maximum eligible endpoint 296 K | Limited to the [existing evidence audit](../superconductors/results/evidence_audit.csv) |

LiMgH₁₈ depends heavily on related entries. Its closest neighbor is Li₂MgH₁₆ at 250 GPa. Removing all Li–Mg–H rows reduces the estimate to **198.8 K**. All 20 raw matches fell below 300 K when their respective closest chemical family was withheld. The reference data also mix calculation methods. For example, [a study including proton diffusion](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.109.L140505) estimates 277 K for Li₂MgH₁₆ at 260 GPa. This number applies only to that reference composition.

### How the scores were produced

- The starting table contains 953 formula–pressure pairs aggregated by median of distinct values. It is adapted from Wrona, Niegodajew and Durajski, [High-temperature ternary superhydrides](https://zenodo.org/records/14800413), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [source notes](../superconductors/README.md#sources-and-reuse).
- We used 942 integer-formula entries for regression. We combined pairs of non-hydrogen elements each represented at least 20 times. We used ABHₙ with n in {6, 8, 12, 18} and A₂BHₙ or AB₂Hₙ with n in {8, 12, 16, 17, 18, 24}. Excluding matching reduced formulas at every pressure left 4,642 proposals. This establishes absence from that training subset only.
- The GPU evaluated a single batch of 60,346 pairs across 13 pressures from 0 to 300 GPa. For each pair a Gaussian smoother weighted the training values by exp(−8d²). The feature vector consists of elemental fractions among the non-hydrogen atoms, four times the hydrogen atomic fraction and pressure divided by 125 GPa. These are modeling choices. The 47,518 retained pairs had a nearest-neighbor distance within the 90th percentile from the family holdout. This filter can still admit substantial extrapolation in pressure.
- The empirical penalty of 106.54 K is the 90th percentile of the largest overprediction in each held-out family. The score subtracts this constant from the prediction. It has no confidence or coverage guarantee. The penalty and support filter use the same held-out diagnostics. The measured prediction errors below refer to the original unpenalized model.

| Validation split | Mean absolute error | Error on 24 high-temperature entries | Detected at ≥300 K |
|---|---:|---:|---:|
| Hold out each reduced formula across pressures | 40.2 K | 126.5 K | 1/24 |
| Hold out each of 262 element combinations | 44.4 K | 155.1 K | 0/24 |

**The predictor misses most of the high-temperature tail.** Its ranking cannot establish superconductivity or exclude a viable material. The original screen used formulas alone. In a [follow-up on ScYbH₁₈](../superconductors/results/ambient_followup/README.md), both tested crystals were energetically unfavorable. Their phonons, electron–phonon coupling and transition temperatures remain unknown.

[All generated scores (gzip CSV)](search_results/generated.csv.gz) · [Raw matches](search_results/raw_hits.csv) · [Validation rows](search_results/heldout.csv) · [Tabulated pairs](search_results/tabulated.csv)

### What the quantum optimizer does

The [state-vector simulator](optimizer.py) uses real amplitudes for a uniform initial state, a sign-changing oracle, reflection about the uniform state and simulated measurement. An index denotes a single formula–pressure pair. Padding is always ineligible. The oracle marks valid entries that improve the best measured result in each trajectory. Randomized iteration counts grow to a ceiling of √N, with 12 additional rounds at that ceiling. The algorithm gets no optimum or count of marked entries. It uses a fixed schedule inspired by [Grover](https://arxiv.org/abs/quant-ph/9605043), [Boyer et al.](https://arxiv.org/abs/quant-ph/9605034) and [Dürr and Høyer](https://arxiv.org/abs/quant-ph/9607014).

A 16-qubit index register holds 65,536 amplitudes. Superposition lets an ideal phase operation act on all indices. Measurement returns one sampled index. The GPU explicitly stores and updates the amplitudes and reads previously computed scores. The simulation omits the reversible circuitry and additional qubits a device would need to compute or load those scores. It provides no quantum speedup here.

For the 300 K search, 31 of 32 simulated runs found the exact best generated pair. All 32 found the best tabulated pair. Exhaustive NumPy lookup found the generated winner in 0.44 ms, while the 32 simulated trials together took 186.5 ms. These are single timings after scoring, with array conversion, simulation and measurement included on the simulation side. The exact lookup is the reference for all [16 search experiments](search_results/search.json), including empty sets. Failure to see a match in a finite number of samples alone cannot prove infeasibility.

## Direct quantum motion in LuBeH₈

The second experiment addresses the [earlier unstable vibration](../superconductors/README.md) in cubic LuBeH₈. We used 120 converged Quantum ESPRESSO calculations, including four earlier displacements. The two displacement vectors span the lowest degenerate zone-centre pair in the archived coarse-grid calculation. The original cell stays fixed. The stiffness below is the projected energy gradient at a collective displacement of 0.02 Å divided by that displacement. Positive values indicate a restoring force.

| Target | Electronic mesh | Actual initial pressure | Original stiffness (eV/Å²) | After internal relaxation (eV/Å²) | 1D H excitation (meV) |
|---|---|---:|---:|---:|---:|
| 50 GPa | 4³ | 51.85 GPa | −2.805 | — | 19.84 |
| 50 GPa | 8³ | 50.37 GPa | −0.122 | −0.260 | 49.11 |
| 50 GPa | 12³ | 50.30 GPa | +0.207 | +0.067 | 52.56 |
| 100 GPa | 4³ | 105.87 GPa | −3.856 | — | 42.00 |
| 100 GPa | 8³ | 103.33 GPa | +0.641 | +0.577 | 78.21 |
| 100 GPa | 12³ | 103.25 GPa | +1.097 | +0.993 | 81.05 |

The stiffness remains sensitive to the electronic mesh near 50 GPa. Both finer meshes give a restoring force for the tested displacement near 100 GPa. The original fine-grid structures retain other forces as high as 0.193 eV/Å. A separate radial relaxation at fixed volume reduced each maximum below 0.0002 eV/Å. Only the small-shift checks use those adjusted coordinates. All wavefunctions and excitation energies use the original frozen coordinates. These checks leave the converged bulk phonon spectrum unknown.

### Two-coordinate model

We interpolate the PBE energies and projected forces with cubic Hermite splines. We use 90/360 Ry cutoffs, Marzari–Vanderbilt smearing of 0.02 Ry and a fixed cell at each target. The 4³ and 8³ electronic scans include two orthogonal cuts. Inversion, permutations and reflection motivate the leading angular approximation

$$V(r,θ) = [V_x(r)+V_y(r)]/2 + [V_x(r)-V_y(r)]\cos(6θ)/2.$$

Six additional 8³ calculations at 15° were held out. Their largest absolute residual was 0.26 meV at r = 0.5 Å. This tests a few points in the angular interpolation only. For r beyond the last sample at 1.15 Å the extension is linear with the final slope. The summary records probability outside the sampled circle and changes from enlarging the box and changing the spline.

Each coordinate has unit norm summed over all H Cartesian components. Only H atoms move. With hydrogen isotope mass m, and N cells constrained to identical motion, the Hamiltonian is

$$H_N=-\frac{\hbar^2}{2Nm}\nabla^2+N V.$$

The two-dimensional calculation uses N = 1. A sine basis with zero boundary values, 34 functions per coordinate and 127² interior points gives the reference eigenstates. We keep 96 levels for a thermal average and repeat it with 48. Independent checks use analytical oscillators, tridiagonal finite differences in one dimension, and two sparse finite-difference grids with Richardson extrapolation in two dimensions.

| 8³ target | Isotope | Ground energy relative to centre | First excitation | Ground RMS motion per isotope |
|---|---|---:|---:|---:|
| 50 GPa | H | 43.22 meV | 53.56 meV | 0.0982 Å |
| 50 GPa | D | 27.93 meV | 35.06 meV | 0.0859 Å |
| 100 GPa | H | 73.88 meV | 81.60 meV | 0.0797 Å |
| 100 GPa | D | 50.38 meV | 55.53 meV | 0.0683 Å |

At 50 GPa the 8³ surface dips 0.188 meV below the centre. The one-cell ground-state density still peaks at zero shift. Constraining more cells to move together moves the peak away from zero in the corresponding 1D test. This illustrates why the one-cell model cannot establish bulk stability. It excludes other modes, spatially varying distortions, intercell correlations and thermal expansion. A vibrational excitation has no direct interpretation as a superconducting gap. The 300 K plot shows a thermal population of this nuclear model.

### Wavefunction compression

We trained a positive, symmetry-adapted neural wavefunction by minimizing the Rayleigh quotient on a 47² grid with L-BFGS. It has 152 real parameters including two decay parameters. Its inputs encode the squared radius and sixfold angular dependence. The direct eigenvectors enter only during evaluation. See [variational neural wavefunctions](https://arxiv.org/abs/2011.10694) for background.

Across the four 8³ cases, the largest energy discrepancy on the 127² grid was 0.00082 meV and the minimum squared overlap exceeded 0.999996. A much simpler 64-coefficient even sine expansion also kept each error below 0.0002 meV. Counting grid samples alone would overstate the evidence for neural compression. This two-coordinate result gives no scaling guarantee for a many-body system.

[Computed levels and errors](results/summary.json) · [Scan values](data/scans.csv) · [Adjusted coordinates and forces](data/internal.csv) · [Inputs and compressed outputs](data/raw)

## Run from the checkout

Use Python 3.11 or later and a PyTorch installation compatible with your GPU driver. The recorded run used Python 3.12.14, PyTorch 2.14.1+cu130, SciPy 1.18.1 and NumPy 2.5.4. Run these commands from the repository root. If you already have a suitable environment, skip the environment setup.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[quantum]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m quantum.search --device auto --target 300 --out runs/materials
python -m quantum --device auto --out runs/quantum
python -m quantum.verify
python -m unittest discover -s tests
```

The two run commands write separate HTML reports, results and comparison data. Use `--device cuda` to require the GPU or `--device cpu` for CPU execution. For a shorter CPU search try `--trials 2`. The verifier uses the committed results in this checkout. It recomputes all formula scores on CPU, checks the simulated winners against exhaustive comparisons and checks the direct solver and saved neural states. Stochastic optimization and roundoff may affect individual reruns.

### Reconstruct the electronic scans

The simulator reads CSV files directly. To check them against the underlying electronic calculations, activate the [separate hydride environment](../superconductors/REPRODUCE.md) and run `python -m quantum.collect`. It projects the archived forces, checks the mode subspace and verifies the cells, displacements, pressures and energies. Four 0.02 Å samples come from the earlier archived force calculations. All other input files and compressed logs are under [data/raw](data/raw).

To regenerate those logs, use a separate checkout and a new scratch directory with sufficient space. The following commands reuse the archived starting cells, run MPI jobs for the new samples and replace the scan archive in that checkout. The `nc` folder must contain the original pseudopotentials from the hydride study. The fetch command retrieves these files. The independent scans and internal adjustments use the same electronic parameters. A different numerical environment may slightly change the number of relaxation steps.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work="$(mktemp -d)"
python -m superconductors.fetch "$work"
python -m quantum.scan "$work" --pools 2
python -m quantum.scan "$work" --pools 2 --axis y
python -m quantum.scan "$work" --pools 2 --axis test --meshes 8 --q .16 .36 .50
python -m quantum.scan "$work" --pools 2 --meshes 12
python -m quantum.refine "$work" --mesh 8 --pools 2
python -m quantum.refine "$work" --mesh 12 --pools 4
python -m quantum.collect --archive "$work"
python -m quantum.collect
```

The electronic calculations used [Quantum ESPRESSO](https://www.quantum-espresso.org/), with [method and citation details](https://www.quantum-espresso.org/quote). The nuclear solver, electronic archive and search serve separate purposes. Improving the pressure frontier still requires phase-specific structural, stability and electron–phonon calculations.

## Where the time goes

We reran the ranking comparison on the RTX 5090 with a warmed process and data already available on each device. Margins below refer to this implementation and workload. The timed lookup uses a precomputed scalar key that preserves the lexicographic order of this fixed grid. Each GPU call returns a result to the CPU. The simulated quantum runs include moving inputs and allocating state vectors.

| Task | Median over 15 calls | Quality |
|---|---:|---|
| NumPy filter and argmax on 60,346 scores | 0.046 ms | Exact |
| CUDA filter and argmax on the same scores | 0.110 ms | Exact |
| State-vector simulation, 32 trajectories per call | 155.48 ms | Exact winner in 479 of 480 trajectories |
| Exact CPU comparison of all 15,504 five-entry subsets of 20 raw matches | 0.70 ms | Exact |
| Ballistic simulated bifurcation on the same shortlist problem | 10.31 ms | Exact best subset in 3 of 15 batches |

The shortlist exercise tests interacting choices. Its illustrative objective adds the five estimates divided by 500 K and subtracts 0.25 per pair from the same chemical family. It gives no evidence that those hypotheses merit synthesis. The exact method reuses a matrix of feasible subsets. For the GPU heuristic we used an Ising formulation with a squared count penalty of 2, 256 trajectories per batch, a linear pump ramp and 200 time steps of 0.5 with inelastic boundaries. See [Goto et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11323291/) for the ballistic method. We kept the five largest final oscillator positions and evaluated the best proposal. Only 33% of the raw signs had the correct count before this projection. In a separate one-choice exercise none of the raw samples selected exactly one, and projection recovered the exact winner in 2 of 15 batches. These results do not characterize other parameter choices or optimized Ising hardware.

**The expensive step is producing credible scores.** The 116 new electronic calculations each took a median 27.01 seconds on four CPU MPI ranks, with multiple jobs running concurrently. Each evaluates one frozen geometry, a small part of validating one crystal. Ranking times exclude electronic calculations and model inference.

### A more useful target for the next search

Measure how many promising low-pressure phases survive independent checks per unit of compute. Use calculated structures, competing phases and dynamical stability as the first filters. Reserve high-cost pairing calculations for the survivors. Keep controls with known outcomes and evaluate candidates inside separate pressure ranges.

As a retrospective diagnostic, we ranked the 942 cross-validated rows by predicted temperature with whole element combinations withheld. Reviewing the first 48 rows recovered 9 of the 24 tabulated high-temperature entries from four chemical families. Random selection would recover 1.22 on average. All nine required at least 220 GPa in the table. In the 50–100 GPa band the only tabulated match ranked 14th of 158. The 240 entries at or below 50 GPa contained no positive examples at the target temperature. This benchmark measures retrieval of tabulated estimates. Its results cannot establish discovery rates or the absence of a viable low-pressure material.

[Timing and accuracy](search_results/speed.json) · [Recovery by budget and pressure](search_results/budget.json)

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m quantum.speed
python -m quantum.budget
```
