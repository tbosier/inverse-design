# Inverse design

[Explore the completed experiment](benchmark/report.html) · [Inspect the scores](benchmark/summary.json) · [Try the cooling example](examples/cooling.py)

This Python package searches for physical designs, fits equations to the resulting measurements and tests frozen predictions on new cases. The two included benchmarks are fluid distribution and minimum-time tracks. The report opens offline. Its controls let you inspect all 512 held-out pipe networks, compare predicted and measured exponents, and play each track at its physical speed.

## How low can the pressure go?

[Read the hydride study](superconductors/README.md) · [See the pressure frontier](superconductors/results/pressure_frontier.csv) · [Download the interactive report](https://raw.githubusercontent.com/tbosier/inverse-design/main/superconductors/results/report.html)

The study looked for superconductivity **above 300 K at the lowest sustainable pressure**. No candidate in this screen cleared both the stability and uncertainty checks. The lowest-pressure numerical claim in the [source table](https://zenodo.org/records/14800413) is 355 K at 100 GPa for LuBeH₈. In our own calculation, refining the electronic grid reversed the sign of one hydrogen vibration’s stiffness near that pressure. Its stability is unresolved.

The new study combines a discrete design search, Quantum ESPRESSO calculations, a HiGHS comparison against competing phases, and a pressure–temperature frontier. The [study](superconductors/README.md) separates published estimates from new computations and lists exactly what remains untested. Save the HTML report and open it locally to explore the structures, pressure caps and spectra.

The [five-level ambient search](superconductors/results/gates/README.md) routes 6,040 formulas through cached data, GPU estimates and a budget of eight DFT candidates. Follow the first batch through competing-phase and vibration checks, inspect the raw calculations or generate a new queue.

## Quantum simulation on the RTX 5090

[Explore the batch search](https://raw.githubusercontent.com/tbosier/inverse-design/main/quantum/search_results/report.html) · [Inspect hydrogen vibrations](https://raw.githubusercontent.com/tbosier/inverse-design/main/quantum/results/report.html) · [Review the calculations and run them](quantum/README.md)

We scored 4,642 generated hydride formulas across 13 pressures and ran a simulated 16-qubit optimizer over the scores. It recovered the exact winner in 31 of 32 trials. All 20 raw matches at or above 300 K fell below the target after withholding their closest chemical families. A separate nuclear Schrödinger solver tested a hydrogen vibration in LuBeH₈. Its stiffness near 50 GPa still changes sign with electronic sampling. The simulator has yet to identify a credible room-temperature superconductor.

**What happened to ScYbH₁₈?** The 189 K prediction at zero pressure drew 95.5% of its weight from data at 50 GPa or higher. Two proposed crystals both cost over 0.5 eV per atom more than a mixture of simpler hydrides and hydrogen. [Inspect the follow-up calculations and the expanded ambient search](superconductors/results/ambient_followup/README.md).

## Original benchmark results from seed 20261231

| Test | Measurement |
|---|---|
| Engineering design | Median cost fell 14.27% on 512 unseen networks compared with individually sized direct pipes. The median upper bound on the gap to the best allowed design was 0.00472%. |
| Radius relationship | The fit gave k = 3.0000000045. An independent root solve on 1,012 held-out bifurcations gave 2.9999999999. The maximum normalized law residual was 3.24 × 10⁻⁸. |
| Flow | Maximum absolute imbalance was 2.17 × 10⁻¹⁹ m³/s across the experiment. |
| Changed physics | The symbolic model simplified to k(n) = 1 + n/2. Its largest error against ten independently measured exponents was 7.74 × 10⁻⁸. |
| Track | For (0,10) to (10,0), travel took 1.84328855 s. The reference takes 1.84327730 s and the straight line takes 2.01927511 s. |
| Robustness | Three initial shapes at the reference endpoint and 12 random endpoint pairs all converged. The worst travel-time gap was 0.002116%, below the 0.1% goal. |
| Curve | From time and position samples, the two sparse series simplified to x = a(θ − sin θ) and y = y₀ − a(1 − cos θ). |

The bundled run used JAX on an RTX 5090 for pipe costs. Geometry, trajectories and regression used the CPU. Search and fitting took 12.3 s on this machine. A separate NumPy run with the same seed took 11.8 s. The two runs agreed on 6,655 of 6,656 topologies and their largest relative cost difference was below 0.00173%. This workload is small enough that GPU overhead matters. These are single runs with simulated data.

## Run it

Use Python 3.11 or later. For a CPU environment, install from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m inverse_design verify benchmark
.venv/bin/python -m inverse_design run --quick
.venv/bin/python -m inverse_design run --seed 20261231 --out runs/repeat
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m examples.cooling
```

For CUDA 13, install the optional dependencies with `python -m pip install -e '.[cuda]'` in your activated environment. Use `python -m inverse_design run --backend gpu --seed 20261231` to require a GPU. The `jax` extra and `--backend jax` use the default JAX device. Exact versions for the included run are in [protocol.json](benchmark/protocol.json).

A run creates a new directory under `runs/` by default. A nonempty output directory is refused to protect prior results. The small pilot uses 784 networks and six tracks. The full run uses 6,656 networks and 15 tracks. Use `verify PATH` to recompute checks without a GPU or a new optimization. Add `--report` to regenerate the score file and report. Failed checks set a nonzero exit status.

### Blind testing

The host owns the physics and starts two clean Python interpreters. It stages only the public source files needed for each role. Linux workers use Landlock after loading dependencies and verify that even their own source files cannot be reopened. A strict run requires Linux x86-64 or arm64 with Landlock enabled. On other systems, `run --portable` explicitly disables file denial and labels the result accordingly.

* The **search worker** receives load demands, sites and numerical unit-length costs, or track endpoints and an oracle returning time and a gradient. It never receives the resistance setting or reference solution.
* The **regression worker** sees measured radius triples or timed positions. Only after the six calibration fits does it receive their resistance settings paired with the measured exponents. It gets no challenge settings. The host evaluates the learned model and writes forecasts before generating the challenge measurements.
* The **auditor** loads after the workers exit. It reconstructs costs from pressure losses and volume, checks flows and radii, bounds geometry quality, re-estimates powers from the raw data and scores the tracks against the analytical reference.

The worker boundary protects the experiment against accidental access by the supplied numerical code. The code and hypothesis libraries were written with knowledge of the benchmark topics. This tests identification inside stated model families. No unattended language model, Julia runtime or PySR installation is required. The project does not claim open-ended scientific discovery or isolation for untrusted code.

## Use another physical model

Supply equations as a Python callable from named design variables to named metrics. Objective weights convert costs or rewards to a common unit. Bounds and manufacturing increments apply directly to variables. Hard constraints apply to returned metrics. Optional observations add squared residuals weighted by inverse variance.

```python
from inverse_design import Constraint, Problem, Variable, solve


def model(x):
    area = x["width"] * x["height"]
    return {"price": 3 * area + x["height"], "capacity": area}


spec = Problem(
    variables=[Variable("width", 1, 10, step=0.5), Variable("height", 1, 8)],
    model=model,
    objectives={"price": 1},
    constraints=[Constraint("capacity", low=30, scale=30)],
)
solution = solve(spec, seed=23)
print(solution.design, solution.cost)
```

The generic solver combines full-covariance CMA-ES and an adaptive search over manufacturing increments. It retunes continuous variables with bounded L-BFGS for box constraints or SLSQP for constraints on model outputs. It returns the best feasible design evaluated and raises an error if it finds none. The search is heuristic. Scale constraints by a meaningful tolerance and verify designs against your application.

[The cooling example](examples/cooling.py) uses two synthetic coupon measurements to calibrate a heat-transfer coefficient, holds it fixed, then balances part price and fan electricity subject to temperature and fin spacing limits. It selects 27 fins at about 52.56% fan speed. A test compares this result to an exhaustive sweep of fin counts. The simplified thermal model and invented prices are for API demonstration only.

For larger problems, reuse the batch search primitives in [engine.py](inverse_design/engine.py). The network and track adapters both use this numerical layer. A new blind benchmark needs a public design representation, a host-side simulator, a worker job, a measurement protocol and an independent check. Custom callables passed directly to `solve` execute in the caller's process.

## What was searched

### Networks

Each case supplies one inlet and three fixed outlets in a one-metre square. Outlet demands are log-uniform from 2 to 30 mL/s. Each unseen case scales all three demands by 1/20 or 20, putting every demand outside the training range. Viscosity and the volume price vary independently between cases. Flow is the sum of downstream terminal loads. Conservation is imposed by construction and checked at each junction and at the inlet.

For every possible nonempty subset of loads, a batched golden-section search sizes a pipe in log radius between 10⁻⁷ and 0.3 m. The cost per metre is

```text
8 μ Q² / (π rⁿ) + λ π r².
```

Both terms scale linearly with length. One unit-cost search therefore sizes the same subset across all layouts. The search compares all eight rooted trees with zero, one or two junctions, including independent direct connections. CMA-ES explores coordinates, L-BFGS-B refines them and iteratively reweighted least squares polishes each layout separately. Branch angles follow from the positions. Short edges are adjusted to a numerical separation of 0.5 mm before scoring by actual length.

The geometry audit constructs lower bounds using vectors f with magnitude at most the optimal cost per metre w. For any edge displacement v, f · v ≤ w |v|. Summing and minimizing the resulting linear expression over the allowed junction coordinates gives a lower bound for each tree. Taking the least of the eight bounds gives a lower bound B for the case. The reported gap bound is J/B − 1. For held-out networks, the 95th percentile was 0.214% and the largest was 1.45%. This bound applies to the specified family of trees. Loops, unequal terminal pressure requirements, fittings, wall thickness, flow-regime changes and physical clearances are outside the model.

### Symbolic identification and transfer

The first fit uses bifurcations from the freely optimized networks. Split by network before exchanging child order. Let x and y be the two child radii divided by the parent radius. Search g(y) = a + b f(x) over independent choices of identity, log, reciprocal, exp, power and scaled exponential. Fit nonlinear parameters continuously. Rank candidates by validation error in the original response plus a small complexity penalty. Pool exponents only when both estimates agree. Small rational simplifications and raw coefficients are saved together. Shuffling parent radii broke the power fit.

The transfer experiment draws one random n in each unit interval from 2 to 8. It fits the change in the estimated exponent across those six settings, then forecasts all seven integers and three new stratified random settings. The integer 4 repeats the baseline physics with fresh loads. Each setting uses 256 free networks. Changed exponents describe synthetic cost functions.

**Why the shared-inlet measurements matter.** At n = 2, optimized cost per metre is proportional to flow. By the triangle inequality, direct pipes minimize cost and all 256 free designs chose them. There is no free junction from which to estimate an exponent there. The transfer regression consistently uses a separate fixed Y for the first two loads in each case, reusing their independently sized subset pipes. The auditor also checks the predicted law on all actual junctions, including three-way splits, whenever present. It reports a missing free-network estimate at n = 2. These auxiliary measurements do not inflate the network count.

### Tracks

The 100 adjustable heights use a fixed horizontal grid graded near zero starting speed. The optimization variables are square roots of drop from rest. A path can dip below its destination. Exact integration on a straight segment gives Δt = 2 Δs / (v₀ + v₁), with v = √(2 g · drop). This avoids numerical division by the initial zero speed. The optimizer receives time and derivatives and uses bounded L-BFGS.

Regression uses only elapsed time, horizontal position and drop on the first optimized path. It searches a shared rescaling of time and two terms per coordinate from nine basis functions. These include polynomials through degree four, sine, cosine, exponential and log(1 + u). The selected formula is frozen. Only scale and angular extent are fitted to the endpoints of a new track. The auditor compares the entire timed path and checks travel time independently.

## Saved evidence

| Path under `benchmark/` | Contents |
|---|---|
| `frozen/` | Fitted junction equation, change model with pre-test forecasts, and sparse path formula |
| `data/training.npz`, `data/unseen.npz` | Sites, demands, prices, viscosities, candidate radii, chosen tree and coordinates, relaxed layouts for bounding and costs |
| `data/fit-*.npz`, `data/test-*.npz` | Calibration and challenge measurements in protocol order |
| `data/*.json` | Empirical fits, shuffled control, optimized tracks and elapsed times |
| `summary.json`, `report.html` | Machine-readable scores and standalone interactive report |

The network arrays use one row per case. Column m − 1 of `radii` serves the downstream terminal subset given by bit mask m. Use `parents, masks = inverse_design.networks.trees(3)` and index by the saved `topology` to decode active edges. Node 0 is the inlet, nodes 1–3 are outlets, nodes 4–5 are possible junctions. A parent of −1 marks an unused slot.
