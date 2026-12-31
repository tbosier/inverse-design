# How low can the pressure go for a 300 K superconductor?

**No candidate in this screen passed the stability and uncertainty checks above 300 K.** We screened a literature table, modeled two mixed hydrides and ran a separate lattice calculation on the lowest-pressure literature lead. The minimum credible pressure is still unknown.

[Download the interactive report](https://raw.githubusercontent.com/tbosier/inverse-design/main/superconductors/results/report.html) · [Inspect the evidence](results/evidence_audit.csv) · [Reproduce the study](REPRODUCE.md)

Save the report as HTML and open it in a browser. It works offline. Choose a pressure cap, examine the evidence behind each estimate, rotate the two proposed structures, or save their coordinates as CIF files.

**Ambient follow-up.** We checked why the formula model favored ScYbH₁₈, tested two structures against simpler hydrides and examined a published SrAuH₃ prediction. The [follow-up report](results/ambient_followup/README.md) includes a separate temperature versus hull energy comparison and 1,398 additional formulas.

**[Five levels of screening at 0 GPa](results/gates/README.md)** combine both proposal sets. The first eight DFT checks show why a low catalog hull energy, a metallic band structure or a positive zone-center vibration test alone cannot establish a candidate. The [review](results/gates/review.csv) records where each phase stopped.

## Three findings

1. **The lowest-pressure claim needs a closer look.** Li et al. estimate 355 K for LuBeH₈ at 100 GPa. Our preliminary calculation found an unstable vibration near that pressure. Doubling the electronic grid turned the same movement into a restoring one. Neither result settles stability. [Original paper](https://iopscience.iop.org/article/10.1088/0256-307X/40/9/097402) · [Our force calculations](results/odd-distortions.json)
2. **LaSc₂H₂₄ has stronger support for further study.** A calculation including anharmonic nuclear motion reports thermodynamic stability from 167 GPa, with a transition estimate of 285–316 K there. A separate experiment at 195–268 GPa reported maximum zero-resistance temperatures of 262 K on cooling and 287 K on warming. The measurements remain below 300 K. [Theoretical study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11214075/) · [Experiment](https://www.nature.com/articles/s41586-026-11438-y)
3. **Both proposed mixtures look unfavourable after expansion.** The tested structures are about 0.25 and 0.52 eV per atom above alternative mixtures at zero applied pressure. Both have residual stress. The sodium structure also has appreciable residual forces. These comparisons apply to those particular geometries. They leave the lifetimes of any metastable phases unknown. [HiGHS results](results/ambient_decomposition.csv)

The 300 and 350 GPa calculations assume sustained compression. One atmosphere is about 0.0001 GPa, so those pressures are roughly 3 and 3.45 million atmospheres. A pressure quench can preserve some phases, as demonstrated for a [different superconducting material](https://pubmed.ncbi.nlm.nih.gov/41802058/). Neither modeled mixture has evidence of such retention. Even if the structure survived, its superconducting properties would need a separate measurement after release.

## Pressure frontier

The search minimizes operating pressure and maximizes the transition temperature. A point is dominated when another point has equal or lower pressure, equal or higher temperature, and a strict advantage in at least one. We retained ties. Values below are the best available **at or below** each pressure cap, with no interpolation. All temperatures are tabulated values and include theoretical estimates.

| Pressure cap | Best formula by median | Pressure in table | Median of distinct estimates | Highest single entry under cap |
|---|---|---:|---:|---:|
| 0.0001 GPa | Au₂NaH₆ | 0 GPa | 89 K | 160 K |
| 1 GPa | Au₂NaH₆ | 0 GPa | 89 K | 160 K |
| 10 GPa | AcBeH₈ | 10 GPa | 181 K | 181 K |
| 50 GPa | CeBeH₈ | 30 GPa | 198 K | 201 K |
| 100 GPa | LuBeH₈ | 100 GPa | 355 K | 355 K |
| 300 GPa | Li₂MgH₁₆ | 250 GPa | 473 K | 473 K |

The underlying [1,042 entries](literature.csv) span 555 formula labels and 953 formula–pressure pairs. Formula labels may combine different polymorphs or methods. For example, the three CeBeH₈ values at 30 GPa are 27, 198 and 201 K. The largest zero-pressure estimate is for Mg₂IrH₆, with distinct values of 65, 77 and 160 K. The 473 K estimate for Li₂MgH₁₆ also warrants caution. A [study including mobile protons](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.109.L140505) found 277 K at a nearby 260 GPa.

**Eligibility rule.** Require phase-specific evidence of metallic bands, thermodynamic and vibrational stability, nuclear effects, positive calculated electron–phonon coupling λ and logarithmic frequency ωlog, plus a documented lower sensitivity endpoint strictly above 300 K. The endpoint is a scenario test, with no statistical confidence guarantee. A missing field blocks eligibility. It does not demonstrate a physical failure. The [audit](results/evidence_audit.csv) covers all 23 aggregated points above 300 K, our two mixtures and two lower-scoring comparisons. Eleven of the 23 have only workbook data in this audit. The search covers selected hydrides and does not rule out any other material class.

| LaSc₂H₂₄ pressure | λ | ωlog | Anharmonic Eliashberg range | Status |
|---|---:|---:|---:|---|
| 150 GPa | 3.94 | 745 K | 281–311 K | Below reported thermodynamic stability threshold |
| 167 GPa | 3.73 | 794 K | 285–316 K | On the lower-endpoint frontier |
| 200 GPa | 3.21 | 965 K | 291–325 K | On the lower-endpoint frontier |
| 250 GPa | 2.89 | 1,075 K | 296–331 K | On the lower-endpoint frontier |
| 300 GPa | 2.61 | 1,165 K | 293–330 K | Dominated by 250 GPa |

These are published [Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11214075/) values for the P6/mmm structure, varying the Coulomb pseudopotential μ* from 0.10 to 0.16. Reducing pressure strengthens coupling here while lowering the characteristic phonon frequency. The simpler harmonic calculation at 290 GPa gives a more optimistic range and lacks the nuclear treatment used for the frontier. These values belong to LaSc₂H₂₄ only.

**Uncertainty test.** An Extra Trees model uses element fractions and pressure. We held out whole element combinations across stoichiometries and pressures. On 942 parseable pairs from 262 chemical systems, the five-fold mean absolute error was 43 K overall and 159 K among the 24 cases at or above 300 K. The model caught only one of those 24. The inclusive diagnostic threshold adds a 300 K tie to the 23 strictly hotter cases. [Predictions](heldout.csv) · [Scores](validation.json)

A second test reserved disjoint training, calibration and evaluation groups. For each calibration chemistry we took the largest overprediction. An empirical one-sided 90th-percentile penalty based on those values ranged from 83 to 164 K across splits. We excluded 84 held-out pairs with an unseen element or pressure beyond the training range. No retained score exceeded 300 K. The highest was 192 K. This penalizes a poorly transferable model without imposing its error on published calculations. It provides no physical upper bound. [Scores by case](results/model_stress_test.csv)

## LuBeH₈ under decreasing pressure

[Li et al., Table 1](https://arxiv.org/pdf/2305.08058) give λ = 4.2, ωlog = 900 K and an estimate of 293 K at 120 GPa. At 100 GPa the corresponding values are 7.0, 785 K and 355 K. Their fixed-composition calculation reports a dynamical stability limit near 100 GPa. This leaves competing phases and the effects of quantum nuclear motion as important checks.

We constructed the cubic Fm-3m cage, relaxed it with PBE and tested all 30 vibrational modes at Γ using density-functional perturbation theory (DFPT). After enforcing the acoustic sum rule, five of the 27 optical modes were imaginary at each target on our 4³ electronic grid. The pressure changed when the plane-wave basis was rebuilt. We report the final calculated values separately.

| Target | Final calculated pressure | Softest Γ optical mode | Frozen displacement stiffness on 4³ | Same direction on 8³ |
|---|---:|---:|---:|---:|
| 100 GPa | 105.86 GPa | 1,064i cm⁻¹ | −3.856 eV/Å² | +0.641 eV/Å² |
| 50 GPa | 51.84 GPa | 892i cm⁻¹ | −2.805 eV/Å² | −0.122 eV/Å² |

The displacement matches the first unstable 100 GPa mode. The [orthogonal control](results/distortions.json) had positive stiffness throughout. The [tested mode](results/odd-distortions.json) changed sign near 100 GPa and approached zero from below near 50 GPa. The denser check only probes one direction at fixed coordinates. Our coarse results cannot establish a genuine instability or overturn the published work. A full phonon dispersion, denser electronic sampling, stress convergence and nuclear corrections are still required. [Mode data](results/cage.json) · [100 GPa structure](results/LuBeH8-100/relaxed.cif) · [50 GPa structure](results/LuBeH8-50/relaxed.cif)

## Two ordered substitutions

The inverse design engine screened 20 metal pairs within Li₂MH₁₆ and Li₂MH₁₇ families. It selected one pair per family by maximizing the lower of two reported parent values within 50 GPa of the target, using the nearest pressure available per metal. Exhaustive enumeration verified the search result. This selection rule favours promising parents. It cannot predict the properties of a mixture. [All pairs](pair_search.csv) · [Parent rows](parents.csv)

Starting from the calcium structures, we replaced one of the two guest sites in each primitive cell. The comparison with unmixed structures probes one substitution strategy for chemical precompression. The study does not establish a reduced operating pressure.

| Property | Li₄CaNaH₃₄ | Li₄CaMgH₃₂ |
|---|---:|---:|
| High-pressure cell | [R3m, 300 GPa](results/CaNa34/relaxed.cif) | [F-43m, 350 GPa](results/CaMg32/relaxed.cif) |
| Sampled high-pressure gap | 0 eV | 0 eV |
| Bonding index on 5³ → 10³ | 294.7 → 300.5 K | 291.6 → 291.5 K |
| H share of electronic states at Fermi level, 10³ | 81.4% | 75.0% |
| Mixing enthalpy on ultrasoft 3³ → 6³ | +11.4 → +9.6 meV/atom | +1.3 → −4.6 meV/atom |
| Mixing enthalpy on norm-conserving 5³ | +9.2 meV/atom | −6.1 meV/atom |
| Expanded cell at zero applied pressure | [R3m trial](results/CaNa34/ambient.cif) | [F-43m trial](results/CaMg32/ambient.cif) |
| Excess over best trial mixture on 96 Ry check | +251 meV/atom | +521 meV/atom |
| Ambient transition temperature, λ and ωlog | Unknown | Unknown |
| Phonon spectrum of the mixture | Uncalculated | Uncalculated |

The static mixing enthalpy is the ordered-cell enthalpy minus the mean of the two same-size, same-pressure unmixed parents. At 300 GPa the [alternative cubic ordering](results/cubic.csv) of the sodium-containing mixture shifts this result by only about 1 meV per atom on the finer ultrasoft grid. The magnesium sign is sampling dependent. We did not search over all orderings, disorder, supercells or competing phases.

The temperature-like values are a **bonding index** derived from an [empirical binary-hydride relation, Eq. 1](https://arxiv.org/pdf/2506.17456). We computed 750 × φ × H atomic fraction × (H share of states at the Fermi level)⅓ − 85 K. The threshold φ measures when a connected region of the electron localization function spans all three lattice directions. This four-element extrapolation has no validated error bound. On two controls the dense calculation gave 234 K for H₃S at 155 GPa and 242 K for LaH₁₀ at 170 GPa, compared with measurements around [203 K](https://www.nature.com/articles/s41467-021-26706-w) and [250 K](https://arxiv.org/abs/1812.01561). An early incorrect LaH₁₀ coordinate convention was corrected and the failed trial excluded.

The denser electronic calculation reused the first density and localization field. Hydrogen fractions use projections onto H 1s divided by the total density of states. The summed projections account for roughly 81–83% of all states at the Fermi energy. Changing that denominator, the energy window or grid connectivity produces the sensitivity ranges in the [electronic data](results/electronic.csv). They are not confidence intervals. The full electron–phonon spectral function was never calculated for these mixtures, so neither λ, ωlog nor an Eliashberg transition follows from the index. [Definitions of electron–phonon quantities](https://www.quantum-espresso.org/Doc/ph_user_guide/node19.html)

## Zero applied pressure and the HiGHS check

We expanded the two cells and attempted variable-cell relaxation at a 0 GPa external target. Both final trial geometries retain residual stress after recalculating the electronic basis. Treat their [coordinates and energies](results/ambient.json) as tests of those structures, with no claim of ambient-pressure equilibrium or experimental recoverability.

| Expanded trial | Li₄CaNaH₃₄ | Li₄CaMgH₃₂ |
|---|---:|---:|
| External target | 0 GPa | 0 GPa |
| Internal pressure on 96 Ry check | +0.64 GPa | +1.52 GPa |
| Maximum force component on 96 Ry check | 0.251 eV/Å | 0.009 eV/Å |
| Sampled Kohn–Sham gap on 96 Ry check | 0 eV | 1.12 eV |
| H–H contacts below 0.9 Å per cell | 12 | 0 |

The sodium trajectory stalled after extensive rearrangement. Its reported structure is an unconverged snapshot. An odd electron count forces a partially occupied band in this nonmagnetic primitive-cell model. The expanded magnesium structure developed a gap on both grids, a reason to deprioritize it for conventional metallic superconductivity. Neither pressure-release simulation describes a real quench.

HiGHS minimized the sum of cell energies over nonnegative amounts of 13 trial phases subject to exact conservation of each element. We independently enumerated feasible basic mixtures and verified the linear-program duality gap. Both approaches selected the same minimum energies. The following reactions show the competing compositions.

- 2 Li₄CaNaH₃₄ → 8 LiH + 2 CaH₂ + 2 NaH + 27 H₂
- Li₄CaMgH₃₂ → 4 LiH + CaH₂ + MgH₂ + 12 H₂, using the rutile MgH₂ trial

A positive excess is a lower bound on the tested geometry’s static energy above a more complete hull under the same energy model. Allowing the candidate to change geometry can reduce its energy. The reference set uses fixed trial cells and contains an isolated-molecule approximation for H₂. This comparison omits free-energy and kinetic effects.

## Sources and reuse

The tabulated data are adapted from Izabela A. Wrona, Paweł Niegodajew and Artur P. Durajski, [High-temperature ternary superhydrides](https://zenodo.org/records/14800413), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted selected columns, retained workbook row numbers, renamed fields, filtered parent rows and aggregated duplicate values. Source strings in the workbook may contain errors. The original spreadsheets, macros and journal articles are excluded.

The calcium starting coordinates are numerical crystallographic data from [Redington and Zurek, supplementary pages S55 and S57](https://doi.org/10.1021/acs.chemmater.4c01472.s001). The sodium reference comes from [An et al.](https://arxiv.org/abs/2303.09805). The reported Fd-3m Na phase differs from the trigonal starting model tested here. The magnesium parent comparison uses a literature value 50 GPa below the design pressure. No claim of novelty, synthesis or superconductivity is made for the proposed mixtures.

[Methods, software and run commands](REPRODUCE.md) · [Original inverse-design benchmarks](../README.md)
