# ---- Part 1: title, supersession note, methodology walkthrough ----
md(r'''# The brain learns building topology before it knows the building

### Analysis notebook — Dastmalchi, Goli, Lynn & Ashourvan (2026)

Code repository: <https://github.com/aashourv/VR_Dastmalchi>

This notebook is the companion to the manuscript. It is written to be **read as well as run**: it follows the paper section by section, states each claim in words and equations, and then **recomputes the number behind that claim in visible code** from the shipped data tables in `data/`. Every recomputed number is compared, at the manuscript's display precision, with the entry in `values.json` — the single-source file whose macros (`\valWingBetaMain`, …) the manuscript reads via `\input{values.tex}`. A ledger of all checks is printed at the end.

**How to use it**
- *Google Colab*: open this notebook (File ▸ Open notebook ▸ GitHub ▸ `aashourv/VR_Dastmalchi`) and *Runtime ▸ Run all*; the setup cell in Section 2 clones the repository (data and scripts, ≈ 50 MB) if it is not already on disk. The full notebook takes about 10–15 min on a Colab CPU runtime; the slowest steps are the two cluster bootstraps (motor decomposition, exponential-fit CIs).
- *Local Jupyter*: `git clone https://github.com/aashourv/VR_Dastmalchi && cd VR_Dastmalchi`, `pip install -r requirements.txt`, open the notebook from the repository root and run all.
- To understand the method without running anything, read Section 1.

**What is recomputed here and what is cached.** All statistics (mixed models, permutation *p*, Spearman/Welch/Mann–Whitney tests, exponential fits, bootstraps, graph-theoretic quantities, the η sweep, the SR-agent regressions) are computed in the cells below. Three heavy pipelines are *loaded from cache* and their generating scripts are named where they are used: the 2 000-permutation nulls (`scripts/build_perm_nulls.py`, ≈ 20 min), the RPLAN corpus grids (`scripts/rplan_pipeline.py`, `scripts/rplan_modularity.py`, ≈ 1–3 h over 80 788 plans) and the 5 000-graph random null (`scripts/build_random_null.py`). Flags in Section 2 let you rebuild them. Figure *plotting* code lives in `scripts/` (named beside each figure); the numbers printed on every figure are themselves read from `values.json`, so a figure cannot disagree with the text.

---

> **This notebook supersedes the project's original end-to-end notebook** (not distributed in this repository), which was built for an earlier (29-subject) cohort and an earlier draft of the paper. What changed, and why:
>
> 1. **Numbers.** Every value now comes from the full *n* = 35 cohort and is checked against `values.json`; the legacy notebook hard-coded 123 numbers in its audit cell and several of them were stale.
> 2. **Random-walk baseline.** Wing-stickiness is compared with the **five-step** same-wing probability of a uniform random walk (0.60, because a fire ignites every five room visits), not the one-step edge fraction 10/12 = 0.83 used before. The conclusion changes: Structured participants sit *at* chance, Unstructured participants *above* it.
> 3. **Two-sided tests throughout**; permutation *p* uses the unbiased (k+1)/(N+1) estimator (Phipson & Smyth 2010).
> 4. **Exponential time constants** carry participant-bootstrap CIs, and the Structured floor is described as an extrapolation whose difference from the Unstructured floor includes zero.
> 5. **η = 0.80** is imported from Lynn et al. (2020) and declared **non-identifiable** on these data (the AIC profile is flat; the standardised surprisal predictor is nearly invariant to η because the graph has only three distinct edge-surprisal values). The legacy notebook presented a "compatibility" fit.
> 6. **Alternative topologies.** All five connected cubic graphs on eight nodes are enumerated and compared on their *best balanced bipartition*, instead of a random labelling of sampled graphs.
> 7. **SR-agent simulation** is fit with the same cluster-robust OLS specification as the real data (simulated cohorts have no subject random intercept, so a mixed model is degenerate on them) and is read as a sign-and-shape check, not a quantitative match.
> 8. **Nested data.** Fire-level correlations are contrasted between conditions at the participant level (per-subject *r*ₛ + Welch *t*, and a mixed model), not with a pooled Fisher *z* that treats fires as independent.
> 9. **Equipment errors** are read from the explicit object-fall flag in the annotated sessions (U14–U36), with the *T* > 5 s proxy reported as a proxy.
> 10. **RPLAN** is used as a learnability reference (D_KL) *and* as a community-structure reference (Newman modularity Q), because D_KL alone does not index community structure.
> 11. **Minimum detectable effects** replace post-hoc "achieved power", which is a deterministic function of the observed *p*.
> 12. Varying *n* across analyses is by design (direct-edge fires, switch-defined fires, annotated sessions, …); every analysis below states its *n* beside the result and Section 3.4 tabulates all analysis samples.

---

## Contents

1. **Methodology walkthrough** — question, paradigm, floor plans as graphs, the successor representation, surprisal and D_KL, the boundary cost, the statistical model family, motor decomposition
2. **Setup** — locate the package, dependencies, the `check()` ledger
3. **Data** — the analysis tables, the exclusion, the per-analysis sample sizes
4. **Results 1** — an eight-room modular graph with two community bridges (Box 1, Fig. 1, Figs S1–S3)
5. **Results 2** — selective within-community accumulation (Fig. 2, Figs S4, S5a, S14, S15; individual differences, Fig. 3a,b)
6. **Results 3** — cross-community transitions (Fig. 4, Figs S5b, S6)
7. **Results 4** — the boundary cost at the doorway level (Fig. 5)
8. **Results 5** — per-room mechanism
9. **Results 6** — predictive cost, not motor habit (Fig. S7)
10. **Results 7** — graph topology constrains exploration (Fig. 6, Fig. S8)
11. **Results 8** — cognitive, not motor (Figs S9–S11, S16)
12. **Results 9** — the architectural cognitive load map (Fig. 3c,d, Fig. S12)
13. **Methods checks** — counterbalancing, room clustering (Fig. S13 apparatus), minimum detectable effects, Tables S1–S2
14. **Single source of truth** — regenerate `values.json`, rebuild all figures, run the coherence gate, (optional) compile the PDFs
15. **Ledger** — every check in one table
''')

md(r'''# 1  Methodology walkthrough

*Prose only — the science behind the analysis. Nothing here needs to be run.*

## 1.1  The question

Buildings are not unstructured. Rooms cluster into wings, zones and departments, with dense circulation inside a cluster and only a few corridors bridging clusters. This **community structure** is exactly the kind of statistical regularity people extract implicitly from abstract laboratory stimuli (sequences of symbols, button presses, tones). The paper asks:

1. Do people implicitly learn the community structure of a building they navigate — not the identity of rooms, but how rooms group into wings?
2. Can that learning be predicted from the floor plan alone, with a cognitive model whose single parameter was calibrated on an entirely different paradigm?

## 1.2  The experimental paradigm

Thirty-five adults (18 Structured, 17 Unstructured; one further session, U8, was excluded because its camera log was frozen and no fires were recorded) navigated an **eight-room virtual-reality building** in a head-mounted display. Every five room visits a **fire ignited** in the current room; the participant had to find the extinguisher and put the fire out. The dependent measure is the **time-to-extinguish** $T$ (seconds from fire onset to extinguisher use), analysed as $\log T$.

Each room contains a **couch** and a **cabinet**; the extinguisher is in exactly one of them.

- **Structured.** A wing-contingent rule: couch in every Wing A room, cabinet in every Wing B room. The building *affords* a community-aligned regularity.
- **Unstructured.** Placement randomised independently per room. Same rooms, same furniture, no rule to extract.

The conditions differ only in whether the building affords a rule, so a condition difference is attributable to the *learnability of the community structure*, not to the layout.

## 1.3  Floor plans are graphs

Rooms are nodes, doorways are edges. The adjacency graph is a two-community **3-regular** graph on 8 nodes: Wing A = R1–R4, Wing B = R5–R8, 12 edges, of which 10 are within-wing and 2 are **bridges** (R3–R6, R4–R5).

## 1.4  The successor representation

Let $A$ be the adjacency matrix and $P_{ij} = A_{ij}/\sum_k A_{ik}$ the one-step transition matrix of a uniform random walk (every row puts $1/3$ on each neighbour). The successor representation (SR) is a **memory-blurred, multi-step predictive map**,

$$\hat P(\eta) \;=\; (1-\eta)\,P\,(I-\eta P)^{-1} \;=\; (1-\eta)\sum_{t\ge 0}\eta^{t}P^{\,t+1},$$

with $\eta\in[0,1)$ the memory-blur (predictive horizon): $\eta=0$ gives $\hat P = P$; $\eta\to 1$ spreads mass over ever-longer paths.

**We do not fit $\eta$.** We import $\eta = 0.80$ unchanged from Lynn et al. (2020, *Nature Physics*), where it was estimated from reaction times to symbolic sequences drawn from graphs. Freezing $\eta$ makes the study a cross-paradigm transfer test. Section 11 shows that $\eta$ is in any case **not identifiable** from these data: the eight-room graph has only three distinct edge-surprisal values, so the standardised predictor barely changes with $\eta$ and the likelihood profile is flat.

## 1.5  Two quantities derived from the SR

**Per-edge surprisal** of a transition $i\to j$:
$$s_{ij} = -\log \hat P(j\mid i)\quad\text{(nats)}.$$

**Kullback–Leibler divergence** of the veridical one-step structure from the blurred map, averaged over rooms (the stationary distribution is uniform on a regular graph):
$$D_{\mathrm{KL}}(P\,\Vert\,\hat P) = \frac{1}{N}\sum_i\sum_j P_{ij}\log\frac{P_{ij}}{\hat P_{ij}}.$$

$D_{\mathrm{KL}}$ is a **learnability index**: low values mean the blurred prediction stays close to the true transitions. It is *not* a community-structure index — the complete graph $K_8$ has a lower $D_{\mathrm{KL}}$ than the VR graph and no communities at all. Community structure is measured separately with Newman modularity $Q$ (Section 4.4).

## 1.6  The wing-boundary cost

In a modular graph the sparse bridges carry higher SR surprisal than within-community edges, with no learning required. For the eight-room graph at $\eta=0.80$ the within-wing mean is 1.674 nats, the bridges 1.926 nats: a built-in **boundary cost of 0.25 nats**. Section 4.3 compares this with the best balanced bipartition of every other cubic graph on eight nodes, of $K_8$ and of the 8-cycle.

## 1.7  The statistical model family

Each subject contributes ~28 fires, so fires are not independent. The primary model is a **random-intercept linear mixed model (LMM-RI)**

$$\log T_{ij} = \beta_0 + \beta_1\,\mathrm{trial}_{ij} + \beta_2 X_{ij} + \beta_3\,C_i + \beta_4\,(X_{ij}\times C_i) + u_i + \varepsilon_{ij},\qquad u_i\sim\mathcal N(0,\sigma_u^2),$$

where $X$ is the focal predictor and $C_i\in\{0,1\}$ the condition (1 = Structured). The **interaction $\beta_4$** is the test statistic. Three interaction analyses are run:

| Analysis | Predictor $X$ | Frame | Question |
|---|---|---|---|
| Within-wing accumulation | `wing_trial` — the *k*-th fire in a given wing | all censored fires | Does within-wing skill accumulate faster in Structured? |
| Cross-wing retrieval cost | `is_switch` — previous fire in the other wing? | fires with a defined previous wing | Is there a categorical cost for crossing wings, in Structured only? |
| Doorway-level boundary cost | `cross` — fire reached via a bridge? (+ room fixed effects) | direct-edge fires in the four boundary rooms | Does the cost hold with room identity held constant? |

Each is refit under four specifications — **LMM-RI** (primary), **LMM-RS** (adds a by-subject random slope on $X$; Barr et al. 2013), **GEE** (exchangeable working correlation, robust SEs) and **cluster-robust OLS** — and the two primary interactions are also tested with a **subject-label permutation** null (condition labels shuffled across subjects, the LMM refit 2 000 times; $p_{\mathrm{perm}} = (k+1)/(N+1)$ with $k$ the number of $|\beta^*|\ge|\beta_{\mathrm{obs}}|$). All tests are two-sided.

*A note on optimisers.* statsmodels' default L-BFGS-B can collapse the random-effect variance to zero while reporting convergence. `fit_lmm()` below tries `powell → bfgs → lbfgs → cg → nm` and accepts the first fit that converged **and** kept a non-degenerate random-effect variance. The permutation nulls were generated with the identical function, as a permutation test requires.

## 1.8  Motor decomposition

A condition difference in $\log T$ could reflect motor efficiency rather than rule retrieval. The motor share of the interaction is the proportional drop in $\beta_4$ when a per-fire motor covariate $M$ (log search-path length from the camera trace, or the number of furniture interactions `n_obj`) is added:

$$\text{motor \%} = \frac{\beta_{\text{base}}-\beta_{\text{adjusted}}}{\beta_{\text{base}}}\times 100,$$

with a 95 % CI from a cluster bootstrap over subjects (400 resamples).
''')
