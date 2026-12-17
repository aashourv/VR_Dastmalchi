# VR_Dastmalchi — analysis code and data for
## "The brain learns building topology before it knows the building"
### Dastmalchi, Goli, Lynn & Ashourvan (2026)

This repository contains the complete analysis pipeline behind the manuscript: the analysis-ready
data tables, every script that produces a reported number or a figure, the cached heavy computations
(permutation nulls, RPLAN corpus grids, random-graph null), the generated figures, and a notebook that
walks through the paper section by section and recomputes each number in visible code. The
manuscript, supplement and cover letter (LaTeX) are **not** part of this repository; the file
`values.tex` / `values.json` produced here is what those documents read.

Every number reported in the paper is produced by `scripts/build_manuscript_values.py` and written
to `values.json` (465 named values) and `values.tex` (one `\val<Name>` macro each). The figures read
their printed numbers from the same file through `scripts/fig_values.py`, and a coherence gate
(`scripts/preflight.py`) checks that values, figures and the figure registry agree.

## Quick start (≈ 8 min on a laptop)

```bash
git clone https://github.com/aashourv/VR_Dastmalchi
cd VR_Dastmalchi
pip install -r requirements.txt
python run_all.py --skip-tables --skip-nulls --skip-rplan
```

`run_all.py` regenerates `values.json` / `values.tex` from the tables in `data/`, rebuilds all
23 figures into `figures/`, and runs the coherence gate (it must end with `RESULT: PASS`). The three
skipped stages rebuild inputs that ship with the repository (see *What is not included* and
`REPRODUCIBILITY.md`). The same three steps can be run individually:

```bash
python scripts/build_manuscript_values.py   # every reported number -> values.json, values.tex, data/derived/*.json
python make_all_figures.py                  # every figure -> figures/ (+ figures/.build_manifest.json)
python scripts/preflight.py                 # coherence gate
```

Two runs of the generator produce identical value arrays (only the `generated` timestamp differs).

## Notebook

`Dastmalchi_NHB_2026_reproduce.ipynb` is the readable companion to the paper. It follows the
manuscript section by section (methodology walkthrough with the successor-representation equations,
then the Results in order, then the Methods checks) and in each section recomputes the reported
numbers from `data/` in visible, commented code — the mixed models under all four specifications,
the permutation *p* from the cached nulls, the Spearman / Welch / Mann–Whitney tests, the exponential
fits and their participant bootstraps, the cubic-graph enumeration, the η profile, the motor
decomposition and the SR-agent regressions — and compares each with `values.json` at display
precision. Each figure is rebuilt and displayed where the text first cites it. A ledger of all checks
is printed at the end and the notebook asserts that none disagree.

- **Google Colab:** File ▸ Open notebook ▸ GitHub ▸ `aashourv/VR_Dastmalchi`, then Runtime ▸ Run all.
  The setup cell clones this repository into the runtime. About 10–15 min on a CPU runtime.
- **Local Jupyter:** open the notebook from the repository root and run all.

The notebook is generated from the cell sources in `dev/notebook_src/` (`python dev/notebook_src/build.py
Dastmalchi_NHB_2026_reproduce.ipynb`); edit those, not the `.ipynb`.

## Repository layout

```
VR_Dastmalchi/
├── README.md, REPRODUCIBILITY.md, CITATION.cff, requirements.txt
├── run_all.py                          full pipeline: raw data -> tables -> nulls -> RPLAN -> values -> figures -> gate
├── run_colab.sh                        headless three-step run (generator -> figures -> gate)
├── make_all_figures.py                 figure registry: one entry per figure, writes figures/.build_manifest.json
├── build_data_artifacts.py             rebuilds the data/ tables and caches from raw inputs (stages 1-4 in one place)
├── values.json / values.tex            single source of every reported number (pipeline output, committed for reference)
├── Dastmalchi_NHB_2026_reproduce.ipynb analysis notebook (see above)
├── scripts/                            generator, figure builders, gate, parsers (see table below)
├── data/                               analysis-ready tables, cached nulls, RPLAN caches, data/derived/*.json (data/README.md)
├── figures/                            NHB_Box1, NHB_Fig1-6, NHB_FigS1-S16 (PDF + PNG) and the raster assets they embed
└── dev/notebook_src/                   cell sources of the notebook
```

File names keep the `NHB_` prefix from the project's original working title.

### `scripts/`

| Script | Role |
|---|---|
| `build_manuscript_values.py` | the generator: every reported number -> `values.json`, `values.tex`, `data/derived/*.json` |
| `make_figures_n35.py`, `make_fig6_n35.py`, `build_figures_corrected.py`, `build_box1_figure_v2.py`, `build_fig_s1_rplan.py`, `build_fig_s2_rplan_eta.py`, `build_fig_s13_apparatus.py` | figure builders (mapped to figures in `make_all_figures.py`) |
| `fig_values.py`, `nhb_style.py` | shared value loader and figure style used by every builder |
| `vr_parser.py`, `derive_tables.py` | raw VR session logs -> the primary tables in `data/` (needs the raw logs; see below) |
| `build_random_null.py`, `build_perm_nulls.py` | random 3-regular-graph null; subject-label permutation nulls for the two main mixed models |
| `rplan_pipeline.py`, `rplan_modularity.py` | RPLAN corpus -> D_KL grid and two-community modularity caches (needs the RPLAN corpus; see below) |
| `simulate_sr_agent.py` | SR-agent forward simulation behind Fig S12 (`--check` confirms `data/sim_*.csv` reproduce from the seed) |
| `validate_room_clusters.py` | room-to-graph mapping validation (camera-trace clustering) |
| `preflight.py`, `verify_figure_values.py`, `pdf_text.py` | coherence gate and its helpers |

## Key results (n = 35: 18 Structured, 17 Unstructured)

The `values.json` entry names are given in brackets.

- **Within-community accumulation** (mixed model, random intercept): β = −0.024, 95% CI
  [−0.034, −0.014], p = 5.4×10⁻⁶ [`WingBetaMain`, `WingPMain`]; subject-label permutation p = 0.002
  [`WingPperm`]; random-slope model p = 0.0009 [`WingPRS`].
- **Switch × condition**: β = 0.196, p = 0.005 [`SwitchBetaMain`, `SwitchPMain`]; permutation
  p = 0.026 [`SwitchPperm`]; random-slope p = 0.017 [`SwitchPRS`].
- **Doorway cross-wing × condition** (boundary rooms, room fixed effect): β = 0.273, p = 0.006
  [`BdyBeta`, `BdyP`]; random-slope p = 0.034 [`BdyPRS`].
- **Graph theory.** Exactly five connected 3-regular graphs exist on eight nodes; the VR graph is the
  minimum-D_KL member (0.618 nats) [`DklVR`]. Per-edge SR surprisal 1.674 nats within-wing vs
  1.926 nats on the bridges, Δ = 0.25 nats [`SurpWithin`, `SurpCross`, `SurpBoundaryCost`].
  Wing-partition modularity Q = 0.33, above 99.9% of RPLAN residential plans [`RplanQVR`, `RplanQPct`].
- **Random-walk baseline.** With one fire per five room visits the same-wing chance level is 0.60
  [`SameWingRW`]; Structured participants sit at it (0.59), Unstructured above it (0.72)
  [`SameWingStruc`, `SameWingUnstruc`].
- **Limits.** η is not identifiable on this graph (flat likelihood profile, AIC range 0.4 units)
  [`EtaAICRange`]; η = 0.80 is imported from Lynn et al. (2020).

## Methodology notes

- **Mixed-model solver.** statsmodels' L-BFGS-B can return a degenerate (random-effect variance = 0)
  fit while reporting convergence. `fit_lmm` tries `powell, bfgs, lbfgs, cg, nm` and accepts only a
  converged fit with positive random-effect variance. p-values are Wald z-tests; all tests two-sided.
- **Permutation p-values** use (k+1)/(N+1) (Phipson & Smyth 2010) over 2,000 subject-label shuffles
  under the same model specification as the parametric test.
- **Tie-snapping.** Edge surprisals equal by graph symmetry are snapped to one value (10⁻⁹) before
  any rank statistic, so Spearman correlations are BLAS-independent.
- **η analyses** use the direct-edge transitions (previous room → fire room) and maximum likelihood;
  the η profile statistics are defined on a fixed grid so they are platform-stable.
- **Simulated cohorts** are fit with cluster-robust OLS (they carry no subject random intercept).

## What is not included, and why

- **Raw VR session logs** (per-participant `.xls`/`.xlsx` files). These contain continuous
  head-position and gaze traces and are not distributed. All analyses start from the de-identified,
  analysis-ready tables in `data/` that `scripts/derive_tables.py` produces from them; with the raw
  logs available (`RAW_DATA=/path/to/raw_vr_data`), `run_all.py` stage 1 regenerates those tables.
- **The RPLAN corpus** (`data.mat`, Wu et al. 2019, ~26.5 MB), which its authors distribute under a
  request / non-commercial-research agreement. The two caches derived from it
  (`data/rplan/rplan_dkl_full.npz`, `data/rplan/rplan_modularity.npz`), plus the four exemplar plan records drawn in Fig S1 (`data/rplan/exemplar_plans.mat`, 2 KB), are included and suffice for
  every figure and value; to rebuild them, obtain `data.mat` from the RPLAN authors and set
  `RPLAN_MAT=/path/to/data.mat` (or place it at `data/rplan/data.mat`).
- **The manuscript, supplement and cover letter** (LaTeX sources and PDFs).

## Software

Python 3.12 was used for the shipped values and figures (≥ 3.10 should work); numpy, pandas, scipy,
statsmodels ≥ 0.14, networkx, scikit-learn, matplotlib, pypdf, Pillow (`requirements.txt`). No LaTeX
installation is needed for anything in this repository.

## Citation

See `CITATION.cff`. Dastmalchi, M. R., Goli, A., Lynn, C. W. & Ashourvan, A. (2026). The brain learns
building topology before it knows the building. Manuscript.

## Licence

Code is released under the MIT licence (`LICENSE`). Data tables, generated values and figures are released
under CC BY 4.0 (`LICENSE-DATA.md`), except the files under `data/rplan/`, which derive from the third-party
RPLAN dataset and remain subject to its authors' data-use agreement.

## Ethics and funding

The University of Kansas Institutional Review Board determined that the study qualified as exempt human
subjects research (protocol STUDY00152265); all participants gave oral informed consent. The study was
supported through the General Research Fund by the School of Architecture & Design and the Office of
Research at the University of Kansas.

## Authors

- Mohammad R. Dastmalchi, School of Architecture & Design, University of Kansas
- Amir Goli, School of Architecture & Design, University of Kansas
- Christopher W. Lynn, Department of Physics, Quantitative Biology Institute and Wu Tsai Institute, Yale University
- Arian Ashourvan (corresponding author), Department of Psychology, University of Kansas — ashourvan@ku.edu
