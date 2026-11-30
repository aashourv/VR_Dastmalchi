# Reproducibility

This repository reproduces every figure and every reported number of the manuscript from a single
command: `python3 run_all.py`.

The pipeline has eight stages: analytic tables (needs the raw VR logs), the two null distributions,
the RPLAN grids (needs the RPLAN corpus), the single-source values file, every figure, the PDF
compile (skipped automatically here: the LaTeX sources are not in this repository), and the
coherence gate. From the shipped tables and caches (`--skip-tables --skip-nulls --skip-rplan`) it
takes about 8 min; rebuilding the caches takes 30–60 min on a modern laptop.


## Requirements

### System
- Python 3.10+ (the shipped values and figures were produced with 3.12)
- ~500 MB free disk for working files
- No LaTeX installation is needed

### Python
```
pip install -r requirements.txt
```

The dependencies are: numpy, scipy, pandas, statsmodels, matplotlib, networkx, scikit-learn, pypdf,
Pillow, xlrd (for legacy BIFF .xls raw sessions only).

### Inputs that are not in the repository
- **Raw VR sessions** (`.xls` / `.xlsx`, one per subject × condition; not distributed). Filenames
  follow `<subject>_C<1|2>.xls[x]` (e.g. `U14_C1.xls`). Default location `./raw_vr_data/`; override
  with `RAW_DATA=...`. Without them, `run_all.py` starts from the shipped tables in `data/`.
- **RPLAN corpus** (`data.mat`, ~26.5 MB; Wu et al. 2019, obtained from its authors). Default location
  `data/rplan/data.mat`; override with `RPLAN_MAT=...`. Without it, stage 4 is skipped and the shipped
  caches `data/rplan/rplan_dkl_full.npz` / `rplan_modularity.npz` are used.


## Running

The full pipeline:
```
python3 run_all.py
```

Skip specific stages:
```
python3 run_all.py --skip-tables --skip-nulls --skip-rplan      # from the shipped tables and caches (≈ 8 min)
python3 run_all.py --skip-rplan --skip-figures
```

See `python3 run_all.py --help` for all flags.


## Pipeline stages

| Stage | Time | Produces |
|---|---|---|
| 1. Raw VR → tables (needs `RAW_DATA`) | ~2 min | `data/long_events_wing_v2.csv`, `data/switch_analysis_v2.csv`, `data/fires_corrected.csv`, `data/fires_with_nobj.csv`, camera/trajectory tables |
| 2. Random-graph null | ~3 s | `data/random_KLs_v2.npy` (5,000 random connected 3-regular graphs) |
| 3. LMM permutation nulls | ~5–15 min | `data/perm_null_wing_n35.npy`, `data/perm_null_switch_n35.npy` (2×2,000 LMM refits, same specification as the main-text models) |
| 4. RPLAN pipelines (needs `RPLAN_MAT`) | ~10–30 min | `data/rplan/rplan_dkl_full.npz` (D_KL grid), `data/rplan/rplan_modularity.npz` (modularity) |
| 5. Single-source values | ~3 min | `values.tex`, `values.json`, `data/derived/*.json` |
| 6. Figures | ~4 min | `figures/NHB_Box1`, `NHB_Fig1-6`, `NHB_FigS1-S16` (PDF + PNG), `figures/.build_manifest.json` |
| 7. Compile LaTeX | — | skipped automatically when no `manuscript.tex` is present (this repository) |
| 8. Coherence gate | ~2 s | PASS / FAIL report from `scripts/preflight.py` |

Stages 5, 6 and 8 are the ones that matter for checking the reported results; the others rebuild
inputs that ship with the repository.


## Notebook

`Dastmalchi_NHB_2026_reproduce.ipynb` (Colab-ready) is the readable companion to the paper. It
follows the manuscript section by section and in each section recomputes the reported numbers from
the tables in `data/` in visible, commented code. Every number is passed through `check()`, which
formats it with the value's own format string and compares it with `values.json`; a ledger of all
checks is printed at the end and the notebook asserts that none disagree. Each figure is rebuilt
through the registry and displayed where the text first cites it. Only the three heavy caches are
loaded rather than recomputed (permutation nulls, RPLAN grids, random cubic-graph null); flags at the
top rebuild them. The notebook closes by running the generator, the full figure build and the gate
(stages 5, 6 and 8). The notebook is generated from `dev/notebook_src/` (see the README there).


## Reproducing specific outputs

Individual figures (keys are the figure names):
```
python3 make_all_figures.py fig1 figS14         # any subset of: box1 fig1-fig6 figS1-figS16
python3 scripts/make_figures_n35.py fig2       # or call a builder directly
python3 scripts/build_figures_corrected.py     # Fig 5 and Fig S7
python3 scripts/build_fig_s1_rplan.py          # Supp Fig S1
```
Every figure reads its printed numbers from `values.json` (through `scripts/fig_values.py`), so
regenerate the values first if the analysis changed.

Individual data files:
```
python3 scripts/build_random_null.py           # random_KLs_v2.npy
python3 scripts/build_perm_nulls.py            # perm_null_*.npy
python3 scripts/rplan_pipeline.py              # rplan_dkl_full.npz (needs the RPLAN data.mat)
python3 scripts/rplan_modularity.py            # rplan_modularity.npz (needs the RPLAN data.mat)
python3 scripts/simulate_sr_agent.py --check   # confirms data/sim_*.csv reproduce from the seed
python3 scripts/derive_tables.py               # the primary tables (needs the raw VR sessions)
```


## Verification

`python3 scripts/preflight.py` is the gate. It checks that (C1) every value in `values.json` is in
`values.tex` and vice versa; (C2) every number printed on a figure that has a named value matches it
(`scripts/verify_figure_values.py`); (C3) each of the 23 figure PDFs contains a phrase identifying
the figure it is, and no two figure slots hold identical files; (C4) every figure has exactly one
build entry in `make_all_figures.py`; (C5) the figures were built from the current values (hash of
the `values` array). Two further checks (C6: macros used in the LaTeX are defined and no hard-coded
result literal remains; C7: figures referenced by the LaTeX exist) run only when the manuscript
sources are present alongside the code, i.e. not in this repository. Exit code 0 means PASS.

If you change any analysis parameter, re-run stages 5, 6 and 8: the gate will fail until the figures
have been rebuilt from the new values.


## Reporting issues

If `run_all.py` fails on your system, please open an issue with:
- The stage that failed (the script prints `[k/8]` headers)
- The traceback
- Your Python version, OS, and the installed versions of the packages in `requirements.txt`
