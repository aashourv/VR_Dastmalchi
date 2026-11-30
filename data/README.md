# `data/` --- Analysis data catalogue

This directory holds every data file consumed by the analysis pipeline.
There are three classes:

1. **Primary** — derived once from raw VR session logs (`derive_tables.py`),
   used by every downstream LMM and figure.
2. **Derived nulls** — recomputed from the primary tables by dedicated
   generator scripts. Used for permutation-based and graph-theoretic
   inference.
3. **External corpora** — third-party data. The RPLAN corpus itself is *not*
   redistributed in this repository (see below); the two caches derived from
   it are.

Every file can be rebuilt from raw inputs by running `python3 run_all.py`
from the repository root, given the raw inputs (raw VR session logs and the
RPLAN corpus) that are not part of this repository; without them the
pipeline starts from the shipped tables and caches. The columns and units below match what the
analysis code in `scripts/` and the notebook actually consume.


## Primary tables (derived from raw VR sessions)

### `A_v2.npy` --- 8&times;8 adjacency matrix of the VR building

Binary, symmetric, zero diagonal. Element `A[i, j] = 1` iff rooms i+1 and
j+1 share a doorway. Generated once and frozen for the project (it is
the building's geometry, not subject data).

Used by: every script that touches the SR (Box 1, Figs 1, 3, 5, 6, S3, S9, S16).
Built by: `scripts/derive_tables.py` (top of file: `_ADJ_EDGES`).

### `fires_corrected.csv` --- per-fire table with the immediately preceding room, full cohort

One row per fire that has a well-defined immediately-preceding room visit,
for every valid subject (U1&ndash;U36 minus the invalid U8; **35 subjects,
950 rows**). Uncensored: the 0.5&ndash;30 s time filter is applied downstream
by the analyses, not in this file (exactly one event exceeds 30 s).

Columns: `subject, condition, fire_n, fire_room, prev_room_immed, time_C,
rooms_pos, dist` --- where `prev_room_immed` is the immediately-preceding
room VISIT (from the chronological room sequence) and `dist` is its graph
distance to `fire_room` (1 = direct edge).

Used by: the per-fire surprisal, boundary-room, doorway, exponential-learning,
and per-edge analyses (the `dr` / `bdy` frames in `build_manuscript_values.py`).
Built by: `scripts/derive_tables.py` &rarr; `build_fires_corrected`, whose
`include_late` argument now defaults to **True** so the table spans the full
cohort. `include_late=False` reproduces the historical 29-subject (U1&ndash;U30)
file that predated the addition of subjects 31&ndash;36 to the raw-data folder;
see PROVENANCE Addenda 28&ndash;29.

### `long_events_wing_v2.csv` --- censored fire frame, within-wing LMM input

The censored (0.5 s < T < 30 s) per-fire table with the within-wing
trial index. ~972 rows from 35 valid sessions.

Columns: `subject, condition, trial, room_num, wing, time_s, delay,
log_time, wing_trial, prev_wing, path_length, n_obj`.

Used by: Fig 2, Fig 4, Fig S4, Fig S5, Fig S10, Fig S14, Fig S15, Table S2,
`build_perm_nulls.py`. Columns `delay` (object-fall flag, 'Obj Fall'/'No') and `n_obj`
are populated only for sessions U14-U36 (23 subjects; 11 Structured, 12 Unstructured).
Built by: `scripts/derive_tables.py`.

### `switch_analysis_v2.csv` --- censored fire frame, switch-cost LMM input

As above but restricted to fires that have a defined previous wing
(drops the first fire of each session). ~937 rows.

Columns: `subject, condition, trial, room_num, wing, time_s, delay,
log_time, wing_trial, prev_wing, is_switch`.

Used by: Fig 4, Fig 6b, Fig S5, Fig S6, `build_perm_nulls.py`.
Built by: `scripts/derive_tables.py`.

### `fire_level_surprisal_v2.csv` --- fire-to-fire transition frame (historical)

Censored fire frame in which `prev_room` is the room of the **previous fire**
(not the immediately preceding room visit); 937 rows, of which 566 are
graph-adjacent pairs, 129 same-room returns and 242 multi-step pairs. The SR
surprisal of that pair is `lynn_surprisal` (z-scored as `surp_z`). As of the
November 2026 revision the eta analyses (Figs S9, S16) use the direct-edge
frame derived from `fires_corrected.csv` instead; this file is retained for
reference and is no longer consumed by the generator.

Columns: `subject, condition, trial, room_num, wing, time_s, delay,
log_time, wing_trial, prev_wing, prev_room, lynn_surprisal, surp_z, is_switch`.

Used by: none (historical).
Built by: `scripts/derive_tables.py`.

### `fires_with_nobj.csv` --- supplementary per-fire table with object counts

Per-fire direct-edge (`dist == 1`) boundary table carrying the raw-log
`n_obj` "furniture interactions" count per fire, for every subject whose
raw spreadsheet exposes the Rooms-column-B `n_obj` field. Spans
**23 subjects (U14&ndash;U36, 607 fires)** and is the input to the
habit-interference test (Supplementary Fig.~S7).

Built by: `scripts/derive_tables.py` &rarr; `build_fires_with_nobj`, which
calls `build_fires_corrected(..., include_late=True)`. The `include_late`
switch lifts a filename-regex / subject-cap artefact that had previously
excluded the later-added `1U31`-style sessions (U31&ndash;U35) and U36 from
this table (they were added to the raw-data folder after the original build,
so the shipped snapshot held only U14&ndash;U30, 441 fires). Regenerating with
the artefact lifted reproduces subjects U1&ndash;U30 **exactly** and adds
U31&ndash;U36; see PROVENANCE Addenda 28&ndash;29. As of Addendum 29 the
main-cohort `fires_corrected.csv` is **also** extended to the full 35-subject
cohort (`include_late` now defaults to True), so the boundary / doorway /
exponential analyses now use all 35 subjects as well.


## Derived nulls

### `random_KLs_v2.npy` --- random degree-3 graph KL null

5,000 samples of \\(D_{\\mathrm{KL}}(P \\Vert \\hat{P})\\) at
\\(\\eta = 0.80\\) for random connected degree-3 graphs on 8 nodes.

Used by: Fig 1c.
Built by: `scripts/build_random_null.py`.
Build time: ~3 s on a modern laptop.

### `perm_null_wing_n35.npy` --- LMM permutation null (wing&times;condition)

2,000 \\(\\hat{\\beta}\\) values for the within-wing &times; condition
interaction under random subject-level condition-label shuffles.

Used by: Fig S5 and the permutation p-values in the text (same model
specification as the parametric test, including the chronological-trial covariate).
Built by: `scripts/build_perm_nulls.py`.
Build time: ~5&ndash;10 min (2,000 LMM refits).

### `perm_null_switch_n35.npy` --- LMM permutation null (switch&times;condition)

As above for the switch &times; condition interaction. Shape `(N,)` where
N can be slightly &lt; 2,000 due to occasional non-convergent fits.

Used by: Fig S5.
Built by: `scripts/build_perm_nulls.py`.


## External corpora

### `rplan/data.mat` --- RPLAN architectural floor-plan dataset

**Not included in this repository.** The post-processed subset of RPLAN
distributed with Wu et al. 2019 (SIGGRAPH Asia), "Data-driven Interior Plan
Generation for Residential Buildings" (the Graph2Plan `data.mat` release,
~26.5 MB): 80,788 plans of real residential buildings, each with a labelled
room-adjacency graph (`rEdge`). RPLAN is distributed by its authors under a
request / non-commercial-research agreement, so it is not redistributed here.
To rebuild the two caches below, obtain `data.mat` from the RPLAN authors and
either place it at `data/rplan/data.mat` or set `RPLAN_MAT=/path/to/data.mat`
before running `scripts/rplan_pipeline.py`, `scripts/rplan_modularity.py`
or `run_all.py`. All figures and reported values reproduce from the caches
without it.

### `rplan/exemplar_plans.mat` --- the four RPLAN plans drawn in Fig S1c-n

The four corpus records (indices 5325, 598, 117 and 1440) whose floor plans,
adjacency graphs and SR-blurred graphs are drawn in Fig S1, extracted from
`data.mat` with `scipy.io.savemat` (all fields; contents identical). 2 KB.
`build_fig_s1_rplan.py` reads them when `data.mat` is absent (the figure is
pixel-identical either way).

Citation: Wu, W., Fu, X., Tang, R., Wang, Y., Qi, Y., Liu, L. (2019).
"Data-driven Interior Plan Generation for Residential Buildings".
*ACM Transactions on Graphics 38(6)*, SIGGRAPH Asia.

Used by: `rplan_pipeline.py`, `rplan_modularity.py`, `build_fig_s1_rplan.py`, Fig S1.

### `rplan/rplan_dkl_full.npz` --- precomputed RPLAN D_KL grid

For each of the 80,788 RPLAN plans, the \\(D_{\\mathrm{KL}}\\) computed
at \\(\\eta \\in \\{0.60, 0.70, 0.80, 0.90\\}\\) plus auxiliary metadata
(room count, edge count). ~5.2 MB.

Used by: `build_fig_s1_rplan.py` (Fig S1), `build_fig_s2_rplan_eta.py` (Fig S2),
`build_manuscript_values.py`.
Built by: `rplan_pipeline.py`.
Build time: ~10&ndash;30 min on a modern laptop.

### `rplan/rplan_modularity.npz` --- RPLAN community-structure benchmark

For each of the 80,788 plans, Newman modularity Q of the best greedy partition
of the room-adjacency graph (`networkx.community.greedy_modularity_communities`),
with room and edge counts (columns `n_rooms`, `n_edges`, `Q`; NaN for empty or
disconnected graphs). This is the statistic behind the "more strongly
community-structured than nearly any residential plan" comparison; D_KL is
not a modularity index.

Used by: `build_manuscript_values.py` (RplanQ* macros), `build_fig_s1_rplan.py`.
Built by: `scripts/rplan_modularity.py`.
Build time: ~20 s.

## Other shipped tables

### `fire_episode_features.csv` --- all 973 recorded fires (uncensored)
One row per recorded fire event before the 0.5-30 s censor; used for the
`FiresRecorded` count.

### `trajectory_features.csv` --- per-subject camera covariates
`total_path, mean_speed, speed_var, tortuosity, frac_still, session_dur,
camera_samples, n_teleports` for the 35 analytic subjects (Fig S11, Table S2 context).

### `camera_traces_v2.csv` --- camera position stream (1 Hz)
`subject, t, x, z`; input to the room-cluster validation and Fig S8.

### `sim_pure_sr.csv`, `sim_sr_gain.csv` --- SR-agent simulations
200 simulated agents x 28 fires each under the two parameterisations of
Supplementary Section S12. Regenerated deterministically by
`scripts/simulate_sr_agent.py`.

### `derived/*.json` --- small tables written by the generator for the figures
`topologies.json` (the five cubic graphs with their best bipartitions),
`eta_profile.json` (AIC grid and sensitivity sweep), `eta_per_subject.json`,
`rplan_modularity.json`. These are outputs of `build_manuscript_values.py`,
not inputs; figure builders read them so that figures and text share one computation.


## Adding new data

The conventions for any new derived file:

1. Add a generator script in `scripts/build_*.py`.
2. Add a step in `run_all.py` that calls it.
3. Document the file here.
4. Make sure the generator honours the `$NHB_DATA_DIR` env var (so the
   path can be redirected).
5. Test reproducibility from scratch by running `python3 run_all.py` in
   a clean directory.
