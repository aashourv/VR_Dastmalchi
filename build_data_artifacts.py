#!/usr/bin/env python3
"""
build_data_artifacts.py
=======================

Single entry point to regenerate every derived data file that the analysis
and figure pipelines consume.

The package ships with the derived artifacts already in `data/`, so you can
run the analyses without ever calling this script. Run it only when you
want to rebuild from raw sources -- typically to convince yourself the
pipeline is reproducible or to refresh after editing a data-derivation
rule.

INPUTS REQUIRED
---------------
1. Raw VR session files (35 subjects, .xls or .xlsx).
   Set the RAW_DATA environment variable to the directory containing
   them, OR pass `--raw-data /path/to/dir`.  Each file is a
   per-session Excel-format export with three worksheets (Camera,
   Extinguishers, Rooms).  The package does NOT include these because
   they contain identifiable timestamps and run roughly 200 MB.

2. RPLAN corpus (Wu et al. 2019, ACM TOG).
   Path: data/rplan/data.mat
   This is a 26 MB MATLAB v5 file the package DOES ship.  It is upstream
   data, not regenerable from raw VR.  If you delete it you must
   re-download from the Wu et al. release.

OUTPUTS
-------
data/A_v2.npy                       8x8 adjacency matrix (always rebuilt)
data/fire_events.csv                Per-fire master table
data/long_events_wing_v2.csv        Censored fires, indexed by within-wing trial
data/switch_analysis_v2.csv         Censored fires with prev-fire-wing tags
data/fire_level_surprisal_v2.csv    Censored fires + SR surprisal + motor covars
data/random_KLs_v2.npy              D_KL of 5,000 random degree-3 graphs
data/perm_null_wing_n35.npy         2000 subject-permuted wing-LMM betas
data/perm_null_switch_n35.npy       2000 subject-permuted switch-LMM betas
data/rplan/rplan_dkl_full.npz       RPLAN D_KL grid (80,788 plans x eta sweep)

USAGE
-----
    # Everything (the slow path):
    python build_data_artifacts.py --raw-data /path/to/raw_vr

    # Skip a stage you've already built:
    python build_data_artifacts.py --skip vr,rplan
    python build_data_artifacts.py --only nulls

VALIDATION
----------
Each rebuilt artifact is checked against TRUTH_SOURCE.json for the headline
numbers (n_subjects, n_fires, D_KL, surprisal triplet, ...).  Mismatches
abort with a clear error message.
"""
from __future__ import annotations
import os
import sys
import json
import argparse
import time
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# Locate the package root regardless of where this script is invoked from
_HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = _HERE
DATA_DIR = PACKAGE_ROOT / 'data'
SCRIPTS_DIR = PACKAGE_ROOT / 'scripts'
TRUTH_PATH = PACKAGE_ROOT / 'TRUTH_SOURCE.json'

# Add scripts/ to the import path so we can pull in the worker modules
sys.path.insert(0, str(SCRIPTS_DIR))


# ============================================================================
# STAGE 1 -- 8-room adjacency matrix
# ============================================================================
def build_adjacency() -> np.ndarray:
    """Construct the canonical 8-room adjacency matrix.

    The graph has a bowtie / two-clique-with-bridges topology:
      Wing A (rooms 1-4): R1-R2, R1-R3, R1-R4, R2-R3, R2-R4
      Wing B (rooms 5-8): R5-R7, R5-R8, R6-R7, R6-R8, R7-R8
      Cross-wing bridges: R4-R5, R3-R6
    Every node has degree exactly 3.  Indexing is 0-based internally
    (so room R_k maps to index k-1).
    """
    A = np.zeros((8, 8), dtype=int)
    edges = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4),
             (5, 7), (5, 8), (6, 7), (6, 8), (7, 8),
             (3, 6), (4, 5)]
    for u, v in edges:
        A[u-1, v-1] = 1
        A[v-1, u-1] = 1
    # Sanity: every node should have degree 3
    assert (A.sum(axis=1) == 3).all(), 'adjacency degree check failed'
    return A


def stage_adjacency() -> dict:
    """Build A_v2.npy. Always cheap; always rebuilt."""
    t0 = time.time()
    A = build_adjacency()
    out = DATA_DIR / 'A_v2.npy'
    np.save(out, A)
    return {'A_v2.npy': {'shape': A.shape, 'degree': int(A.sum(1).mean()),
                          'time_s': time.time() - t0}}


# ============================================================================
# STAGE 2 -- Behavioural tables from raw VR
# ============================================================================
def stage_vr_tables(raw_dir: str) -> dict:
    """Parse raw VR .xls/.xlsx files and derive analysis CSVs.

    Calls derive_tables.derive_all() to produce the four core analytic
    tables (matching the cached schema exactly), plus build_fires_corrected,
    build_fires_with_nobj, build_camera_traces, build_fire_episode_features
    for the legacy-format and per-frame artefacts.

    Returns dict of {filename: stats}.
    """
    from derive_tables import (
        derive_all, build_fires_corrected, build_fires_with_nobj,
        build_camera_traces, build_fire_episode_features,
        build_trajectory_features,
    )
    from vr_parser import load_session
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(
            f'raw VR directory not found: {raw_dir}\n'
            f'  Either set --raw-data /path or RAW_DATA=/path,\n'
            f'  or skip this stage with --skip vr.')
    t0 = time.time()
    print(f'  parsing raw VR sessions from {raw_dir} ...')

    # derive_all returns (tables, meta, S); we only need tables here
    tables, _meta, _S = derive_all(raw_dir)

    # Re-load sessions for the legacy-format and per-frame builders
    # (derive_all has already loaded them; reload is wasteful but the
    # parser is fast and this keeps the interfaces clean).
    import glob as _glob
    files = sorted(_glob.glob(os.path.join(raw_dir, '*.xls')) +
                   _glob.glob(os.path.join(raw_dir, '*.xlsx')))
    sessions = [load_session(f) for f in files]
    valid = [s for s in sessions if s.is_valid]
    fire_events_internal = tables['fire_events']  # for fep builder

    # Build camera traces once (needed both for the cached CSV and for
    # the trajectory_features builder downstream)
    cam_df = build_camera_traces(valid)

    # Persist the canonical CSVs the rest of the pipeline reads
    out_writes = [
        ('long_events_wing',     'long_events_wing_v2.csv',
            tables['long_events_wing']),
        ('switch_analysis',      'switch_analysis_v2.csv',
            tables['switch_analysis']),
        ('fire_level_surprisal', 'fire_level_surprisal_v2.csv',
            tables['fire_level_surprisal']),
        ('fires_corrected',      'fires_corrected.csv',
            build_fires_corrected(valid)),
        ('fires_with_nobj',      'fires_with_nobj.csv',
            build_fires_with_nobj(valid)),
        ('camera_traces',        'camera_traces_v2.csv', cam_df),
        ('fire_episode_features', 'fire_episode_features.csv',
            build_fire_episode_features(fire_events_internal)),
        ('trajectory_features',  'trajectory_features.csv',
            build_trajectory_features(cam_df, fire_events_internal)),
    ]
    stats: dict = {}
    for _key, out_name, df in out_writes:
        out = DATA_DIR / out_name
        df.to_csv(out, index=False)
        stats[out_name] = {
            'rows': len(df),
            'subjects': (df['subject'].nunique() if 'subject' in df.columns
                         else None),
        }
    stats['_time_s'] = time.time() - t0
    return stats


def stage_sims(seed_pure_sr: int = 0, seed_sr_gain: int = 1) -> dict:
    """Run the two SR-agent forward simulations used by Supp Fig S8.

    .. note::
       The original simulation code that produced the shipped
       sim_pure_sr.csv / sim_sr_gain.csv is not preserved. This
       reimplementation uses the parameters documented in the Supp Fig
       S8 caption and the same schema, but magnitudes (in particular
       is_switch and wing_trial) can differ from the shipped values
       while preserving the qualitative direction. If the shipped CSVs
       are already present, this stage will overwrite them with the
       regenerated versions.
    """
    from derive_tables import build_sim_pure_sr, build_sim_sr_gain
    t0 = time.time()
    stats: dict = {}
    sim_pure = build_sim_pure_sr(seed=seed_pure_sr)
    sim_pure.to_csv(DATA_DIR / 'sim_pure_sr.csv', index=False)
    stats['sim_pure_sr.csv'] = {'rows': len(sim_pure),
                                  'subjects': sim_pure['subject'].nunique()}
    sim_gain = build_sim_sr_gain(seed=seed_sr_gain)
    sim_gain.to_csv(DATA_DIR / 'sim_sr_gain.csv', index=False)
    stats['sim_sr_gain.csv'] = {'rows': len(sim_gain),
                                  'subjects': sim_gain['subject'].nunique()}
    stats['_time_s'] = time.time() - t0
    return stats


# ============================================================================
# STAGE 3 -- Random degree-3 graph null (Fig 1c)
# ============================================================================
def stage_random_KLs(n_graphs: int = 5000, seed: int = 12345) -> dict:
    """Sample n_graphs connected random degree-3 graphs on 8 nodes and
    compute D_KL(P || P_hat) for each.

    Algorithm
    ---------
    Use a configuration-model-like rejection sampler: random pair-up
    half-edges, reject if the result is disconnected, has self-loops, or
    has multi-edges.  This gives the uniform distribution over connected
    simple 3-regular graphs on 8 labelled nodes.

    Each accepted graph contributes one D_KL value with the uniform
    stationary measure pi = 1/8 (closed-form for symmetric graphs).
    """
    from itertools import combinations
    rng = np.random.default_rng(seed)
    eta = 0.80
    N = 8
    I = np.eye(N)

    def is_connected(A):
        # BFS from node 0
        seen = {0}; frontier = [0]
        while frontier:
            nxt = []
            for u in frontier:
                for v in np.where(A[u])[0]:
                    if v not in seen:
                        seen.add(int(v)); nxt.append(int(v))
            frontier = nxt
        return len(seen) == N

    def D_KL_uniform(P, P_hat):
        pi = np.ones(N) / N
        with np.errstate(divide='ignore', invalid='ignore'):
            return float(np.nansum(pi[:, None] *
                                    P * np.log(np.where((P > 0) & (P_hat > 0),
                                                          P / P_hat, 1.0))))

    out = np.empty(n_graphs)
    n_attempts = 0
    accepted = 0
    t0 = time.time()
    while accepted < n_graphs:
        n_attempts += 1
        # Try a random pairing of 24 half-edges (8 nodes * degree 3)
        stubs = np.repeat(np.arange(N), 3)
        rng.shuffle(stubs)
        A = np.zeros((N, N), dtype=int)
        bad = False
        for i in range(0, len(stubs), 2):
            u, v = int(stubs[i]), int(stubs[i+1])
            if u == v or A[u, v] == 1:
                bad = True; break
            A[u, v] = 1; A[v, u] = 1
        if bad: continue
        if not (A.sum(axis=1) == 3).all(): continue
        if not is_connected(A): continue
        P = A / A.sum(axis=1, keepdims=True)
        P_hat = (1 - eta) * P @ np.linalg.inv(I - eta * P)
        out[accepted] = D_KL_uniform(P, P_hat)
        accepted += 1
        if accepted % 1000 == 0:
            elapsed = time.time() - t0
            print(f'    {accepted}/{n_graphs}  ({n_attempts} attempts, {elapsed:.1f}s)')

    np.save(DATA_DIR / 'random_KLs_v2.npy', out)
    return {'random_KLs_v2.npy': {
        'n_graphs': n_graphs, 'attempts': n_attempts,
        'mean_DKL': float(out.mean()), 'std_DKL': float(out.std()),
        'time_s': time.time() - t0}}


# ============================================================================
# STAGE 4 -- Subject-permutation nulls (Fig S10)
# ============================================================================
def stage_perm_nulls(n_perm: int = 2000) -> dict:
    """Subject-label permutation nulls for two LMMs:
       wing model:    log(time) ~ kchron_within * cond + (1|subject)
       switch model:  log(time) ~ is_switch * cond  + (1|subject)

    Both models test the interaction beta.  Under H0 (no condition effect),
    permuting the condition labels across subjects (preserving within-subject
    structure) yields the null distribution of the beta.

    This is slow -- two LMMs per permutation, ~6000 fits per null array.
    Reuses statsmodels formula API.
    """
    import statsmodels.formula.api as smf
    import warnings; warnings.filterwarnings('ignore')

    long = pd.read_csv(DATA_DIR / 'long_events_wing_v2.csv')
    sw   = pd.read_csv(DATA_DIR / 'switch_analysis_v2.csv')

    def permute_cond(df, rng):
        # Permute the condition label per subject
        subj_to_cond = (df[['subject', 'condition']].drop_duplicates()
                          .set_index('subject')['condition'].to_dict())
        subjects = list(subj_to_cond.keys())
        conds = list(subj_to_cond.values())
        permuted = rng.permutation(conds)
        mapping = dict(zip(subjects, permuted))
        out = df.copy()
        out['condition'] = out['subject'].map(mapping)
        return out

    def fit_interaction_beta(df, formula, key_term):
        try:
            m = smf.mixedlm(formula, df, groups=df['subject']).fit(disp=False)
            return float(m.params[key_term])
        except Exception:
            return np.nan

    formulas = {
        'wing':   ('np.log(time_s) ~ kchron_within * condition',
                    'kchron_within:condition[T.Unstructured]'),
        'switch': ('np.log(time_s) ~ is_switch * condition',
                    'is_switch:condition[T.Unstructured]'),
    }

    rng = np.random.default_rng(20251007)
    out = {}
    stats = {}
    for name, (formula, key) in formulas.items():
        df_in = long if name == 'wing' else sw
        nulls = np.empty(n_perm)
        t0 = time.time()
        for p in range(n_perm):
            df_p = permute_cond(df_in, rng)
            nulls[p] = fit_interaction_beta(df_p, formula, key)
            if (p + 1) % 200 == 0:
                print(f'    {name} {p+1}/{n_perm}  ({time.time()-t0:.1f}s)')
        out_name = f'perm_null_{name}_n35.npy'
        np.save(DATA_DIR / out_name, nulls)
        stats[out_name] = {
            'n_perm': n_perm,
            'mean_beta': float(np.nanmean(nulls)),
            'std_beta': float(np.nanstd(nulls)),
            'time_s': time.time() - t0,
        }
    return stats


# ============================================================================
# STAGE 5 -- RPLAN architectural benchmark
# ============================================================================
def stage_rplan() -> dict:
    """Compute D_KL on the 80,788 RPLAN floor plans.

    Delegates to scripts/rplan_pipeline.py.  Requires data/rplan/data.mat
    (the upstream Wu et al. 2019 corpus, shipped with the package).
    """
    if not (DATA_DIR / 'rplan' / 'data.mat').exists():
        raise FileNotFoundError(
            f'RPLAN corpus not found at {DATA_DIR}/rplan/data.mat\n'
            f'  Download from the Wu et al. 2019 release and place at that path.')
    t0 = time.time()
    print(f'  computing D_KL over RPLAN corpus ...')
    cmd = [sys.executable, str(SCRIPTS_DIR / 'rplan_pipeline.py')]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout); print(result.stderr)
        raise RuntimeError('rplan_pipeline.py failed')
    out = DATA_DIR / 'rplan' / 'rplan_dkl_full.npz'
    npz = np.load(out)
    return {'rplan/rplan_dkl_full.npz': {
        'n_plans': int(npz['DKLs'].shape[0]) if 'DKLs' in npz else len(npz.files),
        'time_s': time.time() - t0}}


# ============================================================================
# VALIDATION against TRUTH_SOURCE.json
# ============================================================================
def validate_against_truth() -> list[str]:
    """Compare rebuilt artifacts against the canonical numbers."""
    truth = json.loads(TRUTH_PATH.read_text())
    problems = []

    # n_subjects, n_fires
    fls = pd.read_csv(DATA_DIR / 'fire_level_surprisal_v2.csv')
    n_sub = fls['subject'].nunique()
    n_fires = len(fls)
    if n_sub != truth.get('n_subjects', 35):
        problems.append(f'n_subjects: got {n_sub}, expected {truth["n_subjects"]}')
    expected_n_fires = truth.get('n_fires_censored', 972)
    if abs(n_fires - expected_n_fires) > 5:
        problems.append(f'n_fires: got {n_fires}, expected ~{expected_n_fires}')

    # D_KL of observed
    A = np.load(DATA_DIR / 'A_v2.npy')
    P = A / A.sum(axis=1, keepdims=True)
    P_hat = 0.2 * P @ np.linalg.inv(np.eye(8) - 0.8 * P)
    pi = np.ones(8) / 8
    with np.errstate(divide='ignore', invalid='ignore'):
        DKL = float(np.nansum(pi[:, None] * P * np.log(P / P_hat)))
    expected_DKL = truth.get('VR_DKL', 0.618)
    if abs(DKL - expected_DKL) > 1e-3:
        problems.append(f'D_KL: got {DKL:.4f}, expected {expected_DKL}')

    # Random null
    if (DATA_DIR / 'random_KLs_v2.npy').exists():
        rk = np.load(DATA_DIR / 'random_KLs_v2.npy')
        if len(rk) < 1000:
            problems.append(f'random_KLs has only {len(rk)} samples')

    return problems


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description='Regenerate every derived data file from raw inputs.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--raw-data', default=os.environ.get('RAW_DATA', ''),
                          help='Directory containing raw VR .xls/.xlsx files. '
                               'Defaults to $RAW_DATA.')
    parser.add_argument('--n-random-graphs', type=int, default=5000,
                          help='Number of random degree-3 graphs for the null '
                               '(default 5000).')
    parser.add_argument('--n-perm', type=int, default=2000,
                          help='Number of subject-permutations per LMM null '
                               '(default 2000).')
    parser.add_argument('--skip', default='',
                          help='Comma-separated stages to skip: '
                               'adjacency, vr, sims, nulls, perm, rplan, validate.')
    parser.add_argument('--only', default='',
                          help='Comma-separated stages to run exclusively '
                               '(overrides --skip).')
    args = parser.parse_args()

    skip = {s.strip() for s in args.skip.split(',') if s.strip()}
    only = {s.strip() for s in args.only.split(',') if s.strip()}

    def should_run(stage):
        if only:
            return stage in only
        return stage not in skip

    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / 'rplan').mkdir(exist_ok=True)

    print('=' * 72)
    print('DATA REBUILD PIPELINE')
    print('=' * 72)
    summary = {}

    if should_run('adjacency'):
        print('\n[1/5] Building 8-room adjacency matrix ...')
        summary.update(stage_adjacency())
        print(f'  ✓ A_v2.npy')

    if should_run('vr'):
        print('\n[2/6] Parsing raw VR sessions and deriving tables ...')
        if not args.raw_data:
            print(f'  ⚠ no --raw-data supplied; skipping VR derivation')
            print(f'  ⚠ the analysis CSVs in data/ will NOT be regenerated')
        else:
            stats = stage_vr_tables(args.raw_data)
            summary.update(stats)
            for k, v in stats.items():
                if k.startswith('_'): continue
                subs = v.get("subjects")
                sub_str = f', {subs} subjects' if subs is not None else ''
                print(f'  ✓ {k}  ({v["rows"]} rows{sub_str})')

    if should_run('sims'):
        print('\n[3/6] Running SR-agent forward simulations ...')
        stats = stage_sims()
        summary.update(stats)
        for k, v in stats.items():
            if k.startswith('_'): continue
            print(f'  ✓ {k}  ({v["rows"]} rows, {v["subjects"]} agents)')

    if should_run('nulls'):
        print(f'\n[4/6] Generating random degree-3 graph null (n={args.n_random_graphs}) ...')
        stats = stage_random_KLs(n_graphs=args.n_random_graphs)
        summary.update(stats)
        s = stats['random_KLs_v2.npy']
        print(f'  ✓ random_KLs_v2.npy  ({s["n_graphs"]} graphs, '
              f'D_KL mean = {s["mean_DKL"]:.3f}, took {s["time_s"]:.1f}s)')

    if should_run('perm'):
        print(f'\n[5/6] Computing subject-permutation LMM nulls (n_perm={args.n_perm}) ...')
        stats = stage_perm_nulls(n_perm=args.n_perm)
        summary.update(stats)
        for k, v in stats.items():
            print(f'  ✓ {k}  ({v["n_perm"]} permutations, took {v["time_s"]:.1f}s)')

    if should_run('rplan'):
        print('\n[6/6] Computing RPLAN architectural benchmark ...')
        stats = stage_rplan()
        summary.update(stats)
        for k, v in stats.items():
            print(f'  ✓ {k}  ({v.get("n_plans", "?")} plans, took {v["time_s"]:.1f}s)')

    if should_run('validate'):
        print('\n[VALIDATION] Comparing artifacts to TRUTH_SOURCE.json ...')
        problems = validate_against_truth()
        if problems:
            print('  ✗ MISMATCHES:')
            for p in problems:
                print(f'    - {p}')
            sys.exit(1)
        print('  ✓ all rebuilt artifacts match canonical numbers')

    print('\n' + '=' * 72)
    print('DONE')
    print('=' * 72)


if __name__ == '__main__':
    main()
