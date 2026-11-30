#!/usr/bin/env python3
"""
make_all_figures.py
===================

Single entry point that rebuilds every figure in the paper.

Why two scripts?
----------------
scripts/make_figures_n35.py and a few sibling scripts each own a subset of
the figures.  This script is a thin orchestrator that calls them in order,
verifies that every declared output file was actually (re)written, and
records which values.json the figures were built from.  Figure builds never
write to data/: the SR-agent cohorts behind S12 are regenerated only by
`python scripts/simulate_sr_agent.py`.

Figure inventory  (key -> file -> script that really writes it)
----------------
Main text (6 figures + Box 1):
  fig1   NHB_Fig1   task design + graph topology + D_KL ensemble + per-edge surprisal   (make_figures_n35.py fig1)
  fig2   NHB_Fig2   within-community (within-wing) accumulation of skill                 (make_figures_n35.py fig2)
  fig3   NHB_Fig3   individual differences + architect's cognitive load map             (make_fig6_n35.py)
  fig4   NHB_Fig4   cross-community retrieval cost (switch-cost dissociation)           (make_figures_n35.py fig4)
  fig5   NHB_Fig5   the boundary cost at the doorway level                              (build_figures_corrected.py; also writes S7)
  fig6   NHB_Fig6   graph topology constrains exploration (MFPT, stickiness, lock-in)   (make_figures_n35.py fig6)
  box1   NHB_Box1   successor-representation reference diagram                         (build_box1_figure_v2.py)

Supplement (16 figures):
  figS1   RPLAN architectural benchmark (80,741 floor plans)                           (build_fig_s1_rplan.py)
  figS2   RPLAN eta sweep                                                              (build_fig_s2_rplan_eta.py)
  figS3   best-bipartition surprisal differential: 5 cubic classes, K8, 8-cycle        (make_figures_n35.py figS3)
  figS4   exponential characterisation of within-wing learning                         (make_figures_n35.py figS4)
  figS5   subject-label permutation nulls for the wing and switch LMMs                 (make_figures_n35.py figS5)
  figS6   switch-cost by session quartile                                              (make_figures_n35.py figS6)
  figS7   habit test (does prior-search distance predict next-fire RT?)                (build_figures_corrected.py; written with Fig 5)
  figS8   per-subject camera trajectories on the room-graph layout                     (make_figures_n35.py figS8)
  figS9   eta sensitivity of the surprisal x condition coefficient                     (make_figures_n35.py figS9)
  figS10  per-fire motor-confound partialling (three covariate specs)                  (make_figures_n35.py figS10)
  figS11  per-subject motor / exploration covariates                                   (make_figures_n35.py figS11)
  figS12  SR-agent forward simulation vs real data                                     (make_figures_n35.py figS12)
  figS13  VR apparatus photographs (training, cabinet, couch)                          (build_fig_s13_apparatus.py)
  figS14  regression diagnostics of the primary LMM (residuals, Q-Q, BLUPs)            (make_figures_n35.py figS14)
  figS15  per-room learning slopes                                                     (make_figures_n35.py figS15)
  figS16  eta compatibility: AIC profile + per-subject eta fits                        (make_figures_n35.py figS16)

USAGE
-----
    python make_all_figures.py                # everything
    python make_all_figures.py fig1 fig6      # only Fig 1 and Fig 6
    python make_all_figures.py --skip figS8   # everything except S8
    python make_all_figures.py --list         # list keys

Each figure is saved as both PDF (vector, manuscript-ready) and PNG
(raster, for browser preview) into figures/.
"""
from __future__ import annotations
import os
import sys
import time
import json
import hashlib
import argparse
import subprocess
from pathlib import Path

_HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = _HERE / 'scripts'
FIGURES_DIR = _HERE / 'figures'
VALUES_JSON = _HERE / 'values.json'

_N35 = [sys.executable, 'scripts/make_figures_n35.py']

# ============================================================================
# Figure -> build-command registry
# ============================================================================
# Each entry: (key, [output basenames the command writes and that we verify], cmd, time_est_s)
# The runner sets cwd to the package root so all paths inside the called scripts resolve.
FIGURES = [
    # main text
    ('fig1',   ['NHB_Fig1'],              _N35 + ['fig1'],                                           3),
    ('fig2',   ['NHB_Fig2'],              _N35 + ['fig2'],                                           4),
    ('fig3',   ['NHB_Fig3'],              [sys.executable, 'scripts/make_fig6_n35.py'],              4),
    ('fig4',   ['NHB_Fig4'],              _N35 + ['fig4'],                                           4),
    ('fig5',   ['NHB_Fig5', 'NHB_FigS7'], [sys.executable, 'scripts/build_figures_corrected.py'],    5),
    ('fig6',   ['NHB_Fig6'],              _N35 + ['fig6'],                                           3),
    ('box1',   ['NHB_Box1'],              [sys.executable, 'scripts/build_box1_figure_v2.py'],       2),
    # supplement
    ('figS1',  ['NHB_FigS1'],             [sys.executable, 'scripts/build_fig_s1_rplan.py'],         5),
    ('figS2',  ['NHB_FigS2'],             [sys.executable, 'scripts/build_fig_s2_rplan_eta.py'],     6),
    ('figS3',  ['NHB_FigS3'],             _N35 + ['figS3'],                                          3),
    ('figS4',  ['NHB_FigS4'],             _N35 + ['figS4'],                                          4),
    ('figS5',  ['NHB_FigS5'],             _N35 + ['figS5'],                                          5),
    ('figS6',  ['NHB_FigS6'],             _N35 + ['figS6'],                                          3),
    ('figS7',  ['NHB_FigS7', 'NHB_Fig5'], [sys.executable, 'scripts/build_figures_corrected.py'],    5),
    ('figS8',  ['NHB_FigS8'],             _N35 + ['figS8'],                                          4),
    ('figS9',  ['NHB_FigS9'],             _N35 + ['figS9'],                                          2),
    ('figS10', ['NHB_FigS10'],            _N35 + ['figS10'],                                         2),
    ('figS11', ['NHB_FigS11'],            _N35 + ['figS11'],                                         3),
    ('figS12', ['NHB_FigS12'],            _N35 + ['figS12'],                                         2),
    ('figS13', ['NHB_FigS13'],            [sys.executable, 'scripts/build_fig_s13_apparatus.py'],    2),
    ('figS14', ['NHB_FigS14'],            _N35 + ['figS14'],                                         4),
    ('figS15', ['NHB_FigS15'],            _N35 + ['figS15'],                                         3),
    ('figS16', ['NHB_FigS16'],            _N35 + ['figS16'],                                         2),
]
FIGURE_KEYS = [f[0] for f in FIGURES]


def _output_paths(outputs: list[str]) -> list[Path]:
    return [FIGURES_DIR / f'{out}.{ext}' for out in outputs for ext in ('pdf', 'png')]


def build_one(key: str, outputs: list[str], cmd: list[str]) -> tuple[bool, float, str]:
    """Run a single figure builder and verify that EVERY declared output's mtime advanced.

    Returns (success, elapsed, message).  A builder that exits 0 but leaves a stale
    file in place (orphaned target, wrong key -> function mapping) fails here.
    """
    paths = _output_paths(outputs)
    before = {p: (p.stat().st_mtime if p.exists() else None) for p in paths}
    t0 = time.time()
    result = subprocess.run(cmd, cwd=_HERE, capture_output=True, text=True)
    elapsed = time.time() - t0
    if result.returncode != 0:
        tail = [ln for ln in (result.stderr or result.stdout).strip().split('\n') if ln.strip()]
        return False, elapsed, (tail[-1] if tail else 'failed')
    missing, stale = [], []
    for p in paths:
        if not p.exists():
            missing.append(p.name)
        elif before[p] is not None and p.stat().st_mtime <= before[p]:
            stale.append(p.name)
    if missing:
        return False, elapsed, f'missing outputs: {", ".join(missing)}'
    if stale:
        return False, elapsed, f'outputs NOT rewritten by this command (mtime unchanged): {", ".join(stale)}'
    return True, elapsed, 'ok'


def values_hash() -> str | None:
    """sha256 of the 'values' array of values.json only (not the whole file), so that
    metadata edits (timestamps, notes) do not invalidate the figure manifest while
    any change to a reported number does."""
    if not VALUES_JSON.exists():
        return None
    record = json.loads(VALUES_JSON.read_text())
    payload = json.dumps(record['values'], sort_keys=True)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description='Build every paper figure from one entry point.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('targets', nargs='*',
                        help='Specific figures to build (default: all). E.g. fig1 fig6 figS14.')
    parser.add_argument('--skip', default='', help='Comma-separated figure keys to skip.')
    parser.add_argument('--list', action='store_true', help='List available figure keys and exit.')
    args = parser.parse_args()

    if args.list:
        for key, outputs, cmd, _ in FIGURES:
            print(f'  {key:7s} -> {", ".join(outputs):22s}  {" ".join(cmd[1:])}')
        return

    skip = {s.strip() for s in args.skip.split(',') if s.strip()}
    targets = args.targets if args.targets else FIGURE_KEYS
    targets = [t for t in targets if t not in skip]

    unknown = [t for t in targets if t not in FIGURE_KEYS]
    if unknown:
        print(f'Unknown figure keys: {unknown}')
        print(f'Available: {FIGURE_KEYS}')
        sys.exit(1)

    FIGURES_DIR.mkdir(exist_ok=True)
    print('=' * 72)
    print(f'BUILDING {len(targets)} FIGURE(S)')
    print('=' * 72)

    successes, failures = [], []
    total_start = time.time()
    for i, key in enumerate(targets, 1):
        _, outputs, cmd, est = next(f for f in FIGURES if f[0] == key)
        print(f'\n[{i}/{len(targets)}] {key} (≈{est}s)  →  {", ".join(outputs)}')
        ok, elapsed, msg = build_one(key, outputs, cmd)
        if ok:
            successes.append((key, elapsed)); print(f'  ✓ {elapsed:.1f}s')
        else:
            failures.append((key, elapsed, msg)); print(f'  ✗ {elapsed:.1f}s  {msg}')

    # ---- freshness guard: on a full build every declared figure must be newer than run start
    if not args.targets and not skip:
        all_out = sorted({o for spec in FIGURES for o in spec[1]})
        stale = [p.name for p in _output_paths(all_out)
                 if (not p.exists()) or p.stat().st_mtime < total_start - 1]
        if stale:
            print('\n! FRESHNESS FAILURE: these outputs were not (re)written this run (orphaned target?):')
            for s0 in stale:
                print(f'    {s0}')
            sys.exit(1)
        print(f'\n  freshness: all {len(all_out)} declared figure files rewritten this run')
        # record the hash of the values the figures were built from, so preflight.py can
        # later prove the figures still match values.json (by content, not by mtime).
        h = values_hash()
        if h is not None:
            json.dump({'values_json_sha256': h,
                       'hash_scope': "json.dumps(values.json['values'], sort_keys=True)",
                       'note': "sha256 of the 'values' array of values.json the committed figures "
                               'were built from (metadata outside the array does not change it)'},
                      open(FIGURES_DIR / '.build_manifest.json', 'w'), indent=1)

    total = time.time() - total_start
    print('\n' + '=' * 72)
    print(f'BUILD SUMMARY ({total:.1f}s total)')
    print('=' * 72)
    print(f'  succeeded: {len(successes)}/{len(targets)}')
    if failures:
        print(f'  failed:    {len(failures)}')
        for key, _, msg in failures:
            print(f'    ✗ {key}: {msg}')
        sys.exit(1)


if __name__ == '__main__':
    main()
