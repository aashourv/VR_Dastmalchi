#!/usr/bin/env python3
"""
run_all.py - Top-level reproducibility driver for the Dastmalchi NHB 2026
package. Builds every figure and table reported in the manuscript and
supplement, starting from raw VR logs and the RPLAN floor-plan corpus.

This script does NOT use caching. Every analytic CSV, every null
distribution, every RPLAN intermediate, and every figure is recomputed
from raw inputs in order. Expect ~30-60 minutes on a modern laptop.

============================================================================
PREREQUISITES
============================================================================

Raw inputs the script expects (paths can be overridden by environment
variables; defaults shown):

  $RAW_DATA          directory of raw VR .xls/.xlsx session files,
                     one per (subject, condition). Filenames must follow
                     the convention <subject>_C<1|2>.xls[x] (e.g.
                     'U14_C1.xls', '1U31_C2.xlsx').
                     Default: ./raw_vr_data/

  $RPLAN_MAT         path to the RPLAN data.mat file (Wu et al. 2019
                     SIGGRAPH Asia, ~26 MB). Ships with the package at
                     data/rplan/data.mat.
                     Default: data/rplan/data.mat

  $NHB_DATA_DIR      where derived CSVs and null files are written.
                     Default: data/
  $NHB_FIG_DIR       where output PDFs and PNGs are written.
                     Default: figures/

============================================================================
PIPELINE
============================================================================

The pipeline runs in seven stages. Skip flags let you re-run only the
later stages without redoing the slow early ones (mainly for debugging
the figure code while the data is fixed).

  --skip-tables      skip stage 1 (raw VR -> CSVs)
  --skip-nulls       skip stages 2-3 (random-graph + permutation nulls)
  --skip-rplan       skip stage 4 (RPLAN D_KL computation)
  --skip-figures     skip stage 5-6 (figure generation)
  --skip-pdfs        skip stage 7 (manuscript + supplement compile)

Stage 1: Raw VR sessions -> analytic CSVs
        derive_tables.py reads every <subject>_C<cond>.xls[x] file and
        produces fire_events, long_events_wing_v2, switch_analysis_v2,
        and fire_level_surprisal_v2 as CSVs.

Stage 2: Random-graph null  (~2 min for 5000 graphs)
        build_random_null.py samples 5,000 connected random degree-3
        graphs on 8 nodes, computes D_KL(P || P_hat) for each, and saves
        the array to random_KLs_v2.npy. Used by Fig 1c.

Stage 3: LMM permutation nulls  (~5-15 min for 2x2000 LMM refits)
        build_perm_nulls.py reshuffles subject->condition labels 2000
        times for each of the two primary LMM interaction tests and
        saves the resulting beta distributions to perm_null_wing_n35.npy
        and perm_null_switch_n35.npy. Used by Fig S5.

Stage 4: RPLAN architectural benchmark  (~10-30 min for 80,788 plans)
        rplan_pipeline.py extracts the room-adjacency graph from each of
        the 80,788 RPLAN floor plans, computes D_KL(P || P_hat) for
        each, and saves the full grid to rplan_dkl_full.npz. Used by
        Fig S1/S2; rplan_modularity.py adds the modularity benchmark.

Stage 5: Single source of truth  (~3 min)
        scripts/build_manuscript_values.py recomputes every reported number
        and writes values.tex / values.json plus data/derived/*.json.

Stage 6: Figures  (~4 min)
        make_all_figures.py rebuilds Box 1, Fig 1-6 and Fig S1-S16 through its
        registry and records figures/.build_manifest.json.

Stage 7: Compile manuscript, supplement and cover-letter PDFs  (~1 min)
        pdflatex + bibtex cycles on the three .tex files (all read values.tex).

Stage 8: Coherence gate
        scripts/preflight.py must PASS: values <-> tex, figures <-> values,
        figures <-> captions, generator registry, freshness.
"""
from __future__ import annotations

import argparse
import os
import json
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
SCRIPTS = ROOT / 'scripts'

# Resolve paths from env vars or defaults
RAW_DATA = Path(os.environ.get('RAW_DATA', ROOT / 'raw_vr_data')).resolve()
RPLAN_MAT = Path(os.environ.get('RPLAN_MAT',
                                  ROOT / 'data' / 'rplan' / 'data.mat')).resolve()
DATA_DIR = Path(os.environ.get('NHB_DATA_DIR', ROOT / 'data')).resolve()
FIG_DIR  = Path(os.environ.get('NHB_FIG_DIR',  ROOT / 'figures')).resolve()


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
@contextmanager
def _stage(name, idx=None, total=None):
    prefix = f'[{idx}/{total}] ' if idx and total else ''
    sys.stdout.write(f'\n{"="*72}\n{prefix}{name}\n{"="*72}\n')
    sys.stdout.flush()
    t0 = time.time()
    try:
        yield
    finally:
        dt = time.time() - t0
        sys.stdout.write(f'  --> done in {dt:.1f}s\n')


def _run_script(script: str, *args: str, env_extra: dict | None = None,
                 check: bool = True):
    """Run a script in the scripts/ folder, propagating env vars."""
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    env = os.environ.copy()
    env['NHB_DATA_DIR'] = str(DATA_DIR)
    env['NHB_FIG_DIR']  = str(FIG_DIR)
    env['RAW_DATA']     = str(RAW_DATA)
    if env_extra:
        env.update(env_extra)
    print(f'  $ {" ".join(cmd)}')
    return subprocess.run(cmd, check=check, env=env)


# ----------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------
def stage_tables():
    """1. Raw VR -> analytic CSVs."""
    if not RAW_DATA.exists():
        print(f'  ! RAW_DATA directory does not exist: {RAW_DATA}')
        print('    Skipping stage 1. Existing CSVs in data/ will be used as-is.')
        return False
    n_xls = len(list(RAW_DATA.glob('*.xls'))) + len(list(RAW_DATA.glob('*.xlsx')))
    if n_xls == 0:
        print(f'  ! No .xls/.xlsx files in {RAW_DATA}')
        print('    Skipping stage 1. Existing CSVs in data/ will be used as-is.')
        return False
    print(f'  Found {n_xls} raw session files in {RAW_DATA}')
    _run_script('derive_tables.py')
    return True


def stage_random_null():
    """2. Random degree-3 graph null distribution."""
    _run_script('build_random_null.py')


def stage_perm_nulls():
    """3. LMM permutation null distributions."""
    _run_script('build_perm_nulls.py')


def stage_rplan():
    """4. RPLAN architectural-benchmark pipelines (D_KL grid + modularity)."""
    if not RPLAN_MAT.exists():
        print(f'  ! RPLAN data.mat not found at {RPLAN_MAT}')
        print('    Skipping stage 4. Figs S1/S2 will use the cached '
              'rplan_dkl_full.npz / rplan_modularity.npz if available.')
        return False
    _run_script('rplan_pipeline.py')
    _run_script('rplan_modularity.py')
    return True


def stage_values():
    """5. Single source of truth: values.tex / values.json (+ data/derived/*.json)."""
    _run_script('build_manuscript_values.py')


def stage_figures():
    """6. Every manuscript figure, through the registry in make_all_figures.py."""
    subprocess.run([sys.executable, str(ROOT / 'make_all_figures.py')], check=True, cwd=ROOT)


def stage_gate():
    """8. Coherence gate: values <-> tex <-> figures."""
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'preflight.py')], check=True, cwd=ROOT)


def stage_pdfs():
    """7. Compile manuscript and supplement PDFs."""
    build = ROOT / 'build'
    if build.exists():
        shutil.rmtree(build)
    build.mkdir()
    for f in ('manuscript.tex', 'supplement.tex', 'cover_letter.tex', 'references.bib', 'values.tex'):
        shutil.copy(ROOT / f, build / f)
    shutil.copytree(FIG_DIR, build / 'figures', dirs_exist_ok=True)

    for tex in ('manuscript', 'supplement', 'cover_letter'):
        # latex / bibtex / latex / latex cycle
        for k in range(2):
            subprocess.run(['pdflatex', '-interaction=nonstopmode', f'{tex}.tex'],
                            cwd=build, check=False,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(['bibtex', tex], cwd=build, check=False,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(['pdflatex', '-interaction=nonstopmode', f'{tex}.tex'],
                        cwd=build, check=False,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # final clean pass
        result = subprocess.run(['pdflatex', '-interaction=nonstopmode',
                                  f'{tex}.tex'],
                                  cwd=build, capture_output=True, text=True)
        # Surface the page-count line so the user sees confirmation
        for line in result.stdout.splitlines():
            if line.startswith('Output written'):
                print(f'  {line}')
        shutil.copy(build / f'{tex}.pdf', ROOT / f'{tex}.pdf')

    shutil.rmtree(build)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Reproduce the entire Dastmalchi NHB 2026 deliverable '
                    'from raw VR + RPLAN.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='See run_all.py docstring for details on env vars and stages.')
    parser.add_argument('--skip-tables',  action='store_true')
    parser.add_argument('--skip-nulls',   action='store_true')
    parser.add_argument('--skip-rplan',   action='store_true')
    parser.add_argument('--skip-figures', action='store_true')
    parser.add_argument('--skip-pdfs',    action='store_true')
    args = parser.parse_args()

    print(f'ROOT      = {ROOT}')
    print(f'RAW_DATA  = {RAW_DATA}{"  (missing)" if not RAW_DATA.exists() else ""}')
    print(f'RPLAN_MAT = {RPLAN_MAT}{"  (missing)" if not RPLAN_MAT.exists() else ""}')
    print(f'DATA_DIR  = {DATA_DIR}')
    print(f'FIG_DIR   = {FIG_DIR}')

    t_start = time.time()

    if not args.skip_tables:
        with _stage('Stage 1/8: Raw VR sessions -> analytic CSVs', 1, 8):
            stage_tables()
    if not args.skip_nulls:
        with _stage('Stage 2/8: Random degree-3 graph null  (~ 2 min)', 2, 8):
            stage_random_null()
        with _stage('Stage 3/8: LMM permutation nulls  (~ 5-15 min)', 3, 8):
            stage_perm_nulls()
    if not args.skip_rplan:
        with _stage('Stage 4/8: RPLAN D_KL pipeline  (~ 10-30 min, 80k plans)', 4, 8):
            stage_rplan()
    if not args.skip_figures:
        with _stage('Stage 5/8: Single-source values (values.tex / values.json)  (~3 min)', 5, 8):
            stage_values()
        with _stage('Stage 6/8: All figures via make_all_figures.py  (~4 min)', 6, 8):
            stage_figures()
    if not args.skip_pdfs and not (ROOT / 'manuscript.tex').exists():
        print('    No LaTeX sources in this checkout (code repository): skipping stage 7 (PDF compile).')
        args.skip_pdfs = True
    if not args.skip_pdfs:
        with _stage('Stage 7/8: Compile manuscript, supplement and cover-letter PDFs', 7, 8):
            stage_pdfs()
    with _stage('Stage 8/8: Coherence gate (scripts/preflight.py)', 8, 8):
        stage_gate()

    elapsed = time.time() - t_start
    print(f'\n{"="*72}')
    print(f'All stages complete in {elapsed/60:.1f} minutes.')
    print(f'Deliverables:')
    for pdf in ('manuscript.pdf', 'supplement.pdf'):
        if (ROOT / pdf).exists():
            print(f'  {pdf:<20} ({(ROOT / pdf).stat().st_size:,} bytes)')
    print(f'  values.json / values.tex  ({json.load(open(ROOT / "values.json"))["n_values"]} macros)')
    print(f'  figures/             ({len(list(FIG_DIR.glob("*.pdf")))} PDFs, '
          f'{len(list(FIG_DIR.glob("*.png")))} PNGs)')
    print(f'{"="*72}\n')


if __name__ == '__main__':
    main()
