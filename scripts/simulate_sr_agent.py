#!/usr/bin/env python3
"""
simulate_sr_agent.py -- SR-agent forward simulator behind Supplementary Fig. S12.

Regenerates the two simulated cohorts

    data/sim_pure_sr.csv    "pure-SR null":  both conditions share one parameter set
    data/sim_sr_gain.csv    "SR + condition gain":  condition-specific surprisal sensitivity

from a fixed seed.  This is the former `--resim` code path of make_figures_n35.py,
extracted so that figure builds never write to data/.  The values builder
(build_manuscript_values.py) reads these CSVs and emits the Sim* macros that
Fig. S12 prints; nothing in the figure script refits them.

Generative model (per simulated agent)
--------------------------------------
* Environment: the empirical 8-room adjacency graph data/A_v2.npy (two wings of four
  rooms joined by two bridges; every room has degree 3).
* Movement: a uniform random walk on that graph.  Each agent starts in a uniformly
  random room.  **One random-walk step is taken per fire** (the fire is placed in the
  room the walk moves to), so the simulated fire schedule is one transition per fire,
  NOT the empirical schedule of one fire every five room visits.  This is exactly the
  code that produced the shipped CSVs; it is kept unchanged so the files reproduce
  bit-for-bit.  (A five-visit schedule would raise the simulated same-wing probability
  from 10/12 to the five-step value reported as SameWingRW.)
* Surprisal: the SR-blurred transition matrix P_hat = (1 - eta) P (I - eta P)^-1 with
  eta = 0.80; the per-fire surprisal is the symmetrised -log P_hat of the traversed edge.
* Response time:   log(time_s) = T_floor + A * surprisal + N(0, sigma^2)
      A        surprisal sensitivity (larger A = slower on high-surprisal edges)
      T_floor  log-time floor (intercept)
      sigma    Gaussian noise SD on log-time
* Cohort size: N_PER_CONDITION = 100 agents per condition (200 per cohort),
  N_FIRES = 28 fires per agent (5,600 rows per CSV).
* Seeding: agent k of a cohort with seed offset s uses numpy default_rng(s*10000 + k),
  k = 1..200 (Structured agents first, then Unstructured).

Parameters of the two shipped cohorts
-------------------------------------
    cohort          seed   A_S    A_U    T_floor_S  T_floor_U  sigma
    pure-SR null     1     0.25   0.25   0.80       0.80       0.55
    SR + gain        2     0.40   0.10   0.50       1.10       0.55

Output columns: subject, condition, fire_order, src, dst, wing_trial, is_switch,
surprisal, log_time, time_s.  wing_trial is the within-wing chronological count
and is_switch = 1 when the previous fire was in the other wing.

USAGE
    python scripts/simulate_sr_agent.py --check      # regenerate in memory and compare with data/ (default)
    python scripts/simulate_sr_agent.py --write      # (re)write data/sim_*.csv  (refuses to overwrite a
                                                     #  shipped file that differs unless --force is given)
"""
from __future__ import annotations
import argparse
import os
import sys
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.environ.get('NHB_DATA_DIR', os.path.join(_PACKAGE_ROOT, 'data'))

ETA = 0.80
N_PER_CONDITION = 100
N_FIRES = 28
SIGMA = 0.55
COHORTS = {
    # file                 seed  (A, T_floor, sigma) Structured   (A, T_floor, sigma) Unstructured
    'sim_pure_sr.csv': dict(seed=1, structured=(0.25, 0.80, SIGMA), unstructured=(0.25, 0.80, SIGMA)),
    'sim_sr_gain.csv': dict(seed=2, structured=(0.40, 0.50, SIGMA), unstructured=(0.10, 1.10, SIGMA)),
}
TOL = 1e-12


def simulate_sr_cohort(seed_offset: int, params_struct: tuple, params_unstr: tuple,
                       n_per_condition: int = N_PER_CONDITION, n_fires: int = N_FIRES,
                       eta: float = ETA, adjacency_path: str | None = None) -> pd.DataFrame:
    """Forward-simulate one cohort (see module docstring for the model)."""
    A_adj = np.load(adjacency_path or os.path.join(DATA_DIR, 'A_v2.npy'))
    P = A_adj / A_adj.sum(axis=1, keepdims=True)
    P_hat = (1 - eta) * P @ np.linalg.inv(np.eye(len(P)) - eta * P)
    S = -np.log(P_hat + 1e-12)               # surprisal matrix
    S_sym = 0.5 * (S + S.T)

    def wing_of(room_idx0):
        return 'A' if room_idx0 < 4 else 'B'

    rows = []
    sid = 0
    for cond_name, (A_amp, t_floor, sigma) in [('Structured', params_struct),
                                               ('Unstructured', params_unstr)]:
        for _ in range(n_per_condition):
            sid += 1
            rng = np.random.default_rng(seed_offset * 10000 + sid)
            cur = int(rng.integers(0, 8))      # random start room
            wing_counts = {'A': 0, 'B': 0}
            prev_wing = wing_of(cur)
            for f in range(n_fires):
                neighbours = np.where(A_adj[cur])[0]
                nxt = int(rng.choice(neighbours))          # ONE random-walk step per fire
                surprisal = float(S_sym[cur, nxt])
                log_t = t_floor + A_amp * surprisal + rng.normal(0, sigma)
                cur_wing = wing_of(nxt)
                wing_counts[cur_wing] += 1
                is_switch = int(prev_wing != cur_wing)
                rows.append({
                    'subject':    f'SIM{sid:03d}',
                    'condition':  cond_name,
                    'fire_order': f,
                    'src':        cur + 1,
                    'dst':        nxt + 1,
                    'wing_trial': wing_counts[cur_wing],
                    'is_switch':  is_switch,
                    'surprisal':  surprisal,
                    'log_time':   log_t,
                    'time_s':     float(np.exp(log_t)),
                })
                prev_wing = cur_wing
                cur = nxt
    return pd.DataFrame(rows)


def generate_all() -> dict[str, pd.DataFrame]:
    return {fname: simulate_sr_cohort(c['seed'], c['structured'], c['unstructured'])
            for fname, c in COHORTS.items()}


def compare(sim: pd.DataFrame, shipped: pd.DataFrame) -> tuple[bool, float]:
    """True if same shape/columns, identical strings, and numeric columns agree within TOL."""
    if sim.shape != shipped.shape or list(sim.columns) != list(shipped.columns):
        return False, float('inf')
    worst = 0.0
    for c in sim.columns:
        if pd.api.types.is_numeric_dtype(sim[c]):
            worst = max(worst, float(np.abs(sim[c].values.astype(float) - shipped[c].values.astype(float)).max()))
        elif not (sim[c].astype(str).values == shipped[c].astype(str).values).all():
            return False, float('inf')
    return worst <= TOL, worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--write', action='store_true', help='write data/sim_*.csv')
    ap.add_argument('--force', action='store_true', help='overwrite a shipped CSV even if it differs')
    ap.add_argument('--check', action='store_true', help='compare regenerated cohorts with data/ (default)')
    args = ap.parse_args()

    sims = generate_all()
    status = 0
    for fname, sim in sims.items():
        path = os.path.join(DATA_DIR, fname)
        exists = os.path.exists(path)
        if exists:
            ok, worst = compare(sim, pd.read_csv(path))
            print(f'{fname}: {sim.shape[0]} rows, {sim.subject.nunique()} agents; '
                  f'{"reproduces shipped file" if ok else "DIFFERS from shipped file"} (max |diff| = {worst:.2e})')
        else:
            ok, worst = False, float('nan')
            print(f'{fname}: {sim.shape[0]} rows; no shipped file at {path}')
        if args.write:
            if exists and not ok and not args.force:
                print(f'  ! refusing to overwrite {path} (regenerated cohort differs; pass --force to replace it)')
                status = 1
                continue
            sim.to_csv(path, index=False)
            print(f'  wrote {path}')
        elif exists and not ok:
            status = 1
    sys.exit(status)


if __name__ == '__main__':
    main()
