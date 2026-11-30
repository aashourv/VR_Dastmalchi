#!/usr/bin/env python3
"""Community-structure benchmark for the RPLAN corpus.

The manuscript compares the VR graph's *community structure* with real residential
floor plans. D_KL(P || P_hat) is not a modularity index (a barbell graph has low D_KL,
a star graph has high D_KL), so this script computes Newman modularity Q of the
best greedy partition for every plan in the Graph2Plan release of RPLAN
(data/rplan/data.mat) and writes data/rplan/rplan_modularity.npz with columns
    n_rooms, n_edges, Q
(NaN where the adjacency graph is empty or disconnected). The generator
(scripts/build_manuscript_values.py) reads this file to emit the RplanQ* macros.

Run time: ~20 s on a laptop.  Usage:  python scripts/rplan_modularity.py
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import rplan_pipeline as rp  # noqa: E402

OUT = ROOT / 'data' / 'rplan' / 'rplan_modularity.npz'


def plan_modularity(A):
    A = np.asarray(A, float)
    if A.shape[0] < 2 or (A.sum(1) == 0).any():
        return np.nan
    G = nx.from_numpy_array(A)
    if not nx.is_connected(G):
        return np.nan
    comms = nx.community.greedy_modularity_communities(G)
    return float(nx.community.modularity(G, comms))


def main():
    arr = rp.load_rplan()
    N = arr.shape[0]
    rows = np.full((N, 3), np.nan)
    t0 = time.time()
    for i in range(N):
        plan = rp.get_plan(arr, i)
        A, K = rp.adjacency_from_plan(plan)
        rows[i, 0] = K
        rows[i, 1] = A.sum() / 2
        rows[i, 2] = plan_modularity(A)
        if i % 20000 == 0:
            print(f'  {i}/{N}  ({time.time() - t0:.0f} s)', flush=True)
    np.savez_compressed(OUT, results=rows, col_names=np.array(['n_rooms', 'n_edges', 'Q']))
    fin = np.isfinite(rows[:, 2])
    print(f'wrote {OUT}  ({fin.sum()} plans with defined Q; median Q = {np.median(rows[fin, 2]):.3f})')


if __name__ == '__main__':
    main()
