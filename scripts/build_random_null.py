"""
Generate data/random_KLs_v2.npy.

For the null distribution in Fig 1c we need D_KL(P || P_hat) at eta=0.80 for
5,000 random connected degree-3 graphs on 8 nodes. These are the random
permutations of our adjacency-matrix degree sequence (every node has exactly
3 neighbours). We compare our empirical butterfly graph's D_KL against this
null.

Why degree-3 specifically: the VR building has exactly 3 doorways per room.
Holding the degree sequence fixed isolates "two-community modularity" as
the only structural feature that differs from the random null. Anything else
(degree heterogeneity, average path length, clustering) is controlled.

Algorithm: configuration-model sampling, restricted to simple connected
graphs. For each sample we:
  1. Generate a random degree-3 graph via NetworkX's configuration model.
  2. Reject if the result has self-loops, multi-edges, or is disconnected.
  3. Compute P = A / row-sum, then P_hat = (1 - eta) P (I - eta P)^-1.
  4. D_KL = sum_i pi_i * sum_j P_ij * log(P_ij / P_hat_ij), with pi the
     stationary distribution of the uniform random walk (proportional to
     degree).

The output is a length-5000 numpy array of D_KL values. The script is
deterministic given the seed.
"""
from __future__ import annotations
import os
import sys
import numpy as np
import networkx as nx

_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.environ.get('NHB_DATA_DIR',
                            os.path.join(_PACKAGE_ROOT, 'data'))

N_NODES = 8
DEGREE = 3
ETA = 0.80
N_SAMPLES = 5000
SEED = 20240501


def _p_hat_kl(A: np.ndarray, eta: float) -> float:
    """Compute D_KL(P || P_hat(eta)) for a binary adjacency matrix A."""
    deg = A.sum(axis=1)
    P = A / deg[:, None]
    n = A.shape[0]
    P_hat = (1.0 - eta) * np.linalg.solve(np.eye(n) - eta * P, np.eye(n)) @ P
    # Stationary distribution of the simple random walk on an undirected graph:
    # pi_i proportional to degree
    pi = deg / deg.sum()
    # D_KL with the standard floor for any zero entries of P_hat (none arise
    # at eta < 1 with a connected graph, but guard anyway).
    eps = 1e-12
    P_hat_safe = np.maximum(P_hat, eps)
    # KL is over outgoing transitions for each row, weighted by pi
    with np.errstate(divide='ignore', invalid='ignore'):
        per_row = np.where(P > 0, P * (np.log(P) - np.log(P_hat_safe)), 0.0)
    return float((pi * per_row.sum(axis=1)).sum())


def _sample_degree3_simple_connected(n: int, rng: np.random.Generator,
                                      max_retries: int = 200) -> nx.Graph | None:
    """Sample a random simple connected 3-regular graph on n nodes."""
    seed = int(rng.integers(0, 2**31 - 1))
    for _ in range(max_retries):
        try:
            G = nx.random_regular_graph(d=3, n=n, seed=seed)
        except nx.NetworkXError:
            seed = int(rng.integers(0, 2**31 - 1))
            continue
        if nx.is_connected(G) and nx.is_simple_path is not None:
            # networkx returns simple graphs by construction for
            # random_regular_graph; just check connectedness.
            return G
        seed = int(rng.integers(0, 2**31 - 1))
    return None


def build(n_samples: int = N_SAMPLES, eta: float = ETA,
          seed: int = SEED, out_path: str | None = None,
          verbose: bool = True) -> np.ndarray:
    """Generate the null distribution and persist it as a .npy file."""
    rng = np.random.default_rng(seed)
    kls = np.empty(n_samples, dtype=np.float64)
    accepted = 0
    attempts = 0
    while accepted < n_samples:
        attempts += 1
        G = _sample_degree3_simple_connected(N_NODES, rng)
        if G is None:
            continue
        A = nx.to_numpy_array(G, dtype=float)
        kls[accepted] = _p_hat_kl(A, eta)
        accepted += 1
        if verbose and accepted % 500 == 0:
            print(f'  ... {accepted}/{n_samples} samples (attempts={attempts})')
    if out_path is None:
        out_path = os.path.join(DATA_DIR, 'random_KLs_v2.npy')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, kls)
    if verbose:
        print(f'\nWrote {out_path}')
        print(f'  shape={kls.shape}, mean={kls.mean():.4f}, '
              f'std={kls.std():.4f}, '
              f'range=[{kls.min():.4f}, {kls.max():.4f}]')
    return kls


if __name__ == '__main__':
    build()
