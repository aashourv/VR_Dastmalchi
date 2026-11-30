"""
RPLAN -> graph -> SR -> D_KL pipeline. Single source of truth for Fig S11
(real-floor-plan benchmark) and Fig S15 (eta sweep on RPLAN).

Verbatim SR / D_KL definitions from the manuscript notebook cell 16:
    P_hat = (1 - eta) * (I - eta * P)^-1 @ P
    D_KL  = sum_i pi_i * sum_j P_ij * log(P_ij / P_hat_ij)
    pi    = deg / sum(deg)   (stationary of uniform random walk on undirected graph)

Verified to reproduce the manuscript D_KL = 0.618 for the 8-room butterfly
graph against data/A_v2.npy.

Source corpus: Wu et al. (2019) "Data-driven Interior Plan Generation for
Residential Buildings", SIGGRAPH Asia 2019 (the RPLAN dataset). The
data.mat file in data/rplan/ is the post-processed subset distributed with
that paper.
"""
import os
import numpy as np
import scipy.io as sio

# Default path: data/rplan/data.mat relative to this file's parent (package root).
_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_HERE)
# The corpus is not redistributed in the code repository (RPLAN is distributed by its authors under a
# request/non-commercial agreement); obtain data.mat and either place it there or set $RPLAN_MAT.
DEFAULT_RPLAN_MAT = os.environ.get('RPLAN_MAT', os.path.join(_PACKAGE_ROOT, 'data', 'rplan', 'data.mat'))

# ---------------------------------------------------------------------------
# RPLAN room-type encoding. Verified by inspection of the data and consistent
# with the original RPLAN paper (Wu et al., SIGGRAPH Asia 2019).
# ---------------------------------------------------------------------------
ROOM_TYPES = {
    0:  ('LivingRoom',   '#EE8B89', 'Liv'),
    1:  ('MasterRoom',   '#F4C2A0', 'Mst'),
    2:  ('Kitchen',      '#FFE15D', 'Kit'),
    3:  ('Bathroom',     '#9ED9C8', 'Bth'),
    4:  ('DiningRoom',   '#F2A0C8', 'Din'),
    5:  ('ChildRoom',    '#B8E0A0', 'Chd'),
    6:  ('StudyRoom',    '#C9A0E0', 'Std'),
    7:  ('SecondRoom',   '#E8B8E0', 'Snd'),
    8:  ('GuestRoom',    '#A8C8E8', 'Gst'),
    9:  ('Balcony',      '#D0D0D0', 'Bal'),
    10: ('Entrance',     '#B8B8B8', 'Ent'),
    11: ('Storage',      '#A0A0A0', 'Stg'),
    12: ('Wall-in',      '#888888', 'Wal'),
}

# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------
def load_rplan(path=None):
    if path is None:
        path = DEFAULT_RPLAN_MAT
    if not os.path.exists(path):
        raise FileNotFoundError(f'RPLAN corpus not found at {path}. Request data.mat from the RPLAN authors '
                                '(Wu et al. 2019) and set RPLAN_MAT=/path/to/data.mat; the derived caches '
                                'rplan_dkl_full.npz / rplan_modularity.npz are shipped and suffice for all figures.')
    d = sio.loadmat(path)
    return d['data']

def get_plan(arr, i):
    return arr[i, 0][0, 0]

# ---------------------------------------------------------------------------
# Graph extraction from one RPLAN record
# ---------------------------------------------------------------------------
def adjacency_from_plan(plan):
    """Build symmetric 0/1 adjacency matrix from an RPLAN plan.

    Uses every entry in rEdge (which encodes both wall-adjacent and
    door-passage room pairs). Filters self-loops and out-of-range indices.
    Returns (A, K) where K is number of rooms.
    """
    K = len(plan['rType'].flatten())
    A = np.zeros((K, K))
    for e in plan['rEdge']:
        i, j = int(e[0]), int(e[1])
        if 0 <= i < K and 0 <= j < K and i != j:
            A[i, j] = A[j, i] = 1.0
    return A, K

# ---------------------------------------------------------------------------
# SR + D_KL  (verbatim from manuscript notebook, see cell 16)
# ---------------------------------------------------------------------------
def successor_representation(A, eta=0.80):
    """SR-blurred transition matrix P_hat = (1 - eta) * (I - eta P)^-1 @ P."""
    n = A.shape[0]
    deg = A.sum(1, keepdims=True)
    if (deg == 0).any():
        return None, None, None  # disconnected node => undefined
    P = A / deg
    I = np.eye(n)
    try:
        Phat = (1 - eta) * np.linalg.inv(I - eta * P) @ P
    except np.linalg.LinAlgError:
        return None, None, None
    return P, Phat, deg.flatten()

def d_kl(A, eta=0.80):
    """Stationary-weighted D_KL(P || P_hat). Returns NaN on degenerate graphs."""
    out = successor_representation(A, eta)
    if out[0] is None:
        return np.nan
    P, Phat, deg = out
    if deg.sum() == 0:
        return np.nan
    pi = deg / deg.sum()
    # Match the manuscript convention exactly (with eps for safety on zeros)
    val = (pi[:, None] * P * (np.log(P + 1e-12) - np.log(Phat + 1e-12))).sum()
    return float(val)

# ---------------------------------------------------------------------------
# Per-plan summary
# ---------------------------------------------------------------------------
def plan_summary(plan, eta=0.80):
    A, K = adjacency_from_plan(plan)
    # Skip plans where any room is isolated (would break SR)
    if K == 0 or (A.sum(1) == 0).any():
        return dict(n_rooms=K, n_edges=int(A.sum()/2), d_kl=np.nan, connected=False)
    n_edges = int(A.sum() // 2)
    return dict(
        n_rooms=K,
        n_edges=n_edges,
        d_kl=d_kl(A, eta=eta),
        connected=True,
    )


# ---------------------------------------------------------------------------
# Corpus reduction (writes data/rplan/rplan_dkl_full.npz)
# ---------------------------------------------------------------------------
ETAS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
OUTPUT_NPZ = os.path.join(_PACKAGE_ROOT, 'data', 'rplan', 'rplan_dkl_full.npz')


def reduce_corpus(rplan_arr=None, etas=ETAS, verbose=True):
    """Compute (n_rooms, n_edges, d_kl(eta_k)) for every plan in the RPLAN
    corpus and return a (n_plans, 2 + len(etas)) float64 array matching the
    schema of data/rplan/rplan_dkl_full.npz.

    Plans whose adjacency has any isolated room are marked NaN for d_kl
    (consistent with d_kl() returning NaN on degenerate graphs).
    """
    if rplan_arr is None:
        rplan_arr = load_rplan()
    n = len(rplan_arr)
    n_cols = 2 + len(etas)
    out = np.full((n, n_cols), np.nan, dtype=np.float64)
    for i in range(n):
        plan = get_plan(rplan_arr, i)
        A, K = adjacency_from_plan(plan)
        n_edges = int(A.sum() // 2)
        out[i, 0] = K
        out[i, 1] = n_edges
        # Skip plans with isolated rooms; d_kl stays NaN
        if K > 0 and not (A.sum(1) == 0).any():
            for k, eta in enumerate(etas):
                out[i, 2 + k] = d_kl(A, eta=eta)
        if verbose and (i + 1) % 5000 == 0:
            print(f'  reduced {i+1}/{n} plans', flush=True)
    return out


if __name__ == '__main__':
    import sys, time
    t0 = time.time()
    print(f'rplan_pipeline.py: reducing the RPLAN corpus to {OUTPUT_NPZ}')
    print(f'  loading {DEFAULT_RPLAN_MAT} ...', flush=True)
    arr = load_rplan()
    print(f'  loaded {len(arr)} plans', flush=True)
    print(f'  computing d_kl over {len(ETAS)} etas: {ETAS}', flush=True)
    results = reduce_corpus(arr, etas=ETAS, verbose=True)
    col_names = np.array(['n_rooms', 'n_edges']
                          + [f'd_kl_eta{e}' for e in ETAS], dtype='<U12')
    os.makedirs(os.path.dirname(OUTPUT_NPZ), exist_ok=True)
    np.savez(OUTPUT_NPZ,
              results=results,
              etas=np.asarray(ETAS, dtype=np.float64),
              col_names=col_names)
    print(f'  wrote {OUTPUT_NPZ}  '
          f'({results.shape[0]} plans, {time.time()-t0:.1f}s)',
          flush=True)
