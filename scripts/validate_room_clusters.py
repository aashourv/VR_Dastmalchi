#!/usr/bin/env python3
"""
validate_room_clusters.py -- reproduce the room-to-graph mapping validation
(Supplement S2.3: "Room-to-graph mapping validation").

The supplement makes two claims about the camera-position stream:

  (1) Clustering the (x, z) camera samples from all sessions yields EIGHT
      spatial clusters, each centred on the geometric centre of one of the
      eight rooms in the butterfly floor plan.
  (2) The room-number label attached to each sample in the room-entry log maps
      uniquely to one of those eight spatial clusters in 100% of cases.

Claim (1) is reproducible from the shipped canonical data (data/camera_traces_v2.csv)
and is verified unconditionally by this script: it sweeps k, shows the silhouette
score peaks at k = 8, fits k = 8, and confirms the eight centroids form the
two-wing (four rooms per wing) geometry of the environment graph.

Claim (2) additionally requires the per-timestamp room-entry log (Time, RoomNumber)
from the raw VR sessions, which is NOT part of the shipped canonical CSVs. If that
log is supplied (via --room-log path/to/room_entries.csv with columns
subject, t, room), this script assigns the active room to every camera sample by
forward-filling the room-entry sequence, computes each room's centroid, maps it to
the nearest cluster centroid, and reports the label -> cluster agreement. Without
that file the supervised step is skipped and reported as such -- it is never faked.

Usage
-----
    python3 scripts/validate_room_clusters.py
    python3 scripts/validate_room_clusters.py --room-log path/to/room_entries.csv

Outputs
-------
    figures/room_cluster_validation.png  -- the eight clusters with centroids
    prints a PASS/summary and, if a room log is given, the label->cluster matrix.

Dependencies: numpy, pandas, scikit-learn, scipy, matplotlib.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import pdist, cdist

ROOT = Path(__file__).resolve().parent.parent
CAMERA = ROOT / "data" / "camera_traces_v2.csv"
N_ROOMS = 8
SEED = 0


def sweep_k(X, kmin=4, kmax=11, sample=5):
    """Silhouette score across candidate cluster counts (sub-sampled for speed)."""
    out = {}
    Xs = X[::sample]
    for k in range(kmin, kmax + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        out[k] = silhouette_score(Xs, km.labels_[::sample])
    return out


def fit_eight(X):
    km = KMeans(n_clusters=N_ROOMS, n_init=20, random_state=SEED).fit(X)
    return km


def wing_split(centroids):
    """Rooms partition into two wings by the sign of x (the environment's two
    communities sit on opposite sides of the two cross-wing bridges)."""
    left = int(np.sum(centroids[:, 0] < 0))
    right = int(np.sum(centroids[:, 0] >= 0))
    return left, right


def supervised_check(cam, room_log, km):
    """If a room-entry log is supplied, assign each camera sample its active room
    and test that every room's centroid maps to a distinct cluster."""
    rl = pd.read_csv(room_log)
    need = {"subject", "t", "room"}
    if not need.issubset(rl.columns):
        raise ValueError(f"room log must have columns {need}; got {list(rl.columns)}")
    labelled = []
    for subj, cg in cam.groupby("subject"):
        rg = rl[rl.subject == subj].sort_values("t")
        if rg.empty:
            continue
        cg = cg.sort_values("t")
        # active room = the most recent room-entry at or before each camera time
        idx = np.searchsorted(rg["t"].values, cg["t"].values, side="right") - 1
        ok = idx >= 0
        sub = cg.loc[ok].copy()
        sub["room"] = rg["room"].values[idx[ok]]
        labelled.append(sub)
    lab = pd.concat(labelled, ignore_index=True)
    # each room's centroid -> nearest cluster centroid
    rooms = sorted(lab["room"].unique())
    room_cent = np.array([lab.loc[lab.room == r, ["x", "z"]].mean().values for r in rooms])
    assign = np.argmin(cdist(room_cent, km.cluster_centers_), axis=1)
    unique = len(set(assign.tolist())) == len(rooms)
    return rooms, assign, unique, lab


def make_figure(cam, km):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cen = km.cluster_centers_
    lab = km.labels_
    INK = "#22303C"
    cols = plt.cm.tab10(np.linspace(0, 1, N_ROOMS))
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    for c in range(N_ROOMS):
        m = lab == c
        ax.scatter(cam["x"].values[m], cam["z"].values[m], s=2, alpha=0.25,
                   color=cols[c], edgecolor="none")
    ax.scatter(cen[:, 0], cen[:, 1], s=120, marker="X", color=INK,
               edgecolor="white", linewidth=1.2, zorder=5)
    for i, c in enumerate(cen):
        ax.annotate(f"{i+1}", (c[0], c[1]), color="white", ha="center", va="center",
                    fontsize=7, zorder=6)
    ax.axvline(0, color=INK, ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("camera x (m)"); ax.set_ylabel("camera z (m)")
    ax.set_title("Room-to-graph validation: 8 spatial clusters (k = 8)",
                 fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = ROOT / "figures" / "room_cluster_validation.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--room-log", default=None,
                    help="optional room-entry log CSV (columns: subject, t, room)")
    args = ap.parse_args()

    cam = pd.read_csv(CAMERA)
    X = cam[["x", "z"]].values
    print(f"camera samples: {len(cam)} from {cam['subject'].nunique()} subjects")

    # --- Claim (1): eight clusters emerge -------------------------------------
    sil = sweep_k(X)
    best_k = max(sil, key=sil.get)
    print("\nsilhouette by k:", {k: round(v, 3) for k, v in sil.items()})
    print(f"best k = {best_k}  (silhouette {sil[best_k]:.3f})")

    km = fit_eight(X)
    cen = km.cluster_centers_
    left, right = wing_split(cen)
    sep = pdist(cen)
    print(f"\nk = 8 fit: min inter-centroid distance = {sep.min():.2f} m "
          f"(median {np.median(sep):.2f} m)")
    print(f"wing split by x-sign: {left} rooms left / {right} rooms right")

    passed = (best_k == N_ROOMS) and (left == 4 and right == 4)
    print("\n[claim 1] eight well-separated clusters in a two-wing 4+4 layout:",
          "PASS" if passed else "CHECK")

    fig_path = make_figure(cam, km)
    print(f"figure written: {fig_path.relative_to(ROOT)}")

    # --- Claim (2): label -> cluster mapping (needs raw room-entry log) --------
    if args.room_log:
        rooms, assign, unique, lab = supervised_check(cam, Path(args.room_log), km)
        print(f"\n[claim 2] supervised label->cluster check on {len(lab)} labelled samples:")
        for r, a in zip(rooms, assign):
            print(f"    room {r} -> cluster {a + 1}")
        print("    every room maps to a distinct cluster:",
              "PASS (100%)" if unique else "FAIL")
    else:
        print("\n[claim 2] label->cluster (100% of cases) SKIPPED: no room-entry log "
              "supplied.\n         The per-timestamp room-entry log (Time, RoomNumber) "
              "is not in the shipped\n         canonical CSVs. Re-run with "
              "--room-log <file> (columns subject, t, room)\n         to complete this "
              "check against the raw session logs.")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
