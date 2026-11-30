"""
Figure 6 — integrated mechanistic decomposition, n=35 rebuild.

Change from the prior version:
  - DROPPED the motor-decomposition panel (old panel c). With the corrected
    n=35 data the motor component is not statistically distinguishable from
    zero (n_obj covariate: 5.8%, 95% CI [-10.5%, +34.6%]); it is demoted to a
    supplementary robustness subsection + table, not a main-text panel.
  - Re-laid-out as a clean 2x2: a,b on top / d,e on bottom.
    (Old panel labels d,e are kept as c,d here for a contiguous a-d sequence.)

Panels:
  a  cross-wing exploration vs. within-wing learning slope (per subject)
  b  fast vs. slow learner exploration profiles (median split, Structured)
  c  architect's cognitive load map (butterfly graph, canonical Fig-1 layout)
  d  per-edge SR surprisal vs. empirical edge time

Reads the rebuilt n=35 CSVs in figdata/. Self-contained.
"""
from __future__ import annotations
import os
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_values import s as _v, f as _vf, vchk as _vc
from nhb_style import COL_S, COL_U, COL_BRIDGE, COL_WITHIN, SURP_CMAP
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.image import imread
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy import stats

# Resolve paths relative to this file (env-var overrides honored).
_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_HERE)
DATA = os.environ.get('NHB_DATA_DIR', os.path.join(_PACKAGE_ROOT, 'data'))
OUT  = os.environ.get('NHB_FIG_DIR',  os.path.join(_PACKAGE_ROOT, 'figures'))
FIG_DIR = OUT
os.makedirs(OUT, exist_ok=True)

# colour scheme shared with every other figure (scripts/nhb_style.py)
C_STR = COL_S       # Structured
C_UNS = COL_U       # Unstructured
C_LOW = COL_WITHIN  # within-wing edges (grey)
C_HI  = plt.get_cmap(SURP_CMAP)(0.92)   # cross-wing bridges: top of the shared surprisal ramp
C_GREY_BOX = "#BDBDBD"                   # neutral box fill for the within-Structured split

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 110,
})


# ---------------------------------------------------------------------------
# Data prep — mirrors analysis_1 and analysis_3 from analysis_pipeline.py
# ---------------------------------------------------------------------------
def individual_differences():
    df = pd.read_csv(os.path.join(DATA, "long_events_wing_v2.csv"))
    df = df.dropna(subset=["log_time", "wing_trial", "condition"])
    rows = []
    for sub, g in df.groupby("subject"):
        if len(g) < 2:
            continue
        x = g["wing_trial"].values.astype(float)
        y = g["log_time"].values.astype(float)
        if np.std(x) == 0:
            continue
        slope, intercept, *_ = stats.linregress(x, y)
        prev = g["prev_wing"].fillna("").astype(str).values
        cur = g["wing"].values
        n_switch = int(np.sum((prev != "") & (prev != cur)))
        rows.append(dict(subject=sub, condition=g["condition"].iloc[0],
                         slope=slope, cross_wing_count=n_switch,
                         n_fires=len(g)))
    out = pd.DataFrame(rows)
    str_df = out[out["condition"] == "Structured"]
    uns_df = out[out["condition"] == "Unstructured"]
    r_s, p_s = stats.pearsonr(str_df["cross_wing_count"], str_df["slope"])
    r_u, p_u = stats.pearsonr(uns_df["cross_wing_count"], uns_df["slope"])
    med = str_df["slope"].median()
    fast = str_df[str_df["slope"] < med]
    slow = str_df[str_df["slope"] >= med]
    t, p_fs = stats.ttest_ind(fast["cross_wing_count"], slow["cross_wing_count"],
                              equal_var=False)
    d_fs = ((fast["cross_wing_count"].mean() - slow["cross_wing_count"].mean())
            / np.sqrt((fast["cross_wing_count"].var()
                       + slow["cross_wing_count"].var()) / 2))
    return dict(str_df=str_df, uns_df=uns_df, r_str=r_s, p_str=p_s,
                r_uns=r_u, p_uns=p_u, fast=fast, slow=slow,
                t_fs=t, p_fs=p_fs, d_fs=d_fs)


def architects_map():
    df = pd.read_csv(os.path.join(DATA, "fire_level_surprisal_v2.csv"))
    df = df.dropna(subset=["log_time", "lynn_surprisal", "prev_room", "room_num"])
    rows = []
    for (i, j), g in df.groupby(["prev_room", "room_num"]):
        if len(g) < 3:
            continue
        rows.append(dict(from_room=int(i), to_room=int(j), n_obs=len(g),
                         edge_surprisal=g["lynn_surprisal"].mean(),
                         edge_mean_time_s=np.exp(g["log_time"].mean())))
    edges = pd.DataFrame(rows).sort_values("edge_surprisal").reset_index(drop=True)
    r, p = stats.pearsonr(edges["edge_surprisal"], edges["edge_mean_time_s"])
    return edges, dict(r=r, p=p, n=len(edges))


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def make_figure_6():
    ind = individual_differences()
    edges, edge_stats = architects_map()

    fig = plt.figure(figsize=(11.0, 9.0))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.30,
                          left=0.085, right=0.965, top=0.945, bottom=0.075)

    # ----- Panel A: exploration vs within-wing slope ----------------------
    ax = fig.add_subplot(gs[0, 0])
    str_d, uns_d = ind["str_df"], ind["uns_df"]
    r_str_s = _vc('IndRStruc', ind['r_str'], 'Fig 3a Structured r')
    r_uns_s = _vc('IndRUnstruc', ind['r_uns'], 'Fig 3a Unstructured r')
    ax.scatter(uns_d["cross_wing_count"], uns_d["slope"], s=70, c=C_UNS,
               edgecolor="white", linewidth=0.7, alpha=0.85,
               label=f"Unstructured  $r$ = {r_uns_s}")
    ax.scatter(str_d["cross_wing_count"], str_d["slope"], s=80, c=C_STR,
               edgecolor="white", linewidth=0.7, alpha=0.95,
               label=f"Structured  $r$ = {r_str_s}")
    for d, c in [(str_d, C_STR), (uns_d, C_UNS)]:
        if len(d) >= 3:
            x = d["cross_wing_count"].values.astype(float)
            y = d["slope"].values.astype(float)
            sl, ic, *_ = stats.linregress(x, y)
            xs = np.array([x.min(), x.max()])
            ax.plot(xs, sl * xs + ic, "--", color=c, lw=1.5, alpha=0.8)
    ax.axhline(0, color="black", lw=0.5, alpha=0.4)
    ax.set_xlabel("Cross-wing transitions per subject")
    ax.set_ylabel("Within-wing learning slope\n(log time vs. wing trial)")
    ax.set_title("a   Exploration tracks within-wing learning",
                 loc="left", fontweight="bold")
    # Extend the y-range so no point sits on the axis edge, and put the legend
    # in the added headroom above the data so it cannot cover any point.
    _ys = np.concatenate([str_d["slope"].values, uns_d["slope"].values])
    _lo, _hi = float(_ys.min()), float(_ys.max())
    _pad = 0.12 * (_hi - _lo)
    ax.set_ylim(_lo - _pad, _hi + 0.45 * (_hi - _lo))
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2,
              columnspacing=1.2, handletextpad=0.3)

    # ----- Panel B: fast vs slow learners ---------------------------------
    ax = fig.add_subplot(gs[0, 1])
    fast, slow = ind["fast"], ind["slow"]
    bp = ax.boxplot([fast["cross_wing_count"].values,
                     slow["cross_wing_count"].values],
                    positions=[0, 1], widths=0.55, patch_artist=True,
                    medianprops=dict(color="black"),
                    showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor(C_GREY_BOX)   # neutral: a within-Structured split
        patch.set_alpha(0.85)
    rng = np.random.default_rng(7)
    for i, g in enumerate([fast, slow]):
        x = rng.normal(i, 0.06, len(g))
        ax.scatter(x, g["cross_wing_count"], s=40, c="black", alpha=0.6, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Fast learners\n(n={len(fast)})",
                        f"Slow learners\n(n={len(slow)})"])
    ax.set_ylabel("Cross-wing transitions")
    ax.set_title("b   Cross-wing transitions by learning speed (Structured)",
                 loc="left", fontweight="bold")
    delta = fast["cross_wing_count"].mean() - slow["cross_wing_count"].mean()
    delta_s = _vc('IndCrossDiff', delta, 'Fig 3b fast-slow difference')
    d_s = _vc('IndCohenD', ind['d_fs'], "Fig 3b Cohen's d")
    p_s = _vc('IndFastSlowP', ind['p_fs'], 'Fig 3b Welch p')
    _vc('IndNStruc', len(fast) + len(slow), 'Fig 3b Structured n')
    # Determine an annotation position that does not collide with any data point.
    # Data span both x-positions (0 and 1) and roughly y in [1, 17].
    # Place the annotation in the empty corridor between the two boxplots,
    # centred horizontally at x = 0.5 and placed at the top of the data range.
    all_y = np.concatenate([fast["cross_wing_count"].values,
                              slow["cross_wing_count"].values])
    y_max = float(all_y.max())
    y_min = float(all_y.min())
    # extend ylim to make headroom for the annotation
    pad = 0.18 * (y_max - y_min)
    ax.set_ylim(max(0, y_min - 0.10*(y_max - y_min)), y_max + pad + 1.5)
    ax.text(0.5, y_max + pad - 0.4,
              f"$\\Delta$ = {delta_s}    Cohen's $d$ = {d_s}    $p$ = {p_s}",
              ha="center", va="center", fontsize=8.5,
              bbox=dict(facecolor="white", edgecolor="0.8",
                          boxstyle="round,pad=0.3"))

    # ----- Panel C: architect's cognitive load map ------------------------
    # Overlay the 8-room adjacency graph on the actual VR floor-plan image,
    # with each edge's colour and width encoding per-edge SR-blurred surprisal
    # -log P_hat(j | i) at eta = 0.80. Three distinct surprisal values:
    #   1.584 nats   interior pairs R1-R2 and R7-R8
    #   1.697 nats   within-wing bulk (10 edges)
    #   1.926 nats   cross-wing bridges R4-R5 and R3-R6
    # Colormap: gold -> orange -> deep red (warm sequential, all three tiers
    # remain saturated against the gray floor-plan background).
    ax = fig.add_subplot(gs[1, 0])

    # Per-edge surprisal — these are the canonical values reported in
    # TRUTH_SOURCE.json (matches data/A_v2.npy at eta=0.80).
    # Computed from the adjacency matrix, not typed. These values used to be
    # hard-coded constants, which is how the bridge label drifted from the text.
    _A = np.load(os.path.join(DATA, 'A_v2.npy')).astype(float)
    _P = _A / _A.sum(1, keepdims=True)
    _Ph = (1 - 0.80) * _P @ np.linalg.inv(np.eye(len(_P)) - 0.80 * _P)
    _S = -np.log(_Ph)
    _S = np.where(np.abs(_S - _S.T) < 1e-9, (_S + _S.T) / 2, _S)
    edge_surp = {}
    edges_with_surprisal = []
    for _i in range(8):
        for _j in range(_i + 1, 8):
            if _A[_i, _j] > 0:
                _v_ = float(round((_S[_i, _j] + _S[_j, _i]) / 2, 6))
                edge_surp[(_i + 1, _j + 1)] = _v_
                edge_surp[(_j + 1, _i + 1)] = _v_
                edges_with_surprisal.append((_i + 1, _j + 1, _v_))

    # Room centroids in floor-plan-image pixel coordinates (W=1249, H=952).
    # y=0 is at the top of the image so we use ylim with the y axis flipped.
    W_PX, H_PX = 1249, 952
    ROOM_POS = {
        4: (315,  120),   # Wing A top
        5: (920,  120),   # Wing B top
        1: (135,  476),   # Wing A outer middle
        2: (435,  476),   # Wing A inner middle
        7: (800,  476),   # Wing B inner middle
        8: (1100, 476),   # Wing B outer middle
        3: (335,  820),   # Wing A bottom
        6: (920,  820),   # Wing B bottom
    }

    # Background: the actual VR floor plan
    img = imread(os.path.join(FIG_DIR, 'building_schematic.png'))
    ax.imshow(img, extent=[0, W_PX, H_PX, 0], aspect='equal', zorder=1)
    ax.set_xlim(-30, W_PX + 30)
    ax.set_ylim(H_PX + 110, -90)

    # Shared surprisal ramp (nhb_style.SURP_CMAP, same as Box 1c / Fig 1d / Fig 5d).
    # The pale-yellow tail is excluded so the lowest tier stays visible on the plan.
    _base = plt.get_cmap(SURP_CMAP)
    cmap_warm = LinearSegmentedColormap.from_list(
        'surp_trunc', _base(np.linspace(0.35, 1.0, 256)))
    norm = Normalize(vmin=1.55, vmax=1.95)

    # Pass 1: dashed light-grey adjacency lines underneath (Supp Fig S11 k-n style)
    for u, v, _ in edges_with_surprisal:
        x0, y0 = ROOM_POS[u]; x1, y1 = ROOM_POS[v]
        ax.plot([x0, x1], [y0, y1], color='#7A7A7A', linewidth=0.9,
                linestyle='--', alpha=0.55, zorder=2)

    # Pass 2: solid colour-encoded edges; width also encodes surprisal
    for u, v, s in edges_with_surprisal:
        x0, y0 = ROOM_POS[u]; x1, y1 = ROOM_POS[v]
        col = cmap_warm(norm(s))
        lw = 2.6 + 2.4 * (s - 1.55) / (1.95 - 1.55)
        ax.plot([x0, x1], [y0, y1], color=col, linewidth=lw,
                solid_capstyle='round', alpha=0.92, zorder=3)

    # Pass 3: nodes
    for nid, (x, y) in ROOM_POS.items():
        face = "#CFE2F0" if nid <= 4 else "#F5DBC7"
        edge = C_STR if nid <= 4 else C_UNS
        ax.scatter(x, y, s=620, c=face, edgecolor=edge,
                   linewidth=1.8, zorder=5)
        ax.text(x, y, f'R{nid}', ha='center', va='center',
                fontsize=9, fontweight='bold', zorder=6, color='#1A1A1A')

    # Pass 4: numeric labels at the three distinct surprisal values
    def _mid(u, v, dx=0, dy=0):
        x0, y0 = ROOM_POS[u]; x1, y1 = ROOM_POS[v]
        return ((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy)

    lbl_style = dict(fontsize=7.5, fontweight='bold', ha='center', va='center',
                     zorder=7,
                     bbox=dict(boxstyle='round,pad=0.22',
                               facecolor='white', edgecolor='#888888',
                               linewidth=0.5, alpha=0.92))
    x, y = _mid(1, 2, dx=0, dy=-30)
    ax.text(x, y, f"{_vc('SurpWithinLo', edge_surp[(1, 2)], 'load map')} nats",
            color=cmap_warm(norm(_vf('SurpWithinLo'))), **lbl_style)
    x, y = _mid(5, 8, dx=20, dy=-25)
    ax.text(x, y, f"{_vc('SurpWithinHi', edge_surp[(5, 8)], 'load map')} nats",
            color=cmap_warm(norm(_vf('SurpWithinHi'))), **lbl_style)
    # Both cross-wing bridges carry the same label (R4-R5 above, R3-R6 below)
    x, y = _mid(4, 5, dx=0, dy=-32)
    ax.text(x, y, f"{_vc('SurpCrossShort', edge_surp[(4, 5)], 'load map')} nats",
            color=cmap_warm(norm(_vf('SurpCrossShort'))), **lbl_style)
    x, y = _mid(3, 6, dx=0, dy=+34)
    ax.text(x, y, f"{_vc('SurpCrossShort', edge_surp[(3, 6)], 'load map')} nats",
            color=cmap_warm(norm(_vf('SurpCrossShort'))), **lbl_style)

    # Wing labels above
    ax.text(330, -45, 'Wing A', color=C_STR, fontweight='bold',
            fontsize=10, ha='center', va='bottom')
    ax.text(920, -45, 'Wing B', color=C_UNS, fontweight='bold',
            fontsize=10, ha='center', va='bottom')

    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("c   Architect's cognitive load map",
                 loc="left", fontweight="bold")

    # Vertical colorbar outside the panel on the right (clean separation
    # from the floor-plan content; slightly narrows panel c but keeps the
    # colorbar legible at small print sizes).
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='3.5%', pad=0.15)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap_warm),
                      cax=cax)
    cb.set_label(r'Edge surprisal $= -\ln\hat{P}_{ij}$  (nats)',
                 fontsize=8)
    cb.ax.tick_params(labelsize=7)
    # Ticks and labels come from the computed edge surprisals and the emitted
    # display strings, so the colourbar cannot drift from the map or the text.
    _ticks = sorted(set(round(v, 3) for v in edge_surp.values()))
    cb.set_ticks(_ticks)
    cb.set_ticklabels([_vc('SurpWithinLo', _ticks[0], 'colourbar low'),
                       _vc('SurpWithinHi', _ticks[1], 'colourbar mid'),
                       _vc('SurpCrossShort', _ticks[-1], 'colourbar high')])

    # ----- Panel D: per-edge median time, split by condition ---------------
    ax = fig.add_subplot(gs[1, 1])
    # Compute per-edge per-condition median time. Use the same data used for
    # the manuscript's per-edge inference.
    import numpy as _np
    from scipy.sparse.csgraph import shortest_path as _sp
    A_local = np.load(os.path.join(DATA, "A_v2.npy"))
    P_local = A_local / A_local.sum(axis=1, keepdims=True)
    P_hat_local = (1 - 0.80) * P_local @ _np.linalg.inv(_np.eye(8) - 0.80 * P_local)
    S_local = 0.5 * (-_np.log(P_hat_local) + -_np.log(P_hat_local).T)
    # Round to restore the graph's exact surprisal ties (np.linalg.inv breaks
    # them at 1e-16), so the per-edge Spearman ranks are reproducible.
    S_local = _np.round(S_local, 6)
    D_local = _sp(A_local, directed=False, unweighted=True).astype(int)

    df_local = pd.read_csv(os.path.join(DATA, "fires_corrected.csv"))
    df_local['dist'] = [D_local[i-1, j-1]
                          for i, j in zip(df_local.prev_room_immed, df_local.fire_room)]
    df_local = df_local[(df_local['dist'] == 1) & df_local['time_C'].notna() &
                          (df_local['time_C'] >= 0.5) & (df_local['time_C'] <= 30)].copy()

    per_edge_rows = []
    for i in range(8):
        for j in range(i+1, 8):
            if A_local[i, j] == 0: continue
            for cond in ['Structured', 'Unstructured']:
                sub = df_local[(df_local.condition == cond) &
                                  (((df_local.prev_room_immed == i+1) & (df_local.fire_room == j+1)) |
                                   ((df_local.prev_room_immed == j+1) & (df_local.fire_room == i+1)))]
                if len(sub) >= 3:
                    per_edge_rows.append({
                        'cross': (i+1 <= 4) != (j+1 <= 4),
                        'surprisal': S_local[i, j],
                        'condition': cond,
                        'median_time': sub.time_C.median()})
    ed_local = pd.DataFrame(per_edge_rows)

    for cond, col in [('Structured', C_STR), ('Unstructured', C_UNS)]:
        sub = ed_local[ed_local.condition == cond]
        within = sub[~sub['cross']]
        cross = sub[sub['cross']]
        ax.scatter(within['surprisal'], within['median_time'], s=70, color=col,
                    alpha=0.75, edgecolor='white', linewidth=0.7,
                    label=f'{cond} within-wing', zorder=3)
        ax.scatter(cross['surprisal'], cross['median_time'], s=130, color=col,
                    marker='D', alpha=0.95, edgecolor=C_HI, linewidth=1.6,
                    label=f'{cond} bridge', zorder=4)
        if len(sub) >= 3:
            x_v = sub['surprisal'].values
            y_v = sub['median_time'].values
            # dashed line = ordinary least-squares fit through the 12 edge points
            sl, ic, _, _, _ = stats.linregress(x_v, y_v)
            xs = _np.linspace(x_v.min(), x_v.max(), 50)
            ax.plot(xs, ic + sl * xs, '--', color=col, lw=1.5, alpha=0.7, zorder=2)
            rs_, _p_ = stats.spearmanr(x_v, y_v)
            tag = 'Struc' if cond == 'Structured' else 'Unstruc'
            rs_s = _vc(f'PerEdge{tag}Rs', rs_, f'Fig 3d {cond} per-edge r_s')
            ax.text(0.03, 0.97 - 0.065 * (cond == 'Unstructured'),
                    f'{cond}: $r_s$ = {rs_s} ({len(sub)} edges)',
                    transform=ax.transAxes, color=col, fontsize=8.5,
                    fontweight='bold', ha='left', va='top')
    ax.plot([], [], '--', color='0.4', lw=1.5,
            label='Dashed: OLS fit, 12 edge points')
    ax.set_xlabel('Edge surprisal (nats)')
    ax.set_ylabel('Per-edge median time to extinguish (s)')
    ax.set_title(r'$\bf{d}$   Per-edge prediction by condition',
                  loc='left', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8, frameon=False, bbox_to_anchor=(1.0, 0.86))
    ax.set_ylim(0, 9.5)

    fig.savefig(os.path.join(OUT, "NHB_Fig3.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "NHB_Fig3.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # echo the numbers that go into the manuscript / caption
    print("Figure 6 rebuilt (2x2, motor panel dropped). Numbers:")
    print(f"  a  Structured r={ind['r_str']:+.3f} (p={ind['p_str']:.3f}); "
          f"Unstructured r={ind['r_uns']:+.3f} (p={ind['p_uns']:.3f})")
    print(f"  b  fast n={len(ind['fast'])} slow n={len(ind['slow'])}; "
          f"d={ind['d_fs']:+.2f}, p={ind['p_fs']:.3f}")
    print(f"  d  edge surprisal<->time r={edge_stats['r']:+.3f}, "
          f"p={edge_stats['p']:.3f}, n={edge_stats['n']} edges")
    return ind, edges, edge_stats


if __name__ == "__main__":
    make_figure_6()
