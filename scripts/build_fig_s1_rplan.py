"""
Supplementary Figure S1 builder (NHB_FigS1.pdf/png): the RPLAN architectural
benchmark. Formerly scripts/build_fig_s11_rplan.py; renamed so the script name
matches the figure it writes.

Anatomy:
  a  D_KL(P || P_hat) histogram at eta=0.80 across the RPLAN plans, with the VR
     D_KL marked and the count of plans at or above it.
  b  D_KL vs room count, with median and IQR by k.
  c-f  Four exemplar floor plans across the empirical D_KL ladder.
  g-j  Their adjacency graphs.
  k-n  Their SR-blurred graphs at eta=0.80.
  o  Newman modularity Q of the best 2-community partition across RPLAN
     (data/rplan/rplan_modularity.npz), with the VR wing partition Q marked.

Every printed number is read from values.json through fig_values (s / f) and
cross-checked against this script's own computation with vchk.

Source corpus: Wu et al. (2019) "Data-driven Interior Plan Generation for
Residential Buildings", SIGGRAPH Asia 2019.
"""
import os, sys, numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
from rplan_pipeline import load_rplan, get_plan, adjacency_from_plan, ROOM_TYPES
from fig_values import s, f, vchk
from nhb_style import COL_BRIDGE, COL_NEUTRAL
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# ---- Load full RPLAN D_KL results ----
NPZ_PATH = os.path.join(_PACKAGE_ROOT, 'data', 'rplan', 'rplan_dkl_full.npz')
Q_NPZ_PATH = os.path.join(_PACKAGE_ROOT, 'data', 'rplan', 'rplan_modularity.npz')
OUT_PDF  = os.path.join(_PACKAGE_ROOT, 'figures', 'NHB_FigS1.pdf')
OUT_PNG  = os.path.join(_PACKAGE_ROOT, 'figures', 'NHB_FigS1.png')

d = np.load(NPZ_PATH)
r = d['results']
etas = d['etas']
n_rooms = r[:, 0]
d_08 = r[:, 2 + 3]   # eta=0.80 is the 4th eta column
finite = np.isfinite(d_08)
d_08_f = d_08[finite]
n_rooms_f = n_rooms[finite]

EXEMPLARS = [(5325, 'c'), (598, 'd'), (117, 'e'), (1440, 'f')]
# Panels c-n draw four exemplar plans. The full corpus (data.mat) is not redistributed in the code
# repository, so those four records are also shipped in data/rplan/exemplar_plans.mat (written from
# data.mat with scipy.io.savemat; identical field contents). Use the corpus when present, else the excerpt.
import rplan_pipeline as _rp
if os.path.exists(_rp.DEFAULT_RPLAN_MAT):
    arr = load_rplan()
    def plan_at(idx): return plan_at(idx)
else:
    import scipy.io as _sio
    _EX = _sio.loadmat(os.path.join(_PACKAGE_ROOT, 'data', 'rplan', 'exemplar_plans.mat'))
    def plan_at(idx): return _EX[f'plan_{idx}'][0, 0]
EXEMPLAR_MACROS = {'c': 'ExemplarDklC', 'd': 'ExemplarDklD',
                   'e': 'ExemplarDklE', 'f': 'ExemplarDklF'}
VR_DKL = f('DklVR')          # raw value for positioning
VR_DKL_STR = s('DklVR')      # display string (0.618)
N_VALID_STR = f"{int(vchk('RplanNValid', finite.sum(), 'S1a n plans')):,}"

MS_BLUE = '#4a78b5'
MS_GOLD = '#e8a13c'
MS_RED  = '#c0392b'

# =================== FIGURE LAYOUT ===================
fig = plt.figure(figsize=(13.5, 13.5))
gs = fig.add_gridspec(
    nrows=4, ncols=4,
    height_ratios=[1.1, 1.0, 1.0, 1.0],
    hspace=0.55, wspace=0.30,
    left=0.06, right=0.98, top=0.96, bottom=0.08
)
# top row: a (histogram) | b (D_KL vs rooms) | o (modularity)
gs_top = gs[0, :].subgridspec(1, 3, width_ratios=[1.25, 1.0, 0.85], wspace=0.30)


def cell_title(ax, text):
    """Panel title anchored to the TOP OF THE GRID CELL (not the axes box), so
    titles line up across a row even when aspect='equal' shrinks the axes."""
    pos = ax.get_subplotspec().get_position(fig)
    fig.text(pos.x0, pos.y1 + 0.004, text, ha='left', va='bottom',
             fontweight='bold', fontsize=11)


# ---- panel a: histogram ----
ax_a = fig.add_subplot(gs_top[0, 0])
ax_a.hist(d_08_f, bins=60, color=MS_BLUE, alpha=0.78, edgecolor='white', linewidth=0.4)
median = float(np.median(d_08_f))
median_str = vchk('RplanMedian', median, 'S1a corpus median D_KL')
ax_a.axvline(median, color='k', linestyle='--', linewidth=1.4,
             label=f'Median = {median_str}')
ax_a.axvline(VR_DKL, color=MS_GOLD, linewidth=2.5,
             label=f'VR (8 rooms)\n$D_{{KL}}$ = {VR_DKL_STR}')
ylim = ax_a.get_ylim()
exemplar_dkls = []
for idx, tag in EXEMPLARS:
    dk = d_08[idx]
    exemplar_dkls.append(dk)
    ax_a.axvline(dk, color=MS_RED, linewidth=0.9, alpha=0.85)
    ax_a.text(dk, ylim[1]*0.92, tag, ha='center', va='bottom',
              color=MS_RED, fontsize=10, fontweight='bold')
# Plans at or above the VR value: whole corpus and the 8-room subset
n_above = vchk('RplanAboveCount', int((d_08_f >= VR_DKL).sum()), 'S1a plans >= VR')
is8 = finite & (n_rooms == 8)
n8_total = vchk('RplanEightRoomTotal', int(is8.sum()), 'S1a 8-room plans')
n8_above = vchk('RplanEightRoomAbove', int((d_08[is8] >= VR_DKL).sum()), 'S1a 8-room plans >= VR')
ax_a.text(VR_DKL + 0.012, 0.60,
          f'$\\geq$ VR: {int(n_above):,} of\n{N_VALID_STR} plans\n'
          f'({n8_above} of {int(n8_total):,}\n8-room plans)',
          transform=ax_a.get_xaxis_transform(), ha='left', va='top', fontsize=8.5,
          color=COL_NEUTRAL, linespacing=1.3)
ax_a.set_xlim(right=max(0.86, float(d_08_f.max()) + 0.02))
ax_a.set_xlabel(r'$D_{KL}(P\,\Vert\,\hat{P})$  at  $\eta=0.80$  (nats)')
ax_a.set_ylabel('Number of floor plans')
ax_a.set_title(f'a   Distribution across RPLAN (n = {N_VALID_STR} plans)',
               loc='left', fontweight='bold', fontsize=12)
ax_a.legend(loc='upper left', frameon=False, fontsize=9)
for sp in ['top', 'right']:
    ax_a.spines[sp].set_visible(False)

# ---- panel b: D_KL vs room count ----
ax_b = fig.add_subplot(gs_top[0, 1])
rng = np.random.default_rng(7)
n_show = 8000
idxs_finite = np.where(finite)[0]
sel = rng.choice(idxs_finite, size=min(n_show, idxs_finite.size), replace=False)
jitter = rng.uniform(-0.18, 0.18, size=sel.size)
ax_b.scatter(n_rooms[sel] + jitter, d_08[sel],
             s=8, color=MS_BLUE, alpha=0.18, edgecolor='none', rasterized=True)
ks = np.arange(int(n_rooms_f.min()), int(n_rooms_f.max()) + 1)
meds = np.array([np.median(d_08_f[n_rooms_f == k]) for k in ks])
q25  = np.array([np.percentile(d_08_f[n_rooms_f == k], 25) for k in ks])
q75  = np.array([np.percentile(d_08_f[n_rooms_f == k], 75) for k in ks])
ax_b.errorbar(ks, meds, yerr=[meds - q25, q75 - meds],
              fmt='o', color='k', ecolor='k', capsize=4, markersize=6, linewidth=1.5,
              label='Median ± IQR')
for (idx, tag), dk in zip(EXEMPLARS, exemplar_dkls):
    k = int(n_rooms[idx])
    ax_b.scatter([k], [dk], facecolor='none', edgecolor=MS_RED, s=120, linewidth=2, zorder=5)
    ax_b.text(k + 0.18, dk, tag, color=MS_RED, fontsize=10, fontweight='bold', va='center')
ax_b.scatter([8], [VR_DKL], marker='*', s=260, color=MS_GOLD, edgecolor='k',
             linewidth=0.6, zorder=6, label='Our VR (8 rooms)')
ax_b.set_xlabel('Number of rooms in plan')
ax_b.set_ylabel(r'$D_{KL}$ at $\eta=0.80$ (nats)')
ax_b.set_title(r'b   $D_{KL}$ scales with topology size',
               loc='left', fontweight='bold', fontsize=12)
ax_b.set_xticks(ks)
ax_b.legend(loc='lower right', frameon=False, fontsize=9)
for sp in ['top', 'right']:
    ax_b.spines[sp].set_visible(False)

# ---- panel o: Newman modularity across RPLAN ----
ax_o = fig.add_subplot(gs_top[0, 2])
qz = np.load(Q_NPZ_PATH)
qres = qz['results']
qcols = list(qz['col_names'])
Q_all = qres[:, qcols.index('Q')]
Q_fin = Q_all[np.isfinite(Q_all)]
vchk('RplanQNValid', Q_fin.size, 'S1o n plans with Q')
Q_VR = f('RplanQVR')
q_pct_str = vchk('RplanQPct', 100.0 * np.mean(Q_fin < Q_VR), 'S1o VR percentile')
q_med_str = vchk('RplanQMedian', float(np.median(Q_fin)), 'S1o corpus median Q')
ax_o.hist(Q_fin, bins=50, color=MS_BLUE, alpha=0.78, edgecolor='white', linewidth=0.4)
ax_o.axvline(np.median(Q_fin), color='k', linestyle='--', linewidth=1.4,
             label=f'Median $Q$ = {q_med_str}')
ax_o.axvline(Q_VR, color=MS_GOLD, linewidth=2.5,
             label=f'VR wing partition\n$Q$ = {s("RplanQVR")}')
ax_o.text(Q_VR - 0.01, 0.97, f'above {q_pct_str}%\nof plans', transform=ax_o.get_xaxis_transform(),
          ha='right', va='top', fontsize=8.5, color=COL_NEUTRAL)
ax_o.set_xlabel('Newman modularity $Q$ (best 2-community split)')
ax_o.set_ylabel('Number of floor plans')
ax_o.set_title('o   Modularity across RPLAN', loc='left', fontweight='bold', fontsize=12)
ax_o.legend(loc='upper right', frameon=False, fontsize=8.5, bbox_to_anchor=(1.0, 0.72))
for sp in ['top', 'right']:
    ax_o.spines[sp].set_visible(False)


# ============= floor plan / graph / SR helpers ==============
def draw_floor_plan(ax, plan, dkl_val, label_tag):
    dkl_str = vchk(EXEMPLAR_MACROS[label_tag], dkl_val, f'S1{label_tag} exemplar D_KL')
    rType = plan['rType'].flatten()
    rBoundary = plan['rBoundary']
    boundary = plan['boundary']
    K = len(rType)

    for k in range(K):
        verts = rBoundary[k, 0]
        info = ROOM_TYPES.get(int(rType[k]), ('?', '#CCC', '?'))
        ax.add_patch(MplPolygon(verts, closed=True, facecolor=info[1],
                                edgecolor='gray', linewidth=0.6, alpha=0.85))
        cx, cy = verts[:, 0].mean(), verts[:, 1].mean()
        ax.text(cx, cy, info[2], ha='center', va='center',
                fontsize=7.5, fontweight='bold', color='black',
                bbox=dict(boxstyle='circle,pad=0.18', facecolor='white',
                          edgecolor='gray', linewidth=0.5))
    bx, by = boundary[:, 0], boundary[:, 1]
    ax.plot(np.append(bx, bx[0]), np.append(by, by[0]), 'k-', linewidth=1.8)
    door_pts = boundary[boundary[:, 3] == 1]
    if len(door_pts):
        ax.scatter(door_pts[:, 0], door_pts[:, 1], s=22, color='#c0392b',
                   marker='s', edgecolor='k', linewidth=0.4, zorder=5)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.invert_yaxis()
    for s in ax.spines.values():
        s.set_visible(False)
    cell_title(ax, f'{label_tag}   Floor plan, $D_{{KL}}={dkl_str}$')


def _draw_plan_background(ax, plan, alpha_fill=0.30):
    """Light room polygons + bold outer boundary + front-door markers.
    Returns centroids array (K,2) for graph overlay."""
    rType = plan['rType'].flatten()
    rBoundary = plan['rBoundary']
    boundary = plan['boundary']
    K = len(rType)
    centroids = np.zeros((K, 2))
    for k in range(K):
        verts = rBoundary[k, 0]
        info = ROOM_TYPES.get(int(rType[k]), ('?', '#CCC', '?'))
        ax.add_patch(MplPolygon(verts, closed=True, facecolor=info[1],
                                edgecolor='gray', linewidth=0.6, alpha=alpha_fill))
        centroids[k] = verts[:, 0].mean(), verts[:, 1].mean()
    bx, by = boundary[:, 0], boundary[:, 1]
    ax.plot(np.append(bx, bx[0]), np.append(by, by[0]), 'k-', linewidth=1.8)
    door_pts = boundary[boundary[:, 3] == 1]
    if len(door_pts):
        ax.scatter(door_pts[:, 0], door_pts[:, 1], s=22, color='#c0392b',
                   marker='s', edgecolor='k', linewidth=0.4, zorder=6)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.invert_yaxis()
    for s in ax.spines.values():
        s.set_visible(False)
    return centroids


def _draw_nodes(ax, centroids, rType, K, node_size=420):
    """Draw labelled room nodes at centroid positions."""
    for k in range(K):
        info = ROOM_TYPES.get(int(rType[k]), ('?', '#CCC', '?'))
        ax.scatter(centroids[k, 0], centroids[k, 1], s=node_size,
                   facecolor=info[1], edgecolor='k', linewidth=1.0, zorder=10)
        ax.text(centroids[k, 0], centroids[k, 1], info[2],
                ha='center', va='center', fontsize=7, fontweight='bold',
                color='black', zorder=11)


def draw_adjacency_graph(ax, plan, label_tag):
    """Adjacency graph OVERLAID on the floor plan. Edges dashed grey
    (straight lines between centroids), like the user's reference figure."""
    A, K = adjacency_from_plan(plan)
    rType = plan['rType'].flatten()
    centroids = _draw_plan_background(ax, plan, alpha_fill=0.30)

    # Direct adjacency edges: dashed grey straight lines
    for i in range(K):
        for j in range(i + 1, K):
            if A[i, j] > 0:
                ax.plot([centroids[i, 0], centroids[j, 0]],
                        [centroids[i, 1], centroids[j, 1]],
                        linestyle='--', color='#555555', linewidth=1.6,
                        alpha=0.85, zorder=4)
    _draw_nodes(ax, centroids, rType, K)
    cell_title(ax, f'{label_tag}   Adjacency graph')
    return centroids


def _curved_path(p0, p1, curvature=0.25, n=40):
    """Quadratic-Bezier path between p0 and p1 with side-offset 'curvature'
    (fraction of segment length). Returns x, y arrays."""
    p0 = np.asarray(p0, dtype=float); p1 = np.asarray(p1, dtype=float)
    mid = 0.5 * (p0 + p1)
    d = p1 - p0
    L = np.hypot(*d)
    if L < 1e-9:
        return np.array([p0[0], p1[0]]), np.array([p0[1], p1[1]])
    # perpendicular unit
    perp = np.array([-d[1], d[0]]) / L
    ctrl = mid + perp * curvature * L
    t = np.linspace(0, 1, n)
    bx = (1 - t)**2 * p0[0] + 2 * (1 - t) * t * ctrl[0] + t**2 * p1[0]
    by = (1 - t)**2 * p0[1] + 2 * (1 - t) * t * ctrl[1] + t**2 * p1[1]
    return bx, by


def draw_sr_graph(ax, plan, label_tag, centroids):
    """SR-blurred graph OVERLAID on the floor plan. Direct adjacency edges
    stay dashed grey; SR phantom edges are SOLID CURVED GOLD with width
    scaled by P_hat magnitude."""
    A, K = adjacency_from_plan(plan)
    rType = plan['rType'].flatten()
    _draw_plan_background(ax, plan, alpha_fill=0.30)

    deg = A.sum(1, keepdims=True)
    P = A / deg
    eta = 0.80
    Phat = (1 - eta) * np.linalg.inv(np.eye(K) - eta * P) @ P
    Phat_sym = 0.5 * (Phat + Phat.T)

    # Build (i, j, w_norm) list ordered so thicker draws on top
    edges = []
    max_p = Phat_sym.max() if Phat_sym.max() > 0 else 1.0
    for i in range(K):
        for j in range(i + 1, K):
            w = Phat_sym[i, j] / max_p
            if w >= 0.02:
                edges.append((i, j, w))
    edges.sort(key=lambda e: e[2])  # ascending; thicker drawn last (on top)

    # 1) Direct adjacency edges: dashed grey straight (same as panel above)
    for i in range(K):
        for j in range(i + 1, K):
            if A[i, j] > 0:
                ax.plot([centroids[i, 0], centroids[j, 0]],
                        [centroids[i, 1], centroids[j, 1]],
                        linestyle='--', color='#555555', linewidth=1.4,
                        alpha=0.75, zorder=4)

    # 2) SR phantom edges: SOLID CURVED gold, width by P_hat. Alternate
    # the curvature sign across edges for visual separation.
    for k_idx, (i, j, w) in enumerate(edges):
        curvature = 0.22 * (1 if k_idx % 2 == 0 else -1)
        bx, by = _curved_path(centroids[i], centroids[j], curvature=curvature)
        ax.plot(bx, by, color=MS_GOLD,
                linewidth=0.6 + 4.0 * w**1.2,
                alpha=0.35 + 0.55 * w, zorder=5,
                solid_capstyle='round')

    _draw_nodes(ax, centroids, rType, K)
    cell_title(ax, f'{label_tag}   SR-blurred ($\\eta = 0.80$)')


# ---- Render the three exemplar rows ----
PLAN_TAGS  = ['c', 'd', 'e', 'f']
GRAPH_TAGS = ['g', 'h', 'i', 'j']
SR_TAGS    = ['k', 'l', 'm', 'n']

for col, ((idx, plan_tag), graph_tag, sr_tag) in enumerate(
        zip(EXEMPLARS, GRAPH_TAGS, SR_TAGS)):
    plan = plan_at(idx)
    dk = d_08[idx]
    ax_p = fig.add_subplot(gs[1, col]); draw_floor_plan(ax_p, plan, dk, plan_tag)
    ax_g = fig.add_subplot(gs[2, col]); centroids = draw_adjacency_graph(ax_g, plan, graph_tag)
    ax_s = fig.add_subplot(gs[3, col]); draw_sr_graph(ax_s, plan, sr_tag, centroids)


# ---- Legend strip: exactly the room types drawn in panels c-n ----
drawn_types = sorted({int(v) for idx, _ in EXEMPLARS
                      for v in plan_at(idx)['rType'].flatten()})
legend_items = [(f'{ROOM_TYPES[k][2]} = {ROOM_TYPES[k][0]}', ROOM_TYPES[k][1])
                for k in drawn_types if k in ROOM_TYPES]
print('room types drawn:', [ROOM_TYPES[k][0] for k in drawn_types])
handles = [mpatches.Patch(facecolor=c, edgecolor='gray', label=n) for n, c in legend_items]
handles.append(Line2D([0], [0], color='#555555', lw=1.6, linestyle='--', label='Adjacency (doorway)'))
handles.append(Line2D([0], [0], color=MS_GOLD, lw=3, label=r'SR phantom edge ($\hat{P}$, $\eta=0.80$)'))
handles.append(Line2D([0], [0], marker='s', color='none', markerfacecolor='#c0392b',
                     markeredgecolor='k', markersize=8, label='Front door'))
fig.legend(handles=handles, loc='lower center',
           bbox_to_anchor=(0.5, 0.005), ncol=7, frameon=False,
           fontsize=8.8, columnspacing=1.4, handletextpad=0.6)

fig.savefig(OUT_PDF, dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(OUT_PNG, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Wrote: {OUT_PDF}")
print(f"Wrote: {OUT_PNG}")
