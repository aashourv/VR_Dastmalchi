"""Build the Box 1 figure for the SR pedagogy (NHB_Box1.pdf/png).

Layout (letters read a, b, c in page order; content follows the Box caption):
  a  top-left      P_hat(j | i = R4) at eta = 0.80, curved gold edges, five P_hat values
  b  right column  memory-blurred predictive map at eta = 0, 0.40, 0.80 (stacked),
                   edge colour = -log P_hat on the red-to-orange scale the caption describes
  c  bottom-left   per-edge surprisal at eta = 0.80 on the shared SURP_CMAP ramp
                   (same ramp as Fig 1d / Fig 3c / Fig 5d)

Every printed number is read through fig_values (values.json is the single
source of truth) and cross-checked with vchk against the panel's own computation.
"""
import os, sys, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize
import warnings; warnings.filterwarnings('ignore')

_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
from fig_values import s, f, vchk
from nhb_style import COL_S, COL_U, COL_BRIDGE, COL_WITHIN, SURP_CMAP, COL_NEUTRAL

DATA = os.environ.get('NHB_DATA_DIR', os.path.join(_PACKAGE_ROOT, 'data'))
OUT  = os.environ.get('NHB_FIG_DIR',  os.path.join(_PACKAGE_ROOT, 'figures'))
os.makedirs(OUT, exist_ok=True)

positions = {
    1: (-1.3, 0.0), 2: (-0.4, 0.0),
    3: (-0.85, -0.95), 4: (-0.85, 0.95),
    5: (0.85, 0.95), 6: (0.85, -0.95),
    7: (0.4, 0.0), 8: (1.3, 0.0),
}
COL_WING_A = '#cce0f5'
COL_WING_B = '#fce4ce'
COL_GOLD = COL_BRIDGE          # gold edge widths in panel a (shared bridge gold)

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlesize': 10.5,
                     'pdf.fonttype': 42, 'text.color': COL_NEUTRAL})

A = np.load(f'{DATA}/A_v2.npy')
P = A / A.sum(axis=1, keepdims=True)

def sr_matrix(eta):
    if eta == 0: return P.copy()
    return (1 - eta) * P @ np.linalg.inv(np.eye(8) - eta * P)

def draw_nodes(ax, node_radius=0.18, fontsize=10):
    for r, (x, y) in positions.items():
        col = COL_WING_A if r <= 4 else COL_WING_B
        circ = plt.Circle((x, y), node_radius, facecolor=col, edgecolor='black',
                          linewidth=1.3, zorder=5)
        ax.add_patch(circ)
        ax.text(x, y, f'{r}', ha='center', va='center', fontsize=fontsize,
                fontweight='bold', zorder=6, color='black')

def draw_graph(ax, with_backbone=True, node_radius=0.18):
    ax.set_xlim(-1.85, 1.85); ax.set_ylim(-1.45, 1.45)
    ax.set_aspect('equal'); ax.axis('off')
    if with_backbone:
        for i in range(8):
            for j in range(i+1, 8):
                if A[i, j]:
                    xi, yi = positions[i+1]; xj, yj = positions[j+1]
                    is_cross = (i < 4) != (j < 4)
                    ax.plot([xi, xj], [yi, yj],
                            color=('#7A7A7A' if is_cross else '#B8B8B8'),
                            lw=(1.6 if is_cross else 1.2),
                            alpha=(0.85 if is_cross else 0.65), zorder=1)
    draw_nodes(ax, node_radius)

def curved_edge(ax, p1, p2, color, lw, rad=0.20, alpha=0.85, zorder=3):
    arrow = FancyArrowPatch(p1, p2, arrowstyle='-',
                            connectionstyle=f'arc3,rad={rad}',
                            color=color, lw=lw, alpha=alpha, zorder=zorder,
                            capstyle='round')
    ax.add_patch(arrow)

def edge_rad(i, j, pos):
    """Curve outward, away from the graph centroid at (0, 0)."""
    xi, yi = pos[i]; xj, yj = pos[j]
    cx = (xi + xj) / 2; cy = (yi + yj) / 2
    dx = xj - xi; dy = yj - yi
    perp_x = -dy; perp_y = dx
    sign = 1 if (perp_x * cx + perp_y * cy) > 0 else -1
    return sign * 0.22

# ---------------------------------------------------------------- layout
fig = plt.figure(figsize=(12.0, 9.2))
gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1, 1],
                      hspace=0.10, wspace=0.04,
                      left=0.02, right=0.99, top=0.95, bottom=0.03)

eta_main = 0.80
P_hat_80 = sr_matrix(eta_main)

# ================================================================ panel a
ax_a = fig.add_subplot(gs[0, 0])
draw_graph(ax_a, with_backbone=True)
focal = 4
fx, fy = positions[focal]
for j in range(1, 9):
    if j == focal: continue
    p = P_hat_80[focal-1, j-1]
    if p < 0.005: continue
    xj, yj = positions[j]
    curved_edge(ax_a, (fx, fy), (xj, yj), COL_GOLD, 0.5 + 16 * p,
                rad=edge_rad(focal, j, positions), alpha=0.85, zorder=3)
ax_a.add_patch(plt.Circle((fx, fy), 0.225, facecolor='none', edgecolor=COL_GOLD,
                          linewidth=2.5, zorder=4))
ax_a.set_title(r'$\bf{a}$  $\hat{P}_{4j}$ at $\eta = 0.80$',
               loc='left', fontsize=10.5, pad=4)
ax_a.text(-1.75, 1.32, 'Wing A', color=COL_S, fontsize=10, fontweight='bold')
ax_a.text(0.90, 1.32, 'Wing B', color=COL_U, fontsize=10, fontweight='bold')

# The five P_hat values the Box caption reports, each cross-checked against the
# panel's own SR computation (BoxOnePhatAThree = R1, BThree = R2, CThree = R5,
# RThree = R3, RSeven = R7; 3-dp display strings).
phat_macros = [(1, 'BoxOnePhatAThree'), (2, 'BoxOnePhatBThree'),
               (5, 'BoxOnePhatCThree'), (3, 'BoxOnePhatRThree'),
               (7, 'BoxOnePhatRSeven')]
# Notation matches the text and the panel title: P_hat_{4j} (from R4 to Rj).
phat_items = []
for r, name in phat_macros:
    shown = vchk(name, P_hat_80[focal-1, r-1], f'Box 1a P_hat_4{r}')
    phat_items.append(f'$\\hat{{P}}_{{4{r}}} = {shown}$')
ann_text = '      '.join(phat_items)
ax_a.text(0.0, -1.36, ann_text, fontsize=9.6, ha='center', va='center',
          color=COL_NEUTRAL,
          bbox=dict(facecolor='white', alpha=0.95, edgecolor='#c8c8c8',
                    boxstyle='round,pad=0.45'))

# ================================================================ panel c
ax_c = fig.add_subplot(gs[1, 0])
draw_graph(ax_c, with_backbone=False)
S = -np.log(P_hat_80); S_sym = 0.5 * (S + S.T)
surps = [(i+1, j+1, S_sym[i, j], (i+1 <= 4) != (j+1 <= 4))
         for i in range(8) for j in range(i+1, 8) if A[i, j]]
s_min = min(v for _, _, v, _ in surps)
s_max = max(v for _, _, v, _ in surps)
cmap_c = plt.get_cmap(SURP_CMAP)
# Use the upper 65% of YlOrRd so the lowest-surprisal edges stay visible on white
# (same ramp as Fig 1d / Fig 3c / Fig 5d; pale-yellow tail excluded).
def surp_col(v):
    return cmap_c(0.35 + 0.65 * (v - s_min) / (s_max - s_min + 1e-9))
cross_label = vchk('SurpCrossShort', s_max, 'Box 1c cross-wing bridge')
for r1, r2, v, is_cross in surps:
    x1, y1 = positions[r1]; x2, y2 = positions[r2]
    norm_s = (v - s_min) / (s_max - s_min + 1e-9)
    ax_c.plot([x1, x2], [y1, y2], color=surp_col(v), lw=2.5 + 4.5 * norm_s,
              alpha=0.95, solid_capstyle='round', zorder=2)
    if is_cross:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax_c.text(mx, my + 0.18, f'{cross_label} nats', fontsize=9.5, ha='center',
                  color=surp_col(s_max), fontweight='bold',
                  bbox=dict(facecolor='white', alpha=0.88, edgecolor='none', pad=1.5))
draw_nodes(ax_c)
ax_c.set_title(r'$\bf{c}$  Per-edge surprisal $= -\ln \hat{P}_{ij}$ at $\eta = 0.80$',
               loc='left', fontsize=10.5, pad=4)
edge_means_within = float(np.mean([v for _, _, v, c in surps if not c]))
within_str = vchk('SurpWithinShort', edge_means_within, 'Box 1c within-wing mean')
delta_str = vchk('SurpBoundaryCost', s_max - edge_means_within, 'Box 1c boundary cost')
ax_c.text(-1.78, -1.27, f'Within-wing mean $\\approx$ {within_str} nats',
          color=surp_col(edge_means_within), fontsize=9, fontweight='bold')
ax_c.text(0.40, -1.27, f'Cross-wing $\\approx$ {cross_label} nats',
          color=surp_col(s_max), fontsize=9, fontweight='bold')
ax_c.text(0.40, -1.40, f'(boundary cost $\\Delta$ = {delta_str} nats)',
          color=surp_col(s_max), fontsize=8.5)

# ================================================================ panel b
# Full memory-blurred P_hat across ALL node pairs at three eta values. Edge colour
# encodes -log P_hat on a sequential deep-red -> pale-orange scale (as the Box
# caption describes): deep red = high P_hat / low surprisal, pale orange = low
# P_hat / high surprisal. At eta = 0 only the 12 real edges have P_hat > 0.
SURPRISAL_CMAP = LinearSegmentedColormap.from_list(
    'red_orange', ['#7a1f10', '#a8311a', '#d04b1e', '#e87a2a', '#f4a04b'])
S_NORM = Normalize(vmin=1.0, vmax=3.2)   # -log(1/3)=1.10 ... -log(1/20)=3.0
P_HAT_MAX = 1.0 / 3.0

gs_b = gs[:, 1].subgridspec(4, 1, height_ratios=[1, 1, 1, 0.30], hspace=0.12)
eta_values = [0.0, 0.40, 0.80]
labels = [r'$\eta = 0$', r'$\eta = 0.40$', r'$\eta = 0.80$ (study setting)']
for k, (eta_v, label) in enumerate(zip(eta_values, labels)):
    ax = fig.add_subplot(gs_b[k, 0])
    ax.set_xlim(-1.85, 1.85); ax.set_ylim(-1.40, 1.40)
    ax.set_aspect('equal'); ax.axis('off')
    P_hat_k = sr_matrix(eta_v)
    P_sym = 0.5 * (P_hat_k + P_hat_k.T)
    for i in range(8):
        for j in range(i+1, 8):
            p = P_sym[i, j]
            if p <= 1e-6:
                continue
            col = SURPRISAL_CMAP(S_NORM(-np.log(p)))
            xi, yi = positions[i+1]; xj, yj = positions[j+1]
            ax.plot([xi, xj], [yi, yj], color=col, lw=1.0 + 3.6 * (p / P_HAT_MAX),
                    alpha=min(0.95, 0.25 + 1.6 * p / P_HAT_MAX),
                    solid_capstyle='round', zorder=2)
    draw_nodes(ax, node_radius=0.17, fontsize=9)
    ax.text(0.0, 1.30, label, ha='center', va='bottom', fontsize=9.5,
            color=COL_NEUTRAL, fontweight='bold')
    if k == 0:
        ax.set_title(r'$\bf{b}$  Memory-blurred predictive map $\hat{P}$ across all pairs',
                     loc='left', fontsize=10.5, pad=14)

# Horizontal colourbar under the stack: -log P_hat ticks below, P_hat ticks above.
cb_ax = fig.add_subplot(gs_b[3, 0])
cb_ax.set_axis_off()
pos = cb_ax.get_position()
cbar_ax = fig.add_axes([pos.x0 + 0.18 * pos.width, pos.y0 + 0.45 * pos.height,
                        0.64 * pos.width, 0.16 * pos.height])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=S_NORM, cmap=SURPRISAL_CMAP),
                  cax=cbar_ax, orientation='horizontal')
cb.set_ticks([1.099, 2.079, 3.0]); cb.set_ticklabels(['1.1', '2.1', '3.0'])
cb.ax.tick_params(labelsize=7.5)
cb.set_label(r'$-\ln\hat{P}_{ij}$ (nats): deep red = low surprisal, pale orange = high surprisal',
             fontsize=8, labelpad=3)
cb2 = cbar_ax.secondary_xaxis('top')
cb2.set_xticks([1.099, 2.079, 3.0]); cb2.set_xticklabels(['1/3', '1/8', '1/20'])
cb2.tick_params(labelsize=7.5, length=0, pad=1)
cb2.set_xlabel(r'$\hat{P}$', fontsize=8, labelpad=2)
for sp in cb2.spines.values():
    sp.set_visible(False)

fig.savefig(f'{OUT}/NHB_Box1.pdf', bbox_inches='tight', dpi=300)
fig.savefig(f'{OUT}/NHB_Box1.png', bbox_inches='tight', dpi=180)
plt.close(fig)
print(f'wrote {OUT}/NHB_Box1.pdf')
print(f'within-wing mean surprisal: {edge_means_within:.4f} -> {within_str}')
print(f'cross-wing surprisal: {s_max:.4f} -> {cross_label}')
print(f'boundary cost: {s_max - edge_means_within:.4f} -> {delta_str}')
