"""
Supplementary Figure S2 builder (NHB_FigS2.pdf/png): sensitivity of the RPLAN
benchmark to the SR memory parameter eta. Formerly
scripts/build_fig_s15_rplan_eta.py; renamed to match the figure it writes.

Layout:
  a  Histograms at eta in {0.5, 0.7, 0.8, 0.9}, with the VR D_KL=0.618 marked.
  b  Per-plan D_KL trajectories vs eta (random subsample), with median + IQR
     overlay.
  c  Median D_KL per room count, as a function of eta.

Source corpus: Wu et al. (2019) "Data-driven Interior Plan Generation for
Residential Buildings", SIGGRAPH Asia 2019. Pre-computed D_KL grid in
data/rplan/rplan_dkl_full.npz.

Printed numbers (VR D_KL, corpus medians at eta = 0.50 / 0.95, per-room-count n)
are read from values.json through fig_values and cross-checked with vchk.
"""
import os, sys, numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
from fig_values import s, f, vchk
import matplotlib.pyplot as plt

NPZ_PATH = os.path.join(_PACKAGE_ROOT, 'data', 'rplan', 'rplan_dkl_full.npz')
OUT_PDF  = os.path.join(_PACKAGE_ROOT, 'figures', 'NHB_FigS2.pdf')
OUT_PNG  = os.path.join(_PACKAGE_ROOT, 'figures', 'NHB_FigS2.png')

d = np.load(NPZ_PATH)
r = d['results']
etas = d['etas'].tolist()  # [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
n_rooms = r[:, 0]
all_dkl = r[:, 2:]
finite = np.all(np.isfinite(all_dkl), axis=1)

MS_BLUE = '#4a78b5'
MS_GOLD = '#e8a13c'
VR_DKL  = f('DklVR')       # raw, for positioning
VR_DKL_STR = s('DklVR')    # display string (0.618)
ROOM_N_MACRO = {4: 'RplanNRFour', 5: 'RplanNRFive', 6: 'RplanNRSix',
                7: 'RplanNRSeven', 8: 'RplanNREight'}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

# ---- panel a: overlaid histograms for 4 etas ----
ax = axes[0]
show_etas = [0.5, 0.7, 0.8, 0.9]
colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(show_etas)))
for eta, c in zip(show_etas, colors):
    col = 2 + etas.index(eta)
    vals = r[:, col]
    vals = vals[np.isfinite(vals)]
    ax.hist(vals, bins=60, color=c, alpha=0.55, edgecolor='none',
            label=fr'$\eta = {eta}$')
ax.axvline(VR_DKL, color=MS_GOLD, linewidth=2.0, label=f'VR @ $\\eta=0.80$\n$D_{{KL}}={VR_DKL_STR}$')
ax.set_xlabel(r'$D_{KL}(P\,\Vert\,\hat{P})$ (nats)')
ax.set_ylabel('Number of floor plans')
ax.set_title(r'a   $D_{KL}$ distributions across RPLAN, swept over $\eta$',
             loc='left', fontweight='bold', fontsize=11)
ax.legend(frameon=False, fontsize=8.5, loc='upper left')
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

# ---- panel b: per-plan trajectories + median ----
ax = axes[1]
rng = np.random.default_rng(11)
sel = rng.choice(np.where(finite)[0], size=600, replace=False)
for i in sel:
    ax.plot(etas, all_dkl[i, :], color=MS_BLUE, alpha=0.03, linewidth=0.6)
median_per_eta = np.array([np.median(all_dkl[finite, k]) for k in range(len(etas))])
q25 = np.array([np.percentile(all_dkl[finite, k], 25) for k in range(len(etas))])
q75 = np.array([np.percentile(all_dkl[finite, k], 75) for k in range(len(etas))])
ax.fill_between(etas, q25, q75, color=MS_BLUE, alpha=0.25, label='IQR')
ax.plot(etas, median_per_eta, 'o-', color='k', linewidth=2, markersize=7, label='Median')
# end-point medians, as the caption reports them
med_lo = vchk('RplanMedEtaLo', median_per_eta[etas.index(0.5)], 'S2b median at eta=0.50')
med_hi = vchk('RplanMedEtaHi', median_per_eta[etas.index(0.95)], 'S2b median at eta=0.95')
ax.annotate(f'median {med_lo}', (0.5, median_per_eta[etas.index(0.5)]),
            xytext=(6, -14), textcoords='offset points', fontsize=8, ha='left')
ax.annotate(f'median {med_hi}', (0.95, median_per_eta[etas.index(0.95)]),
            xytext=(-6, 10), textcoords='offset points', fontsize=8, ha='right')
ax.scatter([0.80], [VR_DKL], marker='*', s=220, color=MS_GOLD, edgecolor='k',
           linewidth=0.6, zorder=10, label='Our VR (8 rooms)')
ax.set_xlabel(r'SR memory parameter $\eta$')
ax.set_ylabel(r'$D_{KL}(P\,\Vert\,\hat{P})$ (nats)')
ax.set_title(r'b   $D_{KL}$ grows monotonically with $\eta$',
             loc='left', fontweight='bold', fontsize=11)
ax.legend(frameon=False, fontsize=8.5, loc='upper left')
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

# ---- panel c: median by room count, as function of eta ----
ax = axes[2]
room_count_vals = sorted(np.unique(n_rooms[finite]).astype(int))
cmap = plt.cm.plasma(np.linspace(0.05, 0.85, len(room_count_vals)))
for k, c in zip(room_count_vals, cmap):
    mask = finite & (n_rooms == k)
    if mask.sum() < 10:
        continue
    meds = [np.median(all_dkl[mask, j]) for j in range(len(etas))]
    n_k = int(vchk(ROOM_N_MACRO[int(k)], int(mask.sum()), f'S2c n plans with {k} rooms'))
    ax.plot(etas, meds, 'o-', color=c, linewidth=1.7, markersize=5,
            label=f'{k} rooms (n = {n_k:,})')
ax.scatter([0.80], [VR_DKL], marker='*', s=220, color=MS_GOLD, edgecolor='k',
           linewidth=0.6, zorder=10, label='Our VR')
ax.set_xlabel(r'SR memory parameter $\eta$')
ax.set_ylabel(r'Median $D_{KL}$ (nats)')
ax.set_title(r'c   Size scaling is consistent across $\eta$',
             loc='left', fontweight='bold', fontsize=11)
ax.legend(frameon=False, fontsize=8.0, loc='upper left')
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

plt.tight_layout()
fig.savefig(OUT_PDF, dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(OUT_PNG, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Wrote: {OUT_PDF}")
print(f"Wrote: {OUT_PNG}")
