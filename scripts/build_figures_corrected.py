"""
Canonical figure-generation script for the revised NHB manuscript.

Single source of truth. Loads fires_corrected.csv and produces every main
figure that requires the corrected per-edge surprisal analysis.

Figures unchanged from the prior submission (Fig 1, Fig 2, Fig 3, Fig 5)
are not rebuilt here. Only the figures touched by the corrected analysis
(Fig 4 and Fig 6 panel d) are rebuilt, plus a supplementary figure for
the habit-interference test.
"""
import os, sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from scipy.sparse.csgraph import shortest_path
from scipy.optimize import curve_fit
import statsmodels.formula.api as smf
import warnings; warnings.filterwarnings('ignore')

# Resolve paths relative to this script's location, with env-var overrides.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, _PACKAGE_ROOT)
from vr_parser import load_session
# Every printed number comes from values.json (single source of truth); vchk
# asserts the panel's own computation rounds to the manuscript string.
from fig_values import s as _v, f as _vf, vchk as _vc
from nhb_style import COL_S, COL_U, COL_BRIDGE, COL_WITHIN, SURP_CMAP

DATA = os.environ.get('NHB_DATA_DIR', os.path.join(_PACKAGE_ROOT, 'data'))
OUT  = os.environ.get('NHB_FIG_DIR',  os.path.join(_PACKAGE_ROOT, 'figures'))
RAW  = os.environ.get('RAW_DATA', os.path.join(_PACKAGE_ROOT, 'raw_data'))
os.makedirs(OUT, exist_ok=True)

# Palette shared with every other figure (nhb_style): COL_S / COL_U are the
# condition colours; cross-wing markers get the deep-red top of SURP_CMAP so the
# bridge colour matches the surprisal ramp used in Box 1, Fig 1d and Fig 3c.
COL_CROSS_HI = plt.get_cmap(SURP_CMAP)(0.92)

plt.rcParams.update({
    'font.size': 9.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.labelsize': 10,
    'axes.titlesize': 10.5,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
})

# ============================================================
# Load and prepare the canonical dataset
# ============================================================
def snap_ties(M, tol=1e-9):
    """Collapse values that are equal to within `tol` onto a single value.

    WHY THIS EXISTS.  The surprisal matrix has EXACT ties that follow from the
    graph's symmetry: the two cross-wing bridges (R3-R6 and R4-R5) are related
    by the automorphism that swaps the wings, so their surprisal is
    mathematically identical.  Eight of the within-wing edges are likewise
    exactly tied.

    In floating point, `np.linalg.inv` breaks those ties at the 1e-16 level,
    and DIFFERENT BLAS/LAPACK BACKENDS BREAK THEM DIFFERENTLY.  Any statistic
    that depends on the *ranks* of surprisal -- i.e. every Spearman correlation
    below -- therefore changes depending on which machine you run it on.  On one
    backend the Structured surprisal-time correlation comes out r_s = +0.106
    (p = 0.035); on another it is r_s = +0.098 (p = 0.051).  Same data, same
    code, different linear-algebra library.

    Snapping restores the true tie structure, so the Spearman correlations are
    reproducible on any machine.  The three genuinely distinct edge-surprisal
    values are separated by ~0.11 and ~0.23 nats, so a 1e-9 tolerance can never
    merge values that really are different.

    Rank-free quantities (D_KL, mean surprisal, every mixed-model beta,
    Mann-Whitney on times) are unaffected -- they never look at the ranks of
    tied surprisal values.
    """
    M = np.asarray(M, dtype=float)
    flat = M.ravel().copy()
    order = np.argsort(flat, kind='stable')
    xs = flat[order]
    start = 0
    for k in range(1, len(xs) + 1):
        if k == len(xs) or xs[k] - xs[start] > tol:
            flat[order[start:k]] = xs[start:k].mean()
            start = k
    return flat.reshape(M.shape)


def load_data():
    A = np.load(f'{DATA}/A_v2.npy')
    P = A / A.sum(axis=1, keepdims=True)
    eta = 0.80
    P_hat = (1 - eta) * P @ np.linalg.inv(np.eye(8) - eta * P)
    S = -np.log(P_hat)
    # snap_ties: np.linalg.inv breaks the graph's exact surprisal ties at the
    # 1e-16 level, and different BLAS backends break them differently. Every
    # Spearman below ranks these values, so without this the correlations are
    # not reproducible across machines. See notebook cell 18 for the full note.
    S_sym = snap_ties(0.5 * (S + S.T))
    D = shortest_path(A, directed=False, unweighted=True).astype(int)

    corr = pd.read_csv(f'{DATA}/fires_corrected.csv')
    corr['surprisal'] = [S_sym[i-1, j-1] for i, j in zip(corr.prev_room_immed, corr.fire_room)]
    corr['dist'] = [D[i-1, j-1] for i, j in zip(corr.prev_room_immed, corr.fire_room)]
    corr['cross'] = ((corr['prev_room_immed'].le(4)) != (corr['fire_room'].le(4))).astype(int)

    # canonical fire dataset, direct edges only, with censoring
    dr = corr[(corr['dist'] == 1) & (corr['time_C'].notna()) &
              (corr['time_C'] >= 0.5) & (corr['time_C'] <= 30)].copy()
    dr = dr.sort_values(['subject', 'fire_n']).reset_index(drop=True)
    dr['log_C'] = np.log(dr['time_C'])
    dr['cond_S'] = (dr['condition'] == 'Structured').astype(int)
    dr['fire_idx'] = dr.groupby('subject').cumcount() + 1
    dr['fire_pos_pct'] = dr.groupby('subject').cumcount() / dr.groupby('subject')['fire_n'].transform('count')

    return dr, A, P_hat, S_sym

def fit_mixed(formula, data, group):
    """Fit a mixed-effects model with optimizer fallback."""
    # powell first: lbfgs silently returns degenerate (RE=0) fits here.
    for method in ['powell', 'bfgs', 'cg', 'nm']:
        try:
            return smf.mixedlm(formula, data, groups=group).fit(method=method)
        except Exception:
            continue
    return None

# ============================================================
# Fig 4. The SR boundary cost
#  - Panel a: memory-blurred transition matrix
#  - Panel b: 2x2 within boundary rooms
#  - Panel c: learning trajectories
#  - Panel d: per-condition surprisal-time scatter with regression lines
# ============================================================
def build_fig4(dr, P_hat):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 10.2),
                              gridspec_kw={'wspace': 0.28, 'hspace': 0.34})

    # ---- Panel a: P_hat matrix ----
    ax = axes[0, 0]
    im = ax.imshow(P_hat, aspect='equal', cmap='viridis')
    ax.set_xticks(range(8)); ax.set_yticks(range(8))
    labels = [f'{i+1}\n{"A" if i<4 else "B"}' for i in range(8)]
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels([f'{i+1} ({"A" if i<4 else "B"})' for i in range(8)], fontsize=8)
    ax.set_xlabel('to room'); ax.set_ylabel('from room')
    ax.axvline(3.5, color='white', linestyle='--', linewidth=1.2)
    ax.axhline(3.5, color='white', linestyle='--', linewidth=1.2)
    ax.set_title(r'$\bf{a}$  Memory-blurred transition matrix $\hat{P}(\eta = 0.80)$',
                  loc='left', fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r'$\hat{P}(j \mid i)$', fontsize=9)

    # ---- Panel b: 2x2 within boundary rooms ----
    ax = axes[0, 1]
    bdy = dr[dr['fire_room'].isin([3, 4, 5, 6])].copy()
    rng = np.random.default_rng(2026)

    cells = {}
    xpos_map = {('Structured', 0): 0.85, ('Structured', 1): 1.15,
                ('Unstructured', 0): 2.15, ('Unstructured', 1): 2.45}
    for cond, col in [('Structured', COL_S), ('Unstructured', COL_U)]:
        for cross in [0, 1]:
            sub = bdy[(bdy.condition == cond) & (bdy['cross'] == cross)]
            cells[(cond, cross)] = sub
            x = xpos_map[(cond, cross)]
            ys = sub['time_C'].values
            jitter = rng.uniform(-0.08, 0.08, size=len(ys))
            ax.scatter(np.full(len(ys), x) + jitter, ys, color=col,
                        alpha=0.18, s=9, zorder=2)
            med = float(np.median(ys))
            lo, hi = np.percentile(
                np.median(rng.choice(ys, (2000, len(ys))), axis=1), [2.5, 97.5])
            marker = 'D' if cross else 'o'
            edge_c = COL_CROSS_HI if cross else 'white'
            ax.errorbar(x, med, yerr=[[med-lo], [hi-med]], fmt=marker,
                         color=col, markersize=13, capsize=5, linewidth=2.2,
                         markeredgecolor=edge_c, markeredgewidth=1.4, zorder=6)
            # Per-cell median / n labels sit BELOW the marker (the delta boxes
            # are placed above), so neither covers the other.
            ax.text(x, lo - 0.35, f'{med:.2f} s\nn = {len(sub)}',
                     ha='center', va='top', fontsize=8.5, color=col,
                     fontweight='bold',
                     bbox=dict(facecolor='white', alpha=0.80, edgecolor='none',
                               pad=1.0))

    # connecting lines within each condition
    for cond, col in [('Structured', COL_S), ('Unstructured', COL_U)]:
        w_med = cells[(cond, 0)]['time_C'].median()
        c_med = cells[(cond, 1)]['time_C'].median()
        x_w = xpos_map[(cond, 0)]; x_c = xpos_map[(cond, 1)]
        ax.plot([x_w, x_c], [w_med, c_med], color=col, lw=2.2,
                 alpha=0.55, linestyle='--', zorder=3)
        delta = c_med - w_med
        delta_str = _vc('BdyStrucCost' if cond == 'Structured' else 'BdyUnstrucCost',
                        delta, f'Fig 5b {cond} boundary cost')
        ax.text((x_w + x_c) / 2, max(w_med, c_med) + 2.6,
                 f'{delta_str} s', ha='center', va='bottom', fontsize=10.5,
                 color=col, fontweight='bold',
                 bbox=dict(facecolor='white', alpha=0.85, edgecolor=col,
                           boxstyle='round,pad=0.30'))

    ax.set_xticks([0.85, 1.15, 2.15, 2.45])
    ax.set_xticklabels(['within\nwing', 'cross\nwing', 'within\nwing', 'cross\nwing'])
    ax.set_xlim(0.4, 2.9); ax.set_ylim(0, 12)
    ax.set_ylabel('Time to extinguish (s)')
    ax.text(1.0, 11.3, 'Structured', color=COL_S, fontsize=11.5,
             ha='center', fontweight='bold')
    ax.text(2.30, 11.3, 'Unstructured', color=COL_U, fontsize=11.5,
             ha='center', fontweight='bold')
    n_bdy = _vc('BdyNFires', len(bdy), 'Fig 5b boundary-room fires')
    ax.text(1.65, 10.2, f'N = {n_bdy} fires', ha='center', va='center',
             fontsize=9, color='#333333')
    ax.axvline(1.65, color='gray', alpha=0.35, lw=0.8, linestyle=':')
    ax.set_title(r'$\bf{b}$  Within-boundary-room comparison (R3, R4, R5, R6)',
                  loc='left', fontsize=10.5)

    # ---- Panel c: learning trajectories with exponential fits ----
    # Fit convention matches truth_source.py exactly:
    #   - k indexes per-subject fire order from 0 (cumcount, not cumcount+1)
    #   - min count threshold = 4 per chronological bin
    #   - bounded fit: floor in [0, 15] s, amplitude in [-5, +25] s,
    #     tau in [0.5, 100] fires
    # Error bars are 95% bootstrap CIs on the per-bin median, resampling
    # subject-level time_C values within each chronological bin (2000 resamples).
    # This is the single source of truth used everywhere in the manuscript.
    ax = axes[1, 0]

    def expf(x, floor, amp, tau): return floor + amp * np.exp(-x / tau)

    boot_rng = np.random.default_rng(2026)
    fit_params = {}
    max_hi = 0.0
    for cond, col in [('Structured', COL_S), ('Unstructured', COL_U)]:
        sub = dr[dr.condition == cond].sort_values(['subject', 'fire_n']).copy()
        sub['k'] = sub.groupby('subject').cumcount()
        grp = sub.groupby('k')['time_C'].agg(['median', 'count']).reset_index()
        grp = grp[grp['count'] >= 4].copy()

        # Bootstrap 95% CI on the per-bin median
        los, his = [], []
        for k_val in grp['k']:
            vals = sub[sub['k'] == k_val]['time_C'].values
            boot_meds = np.median(boot_rng.choice(vals, (2000, len(vals))), axis=1)
            los.append(np.percentile(boot_meds, 2.5))
            his.append(np.percentile(boot_meds, 97.5))
        grp['lo'] = los
        grp['hi'] = his
        max_hi = max(max_hi, float(grp['hi'].max()))

        yerr = np.vstack([grp['median'].values - grp['lo'].values,
                          grp['hi'].values - grp['median'].values])
        ax.errorbar(grp['k'], grp['median'], yerr=yerr, fmt='o',
                    color=col, markersize=4.5, markeredgecolor='white',
                    markeredgewidth=0.4, capsize=2, elinewidth=0.8,
                    alpha=0.85, zorder=3)
        try:
            popt, _ = curve_fit(expf, grp['k'].values, grp['median'].values,
                                  p0=[3.0, 3.0, 5.0],
                                  bounds=([0, -5, 0.5], [15, 25, 100]), maxfev=10000)
            fit_params[cond] = popt
            xx = np.linspace(0, grp['k'].max(), 100)
            if cond == 'Structured':
                floor_str = _vc('AsymptoteStruc', popt[0], 'Fig 5c Structured floor')
                tau_str = (_vc('TauStruc', popt[2], 'Fig 5c Structured tau')
                           + ' (95% CI ' + _v('TauStrucCIlo') + '-' + _v('TauStrucCIhi') + ')')
            else:
                floor_str = _vc('AsymptoteUnstruc', popt[0], 'Fig 5c Unstructured floor')
                tau_str = (_vc('TauUnstruc', popt[2], 'Fig 5c Unstructured tau')
                           + ' (95% CI ' + _v('TauUnstrucCIlo') + '-' + _v('TauUnstrucCIhi') + ')')
            ax.plot(xx, expf(xx, *popt), color=col, linewidth=2.6,
                     alpha=0.95, zorder=4,
                     label=f'{cond}: asymptote = {floor_str} s, $\\tau$ = {tau_str} fires')
            # Horizontal asymptote line, dotted, lightweight
            ax.axhline(popt[0], color=col, linestyle=':', linewidth=0.8,
                       alpha=0.55, zorder=2)
        except Exception:
            pass

    ax.set_xlabel('Fire index (chronological)')
    ax.set_ylabel('Median time to extinguish (s)')
    # y-limit from the data so no bootstrap CI bar is clipped; headroom for legend.
    ax.set_ylim(0, max(9.0, float(np.ceil(max_hi + 0.5)) + 3.0))
    ax.legend(loc='upper right', frameon=False)
    ax.set_title(r'$\bf{c}$  Learning trajectories', loc='left', fontsize=10.5)

    # ---- Panel d: per-condition surprisal-vs-time scatter ----
    ax = axes[1, 1]
    for cond, col, x_off in [('Structured', COL_S, -0.01),
                                ('Unstructured', COL_U, +0.01)]:
        g = dr[dr.condition == cond]
        jit = rng.uniform(-0.011, 0.011, size=len(g)) + x_off
        x = g['surprisal'].values + jit
        y = g['time_C'].values
        is_cross = g['cross'].values.astype(bool)
        ax.scatter(x[~is_cross], y[~is_cross], s=10, color=col, alpha=0.25,
                    edgecolor='white', linewidth=0.15, zorder=2)
        ax.scatter(x[is_cross], y[is_cross], s=24, color=col, marker='D',
                    alpha=0.75, edgecolor=COL_CROSS_HI, linewidth=0.6, zorder=4)
        # regression on log time
        slope, intercept, r, p, _ = stats.linregress(
            g['surprisal'].values, np.log(g['time_C'].values))
        xs = np.linspace(1.55, 1.97, 100)
        ax.plot(xs, np.exp(intercept + slope * xs), color=col, lw=2.2, zorder=5)
        rs, pv = stats.spearmanr(g['surprisal'], g['time_C'])
        tag = 'Struc' if cond == 'Structured' else 'Unstruc'
        rs_str = _vc(f'SurpTime{tag}Rs', rs, f'Fig 5d {cond} r_s')
        p_str = _vc(f'SurpTime{tag}P', pv, f'Fig 5d {cond} p')
        ax.text(1.97, np.exp(intercept + slope * 1.97),
                 f'  {cond}\n  $r_s$ = {rs_str}, p = {p_str}',
                 color=col, fontsize=9, va='center', ha='left', fontweight='bold')

    # x-ticks at the three distinct edge-surprisal values, labelled with the
    # manuscript strings (cross-checked against the snapped surprisal matrix).
    _lv = sorted(set(np.round(dr['surprisal'].unique(), 6)))
    assert len(_lv) == 3, _lv
    ax.set_xticks(_lv)
    ax.set_xticklabels([_vc('SurpWithinLo', _lv[0], 'Fig 5d tick') + '\ninterior\npair',
                        _vc('SurpWithinHi', _lv[1], 'Fig 5d tick') + '\nwithin-\nwing bulk',
                        _vc('SurpCrossShort', _lv[2], 'Fig 5d tick') + '\nbridge'])
    ax.set_xlim(1.55, 2.13); ax.set_ylim(0.4, 60)
    ax.set_yscale('log')
    ax.set_yticks([1, 2, 3, 5, 10, 20])
    ax.set_yticklabels([1, 2, 3, 5, 10, 20])
    ax.set_xlabel(r'Edge surprisal $= -\ln \hat{P}_{ij}$  (nats)')
    ax.set_ylabel('Time to extinguish (s, log scale)')
    ax.set_title(r'$\bf{d}$  Surprisal $\times$ condition, every direct-edge fire',
                  loc='left', fontsize=10.5)

    plt.tight_layout()
    fig.savefig(f'{OUT}/NHB_Fig5.pdf', bbox_inches='tight', dpi=300)
    fig.savefig(f'{OUT}/NHB_Fig5.png', bbox_inches='tight', dpi=180)
    plt.close(fig)
    return fit_params

# ============================================================
# Fig 6 panel d. Per-edge architects map, per condition
# ============================================================
def build_fig6_panel_d(dr, S_sym, A):
    """Rebuild only panel d of Fig 6. Keeps a, b, c from previous figure."""
    # build per-edge mean time per condition (undirected, both directions pooled)
    rows = []
    for i in range(8):
        for j in range(i+1, 8):
            if A[i, j] == 0: continue
            for cond in ['Structured', 'Unstructured']:
                sub = dr[(dr.condition == cond) &
                         (((dr.prev_room_immed == i+1) & (dr.fire_room == j+1)) |
                          ((dr.prev_room_immed == j+1) & (dr.fire_room == i+1)))]
                if len(sub) >= 3:
                    rows.append({'edge': f'R{i+1}-R{j+1}',
                                 'cross_wing': (i+1 <= 4) != (j+1 <= 4),
                                 'surprisal': S_sym[i, j],
                                 'condition': cond,
                                 'mean_time': sub.time_C.mean(),
                                 'median_time': sub.time_C.median(),
                                 'n': len(sub)})
    ed = pd.DataFrame(rows)
    return ed

# ============================================================
# Supplementary figure: habit-interference test
# ============================================================
def build_supp_habit_test(dr):
    """Build NHB_FigS7 (habit-interference test).

    Uses the cached fires_with_nobj.csv (which has the per-fire n_obj
    furniture-interaction count). If the CSV is missing, attempts to
    rebuild it via build_data_artifacts.py (which requires RAW_DATA).
    Falls back to direct raw-data parsing only as a last resort.
    """
    nobj_csv = os.path.join(_PACKAGE_ROOT, 'data', 'fires_with_nobj.csv')

    # Auto-rebuild the CSV if missing and we can
    if not os.path.exists(nobj_csv) and os.path.isdir(RAW):
        print(f'  fires_with_nobj.csv missing -- rebuilding from raw VR ...')
        try:
            sys.path.insert(0, os.path.join(_PACKAGE_ROOT, 'scripts'))
            from derive_tables import build_fires_with_nobj
            from vr_parser import load_session
            import glob as _glob
            files = sorted(_glob.glob(os.path.join(RAW, '*.xls')) +
                            _glob.glob(os.path.join(RAW, '*.xlsx')))
            sessions = [load_session(f) for f in files]
            valid = [s for s in sessions if s.is_valid]
            df = build_fires_with_nobj(valid)
            df.to_csv(nobj_csv, index=False)
            print(f'  ✓ rebuilt fires_with_nobj.csv  ({len(df)} rows)')
        except Exception as e:
            print(f'  ⚠ rebuild failed: {e}')

    if os.path.exists(nobj_csv):
        # Use cached CSV: join on subject+rooms_pos to recover per-fire n_obj
        nobj_df = pd.read_csv(nobj_csv)[['subject', 'rooms_pos', 'n_obj']].dropna()
    elif os.path.isdir(RAW):
        # Last-resort fallback: parse raw VR sessions directly
        print(f'  reading n_obj directly from raw VR sessions at {RAW}')
        nobj_records = []
        for fname in sorted(os.listdir(RAW)):
            if not fname.lower().startswith('u'): continue
            try:
                subj_id = int(fname.split('_')[0][1:])
                sess = load_session(os.path.join(RAW, fname))
                if sess.room_visits:
                    for rv in sess.room_visits:
                        nobj_records.append({'subject': subj_id, 'rooms_pos': rv.order,
                                              'room': rv.room, 'n_obj': rv.n_obj})
            except Exception:
                pass
        nobj_df = pd.DataFrame(nobj_records).dropna(subset=['n_obj'])
    else:
        print(f'  [SKIP supp habit test] no fires_with_nobj.csv and no RAW_DATA')
        print(f'         Restore data/fires_with_nobj.csv from the package or')
        print(f'         set RAW_DATA to enable this figure.')
        return

    dr_n = dr.merge(nobj_df[['subject', 'rooms_pos', 'n_obj']],
                     on=['subject', 'rooms_pos'], how='left')
    sub_n = dr_n.dropna(subset=['n_obj']).copy()

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8),
                              gridspec_kw={'wspace': 0.30})

    # ---- Panel a: n_obj distribution by edge type, per condition ----
    ax = axes[0]
    rng = np.random.default_rng(2026)
    xpos_map = {('Structured', 0): 0.85, ('Structured', 1): 1.15,
                ('Unstructured', 0): 2.15, ('Unstructured', 1): 2.45}
    for cond, col in [('Structured', COL_S), ('Unstructured', COL_U)]:
        for cross in [0, 1]:
            sub = sub_n[(sub_n.condition == cond) & (sub_n['cross'] == cross)]
            x = xpos_map[(cond, cross)]
            ys = sub['n_obj'].values
            jit = rng.uniform(-0.08, 0.08, size=len(ys))
            jitter_y = rng.uniform(-0.12, 0.12, size=len(ys))
            ax.scatter(np.full(len(ys), x) + jit, ys + jitter_y, color=col,
                        alpha=0.30, s=12)
            ax.errorbar(x, ys.mean(), yerr=ys.std()/np.sqrt(len(ys)),
                         fmt='D' if cross else 'o', color=col, markersize=12,
                         linewidth=2.2, markeredgecolor=COL_CROSS_HI if cross else 'white',
                         markeredgewidth=1.4, zorder=5, capsize=4)
            tag = ('Struc' if cond == 'Structured' else 'Unstruc') + ('Cross' if cross else 'Within')
            mean_str = _vc(f'Habit{tag}', ys.mean(), f'Fig S7a {cond} {"cross" if cross else "within"} mean')
            n_str = _vc(f'Habit{tag}N', len(ys), f'Fig S7a {cond} {"cross" if cross else "within"} n')
            # Labels offset sideways (outer side of each pair) so they do not sit
            # on the jittered points above the marker.
            # within: above-left of the marker; cross: below-right, so the four
            # labels never share a row.
            x_lbl = x - 0.17 if cross == 0 else x + 0.17
            y_lbl = ys.mean() + 0.12 if cross == 0 else ys.mean() - 0.12
            ax.text(x_lbl, y_lbl, f'{mean_str}\nn = {n_str}',
                     ha='right' if cross == 0 else 'left',
                     va='bottom' if cross == 0 else 'top',
                     fontsize=8.5, color=col, fontweight='bold', zorder=6,
                     bbox=dict(facecolor='white', alpha=0.85, edgecolor='none', pad=1.0))
    ax.set_xticks([0.85, 1.15, 2.15, 2.45])
    ax.set_xticklabels(['within\nwing', 'cross\nwing', 'within\nwing', 'cross\nwing'])
    ax.set_xlim(0.3, 3.0)
    ax.set_ylabel('Furniture interactions per room visit (n_obj)')
    ax.text(1.0, 5.0, 'Structured', color=COL_S, fontsize=11.5,
             ha='center', fontweight='bold')
    ax.text(2.30, 5.0, 'Unstructured', color=COL_U, fontsize=11.5,
             ha='center', fontweight='bold')
    ax.axvline(1.65, color='gray', alpha=0.35, lw=0.8, linestyle=':')
    ax.set_ylim(0, 5.3)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_title(r'$\bf{a}$  Furniture interactions by edge type and condition',
                  loc='left', fontsize=10.5)

    # ---- Panel b: temporal decay of the bridge cost ----
    ax = axes[1]
    dr_b = dr[dr['cross'] == 1].copy()
    dr_b['bridge_k'] = dr_b.groupby('subject').cumcount() + 1
    b_rng = np.random.default_rng(2026)
    for cond, col, dy in [('Structured', COL_S, +0.22), ('Unstructured', COL_U, -0.22)]:
        sub = dr_b[dr_b.condition == cond]
        grp = sub.groupby('bridge_k')['time_C'].agg(['median', 'count']).reset_index()
        grp = grp[grp['count'] >= 4].copy()
        # 95% bootstrap CI on each per-k median (2000 resamples)
        los, his = [], []
        for k_val in grp['bridge_k']:
            vals = sub[sub['bridge_k'] == k_val]['time_C'].values
            bm = np.median(b_rng.choice(vals, (2000, len(vals))), axis=1)
            los.append(np.percentile(bm, 2.5)); his.append(np.percentile(bm, 97.5))
        grp['lo'] = los; grp['hi'] = his
        ax.errorbar(grp['bridge_k'], grp['median'],
                     yerr=[grp['median'] - grp['lo'], grp['hi'] - grp['median']],
                     fmt='o-', color=col, markersize=6, linewidth=1.6, alpha=0.85,
                     capsize=2.5, elinewidth=0.9, label=f'{cond} (median, 95% bootstrap CI)')
        # per-k n in two colour-coded rows along the bottom of the axes
        y_row = 0.62 if cond == 'Structured' else 0.22
        for kk, nn in zip(grp['bridge_k'], grp['count']):
            ax.text(kk, y_row, f'{int(nn)}', ha='center', va='center',
                     fontsize=7, color=col, alpha=0.95, clip_on=False)
        ax.text(0.55, y_row, 'n =', ha='right', va='center', fontsize=7, color=col)
        # linear fit through the per-k medians (descriptive)
        if len(grp) >= 3:
            slope, intercept, _, _, _ = stats.linregress(grp['bridge_k'], grp['median'])
            xs = np.linspace(grp['bridge_k'].min(), grp['bridge_k'].max(), 50)
            ax.plot(xs, intercept + slope * xs, '--', color=col, linewidth=1.4, alpha=0.6)
    ax.plot([], [], '--', color='0.4', linewidth=1.4,
             label='OLS fit through per-k medians')
    ax.set_xlabel('k-th cross-wing fire (per subject)')
    ax.set_ylabel('Median time to extinguish (s)')
    ax.set_title(r'$\bf{b}$  Bridge cost over consecutive crossings',
                  loc='left', fontsize=10.5)
    # bridge_k x condition interaction from the mixed model (manuscript macros),
    # carried as a text-only legend entry so it cannot collide with CI bars.
    ax.plot([], [], ' ', label=r'bridge$_k$ $\times$ condition: $\beta$ = '
             + _v('BridgeKBeta') + ', $p$ = ' + _v('BridgeKP'))
    ax.legend(loc='upper left', frameon=False, fontsize=8, handlelength=1.6)
    ax.set_ylim(0, 8.8)   # CI bars for sparse k (n = 4) are clipped at the top spine
    ax.set_xlim(0.4, grp['bridge_k'].max() + 0.6)

    plt.tight_layout()
    fig.savefig(f'{OUT}/NHB_FigS7.pdf', bbox_inches='tight', dpi=300)
    fig.savefig(f'{OUT}/NHB_FigS7.png', bbox_inches='tight', dpi=180)
    plt.close(fig)

# ============================================================
# Run
# ============================================================
if __name__ == '__main__':
    print('Loading canonical dataset')
    dr, A, P_hat, S_sym = load_data()
    print(f'  {len(dr)} direct-edge fires, {dr.subject.nunique()} subjects')
    print(f'  Conditions: {dr.condition.value_counts().to_dict()}')

    print('\nBuilding Fig 4')
    fit_params = build_fig4(dr, P_hat)
    print(f'  Exp-fit parameters:')
    for cond, (floor, amp, tau) in fit_params.items():
        print(f'    {cond}: floor = {floor:.2f}s, amp = {amp:+.2f}s, tau = {tau:.1f} fires')

    print('\nBuilding Fig 6 panel-d data')
    ed = build_fig6_panel_d(dr, S_sym, A)
    print(f'  Per-edge per-condition rows: {len(ed)}')
    for cond in ed.condition.unique():
        e = ed[ed.condition == cond]
        rs, p = stats.spearmanr(e['surprisal'], e['median_time'])
        print(f'    {cond}: Spearman = {rs:+.3f}, p = {p:.3f}, n_edges = {len(e)}')

    print('\nBuilding supplementary habit-interference figure')
    # Always build: now uses cached fires_with_nobj.csv, falls back to raw
    # only if the CSV is missing
    build_supp_habit_test(dr)

    print('\nAll figures built and saved to', OUT)
