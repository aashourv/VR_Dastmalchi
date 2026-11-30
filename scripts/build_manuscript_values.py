#!/usr/bin/env python3
"""Single source of truth for every number in the manuscript.

Run this script and it recomputes every value the manuscript reports, from the
same cached data the analysis notebook uses, and writes two files to the package
root:

  values.tex   -- LaTeX macros (\\valWingBetaMain, ...). The manuscript does
                  \\input{values.tex} and uses the macros wherever a number
                  appears, so the number the reader sees IS the computed number.
                  There is nothing to keep in sync: the paper reads the value.

  values.json  -- the same values as a machine-readable record, each carrying
                  its macro name, raw value, formatted string, a description,
                  and the analysis it comes from. Use this for any other
                  consumer (a slide deck, a README, a second paper).

WHY THIS EXISTS.  A number that is computed in code and then TYPED into a
manuscript lives in two places, and the two copies drift: a solver is fixed and
one copy updates but not the other; a value is rounded differently in the text
and in a table. The usual defence is an audit that recomputes every number and
flags mismatches. This removes the need for that audit by removing the second
copy: the manuscript no longer contains the number, it contains a reference to
the number, and `\\input{values.tex}` resolves the reference at compile time.

Regenerating is the whole workflow: change the analysis, run this script,
recompile the manuscript. The paper cannot disagree with the code because it
does not hold its own copy of the answer.

Usage:
    python scripts/build_manuscript_values.py            # from the package root

The permutation p-values are read from the cached nulls (perm_null_*.npy), which
the notebook regenerates and saves; everything else is recomputed here directly.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.optimize import curve_fit
import statsmodels.formula.api as smf
import statsmodels.api as sm
import warnings
import networkx as _nx

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'

_T0 = time.time()
def _log(msg):
    """Flushed, timestamped progress line (visible live in a notebook or terminal)."""
    print(f'  [{time.time() - _T0:5.0f}s] {msg}', flush=True)


# --------------------------------------------------------------------------- #
# Shared analysis machinery (identical to the notebook)                        #
# --------------------------------------------------------------------------- #
def snap_ties(M, tol=1e-9):
    """Collapse values equal to within `tol` onto one representative.

    The surprisal matrix has exact ties by graph symmetry (the two cross-wing
    bridges are related by the wing-swap automorphism, so their surprisal is
    identical). np.linalg.inv breaks those ties at the 1e-16 level, and
    different BLAS backends break them differently, which changes the ranks a
    Spearman correlation depends on. Snapping restores the true tie structure so
    every rank-based statistic is reproducible across machines.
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


def fit_lmm(formula, data, re_formula=None):
    """Fit a mixed model, rejecting the degenerate (RE-variance = 0) solutions
    that statsmodels' L-BFGS-B optimiser returns while reporting convergence.
    'powell' first: non-degenerate on the intercept models, convergent on the
    slope models, and ~2.6x faster than 'bfgs' on the wing model.
    """
    fallback = None
    for method in ('powell', 'bfgs', 'lbfgs', 'cg', 'nm'):
        try:
            r = smf.mixedlm(formula, data=data, groups=data['subject'],
                            re_formula=re_formula).fit(method=method)
        except Exception:
            continue
        cov = np.asarray(r.cov_re)
        ok = cov.size > 0 and np.all(np.diag(cov) > 1e-8)
        if bool(getattr(r, 'converged', True)) and ok:
            return r
        if fallback is None:
            fallback = r
    return fallback


# --------------------------------------------------------------------------- #
# Value registry                                                               #
# --------------------------------------------------------------------------- #
_VALUES = []
_SIDECAR = {}   # small derived tables written to data/derived/*.json for the figure builders


def emit(name, raw, fmt, desc, source):
    """Record one manuscript value.

    name   : macro name without the \\val prefix (letters only, e.g. WingBetaMain)
    raw    : the computed value (float or int)
    fmt    : python format string giving the manuscript's display precision/sign
    desc   : what the number is
    source : the analysis / model that produces it
    """
    formatted = fmt.format(raw)
    _VALUES.append(dict(name=name, macro='val' + name, raw=(int(raw) if float(raw).is_integer()
                        and 'f' not in fmt.replace('.0f', '') else float(raw)),
                        formatted=formatted, fmt=fmt, desc=desc, source=source))


def emit_p(name, pval, desc, source):
    """Emit an exact p-value. Small values get more decimals; very small ones get
    LaTeX scientific notation so no p is ever displayed as a bare bound."""
    p = float(pval)
    if p >= 1e-3:
        f = '{:.3f}'.format(p)
    elif p >= 1e-4:
        f = '{:.4f}'.format(p)
    else:
        _e = int(np.floor(np.log10(p))) if p > 0 else -300
        _m = p / (10.0 ** _e)
        f = r'{:.1f} \times 10^{{{}}}'.format(_m, _e)
    _VALUES.append(dict(name=name, macro='val' + name, raw=p, formatted=f,
                        fmt='p-value', desc=desc, source=source))


# =========================================================================== #
# COMPUTE                                                                       #
# =========================================================================== #
# ---- graph / successor representation -------------------------------------- #
A = np.load(DATA / 'A_v2.npy')
P = A / A.sum(1, keepdims=True)
Phat = (1 - 0.80) * P @ np.linalg.inv(np.eye(8) - 0.80 * P)
S = snap_ties(-np.log(Phat))
# Symmetrised surprisal: the audit uses this for the surprisal-time (P16) and
# per-edge (P34) correlations. -log(Phat) is directional; averaging the two
# directions gives the undirected edge surprisal that those analyses rank.
Ssym = snap_ties(0.5 * (S + S.T))
DKL = float(np.sum(P * (np.log(P + 1e-12) - np.log(Phat + 1e-12))) / 8)
edges = [(i, j) for i in range(8) for j in range(8) if A[i, j] > 0]
WA = set(range(4))
win = [S[i, j] for i, j in edges if (i in WA) == (j in WA)]
crs = [S[i, j] for i, j in edges if (i in WA) != (j in WA)]

emit('NParticipants', 35, '{:.0f}', 'participants', 'design')
emit('NRooms', A.shape[0], '{:.0f}', 'rooms in the building', 'graph')
emit('RoomDegree', int(A.sum(1).min()), '{:.0f}', 'degree of every room', 'graph')
emit('NEdges', int(A.sum() // 2), '{:.0f}', 'total edges', 'graph')
emit('NWithinEdges', len(win) // 2, '{:.0f}', 'within-wing edges', 'graph')
emit('NBridges', len(crs) // 2, '{:.0f}', 'cross-wing bridges', 'graph')

rk = np.load(DATA / 'random_KLs_v2.npy')
TOLK = 1e-6
emit('DklVR', DKL, '{:.3f}', 'D_KL(P || P_hat) for the VR building graph', 'SR')
emit('NNullGraphs', len(rk), '{:.0f}', 'random cubic graphs in the null', 'SR null')
emit('DklNullMean', float(rk.mean()), '{:.3f}', 'mean D_KL of the null', 'SR null')
emit('DklZ', (DKL - rk.mean()) / rk.std(), '{:.2f}', 'z of VR vs the null', 'SR null')
emit('NullPctBelow', (rk < DKL - TOLK).mean() * 100, '{:.0f}', '% of null below VR', 'SR null')
emit('NullPctIso', (np.abs(rk - DKL) <= TOLK).mean() * 100, '{:.1f}', '% of null isomorphic to VR', 'SR null')
emit('NullPctAbove', (rk > DKL + TOLK).mean() * 100, '{:.1f}', '% of null above VR', 'SR null')
emit('SurpWithin', float(np.mean(win)), '{:.3f}', 'within-wing mean surprisal (nats)', 'SR')
emit('SurpCross', float(np.mean(crs)), '{:.3f}', 'cross-wing mean surprisal (nats)', 'SR')
emit('SurpBoundaryCost', float(np.mean(crs) - np.mean(win)), '{:.2f}', 'boundary cost (nats)', 'SR')

# --- supplement S3: alternative-topology surprisal differentials -------------
# A complete graph and a uniform cycle have no community structure, so their
# within- vs cross-"wing" differential is zero by symmetry. Computed, not asserted.
def _topo_diff(A):
    P_ = A / A.sum(1, keepdims=True)
    Ph_ = (1 - 0.80) * P_ @ np.linalg.inv(np.eye(len(P_)) - 0.80 * P_)
    win_, btw_ = [], []
    for i in range(len(A)):
        for j in range(len(A)):
            if A[i, j] > 0:
                (win_ if (i < 4) == (j < 4) else btw_).append(-np.log(Ph_[i, j]))
    return (np.mean(btw_) - np.mean(win_)) if (win_ and btw_) else 0.0
_A_k8 = np.ones((8, 8)) - np.eye(8)
_A_cyc = np.zeros((8, 8))
for _i in range(8):
    _A_cyc[_i, (_i + 1) % 8] = 1; _A_cyc[(_i + 1) % 8, _i] = 1
emit('TopoKEightDiff', abs(_topo_diff(_A_k8)), '{:.2f}', 'K8 within-vs-cross differential (nats)', 'SR on alternative topology')
emit('TopoCycleDiff', abs(_topo_diff(_A_cyc)), '{:.2f}', 'cycle within-vs-cross differential (nats)', 'SR on alternative topology')
emit('SurpWithinShort', float(np.mean(win)), '{:.2f}', 'within-wing surprisal, 2dp (load map)', 'SR')
emit('SurpCrossShort', float(np.mean(crs)), '{:.2f}', 'cross-wing surprisal, 2dp (load map)', 'SR')  # 1.926 -> 1.93

z = np.load(DATA / 'rplan' / 'rplan_dkl_full.npz')
cols = list(z['col_names'])
d8 = z['results'][:, cols.index('d_kl_eta0.8')]
fin = np.isfinite(d8)
emit('RplanN', len(d8), '{:.0f}', 'RPLAN corpus size', 'RPLAN')
emit('RplanNValid', int(fin.sum()), '{:.0f}', 'RPLAN plans with valid D_KL', 'RPLAN')
emit('RplanPct', (d8[fin] < DKL).mean() * 100, '{:.1f}', 'VR percentile within RPLAN', 'RPLAN')
emit('RplanMedian', float(np.median(d8[fin])), '{:.3f}', 'RPLAN median D_KL', 'RPLAN')
# --- supplement S1: IQR, per-room-count medians, 8-room tail, eta sensitivity ---
emit('RplanIQRlo', float(np.percentile(d8[fin], 25)), '{:.3f}', 'RPLAN D_KL IQR lower', 'RPLAN')
emit('RplanIQRhi', float(np.percentile(d8[fin], 75)), '{:.3f}', 'RPLAN D_KL IQR upper', 'RPLAN')
_nrooms = z['results'][:, cols.index('n_rooms')]
_RW = {4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight'}
for _k, _w in _RW.items():
    emit(f'RplanMedR{_w}', float(np.median(d8[fin & (_nrooms == _k)])), '{:.3f}',
         f'RPLAN median D_KL, {_k}-room plans', 'RPLAN')
    emit(f'RplanNR{_w}', int(np.sum(fin & (_nrooms == _k))), '{:.0f}', f'RPLAN {_k}-room plans with valid D_KL', 'RPLAN')
emit('RplanEightRoomAbove', int((d8[fin & (_nrooms == 8)] > DKL).sum()), '{:.0f}',
     'RPLAN 8-room plans above the VR graph', 'RPLAN')
for _c, _nm in [('d_kl_eta0.5', 'RplanMedEtaLo'), ('d_kl_eta0.95', 'RplanMedEtaHi')]:
    _d = z['results'][:, cols.index(_c)]
    _f = np.isfinite(_d)
    emit(_nm, float(np.median(_d[_f])), '{:.2f}', 'RPLAN median D_KL at sweep endpoint', 'RPLAN')


# ---- analysis frames ------------------------------------------------------- #
_log('loading analysis frames...')
lew = pd.read_csv(DATA / 'long_events_wing_v2.csv')
lew['chrono_trial'] = lew['trial']
lew['cond'] = (lew['condition'] == 'Structured').astype(int)
sw = pd.read_csv(DATA / 'switch_analysis_v2.csv').dropna(subset=['is_switch'])
sw['cond'] = (sw['condition'] == 'Structured').astype(int)
sw['is_switch_i'] = sw['is_switch'].astype(int)
fls = pd.read_csv(DATA / 'fire_level_surprisal_v2.csv')
if 'lynn_surprisal' in fls.columns and 'surprisal' not in fls.columns:
    fls['surprisal'] = fls['lynn_surprisal']
fls['cond'] = (fls['condition'] == 'Structured').astype(int)
fc = pd.read_csv(DATA / 'fires_corrected.csv')
fc['cross'] = ((fc['prev_room_immed'].le(4)) != (fc['fire_room'].le(4))).astype(int)
dr = fc[(fc['dist'] == 1) & fc['time_C'].between(0.5, 30)].copy()
dr = dr.sort_values(['subject', 'fire_n']).reset_index(drop=True)
dr['log_time'] = np.log(dr['time_C'])
dr['cond'] = (dr['condition'] == 'Structured').astype(int)
dr['surprisal'] = [Ssym[i - 1, j - 1] for i, j in zip(dr.prev_room_immed, dr.fire_room)]
bdy = dr[dr.fire_room.isin([3, 4, 5, 6])].copy()
locked = [s for s, g in lew.groupby('subject') if g['wing'].nunique() == 1]

# ---- P5: overall learning slopes ------------------------------------------- #
sb = []
for s, g in lew.groupby('subject'):
    if len(g) < 3:
        continue
    sb.append(dict(condition=g['condition'].iloc[0],
                   overall=st.linregress(g['chrono_trial'].astype(float), g['log_time']).slope,
                   wing=st.linregress(g['wing_trial'].astype(float), g['log_time']).slope))
sb = pd.DataFrame(sb)
Sr, Ur = sb[sb.condition == 'Structured'], sb[sb.condition == 'Unstructured']
tt = st.ttest_ind(Sr['overall'], Ur['overall'], equal_var=False)
va, vb, na, nb = Sr['overall'].var(ddof=1), Ur['overall'].var(ddof=1), len(Sr), len(Ur)
dfw = (va/na + vb/nb) ** 2 / ((va/na) ** 2/(na-1) + (vb/nb) ** 2/(nb-1))
emit('WelchChronoT', tt.statistic, '{:.2f}', 'Welch t, chrono learning slopes', 'per-subject OLS + Welch t')
emit('WelchChronoDf', dfw, '{:.1f}', 'Welch df', 'Welch t')
emit('WelchChronoP', tt.pvalue, '{:.2f}', 'Welch p', 'Welch t')

# ---- P6 / P7: wing interaction --------------------------------------------- #
_log('wing interaction (LMM-RI/RS/GEE/OLS + permutation)...')
mfull = fit_lmm('log_time ~ chrono_trial + wing_trial*cond', lew)
ci = mfull.conf_int().loc['wing_trial:cond']
wing_beta = mfull.params['wing_trial:cond']
emit('WingBetaMain', wing_beta, '{:.3f}', 'wing x condition beta (LMM-RI)', 'LMM random-intercept')
emit_p('WingPMain', mfull.pvalues['wing_trial:cond'], 'wing x condition p (LMM-RI)', 'LMM random-intercept')
emit('WingCIlo', ci[0], '{:.3f}', 'wing beta 95% CI low', 'LMM random-intercept')
emit('WingCIhi', ci[1], '{:.3f}', 'wing beta 95% CI high', 'LMM random-intercept')
emit('ChronoTrialBeta', mfull.params['chrono_trial'], '{:.4f}', 'chronological-trial beta (primary wing model)', 'LMM random-intercept')
emit('ChronoTrialP', mfull.pvalues['chrono_trial'], '{:.3f}', 'chronological-trial p (primary wing model)', 'LMM random-intercept')
emit('WingTrialUnstrucBeta', mfull.params['wing_trial'], '{:.4f}', 'within-wing-trial slope, Unstructured reference (primary wing model)', 'LMM random-intercept')
emit('WingTrialUnstrucP', mfull.pvalues['wing_trial'], '{:.3f}', 'within-wing-trial slope p, Unstructured reference', 'LMM random-intercept')
emit('CondMainBeta', mfull.params['cond'], '{:.3f}', 'condition main effect beta (primary wing model)', 'LMM random-intercept')
emit('CondMainP', mfull.pvalues['cond'], '{:.3f}', 'condition main effect p (primary wing model)', 'LMM random-intercept')
emit('WingBetaRS', fit_lmm('log_time ~ chrono_trial + wing_trial*cond', lew,
                           '1 + wing_trial').params['wing_trial:cond'],
     '{:.3f}', 'wing beta (LMM random-slope)', 'LMM random-slope')

# GEE and cluster-robust OLS
_gee = smf.gee('log_time ~ chrono_trial + wing_trial*cond', 'subject', lew,
               cov_struct=sm.cov_struct.Exchangeable()).fit()
emit('WingBetaGEE', _gee.params['wing_trial:cond'], '{:.3f}', 'wing beta (GEE)', 'GEE exchangeable')
_ols = smf.ols('log_time ~ chrono_trial + wing_trial*cond', lew).fit(
    cov_type='cluster', cov_kwds={'groups': lew['subject']})
emit('WingBetaOLS', _ols.params['wing_trial:cond'], '{:.3f}', 'wing beta (OLS cluster-robust)', 'OLS cluster-robust')
emit('WingPOLS', _ols.pvalues['wing_trial:cond'], '{:.3f}', 'wing p (OLS cluster-robust)', 'OLS cluster-robust')

nullw = np.load(DATA / 'perm_null_wing_n35.npy')
# (k+1)/(N+1): the standard unbiased permutation p-value (Phipson & Smyth 2010).
# The observed statistic is itself one realisation, so a permutation p is never
# k/N; the +1 also avoids a hard zero and a rounding tie at k/N.
pw = float((np.sum(np.abs(nullw) >= abs(wing_beta)) + 1) / (len(nullw) + 1))
emit('WingPperm', pw, '{:.3f}', 'wing permutation p', 'permutation null (2000)')
emit('WingBeyondPct', (np.abs(nullw) < abs(wing_beta)).mean() * 100, '{:.1f}',
     'wing beta beyond X% of permutations', 'permutation null (2000)')

l2 = lew.copy(); l2['wing_trial_sq'] = l2['wing_trial'] ** 2
mq = fit_lmm('log_time ~ chrono_trial + wing_trial*cond + wing_trial_sq*cond', l2)
emit('WingQuadBeta', mq.params['wing_trial_sq:cond'], '{:.4f}', 'quadratic curvature beta', 'LMM quadratic')
emit('WingQuadP', mq.pvalues['wing_trial_sq:cond'], '{:.3f}', 'quadratic curvature p', 'LMM quadratic')

s2, u2 = Sr['wing'], Ur['wing']
sp = np.sqrt(((len(s2)-1)*s2.var() + (len(u2)-1)*u2.var()) / (len(s2)+len(u2)-2))
emit('WingCohenD', (s2.mean()-u2.mean())/sp, '{:.2f}', "Cohen's d, wing slopes", "Cohen's d")
emit('WingMWP', st.mannwhitneyu(s2, u2).pvalue, '{:.3f}', 'wing Mann-Whitney two-sided p', 'Mann-Whitney')
_mex = fit_lmm('log_time ~ chrono_trial + wing_trial*cond', lew[~lew.subject.isin(locked)])
emit('WingBetaExclLocked', _mex.params['wing_trial:cond'],
     '{:.3f}', 'wing beta excluding wing-locked subjects', 'LMM random-intercept')
emit_p('WingPExclLocked', _mex.pvalues['wing_trial:cond'],
       'wing p excluding wing-locked subjects', 'LMM random-intercept')

# ---- P8: individual differences -------------------------------------------- #
ind = []
for s, g in lew.groupby('subject'):
    if len(g) < 2 or g['wing_trial'].std() == 0:
        continue
    sl = st.linregress(g['wing_trial'].astype(float), g['log_time'].astype(float)).slope
    pv = g['prev_wing'].fillna('').astype(str).values
    nx = int(np.sum((pv != '') & (pv != g['wing'].values)))
    ind.append(dict(condition=g['condition'].iloc[0], slope=sl, cross_wing=nx))
ind = pd.DataFrame(ind)
iS, iU = ind[ind.condition == 'Structured'], ind[ind.condition == 'Unstructured']
emit('IndRStruc', st.pearsonr(iS.cross_wing, iS.slope)[0], '{:.2f}', 'r: cross-wing vs slope (Structured)', 'Pearson r')
emit('IndNStruc', len(iS), '{:.0f}', 'n Structured (individual diffs)', 'Pearson r')
emit('IndRUnstruc', st.pearsonr(iU.cross_wing, iU.slope)[0], '{:.2f}', 'r: cross-wing vs slope (Unstructured)', 'Pearson r')
srt = iS.sort_values('slope')
fast, slow = srt.head(9), srt.tail(9)
emit('IndFastCross', fast.cross_wing.mean(), '{:.1f}', '9 fastest: mean cross-wing count', 'median split')
emit('IndSlowCross', slow.cross_wing.mean(), '{:.1f}', '9 slowest: mean cross-wing count', 'median split')
spd = np.sqrt(((8)*fast.cross_wing.var() + (8)*slow.cross_wing.var()) / 16)
emit('IndCohenD', (fast.cross_wing.mean()-slow.cross_wing.mean())/spd, '{:.2f}', "Cohen's d, fast vs slow", "Cohen's d")
emit('IndFastSlowP', st.ttest_ind(fast.cross_wing, slow.cross_wing, equal_var=False).pvalue, '{:.2f}', 'Welch p, fast vs slow cross-wing counts', 'Welch t')
emit('IndNFast', len(fast), '{:.0f}', 'Structured fast learners (median split)', 'median split')
emit('IndNSlow', len(slow), '{:.0f}', 'Structured slow learners (median split)', 'median split')

# ---- P11: switch cost ------------------------------------------------------ #
_log('switch cost (LMM-RI/RS/GEE + permutation)...')
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = sw[sw.condition == cd]
    sty = g[g.is_switch_i == 0]['time_s'].mean()
    swi = g[g.is_switch_i == 1]['time_s'].mean()
    emit(f'Switch{tag}Stay', sty, '{:.2f}', f'{cd} stay time (s)', 'group means')
    emit(f'Switch{tag}Switch', swi, '{:.2f}', f'{cd} switch time (s)', 'group means')
    emit(f'Switch{tag}Pct', (swi-sty)/sty*100, '{:.0f}', f'{cd} switch cost (%)', 'group means')
_msw = fit_lmm('log_time ~ wing_trial + is_switch_i*cond', sw)
sw_beta = _msw.params['is_switch_i:cond']
emit('SwitchBetaMain', sw_beta, '{:.3f}', 'switch x condition beta (LMM-RI)', 'LMM random-intercept')
emit('SwitchPMain', _msw.pvalues['is_switch_i:cond'], '{:.3f}', 'switch x condition p (LMM-RI)', 'LMM random-intercept')
emit('SwitchBetaRS', fit_lmm('log_time ~ wing_trial + is_switch_i*cond', sw,
                             '1 + is_switch_i').params['is_switch_i:cond'],
     '{:.3f}', 'switch beta (LMM random-slope)', 'LMM random-slope')
_geeS = smf.gee('log_time ~ wing_trial + is_switch_i*cond', 'subject', sw,
                cov_struct=sm.cov_struct.Exchangeable()).fit()
emit('SwitchBetaGEE', _geeS.params['is_switch_i:cond'], '{:.3f}', 'switch beta (GEE)', 'GEE exchangeable')
nulls = np.load(DATA / 'perm_null_switch_n35.npy')
ps = float((np.sum(np.abs(nulls) >= abs(sw_beta)) + 1) / (len(nulls) + 1))
emit('SwitchPperm', ps, '{:.3f}', 'switch permutation p', 'permutation null (2000)')
emit('SwitchBeyondPct', (np.abs(nulls) < abs(sw_beta)).mean() * 100, '{:.1f}',
     'switch beta percentile within permutation null', 'permutation null (2000)')
sc = []
for s, g in sw.groupby('subject'):
    a, b = g[g.is_switch_i == 0]['time_s'], g[g.is_switch_i == 1]['time_s']
    if len(a) and len(b):
        sc.append(dict(condition=g['condition'].iloc[0], cost=b.mean()-a.mean()))
sc = pd.DataFrame(sc)
cS, cU = sc[sc.condition == 'Structured']['cost'], sc[sc.condition == 'Unstructured']['cost']
spc = np.sqrt(((len(cS)-1)*cS.var() + (len(cU)-1)*cU.var()) / (len(cS)+len(cU)-2))
emit('SwitchCohenD', (cS.mean()-cU.mean())/spc, '{:.2f}', "Cohen's d, switch cost", "Cohen's d")
emit('SwitchCostWelchP', st.ttest_ind(cS, cU, equal_var=False).pvalue, '{:.3f}', 'Welch p, per-subject switch cost Structured vs Unstructured', 'Welch t')
emit('SwitchWingTrialBeta', _msw.params['wing_trial'], '{:.4f}', 'within-wing-trial beta in the switch model', 'LMM random-intercept')
emit_p('SwitchWingTrialP', _msw.pvalues['wing_trial'], 'within-wing-trial p in the switch model', 'LMM random-intercept')
emit('SwitchBaseBeta', _msw.params['is_switch_i'], '{:.3f}', 'switch main effect (Unstructured reference) in the switch model', 'LMM random-intercept')
emit('SwitchBaseP', _msw.pvalues['is_switch_i'], '{:.3f}', 'switch main effect p (Unstructured reference)', 'LMM random-intercept')
emit('SwitchCondMainBeta', _msw.params['cond'], '{:.3f}', 'condition main effect in the switch model', 'LMM random-intercept')
emit('SwitchCondMainP', _msw.pvalues['cond'], '{:.3f}', 'condition main effect p in the switch model', 'LMM random-intercept')
msx = fit_lmm('log_time ~ wing_trial + is_switch_i*cond', sw[~sw.subject.isin(locked)])
emit('SwitchBetaExclLocked', msx.params['is_switch_i:cond'], '{:.3f}', 'switch beta excl wing-locked', 'LMM random-intercept')
emit('SwitchPExclLocked', msx.pvalues['is_switch_i:cond'], '{:.3f}', 'switch p excl wing-locked', 'LMM random-intercept')

# ---- P15: boundary cost ---------------------------------------------------- #
_log('boundary cost + surprisal correlations...')
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = bdy[bdy.condition == cd]
    cm = g[g['cross'] == 1]['time_C'].median()
    wm = g[g['cross'] == 0]['time_C'].median()
    emit(f'Bdy{tag}Cross', cm, '{:.2f}', f'{cd} cross-wing median (s)', 'medians')
    emit(f'Bdy{tag}Within', wm, '{:.2f}', f'{cd} within-wing median (s)', 'medians')
    emit(f'Bdy{tag}Cost', cm-wm, '{:.2f}', f'{cd} boundary cost (s)', 'medians')
    emit(f'Bdy{tag}CrossN', int((g['cross'] == 1).sum()), '{:.0f}', f'{cd} boundary-room fires entered via a cross-wing edge', 'counts')
    emit(f'Bdy{tag}WithinN', int((g['cross'] == 0).sum()), '{:.0f}', f'{cd} boundary-room fires entered via a within-wing edge', 'counts')
    _mwp = st.mannwhitneyu(g[g['cross'] == 1]['time_C'],
                           g[g['cross'] == 0]['time_C']).pvalue
    if cd == 'Structured':
        emit('BdyMWP', _mwp, '{:.3f}', 'boundary Mann-Whitney p (Structured)', 'Mann-Whitney')
    else:
        emit('BdyUnstrucMWP', _mwp, '{:.3f}', 'boundary Mann-Whitney p (Unstructured)', 'Mann-Whitney')
mb = fit_lmm('log_time ~ cross*cond + C(fire_room)', bdy)
emit('BdyBeta', mb.params['cross:cond'], '{:.3f}', 'boundary cross x cond beta', 'LMM + room FE')
emit('BdyP', mb.pvalues['cross:cond'], '{:.3f}', 'boundary cross x cond p', 'LMM + room FE')
emit('BdyNFires', len(bdy), '{:.0f}', 'boundary-room fires (n)', 'filter')
emit('BdyNStruc', int((bdy.condition == 'Structured').sum()), '{:.0f}', 'boundary fires, Structured', 'filter')
emit('BdyNUnstruc', int((bdy.condition == 'Unstructured').sum()), '{:.0f}', 'boundary fires, Unstructured', 'filter')

# ---- P16: surprisal-time correlation + the sign-reversal contrast ---------- #
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = dr[dr.condition == cd]
    rs, pp = st.spearmanr(g['surprisal'], g['time_C'])
    emit(f'SurpTime{tag}Rs', rs, '{:.3f}', f'{cd} surprisal-time Spearman r_s', 'Spearman (snapped)')
    emit_p(f'SurpTime{tag}P', pp, f'{cd} surprisal-time p', 'Spearman (snapped)')
    # Unstructured surprisal-time p is displayed as a bound (p < 10^-4), not a value.
# The per-fire Spearman pools 948 fires across 35 subjects; the between-condition
# contrast is therefore tested at the subject level (per-subject r_s, Welch t) and
# with a fire-level mixed model carrying the subject intercept, not with a pooled
# Fisher r-to-z that treats fires as independent.
_rs_subj = []
for s_, g_ in dr.groupby('subject'):
    if g_['surprisal'].nunique() > 1 and len(g_) >= 5:
        _rs_subj.append(dict(condition=g_['condition'].iloc[0], rs=st.spearmanr(g_['surprisal'], g_['time_C'])[0]))
_rs_subj = pd.DataFrame(_rs_subj)
_rsS = _rs_subj[_rs_subj.condition == 'Structured']['rs']; _rsU = _rs_subj[_rs_subj.condition == 'Unstructured']['rs']
emit('SurpTimeSubjMeanStruc', _rsS.mean(), '{:.2f}', 'mean per-subject surprisal-time r_s, Structured', 'per-subject Spearman')
emit('SurpTimeSubjMeanUnstruc', _rsU.mean(), '{:.2f}', 'mean per-subject surprisal-time r_s, Unstructured', 'per-subject Spearman')
_tt_rs = st.ttest_ind(_rsS, _rsU, equal_var=False)
emit('SurpTimeSubjT', _tt_rs.statistic, '{:.2f}', 'Welch t, per-subject r_s Structured vs Unstructured', 'Welch t')
emit('SurpTimeSubjP', _tt_rs.pvalue, '{:.3f}', 'Welch p, per-subject r_s Structured vs Unstructured', 'Welch t')
emit('SurpTimeSubjNStruc', len(_rsS), '{:.0f}', 'Structured subjects in the per-subject r_s contrast', 'per-subject Spearman')
emit('SurpTimeSubjNUnstruc', len(_rsU), '{:.0f}', 'Unstructured subjects in the per-subject r_s contrast', 'per-subject Spearman')
_mcx = fit_lmm('log_time ~ cross*cond', dr)
emit('CrossAllBeta', _mcx.params['cross:cond'], '{:.2f}', 'cross x cond beta on all direct-edge fires (no room FE)', 'LMM random-intercept')
emit_p('CrossAllP', _mcx.pvalues['cross:cond'], 'cross x cond p on all direct-edge fires (no room FE)', 'LMM random-intercept')
for cd, tag in [('Unstructured', 'Unstruc'), ('Structured', 'Struc')]:
    mm = fit_lmm('log_time ~ cross + C(fire_room)', dr[dr.condition == cd])
    emit(f'CrossFE{tag}Beta', mm.params['cross'], '{:.2f}', f'{cd} cross | room-FE beta', 'LMM + room FE')
    emit(f'CrossFE{tag}P', mm.pvalues['cross'], '{:.2f}', f'{cd} cross | room-FE p', 'LMM + room FE')

# ---- P17: learning curves -------------------------------------------------- #
def _exp(k, T0, A_, tau):
    return T0 + A_ * np.exp(-k / tau)
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    su = dr[dr.condition == cd].sort_values(['subject', 'fire_n']).copy()
    su['k'] = su.groupby('subject').cumcount()
    gr = su.groupby('k')['time_C'].agg(['median', 'count']).reset_index()
    gr = gr[gr['count'] >= 4]
    pp, _ = curve_fit(_exp, gr['k'].values.astype(float), gr['median'].values,
                      p0=[3.0, 3.0, 5.0], bounds=([0, -5, 0.5], [15, 25, 100]), maxfev=10000)
    emit(f'Tau{tag}', pp[2], '{:.0f}' if cd == 'Structured' else '{:.0f}', f'{cd} learning time constant (fires)', 'exponential fit')
    emit(f'Asymptote{tag}', pp[0], '{:.2f}', f'{cd} learning asymptote (s)', 'exponential fit')


def _exp_fit_frame(su):
    su = su.sort_values(['subject', 'fire_n']).copy()
    su['k'] = su.groupby('subject').cumcount()
    gr = su.groupby('k')['time_C'].agg(['median', 'count']).reset_index()
    gr = gr[gr['count'] >= 4]
    pp_, _ = curve_fit(_exp, gr['k'].values.astype(float), gr['median'].values,
                       p0=[3.0, 3.0, 5.0], bounds=([0, -5, 0.5], [15, 25, 100]), maxfev=10000)
    return pp_


_log('Fig 5c exponential fits: subject-cluster bootstrap (500)...')
_rngE = np.random.default_rng(5)
_bootE = {'Structured': [], 'Unstructured': []}
for cd in ['Structured', 'Unstructured']:
    _dc = dr[dr.condition == cd]
    _subs = _dc.subject.unique()
    for _ in range(500):
        _pick = _rngE.choice(_subs, len(_subs), replace=True)
        _db = pd.concat([_dc[_dc.subject == s_].assign(subject=f'{s_}_{k_}') for k_, s_ in enumerate(_pick)], ignore_index=True)
        try:
            _bootE[cd].append(_exp_fit_frame(_db))
        except Exception:
            pass
_bS, _bU = np.array(_bootE['Structured']), np.array(_bootE['Unstructured'])
for tag, _b in [('Struc', _bS), ('Unstruc', _bU)]:
    _lo, _hi = np.percentile(_b[:, 2], [2.5, 97.5])
    emit(f'Tau{tag}CIlo', _lo, '{:.0f}', f'{tag} tau bootstrap 95% CI low (fires)', 'subject bootstrap')
    emit(f'Tau{tag}CIhi', _hi, '{:.0f}', f'{tag} tau bootstrap 95% CI high (fires)', 'subject bootstrap')
_nb = min(len(_bS), len(_bU))
_dfloor = _bS[:_nb, 0] - _bU[:_nb, 0]
emit('AsymptoteDiffCIlo', np.percentile(_dfloor, 2.5), '{:.1f}', 'Structured-minus-Unstructured floor, bootstrap 95% CI low (s)', 'subject bootstrap')
emit('AsymptoteDiffCIhi', np.percentile(_dfloor, 97.5), '{:.1f}', 'Structured-minus-Unstructured floor, bootstrap 95% CI high (s)', 'subject bootstrap')

# ---- P22: habit interference ----------------------------------------------- #
nbj = pd.read_csv(DATA / 'fires_with_nobj.csv')
# Harmonized to all 23 subjects carrying the Rooms-column-B n_obj annotation
# (14-36). fires_with_nobj was regenerated with the authors' own parser after
# removing a filename-regex / subject-cap artefact that had excluded the
# later-added 1U31-style sessions and U36; it reproduces the previous
# 17-subject numbers on subjects 14-30 exactly (PROVENANCE Addendum 28). The
# table is already the direct-edge (dist==1), 0.5-30 s censored fire set, so
# the habit sample is taken from it directly rather than merged onto dr
# (which remains the 1-30 direct-edge cohort for the boundary analyses).
dn = nbj[(nbj['dist'] == 1) & (nbj['time_C'].between(0.5, 30))].copy()
dn['cross'] = ((dn['prev_room_immed'] <= 4) != (dn['fire_room'] <= 4)).astype(int)
for cd, tag, has_pct in [('Structured', 'Struc', True), ('Unstructured', 'Unstruc', False)]:
    g = dn[dn.condition == cd]
    c1, w1 = g[g['cross'] == 1]['n_obj'], g[g['cross'] == 0]['n_obj']
    emit(f'Habit{tag}Cross', c1.mean(), '{:.2f}', f'{cd} cross-wing mean n_obj', 'group means')
    emit(f'Habit{tag}Within', w1.mean(), '{:.2f}', f'{cd} within-wing mean n_obj', 'group means')
    emit(f'Habit{tag}CrossN', len(c1), '{:.0f}', f'{cd} cross-wing annotated fires', 'counts')
    emit(f'Habit{tag}WithinN', len(w1), '{:.0f}', f'{cd} within-wing annotated fires', 'counts')
    emit(f'Habit{tag}P', st.mannwhitneyu(c1, w1).pvalue, '{:.3f}' if cd == 'Unstructured' else '{:.2f}',
         f'{cd} habit Mann-Whitney p', 'Mann-Whitney')
    if has_pct:
        emit('HabitCrossPct', (c1 >= 2).mean()*100, '{:.1f}', '% cross with n_obj>=2', 'group proportions')
        emit('HabitWithinPct', (w1 >= 2).mean()*100, '{:.1f}', '% within with n_obj>=2', 'group proportions')

# ---- P26: mean first-passage time ------------------------------------------ #
def _mfpt(Pm, target):
    idx = [i for i in range(8) if i not in target]
    Q = Pm[np.ix_(idx, idx)]
    t = np.linalg.solve(np.eye(len(idx)) - Q, np.ones(len(idx)))
    return {idx[k]: t[k] for k in range(len(idx))}
Mfp = {}
Mfp.update(_mfpt(P, set(range(4, 8))))
Mfp.update(_mfpt(P, set(range(0, 4))))
emit('MfptInterior', np.mean([Mfp[i] for i in [0, 1, 6, 7]]), '{:.1f}', 'MFPT interior rooms (steps)', 'MFPT')
emit('MfptBoundary', np.mean([Mfp[i] for i in [2, 3, 4, 5]]), '{:.1f}', 'MFPT boundary rooms (steps)', 'MFPT')
emit('MfptMean', np.mean(list(Mfp.values())), '{:.2f}', 'MFPT graph-wide mean (steps)', 'MFPT')
# Fires ignite every five room visits, so the random-walk reference for 'next fire in
# the same wing' is the FIVE-step same-wing probability under the uniform walk
# (stationary start), not the one-step edge fraction 10/12.
def _same_wing_k(Pm, k):
    Pk = np.linalg.matrix_power(Pm, k)
    return float(np.mean([Pk[i, :4].sum() if i < 4 else Pk[i, 4:].sum() for i in range(8)]))
emit('SameWingRWOne', _same_wing_k(P, 1), '{:.2f}', 'P(same wing) after ONE random-walk step (edge fraction 10/12)', 'random walk')
emit('SameWingRW', _same_wing_k(P, 5), '{:.2f}', 'P(same wing) after FIVE random-walk steps (the fire schedule)', 'random walk')
_gap = fc.sort_values(['subject', 'fire_n']).groupby('subject')['rooms_pos'].diff().dropna()
emit('FireSpacingMean', float(_gap.mean()), '{:.1f}', 'mean room-visit spacing between consecutive fires', 'room sequences')
per = sw.groupby('subject').apply(lambda g: 1 - g['is_switch_i'].mean())
cof = sw.drop_duplicates('subject').set_index('subject')['condition']
pS = per[[s for s in per.index if cof[s] == 'Structured']]
pU = per[[s for s in per.index if cof[s] == 'Unstructured']]
emit('SameWingStruc', pS.mean(), '{:.2f}', 'empirical P(same wing), Structured', 'empirical')
emit('SameWingUnstruc', pU.mean(), '{:.2f}', 'empirical P(same wing), Unstructured', 'empirical')
ttw = st.ttest_ind(pS, pU, equal_var=False)
emit('SameWingT', ttw.statistic, '{:.2f}', 'Welch t, wing mixing', 'Welch t')
emit('SameWingP', ttw.pvalue, '{:.3f}', 'Welch p, wing mixing', 'Welch t')
_rw5 = _same_wing_k(P, 5)
emit('SameWingStrucVsRWp', st.ttest_1samp(pS, _rw5).pvalue, '{:.2f}', 'Structured P(same wing) vs 5-step random walk, one-sample t p', 'one-sample t')
emit('SameWingUnstrucVsRWp', st.ttest_1samp(pU, _rw5).pvalue, '{:.3f}', 'Unstructured P(same wing) vs 5-step random walk, one-sample t p', 'one-sample t')
emit('SameWingStrucVsRWt', st.ttest_1samp(pS, _rw5).statistic, '{:.2f}', 'Structured vs 5-step baseline, t', 'one-sample t')
emit('SameWingUnstrucVsRWt', st.ttest_1samp(pU, _rw5).statistic, '{:.2f}', 'Unstructured vs 5-step baseline, t', 'one-sample t')

# ---- P29 / P30: equipment errors + motor decomposition --------------------- #
tab = []
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = dr[dr.condition == cd]
    tab.append([(g['time_C'] > 5).sum(), (g['time_C'] <= 5).sum()])
    emit(f'Equip{tag}Pct', (g['time_C'] > 5).mean()*100, '{:.1f}', f'{cd} % fires > 5 s', 'proportions')
c2, p2, _, _ = st.chi2_contingency(tab, correction=True)
emit('EquipChi', c2, '{:.2f}', 'chi2(1) fires > 5 s by condition (fire-level)', 'chi-square')
emit('EquipP', p2, '{:.2f}', 'p, fires > 5 s by condition (fire-level)', 'chi-square')
emit('EquipNFires', len(dr), '{:.0f}', 'fires entering the > 5 s proxy comparison', 'proportions')
_eq_subj = dr.groupby(['subject', 'condition']).apply(lambda g: (g['time_C'] > 5).mean(), include_groups=False).reset_index(name='p')
emit('EquipSubjP', st.ttest_ind(_eq_subj[_eq_subj.condition == 'Structured']['p'],
                                _eq_subj[_eq_subj.condition == 'Unstructured']['p'], equal_var=False).pvalue,
     '{:.2f}', 'per-subject Welch p, fraction of fires > 5 s', 'Welch t')
# The raw logs carry an explicit object-fall ('Obj Fall') flag for sessions U14-U36.
_dl = lew[lew['delay'].notna()].copy()
_dl['fall'] = (_dl['delay'].astype(str).str.strip().str.lower() == 'obj fall').astype(int)
emit('ObjFallNFires', len(_dl), '{:.0f}', 'fires with the object-fall annotation', 'Methods')
emit('ObjFallNSubj', _dl.subject.nunique(), '{:.0f}', 'subjects with the object-fall annotation', 'Methods')
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    emit(f'ObjFall{tag}Pct', _dl[_dl.condition == cd]['fall'].mean() * 100, '{:.1f}', f'{cd} % annotated fires flagged Obj Fall', 'proportions')
_ft = [[int(_dl[(_dl.condition == cd)]['fall'].sum()), int((_dl.condition == cd).sum() - _dl[(_dl.condition == cd)]['fall'].sum())]
       for cd in ['Structured', 'Unstructured']]
_c2f, _p2f, _, _ = st.chi2_contingency(_ft, correction=True)
emit('ObjFallChi', _c2f, '{:.2f}', 'chi2(1) Obj Fall by condition', 'chi-square')
emit('ObjFallP', _p2f, '{:.2f}', 'p, Obj Fall by condition', 'chi-square')
_of_subj = _dl.groupby(['subject', 'condition'])['fall'].mean().reset_index()
emit('ObjFallSubjP', st.ttest_ind(_of_subj[_of_subj.condition == 'Structured']['fall'],
                                  _of_subj[_of_subj.condition == 'Unstructured']['fall'], equal_var=False).pvalue,
     '{:.2f}', 'per-subject Welch p, Obj Fall rate', 'Welch t')
_mfall = fit_lmm('time_s ~ fall', _dl)
emit('ObjFallPenalty', _mfall.params['fall'], '{:.1f}', 'mean extra time-to-extinguish on Obj Fall fires (s, LMM)', 'LMM')
emit('ObjFallPenaltySE', _mfall.bse['fall'], '{:.1f}', 'SE of the Obj Fall penalty (s)', 'LMM')


def motor_share(data, covar, exclude=None, n_boot=400, seed=11):
    d = data.copy()
    if exclude:
        d = d[~d['subject'].isin(exclude)]
    d = d[d[covar].notna()].copy()
    d['mcov'] = np.log(d[covar] + 1.0)
    base = fit_lmm('log_time ~ chrono_trial + wing_trial*cond', d).params['wing_trial:cond']
    adj = fit_lmm('log_time ~ chrono_trial + wing_trial*cond + mcov', d).params['wing_trial:cond']
    rng, subs, boot = np.random.default_rng(seed), d['subject'].unique(), []
    for _ in range(n_boot):
        pick = rng.choice(subs, len(subs), replace=True)
        db = pd.concat([d[d['subject'] == s] for s in pick], ignore_index=True)
        try:
            bb = fit_lmm('log_time ~ chrono_trial + wing_trial*cond', db).params['wing_trial:cond']
            ba = fit_lmm('log_time ~ chrono_trial + wing_trial*cond + mcov', db).params['wing_trial:cond']
            boot.append((bb - ba) / bb * 100)
        except Exception:
            pass
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(pct=(base - adj) / base * 100, lo=lo, hi=hi)


_log('motor decomposition (bootstrap x2, ~slowest step)...')
_mn = motor_share(lew, 'n_obj')
emit('MotorNobjPct', _mn['pct'], '{:.1f}', 'motor % (furniture covariate)', 'covariate decomposition + bootstrap')
emit('MotorNobjLo', _mn['lo'], '{:.1f}', 'motor CI low (furniture)', 'covariate decomposition + bootstrap')
emit('MotorNobjHi', _mn['hi'], '{:.1f}', 'motor CI high (furniture)', 'covariate decomposition + bootstrap')
_mp = motor_share(lew, 'path_length')
emit('MotorPathPct', _mp['pct'], '{:.1f}', 'motor % (path length)', 'covariate decomposition + bootstrap')
emit('MotorPathLo', _mp['lo'], '{:.1f}', 'motor CI low (path)', 'covariate decomposition + bootstrap')
emit('MotorPathHi', _mp['hi'], '{:.1f}', 'motor CI high (path)', 'covariate decomposition + bootstrap')

# ---- P34: per-edge map ----------------------------------------------------- #
ed = []
for i in range(8):
    for j in range(i + 1, 8):
        if A[i, j] == 0:
            continue
        for cd in ['Structured', 'Unstructured']:
            sub = dr[(dr.condition == cd) &
                     (((dr.prev_room_immed == i+1) & (dr.fire_room == j+1)) |
                      ((dr.prev_room_immed == j+1) & (dr.fire_room == i+1)))]
            if len(sub) >= 3:
                ed.append({'condition': cd, 'surprisal': Ssym[i, j], 'median_time': sub.time_C.median()})
ed = pd.DataFrame(ed)
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    e = ed[ed.condition == cd]
    emit(f'PerEdge{tag}Rs', st.spearmanr(e['surprisal'], e['median_time'])[0], '{:.2f}', f'{cd} per-edge Spearman r_s', 'Spearman (snapped)')

# ---- Methods --------------------------------------------------------------- #
pf = lew.groupby('subject').size()
emit('FiresMean', pf.mean(), '{:.1f}', 'mean fires per session', 'Methods')
emit('FiresMin', pf.min(), '{:.0f}', 'min fires', 'Methods')
emit('FiresMax', pf.max(), '{:.0f}', 'max fires', 'Methods')
emit('DirectEdgeFires', len(dr), '{:.0f}', 'direct-edge fires', 'Methods')
emit('DirectEdgeSubjects', dr.subject.nunique(), '{:.0f}', 'direct-edge subjects', 'Methods')
emit('NobjFires', len(nbj), '{:.0f}', 'n_obj fires', 'Methods')

_WORD = {3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight'}

# more Methods values displayed in the text
_first = lew.sort_values(['subject', 'trial']).groupby('subject').first()
_ct = pd.crosstab(_first['condition'], _first['wing'])
_c3, _p3, _, _ = st.chi2_contingency(_ct.values, correction=False)
emit('WingTrialOneChi', _c3, '{:.2f}', 'chi2, wing at trial 1', 'chi-square')
emit('WingTrialOneP', _p3, '{:.2f}', 'p, wing at trial 1', 'chi-square')
_ids = lew.drop_duplicates('subject')[['subject', 'condition']]
_iS2 = _ids[_ids.condition == 'Structured']['subject']
_iU2 = _ids[_ids.condition == 'Unstructured']['subject']
emit('SubjIdStruc', _iS2.mean(), '{:.1f}', 'mean subject ID (Structured)', 'collection order')
emit('SubjIdUnstruc', _iU2.mean(), '{:.1f}', 'mean subject ID (Unstructured)', 'collection order')
_tt2 = st.ttest_ind(_iS2, _iU2, equal_var=False)
emit('CollectOrderT', _tt2.statistic, '{:.2f}', 't, collection order', 'Welch t')
emit('CollectOrderP', _tt2.pvalue, '{:.2f}', 'p, collection order', 'Welch t')

# ---- P19: cross-entry medians, wing-B share, within-room learning ---------- #
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    for rm in [3, 4, 5, 6]:
        g = bdy[(bdy.condition == cd) & (bdy.fire_room == rm) & (bdy['cross'] == 1)]
        emit(f'CrossEntry{tag}R{_WORD[rm]}', g['time_C'].median(), '{:.2f}', f'{cd} R{rm} cross-entry median (s)', 'medians')
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = dr[dr.condition == cd]
    emit(f'WingBShare{tag}', (g.fire_room >= 5).mean() * 100, '{:.0f}', f'{cd} % fires in Wing B', 'proportions')
for rm in [5, 7, 8]:
    g = dr[(dr.condition == 'Unstructured') & (dr.fire_room == rm)].copy()
    g['k'] = g.groupby('subject').cumcount() + 1
    rs2, p2 = st.spearmanr(g['k'], g['time_C'])
    emit(f'WithinRoomR{_WORD[rm]}Rs', rs2, '{:.2f}', f'Unstructured R{rm} within-room learning r_s', 'Spearman')
    emit(f'WithinRoomR{_WORD[rm]}P', p2, '{:.3f}' if rm == 5 else '{:.2f}', f'Unstructured R{rm} within-room p', 'Spearman')
    emit(f'WithinRoomR{_WORD[rm]}N', len(g), '{:.0f}', f'Unstructured R{rm} n', 'Spearman')
    g['log_time'] = np.log(g['time_C'])
    _mr = fit_lmm('log_time ~ k', g)
    emit(f'WithinRoomR{_WORD[rm]}LmmBeta', _mr.params['k'], '{:.3f}', f'Unstructured R{rm} within-room slope (LMM, subject intercept)', 'LMM')
    emit(f'WithinRoomR{_WORD[rm]}LmmP', _mr.pvalues['k'], '{:.3f}', f'Unstructured R{rm} within-room slope p (LMM)', 'LMM')

# ---- P23: bridge decay ----------------------------------------------------- #
br = dr[dr['cross'] == 1].copy()
br['bridge_k'] = br.groupby('subject').cumcount() + 1
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    mm = fit_lmm('log_time ~ bridge_k', br[br.condition == cd])
    emit(f'BridgeDecay{tag}Beta', mm.params['bridge_k'], '{:.3f}', f'{cd} bridge decay beta', 'LMM')
    emit(f'BridgeDecay{tag}P', mm.pvalues['bridge_k'], '{:.3f}', f'{cd} bridge decay p', 'LMM')
_mi = fit_lmm('log_time ~ bridge_k*cond', br)
emit('BridgeKBeta', _mi.params['bridge_k:cond'], '{:.3f}', 'bridge_k x cond beta', 'LMM')
emit('BridgeKP', _mi.pvalues['bridge_k:cond'], '{:.2f}', 'bridge_k x cond p', 'LMM')

# NOTE: positive values carry no leading '+' (co-author request); the only signed
# formats left are the quartile deltas, whose list mixes negative and positive values.
# ---- P26: same-wing descriptives (coherent 2dp across the family) ---------- #
emit('SameWingOverall', 1 - sw['is_switch_i'].mean(), '{:.2f}', 'overall empirical P(same wing)', 'empirical')

# ---- Supplement Table S1: standard errors, p-values, boundary variants ----- #
_log('Table S1 refits (SEs, boundary variants)...')
# The table reports beta, SE, p for each specification. Emit the SEs and the
# boundary-room robustness rows the main text does not already cover.
def _se(model, key):
    return float(model.bse[key])

_wri = fit_lmm('log_time ~ chrono_trial + wing_trial*cond', lew)
emit('WingSEmain', _se(_wri, 'wing_trial:cond'), '{:.3f}', 'wing SE (LMM-RI)', 'Table S1')
_wrs = fit_lmm('log_time ~ chrono_trial + wing_trial*cond', lew, '1 + wing_trial')
emit('WingSErs', _se(_wrs, 'wing_trial:cond'), '{:.3f}', 'wing SE (LMM-RS)', 'Table S1')
emit('WingSEgee', _se(_gee, 'wing_trial:cond'), '{:.3f}', 'wing SE (GEE)', 'Table S1')
emit('WingSEols', _se(_ols, 'wing_trial:cond'), '{:.3f}', 'wing SE (OLS-CR)', 'Table S1')
emit_p('WingPRS', _wrs.pvalues['wing_trial:cond'], 'wing p (LMM-RS)', 'Table S1')
emit_p('WingPGEE', _gee.pvalues['wing_trial:cond'], 'wing p (GEE)', 'Table S1')

emit('SwitchSEmain', _se(_msw, 'is_switch_i:cond'), '{:.3f}', 'switch SE (LMM-RI)', 'Table S1')
_srs = fit_lmm('log_time ~ wing_trial + is_switch_i*cond', sw, '1 + is_switch_i')
emit('SwitchSErs', _se(_srs, 'is_switch_i:cond'), '{:.3f}', 'switch SE (LMM-RS)', 'Table S1')
emit('SwitchSEgee', _se(_geeS, 'is_switch_i:cond'), '{:.3f}', 'switch SE (GEE)', 'Table S1')
emit('SwitchPRS', _srs.pvalues['is_switch_i:cond'], '{:.3f}', 'switch p (LMM-RS)', 'Table S1')
emit('SwitchPGEE', _geeS.pvalues['is_switch_i:cond'], '{:.3f}', 'switch p (GEE)', 'Table S1')

# boundary (cross x cond) robustness rows
_bri = fit_lmm('log_time ~ cross*cond + C(fire_room)', bdy)
emit('BdySEmain', _se(_bri, 'cross:cond'), '{:.3f}', 'boundary SE (LMM-RI)', 'Table S1')
_brs = fit_lmm('log_time ~ cross*cond + C(fire_room)', bdy, '1 + cross')
emit('BdyBetaRS', _brs.params['cross:cond'], '{:.3f}', 'boundary beta (LMM-RS)', 'Table S1')
emit('BdySErs', _se(_brs, 'cross:cond'), '{:.3f}', 'boundary SE (LMM-RS)', 'Table S1')
emit('BdyPRS', _brs.pvalues['cross:cond'], '{:.3f}', 'boundary p (LMM-RS)', 'Table S1')
_bgee = smf.gee('log_time ~ cross*cond + C(fire_room)', 'subject', bdy,
                cov_struct=sm.cov_struct.Exchangeable()).fit()
emit('BdyBetaGEE', _bgee.params['cross:cond'], '{:.3f}', 'boundary beta (GEE)', 'Table S1')
emit('BdySEgee', _se(_bgee, 'cross:cond'), '{:.3f}', 'boundary SE (GEE)', 'Table S1')
emit('BdyPGEE', _bgee.pvalues['cross:cond'], '{:.3f}', 'boundary p (GEE)', 'Table S1')


# =========================================================================== #
# SUPPLEMENT VALUES -- all recomputed on the FULL n = 35 cohort.               #
# Specifications lifted from scripts/make_figures_n35.py so the analyses match #
# the originals; only the cohort differs (the original supplement sections had #
# been run on an earlier ~29-subject cohort and were never re-run).            #
# =========================================================================== #
_log('supplement: alternative topologies (all five cubic classes, best bipartition)...')


def _surp_matrix(Am, eta=0.80):
    Pm = Am / Am.sum(1, keepdims=True)
    Ph = (1 - eta) * Pm @ np.linalg.inv(np.eye(len(Am)) - eta * Pm)
    return -np.log(Ph), Pm, Ph


def _dkl_uniform(Pm, Ph):
    n = len(Pm)
    return float(sum(Pm[i, j] * np.log(Pm[i, j] / Ph[i, j]) for i in range(n) for j in range(n) if Pm[i, j] > 0) / n)


def _best_bipartition_diff(Am):
    # Largest within-vs-cross surprisal differential over all 35 balanced bipartitions
    # of the eight rooms. A random labelling of a graph is not a community partition; the
    # best bipartition is what a 'two-wing' reading of that graph would give at most.
    Sm, _, _ = _surp_matrix(Am)
    import itertools
    best, best_part = -np.inf, None
    for grp in itertools.combinations(range(8), 4):
        if 0 not in grp:
            continue
        ing = set(grp)
        w_, b_ = [], []
        for i in range(8):
            for j in range(8):
                if Am[i, j] > 0:
                    (w_ if (i in ing) == (j in ing) else b_).append(Sm[i, j])
        if w_ and b_:
            dlt = float(np.mean(b_) - np.mean(w_))
            if dlt > best:
                best, best_part = dlt, sorted(grp)
    return best, best_part


# enumerate the connected cubic graphs on 8 nodes (exactly five isomorphism classes)
_classes = []
for _s in range(4000):
    _G = _nx.random_regular_graph(3, 8, seed=_s)
    if not _nx.is_connected(_G):
        continue
    if not any(_nx.is_isomorphic(_G, _H) for _H in _classes):
        _classes.append(_G)
    if len(_classes) == 5:
        break
assert len(_classes) == 5, 'expected exactly five connected cubic graphs on 8 nodes'
_G_vr = _nx.from_numpy_array(A)
_rows_topo = []
for _G in _classes:
    _Am = _nx.to_numpy_array(_G)
    _Sm, _Pm, _Ph = _surp_matrix(_Am)
    _dk = _dkl_uniform(_Pm, _Ph)
    _dlt, _part = _best_bipartition_diff(_Am)
    _rows_topo.append(dict(dkl=_dk, diff=_dlt, part=_part, is_vr=bool(_nx.is_isomorphic(_G, _G_vr)),
                           bipartite=bool(_nx.is_bipartite(_G)), A=_Am.astype(int).tolist()))
_rows_topo.sort(key=lambda r: r['dkl'])
assert _rows_topo[0]['is_vr'], 'VR graph should be the minimum-D_KL cubic class'
_WN = ['One', 'Two', 'Three', 'Four', 'Five']
for _i, _r in enumerate(_rows_topo):
    emit(f'TopoCubic{_WN[_i]}Diff', _r['diff'], '{:.2f}',
         f'best-bipartition within-vs-cross surprisal differential, cubic class {_i + 1} (D_KL {_r["dkl"]:.3f})', 'SR on cubic classes')
emit('TopoBestAltDiff', max(r['diff'] for r in _rows_topo[1:]), '{:.2f}',
     'largest best-bipartition differential among the four non-VR cubic classes', 'SR on cubic classes')
_Sk8, _Pk8, _Phk8 = _surp_matrix(_A_k8)
_Scy, _Pcy, _Phcy = _surp_matrix(_A_cyc)
emit('TopoKEightDkl', _dkl_uniform(_Pk8, _Phk8), '{:.2f}', 'D_KL of the complete graph K8', 'SR on alternative topology')
emit('TopoCycleDkl', _dkl_uniform(_Pcy, _Phcy), '{:.2f}', 'D_KL of the 8-cycle', 'SR on alternative topology')
_SIDECAR['topologies'] = dict(cubic_classes=_rows_topo, k8_dkl=_dkl_uniform(_Pk8, _Phk8), cycle_dkl=_dkl_uniform(_Pcy, _Phcy),
                              vr_diff=float(np.mean(crs) - np.mean(win)))

# ---- S4: exponential characterisation of within-wing learning -------------- #
_log('supplement: exponential learning fits...')


def _expo(k, T_inf, A, tau):
    return T_inf + A * np.exp(-k / tau)


for _cd, _tg in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    _s = lew[lew.condition == _cd]
    _bk = _s.groupby('wing_trial')['time_s'].agg(['mean', 'count']).reset_index()
    _bk = _bk[_bk['count'] >= 3]
    _k = _bk['wing_trial'].values.astype(float); _T = _bk['mean'].values
    _p, _ = curve_fit(_expo, _k, _T, p0=[3.5, 4.0, 8.0], maxfev=10000, bounds=([0, 0, 0.5], [10, 20, 100]))
    _r2 = 1 - np.sum((_T - _expo(_k, *_p)) ** 2) / max(np.sum((_T - _T.mean()) ** 2), 1e-9)
    emit(f'ExpTinf{_tg}', _p[0], '{:.2f}', f'{_cd} group exponential asymptote T_inf (s)', 'curve_fit')
    emit(f'ExpTau{_tg}', _p[2], '{:.1f}', f'{_cd} group exponential time constant (trials)', 'curve_fit')
    emit(f'ExpRsq{_tg}', _r2, '{:.2f}', f'{_cd} group exponential R^2', 'curve_fit')

_prows = []
for _uid, _g in lew.groupby('subject'):
    if len(_g) < 12:
        continue
    _bk = _g.groupby('wing_trial')['time_s'].agg(['mean', 'count']).reset_index()
    if len(_bk) < 6:
        continue
    _k = _bk['wing_trial'].values.astype(float); _T = _bk['mean'].values
    try:
        _p, _ = curve_fit(_expo, _k, _T, p0=[3.0, 4.0, 5.0], maxfev=20000, bounds=([0, -5, 0.5], [15, 25, 100]))
        _r2 = 1 - np.sum((_T - _expo(_k, *_p)) ** 2) / max(np.sum((_T - _T.mean()) ** 2), 1e-9)
        _prows.append({'cond': _g['condition'].iloc[0], 'T_inf': _p[0], 'tau': _p[2], 'r2': _r2})
    except Exception:
        pass
_ps = pd.DataFrame(_prows)
_okf = _ps[(_ps.tau.between(0.5, 80)) & (_ps.T_inf > 0.5) & (_ps.r2 > 0)]
_S, _U = _okf[_okf.cond == 'Structured'], _okf[_okf.cond == 'Unstructured']
emit('ExpTinfMedStruc', np.median(_S['T_inf']), '{:.2f}', 'per-subject median T_inf, Structured (s)', 'curve_fit')
emit('ExpTinfMedUnstruc', np.median(_U['T_inf']), '{:.2f}', 'per-subject median T_inf, Unstructured (s)', 'curve_fit')
emit('ExpTinfMWP', st.mannwhitneyu(_S['T_inf'], _U['T_inf']).pvalue, '{:.2f}',
     'T_inf two-sided Mann-Whitney p', 'Mann-Whitney')
emit('ExpTauMedStruc', np.median(_S['tau']), '{:.1f}', 'per-subject median tau, Structured (trials)', 'curve_fit')
emit('ExpTauMedUnstruc', np.median(_U['tau']), '{:.1f}', 'per-subject median tau, Unstructured (trials)', 'curve_fit')
emit('ExpTauMWP', st.mannwhitneyu(_S['tau'], _U['tau']).pvalue, '{:.2f}', 'tau two-sided Mann-Whitney p', 'Mann-Whitney')
emit('ExpNFittableStruc', int(len(_S)), '{:.0f}', 'Structured subjects with usable exponential fits', 'curve_fit')
emit('ExpNFittableUnstruc', int(len(_U)), '{:.0f}', 'Unstructured subjects with usable exponential fits', 'curve_fit')
emit('ExpNFittable', len(_okf), '{:.0f}', 'subjects with usable exponential fits', 'curve_fit')

# ---- S6: switch-cost dissociation across session quartiles ------------------ #
_log('supplement: session quartiles...')
_qrows = []
for _uid, _g in sw.groupby('subject'):
    if len(_g) < 8:
        continue
    _g = _g.sort_values('trial').reset_index(drop=True)
    _g['quartile'] = pd.qcut(_g['trial'], 4, labels=[1, 2, 3, 4])
    for _q in [1, 2, 3, 4]:
        _gq = _g[_g['quartile'] == _q]
        if _gq['is_switch'].nunique() < 2:
            continue
        _qrows.append({'subject': _uid, 'condition': _g['condition'].iloc[0], 'quartile': int(_q),
                       'sc': _gq[_gq['is_switch'] == 1]['time_s'].mean() - _gq[_gq['is_switch'] == 0]['time_s'].mean()})
_em = pd.DataFrame(_qrows)
_QW = {1: 'One', 2: 'Two', 3: 'Three', 4: 'Four'}
for _q, _w in _QW.items():
    _d = (_em[(_em.condition == 'Structured') & (_em.quartile == _q)]['sc'].mean()
          - _em[(_em.condition == 'Unstructured') & (_em.quartile == _q)]['sc'].mean())
    emit(f'QuartDeltaQ{_w}', _d, '{:+.2f}', f'Structured-minus-Unstructured switch cost, Q{_q} (s)', 'quartile means')
emit('QuartNSubs', _em['subject'].nunique(), '{:.0f}', 'subjects contributing to at least one quartile', 'quartile means')
emit('QuartNSubsAll', int((_em.groupby('subject')['quartile'].nunique() == 4).sum()), '{:.0f}', 'subjects with switch+stay in all four quartiles', 'quartile means')
for _q, _w in _QW.items():
    _a = _em[(_em.condition == 'Structured') & (_em.quartile == _q)]['sc']
    _b = _em[(_em.condition == 'Unstructured') & (_em.quartile == _q)]['sc']
    emit(f'QuartPQ{_w}', st.ttest_ind(_a, _b, equal_var=False).pvalue, '{:.2f}', f'Welch p, Structured vs Unstructured switch cost, Q{_q}', 'Welch t')

# ---- S10 / Table S2: motor decomposition rows ------------------------------ #
_log('supplement: motor decomposition rows (Table S2)...')


def _motor_full(covar, exclude=None, n_boot=400, seed=11):
    d = lew.copy()
    if exclude:
        d = d[~d['subject'].isin(exclude)]
    d = d[d[covar].notna()].copy()
    d['mcov'] = np.log(d[covar] + 1.0)
    b0 = fit_lmm('log_time ~ chrono_trial + wing_trial*cond', d).params['wing_trial:cond']
    b1 = fit_lmm('log_time ~ chrono_trial + wing_trial*cond + mcov', d).params['wing_trial:cond']
    rng, subs, boot = np.random.default_rng(seed), d['subject'].unique(), []
    for _ in range(n_boot):
        pick = rng.choice(subs, len(subs), replace=True)
        db = pd.concat([d[d['subject'] == s] for s in pick], ignore_index=True)
        try:
            bb = fit_lmm('log_time ~ chrono_trial + wing_trial*cond', db).params['wing_trial:cond']
            ba = fit_lmm('log_time ~ chrono_trial + wing_trial*cond + mcov', db).params['wing_trial:cond']
            boot.append((bb - ba) / bb * 100)
        except Exception:
            pass
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(base=b0, adj=b1, pct=(b0 - b1) / b0 * 100, lo=lo, hi=hi,
                nsub=d['subject'].nunique(), nfire=len(d))


_CAM_EXCL = [13]   # subject 13: 573 camera teleports (corrupted trace)
for _cov, _exc, _tg in [('n_obj', None, 'Nobj'), ('path_length', None, 'Cam'),
                        ('path_length', _CAM_EXCL, 'CamExcl')]:
    _r = _motor_full(_cov, _exc)
    emit(f'Motor{_tg}Base', _r['base'], '{:.3f}', f'{_tg} base wing x cond beta', 'motor decomposition')
    emit(f'Motor{_tg}Adj', _r['adj'], '{:.3f}', f'{_tg} covariate-adjusted wing x cond beta', 'motor decomposition')
    emit(f'Motor{_tg}NSubj', _r['nsub'], '{:.0f}', f'{_tg} subjects', 'motor decomposition')
    emit(f'Motor{_tg}NFires', _r['nfire'], '{:.0f}', f'{_tg} fires', 'motor decomposition')
    if _tg == 'CamExcl':
        emit('MotorCamExclPct', _r['pct'], '{:.1f}', 'motor % (camera, subject 13 excluded)', 'motor decomposition')
        emit('MotorCamExclLo', _r['lo'], '{:.1f}', 'motor CI low (camera excl)', 'motor decomposition')
        emit('MotorCamExclHi', _r['hi'], '{:.1f}', 'motor CI high (camera excl)', 'motor decomposition')

# (S11 covariate range is computed in the supplement block below, with the
#  wing-trial interaction that lets a per-subject covariate move the estimate.)

# ---- S12: SR-agent forward simulation -------------------------------------- #
_log('supplement: SR-agent simulation (cluster-robust OLS, same spec for simulated and real cohorts)...')
# Simulated agents are generated without a subject random intercept, so a mixed model
# on them is degenerate by construction (RE variance -> 0, optimiser-dependent output).
# Both the simulated cohorts and the real data are therefore fit with the same
# cluster-robust OLS specification: log_time ~ wing_trial*cond and log_time ~ is_switch*cond.
def _ols_cr(formula, data):
    return smf.ols(formula, data).fit(cov_type='cluster', cov_kwds={'groups': data['subject']})
_SIM_W = 'log_time ~ wing_trial*cond'
_SIM_S = 'log_time ~ is_switch_i*cond'
for _f, _tg in [('sim_pure_sr.csv', 'PureSR'), ('sim_sr_gain.csv', 'SRGain')]:
    _sim = pd.read_csv(DATA / _f).dropna(subset=['surprisal', 'is_switch'])
    _sim['cond'] = (_sim['condition'] == 'Structured').astype(int)
    _sim['is_switch_i'] = _sim['is_switch'].astype(int)
    _mw = _ols_cr(_SIM_W, _sim); _ms = _ols_cr(_SIM_S, _sim)
    emit(f'Sim{_tg}WingBeta', _mw.params['wing_trial:cond'], '{:.3f}', f'{_tg} simulated wing x cond beta (OLS-CR)', 'SR-agent simulation')
    emit_p(f'Sim{_tg}WingP', _mw.pvalues['wing_trial:cond'], f'{_tg} simulated wing x cond p (OLS-CR)', 'SR-agent simulation')
    emit(f'Sim{_tg}SwitchBeta', _ms.params['is_switch_i:cond'], '{:.3f}', f'{_tg} simulated switch x cond beta (OLS-CR)', 'SR-agent simulation')
    emit_p(f'Sim{_tg}SwitchP', _ms.pvalues['is_switch_i:cond'], f'{_tg} simulated switch x cond p (OLS-CR)', 'SR-agent simulation')
    emit(f'Sim{_tg}SwitchUnstruc', _ms.params['is_switch_i'], '{:.3f}', f'{_tg} simulated switch main effect, Unstructured (OLS-CR)', 'SR-agent simulation')
    emit(f'Sim{_tg}SwitchStruc', _ms.params['is_switch_i'] + _ms.params['is_switch_i:cond'], '{:.3f}', f'{_tg} simulated switch effect, Structured (OLS-CR)', 'SR-agent simulation')
    emit(f'Sim{_tg}NAgents', _sim.subject.nunique(), '{:.0f}', f'{_tg} simulated agents', 'SR-agent simulation')
_mrw = _ols_cr(_SIM_W, lew); _mrs = _ols_cr(_SIM_S, sw)
emit('SimRealWingBeta', _mrw.params['wing_trial:cond'], '{:.3f}', 'empirical wing x cond beta under the simulation spec (OLS-CR)', 'OLS cluster-robust')
emit_p('SimRealWingP', _mrw.pvalues['wing_trial:cond'], 'empirical wing x cond p under the simulation spec (OLS-CR)', 'OLS cluster-robust')
emit('SimRealSwitchBeta', _mrs.params['is_switch_i:cond'], '{:.3f}', 'empirical switch x cond beta under the simulation spec (OLS-CR)', 'OLS cluster-robust')
emit_p('SimRealSwitchP', _mrs.pvalues['is_switch_i:cond'], 'empirical switch x cond p under the simulation spec (OLS-CR)', 'OLS cluster-robust')
emit('SimRealSwitchUnstruc', _mrs.params['is_switch_i'], '{:.3f}', 'empirical switch main effect, Unstructured (OLS-CR)', 'OLS cluster-robust')
emit('SimRealSwitchStruc', _mrs.params['is_switch_i'] + _mrs.params['is_switch_i:cond'], '{:.3f}', 'empirical switch effect, Structured (OLS-CR)', 'OLS cluster-robust')

# ---- S16: eta compatibility (AIC profile) and S9: eta sensitivity ------------ #
# Both are computed on the DIRECT-EDGE fires (prev_room_immed -> fire_room, dist == 1,
# the same frame as the boundary analyses), with the directional surprisal
# -log P_hat(j | i) at each eta, the within-wing trial index merged from the wing frame,
# and ML (not REML) log-likelihoods, because the fixed-effect design changes with eta.
_log('supplement: eta AIC profile and sensitivity sweep (direct-edge fires, ML)...')
_de = dr.merge(lew[['subject', 'trial', 'wing_trial']].rename(columns={'trial': 'fire_n'}),
               on=['subject', 'fire_n'], how='inner')
emit('EtaNFires', len(_de), '{:.0f}', 'direct-edge fires entering the eta analyses', 'Methods')
emit('EtaNSubj', _de.subject.nunique(), '{:.0f}', 'subjects entering the eta analyses', 'Methods')
_etas = np.round(np.arange(0.50, 0.985, 0.01), 2)
emit('EtaGridLo', float(_etas[0]), '{:.2f}', 'lower edge of the eta search grid', 'design')
emit('EtaGridHi', float(_etas[-1]), '{:.2f}', 'upper edge of the eta search grid', 'design')
_S80 = snap_ties(-np.log(Phat))
_z80 = np.array([_S80[int(a) - 1, int(b) - 1] for a, b in zip(_de.prev_room_immed, _de.fire_room)])
_aic, _sweep, _corrs = [], [], []
for _e in _etas:
    _Ph_e = (1 - float(_e)) * P @ np.linalg.inv(np.eye(8) - float(_e) * P)
    _S_e = snap_ties(-np.log(_Ph_e))
    _d = _de.copy()
    _d['surp'] = [_S_e[int(a) - 1, int(b) - 1] for a, b in zip(_d.prev_room_immed, _d.fire_room)]
    _d['surp_z'] = (_d['surp'] - _d['surp'].mean()) / _d['surp'].std()
    _corrs.append(float(np.corrcoef(_d['surp'], _z80)[0, 1]))
    _m = smf.mixedlm('log_time ~ wing_trial + surp_z*cond', data=_d, groups=_d['subject']).fit(method='powell', reml=False)
    _aic.append({'eta': float(_e), 'aic': float(-2 * _m.llf + 2 * (len(_m.params) + 1))})
    _ci = _m.conf_int().loc['surp_z:cond']
    _sweep.append({'eta': float(_e), 'beta': float(_m.params['surp_z:cond']), 'lo': float(_ci[0]), 'hi': float(_ci[1]),
                   'p': float(_m.pvalues['surp_z:cond'])})
_ad = pd.DataFrame(_aic); _sw_df = pd.DataFrame(_sweep)
_best = float(_ad.loc[_ad['aic'].idxmin(), 'eta'])
emit('EtaBest', _best, '{:.2f}', 'eta minimising AIC on the search grid (a grid-edge solution if it equals EtaGridHi)', 'AIC profile')
emit('EtaDeltaAICatPrior', float(_ad.loc[(_ad['eta'] - 0.80).abs().idxmin(), 'aic'] - _ad['aic'].min()), '{:.2f}',
     'Delta AIC at the prior eta = 0.80', 'AIC profile')
emit('EtaAICRange', float(_ad['aic'].max() - _ad['aic'].min()), '{:.1f}', 'total AIC range across the eta grid', 'AIC profile')
emit('EtaProfileMonotoneSteps', int((np.diff(_ad['aic'].values) < 0).sum()), '{:.0f}', 'number of decreasing steps in the AIC profile', 'AIC profile')
emit('EtaGridSteps', int(len(_ad) - 1), '{:.0f}', 'number of steps in the eta grid', 'design')
emit('EtaPredCorrMin', float(np.min(_corrs)), '{:.3f}', 'minimum correlation between the surprisal predictor at any grid eta and at eta = 0.80', 'AIC profile')
_i80 = int(np.argmin(np.abs(_etas - 0.80)))
emit('SurpEtaBetaAtPrior', _sw_df.loc[_i80, 'beta'], '{:.3f}', 'surprisal x condition beta at eta = 0.80 (direct-edge frame)', 'LMM (eta sweep)')
emit_p('SurpEtaPAtPrior', _sw_df.loc[_i80, 'p'], 'surprisal x condition p at eta = 0.80 (direct-edge frame)', 'LMM (eta sweep)')
emit('SurpEtaBetaLo', _sw_df['beta'].min(), '{:.3f}', 'smallest surprisal x condition beta across the eta grid', 'LMM (eta sweep)')
emit('SurpEtaBetaHi', _sw_df['beta'].max(), '{:.3f}', 'largest surprisal x condition beta across the eta grid', 'LMM (eta sweep)')
emit_p('SurpEtaPMax', _sw_df['p'].max(), 'largest surprisal x condition p across the eta grid', 'LMM (eta sweep)')
emit('SurpEtaNSig', int((_sw_df['p'] < 0.05).sum()), '{:.0f}', 'grid points with surprisal x condition p < 0.05', 'LMM (eta sweep)')
emit('SurpEtaNGrid', int(len(_sw_df)), '{:.0f}', 'grid points in the eta sweep', 'LMM (eta sweep)')
_SIDECAR['eta_profile'] = dict(grid=_ad.to_dict('records'), sweep=_sw_df.to_dict('records'), pred_corr=_corrs,
                               n_fires=int(len(_de)), n_subj=int(_de.subject.nunique()))

print()

# ---- Fig S1c-f: exemplar plans (deterministic RPLAN indices) --------------- #
_log('supplement: exemplar plans, S15 slope range, OLS-CR rows...')
_EXEMPLARS = [(5325, 'C'), (598, 'D'), (117, 'E'), (1440, 'F')]
for _idx, _tag in _EXEMPLARS:
    emit(f'ExemplarDkl{_tag}', float(d8[_idx]), '{:.2f}',
         f'D_KL of the Fig. S1{_tag.lower()} exemplar plan', 'RPLAN')

# ---- S15: per-room learning slope range (Structured) ----------------------- #
_slopes = []
for _r in sorted(lew[lew.condition == 'Structured']['room_num'].unique()):
    _sub = lew[(lew.condition == 'Structured') & (lew.room_num == _r)].dropna(subset=['log_time', 'wing_trial'])
    if len(_sub) < 5:
        continue
    _slopes.append(float(np.polyfit(_sub['wing_trial'], _sub['log_time'], 1)[0]))
emit('RoomSlopeMax', max(_slopes), '{:.3f}', 'least negative per-room learning slope (Structured)', 'per-room OLS')
emit('RoomSlopeMin', min(_slopes), '{:.3f}', 'most negative per-room learning slope (Structured)', 'per-room OLS')
emit('RoomSlopeN', len(_slopes), '{:.0f}', 'rooms with a fitted slope (Structured)', 'per-room OLS')

# ---- Table S1: cluster-robust OLS rows for switch and boundary ------------- #
_osw = smf.ols('log_time ~ wing_trial + is_switch_i*cond', sw).fit(
    cov_type='cluster', cov_kwds={'groups': sw['subject']})
emit('SwitchBetaOLS', _osw.params['is_switch_i:cond'], '{:.3f}', 'switch beta (OLS cluster-robust)', 'Table S1')
emit('SwitchSEols', float(_osw.bse['is_switch_i:cond']), '{:.3f}', 'switch SE (OLS-CR)', 'Table S1')
emit('SwitchPOLS', _osw.pvalues['is_switch_i:cond'], '{:.3f}', 'switch p (OLS-CR)', 'Table S1')
_obd = smf.ols('log_time ~ cross*cond + C(fire_room)', bdy).fit(
    cov_type='cluster', cov_kwds={'groups': bdy['subject']})
emit('BdyBetaOLS', _obd.params['cross:cond'], '{:.3f}', 'boundary beta (OLS cluster-robust)', 'Table S1')
emit('BdySEols', float(_obd.bse['cross:cond']), '{:.3f}', 'boundary SE (OLS-CR)', 'Table S1')
emit('BdyPOLS', _obd.pvalues['cross:cond'], '{:.3f}', 'boundary p (OLS-CR)', 'Table S1')

# ---- Supplement: visit allocation, wing exposure, covariates, tortuosity ---- #
_log('supplement: visit allocation / wing exposure / tortuosity...')
_fcall = dr                                                # direct-edge fires:
# the per-room / boundary block is computed on the direct-edge subset (dist == 1,
# 0.5-30 s), the same filter the primary models use. This reproduces the printed
# cross-entry medians, the R6 counts and the per-room learning correlations exactly.
emit('RoomSeqNSubj', _fcall.subject.nunique(), '{:.0f}', 'subjects with valid room-sequence logs', 'room sequences')
_gS = _fcall[_fcall.condition == 'Structured']
_gU = _fcall[_fcall.condition == 'Unstructured']
emit('WingAShareStrucPct', (_gS.fire_room <= 4).mean() * 100, '{:.1f}', 'Structured %% of fires in Wing A', 'room sequences')
emit('WingBShareUnstrucPct', (_gU.fire_room >= 5).mean() * 100, '{:.1f}', 'Unstructured %% of fires in Wing B', 'room sequences')

# per-room visit means (fires per subject) for the over-visited Wing B rooms
for _r, _w in [(5, 'Five'), (7, 'Seven'), (8, 'Eight')]:
    emit(f'VisitUnstrucR{_w}', len(_gU[_gU.fire_room == _r]) / _gU.subject.nunique(), '{:.2f}',
         f'Unstructured mean visits to R{_r} per subject', 'room sequences')
    emit(f'VisitStrucR{_w}', len(_gS[_gS.fire_room == _r]) / _gS.subject.nunique(), '{:.2f}',
         f'Structured mean visits to R{_r} per subject', 'room sequences')

# between-condition correlations across the eight rooms
_vf = _fcall.groupby(['subject', 'condition', 'fire_room']).size().rename('n').reset_index()
_tt = _fcall.groupby(['subject', 'condition']).size().rename('tot').reset_index()
_vf = _vf.merge(_tt, on=['subject', 'condition']); _vf['frac'] = _vf['n'] / _vf['tot']
_pv = _vf.groupby(['condition', 'fire_room'])['frac'].mean().unstack(0)
_rv, _pvp = st.pearsonr(_pv['Structured'], _pv['Unstructured'])
emit('RoomVisitR', _rv, '{:.2f}', 'between-condition r of mean visit fraction', 'Pearson r')
emit('RoomVisitP', _pvp, '{:.2f}', 'between-condition p of mean visit fraction', 'Pearson r')
_tm = _fcall.groupby(['condition', 'fire_room'])['time_C'].mean().unstack(0)
_rt, _ptp = st.pearsonr(_tm['Structured'], _tm['Unstructured'])
emit('RoomTimeR', _rt, '{:.2f}', 'between-condition r of mean time per room', 'Pearson r')
emit('RoomTimeP', _ptp, '{:.2f}', 'between-condition p of mean time per room', 'Pearson r')

# wing-exposure imbalance: re-fit the two primary models on wing-balanced subjects
_wfrac = lew.groupby('subject').apply(lambda g: (g['wing'] == 'A').mean()).rename('frac_a').reset_index()
_bal_subj = _wfrac[(_wfrac.frac_a >= 0.20) & (_wfrac.frac_a <= 0.80)]['subject']
emit('WingBalNSubj', int(len(_bal_subj)), '{:.0f}', 'wing-balanced subjects (0.20-0.80 Wing A)', 'wing exposure')
_mb = fit_lmm('log_time ~ chrono_trial + wing_trial*cond', lew[lew.subject.isin(_bal_subj)])
if _mb is not None:
    emit('WingExpBeta', _mb.params['wing_trial:cond'], '{:.3f}', 'wing x cond beta, wing-balanced subjects', 'wing exposure')
    emit_p('WingExpP', _mb.pvalues['wing_trial:cond'], 'wing x cond p, wing-balanced subjects', 'wing exposure')
_sb2 = sw[sw.subject.isin(_bal_subj)]
_ms2 = fit_lmm('log_time ~ wing_trial + is_switch_i*cond', _sb2)
if _ms2 is not None:
    emit('SwitchExpBeta', _ms2.params['is_switch_i:cond'], '{:.3f}', 'switch x cond beta, wing-balanced subjects', 'wing exposure')
    emit('SwitchExpP', _ms2.pvalues['is_switch_i:cond'], '{:.3f}', 'switch x cond p, wing-balanced subjects', 'wing exposure')

# S11 covariate range: each per-subject camera covariate entered with its
# wing-trial interaction (a per-subject main effect alone is absorbed by the
# subject random intercept and cannot move the interaction).
_tfeat = pd.read_csv(DATA / 'trajectory_features.csv')
_cnames = [c for c in ['total_path', 'mean_speed', 'tortuosity', 'frac_still'] if c in _tfeat.columns]
_cb = []
for _c in _cnames:
    _dd = lew.merge(_tfeat[['subject', _c]], on='subject', how='left')
    _dd = _dd[_dd[_c].notna()].copy()
    _dd['zc'] = (_dd[_c] - _dd[_c].mean()) / _dd[_c].std()
    _mm = fit_lmm('log_time ~ chrono_trial + wing_trial*cond + zc*wing_trial', _dd)
    if _mm is not None:
        _cb.append(float(_mm.params['wing_trial:cond']))
if _cb:
    emit('CovarBetaMax', max(_cb), '{:.3f}', 'least negative wing x cond beta across covariate models', 'covariate LMMs')
    emit('CovarBetaMin', min(_cb), '{:.3f}', 'most negative wing x cond beta across covariate models', 'covariate LMMs')

# per-room decomposition: condition difference in cross-wing entry medians
for _r, _w in [(5, 'Five'), (6, 'Six')]:
    _g = dr[(dr.fire_room == _r) & (dr['cross'] == 1)]
    _dv = (_g[_g.condition == 'Structured']['time_C'].median()
           - _g[_g.condition == 'Unstructured']['time_C'].median())
    emit(f'CrossEntryDiffR{_w}', _dv, '{:.2f}', f'Structured-minus-Unstructured cross-entry median, R{_r} (s)', 'medians')

# per-room learning: within-room visit index vs time-to-extinguish
_pr = dr.sort_values(['subject', 'fire_n']).copy()
_pr['k'] = _pr.groupby(['subject', 'fire_room']).cumcount() + 1
for _cd, _tg in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    _g = _pr[_pr.condition == _cd]
    _rs, _pp = st.spearmanr(_g['k'], _g['time_C'])
    emit(f'PerRoomLearn{_tg}Rs', _rs, '{:.2f}', f'{_cd} per-room learning Spearman r_s', 'Spearman')
    emit_p(f'PerRoomLearn{_tg}P', _pp, f'{_cd} per-room learning p', 'Spearman')
_g6 = _pr[(_pr.condition == 'Unstructured') & (_pr.fire_room == 6)]
emit('RoomSixNFires', len(_g6), '{:.0f}', 'Unstructured within-room fires at R6', 'Spearman')
emit('RoomSixPerSubj', len(_g6) / _pr[_pr.condition == 'Unstructured'].subject.nunique(), '{:.1f}',
     'Unstructured R6 fires per subject', 'Spearman')
_rs6, _p6 = st.spearmanr(_g6['k'], _g6['time_C'])
emit('RoomSixRs', _rs6, '{:.2f}', 'Unstructured R6 within-room learning r_s', 'Spearman')
emit('RoomSixP', _p6, '{:.3f}', 'Unstructured R6 within-room learning p', 'Spearman')

# per-subject covariate Welch tests (Fig S11)
for _c, _nm in [('total_path', 'CovarPathP'), ('mean_speed', 'CovarSpeedP'), ('frac_still', 'CovarStillP')]:
    if _c in _tfeat.columns:
        emit(_nm, st.ttest_ind(_tfeat[_tfeat.condition == 'Structured'][_c], _tfeat[_tfeat.condition == 'Unstructured'][_c], equal_var=False).pvalue,
             '{:.2f}', f'Welch p, {_c} by condition', 'Welch t')
if 'n_teleports' in _tfeat.columns:
    emit('TeleportMWP', st.mannwhitneyu(_tfeat[_tfeat.condition == 'Structured']['n_teleports'], _tfeat[_tfeat.condition == 'Unstructured']['n_teleports']).pvalue,
         '{:.3f}', 'Mann-Whitney p, camera teleport counts by condition', 'Mann-Whitney')
    emit('TeleportMeanStruc', _tfeat[_tfeat.condition == 'Structured']['n_teleports'].mean(), '{:.1f}', 'mean camera teleports, Structured', 'descriptive')
    emit('TeleportMeanUnstruc', _tfeat[_tfeat.condition == 'Unstructured']['n_teleports'].mean(), '{:.1f}', 'mean camera teleports, Unstructured', 'descriptive')
# tortuosity follow-up
_tS = _tfeat[_tfeat.condition == 'Structured']['tortuosity']
_tU = _tfeat[_tfeat.condition == 'Unstructured']['tortuosity']
emit('TortuosityP', st.ttest_ind(_tS, _tU, equal_var=False).pvalue, '{:.2f}', 'tortuosity Welch p, all subjects', 'Welch t')
_t2 = _tfeat[_tfeat.tortuosity <= 500]
emit('TortuosityNExtreme', int(len(_tfeat) - len(_t2)), '{:.0f}', 'subjects with tortuosity above 500', 'Welch t')
emit('TortuosityPExcl', st.ttest_ind(_t2[_t2.condition == 'Structured']['tortuosity'],
                                     _t2[_t2.condition == 'Unstructured']['tortuosity'],
                                     equal_var=False).pvalue, '{:.2f}',
     'tortuosity Welch p excluding extreme values', 'Welch t')

# ---- Box 1 / Methods values still printed in the main text ----------------- #
_log('supplement: Box 1 SR values, corpus size, derived differences...')
# SR-blurred transition probabilities from R4 to its three neighbours (Box 1a)
_r4 = np.argsort(-Phat[3])[:3]
for _i, _n in enumerate(_r4):
    emit(f'BoxOnePhat{"ABC"[_i]}', float(Phat[3, _n]), '{:.2f}',
         f'SR-blurred P-hat from R4 to neighbour {_i + 1} (Box 1a)', 'SR')
emit('BoxOnePhatRThree', float(Phat[3, 2]), '{:.3f}', 'P-hat(R3 | R4), non-neighbour within wing (Box 1a)', 'SR')
emit('BoxOnePhatRSeven', float(Phat[3, 6]), '{:.3f}', 'P-hat(R7 | R4), non-neighbour across wings (Box 1a)', 'SR')
emit('BoxOnePhatSelf', float(Phat[3, 3]), '{:.3f}', 'P-hat(R4 | R4), self-return (Box 1a)', 'SR')
emit('BoxOneNeighbourMass', float(Phat[3, _r4].sum()), '{:.2f}', 'share of P-hat(. | R4) on the three neighbours', 'SR')
for _i, _n in enumerate(_r4):
    emit(f'BoxOnePhat{"ABC"[_i]}Three', float(Phat[3, _n]), '{:.3f}', f'P-hat from R4 to neighbour {_i + 1}, 3 dp (Box 1a panel)', 'SR')
# RPLAN corpus size with a LaTeX thousands separator, so the text can read it
_nrp = int(np.sum(fin))
_VALUES.append(dict(name='RplanNValidFmt', macro='valRplanNValidFmt', raw=_nrp,
                    formatted=f'{_nrp // 1000}{{,}}{_nrp % 1000:03d}', fmt='latex-thousands',
                    desc='RPLAN corpus size, LaTeX-formatted', source='RPLAN'))
# fast-vs-slow cross-wing transition difference (main text reports the gap)
emit('IndCrossDiff', fast.cross_wing.mean() - slow.cross_wing.mean(), '{:.1f}',
     'cross-wing transition difference, fast minus slow learners', 'group means')
# Structured fires carrying the n_obj annotation
emit('NobjStrucFires', int((nbj['condition'] == 'Structured').sum()), '{:.0f}',
     'Structured fires with the n_obj annotation', 'Methods')

# ---- remaining supplement results: joint room/wing model, per-subject eta --- #
_log('supplement: joint room/wing model and per-subject eta...')
_jm = dr.sort_values(['subject', 'fire_n']).copy()
_jm['wing_lab'] = np.where(_jm.fire_room <= 4, 'A', 'B')
_jm['fire_in_wing_k'] = _jm.groupby(['subject', 'wing_lab']).cumcount() + 1
_jm['fire_in_room_k'] = _jm.groupby(['subject', 'fire_room']).cumcount() + 1
# The claim is about the Structured cost, so the joint model is fit within that condition.
_mj = fit_lmm('log_time ~ fire_in_wing_k + fire_in_room_k', _jm[_jm.condition == 'Structured'])
if _mj is not None:
    emit('JointWingBeta', _mj.params['fire_in_wing_k'], '{:.3f}', 'joint model wing-level learning beta (Structured)', 'LMM')
    emit('JointWingP', _mj.pvalues['fire_in_wing_k'], '{:.4f}', 'joint model wing-level learning p (Structured)', 'LMM')
    emit('JointRoomBeta', _mj.params['fire_in_room_k'], '{:.3f}', 'joint model room-level learning beta (Structured)', 'LMM')
    emit('JointRoomP', _mj.pvalues['fire_in_room_k'], '{:.2f}', 'joint model room-level learning p (Structured)', 'LMM')

# per-subject eta profile. Gaussian NLL of log T ~ a + b * surprisal(eta) on each
# participant's direct-edge fires (>= 15 fires), eta on the 0.50-0.98 grid.
#
# PLATFORM STABILITY. A participant who never reached a fire through a bridge has only
# two distinct surprisal values, so the regressor at any eta is an affine image of the
# regressor at any other eta and the NLL profile is EXACTLY flat; its argmin is then
# floating-point noise and differs between BLAS implementations (macOS vs Linux). The
# statistics below are therefore defined so that no number depends on that noise:
#   * flat profiles (NLL range < 1e-6) are counted separately (EtaNFlat);
#   * the point estimate is the FIRST grid value within 1e-6 of the minimum;
#   * the interval is the 95% profile-likelihood set {eta : NLL - min <= 1.92}
#     (chi2_1(0.95)/2), a threshold ~1e12 times larger than the numerical noise,
#     instead of a bootstrap of the argmin.
_egrid = np.round(np.arange(0.50, 0.985, 0.01), 2)
_Slut = {}
for _e in _egrid:
    _Pe = (1 - float(_e)) * P @ np.linalg.inv(np.eye(8) - float(_e) * P)
    _Slut[float(_e)] = -np.log(_Pe)
_PL_CUT = 1.92        # chi-square(1) 95% quantile / 2 on the NLL scale
_FLAT_TOL = 1e-6

def _nll_vec(eta, pr_idx, rn_idx, y):
    _surp = _Slut[float(eta)][pr_idx, rn_idx]
    _X = np.column_stack([np.ones(len(y)), _surp])
    _bta, _, _, _ = np.linalg.lstsq(_X, y, rcond=None)
    _res = y - _X @ _bta
    _s2 = np.var(_res) + 1e-9
    return -(-0.5 * len(y) * np.log(2 * np.pi * _s2) - 0.5 * np.sum(_res ** 2) / _s2)

_rows = []
for _uid, _g in dr.groupby('subject'):
    if len(_g) < 15:
        continue
    _pr = _g['prev_room_immed'].astype(int).values - 1
    _rn = _g['fire_room'].astype(int).values - 1
    _y = _g['log_time'].values.astype(float)
    _prof = np.array([_nll_vec(_e, _pr, _rn, _y) for _e in _egrid])
    _d = _prof - _prof.min()
    _flat = bool(_d.max() < _FLAT_TOL)
    _eh = float(_egrid[int(np.argmin(np.round(_d, 6)))])          # first grid value within 1e-6 of the minimum
    _in = _egrid[_d <= _PL_CUT]
    _rows.append({'subject': int(_uid), 'condition': _g['condition'].iloc[0], 'n_fires': int(len(_g)),
                  'n_distinct_surprisal': int(len(np.unique(np.round(_Slut[0.8][_pr, _rn], 6)))),
                  'flat': _flat, 'nll_range': float(_d.max()),
                  'eta': _eh, 'lo': float(_in.min()), 'hi': float(_in.max()), 'width': float(_in.max() - _in.min())})
_ed = pd.DataFrame(_rows)
_SIDECAR['eta_per_subject'] = _ed.to_dict('records')
if len(_ed):
    _nonflat = _ed[~_ed['flat']]
    emit('EtaNFittable', int(len(_ed)), '{:.0f}', 'subjects with at least 15 direct-edge fires', 'per-subject eta profile')
    emit('EtaNFlat', int(_ed['flat'].sum()), '{:.0f}',
         'subjects whose eta profile is numerically flat (only two distinct surprisal values: no bridge fire)', 'per-subject eta profile')
    emit('EtaNAtEdge', int(((_nonflat['eta'] <= _egrid[0] + 1e-9) | (_nonflat['eta'] >= _egrid[-1] - 1e-9)).sum()), '{:.0f}',
         'non-flat subjects whose eta point estimate sits on a grid edge', 'per-subject eta profile')
    emit('EtaNCIFullRange', int(((_ed['lo'] <= _egrid[0] + 1e-9) & (_ed['hi'] >= _egrid[-1] - 1e-9)).sum()), '{:.0f}',
         'subjects whose 95% profile-likelihood interval spans the whole grid', 'per-subject eta profile')
    emit('EtaMaxNllRange', float(_ed['nll_range'].max()), '{:.2f}',
         'largest per-subject NLL range across the eta grid (nats; 1.92 would be needed to exclude any eta)', 'per-subject eta profile')
    emit('EtaGridWidth', float(_egrid[-1] - _egrid[0]), '{:.2f}', 'width of the eta search grid', 'design')

# empirical within-vs-cross surprisal differential from observed transitions
_cnt = np.zeros((8, 8))
for _a, _b in zip(dr.prev_room_immed, dr.fire_room):
    _cnt[int(_a) - 1, int(_b) - 1] += 1
_cs = _cnt.sum(1, keepdims=True)
if np.all(_cs > 0):
    _Pemp = _cnt / _cs
    _Phe = (1 - 0.80) * _Pemp @ np.linalg.inv(np.eye(8) - 0.80 * _Pemp)
    _w2, _b2 = [], []
    for _i in range(8):
        for _j in range(8):
            if A[_i, _j] > 0 and _Phe[_i, _j] > 0:
                (_w2 if (_i < 4) == (_j < 4) else _b2).append(-np.log(_Phe[_i, _j]))
    if _w2 and _b2:
        emit('EmpiricalDiff', float(np.mean(_b2) - np.mean(_w2)), '{:.2f}',
             'empirical within-vs-cross surprisal differential (nats)', 'SR on empirical transitions')

# ---- final round: counts, ranges and null values still printed by hand ----- #
_log('final: counts, null D_KL values, boundary sample...')
emit('NobjSubjects', int(nbj.subject.nunique()), '{:.0f}', 'subjects with the n_obj annotation', 'Methods')
emit('SwitchNFires', int(len(sw)), '{:.0f}', 'switch-analysis fire events', 'Methods')

# the random degree-3 null takes only a few distinct D_KL values
_rk = np.load(DATA / 'random_KLs_v2.npy')
_uk = np.unique(np.round(_rk.astype(float), 3))
for _i, _w in enumerate(['One', 'Two', 'Three', 'Four', 'Five'][:len(_uk)]):
    emit(f'NullDkl{_w}', float(_uk[_i]), '{:.3f}', f'distinct random-graph D_KL value {_i + 1}', 'random walk')
emit('NullNDistinct', int(len(_uk)), '{:.0f}', 'distinct D_KL values in the random-graph null', 'random walk')

# RPLAN counts printed in the captions
emit('RplanAboveCount', int((d8[fin] > DKL).sum()), '{:.0f}', 'RPLAN plans at or above the VR graph', 'RPLAN')
emit('RplanEightRoomTotal', int(np.sum(fin & (_nrooms == 8))), '{:.0f}', 'RPLAN 8-room plans', 'RPLAN')

# permutation tail percentage (complement of the beyond-percentile)
emit('WingPermTailPct', 100.0 - float((np.abs(np.load(DATA / 'perm_null_wing_n35.npy')) < abs(wing_beta)).mean() * 100),
     '{:.1f}', 'wing permutation tail percentage', 'permutation null (2000)')

# within-wing per-edge surprisal range (Box 1 caption)
_wv = [S[i, j] for i in range(8) for j in range(8) if A[i, j] > 0 and (i < 4) == (j < 4)]
emit('SurpWithinLo', float(np.min(_wv)), '{:.2f}', 'lowest within-wing edge surprisal (nats)', 'SR')
emit('SurpWithinHi', float(np.max(_wv)), '{:.2f}', 'highest within-wing edge surprisal (nats)', 'SR')

# first-wing-entered counts at trial 1
_f1 = lew.sort_values(['subject', 'trial']).groupby('subject').first()
for _cd, _tg in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    _gg = _f1[_f1.condition == _cd]
    emit(f'TrialOneA{_tg}', int((_gg['wing'] == 'A').sum()), '{:.0f}', f'{_cd} subjects entering Wing A first', 'chi-square')
    emit(f'TrialOneB{_tg}', int((_gg['wing'] == 'B').sum()), '{:.0f}', f'{_cd} subjects entering Wing B first', 'chi-square')

# mean transitions per subject in the surprisal sample
emit('MeanTransitions', float(len(fls) / fls.subject.nunique()), '{:.0f}',
     'mean fire-to-fire transitions per subject', 'Methods')

# ---- minimum detectable effects (replaces post-hoc 'achieved power') ---------- #
# Power computed from the fitted model is a deterministic function of the observed
# z statistic and carries no information beyond the p-value. The informative design
# quantity is the minimum detectable effect at 80% power (two-sided alpha = 0.05):
# MDE = (1.96 + 0.84) x SE.
_log('final: minimum detectable effects...')
_MDE_K = st.norm.ppf(0.975) + st.norm.ppf(0.80)
for _nm, _se in [('MdeWingRI', _se(_wri, 'wing_trial:cond')), ('MdeWingRS', _se(_wrs, 'wing_trial:cond')),
                 ('MdeSwitchRI', _se(_msw, 'is_switch_i:cond')), ('MdeSwitchRS', _se(_srs, 'is_switch_i:cond')),
                 ('MdeBdyRI', _se(_bri, 'cross:cond')), ('MdeBdyRS', _se(_brs, 'cross:cond'))]:
    emit(_nm, _MDE_K * _se, '{:.3f}' if 'Wing' in _nm else '{:.2f}', f'{_nm[3:]} minimum detectable interaction at 80% power (log s)', 'MDE = 2.80 x SE')

# ---- counts and descriptives previously typed by hand --------------------------- #
_log('final: counts previously typed by hand, RPLAN modularity, room clustering...')
_fep = pd.read_csv(DATA / 'fire_episode_features.csv')
emit('FiresRecorded', int(len(_fep)), '{:.0f}', 'fire events recorded before censoring', 'Methods')
emit('WingNFires', int(len(lew)), '{:.0f}', 'censored fire events in the within-wing analysis sample', 'Methods')
emit('WingNFiresStruc', int((lew.condition == 'Structured').sum()), '{:.0f}', 'within-wing sample fires, Structured', 'Methods')
emit('WingNFiresUnstruc', int((lew.condition == 'Unstructured').sum()), '{:.0f}', 'within-wing sample fires, Unstructured', 'Methods')
emit('FiresCensoredHigh', int((_fep.shape[0] - len(lew))), '{:.0f}', 'fire events removed by the 0.5-30 s censor', 'Methods')
emit('WingLockedN', int(len(locked)), '{:.0f}', 'subjects with fires in only one wing', 'wing exposure')
_imb = _wfrac[(_wfrac.frac_a < 0.20) | (_wfrac.frac_a > 0.80)].merge(lew.drop_duplicates('subject')[['subject', 'condition']], on='subject')
emit('ImbalancedN', int(len(_imb)), '{:.0f}', 'subjects with < 20% or > 80% of fires in Wing A', 'wing exposure')
emit('ImbalancedStruc', int((_imb.condition == 'Structured').sum()), '{:.0f}', 'wing-imbalanced subjects, Structured', 'wing exposure')
emit('ImbalancedUnstruc', int((_imb.condition == 'Unstructured').sum()), '{:.0f}', 'wing-imbalanced subjects, Unstructured', 'wing exposure')
emit('EarlyMeanT', float(lew[lew.trial <= 3]['time_s'].mean()), '{:.1f}', 'mean time-to-extinguish on fires 1-3 (s)', 'descriptive')
emit('LateMeanT', float(lew[lew.trial >= 25]['time_s'].mean()), '{:.1f}', 'mean time-to-extinguish on fires 25+ (s)', 'descriptive')
emit('FirstFireMeanT', float(lew[lew.trial == 1]['time_s'].mean()), '{:.1f}', 'mean time-to-extinguish on the first fire (s)', 'descriptive')
_an = lew[lew['n_obj'].notna()].drop_duplicates('subject')
emit('AnnotNSubjStruc', int((_an.condition == 'Structured').sum()), '{:.0f}', 'annotated (U14+) subjects, Structured', 'Methods')
emit('AnnotNSubjUnstruc', int((_an.condition == 'Unstructured').sum()), '{:.0f}', 'annotated (U14+) subjects, Unstructured', 'Methods')
emit('AnnotFirstSubj', int(_an.subject.min()), '{:.0f}', 'first annotated subject ID', 'Methods')
emit('AnnotLastSubj', int(_an.subject.max()), '{:.0f}', 'last annotated subject ID', 'Methods')
emit('SwitchPermTailPct', 100.0 - float((np.abs(nulls) < abs(sw_beta)).mean() * 100), '{:.1f}', 'switch permutation two-tailed tail percentage', 'permutation null (2000)')
emit('SwitchNStruc', int((sw.condition == 'Structured').sum()), '{:.0f}', 'switch-sample fires, Structured', 'Methods')
emit('SwitchNUnstruc', int((sw.condition == 'Unstructured').sum()), '{:.0f}', 'switch-sample fires, Unstructured', 'Methods')
emit('DirectEdgeStruc', int((dr.condition == 'Structured').sum()), '{:.0f}', 'direct-edge fires, Structured', 'Methods')
emit('DirectEdgeUnstruc', int((dr.condition == 'Unstructured').sum()), '{:.0f}', 'direct-edge fires, Unstructured', 'Methods')
emit('NullPctIsoUniform', 100.0 * 2520 / 19320, '{:.1f}', 'expected % VR-isomorphic under uniform sampling of labelled connected cubic graphs', 'graph enumeration')

# RPLAN community structure: Newman modularity of the best greedy partition (scripts/rplan_modularity.py)
_qpath = DATA / 'rplan' / 'rplan_modularity.npz'
if _qpath.exists():
    _zq = np.load(_qpath)
    _qc = list(_zq['col_names']); _Q = _zq['results'][:, _qc.index('Q')]; _Qn = _zq['results'][:, _qc.index('n_rooms')]
    _Gvr = _nx.from_numpy_array(A)
    _qvr = float(_nx.community.modularity(_Gvr, [set(range(4)), set(range(4, 8))]))
    _fq = np.isfinite(_Q)
    emit('RplanQVR', _qvr, '{:.2f}', 'modularity Q of the VR graph (wing partition)', 'modularity')
    emit('RplanQMedian', float(np.median(_Q[_fq])), '{:.2f}', 'RPLAN median modularity Q', 'modularity')
    emit('RplanQMedianEight', float(np.median(_Q[_fq & (_Qn == 8)])), '{:.2f}', 'RPLAN median modularity Q, 8-room plans', 'modularity')
    emit('RplanQPct', float((_Q[_fq] < _qvr).mean() * 100), '{:.1f}', 'percentile of the VR modularity within RPLAN', 'modularity')
    emit('RplanQPctEight', float((_Q[_fq & (_Qn == 8)] < _qvr).mean() * 100), '{:.1f}', 'percentile of the VR modularity among 8-room RPLAN plans', 'modularity')
    emit('RplanQEightAbove', int((_Q[_fq & (_Qn == 8)] >= _qvr).sum()), '{:.0f}', '8-room RPLAN plans with modularity >= VR', 'modularity')
    emit('RplanQNValid', int(_fq.sum()), '{:.0f}', 'RPLAN plans with defined modularity', 'modularity')
    _SIDECAR['rplan_modularity'] = dict(q_vr=_qvr, median=float(np.median(_Q[_fq])), n_valid=int(_fq.sum()))

# Room clustering of the camera stream (supplement S1.3); needs scikit-learn
try:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    _cam = pd.read_csv(DATA / 'camera_traces_v2.csv')
    _X = _cam[['x', 'z']].values
    _km = KMeans(n_clusters=8, n_init=20, random_state=0).fit(_X)
    _sil = silhouette_score(_X[::5], _km.labels_[::5])
    _cent = _km.cluster_centers_
    _dmin = min(np.linalg.norm(_cent[i] - _cent[j]) for i in range(8) for j in range(i + 1, 8))
    emit('RoomClusterSilhouette', float(_sil), '{:.2f}', 'silhouette score of the k = 8 camera-position clustering', 'KMeans')
    emit('RoomClusterMinDist', float(_dmin), '{:.1f}', 'minimum inter-centroid distance of the eight camera clusters (m)', 'KMeans')
except Exception as _e:  # pragma: no cover
    _log(f'room clustering skipped: {_e}')

# =========================================================================== #
# WRITE                                                                         #
# =========================================================================== #
def main():
    # guard: macro names must be unique and letters-only
    names = [v['name'] for v in _VALUES]
    dupes = {n for n in names if names.count(n) > 1}
    assert not dupes, f'duplicate macro names: {dupes}'
    for v in _VALUES:
        assert v['name'].isalpha(), f'non-letter macro name: {v["name"]}'

    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')

    tex = [
        '% ====================================================================',
        '% values.tex  --  AUTO-GENERATED. DO NOT EDIT BY HAND.',
        f'% Generated {stamp} by scripts/build_manuscript_values.py',
        '%',
        '% Every macro below holds a value computed from the analysis. The',
        '% manuscript does \\input{values.tex} and uses \\val<Name> wherever a',
        '% number appears, so the paper never keeps its own copy of a result.',
        '% To change a number, change the analysis and regenerate this file.',
        '%',
        '% \\valfmt is defined in the manuscript preamble: identity in the clean',
        '% build, green-colouring in the marked build. Every value therefore',
        '% renders green in the marked PDF automatically -- a number that is NOT',
        '% green is a number not yet sourced from code.',
        '% ====================================================================',
        '\\providecommand{\\valfmt}[1]{#1}',
        '',
    ]
    for v in _VALUES:
        tex.append(f'\\newcommand{{\\{v["macro"]}}}{{\\valfmt{{{v["formatted"]}}}}}'
                   f'  % {v["desc"]} [{v["source"]}]')
    (ROOT / 'values.tex').write_text('\n'.join(tex) + '\n')

    record = dict(
        generated=stamp,
        generator='scripts/build_manuscript_values.py',
        n_values=len(_VALUES),
        note=('Single source of truth for every manuscript number. The manuscript '
              'reads values.tex; this JSON is the machine-readable record.'),
        values=_VALUES,
    )
    (ROOT / 'values.json').write_text(json.dumps(record, indent=2) + '\n')
    # small derived tables consumed by figure builders (single source: this script)
    _der = ROOT / 'data' / 'derived'
    _der.mkdir(parents=True, exist_ok=True)
    for _k, _v in _SIDECAR.items():
        (_der / f'{_k}.json').write_text(json.dumps(_v, indent=1, default=float) + '\n')

    _log('writing values.tex + values.json...')
    print(f'wrote {len(_VALUES)} values')
    print(f'  -> {ROOT / "values.tex"}')
    print(f'  -> {ROOT / "values.json"}')


if __name__ == '__main__':
    main()
