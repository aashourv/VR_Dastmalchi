# ---- Part 2: setup + data ----
md(r'''# 2  Setup

## 2.1  Locate the package

The cell below locates the repository root. Locally (notebook opened from the repository root) it does nothing. On Colab it clones <https://github.com/aashourv/VR_Dastmalchi> into the runtime if the repository is not already there; alternatively set `ZIP_PATH` to a zip of the repository (e.g. on a mounted Drive) and it is unpacked instead.''')

code(r'''import os, sys, glob, zipfile, subprocess, json, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

IN_COLAB = 'google.colab' in sys.modules or os.path.exists('/content')
REPO_URL = 'https://github.com/aashourv/VR_Dastmalchi'
ZIP_PATH = ''   # <- optional: path to a zip of the repository (e.g. on a mounted Drive)

def _is_root(p):
    return (Path(p) / 'scripts' / 'build_manuscript_values.py').exists()

if not _is_root('.'):
    local = [p for p in ('VR_Dastmalchi', 'Dastmalchi_NHB_2026_package') if _is_root(p)]
    if local:
        PKG = local[0]
    elif ZIP_PATH:
        with zipfile.ZipFile(ZIP_PATH) as z:
            top = sorted({n.split('/')[0] for n in z.namelist() if '/' in n})
            z.extractall('.')
        PKG = next(p for p in top if _is_root(p)); print('unpacked', ZIP_PATH)
    else:
        subprocess.run(['git', 'clone', '--depth', '1', REPO_URL], check=True)
        PKG = 'VR_Dastmalchi'; print('cloned', REPO_URL)
    os.chdir(PKG)
ROOT = Path.cwd(); DATA = ROOT / 'data'
print('package root:', ROOT)''')

md(r'''## 2.2  Dependencies and run flags

Colab ships numpy / pandas / scipy / statsmodels / matplotlib / networkx / scikit-learn; `pypdf` (used by the coherence gate) is installed if missing.

| Flag | Default | Effect |
|---|---|---|
| `REBUILD_FIGURES` | `True` | each `show_fig()` call re-runs the figure's plotting script before displaying it (≈ 70 s in total) |
| `N_BOOT` | `400` | cluster-bootstrap resamples for the motor decomposition (the manuscript value; set lower for a quick pass — the CI check will then be skipped) |
| `REBUILD_NULLS` | `False` | regenerate the 2 000-permutation nulls (≈ 20 min) |
| `REBUILD_RPLAN` | `False` | regenerate the RPLAN D_KL grid and modularity (1–3 h) |
| `COMPILE_PDF` | `False` | install TeX Live and recompile the PDFs (Section 14; only meaningful in the manuscript package, which contains the LaTeX sources — this repository does not) |''')

code(r'''REBUILD_FIGURES = True
N_BOOT          = 400
REBUILD_NULLS   = False
REBUILD_RPLAN   = False
COMPILE_PDF     = False

need = {'numpy': 'numpy', 'pandas': 'pandas', 'scipy': 'scipy', 'matplotlib': 'matplotlib',
        'statsmodels': 'statsmodels', 'networkx': 'networkx', 'sklearn': 'scikit-learn', 'pypdf': 'pypdf'}
missing = [pip for mod, pip in need.items() if __import__('importlib').util.find_spec(mod) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)

import itertools, math
import numpy as np
import pandas as pd
import networkx as nx
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats as st
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use('Agg')
from IPython.display import Image, display, Markdown

import numpy, scipy, statsmodels
print('numpy', numpy.__version__, '| pandas', pd.__version__, '| scipy', scipy.__version__,
      '| statsmodels', statsmodels.__version__, '| networkx', nx.__version__)''')

md(r'''## 2.3  The `check()` ledger and the figure helper

`values.json` is the machine-readable twin of `values.tex`: one record per macro with its raw value, its display format and the formatted string the manuscript prints. `check(name, value)` formats the number computed in this notebook with the **same** format string and compares it with the shipped string, so the comparison is made at the precision the reader sees. `V(name)` returns the shipped string for use in prose.

`show_fig(key)` (re)builds one figure through the package's figure registry (`make_all_figures.py`, which dispatches to the plotting script named in the registry) and displays the PNG. The plotting scripts read every number they print from `values.json` through `scripts/fig_values.py`, so a figure annotation cannot drift from the text.''')

code(r'''VALS = {v['name']: v for v in json.load(open(ROOT / 'values.json'))['values']}
LEDGER = []
print(f'{len(VALS)} macros in values.json (generated {json.load(open(ROOT / "values.json"))["generated"]})')

def fmt_p(p):
    """Exact p-value formatting used by the generator (no bare bounds)."""
    p = float(p)
    if p >= 1e-3:
        return f'{p:.3f}'
    if p >= 1e-4:
        return f'{p:.4f}'
    e = int(np.floor(np.log10(p))) if p > 0 else -300
    return r'{:.1f} \times 10^{{{}}}'.format(p / 10.0 ** e, e)

def fmt_like(name, value):
    f = VALS[name]['fmt']
    if f == 'p-value':
        return fmt_p(value)
    if f == 'latex-thousands':
        n = int(value); return f'{n // 1000}{{,}}{n % 1000:03d}'
    return f.format(value)

def check(name, value, note=''):
    """Compare a value computed in this notebook with the shipped macro, at display precision."""
    v = VALS[name]
    shown = fmt_like(name, value)
    ok = shown == v['formatted']
    LEDGER.append(dict(macro=name, notebook=shown, shipped=v['formatted'], ok=ok, desc=v['desc']))
    print(f"  [{'OK' if ok else 'MISMATCH':8s}] \\val{name:<26s} = {shown:<18s} {v['desc']}{(' -- ' + note) if note else ''}")
    return ok

def V(name):
    return VALS[name]['formatted']

def show_fig(key, width=1000, rebuild=None):
    """Rebuild (optional) and display figures/NHB_<Key>.png via the figure registry."""
    rebuild = REBUILD_FIGURES if rebuild is None else rebuild
    if rebuild:
        r = subprocess.run([sys.executable, 'make_all_figures.py', key], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:]); raise RuntimeError(f'figure {key} failed')
    png = ROOT / 'figures' / f"NHB_{key[0].upper() + key[1:]}.png"
    display(Image(filename=str(png), width=width))
    print(f'{png.name}  (plotting code: see make_all_figures.py registry entry "{key}")')''')

md(r'''## 2.4  Shared analysis machinery

Two functions are used throughout. `snap_ties()` restores exact ties in the surprisal matrix that `np.linalg.inv` breaks at the 10⁻¹⁶ level (the two bridges are related by the wing-swap automorphism and must have identical surprisal, otherwise rank-based statistics become BLAS-dependent). `fit_lmm()` is the optimiser cascade described in Section 1.7; it is byte-identical to the one in `scripts/build_manuscript_values.py` and `scripts/build_perm_nulls.py`.''')

code(r'''def snap_ties(M, tol=1e-9):
    """Collapse values equal to within `tol` onto one representative (restores symmetry ties)."""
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
    """Mixed model with a subject random intercept (and optional random slope).

    Accept the first optimiser whose fit converged AND kept a non-degenerate
    random-effect variance; otherwise return the first (degenerate) fit.
    """
    fallback = None
    for method in ('powell', 'bfgs', 'lbfgs', 'cg', 'nm'):
        try:
            r = smf.mixedlm(formula, data=data, groups=data['subject'], re_formula=re_formula).fit(method=method)
        except Exception:
            continue
        cov = np.asarray(r.cov_re)
        ok = cov.size > 0 and np.all(np.diag(cov) > 1e-8)
        if bool(getattr(r, 'converged', True)) and ok:
            return r
        if fallback is None:
            fallback = r
    return fallback


def ols_cr(formula, data):
    """OLS with Huber-White standard errors clustered by subject."""
    return smf.ols(formula, data).fit(cov_type='cluster', cov_kwds={'groups': data['subject']})


def gee_ex(formula, data):
    """GEE with an exchangeable working correlation within subject."""
    return smf.gee(formula, 'subject', data, cov_struct=sm.cov_struct.Exchangeable()).fit()


def report(model, key, label):
    """Print beta, SE, 95% CI and p for one coefficient."""
    ci = model.conf_int().loc[key]
    print(f'{label:<44s} beta = {model.params[key]:+.4f}  SE = {model.bse[key]:.4f}  '
          f'95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]  p = {model.pvalues[key]:.4g}')''')

md(r'''# 3  Data

## 3.1  Provenance

The raw per-session logs (three worksheets per participant: *Camera*, *Extinguishers*, *Rooms*) contain identifiable timestamps and are not redistributed. `scripts/vr_parser.py` and `scripts/derive_tables.py` turn them into the analysis tables in `data/` (`build_data_artifacts.py --raw-data <dir>` runs the whole derivation); `data/README.md` documents every column. One session, **U8**, is excluded: its camera log is frozen and no fire was recorded, leaving *n* = 35 (18 Structured, 17 Unstructured).

The tables used below:

| file | one row per … | used for |
|---|---|---|
| `fire_episode_features.csv` | recorded fire, before censoring | the count of recorded fires |
| `long_events_wing_v2.csv` | censored fire (0.5–30 s) with its within-wing trial index | the **within-wing accumulation** model, learning slopes, motor decomposition |
| `switch_analysis_v2.csv` | censored fire with a defined previous-fire wing | the **switch-cost** model |
| `fires_corrected.csv` | fire with a well-defined immediately-preceding room visit | the **direct-edge** frame `dr` (dist = 1, 0.5–30 s) for surprisal, boundary-room, per-room and exponential analyses |
| `fires_with_nobj.csv` | direct-edge fire in the sessions carrying the furniture-interaction annotation (U14–U36) | the habit-interference test |
| `trajectory_features.csv` | participant | per-subject camera covariates |
| `A_v2.npy` | — | the 8 × 8 adjacency matrix |

Censoring: fires faster than 0.5 s (logging artefacts) or slower than 30 s (one event) are removed; the generator reports how many.''')

code(r'''# ---- the eight-room graph ----
A = np.load(DATA / 'A_v2.npy')

# ---- within-wing frame: every censored fire, indexed by chronological and within-wing trial ----
lew = pd.read_csv(DATA / 'long_events_wing_v2.csv')
lew['chrono_trial'] = lew['trial']
lew['cond'] = (lew['condition'] == 'Structured').astype(int)

# ---- switch frame: fires whose previous fire has a defined wing ----
sw = pd.read_csv(DATA / 'switch_analysis_v2.csv').dropna(subset=['is_switch'])
sw['cond'] = (sw['condition'] == 'Structured').astype(int)
sw['is_switch_i'] = sw['is_switch'].astype(int)

# ---- fire-to-fire surprisal frame (used for the mean-transitions count) ----
fls = pd.read_csv(DATA / 'fire_level_surprisal_v2.csv')
fls['cond'] = (fls['condition'] == 'Structured').astype(int)

# ---- direct-edge frame: the immediately preceding room is a graph neighbour of the fire room ----
fc = pd.read_csv(DATA / 'fires_corrected.csv')
fc['cross'] = ((fc['prev_room_immed'].le(4)) != (fc['fire_room'].le(4))).astype(int)   # entered via a bridge?
dr = fc[(fc['dist'] == 1) & fc['time_C'].between(0.5, 30)].copy()
dr = dr.sort_values(['subject', 'fire_n']).reset_index(drop=True)
dr['log_time'] = np.log(dr['time_C'])
dr['cond'] = (dr['condition'] == 'Structured').astype(int)
bdy = dr[dr.fire_room.isin([3, 4, 5, 6])].copy()      # the four boundary rooms (the only rooms with a bridge)

# ---- annotated sessions (furniture interactions per fire) ----
nbj = pd.read_csv(DATA / 'fires_with_nobj.csv')

# ---- per-subject camera covariates and the pre-censoring fire count ----
tfeat = pd.read_csv(DATA / 'trajectory_features.csv')
fep = pd.read_csv(DATA / 'fire_episode_features.csv')

# subjects whose fires all fell in one wing (never visited the other wing during a fire)
locked = [s for s, g in lew.groupby('subject') if g['wing'].nunique() == 1]

print('Participants:', lew.subject.nunique(), '| Structured', lew[lew.cond == 1].subject.nunique(), '| Unstructured', lew[lew.cond == 0].subject.nunique())
print('Wing-locked subjects (fires in one wing only):', locked)
check('NParticipants', lew.subject.nunique())
check('FiresRecorded', len(fep))
check('WingNFires', len(lew));  check('WingNFiresStruc', (lew.cond == 1).sum()); check('WingNFiresUnstruc', (lew.cond == 0).sum())
check('FiresCensoredHigh', len(fep) - len(lew), note='fires removed by the 0.5-30 s censor')
check('SwitchNFires', len(sw)); check('SwitchNStruc', (sw.cond == 1).sum()); check('SwitchNUnstruc', (sw.cond == 0).sum())
check('DirectEdgeFires', len(dr)); check('DirectEdgeSubjects', dr.subject.nunique())
check('DirectEdgeStruc', (dr.cond == 1).sum()); check('DirectEdgeUnstruc', (dr.cond == 0).sum())
check('BdyNFires', len(bdy)); check('BdyNStruc', (bdy.condition == 'Structured').sum()); check('BdyNUnstruc', (bdy.condition == 'Unstructured').sum())
check('NobjFires', len(nbj)); check('NobjSubjects', nbj.subject.nunique()); check('NobjStrucFires', (nbj.condition == 'Structured').sum())
check('WingLockedN', len(locked))
pf = lew.groupby('subject').size()
check('FiresMean', pf.mean()); check('FiresMin', pf.min()); check('FiresMax', pf.max())
check('MeanTransitions', len(fls) / fls.subject.nunique())''')

md(r'''## 3.2  Why *n* differs between analyses

The analyses deliberately run on different fire sets, each the largest set on which its predictor is defined:

- **all censored fires** (`lew`) for the within-wing model — `wing_trial` is defined for every fire;
- **fires with a defined previous-fire wing** (`sw`) for the switch model — the first fire of a session has no previous fire;
- **direct-edge fires** (`dr`) for everything that uses the per-fire surprisal $-\log\hat P(j\mid i)$ — the SR prediction is a prediction about a doorway, so the immediately preceding room must be a graph neighbour of the fire room (about 40 % of fire-to-fire pairs are not adjacent);
- **boundary rooms only** (`bdy`) for the doorway-level test — these are the only rooms that can be entered via a bridge *and* via a within-wing edge, which is what lets room identity be held constant;
- **annotated sessions** (`nbj`, participants U14–U36) for anything that needs the per-fire furniture-interaction count or the object-fall flag — the annotation was added to the logging mid-study.

The table below is the reference for every *n* stated beside a result in this notebook and in the paper. The annotation subset is checked for condition balance, since an unbalanced subset could bias a condition contrast.''')

code(r'''def _row(label, d, subj='subject'):
    return dict(analysis_frame=label, fires=len(d), subjects=d[subj].nunique(),
                fires_S=int((d['condition'] == 'Structured').sum()), fires_U=int((d['condition'] == 'Unstructured').sum()),
                subj_S=d[d['condition'] == 'Structured'][subj].nunique(), subj_U=d[d['condition'] == 'Unstructured'][subj].nunique())

ann = lew[lew['n_obj'].notna()]
dn_prev = nbj[(nbj['dist'] == 1) & nbj['time_C'].between(0.5, 30)]
samples = pd.DataFrame([
    _row('all censored fires (within-wing model, Fig. 2)', lew),
    _row('fires with a defined previous wing (switch model, Fig. 4)', sw),
    _row('direct-edge fires (surprisal / exponential fits / per-room, Fig. 5)', dr),
    _row('boundary-room direct-edge fires (doorway-level test, Fig. 5b)', bdy),
    _row('annotated fires in the within-wing frame (motor decomposition, n_obj)', ann),
    _row('annotated direct-edge fires (habit-interference test, Fig. S7)', dn_prev),
    _row('camera-covariate rows (one per participant, Fig. S11)', tfeat),
])
display(samples.set_index('analysis_frame'))
check('AnnotNSubjStruc', ann.drop_duplicates('subject').pipe(lambda d: (d.condition == 'Structured').sum()))
check('AnnotNSubjUnstruc', ann.drop_duplicates('subject').pipe(lambda d: (d.condition == 'Unstructured').sum()))
check('AnnotFirstSubj', ann.subject.min()); check('AnnotLastSubj', ann.subject.max())
print('Annotation coverage is condition-balanced:', ann.drop_duplicates('subject').condition.value_counts().to_dict())''')
