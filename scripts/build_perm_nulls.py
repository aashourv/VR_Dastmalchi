"""
Generate data/perm_null_wing_n35.npy and data/perm_null_switch_n35.npy.

These are the subject-label-permutation null distributions for the two
primary LMM interaction tests reported in the manuscript:

  perm_null_wing_n35   beta for wing_trial x cond in the long-events LMM
                       log_time ~ chrono_trial + wing_trial*cond + (1|subject)
  perm_null_switch_n35 beta for is_switch_i x cond in the switch-analysis LMM
                       log_time ~ wing_trial + is_switch_i*cond + (1|subject)

The procedure:
  1. Get the observed subject->condition mapping from the data.
  2. For each of n_perm shuffles, randomly permute the mapping (each subject
     keeps all their trials; only the condition label is reassigned).
  3. Refit the LMM under each shuffled label set.
  4. Store the resulting interaction-term beta.

Some refits raise (singular fits etc.) and are dropped, so the final null
arrays may have slightly fewer than n_perm entries.

The non-shuffled (observed) beta and the resulting two-tailed permutation
p-value are reported in the manuscript and reproduced by Supp Fig S10.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import warnings; warnings.filterwarnings('ignore')

_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.environ.get('NHB_DATA_DIR',
                            os.path.join(_PACKAGE_ROOT, 'data'))

N_PERM_DEFAULT = 2000


def _fit_lmm(formula: str, data: pd.DataFrame):
    """Fit a linear mixed-effects model with subject random intercept.

    IMPORTANT: statsmodels' L-BFGS-B optimiser can silently collapse the
    random-effects variance to exactly zero while still reporting
    converged=True -- the result is an OLS fit wearing a mixed-model costume.
    We therefore accept a fit only if it converged AND retained a
    non-degenerate RE variance, trying optimisers in order until one does.
    'powell' is first: it is the only optimiser that is non-degenerate here
    and it is ~2.6x faster than 'bfgs' on the wing model.

    This MUST match the notebook's fit_lmm exactly: a permutation test is only
    valid if the observed statistic and the null statistics are computed with
    the same estimator.
    """
    fallback = None
    for method in ('powell', 'bfgs', 'lbfgs', 'cg', 'nm'):
        try:
            res = smf.mixedlm(formula, data, groups=data['subject']).fit(method=method)
        except Exception:
            continue
        cov = np.asarray(res.cov_re)
        ok = cov.size > 0 and np.all(np.diag(cov) > 1e-8)
        if bool(getattr(res, 'converged', True)) and ok:
            return res
        if fallback is None:
            fallback = res
    return fallback


def _prep_lmm_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add the short-name columns (cond, is_switch_i, chrono_trial) the LMM
    formulas expect.

    The cached CSVs ship with the full 'condition' label ('Structured' /
    'Unstructured') and the chronological trial index as 'trial'. The
    notebook's analysis code derives binary 'cond', 'is_switch_i', and
    renames 'trial' to 'chrono_trial' at runtime; do the same here so this
    generator reproduces the exact null distributions used in the manuscript.
    """
    out = df.copy()
    if 'cond' not in out.columns:
        out['cond'] = (out['condition'] == 'Structured').astype(int)
    if 'is_switch' in out.columns and 'is_switch_i' not in out.columns:
        out['is_switch_i'] = out['is_switch'].astype(int)
    if 'trial' in out.columns and 'chrono_trial' not in out.columns:
        out = out.rename(columns={'trial': 'chrono_trial'})
    return out


def build_perm_null(data: pd.DataFrame, formula: str, key: str,
                     n_perm: int = N_PERM_DEFAULT, seed: int = 0,
                     verbose: bool = True) -> np.ndarray:
    """Run a subject-level condition-label permutation null for one LMM.

    Returns the array of n_perm interaction-term betas (minus any that
    raised during fitting).
    """
    rng = np.random.default_rng(seed)
    subs = data['subject'].unique()
    cond_of = data.drop_duplicates('subject').set_index('subject')['cond'].to_dict()
    base = np.array([cond_of[s] for s in subs])

    d_perm = data.copy()
    null = []
    for k in range(n_perm):
        mapping = dict(zip(subs, rng.permutation(base)))
        d_perm['cond'] = data['subject'].map(mapping)
        try:
            beta = _fit_lmm(f'log_time ~ {formula}', d_perm).params[key]
            null.append(float(beta))
        except Exception:
            pass
        if verbose and (k + 1) % 200 == 0:
            print(f'  ... {k+1}/{n_perm} fits done (kept {len(null)})')
    return np.asarray(null, dtype=np.float64)


def build_all(data_dir: str | None = None, n_perm: int = N_PERM_DEFAULT,
              verbose: bool = True) -> dict:
    """Generate both permutation-null files and persist them."""
    data_dir = data_dir or DATA_DIR

    # --- Long-events-wing LMM: wing_trial x condition interaction
    lew = pd.read_csv(os.path.join(data_dir, 'long_events_wing_v2.csv'))
    lew = _prep_lmm_frame(lew)
    if verbose:
        print(f'Permutation null 1/2: wing_trial x cond on {len(lew):,} rows '
              f'({lew["subject"].nunique()} subjects, {n_perm} permutations)')
    null_wing = build_perm_null(lew,
                                  formula='chrono_trial + wing_trial*cond',
                                  key='wing_trial:cond',
                                  n_perm=n_perm, seed=42, verbose=verbose)
    out_wing = os.path.join(data_dir, 'perm_null_wing_n35.npy')
    np.save(out_wing, null_wing)
    if verbose:
        print(f'  wrote {out_wing}: shape={null_wing.shape}, '
              f'std={null_wing.std():.5f}\n')

    # --- Switch-analysis LMM: is_switch_i x condition interaction
    sw = pd.read_csv(os.path.join(data_dir, 'switch_analysis_v2.csv'))
    sw = _prep_lmm_frame(sw)
    sw = sw.dropna(subset=['is_switch']).reset_index(drop=True)
    if verbose:
        print(f'Permutation null 2/2: is_switch_i x cond on {len(sw):,} rows '
              f'({sw["subject"].nunique()} subjects, {n_perm} permutations)')
    null_switch = build_perm_null(sw,
                                    formula='wing_trial + is_switch_i*cond',
                                    key='is_switch_i:cond',
                                    n_perm=n_perm, seed=43, verbose=verbose)
    out_switch = os.path.join(data_dir, 'perm_null_switch_n35.npy')
    np.save(out_switch, null_switch)
    if verbose:
        print(f'  wrote {out_switch}: shape={null_switch.shape}, '
              f'std={null_switch.std():.5f}')

    return {'wing': null_wing, 'switch': null_switch}


if __name__ == '__main__':
    build_all()
