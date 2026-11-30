# ---- Part 4: Results 2 (within-wing) and Results 3 (switch) ----
md(r'''# 5  Results 2 — A wing-contingent rule produces selective within-community accumulation

## 5.1  The chronological axis does not separate the groups (Fig. 2a)

> *Paper:* time-to-extinguish "dropping from 6.4 s on average over the first three fires to 3.3 s from the twenty-fifth fire onward … Per-subject log-linear slopes did not differ significantly between conditions on this axis (Welch p = 0.19)."

Per participant we regress $\log T$ on the chronological trial index and on the within-wing trial index (the *k*-th fire in the wing the fire is in); the chronological slopes are compared with a Welch *t*-test, the within-wing slopes with a two-sided Mann–Whitney test and Cohen's *d* (Fig. 2c).''')

code(r'''check('EarlyMeanT', lew[lew.trial <= 3]['time_s'].mean()); check('LateMeanT', lew[lew.trial >= 25]['time_s'].mean())
check('FirstFireMeanT', lew[lew.trial == 1]['time_s'].mean())

sb = []
for s, g in lew.groupby('subject'):
    if len(g) < 3:
        continue
    sb.append(dict(subject=s, condition=g['condition'].iloc[0],
                   overall=st.linregress(g['chrono_trial'].astype(float), g['log_time']).slope,
                   wing=st.linregress(g['wing_trial'].astype(float), g['log_time']).slope))
sb = pd.DataFrame(sb)
Sr, Ur = sb[sb.condition == 'Structured'], sb[sb.condition == 'Unstructured']
print(f'per-subject slopes: {len(Sr)} Structured, {len(Ur)} Unstructured')

# chronological axis: Welch t with Welch-Satterthwaite df
tt = st.ttest_ind(Sr['overall'], Ur['overall'], equal_var=False)
va, vb, na, nb_ = Sr['overall'].var(ddof=1), Ur['overall'].var(ddof=1), len(Sr), len(Ur)
dfw = (va / na + vb / nb_) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb_) ** 2 / (nb_ - 1))
print(f'chronological slopes: Structured mean {Sr.overall.mean():+.4f}, Unstructured {Ur.overall.mean():+.4f}; Welch t({dfw:.1f}) = {tt.statistic:+.2f}, p = {tt.pvalue:.3f}')
check('WelchChronoT', tt.statistic); check('WelchChronoDf', dfw); check('WelchChronoP', tt.pvalue)

# within-wing axis: Cohen's d (pooled SD) and two-sided Mann-Whitney
s2, u2 = Sr['wing'], Ur['wing']
sp = np.sqrt(((len(s2) - 1) * s2.var() + (len(u2) - 1) * u2.var()) / (len(s2) + len(u2) - 2))
print(f'within-wing slopes: Structured median {s2.median():+.4f}, Unstructured {u2.median():+.4f}; d = {(s2.mean() - u2.mean()) / sp:.2f}, MW p = {st.mannwhitneyu(s2, u2).pvalue:.3f}')
check('WingCohenD', (s2.mean() - u2.mean()) / sp); check('WingMWP', st.mannwhitneyu(s2, u2).pvalue)''')

md(r'''## 5.2  The primary model: within-wing trial × condition (Fig. 2b,d)

$$\log T \sim \mathrm{trial} + \mathrm{wing\_trial}\times\mathrm{condition} + (1\mid\mathrm{subject})$$

> *Paper:* "β = −0.024, 95 % CI [−0.034, −0.014], p = 5.4 × 10⁻⁶". Robustness: random slope (LMM-RS), GEE, cluster-robust OLS (Supplementary Table S1); a quadratic curvature term; exclusion of the two wing-locked participants.''')

code(r'''FORM_WING = 'log_time ~ chrono_trial + wing_trial*cond'
m_wing = fit_lmm(FORM_WING, lew)
print(m_wing.summary().tables[1])
report(m_wing, 'wing_trial:cond', 'LMM-RI  wing_trial x cond (PRIMARY)')
ci = m_wing.conf_int().loc['wing_trial:cond']
wing_beta = m_wing.params['wing_trial:cond']
check('WingBetaMain', wing_beta); check('WingPMain', m_wing.pvalues['wing_trial:cond'])
check('WingCIlo', ci[0]); check('WingCIhi', ci[1]); check('WingSEmain', m_wing.bse['wing_trial:cond'])
check('ChronoTrialBeta', m_wing.params['chrono_trial']); check('ChronoTrialP', m_wing.pvalues['chrono_trial'])
check('WingTrialUnstrucBeta', m_wing.params['wing_trial']); check('WingTrialUnstrucP', m_wing.pvalues['wing_trial'])
check('CondMainBeta', m_wing.params['cond']); check('CondMainP', m_wing.pvalues['cond'])

# --- robustness across specifications (Table S1 rows) ---
m_wing_rs = fit_lmm(FORM_WING, lew, re_formula='1 + wing_trial')            # by-subject random slope on wing_trial
m_wing_gee = gee_ex(FORM_WING, lew)
m_wing_ols = ols_cr(FORM_WING, lew)
report(m_wing_rs, 'wing_trial:cond', 'LMM-RS  (random intercept + slope)')
report(m_wing_gee, 'wing_trial:cond', 'GEE     (exchangeable)')
report(m_wing_ols, 'wing_trial:cond', 'OLS-CR  (cluster-robust)')
check('WingBetaRS', m_wing_rs.params['wing_trial:cond']); check('WingPRS', m_wing_rs.pvalues['wing_trial:cond']); check('WingSErs', m_wing_rs.bse['wing_trial:cond'])
check('WingBetaGEE', m_wing_gee.params['wing_trial:cond']); check('WingPGEE', m_wing_gee.pvalues['wing_trial:cond']); check('WingSEgee', m_wing_gee.bse['wing_trial:cond'])
check('WingBetaOLS', m_wing_ols.params['wing_trial:cond']); check('WingPOLS', m_wing_ols.pvalues['wing_trial:cond']); check('WingSEols', m_wing_ols.bse['wing_trial:cond'])

# --- quadratic curvature by condition ---
l2 = lew.copy(); l2['wing_trial_sq'] = l2['wing_trial'] ** 2
m_quad = fit_lmm('log_time ~ chrono_trial + wing_trial*cond + wing_trial_sq*cond', l2)
report(m_quad, 'wing_trial_sq:cond', 'quadratic  wing_trial^2 x cond')
check('WingQuadBeta', m_quad.params['wing_trial_sq:cond']); check('WingQuadP', m_quad.pvalues['wing_trial_sq:cond'])

# --- excluding the two wing-locked participants (never had a fire in Wing A) ---
m_excl = fit_lmm(FORM_WING, lew[~lew.subject.isin(locked)])
report(m_excl, 'wing_trial:cond', f'LMM-RI  excluding wing-locked {locked}')
check('WingBetaExclLocked', m_excl.params['wing_trial:cond']); check('WingPExclLocked', m_excl.pvalues['wing_trial:cond'])''')

md(r'''### Subject-label permutation test (Supplementary Fig. S5a)

Condition labels are permuted **across subjects** (each subject keeps all of their fires), the identical LMM is refit, and the interaction coefficient recorded; 2 000 permutations. The two-tailed $p_{\mathrm{perm}} = (k+1)/(N+1)$ counts permuted $|\beta^*| \ge |\beta_{\mathrm{obs}}|$.

The cell shows the permutation routine and runs it for a handful of permutations as a demonstration; the 2 000-permutation null is **loaded from cache** (`data/perm_null_wing_n35.npy`, written by `scripts/build_perm_nulls.py` with the same `fit_lmm`; seed 42 for the wing model, 43 for the switch model). Set `REBUILD_NULLS = True` to regenerate both (≈ 20 min).''')

code(r'''def perm_null(data, formula, key, n_perm, seed):
    """Subject-level condition-label permutation null for one LMM interaction coefficient."""
    rng = np.random.default_rng(seed)
    subs = data['subject'].unique()
    base = data.drop_duplicates('subject').set_index('subject')['cond'].reindex(subs).values
    d_perm = data.copy(); null = []
    for _ in range(n_perm):
        mapping = dict(zip(subs, rng.permutation(base)))        # shuffle labels across subjects
        d_perm['cond'] = data['subject'].map(mapping)
        try:
            null.append(float(fit_lmm(formula, d_perm).params[key]))
        except Exception:
            pass
    return np.asarray(null)

def perm_p(null, beta_obs):
    """Two-tailed permutation p with the (k+1)/(N+1) estimator (Phipson & Smyth 2010)."""
    return float((np.sum(np.abs(null) >= abs(beta_obs)) + 1) / (len(null) + 1))

demo = perm_null(lew, FORM_WING, 'wing_trial:cond', n_perm=5, seed=42)
print('first 5 permuted wing_trial x cond betas (demonstration):', np.round(demo, 4))

if REBUILD_NULLS:
    subprocess.run([sys.executable, 'scripts/build_perm_nulls.py'], check=True, cwd=ROOT)
null_wing = np.load(DATA / 'perm_null_wing_n35.npy')
print(f'cached null: {len(null_wing)} permutations, SD {null_wing.std():.4f}; observed beta {wing_beta:+.4f}')
check('WingPperm', perm_p(null_wing, wing_beta))
check('WingBeyondPct', (np.abs(null_wing) < abs(wing_beta)).mean() * 100)
check('WingPermTailPct', 100 - (np.abs(null_wing) < abs(wing_beta)).mean() * 100)''')

md(r'''**Figure 2** — the chronological axis (a) versus the within-wing axis (b), per-subject slopes (c) and the mixed-model coefficients (d).''')
code(r'''show_fig('fig2')''')

md(r'''### Exponential characterisation of within-wing learning (Supplementary Fig. S4)

> *Paper:* "An exponential characterisation of the same data finds no difference in the rate of approach between groups and a numerically but not significantly lower asymptotic floor in the Structured group (per-subject medians … Mann–Whitney p = 0.16)".

$T(k) = T_\infty + A\,e^{-k/\tau}$ is fit to the per-wing-trial mean at the group level and per participant (participants with ≥ 12 fires and ≥ 6 distinct wing-trial values; fits kept if $0.5 \le \tau \le 80$, $T_\infty > 0.5$ s and $R^2 > 0$). This is the *within-wing-trial* fit; Section 7.3 fits the *chronological* curve of Fig. 5c.''')

code(r'''def expo(k, T_inf, A_, tau):
    return T_inf + A_ * np.exp(-k / tau)

for cd, tg in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = lew[lew.condition == cd]
    bk = g.groupby('wing_trial')['time_s'].agg(['mean', 'count']).reset_index()
    bk = bk[bk['count'] >= 3]
    k, T = bk['wing_trial'].values.astype(float), bk['mean'].values
    p, _ = curve_fit(expo, k, T, p0=[3.5, 4.0, 8.0], maxfev=10000, bounds=([0, 0, 0.5], [10, 20, 100]))
    r2 = 1 - np.sum((T - expo(k, *p)) ** 2) / max(np.sum((T - T.mean()) ** 2), 1e-9)
    print(f'{cd:<13s} group fit: T_inf = {p[0]:.2f} s, tau = {p[2]:.1f} trials, R^2 = {r2:.2f}')
    check(f'ExpTinf{tg}', p[0]); check(f'ExpTau{tg}', p[2]); check(f'ExpRsq{tg}', r2)

prow = []
for uid, g in lew.groupby('subject'):
    if len(g) < 12:
        continue
    bk = g.groupby('wing_trial')['time_s'].agg(['mean', 'count']).reset_index()
    if len(bk) < 6:
        continue
    k, T = bk['wing_trial'].values.astype(float), bk['mean'].values
    try:
        p, _ = curve_fit(expo, k, T, p0=[3.0, 4.0, 5.0], maxfev=20000, bounds=([0, -5, 0.5], [15, 25, 100]))
        r2 = 1 - np.sum((T - expo(k, *p)) ** 2) / max(np.sum((T - T.mean()) ** 2), 1e-9)
        prow.append(dict(subject=uid, cond=g['condition'].iloc[0], T_inf=p[0], tau=p[2], r2=r2))
    except Exception:
        pass
ps = pd.DataFrame(prow)
okf = ps[ps.tau.between(0.5, 80) & (ps.T_inf > 0.5) & (ps.r2 > 0)]
eS, eU = okf[okf.cond == 'Structured'], okf[okf.cond == 'Unstructured']
print(f'usable per-subject fits: {len(eS)} Structured + {len(eU)} Unstructured = {len(okf)}')
check('ExpNFittableStruc', len(eS)); check('ExpNFittableUnstruc', len(eU)); check('ExpNFittable', len(okf))
check('ExpTinfMedStruc', np.median(eS.T_inf)); check('ExpTinfMedUnstruc', np.median(eU.T_inf)); check('ExpTinfMWP', st.mannwhitneyu(eS.T_inf, eU.T_inf).pvalue)
check('ExpTauMedStruc', np.median(eS.tau)); check('ExpTauMedUnstruc', np.median(eU.tau)); check('ExpTauMWP', st.mannwhitneyu(eS.tau, eU.tau).pvalue)
show_fig('figS4')''')

md(r'''### Model diagnostics and per-room slopes (Supplementary Figs S14, S15)

Fig. S14 shows residual, Q–Q and BLUP diagnostics of the primary model; Fig. S15 the per-room within-wing learning slopes in the Structured group, whose range is reported in the supplement.''')

code(r'''slopes = []
for r in sorted(lew[lew.condition == 'Structured']['room_num'].unique()):
    sub = lew[(lew.condition == 'Structured') & (lew.room_num == r)].dropna(subset=['log_time', 'wing_trial'])
    if len(sub) >= 5:
        slopes.append(float(np.polyfit(sub['wing_trial'], sub['log_time'], 1)[0]))
        print(f'  R{int(r)}: slope {slopes[-1]:+.3f} log s per within-wing trial (n = {len(sub)} fires)')
check('RoomSlopeMax', max(slopes)); check('RoomSlopeMin', min(slopes)); check('RoomSlopeN', len(slopes))
show_fig('figS14'); show_fig('figS15')''')

md(r'''## 5.3  Individual differences: who learns the wing rule fastest? (Fig. 3a,b)

> *Paper:* "Across all 18 Structured participants, individual cross-wing transition counts correlate negatively with within-wing learning slope (r = −0.29) … With 18 subjects this correlation is imprecisely estimated … A median split … the nine fastest learners completed 12.0 cross-wing transitions on average against 10.0 for the nine slowest (Cohen's d = 0.49, Welch p = 0.31)."

Per participant: the OLS slope of $\log T$ on `wing_trial`, and the number of fires whose wing differs from the previous fire's wing (cross-wing transitions).''')

code(r'''ind = []
for s, g in lew.groupby('subject'):
    if len(g) < 2 or g['wing_trial'].std() == 0:
        continue
    slope = st.linregress(g['wing_trial'].astype(float), g['log_time'].astype(float)).slope
    pv = g['prev_wing'].fillna('').astype(str).values
    n_cross = int(np.sum((pv != '') & (pv != g['wing'].values)))
    ind.append(dict(subject=s, condition=g['condition'].iloc[0], slope=slope, cross_wing=n_cross))
ind = pd.DataFrame(ind)
iS, iU = ind[ind.condition == 'Structured'], ind[ind.condition == 'Unstructured']
rS, rU = st.pearsonr(iS.cross_wing, iS.slope), st.pearsonr(iU.cross_wing, iU.slope)
print(f'Structured   (n = {len(iS)}): r = {rS[0]:+.2f}, p = {rS[1]:.2f}, 95% CI {np.round(rS.confidence_interval(), 2)}')
print(f'Unstructured (n = {len(iU)}): r = {rU[0]:+.2f}, p = {rU[1]:.2f}')
check('IndRStruc', rS[0]); check('IndNStruc', len(iS)); check('IndRUnstruc', rU[0])

srt = iS.sort_values('slope')                       # most negative slope = fastest within-wing learner
fast, slow = srt.head(9), srt.tail(9)
spd = np.sqrt((8 * fast.cross_wing.var() + 8 * slow.cross_wing.var()) / 16)
print(f'median split: fast learners {fast.cross_wing.mean():.1f} cross-wing transitions, slow {slow.cross_wing.mean():.1f}')
check('IndNFast', len(fast)); check('IndNSlow', len(slow))
check('IndFastCross', fast.cross_wing.mean()); check('IndSlowCross', slow.cross_wing.mean()); check('IndCrossDiff', fast.cross_wing.mean() - slow.cross_wing.mean())
check('IndCohenD', (fast.cross_wing.mean() - slow.cross_wing.mean()) / spd)
check('IndFastSlowP', st.ttest_ind(fast.cross_wing, slow.cross_wing, equal_var=False).pvalue)
print('(Fig. 3 is displayed in Section 12 together with its load-map panels c,d.)')''')

md(r'''# 6  Results 3 — Cross-community transitions are slower only when the building affords an aligned rule

## 6.1  Switch vs stay fires (Fig. 4)

A **switch** fire is one whose previous fire occurred in the other wing. Model:
$$\log T \sim \mathrm{wing\_trial} + \mathrm{is\_switch}\times\mathrm{condition} + (1\mid\mathrm{subject})$$

> *Paper:* Structured participants were slower on switch fires than on stay fires; in the Unstructured group the effect reversed. "A linear mixed-effects model … returned a switch-by-condition interaction of β = 0.196, p = 0.005 (subject-label permutation p_perm = 0.026)".''')

code(r'''for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = sw[sw.condition == cd]
    stay, switch = g[g.is_switch_i == 0]['time_s'].mean(), g[g.is_switch_i == 1]['time_s'].mean()
    print(f'{cd:<13s} stay {stay:.2f} s (n = {(g.is_switch_i == 0).sum()}), switch {switch:.2f} s (n = {(g.is_switch_i == 1).sum()}): {100 * (switch - stay) / stay:+.0f}%')
    check(f'Switch{tag}Stay', stay); check(f'Switch{tag}Switch', switch); check(f'Switch{tag}Pct', (switch - stay) / stay * 100)

FORM_SW = 'log_time ~ wing_trial + is_switch_i*cond'
m_sw = fit_lmm(FORM_SW, sw)
print(m_sw.summary().tables[1])
sw_beta = m_sw.params['is_switch_i:cond']
report(m_sw, 'is_switch_i:cond', 'LMM-RI  is_switch x cond (PRIMARY)')
check('SwitchBetaMain', sw_beta); check('SwitchPMain', m_sw.pvalues['is_switch_i:cond']); check('SwitchSEmain', m_sw.bse['is_switch_i:cond'])
check('SwitchWingTrialBeta', m_sw.params['wing_trial']); check('SwitchWingTrialP', m_sw.pvalues['wing_trial'])
check('SwitchBaseBeta', m_sw.params['is_switch_i']); check('SwitchBaseP', m_sw.pvalues['is_switch_i'])
check('SwitchCondMainBeta', m_sw.params['cond']); check('SwitchCondMainP', m_sw.pvalues['cond'])

m_sw_rs = fit_lmm(FORM_SW, sw, re_formula='1 + is_switch_i'); m_sw_gee = gee_ex(FORM_SW, sw); m_sw_ols = ols_cr(FORM_SW, sw)
report(m_sw_rs, 'is_switch_i:cond', 'LMM-RS'); report(m_sw_gee, 'is_switch_i:cond', 'GEE'); report(m_sw_ols, 'is_switch_i:cond', 'OLS-CR')
check('SwitchBetaRS', m_sw_rs.params['is_switch_i:cond']); check('SwitchPRS', m_sw_rs.pvalues['is_switch_i:cond']); check('SwitchSErs', m_sw_rs.bse['is_switch_i:cond'])
check('SwitchBetaGEE', m_sw_gee.params['is_switch_i:cond']); check('SwitchPGEE', m_sw_gee.pvalues['is_switch_i:cond']); check('SwitchSEgee', m_sw_gee.bse['is_switch_i:cond'])
check('SwitchBetaOLS', m_sw_ols.params['is_switch_i:cond']); check('SwitchPOLS', m_sw_ols.pvalues['is_switch_i:cond']); check('SwitchSEols', m_sw_ols.bse['is_switch_i:cond'])

# per-subject switch cost (mean switch - mean stay) -> Cohen's d between conditions
sc = []
for s, g in sw.groupby('subject'):
    a, b = g[g.is_switch_i == 0]['time_s'], g[g.is_switch_i == 1]['time_s']
    if len(a) and len(b):
        sc.append(dict(condition=g['condition'].iloc[0], cost=b.mean() - a.mean()))
sc = pd.DataFrame(sc)
cS, cU = sc[sc.condition == 'Structured']['cost'], sc[sc.condition == 'Unstructured']['cost']
spc = np.sqrt(((len(cS) - 1) * cS.var() + (len(cU) - 1) * cU.var()) / (len(cS) + len(cU) - 2))
print(f'per-subject switch cost: Structured {cS.mean():+.2f} s (n = {len(cS)}), Unstructured {cU.mean():+.2f} s (n = {len(cU)})')
check('SwitchCohenD', (cS.mean() - cU.mean()) / spc); check('SwitchCostWelchP', st.ttest_ind(cS, cU, equal_var=False).pvalue)

m_sw_excl = fit_lmm(FORM_SW, sw[~sw.subject.isin(locked)])
check('SwitchBetaExclLocked', m_sw_excl.params['is_switch_i:cond']); check('SwitchPExclLocked', m_sw_excl.pvalues['is_switch_i:cond'])

# permutation null (cached; same routine as Section 5.2, seed 43)
null_sw = np.load(DATA / 'perm_null_switch_n35.npy')
check('SwitchPperm', perm_p(null_sw, sw_beta))
check('SwitchBeyondPct', (np.abs(null_sw) < abs(sw_beta)).mean() * 100); check('SwitchPermTailPct', 100 - (np.abs(null_sw) < abs(sw_beta)).mean() * 100)
show_fig('fig4'); show_fig('figS5')''')

md(r'''## 6.2  The dissociation emerges over the session (Supplementary Fig. S6)

> *Paper:* "Resolved by session quartile, the Structured-minus-Unstructured difference in switch cost is absent in the first quartile and positive in the remaining three, although no single quartile reaches significance on its own."

Each participant's fires are split into chronological quartiles; the per-participant switch cost (mean switch − mean stay) is computed in each quartile that contains both fire types.''')

code(r'''qrows = []
for uid, g in sw.groupby('subject'):
    if len(g) < 8:
        continue
    g = g.sort_values('trial').reset_index(drop=True)
    g['quartile'] = pd.qcut(g['trial'], 4, labels=[1, 2, 3, 4])
    for q in [1, 2, 3, 4]:
        gq = g[g['quartile'] == q]
        if gq['is_switch'].nunique() < 2:
            continue
        qrows.append(dict(subject=uid, condition=g['condition'].iloc[0], quartile=q,
                          sc=gq[gq['is_switch'] == 1]['time_s'].mean() - gq[gq['is_switch'] == 0]['time_s'].mean()))
em = pd.DataFrame(qrows)
QW = {1: 'One', 2: 'Two', 3: 'Three', 4: 'Four'}
for q, w in QW.items():
    a = em[(em.condition == 'Structured') & (em.quartile == q)]['sc']; b = em[(em.condition == 'Unstructured') & (em.quartile == q)]['sc']
    print(f'Q{q}: Structured {a.mean():+.2f} s (n = {len(a)}), Unstructured {b.mean():+.2f} s (n = {len(b)}); delta {a.mean() - b.mean():+.2f} s, Welch p = {st.ttest_ind(a, b, equal_var=False).pvalue:.2f}')
    check(f'QuartDeltaQ{w}', a.mean() - b.mean()); check(f'QuartPQ{w}', st.ttest_ind(a, b, equal_var=False).pvalue)
check('QuartNSubs', em.subject.nunique()); check('QuartNSubsAll', (em.groupby('subject')['quartile'].nunique() == 4).sum())
show_fig('figS6')''')
