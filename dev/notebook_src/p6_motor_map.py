# ---- Part 6: Results 8-9 ----
md(r'''# 11  Results 8 — The cross-condition difference is cognitive, not motor

## 11.1  Equipment-handling errors

> *Paper:* the annotated sessions "carry an explicit object-fall flag; flagged fires occurred at comparable rates across conditions (Structured 17.8 %, Unstructured 16.5 %; participant-level Welch p = 0.69) and added 4.0 s (SE 0.2) to time-to-extinguish. As a proxy available for all direct-edge fires, the fraction exceeding 5 s was likewise balanced".

The `delay` column of the within-wing frame holds the raw log's `Obj Fall` flag for sessions U14–U36; the 5-s proxy is a *proxy*, not a logged error.''')

code(r'''dl = lew[lew['delay'].notna()].copy()
dl['fall'] = (dl['delay'].astype(str).str.strip().str.lower() == 'obj fall').astype(int)
print(f'annotated fires: {len(dl)} from {dl.subject.nunique()} participants; flagged Obj Fall: {dl.fall.sum()}')
check('ObjFallNFires', len(dl)); check('ObjFallNSubj', dl.subject.nunique())
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    check(f'ObjFall{tag}Pct', dl[dl.condition == cd]['fall'].mean() * 100)
ft = [[int(dl[dl.condition == cd]['fall'].sum()), int((dl.condition == cd).sum() - dl[dl.condition == cd]['fall'].sum())] for cd in ['Structured', 'Unstructured']]
c2f, p2f, _, _ = st.chi2_contingency(ft, correction=True); check('ObjFallChi', c2f); check('ObjFallP', p2f)
of_subj = dl.groupby(['subject', 'condition'])['fall'].mean().reset_index()
check('ObjFallSubjP', st.ttest_ind(of_subj[of_subj.condition == 'Structured']['fall'], of_subj[of_subj.condition == 'Unstructured']['fall'], equal_var=False).pvalue)
m_fall = fit_lmm('time_s ~ fall', dl); report(m_fall, 'fall', 'extra seconds on Obj-Fall fires (LMM)')
check('ObjFallPenalty', m_fall.params['fall']); check('ObjFallPenaltySE', m_fall.bse['fall'])

# the T > 5 s proxy on all direct-edge fires
tab = []
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = dr[dr.condition == cd]; tab.append([(g['time_C'] > 5).sum(), (g['time_C'] <= 5).sum()])
    check(f'Equip{tag}Pct', (g['time_C'] > 5).mean() * 100)
c2, p2, _, _ = st.chi2_contingency(tab, correction=True); check('EquipChi', c2); check('EquipP', p2); check('EquipNFires', len(dr))
eq_subj = dr.groupby(['subject', 'condition']).apply(lambda g: (g['time_C'] > 5).mean(), include_groups=False).reset_index(name='p')
check('EquipSubjP', st.ttest_ind(eq_subj[eq_subj.condition == 'Structured']['p'], eq_subj[eq_subj.condition == 'Unstructured']['p'], equal_var=False).pvalue)''')

md(r'''## 11.2  Sensitivity to η, and why η is not identifiable here (Supplementary Figs S9, S16)

> *Paper:* "The surprisal-by-condition coefficient remained positive at every grid value … Because the eight-room graph has only three distinct edge-surprisal values, the standardised predictor is nearly invariant to η (correlation with the η = 0.80 predictor ≥ 0.997 across the grid), so this robustness is expected and is not evidence about η itself."

On the direct-edge fires (merged with the within-wing trial index), for each η on the grid 0.50–0.98 we recompute the directional surprisal $-\log\hat P_\eta(j\mid i)$, standardise it, and fit $\log T \sim \mathrm{wing\_trial} + \mathrm{surp}_z\times\mathrm{condition} + (1\mid\mathrm{subject})$ by **ML** (not REML — the fixed-effect design changes with η, so REML likelihoods are not comparable). The AIC profile is flat (range ≈ 0.4) and its minimum sits on the grid edge: η cannot be estimated from these data, which is why it is imported from Lynn et al. (2020). A per-participant profile (Fig. S16b) shows the same thing: most bootstrap CIs span the whole grid.''')

code(r'''de = dr.merge(lew[['subject', 'trial', 'wing_trial']].rename(columns={'trial': 'fire_n'}), on=['subject', 'fire_n'], how='inner')
print(f'direct-edge fires with a within-wing index: {len(de)} from {de.subject.nunique()} participants')
check('EtaNFires', len(de)); check('EtaNSubj', de.subject.nunique())
etas = np.round(np.arange(0.50, 0.985, 0.01), 2)
check('EtaGridLo', etas[0]); check('EtaGridHi', etas[-1]); check('EtaGridSteps', len(etas) - 1)
z80 = np.array([S[int(a) - 1, int(b) - 1] for a, b in zip(de.prev_room_immed, de.fire_room)])
prof = []
for e in etas:
    Ph_e = (1 - e) * P @ np.linalg.inv(np.eye(8) - e * P)
    S_e = snap_ties(-np.log(Ph_e))
    d = de.copy()
    d['surp'] = [S_e[int(a) - 1, int(b) - 1] for a, b in zip(d.prev_room_immed, d.fire_room)]
    d['surp_z'] = (d['surp'] - d['surp'].mean()) / d['surp'].std()
    m = smf.mixedlm('log_time ~ wing_trial + surp_z*cond', data=d, groups=d['subject']).fit(method='powell', reml=False)
    ci_ = m.conf_int().loc['surp_z:cond']
    prof.append(dict(eta=float(e), aic=-2 * m.llf + 2 * (len(m.params) + 1), beta=m.params['surp_z:cond'],
                     lo=ci_[0], hi=ci_[1], p=m.pvalues['surp_z:cond'], corr80=np.corrcoef(d['surp'], z80)[0, 1]))
prof = pd.DataFrame(prof)
display(prof.iloc[::8].round(4))
i80 = int(np.argmin(np.abs(etas - 0.80)))
print(f"AIC minimum at eta = {prof.loc[prof.aic.idxmin(), 'eta']:.2f} (grid edge); delta-AIC at 0.80 = {prof.loc[i80, 'aic'] - prof.aic.min():.2f}; AIC range {prof.aic.max() - prof.aic.min():.1f}")
check('EtaBest', prof.loc[prof.aic.idxmin(), 'eta']); check('EtaDeltaAICatPrior', prof.loc[i80, 'aic'] - prof.aic.min())
check('EtaAICRange', prof.aic.max() - prof.aic.min()); check('EtaProfileMonotoneSteps', (np.diff(prof.aic.values) < 0).sum())
check('EtaPredCorrMin', prof.corr80.min())
check('SurpEtaBetaAtPrior', prof.loc[i80, 'beta']); check('SurpEtaPAtPrior', prof.loc[i80, 'p'])
check('SurpEtaBetaLo', prof.beta.min()); check('SurpEtaBetaHi', prof.beta.max()); check('SurpEtaPMax', prof.p.max())
check('SurpEtaNSig', (prof.p < 0.05).sum()); check('SurpEtaNGrid', len(prof))''')

md(r"""**Per-participant profiles.** For each participant with ≥ 15 direct-edge fires we compute the Gaussian NLL of $\log T \sim a + b\,s_\eta(i\to j)$ at every grid value. Two definitions make the result platform-independent (the earlier bootstrap-of-argmin version gave different counts on macOS and Linux BLAS):

- a participant who never reached a fire through a bridge has only **two** distinct surprisal values, so changing η merely re-labels the regressor and the profile is *exactly* flat — its argmin is floating-point noise. Such profiles are counted as **flat** (NLL range < 10⁻⁶) and get no point estimate;
- the interval is the **95 % profile-likelihood set** $\{\eta : \mathrm{NLL}(\eta) - \min\mathrm{NLL} \le 1.92\}$ ($\chi^2_1(0.95)/2$), a threshold ~10¹² times the numerical noise, instead of a bootstrap of the argmin.""")

code(r"""egrid = np.round(np.arange(0.50, 0.985, 0.01), 2)
Slut = {float(e): -np.log((1 - e) * P @ np.linalg.inv(np.eye(8) - e * P)) for e in egrid}
PL_CUT, FLAT_TOL = 1.92, 1e-6

def nll(eta, pr_idx, rn_idx, y):
    X = np.column_stack([np.ones(len(y)), Slut[float(eta)][pr_idx, rn_idx]])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta; s2 = np.var(res) + 1e-9
    return -(-0.5 * len(y) * np.log(2 * np.pi * s2) - 0.5 * np.sum(res ** 2) / s2)

erows = []
for uid, g in dr.groupby('subject'):
    if len(g) < 15:
        continue
    pr_, rn_, y = g['prev_room_immed'].astype(int).values - 1, g['fire_room'].astype(int).values - 1, g['log_time'].values
    prof_ = np.array([nll(e, pr_, rn_, y) for e in egrid]); dprof = prof_ - prof_.min()
    inside = egrid[dprof <= PL_CUT]
    erows.append(dict(subject=uid, condition=g['condition'].iloc[0], n_fires=len(g),
                      n_distinct=len(np.unique(np.round(Slut[0.8][pr_, rn_], 6))), flat=bool(dprof.max() < FLAT_TOL),
                      nll_range=dprof.max(), eta=egrid[int(np.argmin(np.round(dprof, 6)))], lo=inside.min(), hi=inside.max()))
ed = pd.DataFrame(erows)
display(ed.round(4))
nonflat = ed[~ed.flat]
print(f'{len(ed)} participants with >= 15 direct-edge fires; {ed.flat.sum()} exactly flat profiles (all have {ed[ed.flat].n_distinct.max()} distinct surprisal values); '
      f'{((nonflat.eta <= egrid[0] + 1e-9) | (nonflat.eta >= egrid[-1] - 1e-9)).sum()} non-flat minima on a grid edge; '
      f'{((ed.lo <= egrid[0] + 1e-9) & (ed.hi >= egrid[-1] - 1e-9)).sum()} profile-likelihood intervals span the whole grid; max NLL range {ed.nll_range.max():.3f} nats')
check('EtaNFittable', len(ed)); check('EtaNFlat', ed.flat.sum())
check('EtaNAtEdge', ((nonflat.eta <= egrid[0] + 1e-9) | (nonflat.eta >= egrid[-1] - 1e-9)).sum())
check('EtaNCIFullRange', ((ed.lo <= egrid[0] + 1e-9) & (ed.hi >= egrid[-1] - 1e-9)).sum())
check('EtaMaxNllRange', ed.nll_range.max()); check('EtaGridWidth', egrid[-1] - egrid[0])
show_fig('figS9'); show_fig('figS16')""")

md(r'''## 11.3  Motor decomposition (Supplementary Fig. S10, Table S2)

> *Paper:* "Using the explicit furniture-interaction covariate, the motor component was … (95 % CI …, cluster bootstrap resampling subjects). Using camera-derived path length on the full sample, the motor component was … Every interval crosses zero."

`motor_share()` implements Section 1.8: refit the primary wing model with $\log(M+1)$ added, on the fires where the covariate is defined, and bootstrap participants. `N_BOOT = 400` reproduces the manuscript CIs (this is the slowest cell, ~3–5 min); the CI checks are skipped if you lowered `N_BOOT`.''')

code(r'''def motor_share(data, covar, exclude=None, n_boot=N_BOOT, seed=11):
    d = data.copy()
    if exclude:
        d = d[~d['subject'].isin(exclude)]
    d = d[d[covar].notna()].copy()
    d['mcov'] = np.log(d[covar] + 1.0)
    base = fit_lmm(FORM_WING, d).params['wing_trial:cond']
    adj = fit_lmm(FORM_WING + ' + mcov', d).params['wing_trial:cond']
    rng = np.random.default_rng(seed); subs = d['subject'].unique(); boot = []
    for _ in range(n_boot):
        pick = rng.choice(subs, len(subs), replace=True)
        db = pd.concat([d[d['subject'] == s] for s in pick], ignore_index=True)
        try:
            bb = fit_lmm(FORM_WING, db).params['wing_trial:cond']
            ba = fit_lmm(FORM_WING + ' + mcov', db).params['wing_trial:cond']
            boot.append((bb - ba) / bb * 100)
        except Exception:
            pass
    lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
    return dict(base=base, adj=adj, pct=(base - adj) / base * 100, lo=lo, hi=hi, nsub=d.subject.nunique(), nfire=len(d))

t0 = time.time()
CAM_EXCL = [13]     # subject 13: 573 camera teleports, corrupted trace
motor = {}
for covar, excl, tg, main_tag in [('n_obj', None, 'Nobj', 'Nobj'), ('path_length', None, 'Cam', 'Path'), ('path_length', CAM_EXCL, 'CamExcl', None)]:
    r = motor_share(lew, covar, excl)
    motor[tg] = r
    print(f'{covar:<12s} excl={excl}: base beta {r["base"]:+.4f} -> adjusted {r["adj"]:+.4f}; motor share {r["pct"]:+.1f}% [{r["lo"]:+.1f}, {r["hi"]:+.1f}]  ({r["nsub"]} participants, {r["nfire"]} fires)')
    check(f'Motor{tg}Base', r['base']); check(f'Motor{tg}Adj', r['adj']); check(f'Motor{tg}NSubj', r['nsub']); check(f'Motor{tg}NFires', r['nfire'])
    pct_tag = main_tag or 'CamExcl'
    check(f'Motor{pct_tag}Pct', r['pct'])
    if N_BOOT == 400:
        check(f'Motor{pct_tag}Lo', r['lo']); check(f'Motor{pct_tag}Hi', r['hi'])
    else:
        print('   (N_BOOT != 400: bootstrap CI checks skipped)')
print(f'motor decomposition took {time.time() - t0:.0f} s')
show_fig('figS10')''')

md(r'''## 11.4  Per-participant exploration covariates (Supplementary Fig. S11)

Per-participant path length, speed, stationary fraction and tortuosity are compared between conditions (Welch); each covariate is also entered into the primary model *with its wing-trial interaction* (a per-participant main effect alone is absorbed by the random intercept and cannot move the interaction), and the range of the resulting wing × condition coefficients is reported.''')

code(r'''for c, nm in [('total_path', 'CovarPathP'), ('mean_speed', 'CovarSpeedP'), ('frac_still', 'CovarStillP')]:
    tS_, tU_ = tfeat[tfeat.condition == 'Structured'][c], tfeat[tfeat.condition == 'Unstructured'][c]
    print(f'{c:<12s} Structured {tS_.mean():.3g}, Unstructured {tU_.mean():.3g}, Welch p = {st.ttest_ind(tS_, tU_, equal_var=False).pvalue:.2f}')
    check(nm, st.ttest_ind(tS_, tU_, equal_var=False).pvalue)
check('TeleportMWP', st.mannwhitneyu(tfeat[tfeat.condition == 'Structured']['n_teleports'], tfeat[tfeat.condition == 'Unstructured']['n_teleports']).pvalue)
check('TeleportMeanStruc', tfeat[tfeat.condition == 'Structured']['n_teleports'].mean()); check('TeleportMeanUnstruc', tfeat[tfeat.condition == 'Unstructured']['n_teleports'].mean())
tS_, tU_ = tfeat[tfeat.condition == 'Structured']['tortuosity'], tfeat[tfeat.condition == 'Unstructured']['tortuosity']
check('TortuosityP', st.ttest_ind(tS_, tU_, equal_var=False).pvalue)
t2 = tfeat[tfeat.tortuosity <= 500]
check('TortuosityNExtreme', len(tfeat) - len(t2))
check('TortuosityPExcl', st.ttest_ind(t2[t2.condition == 'Structured']['tortuosity'], t2[t2.condition == 'Unstructured']['tortuosity'], equal_var=False).pvalue)

cb = []
for c in ['total_path', 'mean_speed', 'tortuosity', 'frac_still']:
    dd = lew.merge(tfeat[['subject', c]], on='subject', how='left').dropna(subset=[c]).copy()
    dd['zc'] = (dd[c] - dd[c].mean()) / dd[c].std()
    mm = fit_lmm(FORM_WING + ' + zc*wing_trial', dd)
    cb.append(mm.params['wing_trial:cond']); print(f'wing x cond with {c:<12s} x wing_trial in the model: beta = {cb[-1]:+.4f}')
check('CovarBetaMax', max(cb)); check('CovarBetaMin', min(cb))
show_fig('figS11')''')

md(r'''# 12  Results 9 — An architectural cognitive load map (Fig. 3c,d; Supplementary Fig. S12)

## 12.1  Per-edge prediction

> *Paper:* "In the Structured condition, the two cross-wing bridges sit at higher per-edge median time-to-extinguish than the within-wing edges (slope r_s = 0.33, n = 12 edges). In the Unstructured condition the relationship reverses (r_s = −0.59, n = 12)".

Each of the 12 doorways gets its undirected surprisal and the median time-to-extinguish of the direct-edge fires reached through it (edges with ≥ 3 fires), per condition.''')

code(r'''ed_rows = []
for i in range(8):
    for j in range(i + 1, 8):
        if A[i, j] == 0:
            continue
        for cd in ['Structured', 'Unstructured']:
            sub = dr[(dr.condition == cd) & (((dr.prev_room_immed == i + 1) & (dr.fire_room == j + 1)) | ((dr.prev_room_immed == j + 1) & (dr.fire_room == i + 1)))]
            if len(sub) >= 3:
                ed_rows.append(dict(edge=f'R{i + 1}-R{j + 1}', condition=cd, surprisal=Ssym[i, j], median_time=sub.time_C.median(), n=len(sub)))
edge_tab = pd.DataFrame(ed_rows)
display(edge_tab.pivot(index='edge', columns='condition', values=['surprisal', 'median_time', 'n']).round(3))
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    e = edge_tab[edge_tab.condition == cd]
    print(f'{cd:<13s} per-edge Spearman r_s = {st.spearmanr(e.surprisal, e.median_time)[0]:+.2f} ({len(e)} edges)')
    check(f'PerEdge{tag}Rs', st.spearmanr(e.surprisal, e.median_time)[0])

# surprisal differential of the SR built on the EMPIRICAL transition frequencies (supplement)
cnt = np.zeros((8, 8))
for a, b in zip(dr.prev_room_immed, dr.fire_room):
    cnt[int(a) - 1, int(b) - 1] += 1
Pemp = cnt / cnt.sum(1, keepdims=True)
Phe = (1 - ETA) * Pemp @ np.linalg.inv(np.eye(8) - ETA * Pemp)
w2 = [-np.log(Phe[i, j]) for i in range(8) for j in range(8) if A[i, j] > 0 and Phe[i, j] > 0 and (i < 4) == (j < 4)]
b2 = [-np.log(Phe[i, j]) for i in range(8) for j in range(8) if A[i, j] > 0 and Phe[i, j] > 0 and (i < 4) != (j < 4)]
check('EmpiricalDiff', np.mean(b2) - np.mean(w2), note='within-vs-cross differential of the SR on observed transitions')
show_fig('fig3')''')

md(r'''## 12.2  SR-agent forward simulation (Supplementary Fig. S12)

> *Paper:* the simulation "reproduces a cross-wing cost difference between conditions in the observed direction, though smaller (simulated interaction β = 0.111 vs. 0.296 empirically under the same specification), but it reproduces neither the within-wing accumulation (β = −0.001 vs. −0.027) nor the Unstructured facilitation on switch fires."

Simulated cohorts (`data/sim_pure_sr.csv`, `data/sim_sr_gain.csv`; generated by `scripts/simulate_sr_agent.py`, 100 agents per condition, time = baseline + gain × surprisal + noise, with the gain the only between-condition difference) have **no participant random intercept**, so a mixed model is degenerate on them. Simulated and real cohorts are therefore fit with the *same* cluster-robust OLS specifications, `log_time ~ wing_trial*cond` and `log_time ~ is_switch*cond`, and compared on sign and shape only.''')

code(r'''SIM_W, SIM_S = 'log_time ~ wing_trial*cond', 'log_time ~ is_switch_i*cond'
for f, tg in [('sim_pure_sr.csv', 'PureSR'), ('sim_sr_gain.csv', 'SRGain')]:
    sim = pd.read_csv(DATA / f).dropna(subset=['surprisal', 'is_switch'])
    sim['cond'] = (sim['condition'] == 'Structured').astype(int); sim['is_switch_i'] = sim['is_switch'].astype(int)
    mw, ms_ = ols_cr(SIM_W, sim), ols_cr(SIM_S, sim)
    print(f'{tg:<7s} ({sim.subject.nunique()} agents): wing x cond {mw.params["wing_trial:cond"]:+.3f} (p = {mw.pvalues["wing_trial:cond"]:.3g}); '
          f'switch x cond {ms_.params["is_switch_i:cond"]:+.3f} (p = {ms_.pvalues["is_switch_i:cond"]:.3g}); switch effect U {ms_.params["is_switch_i"]:+.3f}, S {ms_.params["is_switch_i"] + ms_.params["is_switch_i:cond"]:+.3f}')
    check(f'Sim{tg}WingBeta', mw.params['wing_trial:cond']); check(f'Sim{tg}WingP', mw.pvalues['wing_trial:cond'])
    check(f'Sim{tg}SwitchBeta', ms_.params['is_switch_i:cond']); check(f'Sim{tg}SwitchP', ms_.pvalues['is_switch_i:cond'])
    check(f'Sim{tg}SwitchUnstruc', ms_.params['is_switch_i']); check(f'Sim{tg}SwitchStruc', ms_.params['is_switch_i'] + ms_.params['is_switch_i:cond'])
    check(f'Sim{tg}NAgents', sim.subject.nunique())
mrw, mrs = ols_cr(SIM_W, lew), ols_cr(SIM_S, sw)
print(f'real data under the same spec: wing x cond {mrw.params["wing_trial:cond"]:+.3f}; switch x cond {mrs.params["is_switch_i:cond"]:+.3f}')
check('SimRealWingBeta', mrw.params['wing_trial:cond']); check('SimRealWingP', mrw.pvalues['wing_trial:cond'])
check('SimRealSwitchBeta', mrs.params['is_switch_i:cond']); check('SimRealSwitchP', mrs.pvalues['is_switch_i:cond'])
check('SimRealSwitchUnstruc', mrs.params['is_switch_i']); check('SimRealSwitchStruc', mrs.params['is_switch_i'] + mrs.params['is_switch_i:cond'])
show_fig('figS12')''')
