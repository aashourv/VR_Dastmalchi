# ---- Part 5: Results 4-7 ----
md(r'''# 7  Results 4 — The boundary cost holds at the doorway level, with room identity held constant

## 7.1  Boundary rooms, entered via a bridge or via a within-wing doorway (Fig. 5b)

> *Paper:* "The cleanest test of the predicted boundary cost compares fires reached via cross-wing edges with fires reached via within-wing edges, restricted to the same four boundary rooms (R3, R4, R5, R6). … A mixed model fit on this boundary-room-only sample, log(T) ~ cross × condition + C(fire_room) + (1 | subject), gives the cross-wing-by-condition interaction at β = 0.273, p = 0.006."

The frame is `bdy` (direct-edge fires whose fire room is R3–R6). `cross = 1` when the immediately preceding room was in the other wing, i.e. the fire was reached through a bridge. Room identity enters as a fixed effect, so the comparison is between doorway types *within* each room.''')

code(r'''for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = bdy[bdy.condition == cd]
    cm, wm = g[g['cross'] == 1]['time_C'].median(), g[g['cross'] == 0]['time_C'].median()
    mwp = st.mannwhitneyu(g[g['cross'] == 1]['time_C'], g[g['cross'] == 0]['time_C']).pvalue
    print(f'{cd:<13s} cross-entry median {cm:.2f} s (n = {(g.cross == 1).sum()}), within-entry median {wm:.2f} s (n = {(g.cross == 0).sum()}): cost {cm - wm:+.2f} s, MW p = {mwp:.3f}')
    check(f'Bdy{tag}Cross', cm); check(f'Bdy{tag}Within', wm); check(f'Bdy{tag}Cost', cm - wm)
    check(f'Bdy{tag}CrossN', (g['cross'] == 1).sum()); check(f'Bdy{tag}WithinN', (g['cross'] == 0).sum())
    check('BdyMWP' if cd == 'Structured' else 'BdyUnstrucMWP', mwp)

FORM_BDY = 'log_time ~ cross*cond + C(fire_room)'
m_bdy = fit_lmm(FORM_BDY, bdy)
print(m_bdy.summary().tables[1])
report(m_bdy, 'cross:cond', 'LMM-RI + room FE  cross x cond (boundary rooms)')
check('BdyBeta', m_bdy.params['cross:cond']); check('BdyP', m_bdy.pvalues['cross:cond']); check('BdySEmain', m_bdy.bse['cross:cond'])

m_bdy_rs = fit_lmm(FORM_BDY, bdy, re_formula='1 + cross'); m_bdy_gee = gee_ex(FORM_BDY, bdy); m_bdy_ols = ols_cr(FORM_BDY, bdy)
report(m_bdy_rs, 'cross:cond', 'LMM-RS'); report(m_bdy_gee, 'cross:cond', 'GEE'); report(m_bdy_ols, 'cross:cond', 'OLS-CR')
check('BdyBetaRS', m_bdy_rs.params['cross:cond']); check('BdyPRS', m_bdy_rs.pvalues['cross:cond']); check('BdySErs', m_bdy_rs.bse['cross:cond'])
check('BdyBetaGEE', m_bdy_gee.params['cross:cond']); check('BdyPGEE', m_bdy_gee.pvalues['cross:cond']); check('BdySEgee', m_bdy_gee.bse['cross:cond'])
check('BdyBetaOLS', m_bdy_ols.params['cross:cond']); check('BdyPOLS', m_bdy_ols.pvalues['cross:cond']); check('BdySEols', m_bdy_ols.bse['cross:cond'])''')

md(r'''## 7.2  Surprisal and time-to-extinguish at the trial level (Fig. 5d)

> *Paper:* "Spearman correlation between per-fire surprisal and time-to-extinguish is r_s = … in Structured and … in Unstructured. Neither pooled correlation on its own carries the claim, and because fires are nested within participants the between-condition contrast is tested at the participant level … and a mixed model on all direct-edge fires gives a cross-wing-by-condition interaction".

Each direct-edge fire gets the undirected edge surprisal `Ssym[i, j]` of the doorway it was reached through. Pooled Spearman per condition is descriptive; the condition contrast is made on **per-participant** $r_s$ (participants with ≥ 5 direct-edge fires and more than one surprisal value) with a Welch *t*, and with the LMM $\log T \sim \mathrm{cross}\times\mathrm{condition}$ on all direct-edge fires. Adding room fixed effects *within* each condition shows that the Unstructured cross-wing "fastness" is a room effect while the Structured cost is not.''')

code(r'''dr['surprisal'] = [Ssym[i - 1, j - 1] for i, j in zip(dr.prev_room_immed, dr.fire_room)]
print('distinct edge-surprisal values on this graph:', np.unique(np.round(dr.surprisal, 3)))
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = dr[dr.condition == cd]
    rs, pp = st.spearmanr(g['surprisal'], g['time_C'])
    print(f'{cd:<13s} pooled Spearman r_s = {rs:+.3f}, p = {pp:.2g} (n = {len(g)} fires, {g.subject.nunique()} participants)')
    check(f'SurpTime{tag}Rs', rs); check(f'SurpTime{tag}P', pp)

# participant-level contrast
rs_subj = []
for s, g in dr.groupby('subject'):
    if g['surprisal'].nunique() > 1 and len(g) >= 5:
        rs_subj.append(dict(subject=s, condition=g['condition'].iloc[0], rs=st.spearmanr(g['surprisal'], g['time_C'])[0]))
rs_subj = pd.DataFrame(rs_subj)
rsS, rsU = rs_subj[rs_subj.condition == 'Structured']['rs'], rs_subj[rs_subj.condition == 'Unstructured']['rs']
tt_rs = st.ttest_ind(rsS, rsU, equal_var=False)
print(f'per-participant r_s: Structured mean {rsS.mean():+.2f} (n = {len(rsS)}), Unstructured {rsU.mean():+.2f} (n = {len(rsU)}); Welch t = {tt_rs.statistic:.2f}, p = {tt_rs.pvalue:.3f}')
check('SurpTimeSubjMeanStruc', rsS.mean()); check('SurpTimeSubjMeanUnstruc', rsU.mean())
check('SurpTimeSubjT', tt_rs.statistic); check('SurpTimeSubjP', tt_rs.pvalue); check('SurpTimeSubjNStruc', len(rsS)); check('SurpTimeSubjNUnstruc', len(rsU))

m_cx = fit_lmm('log_time ~ cross*cond', dr)
report(m_cx, 'cross:cond', 'LMM-RI  cross x cond, all direct-edge fires')
check('CrossAllBeta', m_cx.params['cross:cond']); check('CrossAllP', m_cx.pvalues['cross:cond'])
for cd, tag in [('Unstructured', 'Unstruc'), ('Structured', 'Struc')]:
    mm = fit_lmm('log_time ~ cross + C(fire_room)', dr[dr.condition == cd])
    report(mm, 'cross', f'LMM-RI + room FE, {cd} only: cross')
    check(f'CrossFE{tag}Beta', mm.params['cross']); check(f'CrossFE{tag}P', mm.pvalues['cross'])''')

md(r'''## 7.3  Two learning trajectories (Fig. 5c)

> *Paper:* Unstructured "exponential time constant τ = 2 fires, participant-bootstrap 95 % CI [1, 7]", Structured "τ = 15 fires, 95 % CI [5, 46] … the bootstrap interval on the difference in floors, [−3.3, 0.1] s, includes zero."

$T(k) = T_\infty + A e^{-k/\tau}$ is fit to the per-fire-index *median* of the direct-edge fires in each condition (indices with ≥ 4 fires). Confidence intervals come from a **participant-cluster bootstrap** (500 resamples of participants with replacement, refitting the curve each time).''')

code(r'''def exp_fit(su):
    su = su.sort_values(['subject', 'fire_n']).copy()
    su['k'] = su.groupby('subject').cumcount()
    gr = su.groupby('k')['time_C'].agg(['median', 'count']).reset_index()
    gr = gr[gr['count'] >= 4]
    p, _ = curve_fit(expo, gr['k'].values.astype(float), gr['median'].values,
                     p0=[3.0, 3.0, 5.0], bounds=([0, -5, 0.5], [15, 25, 100]), maxfev=10000)
    return p            # (T_inf, A, tau)

fits = {}
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    fits[cd] = exp_fit(dr[dr.condition == cd])
    print(f'{cd:<13s} T_inf = {fits[cd][0]:.2f} s, tau = {fits[cd][2]:.1f} fires')
    check(f'Tau{tag}', fits[cd][2]); check(f'Asymptote{tag}', fits[cd][0])

rng = np.random.default_rng(5); boot = {'Structured': [], 'Unstructured': []}
for cd in boot:
    dc = dr[dr.condition == cd]; subs = dc.subject.unique()
    for _ in range(500):
        pick = rng.choice(subs, len(subs), replace=True)
        db = pd.concat([dc[dc.subject == s].assign(subject=f'{s}_{k}') for k, s in enumerate(pick)], ignore_index=True)
        try:
            boot[cd].append(exp_fit(db))
        except Exception:
            pass
bS, bU = np.array(boot['Structured']), np.array(boot['Unstructured'])
for tag, b in [('Struc', bS), ('Unstruc', bU)]:
    lo, hi = np.percentile(b[:, 2], [2.5, 97.5]); print(f'{tag:<8s} tau 95% CI [{lo:.0f}, {hi:.0f}]')
    check(f'Tau{tag}CIlo', lo); check(f'Tau{tag}CIhi', hi)
nb_ = min(len(bS), len(bU)); dfloor = bS[:nb_, 0] - bU[:nb_, 0]
print(f'Structured - Unstructured floor: 95% CI [{np.percentile(dfloor, 2.5):+.1f}, {np.percentile(dfloor, 97.5):+.1f}] s')
check('AsymptoteDiffCIlo', np.percentile(dfloor, 2.5)); check('AsymptoteDiffCIhi', np.percentile(dfloor, 97.5))
show_fig('fig5')''')

md(r'''# 8  Results 5 — Mechanism: the two conditions leave opposite per-room signatures

> *Paper:* the condition difference in cross-entry medians "is near zero at R3 and R4 (Wing A boundary rooms), and reaches … at R5 and R6 (Wing B). The asymmetry tracks visit allocation … Per-room within-room learning … is negative in Unstructured at the three over-visited Wing B rooms".''')

code(r'''WORD = {3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight'}
print('cross-entry medians (s):')
for rm in [3, 4, 5, 6]:
    vals_ = {}
    for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
        g = bdy[(bdy.condition == cd) & (bdy.fire_room == rm) & (bdy['cross'] == 1)]
        vals_[cd] = g['time_C'].median(); check(f'CrossEntry{tag}R{WORD[rm]}', vals_[cd])
    print(f'  R{rm}: Structured {vals_["Structured"]:.2f}, Unstructured {vals_["Unstructured"]:.2f}, diff {vals_["Structured"] - vals_["Unstructured"]:+.2f}')
    if rm in (5, 6):
        check(f'CrossEntryDiffR{WORD[rm]}', vals_['Structured'] - vals_['Unstructured'])

gS, gU = dr[dr.condition == 'Structured'], dr[dr.condition == 'Unstructured']
check('WingBShareStruc', (gS.fire_room >= 5).mean() * 100); check('WingBShareUnstruc', (gU.fire_room >= 5).mean() * 100)
check('WingAShareStrucPct', (gS.fire_room <= 4).mean() * 100); check('WingBShareUnstrucPct', (gU.fire_room >= 5).mean() * 100)
for rm in [5, 7, 8]:
    check(f'VisitUnstrucR{WORD[rm]}', (gU.fire_room == rm).sum() / gU.subject.nunique()); check(f'VisitStrucR{WORD[rm]}', (gS.fire_room == rm).sum() / gS.subject.nunique())

print('\nwithin-room learning in Unstructured (within-room fire index vs time):')
for rm in [5, 7, 8]:
    g = gU[gU.fire_room == rm].copy()
    g['k'] = g.groupby('subject').cumcount() + 1
    rs2, p2 = st.spearmanr(g['k'], g['time_C'])
    mr = fit_lmm('log_time ~ k', g)
    print(f'  R{rm}: r_s = {rs2:+.2f}, p = {p2:.3f}, n = {len(g)}; LMM slope {mr.params["k"]:+.3f}, p = {mr.pvalues["k"]:.3f}')
    check(f'WithinRoomR{WORD[rm]}Rs', rs2); check(f'WithinRoomR{WORD[rm]}P', p2); check(f'WithinRoomR{WORD[rm]}N', len(g))
    check(f'WithinRoomR{WORD[rm]}LmmBeta', mr.params['k']); check(f'WithinRoomR{WORD[rm]}LmmP', mr.pvalues['k'])

# supplement: visit allocation and per-room learning pooled over rooms
check('RoomSeqNSubj', dr.subject.nunique())
vf = dr.groupby(['subject', 'condition', 'fire_room']).size().rename('n').reset_index()
tot = dr.groupby(['subject', 'condition']).size().rename('tot').reset_index()
vf = vf.merge(tot); vf['frac'] = vf['n'] / vf['tot']
pv = vf.groupby(['condition', 'fire_room'])['frac'].mean().unstack(0)
rv, pvp = st.pearsonr(pv['Structured'], pv['Unstructured']); check('RoomVisitR', rv); check('RoomVisitP', pvp)
tm = dr.groupby(['condition', 'fire_room'])['time_C'].mean().unstack(0)
rt, ptp = st.pearsonr(tm['Structured'], tm['Unstructured']); check('RoomTimeR', rt); check('RoomTimeP', ptp)
pr = dr.copy(); pr['k'] = pr.groupby(['subject', 'fire_room']).cumcount() + 1
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = pr[pr.condition == cd]; rs_, pp_ = st.spearmanr(g['k'], g['time_C'])
    check(f'PerRoomLearn{tag}Rs', rs_); check(f'PerRoomLearn{tag}P', pp_)
g6 = pr[(pr.condition == 'Unstructured') & (pr.fire_room == 6)]
check('RoomSixNFires', len(g6)); check('RoomSixPerSubj', len(g6) / pr[pr.condition == 'Unstructured'].subject.nunique())
rs6, p6 = st.spearmanr(g6['k'], g6['time_C']); check('RoomSixRs', rs6); check('RoomSixP', p6)
# joint wing-level + room-level learning indices, Structured only
jm = dr.copy(); jm['wing_lab'] = np.where(jm.fire_room <= 4, 'A', 'B')
jm['fire_in_wing_k'] = jm.groupby(['subject', 'wing_lab']).cumcount() + 1; jm['fire_in_room_k'] = jm.groupby(['subject', 'fire_room']).cumcount() + 1
mj = fit_lmm('log_time ~ fire_in_wing_k + fire_in_room_k', jm[jm.condition == 'Structured'])
report(mj, 'fire_in_wing_k', 'joint model (Structured): wing-level index'); report(mj, 'fire_in_room_k', 'joint model (Structured): room-level index')
check('JointWingBeta', mj.params['fire_in_wing_k']); check('JointWingP', mj.pvalues['fire_in_wing_k']); check('JointRoomBeta', mj.params['fire_in_room_k']); check('JointRoomP', mj.pvalues['fire_in_room_k'])''')

md(r'''# 9  Results 6 — The boundary cost is predictive, not motor habit interference (Supplementary Fig. S7)

A motor-habit account ("go to the couch in Wing A") predicts (i) *more* furniture interactions on Structured cross-wing fires than on within-wing fires, and (ii) a Structured-specific decay of the bridge cost over consecutive crossings. Both are tested on the annotated sessions (`fires_with_nobj.csv`, direct-edge, 0.5–30 s) and on the bridge fires of `dr`.''')

code(r'''dn = nbj[(nbj['dist'] == 1) & nbj['time_C'].between(0.5, 30)].copy()
dn['cross'] = ((dn['prev_room_immed'] <= 4) != (dn['fire_room'] <= 4)).astype(int)
print(f'annotated direct-edge fires: {len(dn)} from {dn.subject.nunique()} participants')
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    g = dn[dn.condition == cd]
    c1, w1 = g[g['cross'] == 1]['n_obj'], g[g['cross'] == 0]['n_obj']
    print(f'{cd:<13s} mean n_obj: cross-wing {c1.mean():.2f} (n = {len(c1)}), within-wing {w1.mean():.2f} (n = {len(w1)}); MW p = {st.mannwhitneyu(c1, w1).pvalue:.3f}')
    check(f'Habit{tag}Cross', c1.mean()); check(f'Habit{tag}Within', w1.mean()); check(f'Habit{tag}CrossN', len(c1)); check(f'Habit{tag}WithinN', len(w1))
    check(f'Habit{tag}P', st.mannwhitneyu(c1, w1).pvalue)
    if cd == 'Structured':
        check('HabitCrossPct', (c1 >= 2).mean() * 100); check('HabitWithinPct', (w1 >= 2).mean() * 100)

# does the bridge cost decay over consecutive cross-wing fires, and faster in Structured?
br = dr[dr['cross'] == 1].copy(); br['bridge_k'] = br.groupby('subject').cumcount() + 1
for cd, tag in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    mm = fit_lmm('log_time ~ bridge_k', br[br.condition == cd]); report(mm, 'bridge_k', f'bridge decay, {cd}')
    check(f'BridgeDecay{tag}Beta', mm.params['bridge_k']); check(f'BridgeDecay{tag}P', mm.pvalues['bridge_k'])
mi = fit_lmm('log_time ~ bridge_k*cond', br); report(mi, 'bridge_k:cond', 'bridge_k x cond')
check('BridgeKBeta', mi.params['bridge_k:cond']); check('BridgeKP', mi.pvalues['bridge_k:cond'])
show_fig('figS7')''')

md(r'''# 10  Results 7 — Graph topology naturally constrains exploration (Fig. 6, Supplementary Fig. S8)

## 10.1  Mean first-passage time and the five-step random-walk baseline

For a uniform random walk with transition matrix $P$, the mean first-passage time from room $i$ to the set $\mathcal T$ (the other wing) solves $(I - Q)\,\mathbf t = \mathbf 1$ with $Q$ the sub-matrix of $P$ on the non-target rooms. Because a fire ignites **every five room visits**, the chance level for "next fire in the same wing" is the **five-step** same-wing probability $\frac1N\sum_i \sum_{j\in\mathrm{wing}(i)} (P^5)_{ij}$, not the one-step edge fraction $10/12$.''')

code(r'''def mfpt(Pm, target):
    idx = [i for i in range(8) if i not in target]
    Qm = Pm[np.ix_(idx, idx)]
    t = np.linalg.solve(np.eye(len(idx)) - Qm, np.ones(len(idx)))
    return dict(zip(idx, t))
M = {}; M.update(mfpt(P, set(range(4, 8)))); M.update(mfpt(P, set(range(4))))
print('MFPT to the other wing (steps):', {f'R{i + 1}': round(M[i], 2) for i in range(8)})
check('MfptInterior', np.mean([M[i] for i in [0, 1, 6, 7]])); check('MfptBoundary', np.mean([M[i] for i in [2, 3, 4, 5]])); check('MfptMean', np.mean(list(M.values())))

def same_wing_k(Pm, k):
    Pk = np.linalg.matrix_power(Pm, k)
    return float(np.mean([Pk[i, :4].sum() if i < 4 else Pk[i, 4:].sum() for i in range(8)]))
rw1, rw5 = same_wing_k(P, 1), same_wing_k(P, 5)
print(f'P(same wing) after 1 step = {rw1:.3f} (= 10/12); after 5 steps = {rw5:.3f}')
check('SameWingRWOne', rw1); check('SameWingRW', rw5)
gap = fc.sort_values(['subject', 'fire_n']).groupby('subject')['rooms_pos'].diff().dropna()
check('FireSpacingMean', gap.mean(), note='observed room visits between consecutive fires')

# empirical wing-stickiness per participant = 1 - P(switch)
per = sw.groupby('subject').apply(lambda g: 1 - g['is_switch_i'].mean(), include_groups=False)
cof = sw.drop_duplicates('subject').set_index('subject')['condition']
pS, pU = per[[s for s in per.index if cof[s] == 'Structured']], per[[s for s in per.index if cof[s] == 'Unstructured']]
ttw = st.ttest_ind(pS, pU, equal_var=False)
print(f'empirical P(same wing): overall {1 - sw.is_switch_i.mean():.2f}; Structured {pS.mean():.2f} (n = {len(pS)}), Unstructured {pU.mean():.2f} (n = {len(pU)}); Welch t = {ttw.statistic:+.2f}, p = {ttw.pvalue:.3f}')
check('SameWingOverall', 1 - sw['is_switch_i'].mean()); check('SameWingStruc', pS.mean()); check('SameWingUnstruc', pU.mean())
check('SameWingT', ttw.statistic); check('SameWingP', ttw.pvalue)
for tag, v in [('Struc', pS), ('Unstruc', pU)]:
    t1 = st.ttest_1samp(v, rw5)
    print(f'  {tag} vs 5-step baseline {rw5:.2f}: t = {t1.statistic:+.2f}, p = {t1.pvalue:.3f}')
    check(f'SameWing{tag}VsRWt', t1.statistic); check(f'SameWing{tag}VsRWp', t1.pvalue)''')

md(r'''## 10.2  Wing-exposure imbalance and wing-locked participants (Fig. 6c)

> *Paper:* "10 completed fewer than 20 % or more than 80 % of their fires in one wing (8 Unstructured, 2 Structured), and two of them (U10 and U12, both Unstructured) never had a fire in Wing A at all." Both primary interactions are refit on the wing-balanced participants.''')

code(r'''wfrac = lew.groupby('subject').apply(lambda g: (g['wing'] == 'A').mean(), include_groups=False).rename('frac_a').reset_index()
wfrac = wfrac.merge(lew.drop_duplicates('subject')[['subject', 'condition']])
imb = wfrac[(wfrac.frac_a < 0.20) | (wfrac.frac_a > 0.80)]
bal = wfrac[(wfrac.frac_a >= 0.20) & (wfrac.frac_a <= 0.80)]['subject']
print('wing-imbalanced participants:', imb.sort_values('frac_a')[['subject', 'condition', 'frac_a']].round(2).to_string(index=False))
check('ImbalancedN', len(imb)); check('ImbalancedStruc', (imb.condition == 'Structured').sum()); check('ImbalancedUnstruc', (imb.condition == 'Unstructured').sum())
check('WingBalNSubj', len(bal))
mb = fit_lmm(FORM_WING, lew[lew.subject.isin(bal)]); report(mb, 'wing_trial:cond', f'wing model, {len(bal)} wing-balanced participants')
check('WingExpBeta', mb.params['wing_trial:cond']); check('WingExpP', mb.pvalues['wing_trial:cond'])
ms2 = fit_lmm(FORM_SW, sw[sw.subject.isin(bal)]); report(ms2, 'is_switch_i:cond', 'switch model, wing-balanced participants')
check('SwitchExpBeta', ms2.params['is_switch_i:cond']); check('SwitchExpP', ms2.pvalues['is_switch_i:cond'])
show_fig('fig6'); show_fig('figS8')''')
