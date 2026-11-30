# ---- Part 7: Methods checks, single source, ledger ----
md(r'''# 13  Methods checks

## 13.1  Counterbalancing and collection order

Condition assignment alternated by subject number. Two audits: the wing each participant's first fire fell in is independent of condition (χ²), and mean subject ID does not differ between conditions (collection order).''')

code(r'''first = lew.sort_values(['subject', 'trial']).groupby('subject').first()
ct = pd.crosstab(first['condition'], first['wing']); display(ct)
c3, p3, _, _ = st.chi2_contingency(ct.values, correction=False)
check('WingTrialOneChi', c3); check('WingTrialOneP', p3)
for cd, tg in [('Structured', 'Struc'), ('Unstructured', 'Unstruc')]:
    gg = first[first.condition == cd]
    check(f'TrialOneA{tg}', (gg['wing'] == 'A').sum()); check(f'TrialOneB{tg}', (gg['wing'] == 'B').sum())
ids = lew.drop_duplicates('subject')[['subject', 'condition']]
iS2, iU2 = ids[ids.condition == 'Structured']['subject'], ids[ids.condition == 'Unstructured']['subject']
tt2 = st.ttest_ind(iS2, iU2, equal_var=False)
check('SubjIdStruc', iS2.mean()); check('SubjIdUnstruc', iU2.mean()); check('CollectOrderT', tt2.statistic); check('CollectOrderP', tt2.pvalue)''')

md(r'''## 13.2  Room-to-graph mapping validation and the apparatus (Supplementary Fig. S13)

Room identity is assigned from the camera position. A *k* = 8 K-means clustering of the (x, z) camera samples recovers eight well-separated clusters (silhouette and minimum inter-centroid distance reported in the supplement). Fig. S13 shows the headset training scene and the two furniture items.''')

code(r'''from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
cam = pd.read_csv(DATA / 'camera_traces_v2.csv'); X = cam[['x', 'z']].values
km = KMeans(n_clusters=8, n_init=20, random_state=0).fit(X)
sil = silhouette_score(X[::5], km.labels_[::5])
cent = km.cluster_centers_; dmin = min(np.linalg.norm(cent[i] - cent[j]) for i in range(8) for j in range(i + 1, 8))
print(f'{len(cam)} camera samples; silhouette = {sil:.3f}; minimum inter-centroid distance = {dmin:.2f} m')
check('RoomClusterSilhouette', sil); check('RoomClusterMinDist', dmin)
show_fig('figS13')''')

md(r'''## 13.3  Minimum detectable effects

Post-hoc "achieved power" computed from the fitted model is a deterministic function of the observed *z* and adds nothing to the *p*-value. The informative design quantity is the **minimum detectable interaction at 80 % power** (two-sided α = 0.05): $\mathrm{MDE} = (z_{0.975} + z_{0.80})\,\mathrm{SE} \approx 2.80\,\mathrm{SE}$, for each primary interaction under the random-intercept and random-slope specifications.''')

code(r'''K = st.norm.ppf(0.975) + st.norm.ppf(0.80)
print(f'MDE multiplier = {K:.3f}')
for nm, m, key in [('MdeWingRI', m_wing, 'wing_trial:cond'), ('MdeWingRS', m_wing_rs, 'wing_trial:cond'),
                   ('MdeSwitchRI', m_sw, 'is_switch_i:cond'), ('MdeSwitchRS', m_sw_rs, 'is_switch_i:cond'),
                   ('MdeBdyRI', m_bdy, 'cross:cond'), ('MdeBdyRS', m_bdy_rs, 'cross:cond')]:
    print(f'{nm:<12s} SE = {m.bse[key]:.4f} -> MDE = {K * m.bse[key]:.4f} log s  (observed beta {m.params[key]:+.4f})')
    check(nm, K * m.bse[key])''')

md(r'''## 13.4  Supplementary Tables S1 and S2, assembled from the models above

Table S1: β, SE, *p* of each primary interaction under the four specifications. Table S2: the motor-decomposition rows.''')

code(r'''rows = []
for eff, key, mods in [('wing_trial x cond', 'wing_trial:cond', [('LMM-RI', m_wing), ('LMM-RS', m_wing_rs), ('GEE', m_wing_gee), ('OLS-CR', m_wing_ols)]),
                       ('is_switch x cond', 'is_switch_i:cond', [('LMM-RI', m_sw), ('LMM-RS', m_sw_rs), ('GEE', m_sw_gee), ('OLS-CR', m_sw_ols)]),
                       ('cross x cond | room FE', 'cross:cond', [('LMM-RI', m_bdy), ('LMM-RS', m_bdy_rs), ('GEE', m_bdy_gee), ('OLS-CR', m_bdy_ols)])]:
    for spec, m in mods:
        rows.append(dict(effect=eff, specification=spec, beta=m.params[key], SE=m.bse[key], p=m.pvalues[key]))
rows.append(dict(effect='wing_trial x cond', specification='permutation (2000)', beta=wing_beta, SE=np.nan, p=perm_p(null_wing, wing_beta)))
rows.append(dict(effect='is_switch x cond', specification='permutation (2000)', beta=sw_beta, SE=np.nan, p=perm_p(null_sw, sw_beta)))
tableS1 = pd.DataFrame(rows)
print('Table S1'); display(tableS1.round(4))
tableS2 = pd.DataFrame([dict(covariate=k, **{kk: vv for kk, vv in v.items()}) for k, v in motor.items()])
print('Table S2'); display(tableS2.round(3))''')

md(r'''# 14  Single source of truth

Everything above recomputed the manuscript's numbers one analysis at a time. The package's official generator, `scripts/build_manuscript_values.py`, does the same computation in one pass and writes `values.tex` + `values.json`, which the LaTeX reads. Running it here and diffing against the shipped file closes the loop: the notebook, the generator and the PDF agree. Then all 23 figures are rebuilt through the registry and the coherence gate (`scripts/preflight.py`: seven checks — values freshness, figure annotations vs `values.json`, no hard-coded numbers in the LaTeX, registry completeness, …) is run.''')

code(r'''shipped = {v['name']: v['formatted'] for v in VALS.values()}
t0 = time.time()
r = subprocess.run([sys.executable, 'scripts/build_manuscript_values.py'], capture_output=True, text=True, cwd=ROOT)
print(r.stdout[-1200:]); print(r.stderr[-600:]); assert r.returncode == 0, 'generator failed'
new = {v['name']: v['formatted'] for v in json.load(open(ROOT / 'values.json'))['values']}
changed = [(k, shipped[k], new[k]) for k in new if k in shipped and shipped[k] != new[k]]
print(f'generator: {len(new)} macros in {time.time() - t0:.0f} s; changed vs shipped: {len(changed)}; added/removed: {sorted(set(new) ^ set(shipped))}')
for k, a, b in changed:
    print(f'   {k}: shipped {a} -> regenerated {b}')
assert not changed, "regenerated values differ from the shipped values.json"''')

code(r'''t0 = time.time()
r = subprocess.run([sys.executable, 'make_all_figures.py'], capture_output=True, text=True, cwd=ROOT)
print(r.stdout[-1500:]); assert r.returncode == 0, 'figure build failed'
print(f'figures rebuilt in {time.time() - t0:.0f} s')
r = subprocess.run([sys.executable, 'scripts/preflight.py'], capture_output=True, text=True, cwd=ROOT)
print(r.stdout[-2500:]); print(r.stderr[-500:])
assert r.returncode == 0, 'coherence gate FAILED'
print('coherence gate: PASS')''')

md(r'''## 14.1  Optional: compile the PDFs

The LaTeX sources are not part of the code repository (they live in the manuscript package). When they are present alongside this notebook, set `COMPILE_PDF = True` in Section 2.2 to install TeX Live (apt, ~5 min on Colab) and compile `manuscript.tex`, `supplement.tex` and `cover_letter.tex` (each reads `values.tex`); otherwise this cell only reports that there is nothing to compile.''')

code(r'''if not (ROOT / 'manuscript.tex').exists():
    print('No LaTeX sources in this checkout (code repository); values.tex is the file the manuscript reads.')
elif COMPILE_PDF:
    if shutil.which('pdflatex') is None:
        subprocess.run('apt-get -qq update && apt-get -qq install -y texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra biber > /dev/null', shell=True, check=True)
    for f in ['manuscript', 'supplement', 'cover_letter']:
        for cmd in ([ 'pdflatex', '-interaction=nonstopmode', f'{f}.tex'], ['bibtex', f], ['pdflatex', '-interaction=nonstopmode', f'{f}.tex'], ['pdflatex', '-interaction=nonstopmode', f'{f}.tex']):
            subprocess.run(cmd, capture_output=True, cwd=ROOT)
        print(f, 'compiled' if (ROOT / f'{f}.pdf').exists() else 'FAILED')
else:
    print('COMPILE_PDF is False; the PDFs are not recompiled.')''')

md(r'''# 15  Ledger — every check in one table

Each row is one macro: the value recomputed in this notebook, the value shipped in `values.json`, and whether they agree at display precision. The notebook ends with an assertion that every check passed.''')

code(r'''ledger = pd.DataFrame(LEDGER)
n_ok, n_all = int(ledger.ok.sum()), len(ledger)
print(f'{n_ok} / {n_all} checks agree with values.json ({len(VALS)} macros in the file; '
      f'{len(set(VALS) - set(ledger.macro))} macros not exercised by this notebook)')
bad = ledger[~ledger.ok]
if len(bad):
    print('\nMISMATCHES:'); display(bad)
pd.set_option('display.max_rows', 600)
display(ledger[['macro', 'notebook', 'shipped', 'ok', 'desc']])
not_checked = sorted(set(VALS) - set(ledger.macro))
if not_checked:
    print('macros not exercised here (all are produced by scripts/build_manuscript_values.py):', not_checked)
assert n_ok == n_all, f'{n_all - n_ok} notebook values disagree with values.json'
print('\nAll notebook values agree with the single-source file. The manuscript reads that file; the figures read that file; this notebook reproduces it.')''')
