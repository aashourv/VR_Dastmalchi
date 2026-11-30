#!/usr/bin/env python3
"""
preflight.py -- the coherence gate.  ONE command that must pass before the package is
"done".  It does not fix anything; it refuses to let incoherence pass silently.

    python scripts/preflight.py            # full gate (~1 s; C2 re-reads every figure PDF)
    python scripts/preflight.py --quiet    # only the summary lines

Checks
  C1 values        every macro in values.json <-> values.tex, 1:1
  C2 figure-values every number printed in a figure that has a macro matches values.json
                   (scripts/verify_figure_values.py)
  C3 fig<->caption each figure PDF (main AND supplementary) contains a signature phrase
                   that identifies the figure its caption describes
  C4 generators    every manuscript figure has exactly one build entry in make_all_figures.py
                   and no two entries declare the same output
  C5 freshness     figures were built from the current values (sha256 of the 'values' array of
                   values.json, recorded by make_all_figures.py in figures/.build_manifest.json)
  C6 macros        every \\val<Name> used in the .tex files is defined, and the documents hold no
                   stale hard-coded result tokens that have a macro (see HARD_CODED_FORBIDDEN)
  C7 tex refs      every figure file referenced by the tex exists and every NHB_* figure file is referenced
Exit 0 = coherent; exit 1 = something is out of sync (with a specific reason).
"""
import json, os, re, subprocess, sys, glob, hashlib, importlib.util

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from pdf_text import pdf_text  # noqa: E402

def P(*a): return os.path.join(ROOT, *a)
# The LaTeX sources live in the manuscript package, not in the code repository. Checks that read them
# (C3 slot mapping, C6, C7) are skipped when they are absent; the figure-content checks still run.
HAS_TEX = all(os.path.exists(os.path.join(ROOT, f)) for f in ('manuscript.tex', 'supplement.tex'))
FAILS, WARNS = [], []
def fail(c, m): FAILS.append(f'[{c}] {m}')
def warn(c, m): WARNS.append(f'[{c}] {m}')

MAIN = [f'NHB_Fig{i}' for i in range(1, 7)] + ['NHB_Box1']
SUPP = [f'NHB_FigS{i}' for i in range(1, 17)]
REQ = MAIN + SUPP

# ── C1 ────────────────────────────────────────────────────────────────────────
def c1_value_coverage():
    vj = {v['name'] for v in json.load(open(P('values.json')))['values']}
    vt = set(re.findall(r'\\newcommand\{\\val(\w+)\}', open(P('values.tex')).read()))
    if vj - vt: fail('values', f'{len(vj-vt)} macros in values.json missing from values.tex: {sorted(vj-vt)[:5]}')
    if vt - vj: fail('values', f'{len(vt-vj)} macros in values.tex not backed by values.json: {sorted(vt-vj)[:5]}')

# ── C2 ────────────────────────────────────────────────────────────────────────
def c2_plotted_annotations():
    r = subprocess.run([sys.executable, P('scripts', 'verify_figure_values.py')], capture_output=True, text=True)
    if r.returncode != 0:
        fail('figure-values', 'verify_figure_values.py FAILED:\n    ' + (r.stdout + r.stderr).strip().replace('\n', '\n    '))

# ── C3 ────────────────────────────────────────────────────────────────────────
# A phrase that must occur in the rendered PDF of each figure. Chosen to be unique to the
# figure the caption describes (so a wrong file in a slot is caught), case-insensitive.
SIGNATURE = {
    'NHB_Fig1': 'Graph topology', 'NHB_Fig2': 'Within-wing axis', 'NHB_Fig3': 'cognitive load map',
    'NHB_Fig4': 'stay', 'NHB_Fig5': 'boundary-room', 'NHB_Fig6': 'first-passage', 'NHB_Box1': 'Memory-blurred',
    'NHB_FigS1': 'RPLAN', 'NHB_FigS2': 'swept over', 'NHB_FigS3': 'surprisal differential',
    'NHB_FigS4': 'exp fit', 'NHB_FigS5': 'permutation', 'NHB_FigS6': 'quartile',
    'NHB_FigS7': 'Furniture interactions', 'NHB_FigS8': 'U10', 'NHB_FigS9': 'memory parameter',
    'NHB_FigS10': 'Motor', 'NHB_FigS11': 'Tortuosity', 'NHB_FigS12': 'Pure SR',
    'NHB_FigS13': 'training', 'NHB_FigS14': 'Residual', 'NHB_FigS15': 'Per-room', 'NHB_FigS16': 'AIC',
}
def _slots(texfile):
    tex = open(P(texfile)).read()
    slots = {}
    for blk in re.split(r'\\begin\{figure', tex)[1:]:
        m = re.search(r'\\includegraphics[^{]*\{[^}]*?(NHB_[A-Za-z0-9]+)', blk)
        if m: slots[m.group(1)] = blk
    m = re.search(r'\\includegraphics[^{]*\{[^}]*?(NHB_Box1)', tex)
    if m: slots['NHB_Box1'] = ''
    return slots
def c3_figure_caption_coherence():
    slots = {**_slots('manuscript.tex'), **_slots('supplement.tex')} if HAS_TEX else dict.fromkeys(SIGNATURE, '')
    for fig, sig in SIGNATURE.items():
        if fig not in slots: fail('fig<->caption', f'{fig} not referenced by any figure environment'); continue
        pdf = P('figures', fig + '.pdf')
        if not os.path.exists(pdf): fail('fig<->caption', f'{fig}.pdf missing'); continue
        txt = pdf_text(pdf).lower()
        if sig.lower() not in txt:
            fail('fig<->caption', f'{fig}: rendered PDF lacks the signature phrase "{sig}" -> wrong or stale figure in slot')
    # duplicate-content check: two different slots must not hold identical PDFs
    h = {}
    for fig in REQ:
        p = P('figures', fig + '.pdf')
        if os.path.exists(p):
            h.setdefault(hashlib.md5(open(p, 'rb').read()).hexdigest(), []).append(fig)
    for k, v in h.items():
        if len(v) > 1: fail('fig<->caption', f'identical PDF bytes in slots {v}')

# ── C4 ────────────────────────────────────────────────────────────────────────
def _registry():
    spec = importlib.util.spec_from_file_location('maf', P('make_all_figures.py'))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.FIGURES
def c4_generator_bijection():
    try:
        reg = _registry()
    except Exception as e:
        fail('generator', f'cannot import make_all_figures.py registry: {e}'); return
    writers = {}
    for entry in reg:
        key, outputs, cmd = entry[0], entry[1], entry[2]
        for o in outputs: writers.setdefault(o, []).append((key, ' '.join(cmd[1:])))
    for fig in REQ:
        w = writers.get(fig, [])
        cmds = {c for _, c in w}
        if not w: fail('generator', f'{fig} has no build entry in make_all_figures.py')
        elif len(cmds) > 1: fail('generator', f'{fig} declared by several different commands: {sorted(cmds)}')
    for o, w in writers.items():
        if o not in REQ: warn('generator', f'registry builds {o}, which is not a manuscript figure')

# ── C5 ────────────────────────────────────────────────────────────────────────
def values_hash():
    rec = json.load(open(P('values.json')))
    return hashlib.sha256(json.dumps(rec['values'], sort_keys=True).encode()).hexdigest()
def c5_freshness():
    mpath = P('figures', '.build_manifest.json')
    if not os.path.exists(mpath):
        warn('freshness', 'no figures/.build_manifest.json -- cannot prove figures match current values'); return
    recorded = json.load(open(mpath)).get('values_json_sha256')
    if recorded != values_hash():
        fail('freshness', 'values changed since figures were built (hash of values array differs) -- rerun make_all_figures.py')

# ── C6 ────────────────────────────────────────────────────────────────────────
# Result tokens that must never appear as literals in the documents (they have macros).
HARD_CODED_FORBIDDEN = [r'\b0\.618\b', r'\b0\.704\b', r'-0\.024\b', r'\+0\.196\b', r'\+0\.273\b', r'\+0\.322\b',
                        r'\b2\.65\s*~?\\?,?s\b', r'\b80,741\b', r'\b80\{,\}741\b']
def c6_macros_and_literals():
    if not HAS_TEX: return
    defs = set(re.findall(r'\\newcommand\{\\(val\w+)\}', open(P('values.tex')).read()))
    for f in ['manuscript.tex', 'supplement.tex', 'cover_letter.tex']:
        t = open(P(f)).read()
        used = set(re.findall(r'\\(val[A-Za-z]+)', t)) - {'valfmt'}
        und = used - defs
        if und: fail('macros', f'{f}: undefined macros {sorted(und)[:6]}')
        body = t.split(r'\begin{document}')[-1]
        body = re.sub(r'%.*', '', body)
        body = re.sub(r'\\(cite|ref|label|includegraphics|href|input)\{[^}]*\}', '', body)
        for pat in HARD_CODED_FORBIDDEN:
            if re.search(pat, body): fail('macros', f'{f}: hard-coded result literal matches /{pat}/ -- use the macro')

# ── C7 ────────────────────────────────────────────────────────────────────────
def c7_tex_refs():
    if not HAS_TEX: return
    tex = open(P('manuscript.tex')).read() + open(P('supplement.tex')).read()
    refd = set(re.findall(r'\\includegraphics[^{]*\{figures/(NHB_[A-Za-z0-9]+)\.pdf\}', tex))
    for fig in refd:
        if not os.path.exists(P('figures', fig + '.pdf')): fail('tex-refs', f'{fig}.pdf referenced but missing')
    for pdf in glob.glob(P('figures', 'NHB_*.pdf')):
        name = os.path.basename(pdf)[:-4]
        if name not in refd: warn('tex-refs', f'figures/{name}.pdf is not referenced by the tex (orphan)')
    if set(REQ) - refd: fail('tex-refs', f'figures expected but not referenced: {sorted(set(REQ)-refd)}')

CHECKS = [c1_value_coverage, c2_plotted_annotations, c3_figure_caption_coherence, c4_generator_bijection,
          c5_freshness, c6_macros_and_literals, c7_tex_refs]
def main():
    quiet = '--quiet' in sys.argv
    for c in CHECKS:
        try: c()
        except Exception as e: fail(c.__name__, f'check crashed: {type(e).__name__}: {e}')
    print('=' * 70); print('PREFLIGHT COHERENCE GATE' + ('' if HAS_TEX else '  (code repository: LaTeX checks C6/C7 skipped)')); print('=' * 70)
    if not quiet:
        for w in WARNS: print('  WARN  ' + w)
    for f in FAILS: print('  FAIL  ' + f)
    print('-' * 70)
    print(f'  {len(CHECKS)} checks | {len(FAILS)} failures | {len(WARNS)} warnings')
    print('  RESULT:', 'PASS (package is coherent)' if not FAILS else 'FAIL (fix the above before shipping)')
    return 1 if FAILS else 0
if __name__ == '__main__': sys.exit(main())
