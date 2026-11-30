"""Regression test: numbers printed on figures must match values.json.

Every figure builder prints its annotations through scripts/fig_values.py (s() / vchk()),
so each printed number has a macro. This test re-reads the rendered PDFs and checks that
the macro's formatted string occurs in the figure text. Axis ticks are not listed (a tick
can coincide with an unrelated value). Extend PRINTED when a new annotation is wired through
fig_values.

Usage:  python3 scripts/verify_figure_values.py
"""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from pdf_text import pdf_text  # noqa: E402

BY = {v['name']: v['formatted'] for v in json.load(open(os.path.join(ROOT, 'values.json')))['values']}

PRINTED = {
    'NHB_Box1.pdf':  ['SurpWithinShort', 'SurpCrossShort', 'SurpBoundaryCost', 'BoxOnePhatAThree', 'BoxOnePhatCThree', 'BoxOnePhatRThree', 'BoxOnePhatRSeven'],
    'NHB_Fig1.pdf':  ['DklVR', 'DklNullMean', 'DklZ', 'SurpBoundaryCost'],
    'NHB_Fig2.pdf':  ['WelchChronoP', 'WingMWP', 'WingCohenD', 'ChronoTrialP', 'WingTrialUnstrucP'],
    'NHB_Fig3.pdf':  ['SurpWithinLo', 'SurpWithinHi', 'SurpCrossShort', 'IndCohenD', 'IndCrossDiff', 'IndFastSlowP', 'IndRStruc', 'IndRUnstruc'],
    'NHB_Fig4.pdf':  ['SwitchStrucPct', 'SwitchUnstrucPct', 'SwitchCohenD', 'SwitchPMain', 'SwitchCostWelchP'],
    'NHB_Fig5.pdf':  ['BdyStrucCross', 'BdyStrucWithin', 'BdyUnstrucCross', 'BdyUnstrucWithin', 'BdyStrucCost', 'BdyUnstrucCost',
                      'AsymptoteStruc', 'AsymptoteUnstruc', 'TauStruc', 'TauUnstruc', 'SurpTimeStrucRs', 'SurpTimeUnstrucRs', 'BdyNFires'],
    'NHB_Fig6.pdf':  ['MfptMean', 'SameWingRW'],
    'NHB_FigS1.pdf': ['RplanMedian', 'ExemplarDklC', 'ExemplarDklD', 'ExemplarDklE', 'ExemplarDklF'],
    'NHB_FigS2.pdf': ['RplanMedEtaLo', 'RplanMedEtaHi'],
    'NHB_FigS3.pdf': ['SurpBoundaryCost', 'TopoCubicTwoDiff', 'TopoCubicThreeDiff', 'TopoCubicFiveDiff', 'TopoKEightDkl', 'TopoCycleDkl'],
    'NHB_FigS4.pdf': ['ExpTauStruc', 'ExpTinfStruc', 'ExpTauUnstruc', 'ExpTinfUnstruc', 'ExpTinfMWP', 'ExpTauMWP', 'ExpNFittable'],
    'NHB_FigS5.pdf': ['WingPperm', 'SwitchPperm', 'WingBetaMain', 'SwitchBetaMain'],
    'NHB_FigS6.pdf': ['QuartDeltaQOne', 'QuartDeltaQTwo', 'QuartDeltaQThree', 'QuartDeltaQFour', 'QuartNSubs'],
    'NHB_FigS7.pdf': ['HabitStrucCross', 'HabitStrucWithin', 'HabitUnstrucCross', 'HabitUnstrucWithin', 'BridgeKP'],
    'NHB_FigS9.pdf': ['SurpEtaNSig', 'SurpEtaNGrid'],
    'NHB_FigS10.pdf': ['MotorNobjPct', 'MotorPathPct', 'MotorCamExclPct'],
    'NHB_FigS11.pdf': ['TortuosityP', 'CovarPathP', 'CovarStillP'],
    'NHB_FigS12.pdf': ['SimPureSRWingBeta', 'SimSRGainSwitchBeta', 'SimRealWingBeta', 'SimRealSwitchBeta'],
    'NHB_FigS14.pdf': ['WingNFires'],
    'NHB_FigS16.pdf': ['EtaBest', 'EtaDeltaAICatPrior', 'EtaAICRange', 'EtaNFittable', 'EtaNFlat', 'EtaNCIFullRange', 'EtaMaxNllRange'],
}


def _norm(x):
    # LaTeX-formatted strings -> the plain form a figure prints
    x = x.replace('{,}', ',').replace(r'\times 10^{', 'e').replace('}', '')
    return x


def main():
    fails = []
    for fname, names in PRINTED.items():
        path = os.path.join(ROOT, 'figures', fname)
        if not os.path.exists(path):
            fails.append(f'{fname}: file missing'); continue
        txt = pdf_text(path).replace('\u2212', '-').replace('\u2009', '').replace('\u202f', '')
        flat = re.sub(r'\s+', '', txt)
        for n in names:
            want = _norm(BY[n])
            if want not in flat and want.lstrip('+') not in flat:
                fails.append(f'{fname}: {n} should print as {want} but it is absent (stale figure or un-wired annotation)')
    if fails:
        print('FIGURE/VALUE MISMATCH:')
        for f in fails:
            print('  ' + f)
        return 1
    total = sum(len(v) for v in PRINTED.values())
    print(f'OK: {total} plotted annotations across {len(PRINTED)} figures match values.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
