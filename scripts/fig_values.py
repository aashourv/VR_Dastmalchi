"""Shared loader so figure scripts read the SAME values the manuscript reads.

Figures previously computed or hard-coded their own annotation numbers, which is
how the load-map label drifted to 1.92 while the text said 1.93. Import VAL from
here and index it by macro name; a missing key raises rather than silently
falling back to a stale literal.
"""
import json, os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Values(dict):
    def __missing__(self, key):
        raise KeyError(
            f"{key!r} is not in values.json - run scripts/build_manuscript_values.py, "
            "or add an emit() for it. Figures must not hard-code numbers.")


def load():
    with open(os.path.join(_ROOT, 'values.json')) as fh:
        rec = json.load(fh)
    return _Values({v['name']: v for v in rec['values']})


VAL = load()


def s(name):
    """Formatted string exactly as the manuscript displays it."""
    return VAL[name]['formatted']


def f(name):
    """Raw float, for positioning or colour scaling."""
    return float(VAL[name]['raw'])


def vchk(name, computed, what=''):
    """Return the emitted display string, and ASSERT the figure's own computation agrees.

    This is the check that catches both failure modes at once:

      * stale annotation - the figure was generated before the value changed, so the
        computed number no longer matches what the manuscript reports;
      * mis-mapped annotation - the label was wired to the wrong macro, so the value
        it displays is not the quantity the panel actually computes.

    The second is the one that eye-checking misses, because a wrong macro still
    produces a plausible-looking number. Here the panel recomputes its own statistic
    and we require it to round to the same string the manuscript prints. If they
    disagree, figure generation fails rather than emitting a wrong number.
    """
    want = VAL[name]
    shown = want['formatted']
    fmt = want.get('fmt', '')
    try:
        got = float(computed)
    except (TypeError, ValueError):
        raise TypeError(f"vchk({name!r}): computed value {computed!r} is not numeric")

    if fmt == 'p-value':
        ok = abs(got - float(want['raw'])) <= max(1e-4, 0.02 * abs(float(want['raw'])))
    else:
        try:
            ok = fmt.format(got) == shown
        except (ValueError, KeyError, IndexError):
            ok = abs(got - float(want['raw'])) <= 5e-3 * max(1.0, abs(float(want['raw'])))

    if not ok:
        raise AssertionError(
            f"FIGURE/TEXT MISMATCH for {name}{' (' + what + ')' if what else ''}:\n"
            f"    the manuscript reports {shown}  (raw {want['raw']})\n"
            f"    this panel computes    {got!r}\n"
            f"  Either the panel is plotting a different quantity than the macro it was\n"
            f"  wired to, or the analysis changed and values.json needs regenerating.")
    return shown
