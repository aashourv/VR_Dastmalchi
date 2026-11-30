"""Shared figure style for every builder in scripts/ (single source for colours).

Conventions used throughout the manuscript:
  COL_S / COL_U     Structured (blue) / Unstructured (vermilion); Okabe-Ito, colour-blind safe
  COL_BRIDGE        cross-wing bridge edges (gold) in graph drawings
  COL_WITHIN        within-wing edges (grey) in graph drawings
  SURP_CMAP         ONE sequential colormap for per-edge surprisal everywhere (Box 1, Fig 1d, Fig 3c, Fig 5d)
  COL_NEUTRAL       text / axes
Import with:  from nhb_style import COL_S, COL_U, COL_BRIDGE, COL_WITHIN, SURP_CMAP, apply_rc
"""
import matplotlib as mpl

COL_S = '#0072B2'
COL_U = '#D55E00'
COL_S_LIGHT = '#9ECAE1'
COL_U_LIGHT = '#F6C8A8'
COL_BRIDGE = '#E69F00'
COL_WITHIN = '#A0A0A0'
COL_NEUTRAL = '#333333'
COL_LOCKIN = '#E69F00'
SURP_CMAP = 'YlOrRd'
COND_COLORS = {'Structured': COL_S, 'Unstructured': COL_U}

RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Liberation Sans', 'Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.0,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'text.color': COL_NEUTRAL, 'axes.labelcolor': COL_NEUTRAL,
    'xtick.color': COL_NEUTRAL, 'ytick.color': COL_NEUTRAL,
}


def apply_rc():
    mpl.rcParams.update(RC)
