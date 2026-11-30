"""
Supplementary Figure S13 builder: the VR apparatus figure.

Three panels composed from in-headset screenshots of the experiment:
  a  Training room (full-width top panel, practice environment shown before
     the main task and not part of the experimental 8-room graph).
  b  Fire extinguisher stored inside the cabinet (Wing B placement rule).
  c  Fire extinguisher stored at the couch       (Wing A placement rule).

Every screenshot is shown at its EXACT native pixel aspect ratio: each
panel's axes rectangle is sized so width/height matches the source image,
so imshow introduces zero distortion. Yellow ring annotations + arrow
callouts identify the extinguisher in each placement panel; coloured
spines + "Wing A/B rule" labels couple each placement to its condition.

Inputs (must exist in <package_root>/figures/):
  apparatus_training.png
  apparatus_cabinet.png
  apparatus_couch.png

Outputs:
  <package_root>/figures/NHB_FigS13.pdf
  <package_root>/figures/NHB_FigS13.png
"""
import os
import matplotlib.pyplot as plt
from matplotlib.image import imread
from matplotlib.patches import Ellipse

# Resolve paths relative to this file so the script works from any cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_HERE)
FIG_DIR = os.path.join(_PACKAGE_ROOT, 'figures')

# Colour constants pulled from the notebook setup cells.
COL_S, COL_U = '#0072B2', '#D55E00'

OUT_PDF = os.path.join(FIG_DIR, 'NHB_FigS13.pdf')
OUT_PNG = os.path.join(FIG_DIR, 'NHB_FigS13.png')


def _save(fig, pdf_path, png_path):
    fig.savefig(pdf_path, bbox_inches='tight', dpi=300)
    fig.savefig(png_path, bbox_inches='tight', dpi=180)
    plt.close(fig)
    print(f'Wrote: {pdf_path}')
    print(f'Wrote: {png_path}')


def make_apparatus_figure():
    """Compose the three-panel apparatus figure and write NHB_FigS13.{pdf,png}.

    Returns a small dict for sanity-checking (native aspect ratios of the
    three input images).
    """
    train = imread(os.path.join(FIG_DIR, 'apparatus_training.png'))
    cab   = imread(os.path.join(FIG_DIR, 'apparatus_cabinet.png'))
    couch = imread(os.path.join(FIG_DIR, 'apparatus_couch.png'))
    RING = '#FFE800'

    R_a = train.shape[1] / train.shape[0]
    R_b = cab.shape[1]   / cab.shape[0]
    R_c = couch.shape[1] / couch.shape[0]

    W = 7.20
    m_side, m_top, m_bot = 0.18, 0.10, 0.12
    title_a, title_bc, gap_v, gap_h = 0.30, 0.28, 0.34, 0.20
    usable_w = W - 2 * m_side
    a_w = usable_w; a_h = a_w / R_a
    bc_h = (usable_w - gap_h) / (R_b + R_c)
    b_w, c_w = bc_h * R_b, bc_h * R_c
    H = m_top + title_a + a_h + gap_v + title_bc + bc_h + m_bot

    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    # Panel a -- training room (top, full width)
    a_bottom = m_bot + bc_h + title_bc + gap_v
    axA = fig.add_axes(rect(m_side, a_bottom, a_w, a_h))
    axA.imshow(train, aspect='auto')
    axA.set_xticks([]); axA.set_yticks([])
    for s in axA.spines.values():
        s.set_edgecolor('#BFBFBF'); s.set_linewidth(0.8)
    axA.text(0.0, 1.0 + title_a * 0.30 / a_h, 'a', transform=axA.transAxes,
             fontsize=12, fontweight='bold', va='bottom', ha='left', color='#1A1A1A')
    axA.text(0.052, 1.0 + title_a * 0.34 / a_h, 'Training room',
             transform=axA.transAxes, fontsize=9, va='bottom', ha='left', color='#1A1A1A')

    # Panel b -- cabinet placement (Wing B rule)
    axB = fig.add_axes(rect(m_side, m_bot, b_w, bc_h))
    axB.imshow(cab, aspect='auto')
    axB.set_xticks([]); axB.set_yticks([])
    for s in axB.spines.values():
        s.set_edgecolor(COL_U); s.set_linewidth(1.4)
    hb, wb = cab.shape[:2]
    ex_b = (0.560 * wb, 0.574 * hb)
    axB.add_patch(Ellipse(ex_b, 0.090 * wb, 0.160 * hb, fill=False,
                          edgecolor=RING, linewidth=1.8, zorder=5))
    axB.annotate('extinguisher\nin cabinet',
                 xy=(ex_b[0] - 0.050 * wb, ex_b[1] - 0.070 * hb),
                 xytext=(0.045 * wb, 0.215 * hb),
                 fontsize=6.5, color='white', fontweight='bold', ha='left', va='center',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor=COL_U, edgecolor='none', alpha=0.93),
                 arrowprops=dict(arrowstyle='-|>', color=RING, lw=1.4, shrinkA=2, shrinkB=3))
    axB.text(0.0, 1.0 + title_bc * 0.26 / bc_h, 'b', transform=axB.transAxes,
             fontsize=12, fontweight='bold', va='bottom', ha='left', color='#1A1A1A')
    axB.text(0.085, 1.0 + title_bc * 0.30 / bc_h, 'Cabinet placement',
             transform=axB.transAxes, fontsize=8.3, va='bottom', ha='left', color='#1A1A1A')
    axB.text(1.0, 1.0 + title_bc * 0.30 / bc_h, 'Wing B rule', transform=axB.transAxes,
             fontsize=7.1, va='bottom', ha='right', color=COL_U, fontweight='bold')

    # Panel c -- couch placement (Wing A rule)
    c_left = m_side + b_w + gap_h
    axC = fig.add_axes(rect(c_left, m_bot, c_w, bc_h))
    axC.imshow(couch, aspect='auto')
    axC.set_xticks([]); axC.set_yticks([])
    for s in axC.spines.values():
        s.set_edgecolor(COL_S); s.set_linewidth(1.4)
    hc, wc = couch.shape[:2]
    ex_c = (0.766 * wc, 0.672 * hc)
    axC.add_patch(Ellipse(ex_c, 0.105 * wc, 0.140 * hc, fill=False,
                          edgecolor=RING, linewidth=1.8, zorder=5))
    axC.annotate('extinguisher\nat couch',
                 xy=(ex_c[0] - 0.055 * wc, ex_c[1] - 0.060 * hc),
                 xytext=(0.385 * wc, 0.360 * hc),
                 fontsize=6.5, color='white', fontweight='bold', ha='left', va='center',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor=COL_S, edgecolor='none', alpha=0.93),
                 arrowprops=dict(arrowstyle='-|>', color=RING, lw=1.4, shrinkA=2, shrinkB=3))
    axC.text(0.0, 1.0 + title_bc * 0.26 / bc_h, 'c', transform=axC.transAxes,
             fontsize=12, fontweight='bold', va='bottom', ha='left', color='#1A1A1A')
    axC.text(0.075, 1.0 + title_bc * 0.30 / bc_h, 'Couch placement',
             transform=axC.transAxes, fontsize=8.3, va='bottom', ha='left', color='#1A1A1A')
    axC.text(1.0, 1.0 + title_bc * 0.30 / bc_h, 'Wing A rule', transform=axC.transAxes,
             fontsize=7.1, va='bottom', ha='right', color=COL_S, fontweight='bold')

    _save(fig, OUT_PDF, OUT_PNG)
    return {'apparatus_native_ratios': (round(R_a, 2), round(R_b, 2), round(R_c, 2))}


if __name__ == '__main__':
    r = make_apparatus_figure()
    print(f'native aspect ratios (training, cabinet, couch): {r["apparatus_native_ratios"]}')
