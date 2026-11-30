#!/usr/bin/env bash
# Headless pipeline run (the notebook additionally walks through every analysis in visible code).
#   bash run_colab.sh            # from the repository root
# Regenerates values.tex/values.json, rebuilds every figure, and runs the coherence gate.
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -q -r requirements.txt
python scripts/build_manuscript_values.py
python make_all_figures.py
python scripts/preflight.py
echo "Reproduction complete. Optional: python scripts/build_perm_nulls.py (10-20 min); python scripts/rplan_pipeline.py (10-30 min, needs RPLAN_MAT)."
