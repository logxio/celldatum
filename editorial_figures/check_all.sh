#!/bin/sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2 PYTHONDONTWRITEBYTECODE=1
# Build each figure independently (one failure does not stop the rest), then run the self-audit.
if [ -n "${CELLDATUM_FIGURE_INPUTS:-}" ]; then
  CELLDATUM_FIGURE_INPUTS="$(CDPATH= cd -- "$CELLDATUM_FIGURE_INPUTS" && pwd)"
  export CELLDATUM_FIGURE_INPUTS
fi
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
[ "$#" -eq 0 ] && set -- fig1 fig2 fig3 fig4 fig5 fig6 ext_fig1_basis
for f in "$@"; do echo "=== $f"; sh ./run.sh "$f" 2>&1 | tail -25; done
echo "=== audit"
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/celldatum_mplcache ${PYTHON:-python3} audit_figures.py 2>&1 | tail -150
