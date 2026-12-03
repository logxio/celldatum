#!/bin/sh
# Rebuild the release editorial figures. Inputs are read in place; nothing outside this directory is written.
set -eu
if [ -n "${CELLDATUM_FIGURE_INPUTS:-}" ]; then
  CELLDATUM_FIGURE_INPUTS="$(CDPATH= cd -- "$CELLDATUM_FIGURE_INPUTS" && pwd)"
  export CELLDATUM_FIGURE_INPUTS
fi
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/celldatum_mplcache}"
export PYTHONPATH="${PYTHONPATH:-../src:../celldatum/src}"
PYTHON=${PYTHON:-python3}
if [ "$#" -eq 0 ]; then set -- fig1 fig2 fig3 fig4 fig5 fig6 ext_fig1_basis; fi
for fig in "$@"; do
  case "$fig" in fig1|fig2|fig3|fig4|fig5|fig6|ext_fig1_basis) ;; *) echo "Unknown figure: $fig" >&2; exit 2 ;; esac
  "$PYTHON" "build_${fig}.py"
done
