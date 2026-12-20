#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/src:${LENTO_ROOT:-/opt/lento}/src/RLinf"
export TMPDIR="$PWD/tests/tmp" XDG_CACHE_HOME="$PWD/tests/tmp/cache" MPLCONFIGDIR="$PWD/tests/tmp/mpl" OMP_NUM_THREADS=1
mkdir -p "$TMPDIR"
exec "${LENTO_ROBOT_PYTHON:-python}" -B "$@"
