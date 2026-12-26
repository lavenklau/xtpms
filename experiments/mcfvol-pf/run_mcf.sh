#!/bin/bash
# Run one MCF+volume case with the standard settings used for the cross / I-WP series.
#   ./run_mcf.sh SEED.obj OUTDIR [extra mcfvol args...]
# Builds nothing: expects $XTPMS (default ../../build/xtpms) to exist.
set -e
SEED=$1; OUT=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
XTPMS=${XTPMS:-$HERE/../../build/xtpms}
mkdir -p "$OUT"
"$XTPMS" mcfvol -i "$SEED" -o "$OUT" --half-period 1,1,1 \
    --max-iter 1500 --max-step 0.25 --mcf-weight 1 --volume-relax 0 --save-interval 500 \
    "$@" > "$OUT/run.log" 2>&1
