#!/usr/bin/env bash
# ------------------------------------------------------------------
# run_dcmv.sh — train the three DCMV streams on one split.
#
#   bash run_dcmv.sh <split> [seed]
#
#   <split>  official | signer_f0 ... signer_f4 | region_f0 ... region_f4
#   [seed]   random seed (default 1)
#
# Examples
#   bash run_dcmv.sh signer_f0          # signer-independent fold 0, seed 1
#   bash run_dcmv.sh official 3         # official split, seed 3
#
# Streams (same settings as in the paper)
#   1) time-clock vectors    small GCN-Transformer, K=12, (dx,dy,bx,by)
#   2) motion-clock vectors  small GCN-Transformer, K=12, (dx,dy,bx,by)
#   3) raw keypoints         GCN-Transformer, HWGAT normalization
#
# After training all folds of a protocol, fuse the streams and run the
# speed tests with:  python eval_ensemble.py --protocol signer|region|official
# Jobs whose results already exist are skipped by run_models.sh.
# ------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")"

SPLIT="${1:?usage: bash run_dcmv.sh <official|signer_fK|region_fK> [seed]}"
SEED="${2:-1}"

if [ "$SPLIT" = "official" ]; then
    DATA="data/csv"; TAG=""
else
    DATA="data/splits/$SPLIT"; TAG="_$SPLIT"
fi
[ -d "$DATA" ] || { echo "not found: $DATA"; exit 1; }

mkdir -p logs
run() {   # $1 = label, remaining = environment for run_models.sh
    local label="$1"; shift
    echo "[$(date '+%H:%M:%S')] $label ($SPLIT, seed $SEED)"
    env "$@" SEED="$SEED" DATA="$DATA" TAG="$TAG" bash run_models.sh \
        > "logs/dcmv_${label}_${SPLIT}_s${SEED}.log" 2>&1
    grep -o 'TEST ACC [0-9.]*' "logs/dcmv_${label}_${SPLIT}_s${SEED}.log" | tail -1 || true
}

run time   MODEL=gcn_transformer_s MOTION_K=12 SEGMENT=time   MOTION_FEAT=disp_bone NORM=hwgat
run motion MODEL=gcn_transformer_s MOTION_K=12 SEGMENT=motion MOTION_FEAT=disp_bone NORM=hwgat
run raw    MODEL=gcn_transformer   NORM=hwgat

echo "done. results: spoter/out-checkpoints/*_s${SEED}${TAG}/summary.json"
