#!/usr/bin/env bash
# run_official.sh - final system on the official split: four (dx,dy)+bone vector streams x seeds 1-5
#   (raw keypoints with HWGAT normalization, seeds 1-5, are trained separately with run_models.sh)
#   cd ~/work/TSL-ONE
#   nohup bash run_official.sh > official.log 2>&1 &
#   python eval_ensemble.py --protocol official            # fuse the streams
# Runs 4 queues in parallel (one stream each, seeds 1-5); finished jobs are skipped
cd "$(dirname "$0")"
lane() {   # $1 = MODEL, $2 = SEGMENT
    for S in 1 2 3 4 5; do
        MODEL="$1" MOTION_K=12 SEGMENT="$2" MOTION_FEAT=disp_bone NORM=hwgat SEED=$S bash run_models.sh \
            > "logs/official_${1}_${2}_s${S}.log" 2>&1
        echo "[$(date '+%H:%M:%S')] done $1 $2 seed $S -> $(grep -o 'TEST ACC [0-9.]*' "logs/official_${1}_${2}_s${S}.log" | head -1)"
    done
}
mkdir -p logs
echo "=== start $(date '+%F %T') ==="
lane gcn_transformer time &
lane gcn_transformer_s time &
lane gcn_transformer motion &
lane gcn_transformer_s motion &
wait
echo "=== done $(date '+%F %T') ==="
