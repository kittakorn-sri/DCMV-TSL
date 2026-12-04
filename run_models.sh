#!/usr/bin/env bash
# ------------------------------------------------------------------
# run_models.sh - train and compare models on TSL-ONE-S (same data, splits and training for all models)
#
#   cd TSL-ONE
#   chmod +x run_models.sh
#   MODEL=stgcn           nohup ./run_models.sh > run_stgcn.log 2>&1 &
#   MODEL=gcn_transformer nohup ./run_models.sh > run_hybrid.log 2>&1 &
#   MODEL=all             nohup ./run_models.sh > run_all.log 2>&1 &   # all models in sequence
#   MODEL="lstm gru"      nohup ./run_models.sh > run_rnn.log 2>&1 &   # several models (space-separated)
#
# Models: spoter lstm gru transformer stgcn pose_tgcn gcn_transformer gcn_transformer_s hwgat
#   hwgat needs the code from github.com/suvajit-patra/sl-hwgat in TSL-ONE/sl-hwgat (or set HWGAT_DIR)
#
# Data:     DATA=data/csv (default, official split) | data/splits/signer_f0 ... (see make_splits.py)
# Options:  VELOCITY=1 (add joint velocity)  EPOCHS=80 BS=16 LR=1e-4 WORKERS=4 SEED=379 TAG=name suffix
#
# Motion vectors (core idea):
#   MOTION_K=8                  represent a clip by 8 segment vectors per point
#   SEGMENT=motion|time         segments by motion (motion clock, default) or by time (time clock)
#   MOTION_FEAT=disp_pos|disp|disp_bone|disp_pos_bone   (dx,dy) + start position (default) | (dx,dy) only | (dx,dy) + bone vector | all
#   CLOCK_MIX=0.5               mixed (hold-aware) clock: 1 = pure motion (default), 0 = pure time
#   e.g.  MODEL=gcn_transformer MOTION_K=8 nohup ./run_models.sh > run_mv8.log 2>&1 &
#
# Normalization:  NORM=frame (SPOTER per frame, default) | clip (once per clip) | none (raw coordinates) | hwgat
#                 | bh (body-hand) | bh_norot | bh_global      SMOOTH=3 (bh* only)
# Speed augmentation: SPEED_AUG=1.5 (random whole-clip stretch 0.67-1.5x during training)
# Optimizer:      OPT=adam (default) | adamw    SCHED=none (default) | cosine
#   original HWGAT recipe: NORM=hwgat OPT=adamw SCHED=cosine LR=5e-4 MODEL=hwgat ./run_models.sh
# ------------------------------------------------------------------
set -euo pipefail
MODEL="${MODEL:-stgcn}"
EPOCHS="${EPOCHS:-80}"
BS="${BS:-16}"
LR="${LR:-1e-4}"
WORKERS="${WORKERS:-4}"
SEED="${SEED:-379}"
VELOCITY="${VELOCITY:-0}"
MOTION_K="${MOTION_K:-0}"
SEGMENT="${SEGMENT:-motion}"
MOTION_FEAT="${MOTION_FEAT:-disp_pos}"
NORM="${NORM:-frame}"
SMOOTH="${SMOOTH:-0}"               # (NORM=bh* only) temporal smoothing over N frames
SPEED_AUG="${SPEED_AUG:-0}"         # training speed augmentation, e.g. 1.5 = random 0.67-1.5x
CLOCK_MIX="${CLOCK_MIX:-1}"
OPT="${OPT:-adam}"
SCHED="${SCHED:-none}"
TAG="${TAG:-}"
PY="${PY:-python}"
DATA="${DATA:-data/csv}"          # CSV folder, e.g. data/splits/signer_f0 (signer-independent split)
HWGAT_DIR="${HWGAT_DIR:-$(cd "$(dirname "$0")" && pwd)/sl-hwgat/hwgat}"

cd "$(dirname "$0")"
[ -f spoter/train.py ] || git clone --depth 1 https://github.com/maty-bohacek/spoter.git
(cd spoter && "$PY" ../patch_spoter.py > /dev/null)
if [ ! -s data/csv/tsl_train.csv ]; then
    "$PY" prepare_tsl_spoter.py --json data/tsl_one_s_dataset.json \
        --labels data/tsl_one_s_id_to_label.json --npy_dir data/TSL-ONE-Pose --out_dir data/csv
fi

if [ "$MODEL" = "all" ]; then MODELS="spoter lstm gru transformer stgcn pose_tgcn gcn_transformer hwgat"; else MODELS="$MODEL"; fi
VEL_FLAG=""; VEL_TAG=""
if [ "$VELOCITY" = "1" ]; then VEL_FLAG="--velocity"; VEL_TAG="_vel"; fi
if [ "$MOTION_K" != "0" ]; then
    VEL_FLAG="--motion_k $MOTION_K --segment $SEGMENT --motion_feat $MOTION_FEAT --clock_mix $CLOCK_MIX"
    MIX_TAG=""; if [ "$SEGMENT" = "motion" ] && [ "$CLOCK_MIX" != "1" ]; then MIX_TAG="a${CLOCK_MIX}"; fi
    VEL_TAG="_mv${MOTION_K}${SEGMENT:0:1}${MIX_TAG}_${MOTION_FEAT}"     # e.g. _mv8m_disp_pos, _mv12ma0.5_disp_pos
fi

cd spoter
for M in $MODELS; do
    FLAG="$VEL_FLAG"; NAME="tsl_${M}${VEL_TAG}_s${SEED}${TAG}"
    if [ "$M" = "spoter" ]; then                                   # SPOTER accepts only 2 values per point
        if [ "$MOTION_K" != "0" ]; then FLAG="--motion_k $MOTION_K --segment $SEGMENT --motion_feat disp --clock_mix $CLOCK_MIX"
            NAME="tsl_spoter_mv${MOTION_K}${SEGMENT:0:1}${MIX_TAG}_disp_s${SEED}${TAG}"
        else FLAG=""; NAME="tsl_spoter_s${SEED}${TAG}"; fi
    fi
    if [ "$NORM" != "frame" ]; then NAME="${NAME/_s${SEED}/_n${NORM}_s${SEED}}"; fi   # e.g. ..._nclip_s379
    if [ "$SMOOTH" != "0" ]; then NAME="${NAME/_s${SEED}/_sm${SMOOTH}_s${SEED}}"; fi  # e.g. ..._nbh_sm3_s1
    if [ "$SPEED_AUG" != "0" ]; then NAME="${NAME/_s${SEED}/_sa${SPEED_AUG}_s${SEED}}"; fi  # e.g. ..._nhwgat_sa1.5_s1
    if [ "$OPT" != "adam" ] || [ "$SCHED" != "none" ]; then NAME="${NAME/_s${SEED}/_${OPT}${SCHED}_s${SEED}}"; fi
    if [ -f "out-checkpoints/$NAME/summary.json" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "=== skip $M -> $NAME (results exist; set FORCE=1 to rerun) ==="; continue
    fi
    echo "=== start $M $(date '+%F %T') -> $NAME ==="
    "$PY" -u ../train_models.py --model "$M" --experiment_name "$NAME" $FLAG --hwgat_dir "$HWGAT_DIR" --norm "$NORM" --smooth "$SMOOTH" --speed_aug "$SPEED_AUG" --optimizer "$OPT" --scheduler "$SCHED" \
        --train "../$DATA/tsl_train.csv" --val "../$DATA/tsl_val.csv" --test "../$DATA/tsl_test.csv" \
        --epochs "$EPOCHS" --batch_size "$BS" --lr "$LR" --workers "$WORKERS" --seed "$SEED"
    echo "=== done $M $(date '+%F %T') ==="
done

echo
echo "=== Summary of all experiments ==="
"$PY" - <<'EOF'
import glob, json
rows = []
for f in sorted(glob.glob("out-checkpoints/*/summary.json")):
    s = json.load(open(f, encoding="utf-8")).get("summary", {})
    if "test_acc" in s and "best_epoch" in s:      # skip result files without best_epoch (e.g. classical classifiers)
        rows.append(s)
print(f"{'experiment':38s} {'params':>10s} {'epoch':>5s} {'val':>7s} {'test':>7s} {'F1':>7s} {'min':>6s}")
for s in rows:
    print(f"{s['experiment']:38s} {s.get('parameters', 0):>10,} {s['best_epoch']:>5d} "
          f"{s.get('best_val_acc', 0):7.4f} {s['test_acc']:7.4f} {s.get('test_macro_f1', 0):7.4f} {s.get('minutes', 0):6.1f}")
EOF
