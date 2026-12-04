#!/usr/bin/env bash
# run_official.sh — ยืนยันระบบสุดท้ายบน split ทางการ: สายเวกเตอร์ (dx,dy)+กระดูก 4 แบบ x seed 1-5
#   (พิกัดดิบ norm แบบ HWGAT seed 1-5 มีผลแล้วจากรอบก่อน)
#   cd ~/work/TSL-ONE
#   nohup bash run_official.sh > official.log 2>&1 &
#   python eval_ensemble.py --protocol official            # รวมผลหลายสาย
# รัน 4 คิวพร้อมกัน (คิวละ 1 แบบ เรียง seed 1-5) งานที่มีผลแล้วจะข้าม
cd "$(dirname "$0")"
lane() {   # $1 = MODEL, $2 = SEGMENT
    for S in 1 2 3 4 5; do
        MODEL="$1" MOTION_K=12 SEGMENT="$2" MOTION_FEAT=disp_bone NORM=hwgat SEED=$S bash run_models.sh \
            > "logs/official_${1}_${2}_s${S}.log" 2>&1
        echo "[$(date '+%H:%M:%S')] จบ $1 $2 seed $S -> $(grep -o 'TEST ACC [0-9.]*' "logs/official_${1}_${2}_s${S}.log" | head -1)"
    done
}
mkdir -p logs
echo "=== เริ่ม $(date '+%F %T') ==="
lane gcn_transformer time &
lane gcn_transformer_s time &
lane gcn_transformer motion &
lane gcn_transformer_s motion &
wait
echo "=== จบ $(date '+%F %T') ==="
