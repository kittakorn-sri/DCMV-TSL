"""
run_splits.py — ทดสอบแบบแยก signer (signer 5-fold) และแยกภูมิภาค (leave-one-region-out)

    cd ~/work/TSL-ONE
    python make_splits.py                                   # ครั้งแรกครั้งเดียว
    python run_splits.py --dry_run                          # ดูรายการงาน
    nohup python run_splits.py --parallel 4 > splits.log 2>&1 &
    disown -a
    python run_splits.py --summary                          # สรุปผล + paired t-test ข้าม fold (เมื่อไรก็ได้)

ขั้นการทดลองอื่น (--stage):
    nohup python run_splits.py --stage norm --parallel 4 > splits_norm.log 2>&1 &   # เลือกการ normalize
    python run_splits.py --stage norm --summary            # ดู VAL เพื่อเลือก แล้วค่อยดู TEST
    nohup python run_splits.py --stage k --parallel 4 > splits_k.log 2>&1 &           # เลือกจำนวนช่วง K
    nohup python run_splits.py --stage feat --parallel 4 > splits_feat.log 2>&1 &     # feature ต่อช่วง
    nohup python run_splits.py --stage model --parallel 4 > splits_model.log 2>&1 &   # โมเดลที่รับเวกเตอร์
    nohup bash run_classic_splits.sh > splits_classic.log 2>&1 &                      # โมเดลบน CPU (ดูผล: --stage classic)
    nohup python run_splits.py --stage seeds --parallel 4 > splits_seeds.log 2>&1 &   # คู่ควบคุม ensemble
    nohup python run_splits.py --stage speed --parallel 4 > splits_speed.log 2>&1 &   # โมเดลเพิ่มสำหรับ eval_speed.py

ทุก fold ใช้ split ชุดเดียวกันทุกวิธี จึงจับคู่เทียบกันได้ (paired ข้าม fold)
งานที่มีผลแล้วถูกข้ามเอง ถ้าคิวหยุดกลางคัน สั่งคำสั่งเดิมอีกครั้งก็รันต่อได้
log ของแต่ละงานอยู่ใน logs/split_<ชื่องาน>.log
"""
import argparse
import glob
import json
import math
import os
import re
import statistics as st
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
PROTOCOLS = {"signer": [0, 1, 2, 3, 4], "region": [0, 1, 2, 3, 4]}

G = dict(MODEL="gcn_transformer")
T12 = dict(G, MOTION_K=12, SEGMENT="time")
_T = "tsl_gcn_transformer_mv12t_disp_pos"
# แต่ละขั้น: (ชื่อย่อ, ตัวแปรสำหรับ run_models.sh, ชื่อ config ที่ได้ ไม่รวม _s<seed>, คำอธิบาย)
STAGES = {
    # ขั้นหลัก: วิธีของเรา vs คู่เทียบ (signer + region)
    "main": [
        ("mix", dict(G, MOTION_K=12, CLOCK_MIX=0.5, NORM="hwgat"), "tsl_gcn_transformer_mv12ma0.5_disp_pos_nhwgat",
         "เวกเตอร์ K12 นาฬิกาผสม"),
        ("raw", dict(G, NORM="hwgat"), "tsl_gcn_transformer_nhwgat", "ข้อมูลดิบ"),
        ("time", dict(T12, NORM="hwgat"), _T + "_nhwgat", "เวกเตอร์ K12 ตามเวลา"),
        ("spoter", dict(MODEL="spoter"), "tsl_spoter", "SPOTER"),
    ],
    # ขั้นที่ 1: เลือกการ normalize ของวิธีของเรา (K12 ตามเวลา, signer 5-fold, เลือกจาก val)
    "norm": [
        ("hwgat", dict(T12, NORM="hwgat"), _T + "_nhwgat", "HWGAT (เดิม)"),
        ("bh", dict(T12, NORM="bh"), _T + "_nbh", "ลำตัว–มือ"),
        ("bh_norot", dict(T12, NORM="bh_norot"), _T + "_nbh_norot", "ลำตัว–มือ ไม่หมุน"),
        ("bh_global", dict(T12, NORM="bh_global"), _T + "_nbh_global", "ลำตัว–มือ ไม่แยกรูปมือ"),
        ("bh_sm3", dict(T12, NORM="bh", SMOOTH=3), _T + "_nbh_sm3", "ลำตัว–มือ + smooth 3"),
    ],
    # ขั้นที่ 2: จำนวนช่วง K (ตามเวลา, norm แบบ HWGAT, signer 5-fold, เลือกจาก val)
    "k": [(f"K{k}", dict(G, MOTION_K=k, SEGMENT="time", NORM="hwgat"),
           f"tsl_gcn_transformer_mv{k}t_disp_pos_nhwgat", f"K = {k} ({k * 54 * 4:,} ค่า)") for k in (6, 8, 12, 16, 24)],
    # ขั้นที่ 3: feature ต่อช่วง (K12 ตามเวลา, norm แบบ HWGAT)
    "feat": [(f, dict(T12, NORM="hwgat", MOTION_FEAT=f), f"tsl_gcn_transformer_mv12t_{f}_nhwgat", d)
             for f, d in (("disp_pos", "(dx,dy)+ตำแหน่ง [ปัจจุบัน]"), ("disp", "(dx,dy) อย่างเดียว"),
                          ("disp_bone", "(dx,dy)+กระดูก"), ("disp_pos_bone", "(dx,dy)+ตำแหน่ง+กระดูก"))],
    # ขั้นที่ 4a: โมเดล deep learning ที่รับเวกเตอร์ (K12 ตามเวลา, disp_pos, norm แบบ HWGAT)
    "model": [(m, dict(MODEL=m, MOTION_K=12, SEGMENT="time", NORM="hwgat"), f"tsl_{m}_mv12t_disp_pos_nhwgat", d)
              for m, d in (("gcn_transformer", "GCN–Transformer [ปัจจุบัน]"), ("gcn_transformer_s", "GCN–Transformer เล็ก"),
                           ("stgcn", "ST-GCN"), ("transformer", "Transformer encoder"), ("mlp", "MLP"))],
    # ขั้นที่ 4b: โมเดลบน CPU (รันด้วย run_classic_splits.sh; ขั้นนี้ใช้ดูผลเท่านั้น)
    "classic": [(f"{m}_{fs}", None, f"tsl_classic_{m}_{ft}_nhwgat", f"{d} บน{fd}")
                for fs, ft, fd in (("vec", "mv12t_disp_pos", "เวกเตอร์"), ("frm", "frames12", "พิกัด 12 เฟรม"))
                for m, d in (("rf", "Random Forest"), ("et", "Extra Trees"), ("lgbm", "LightGBM"), ("svm", "SVM"),
                             ("knn", "kNN"))],
    # ขั้นสุดท้าย: เวกเตอร์ (dx,dy)+กระดูก กับ GCN–Transformer เต็ม/เล็ก ทั้งสองนาฬิกา (ใช้ใน eval_ensemble.py)
    "final": [
        ("timeB", dict(T12, NORM="hwgat", MOTION_FEAT="disp_bone"), "tsl_gcn_transformer_mv12t_disp_bone_nhwgat",
         "ตามเวลา กระดูก (เต็ม)"),
        ("timeBs", dict(T12, MODEL="gcn_transformer_s", NORM="hwgat", MOTION_FEAT="disp_bone"),
         "tsl_gcn_transformer_s_mv12t_disp_bone_nhwgat", "ตามเวลา กระดูก (เล็ก)"),
        ("motionB", dict(G, MOTION_K=12, NORM="hwgat", MOTION_FEAT="disp_bone"),
         "tsl_gcn_transformer_mv12m_disp_bone_nhwgat", "การเคลื่อนไหว กระดูก (เต็ม)"),
        ("motionBs", dict(MODEL="gcn_transformer_s", MOTION_K=12, NORM="hwgat", MOTION_FEAT="disp_bone"),
         "tsl_gcn_transformer_s_mv12m_disp_bone_nhwgat", "การเคลื่อนไหว กระดูก (เล็ก)"),
    ],
    # baseline บน split แยกผู้แสดง/ภูมิภาค (พิกัดดิบ, norm แบบ SPOTER เหมือนตาราง split ทางการ)
    "baselines": [(m, dict(MODEL=m), f"tsl_{m}", d) for m, d in
                  (("lstm", "LSTM"), ("gru", "GRU"), ("pose_tgcn", "Pose-TGCN"), ("transformer", "Transformer"),
                   ("stgcn", "ST-GCN"), ("gcn_transformer", "GCN–Transformer (norm SPOTER)"))]
                 + [("spoter", dict(MODEL="spoter"), "tsl_spoter", "SPOTER")],
    # คู่ควบคุมของ ensemble: พิกัดดิบ seed 2, 3 (ใช้คู่กับ seed 1 ใน eval_ensemble.py) -- ค่าเริ่มต้น --seeds 2,3
    "seeds": [("raw", dict(G, NORM="hwgat"), "tsl_gcn_transformer_nhwgat", "พิกัดดิบ")],
    # โมเดลเพิ่มสำหรับทดสอบความทนต่อความเร็ว (eval_speed.py): พิกัดดิบ + augment ความเร็ว, นาฬิกาการเคลื่อนไหวล้วน
    "speed": [
        ("raw_sa", dict(G, NORM="hwgat", SPEED_AUG=1.5), "tsl_gcn_transformer_nhwgat_sa1.5", "พิกัดดิบ + augment ความเร็ว"),
        ("motion", dict(G, MOTION_K=12, NORM="hwgat"), "tsl_gcn_transformer_mv12m_disp_pos_nhwgat",
         "เวกเตอร์ K12 การเคลื่อนไหวล้วน"),
        ("raw", dict(G, NORM="hwgat"), "tsl_gcn_transformer_nhwgat", "พิกัดดิบ"),
        ("time", dict(T12, NORM="hwgat"), _T + "_nhwgat", "เวกเตอร์ K12 ตามเวลา"),
    ],
}
STAGE_PAIRS = {
    "main": [("mix", "raw"), ("mix", "time"), ("time", "raw"), ("mix", "spoter"), ("raw", "spoter"), ("time", "spoter")],
    "k": [("K8", "K12"), ("K16", "K12"), ("K6", "K12"), ("K24", "K12")],
    "feat": [("disp", "disp_pos"), ("disp_bone", "disp_pos"), ("disp_pos_bone", "disp_pos")],
    "model": [("gcn_transformer_s", "gcn_transformer"), ("stgcn", "gcn_transformer"), ("transformer", "gcn_transformer"),
              ("mlp", "gcn_transformer")],
    "classic": [("rf_vec", "rf_frm"), ("et_vec", "et_frm"), ("lgbm_vec", "lgbm_frm"), ("svm_vec", "svm_frm"),
                ("knn_vec", "knn_frm")],
    "seeds": [],
    "baselines": [("gcn_transformer", "spoter"), ("stgcn", "spoter")],
    "final": [("timeBs", "timeB"), ("motionBs", "motionB")],
    "speed": [("raw_sa", "raw"), ("time", "raw_sa"), ("time", "motion")],
    "norm": [("bh", "hwgat"), ("bh", "bh_norot"), ("bh", "bh_global"), ("bh_sm3", "bh"), ("bh_sm3", "hwgat")],
}
STAGE_PROTOCOLS = {"main": "signer,region", "norm": "signer", "speed": "signer", "k": "signer", "feat": "signer", "model": "signer",
                   "classic": "signer", "seeds": "signer",
                   "final": "signer", "baselines": "signer,region"}
STAGE_SEEDS = {"seeds": "2,3"}


def build_jobs(stage, protocols, seeds):
    jobs = []
    for proto in protocols:
        for f in PROTOCOLS[proto]:                 # เรียงตาม fold -> ได้ผลครบเป็นคู่เร็ว
            for s in seeds:
                for short, env, _, _ in STAGES[stage]:
                    if env is None:                    # เช่น classic: รันด้วยสคริปต์อื่น
                        continue
                    jobs.append(dict(env, SEED=s, DATA=f"data/splits/{proto}_f{f}", TAG=f"_{proto}_f{f}"))
    return jobs


def job_name(env):
    keys = ["MODEL", "MOTION_K", "SEGMENT", "CLOCK_MIX", "MOTION_FEAT", "NORM", "SMOOTH", "SPEED_AUG", "SEED", "TAG"]
    return "split_" + "_".join(f"{k.lower()}{env[k]}" for k in keys if k in env).replace("/", "")


def run_job(env, idx, total):
    name = job_name(env)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    log = os.path.join(ROOT, "logs", name + ".log")
    if not os.path.exists(os.path.join(ROOT, env["DATA"], "tsl_train.csv")):
        print(f"ไม่พบ {env['DATA']} — รัน python make_splits.py ก่อน", flush=True)
        return 1
    full_env = dict(os.environ, **{k: str(v) for k, v in env.items()})
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] เริ่ม ({idx}/{total}) {name}", flush=True)
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call(["bash", os.path.join(ROOT, "run_models.sh")], cwd=ROOT, env=full_env,
                             stdout=f, stderr=subprocess.STDOUT)
    txt = open(log, encoding="utf-8", errors="ignore").read()
    m = re.search(r"TEST ACC ([0-9.]+) \| macro-F1 ([0-9.]+)", txt)
    status = "ข้าม (มีผลแล้ว)" if "=== ข้าม" in txt else (
        f"test {float(m.group(1)) * 100:.2f}% F1 {float(m.group(2)):.4f}" if m else f"ผิดพลาด (rc={rc}) ดู {log}")
    print(f"[{time.strftime('%H:%M:%S')}] จบ  ({idx}/{total}) {name} -> {status} [{(time.time() - t0) / 60:.1f} นาที]",
          flush=True)
    return 0 if (m or "=== ข้าม" in txt) else (rc or 1)   # นับว่าผิดพลาดเฉพาะงานที่ไม่ได้ผล TEST ACC


# ------------------------------ สรุปผล ------------------------------
def t_pvalue(t, df):
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(t), df))
    except ImportError:
        try:
            sys.path.insert(0, ROOT)
            from paired_ttest import t_sf
            return 2 * t_sf(abs(t), df)
        except Exception:  # noqa: BLE001
            return float("nan")


def load(stage, metric):
    """res[proto][short][fold] = ค่าเฉลี่ยข้าม seed (%)"""
    cfg2short = {c: s for s, _, c, _ in STAGES[stage]}
    raw = {}
    for f in glob.glob(os.path.join(ROOT, "spoter", "out-checkpoints", "*", "summary.json")):
        s = json.load(open(f, encoding="utf-8")).get("summary", {})
        m = re.match(r"(.*)_s(\d+)_(signer|region)_f(\d+)$", s.get("experiment", ""))
        if not m or metric not in s or m.group(1) not in cfg2short:
            continue
        key = (m.group(3), cfg2short[m.group(1)], int(m.group(4)))
        raw.setdefault(key, []).append(s[metric] * (100 if metric.endswith("acc") else 1))
    res = {}
    for (proto, short, fold), v in raw.items():
        res.setdefault(proto, {}).setdefault(short, {})[fold] = st.mean(v)
    return res


def summary(stage, metrics, protos=None):
    shorts = [x[0] for x in STAGES[stage]]
    label = {x[0]: x[3] for x in STAGES[stage]}
    print("ชื่อย่อ: " + " | ".join(f"{k} = {v}" for k, v in label.items()))
    for metric in metrics:
        res = load(stage, metric)
        if not res:
            print(f"ยังไม่มีผลของขั้น {stage}")
            return
        mname = {"best_val_acc": "VAL (ใช้เลือกการตั้งค่า)", "test_acc": "TEST", "test_macro_f1": "TEST macro-F1"}[metric]
        for proto in PROTOCOLS:
            if proto not in res or proto not in (protos or STAGE_PROTOCOLS[stage]):
                continue
            r = res[proto]
            title = "signer 5-fold" if proto == "signer" else "leave-one-region-out (fold = ภูมิภาคที่ใช้ทดสอบ)"
            print(f"\n=== [{stage}] {title} | {mname} ===")
            w = max(9, max(len(x) for x in shorts) + 1)
            print(f"{'fold':>6} " + " ".join(f"{x:>{w}}" for x in shorts))
            for f in PROTOCOLS[proto]:
                print(f"{f:>6} " + " ".join(f"{r[x][f]:{w}.2f}" if f in r.get(x, {}) else f"{'-':>{w}}" for x in shorts))
            print(f"{'mean':>6} " + " ".join(f"{st.mean(r[x].values()):{w}.2f}" if r.get(x) else f"{'-':>{w}}"
                                              for x in shorts))
            print(f"{'SD':>6} " + " ".join(f"{st.stdev(r[x].values()):{w}.2f}" if len(r.get(x, {})) > 1
                                            else f"{'-':>{w}}" for x in shorts))
            print("paired t-test ข้าม fold | * p<0.05, ** p<0.01")
            for a_, b_ in STAGE_PAIRS[stage]:
                folds = sorted(set(r.get(a_, {})) & set(r.get(b_, {})))
                if len(folds) < 2:
                    print(f"  {label[a_]} vs {label[b_]}: fold ที่จับคู่ได้ยังไม่พอ ({folds})")
                    continue
                d = [r[a_][f] - r[b_][f] for f in folds]
                n, md, sd = len(d), st.mean(d), st.stdev(d)
                t = md / (sd / math.sqrt(n)) if sd > 0 else float("inf")
                p = t_pvalue(t, n - 1) if sd > 0 else 0.0
                sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
                print(f"  {label[a_]} vs {label[b_]}: ผลต่าง {md:+.2f} (SD {sd:.2f}) | ชนะ {sum(x > 0 for x in d)}/{n} fold "
                      f"| t({n - 1}) = {t:.2f}, p = {p:.4f}{sig}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--stage", default="main", choices=list(STAGES), help="ชุดการทดลอง: main | norm | k | feat | model | classic | seeds | final | baselines | speed")
    ap.add_argument("--protocols", default=None, help="signer,region (ค่าเริ่มต้นตามขั้น: main = ทั้งสอง, norm = signer)")
    ap.add_argument("--seeds", default=None, help="เช่น 1 หรือ 1,2,3 (ค่าเริ่มต้น 1 seed ต่อ fold; ขั้น seeds = 2,3)")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--metric", default=None, choices=["test_acc", "test_macro_f1", "best_val_acc"],
                    help="ค่าเริ่มต้น: แสดงทั้ง val และ test")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    metrics = [args.metric] if args.metric else ["best_val_acc", "test_acc"]
    protos = [p for p in (args.protocols or STAGE_PROTOCOLS[args.stage]).split(",") if p in PROTOCOLS]
    if args.summary:
        return summary(args.stage, metrics, protos)
    seeds = [int(s) for s in (args.seeds or STAGE_SEEDS.get(args.stage, "1")).split(",")]
    jobs = build_jobs(args.stage, protos, seeds)
    if args.dry_run:
        for i, j in enumerate(jobs, 1):
            print(f"{i:3d}. {job_name(j)}")
        return
    print(f"=== คิว split เริ่ม {time.strftime('%F %T')} | {len(jobs)} งาน | พร้อมกัน {args.parallel} งาน ===",
          flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futs = [ex.submit(run_job, j, i, len(jobs)) for i, j in enumerate(jobs, 1)]
        fails = sum(1 for f in as_completed(futs) if f.result() != 0)
    print(f"\n=== คิวจบ {time.strftime('%F %T')} | {(time.time() - t0) / 3600:.1f} ชั่วโมง | ผิดพลาด {fails} งาน ===")
    summary(args.stage, metrics)


if __name__ == "__main__":
    sys.exit(main())
