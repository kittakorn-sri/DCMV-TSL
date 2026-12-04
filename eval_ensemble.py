"""
eval_ensemble.py — รวมผลทำนายของโมเดลต่างนาฬิกา (two-stream ensemble) แล้วทดสอบความทนต่อความเร็ว
ไม่ต้องเทรนใหม่: โหลดโมเดลที่บันทึกไว้ (signer 5-fold) เฉลี่ย softmax แบบน้ำหนักเท่ากัน (ไม่ปรับน้ำหนักจาก test)

    cd ~/work/TSL-ONE
    nohup python eval_ensemble.py --workers 2 > ensemble.log 2>&1 &
    python eval_ensemble.py --summary
    python eval_ensemble.py --protocol region            # แยกภูมิภาค (fold = ภูมิภาคที่ใช้ทดสอบ)
    python eval_ensemble.py --protocol official          # split ทางการ (fold k = seed k+1 ของทุกสาย;
                                                         #   raw2/raw3 = seed ถัดไป 1 และ 2 แบบวนรอบ)

เงื่อนไขความเร็วเหมือน eval_speed.py ทุกอย่าง (แบบ A ยืดทั้งคลิป, แบบ B เปลี่ยนจังหวะ; สุ่มด้วย seed เดียวกัน)
ผลเดี่ยวของแต่ละโมเดลจึงควรตรงกับ results_speed.csv (ใช้ตรวจความถูกต้อง)
ผลบันทึกที่ results_ensemble.csv (รันซ้ำได้ fold ที่มีผลครบแล้วจะข้าม)
"""
import argparse
import csv
import json
import os
import statistics as st
import sys
import time
from argparse import Namespace

ROOT = os.path.dirname(os.path.abspath(__file__))
SPOTER = os.path.join(ROOT, "spoter")
OUT = os.path.join(ROOT, "results_ensemble.csv")
PROTO = "signer"


def set_protocol(p):
    global OUT, PROTO
    PROTO = p
    OUT = os.path.join(ROOT, "results_ensemble.csv" if p == "signer" else f"results_ensemble_{p}.csv")


def exp_dir(cfg, seed, fold):
    """ชื่อโฟลเดอร์ของโมเดล: signer/region = <cfg>_s<seed>_<proto>_f<fold>
       official = <cfg>_s<n> โดย n = seed ฐาน (fold+1) เลื่อนไป (seed-1) แบบวนรอบ 1..5"""
    if PROTO == "official":
        return f"{cfg}_s{(fold + seed - 1) % 5 + 1}"
    return f"{cfg}_s{seed}_{PROTO}_f{fold}"

# ชื่อย่อ -> (config, seed)
MODELS = {
    "time": ("tsl_gcn_transformer_mv12t_disp_pos_nhwgat", 1),
    "motion": ("tsl_gcn_transformer_mv12m_disp_pos_nhwgat", 1),
    "mix": ("tsl_gcn_transformer_mv12ma0.5_disp_pos_nhwgat", 1),
    "raw": ("tsl_gcn_transformer_nhwgat", 1),
    "raw2": ("tsl_gcn_transformer_nhwgat", 2),     # คู่ควบคุม: พิกัดดิบ seed อื่น (run_splits.py --stage seeds)
    "raw3": ("tsl_gcn_transformer_nhwgat", 3),
    # ขั้นสุดท้าย: เวกเตอร์ (dx,dy)+กระดูก (run_splits.py --stage final); s = GCN–Transformer เล็ก
    "timeB": ("tsl_gcn_transformer_mv12t_disp_bone_nhwgat", 1),
    "motionB": ("tsl_gcn_transformer_mv12m_disp_bone_nhwgat", 1),
    "timeBs": ("tsl_gcn_transformer_s_mv12t_disp_bone_nhwgat", 1),
    "motionBs": ("tsl_gcn_transformer_s_mv12m_disp_bone_nhwgat", 1),
}
# ชุดที่รวม
#   time+raw / time+motion+raw = หลายมุมมอง (ข้อเสนอ)
#   raw+raw2 / raw+raw2+raw3   = คู่ควบคุม: จำนวนโมเดลเท่ากันแต่ข้อมูลเข้าแบบเดียว (แยกผลของ "จำนวนโมเดล" ออกจาก "มุมมองที่ต่างกัน")
COMBOS = [("time",), ("motion",), ("mix",), ("raw",),
          ("time", "motion"), ("time", "mix"), ("time", "raw"), ("time", "motion", "raw"),
          ("raw", "raw2"), ("raw", "raw2", "raw3"),
          ("timeB",), ("motionB",), ("timeBs",), ("motionBs",),
          ("timeB", "motionB", "raw"), ("timeBs", "motionBs", "raw"), ("timeB", "motionB"), ("timeBs", "motionBs")]
LABEL = {"time": "ตามเวลา", "motion": "การเคลื่อนไหว", "mix": "นาฬิกาผสม", "raw": "พิกัดดิบ"}
TTEST_PAIRS = [("timeB+motionB+raw", "raw+raw2+raw3"), ("timeBs+motionBs+raw", "raw+raw2+raw3"),
               ("timeB+motionB+raw", "time+motion+raw"), ("timeBs+motionBs+raw", "timeB+motionB+raw"),
               ("timeB", "time"), ("timeBs", "timeB"),
               ("time+motion+raw", "raw+raw2+raw3"), ("time+raw", "raw+raw2"),
               ("time+motion+raw", "time+raw"), ("time+motion+raw", "raw"),
               ("time+motion", "time"), ("time+raw", "time"), ("time+mix", "time")]


def cname(c):
    return "+".join(c)


def conditions():
    from eval_speed import conditions as cond
    return list(cond())


def run(args):
    os.chdir(SPOTER)
    sys.path.insert(0, SPOTER)
    sys.path.insert(0, ROOT)
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    import train_models as tm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {(r["combo"], int(r["fold"]), r["warp"], r["level"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(OUT)
    fout = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(fout)
    if new_file:
        w.writerow(["combo", "fold", "warp", "level", "acc", "n"])
    conds = conditions()

    for fold in range(5):
        todo = [c for c in conds if any((cname(cb), fold, c[0], c[1]) not in done for cb in COMBOS)]
        if not todo:
            print(f"ข้าม fold {fold} (มีผลครบแล้ว)", flush=True)
            continue
        t0 = time.time()
        nets, preps, test_path, norm = {}, {}, None, None
        for k, (cfg, seed) in MODELS.items():
            d = os.path.join("out-checkpoints", exp_dir(cfg, seed, fold))
            if not os.path.exists(os.path.join(d, "best_val.pt")):
                print(f"ไม่พบโมเดล {d} — ข้ามวิธี {k} ใน fold นี้", flush=True)
                continue
            a = Namespace(**json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))["summary"]["args"])
            if norm is None:
                test_path, norm, aspect = a.test, a.norm, a.aspect
            assert a.norm == norm, "ทุกโมเดลใน ensemble ต้องใช้ normalize แบบเดียวกัน"
            in_ch = tm.FEAT_CHANNELS[a.motion_feat] if a.motion_k else 2
            m = tm.build_model(a.model, a.num_classes, in_ch, a.hwgat_dir, device, K=a.motion_k).to(device)
            m.load_state_dict(torch.load(os.path.join(d, "best_val.pt"), map_location=device))
            m.eval()
            nets[k] = m
            preps[k] = ((lambda a: lambda x, mk: tm.motion_vectors(x, mk, a.motion_k, a.segment, a.motion_feat,
                                                                    a.clock_mix))(a)
                        if a.motion_k else (lambda x, mk: (x, mk)))
        if not nets:
            print(f"ข้าม fold {fold}: ไม่พบโมเดลเลย", flush=True)
            continue
        ds = tm.TSLDataset(test_path, norm=norm, aspect=aspect)
        orig = [x.copy() for x in ds.data]
        for warp, level, val in todo:
            if warp == "uniform":
                ds.data = [tm.warp_uniform(x, val) if val != 1.0 else x.copy() for x in orig]
            else:
                ds.data = [tm.warp_rhythm(x, warp, val, rng=np.random.default_rng(1000 + i)) for i, x in enumerate(orig)]
            loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=tm.collate_pad, num_workers=args.workers)
            probs = {k: [] for k in nets}
            ys = []
            with torch.no_grad():
                for x, mk, y in loader:
                    x, mk = x.to(device), mk.to(device)
                    for k, m in nets.items():
                        xx, mm = preps[k](x, mk)
                        probs[k].append(torch.softmax(m(xx, mm), -1).cpu())
                    ys.append(y.view(-1))
            P = {k: torch.cat(v) for k, v in probs.items()}
            Y = torch.cat(ys).long()
            for c in COMBOS:
                if not all(k in P for k in c) or (cname(c), fold, warp, level) in done:
                    continue
                p = sum(P[k] for k in c) / len(c)
                acc = (p.argmax(1) == Y).float().mean().item()
                w.writerow([cname(c), fold, warp, level, f"{acc:.6f}", len(Y)])
            fout.flush()
        print(f"[{time.strftime('%H:%M:%S')}] fold {fold}: {len(todo)} เงื่อนไข ({time.time() - t0:.0f}s)", flush=True)
        del nets
        torch.cuda.empty_cache()
    fout.close()


def summary():
    if not os.path.exists(OUT):
        print("ยังไม่มี results_ensemble.csv")
        return
    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    R = {}
    for r in rows:
        R.setdefault((r["combo"], r["warp"], r["level"]), {})[int(r["fold"])] = float(r["acc"]) * 100
    combos = [cname(c) for c in COMBOS if any(k[0] == cname(c) for k in R)]
    w = max(len(c) for c in combos) + 1
    title = {"signer": "signer 5-fold", "region": "leave-one-region-out (fold = ภูมิภาค)",
             "official": "split ทางการ (fold = seed)"}[PROTO]
    print(f"=== Ensemble หลายนาฬิกา | {title} (ค่าเฉลี่ยข้าม fold, %) ===")
    print("time = เวกเตอร์ตามเวลา | motion = การเคลื่อนไหวล้วน | mix = นาฬิกาผสม | raw = พิกัดดิบ (raw2, raw3 = seed 2, 3)"
          " | a+b = เฉลี่ย softmax")
    from eval_speed import UNIFORM
    groups = [("A: ยืดทั้งคลิป", "uniform", [f"{s}" for s in UNIFORM])] + \
             [(f"B: {p}", p, ["1.25", "1.5", "2.0"]) for p in ("fastslow", "slowfast", "random")]
    for title, warp, levels in groups:
        print(f"\n{title}")
        print(f"{'ระดับ':>8} " + " ".join(f"{c:>{w}}" for c in combos))
        for lv in levels:
            print(f"{lv:>8} " + " ".join(f"{st.mean(R[(c, warp, lv)].values()):{w}.2f}" if (c, warp, lv) in R
                                         else f"{'-':>{w}}" for c in combos))
    print("\nสรุป (ค่าเฉลี่ยข้าม fold)")
    print(f"{'':>22} " + " ".join(f"{c:>{w}}" for c in combos))

    def avg(c, pred):
        v = [st.mean(x.values()) for (cc, wp, lv), x in R.items() if cc == c and pred(wp, lv)]
        return st.mean(v) if v else float("nan")
    lines = [("คลิปเดิม (1x)", lambda wp, lv: wp == "uniform" and lv == "1.0"),
             ("เฉลี่ยแบบ A", lambda wp, lv: wp == "uniform"),
             ("เฉลี่ยแบบ B", lambda wp, lv: wp != "uniform"),
             ("ต่ำสุด (แย่สุด)", None)]
    for name, pred in lines:
        if pred is None:
            vals = [min(st.mean(x.values()) for (cc, _, _), x in R.items() if cc == c) for c in combos]
        else:
            vals = [avg(c, pred) for c in combos]
        print(f"{name:>22} " + " ".join(f"{v:{w}.2f}" for v in vals))
    # paired t-test ข้าม fold บนคลิปเดิม
    try:
        sys.path.insert(0, ROOT)
        from run_splits import t_pvalue
    except Exception:  # noqa: BLE001
        t_pvalue = None
    import math
    print("\npaired t-test ข้าม fold | 1x = คลิปเดิม, B = เฉลี่ยแบบ B, worst = เงื่อนไขที่แย่ที่สุดของแต่ละ fold")

    def per_fold(c, kind):
        keys = [k for k in R if k[0] == c and (kind == "worst" or
                (kind == "1x" and k[1] == "uniform" and k[2] == "1.0") or (kind == "B" and k[1] != "uniform"))]
        if not keys:
            return {}
        folds = set.intersection(*[set(R[k]) for k in keys])
        agg = min if kind == "worst" else st.mean
        return {f: agg([R[k][f] for k in keys]) for f in folds}
    for a_, b_ in TTEST_PAIRS:
        for kind in ("1x", "B", "worst"):
            A, B = per_fold(a_, kind), per_fold(b_, kind)
            fs = sorted(set(A) & set(B))
            if len(fs) < 2:
                print(f"  [{kind}] {a_} vs {b_}: ยังไม่มีผลพอ")
                break
            d = [A[f] - B[f] for f in fs]
            md, sd = st.mean(d), st.stdev(d)
            t = md / (sd / math.sqrt(len(d))) if sd > 0 else float("inf")
            p = t_pvalue(t, len(d) - 1) if (t_pvalue and sd > 0) else float("nan")
            sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            print(f"  [{kind:5s}] {a_} vs {b_}: {md:+.2f} (SD {sd:.2f}) | ชนะ {sum(x > 0 for x in d)}/{len(d)} fold "
                  f"| p = {p:.4f}{sig}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--protocol", default="signer", choices=["signer", "region", "official"])
    args = ap.parse_args()
    set_protocol(args.protocol)
    sys.path.insert(0, ROOT)
    if args.summary:
        return summary()
    run(args)
    summary()


if __name__ == "__main__":
    main()
