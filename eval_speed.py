"""
eval_speed.py — ทดสอบความทนต่อความเร็วในการทำท่า (ไม่ต้องเทรนใหม่ ใช้โมเดลที่บันทึกไว้)

    cd ~/work/TSL-ONE
    python run_splits.py --stage speed ...                  # ก่อน: เทรนโมเดลเพิ่ม (พิกัดดิบ+augment, การเคลื่อนไหวล้วน)
    nohup python eval_speed.py > speed.log 2>&1 &          # 6 วิธี x signer 5-fold (วิธีที่ยังไม่มีโมเดลจะข้าม)
    python eval_speed.py --summary                          # ตารางสรุปจาก results_speed.csv

ทำกับชุดทดสอบเท่านั้น แล้ววัดความแม่นยำใหม่ทุกเงื่อนไข
  แบบ A (uniform) : ความเร็วทั้งคลิป s = 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2  (คลิปยาว L/s เฟรม)
  แบบ B (rhythm)  : เปลี่ยนจังหวะภายในคลิป ความยาวรวมเท่าเดิม ระดับ r = 1.25, 1.5, 2
                    fastslow = ครึ่งแรกเร็ว r เท่า ครึ่งหลังช้า r เท่า | slowfast = กลับกัน
                    random   = ความเร็วเปลี่ยนแบบสุ่มนุ่มนวลในช่วง [1/r, r] (สุ่มคงที่ต่อคลิป)
ผลบันทึกที่ results_speed.csv (รันซ้ำได้ งานที่มีผลแล้วจะข้าม)
"""
import argparse
import csv
import glob
import json
import os
import statistics as st
import sys
import time
from argparse import Namespace

ROOT = os.path.dirname(os.path.abspath(__file__))
SPOTER = os.path.join(ROOT, "spoter")

DEFAULT_CONFIGS = [
    ("time", "tsl_gcn_transformer_mv12t_disp_pos_nhwgat", "เวกเตอร์ K12 ตามเวลา (ของเรา)"),
    ("mix", "tsl_gcn_transformer_mv12ma0.5_disp_pos_nhwgat", "เวกเตอร์ K12 นาฬิกาผสม"),
    ("motion", "tsl_gcn_transformer_mv12m_disp_pos_nhwgat", "เวกเตอร์ K12 การเคลื่อนไหวล้วน"),
    ("raw", "tsl_gcn_transformer_nhwgat", "GCN–Transformer พิกัดดิบ"),
    ("raw_sa", "tsl_gcn_transformer_nhwgat_sa1.5", "พิกัดดิบ + augment ความเร็ว"),
    ("spoter", "tsl_spoter", "SPOTER"),
]
UNIFORM = [0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0]
RHYTHM = [("fastslow", r) for r in (1.25, 1.5, 2.0)] + [("slowfast", r) for r in (1.25, 1.5, 2.0)] + \
         [("random", r) for r in (1.25, 1.5, 2.0)]
OUT = os.path.join(ROOT, "results_speed.csv")


def conditions():
    yield ("uniform", "1.0", 1.0)
    for s in UNIFORM:
        if s != 1.0:
            yield ("uniform", f"{s}", s)
    for prof, r in RHYTHM:
        yield (prof, f"{r}", r)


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
            done = {(r["experiment"], r["warp"], r["level"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(OUT)
    fout = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(fout)
    if new_file:
        w.writerow(["config", "experiment", "protocol", "fold", "warp", "level", "acc", "n"])

    cfgs = [c for c in DEFAULT_CONFIGS if not args.configs or c[0] in args.configs.split(",")]
    for short, cfg, _ in cfgs:
        for proto in args.protocols.split(","):
            for fold in range(5):
                exp = f"{cfg}_s{args.seed}_{proto}_f{fold}"
                d = os.path.join("out-checkpoints", exp)
                if not os.path.exists(os.path.join(d, "best_val.pt")):
                    print(f"ข้าม {exp}: ยังไม่มีโมเดล", flush=True)
                    continue
                conds = [c for c in conditions() if (exp, c[0], c[1]) not in done]
                if not conds:
                    continue
                a = Namespace(**json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))["summary"]["args"])
                t0 = time.time()
                ds = tm.TSLDataset(a.test, norm=a.norm, aspect=a.aspect, smooth=getattr(a, "smooth", 0))
                orig = [x.copy() for x in ds.data]
                in_ch = tm.FEAT_CHANNELS[a.motion_feat] if a.motion_k else (4 if a.velocity else 2)
                model = tm.build_model(a.model, a.num_classes, in_ch, a.hwgat_dir, device, K=a.motion_k).to(device)
                model.load_state_dict(torch.load(os.path.join(d, "best_val.pt"), map_location=device))
                if a.motion_k:
                    prep = lambda x, m: tm.motion_vectors(x, m, a.motion_k, a.segment, a.motion_feat, a.clock_mix)  # noqa: E731
                elif a.velocity:
                    prep = lambda x, m: (tm.add_velocity(x, m), m)  # noqa: E731
                else:
                    prep = lambda x, m: (x, m)  # noqa: E731
                for warp, level, val in conds:
                    if warp == "uniform":
                        ds.data = [tm.warp_uniform(x, val) if val != 1.0 else x.copy() for x in orig]
                    else:
                        ds.data = [tm.warp_rhythm(x, warp, val, rng=np.random.default_rng(1000 + i))
                                   for i, x in enumerate(orig)]
                    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=tm.collate_pad,
                                        num_workers=args.workers)
                    with torch.no_grad():
                        acc, preds, _ = tm.evaluate(model, loader, device, prep)
                    w.writerow([short, exp, proto, fold, warp, level, f"{acc:.6f}", len(preds)])
                    fout.flush()
                print(f"[{time.strftime('%H:%M:%S')}] {exp}: {len(conds)} เงื่อนไข ({time.time() - t0:.0f}s)", flush=True)
    fout.close()


def summary():
    if not os.path.exists(OUT):
        print("ยังไม่มี results_speed.csv")
        return
    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    label = {c[0]: c[2] for c in DEFAULT_CONFIGS}
    order = [c[0] for c in DEFAULT_CONFIGS]
    for proto in sorted({r["protocol"] for r in rows}):
        R = {}
        for r in rows:
            if r["protocol"] == proto:
                R.setdefault((r["config"], r["warp"], r["level"]), {})[int(r["fold"])] = float(r["acc"]) * 100
        cfgs = [c for c in order if any(k[0] == c for k in R)]
        print(f"\n=== ความทนต่อความเร็ว | {proto} (ค่าเฉลี่ยข้าม fold, %) ===")
        print("ชื่อย่อ: " + " | ".join(f"{c} = {label[c]}" for c in cfgs))
        groups = [("A: ยืดทั้งคลิป (ความเร็ว s เท่า)", "uniform", [f"{s}" for s in UNIFORM])] + \
                 [(f"B: {p} (ระดับ r)", p, ["1.25", "1.5", "2.0"]) for p in ("fastslow", "slowfast", "random")]
        for title, warp, levels in groups:
            print(f"\n{title}")
            print(f"{'ระดับ':>8} " + " ".join(f"{c:>9}" for c in cfgs))
            for lv in levels:
                cells = []
                for c in cfgs:
                    v = R.get((c, warp, lv))
                    cells.append(f"{st.mean(v.values()):9.2f}" if v else f"{'-':>9}")
                print(f"{lv:>8} " + " ".join(cells))
        # ผลที่ลดลงจากเดิม (1x) เฉลี่ยทุกเงื่อนไขของแต่ละแบบ
        print("\nความแม่นยำที่ลดลงจากคลิปเดิม (จุด, เฉลี่ยทุกระดับ; ยิ่งน้อยยิ่งทน)")
        print(f"{'แบบ':>10} " + " ".join(f"{c:>9}" for c in cfgs))
        for warp in ("uniform", "fastslow", "slowfast", "random"):
            cells = []
            for c in cfgs:
                base = R.get((c, "uniform", "1.0"))
                vals = [st.mean(v.values()) for (cc, ww, lv), v in R.items() if cc == c and ww == warp and lv != "1.0"]
                cells.append(f"{st.mean(base.values()) - st.mean(vals):9.2f}" if base and vals else f"{'-':>9}")
            print(f"{warp:>10} " + " ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--configs", default=None, help="เช่น time,raw (ค่าเริ่มต้น: ทุกวิธีใน DEFAULT_CONFIGS)")
    ap.add_argument("--protocols", default="signer")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.summary:
        return summary()
    run(args)
    summary()


if __name__ == "__main__":
    main()
