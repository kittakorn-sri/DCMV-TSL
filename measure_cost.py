"""
measure_cost.py — ขนาดและความเร็วของแต่ละโมเดล/ระบบ (ตาราง 5 ในบทความ) ไม่ต้องใช้โมเดลที่เทรนแล้ว

    cd ~/work/TSL-ONE
    python measure_cost.py                 # ใช้ GPU ถ้ามี + CPU, บันทึก results_cost.csv
    python measure_cost.py --no_cpu        # ข้ามการวัดบน CPU (เร็วขึ้น)

วัดต่อ 1 คลิป (batch = 1):
  ค่าต่อคลิป    : จำนวนค่าที่ป้อนเข้าโมเดล (พิกัดดิบ = 108 x T, เวกเตอร์ = K x 54 x C)
  พารามิเตอร์   : จำนวนพารามิเตอร์ที่เรียนรู้ได้
  FLOPs        : นับด้วย torch.utils.flop_counter (matmul/conv/attention; 1 multiply-add = 2 FLOPs)
  เวลา (ms)     : ค่ามัธยฐานของการอนุมาน 100 ครั้ง (GPU) / 30 ครั้ง (CPU, 4 threads) หลัง warm-up
  เวลาแปลงเวกเตอร์ : เวลาคำนวณ motion_vectors จากพิกัดดิบ (รวมในเวลาของสายเวกเตอร์ด้วย)
คลิปพิกัดดิบใช้ความยาว T = 54 เฟรม (ค่ามัธยฐานของชุดข้อมูล) และแสดง T = 194 (ยาวสุด) ของ GCN–Transformer ด้วย
"""
import argparse
import csv
import os
import statistics as st
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SPOTER = os.path.join(ROOT, "spoter")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_cpu", action="store_true")
    ap.add_argument("--T", type=int, default=54)
    args = ap.parse_args()
    os.chdir(SPOTER)
    sys.path.insert(0, SPOTER)
    sys.path.insert(0, ROOT)
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    import train_models as tm

    V, K = 54, 12
    # (ชื่อ, model, ชนิดข้อมูลเข้า, T หรือ K, ช่องต่อจุด)
    specs = [
        ("SPOTER", "spoter", "raw", args.T, 2),
        ("LSTM", "lstm", "raw", args.T, 2),
        ("GRU", "gru", "raw", args.T, 2),
        ("Transformer", "transformer", "raw", args.T, 2),
        ("ST-GCN", "stgcn", "raw", args.T, 2),
        ("Pose-TGCN", "pose_tgcn", "raw", args.T, 2),
        ("GCN–Transformer พิกัดดิบ", "gcn_transformer", "raw", args.T, 2),
        ("GCN–Transformer พิกัดดิบ (T=194)", "gcn_transformer", "raw", 194, 2),
        ("GCN–Transformer เวกเตอร์ K12 กระดูก", "gcn_transformer", "vec", K, 4),
        ("GCN–Transformer เล็ก เวกเตอร์ K12 กระดูก", "gcn_transformer_s", "vec", K, 4),
    ]
    devices = (["cuda"] if torch.cuda.is_available() else []) + ([] if args.no_cpu else ["cpu"])
    torch.set_num_threads(4)

    def timeit(fn, dev, n):
        for _ in range(10):
            fn()
        ts = []
        for _ in range(n):
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        return st.median(ts)

    rows = []
    for name, mname, kind, L, C in specs:
        model = tm.build_model(mname, 184, C, K=(K if kind == "vec" else None))
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        x = torch.randn(1, L, V, C)
        mask = torch.zeros(1, L, dtype=torch.bool)
        # นับ FLOPs ในโหมด eval แต่เปิด grad ไว้ -> TransformerEncoder ไม่ใช้ fast path (ตัวนับมองไม่เห็น)
        # และ BatchNorm ใช้สถิติสะสม (batch = 1 ได้)
        model.eval()
        with FlopCounterMode(display=False) as fc:
            model(x, mask)
        has_rnn = any(isinstance(mod, (torch.nn.LSTM, torch.nn.GRU, torch.nn.RNN)) for mod in model.modules())
        gflops = float("nan") if has_rnn else fc.get_total_flops() / 1e9   # ตัวนับไม่รองรับ LSTM/GRU
        r = {"วิธี": name, "ข้อมูลเข้า": kind, "ค่าต่อคลิป": L * V * C, "พารามิเตอร์": params, "GFLOPs": gflops}
        for dev in devices:
            m = model.to(dev)
            xx, mm = x.to(dev), mask.to(dev)
            with torch.no_grad():
                r[f"ms_{dev}"] = timeit(lambda: m(xx, mm), dev, 100 if dev == "cuda" else 30)
        rows.append(r)
        print(f"{name:42s} | ค่า {r['ค่าต่อคลิป']:6,} | params {params / 1e6:6.2f}M | {r['GFLOPs']:7.3f} GFLOPs | "
              + " | ".join(f"{d} {r[f'ms_{d}']:.2f} ms" for d in devices), flush=True)

    # เวลาแปลงพิกัดดิบ -> เวกเตอร์ (ต่อคลิป, T = args.T)
    prep = {}
    x = torch.randn(1, args.T, V, 2)
    mask = torch.zeros(1, args.T, dtype=torch.bool)
    for dev in devices:
        xx, mm = x.to(dev), mask.to(dev)
        for seg in ("time", "motion"):
            prep[(dev, seg)] = timeit(lambda: tm.motion_vectors(xx, mm, K, seg, "disp_bone", 1.0), dev,
                                      100 if dev == "cuda" else 30)
    print("\nเวลาแปลงพิกัดดิบเป็นเวกเตอร์ (ต่อคลิป): " +
          " | ".join(f"{d} {s} {v:.2f} ms" for (d, s), v in prep.items()))

    # ระบบสามสาย = พิกัดดิบ + เวกเตอร์ตามเวลา + เวกเตอร์ตามการเคลื่อนไหว (รันทีละสาย)
    by = {r["วิธี"]: r for r in rows}
    raw = by["GCN–Transformer พิกัดดิบ"]
    for tag, vname in (("เต็ม", "GCN–Transformer เวกเตอร์ K12 กระดูก"), ("เล็ก", "GCN–Transformer เล็ก เวกเตอร์ K12 กระดูก")):
        v = by[vname]
        r = {"วิธี": f"ระบบสามสาย (สายเวกเตอร์{tag})", "ข้อมูลเข้า": "raw+2vec",
             "ค่าต่อคลิป": raw["ค่าต่อคลิป"] + 2 * v["ค่าต่อคลิป"],
             "พารามิเตอร์": raw["พารามิเตอร์"] + 2 * v["พารามิเตอร์"], "GFLOPs": raw["GFLOPs"] + 2 * v["GFLOPs"]}
        for dev in devices:
            r[f"ms_{dev}"] = raw[f"ms_{dev}"] + 2 * v[f"ms_{dev}"] + prep[(dev, "time")] + prep[(dev, "motion")]
        rows.append(r)
    r3 = {"วิธี": "พิกัดดิบ 3 seed (คู่ควบคุม)", "ข้อมูลเข้า": "3raw", "ค่าต่อคลิป": raw["ค่าต่อคลิป"],
          "พารามิเตอร์": 3 * raw["พารามิเตอร์"], "GFLOPs": 3 * raw["GFLOPs"]}
    for dev in devices:
        r3[f"ms_{dev}"] = 3 * raw[f"ms_{dev}"]
    rows.append(r3)

    out = os.path.join(ROOT, "results_cost.csv")
    keys = ["วิธี", "ข้อมูลเข้า", "ค่าต่อคลิป", "พารามิเตอร์", "GFLOPs"] + [f"ms_{d}" for d in devices]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\n=== ตาราง 5: ขนาดและความเร็ว (ต่อคลิป, พิกัดดิบ T = {args.T}) ===")
    print(f"{'วิธี':44s} {'ค่าต่อคลิป':>10s} {'params (M)':>10s} {'GFLOPs':>8s} " +
          " ".join(f"{'ms ' + d:>9s}" for d in devices))
    for r in rows:
        print(f"{r['วิธี']:44s} {r['ค่าต่อคลิป']:10,} {r['พารามิเตอร์'] / 1e6:10.2f} {r['GFLOPs']:8.3f} " +
              " ".join(f"{r[f'ms_{d}']:9.2f}" for d in devices))
    print(f"(ระบบสามสายรวมเวลาแปลงเวกเตอร์แล้ว; GFLOPs = nan คือ LSTM/GRU ที่ตัวนับไม่รองรับ; บันทึกที่ {out})")


if __name__ == "__main__":
    main()
