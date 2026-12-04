"""
measure_cost.py - size and speed of each model/system (Table 5 of the paper); no trained models needed

    cd ~/work/TSL-ONE
    python measure_cost.py                 # GPU if available + CPU, writes results_cost.csv
    python measure_cost.py --no_cpu        # skip the CPU measurement (faster)

Measured per clip (batch = 1):
  values per clip : number of values fed to the model (raw keypoints = 108 x T, vectors = K x 54 x C)
  parameters      : number of trainable parameters
  FLOPs           : counted with torch.utils.flop_counter (matmul/conv/attention; 1 multiply-add = 2 FLOPs)
  time (ms)       : median of 100 (GPU) / 30 (CPU, 4 threads) inference runs after warm-up
  conversion time : time to compute motion_vectors from raw keypoints (printed separately; added to the
                    three-stream rows, not to the single vector-stream rows)
Raw clips have T = 54 frames (dataset median); the GCN-Transformer is also shown with T = 194 (longest clip).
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
    # (name, model, input type, T or K, channels per point)
    specs = [
        ("SPOTER", "spoter", "raw", args.T, 2),
        ("LSTM", "lstm", "raw", args.T, 2),
        ("GRU", "gru", "raw", args.T, 2),
        ("Transformer", "transformer", "raw", args.T, 2),
        ("ST-GCN", "stgcn", "raw", args.T, 2),
        ("Pose-TGCN", "pose_tgcn", "raw", args.T, 2),
        ("GCN-Transformer raw", "gcn_transformer", "raw", args.T, 2),
        ("GCN-Transformer raw (T=194)", "gcn_transformer", "raw", 194, 2),
        ("GCN-Transformer, K12 bone vectors", "gcn_transformer", "vec", K, 4),
        ("GCN-Transformer small, K12 bone vectors", "gcn_transformer_s", "vec", K, 4),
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
        # FLOPs are counted in eval mode with grad enabled -> TransformerEncoder avoids the fast path (invisible to the counter)
        # and BatchNorm uses running statistics (batch = 1 works)
        model.eval()
        with FlopCounterMode(display=False) as fc:
            model(x, mask)
        has_rnn = any(isinstance(mod, (torch.nn.LSTM, torch.nn.GRU, torch.nn.RNN)) for mod in model.modules())
        gflops = float("nan") if has_rnn else fc.get_total_flops() / 1e9   # the counter does not support LSTM/GRU
        r = {"method": name, "input": kind, "values_per_clip": L * V * C, "params": params, "GFLOPs": gflops}
        for dev in devices:
            m = model.to(dev)
            xx, mm = x.to(dev), mask.to(dev)
            with torch.no_grad():
                r[f"ms_{dev}"] = timeit(lambda: m(xx, mm), dev, 100 if dev == "cuda" else 30)
        rows.append(r)
        print(f"{name:42s} | values {r['values_per_clip']:6,} | params {params / 1e6:6.2f}M | {r['GFLOPs']:7.3f} GFLOPs | "
              + " | ".join(f"{d} {r[f'ms_{d}']:.2f} ms" for d in devices), flush=True)

    # time to convert raw keypoints -> vectors (per clip, T = args.T)
    prep = {}
    x = torch.randn(1, args.T, V, 2)
    mask = torch.zeros(1, args.T, dtype=torch.bool)
    for dev in devices:
        xx, mm = x.to(dev), mask.to(dev)
        for seg in ("time", "motion"):
            prep[(dev, seg)] = timeit(lambda: tm.motion_vectors(xx, mm, K, seg, "disp_bone", 1.0), dev,
                                      100 if dev == "cuda" else 30)
    print("\nconversion of raw keypoints to vectors (per clip): " +
          " | ".join(f"{d} {s} {v:.2f} ms" for (d, s), v in prep.items()))

    # three-stream system = raw keypoints + time-clock vectors + motion-clock vectors (streams run one after another)
    by = {r["method"]: r for r in rows}
    raw = by["GCN-Transformer raw"]
    for tag, vname in (("full", "GCN-Transformer, K12 bone vectors"), ("small", "GCN-Transformer small, K12 bone vectors")):
        v = by[vname]
        r = {"method": f"three-stream system ({tag} vector streams)", "input": "raw+2vec",
             "values_per_clip": raw["values_per_clip"] + 2 * v["values_per_clip"],
             "params": raw["params"] + 2 * v["params"], "GFLOPs": raw["GFLOPs"] + 2 * v["GFLOPs"]}
        for dev in devices:
            r[f"ms_{dev}"] = raw[f"ms_{dev}"] + 2 * v[f"ms_{dev}"] + prep[(dev, "time")] + prep[(dev, "motion")]
        rows.append(r)
    r3 = {"method": "raw keypoints, 3 seeds (control)", "input": "3raw", "values_per_clip": raw["values_per_clip"],
          "params": 3 * raw["params"], "GFLOPs": 3 * raw["GFLOPs"]}
    for dev in devices:
        r3[f"ms_{dev}"] = 3 * raw[f"ms_{dev}"]
    rows.append(r3)

    out = os.path.join(ROOT, "results_cost.csv")
    keys = ["method", "input", "values_per_clip", "params", "GFLOPs"] + [f"ms_{d}" for d in devices]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\n=== Table 5: size and speed (per clip, raw T = {args.T}) ===")
    print(f"{'method':44s} {'values_per_clip':>10s} {'params (M)':>10s} {'GFLOPs':>8s} " +
          " ".join(f"{'ms ' + d:>9s}" for d in devices))
    for r in rows:
        print(f"{r['method']:44s} {r['values_per_clip']:10,} {r['params'] / 1e6:10.2f} {r['GFLOPs']:8.3f} " +
              " ".join(f"{r[f'ms_{d}']:9.2f}" for d in devices))
    print(f"(three-stream rows include the vector conversion; GFLOPs = nan for LSTM/GRU, unsupported by the counter; saved to {out})")


if __name__ == "__main__":
    main()
