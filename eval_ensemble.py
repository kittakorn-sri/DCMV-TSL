"""
eval_ensemble.py - fuse the predictions of models with different clocks and test robustness to signing speed
No retraining: loads the saved models and averages their softmax outputs with equal weights (no weights tuned on test)

    cd ~/work/TSL-ONE
    nohup python eval_ensemble.py --workers 2 > ensemble.log 2>&1 &
    python eval_ensemble.py --summary
    python eval_ensemble.py --protocol region            # leave-one-region-out (fold = test region)
    python eval_ensemble.py --protocol official          # official split (fold k = seed k+1 of every stream;
                                                         #   raw2/raw3 = the next 1 and 2 seeds, cyclically)

Speed conditions are identical to eval_speed.py (A: uniform tempo, B: rhythm; same random seeds),
so single-model results should match results_speed.csv (used as a consistency check).
Results are written to results_ensemble.csv (re-runnable; folds with complete results are skipped).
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
    """Model folder name: signer/region = <cfg>_s<seed>_<proto>_f<fold>
       official = <cfg>_s<n> with n = base seed (fold+1) shifted by (seed-1), cyclically in 1..5"""
    if PROTO == "official":
        return f"{cfg}_s{(fold + seed - 1) % 5 + 1}"
    return f"{cfg}_s{seed}_{PROTO}_f{fold}"

# short name -> (config, seed)
MODELS = {
    "time": ("tsl_gcn_transformer_mv12t_disp_pos_nhwgat", 1),
    "motion": ("tsl_gcn_transformer_mv12m_disp_pos_nhwgat", 1),
    "mix": ("tsl_gcn_transformer_mv12ma0.5_disp_pos_nhwgat", 1),
    "raw": ("tsl_gcn_transformer_nhwgat", 1),
    "raw2": ("tsl_gcn_transformer_nhwgat", 2),     # control: raw keypoints, other seeds (run_splits.py --stage seeds)
    "raw3": ("tsl_gcn_transformer_nhwgat", 3),
    # final stage: (dx,dy) + bone vectors (run_splits.py --stage final); s = small GCN-Transformer
    "timeB": ("tsl_gcn_transformer_mv12t_disp_bone_nhwgat", 1),
    "motionB": ("tsl_gcn_transformer_mv12m_disp_bone_nhwgat", 1),
    "timeBs": ("tsl_gcn_transformer_s_mv12t_disp_bone_nhwgat", 1),
    "motionBs": ("tsl_gcn_transformer_s_mv12m_disp_bone_nhwgat", 1),
    # control trained with speed changes: raw keypoints + speed augmentation 1.5, seeds 1-3 (signer protocol only)
    "raw_sa": ("tsl_gcn_transformer_nhwgat_sa1.5", 1),
    "raw_sa2": ("tsl_gcn_transformer_nhwgat_sa1.5", 2),
    "raw_sa3": ("tsl_gcn_transformer_nhwgat_sa1.5", 3),
}
# fused combinations
#   time+raw / time+motion+raw = several views (proposed)
#   raw+raw2 / raw+raw2+raw3   = control: same number of models but one input type (separates "number of models" from "different views")
COMBOS = [("time",), ("motion",), ("mix",), ("raw",),
          ("time", "motion"), ("time", "mix"), ("time", "raw"), ("time", "motion", "raw"),
          ("raw", "raw2"), ("raw", "raw2", "raw3"),
          ("timeB",), ("motionB",), ("timeBs",), ("motionBs",),
          ("timeB", "motionB", "raw"), ("timeBs", "motionBs", "raw"), ("timeB", "motionB"), ("timeBs", "motionBs"),
          ("raw_sa",), ("raw_sa", "raw_sa2", "raw_sa3")]
LABEL = {"time": "time clock", "motion": "motion clock", "mix": "mixed clock", "raw": "raw keypoints"}
TTEST_PAIRS = [("timeB+motionB+raw", "raw+raw2+raw3"), ("timeBs+motionBs+raw", "raw+raw2+raw3"),
               ("timeBs+motionBs+raw", "raw_sa+raw_sa2+raw_sa3"), ("raw_sa+raw_sa2+raw_sa3", "raw+raw2+raw3"),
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
            print(f"skip fold {fold} (results complete)", flush=True)
            continue
        t0 = time.time()
        nets, preps, test_path, norm = {}, {}, None, None
        for k, (cfg, seed) in MODELS.items():
            d = os.path.join("out-checkpoints", exp_dir(cfg, seed, fold))
            if not os.path.exists(os.path.join(d, "best_val.pt")):
                print(f"model {d} not found - skipping {k} in this fold", flush=True)
                continue
            a = Namespace(**json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))["summary"]["args"])
            if norm is None:
                test_path, norm, aspect = a.test, a.norm, a.aspect
            assert a.norm == norm, "all models in an ensemble must use the same normalization"
            in_ch = tm.FEAT_CHANNELS[a.motion_feat] if a.motion_k else 2
            m = tm.build_model(a.model, a.num_classes, in_ch, a.hwgat_dir, device, K=a.motion_k).to(device)
            m.load_state_dict(torch.load(os.path.join(d, "best_val.pt"), map_location=device))
            m.eval()
            nets[k] = m
            preps[k] = ((lambda a: lambda x, mk: tm.motion_vectors(x, mk, a.motion_k, a.segment, a.motion_feat,
                                                                    a.clock_mix))(a)
                        if a.motion_k else (lambda x, mk: (x, mk)))
        if not nets:
            print(f"skip fold {fold}: no models found", flush=True)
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
        print(f"[{time.strftime('%H:%M:%S')}] fold {fold}: {len(todo)} conditions ({time.time() - t0:.0f}s)", flush=True)
        del nets
        torch.cuda.empty_cache()
    fout.close()


def summary():
    if not os.path.exists(OUT):
        print("results_ensemble.csv not found")
        return
    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    R = {}
    for r in rows:
        R.setdefault((r["combo"], r["warp"], r["level"]), {})[int(r["fold"])] = float(r["acc"]) * 100
    combos = [cname(c) for c in COMBOS if any(k[0] == cname(c) for k in R)]
    w = max(len(c) for c in combos) + 1
    title = {"signer": "signer 5-fold", "region": "leave-one-region-out (fold = region)",
             "official": "official split (fold = seed)"}[PROTO]
    print(f"=== Multi-clock ensemble | {title} (mean over folds, %) ===")
    print("time = time clock | motion = motion clock | mix = mixed clock | raw = raw keypoints (raw2, raw3 = seeds 2, 3)"
          " | a+b = softmax average")
    from eval_speed import UNIFORM
    groups = [("A: uniform tempo", "uniform", [f"{s}" for s in UNIFORM])] + \
             [(f"B: {p}", p, ["1.25", "1.5", "2.0"]) for p in ("fastslow", "slowfast", "random")]
    for title, warp, levels in groups:
        print(f"\n{title}")
        print(f"{'level':>8} " + " ".join(f"{c:>{w}}" for c in combos))
        for lv in levels:
            print(f"{lv:>8} " + " ".join(f"{st.mean(R[(c, warp, lv)].values()):{w}.2f}" if (c, warp, lv) in R
                                         else f"{'-':>{w}}" for c in combos))
    print("\nSummary (mean over folds)")
    print(f"{'':>22} " + " ".join(f"{c:>{w}}" for c in combos))

    def avg(c, pred):
        v = [st.mean(x.values()) for (cc, wp, lv), x in R.items() if cc == c and pred(wp, lv)]
        return st.mean(v) if v else float("nan")
    lines = [("original (1x)", lambda wp, lv: wp == "uniform" and lv == "1.0"),
             ("mean A", lambda wp, lv: wp == "uniform"),
             ("mean B", lambda wp, lv: wp != "uniform"),
             ("worst", None)]
    for name, pred in lines:
        if pred is None:
            vals = [min(st.mean(x.values()) for (cc, _, _), x in R.items() if cc == c) for c in combos]
        else:
            vals = [avg(c, pred) for c in combos]
        print(f"{name:>22} " + " ".join(f"{v:{w}.2f}" for v in vals))
    # paired t-test across folds
    try:
        sys.path.insert(0, ROOT)
        from run_splits import t_pvalue
    except Exception:  # noqa: BLE001
        t_pvalue = None
    import math
    print("\npaired t-test across folds | 1x = original clips, B = mean of B, worst = worst condition of each fold")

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
                print(f"  [{kind}] {a_} vs {b_}: not enough results")
                break
            d = [A[f] - B[f] for f in fs]
            md, sd = st.mean(d), st.stdev(d)
            t = md / (sd / math.sqrt(len(d))) if sd > 0 else float("inf")
            p = t_pvalue(t, len(d) - 1) if (t_pvalue and sd > 0) else float("nan")
            sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            print(f"  [{kind:5s}] {a_} vs {b_}: {md:+.2f} (SD {sd:.2f}) | wins {sum(x > 0 for x in d)}/{len(d)} folds "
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
