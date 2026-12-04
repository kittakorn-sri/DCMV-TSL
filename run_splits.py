"""
run_splits.py - signer-independent (signer 5-fold) and leave-one-region-out experiments

    cd ~/work/TSL-ONE
    python make_splits.py                                   # once (or build_splits_from_ids.py)
    python run_splits.py --dry_run                          # list the jobs
    nohup python run_splits.py --parallel 4 > splits.log 2>&1 &
    disown -a
    python run_splits.py --summary                          # summary + paired t-tests across folds (any time)

Other experiment stages (--stage):
    nohup python run_splits.py --stage norm --parallel 4 > splits_norm.log 2>&1 &   # choose the normalization
    python run_splits.py --stage norm --summary            # choose on VAL, then look at TEST
    nohup python run_splits.py --stage k --parallel 4 > splits_k.log 2>&1 &           # number of segments K
    nohup python run_splits.py --stage feat --parallel 4 > splits_feat.log 2>&1 &     # per-segment features
    nohup python run_splits.py --stage model --parallel 4 > splits_model.log 2>&1 &   # backbones for the vectors
    (stage classic: classical classifiers on CPU; their scripts are not part of this repository)
    nohup python run_splits.py --stage seeds --parallel 4 > splits_seeds.log 2>&1 &   # ensemble control (raw x3)
    nohup python run_splits.py --stage speed --parallel 4 > splits_speed.log 2>&1 &   # extra models for eval_speed.py

Every fold uses the same split for every method, so results can be paired across folds.
Jobs with existing results are skipped; if the queue stops, run the same command again to continue.
Each job's log is logs/split_<job name>.log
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
# each stage: (short name, variables for run_models.sh, resulting config name without _s<seed>, description)
STAGES = {
    # main stage: our method vs references (signer + region)
    "main": [
        ("mix", dict(G, MOTION_K=12, CLOCK_MIX=0.5, NORM="hwgat"), "tsl_gcn_transformer_mv12ma0.5_disp_pos_nhwgat",
         "K12 vectors, mixed clock"),
        ("raw", dict(G, NORM="hwgat"), "tsl_gcn_transformer_nhwgat", "raw keypoints"),
        ("time", dict(T12, NORM="hwgat"), _T + "_nhwgat", "K12 vectors, time clock"),
        ("spoter", dict(MODEL="spoter"), "tsl_spoter", "SPOTER"),
    ],
    # stage 1: normalization of our method (K12 time clock, signer 5-fold, chosen on val)
    "norm": [
        ("hwgat", dict(T12, NORM="hwgat"), _T + "_nhwgat", "HWGAT (original)"),
        ("bh", dict(T12, NORM="bh"), _T + "_nbh", "body-hand"),
        ("bh_norot", dict(T12, NORM="bh_norot"), _T + "_nbh_norot", "body-hand, no rotation"),
        ("bh_global", dict(T12, NORM="bh_global"), _T + "_nbh_global", "body-hand, no separate hand shape"),
        ("bh_sm3", dict(T12, NORM="bh", SMOOTH=3), _T + "_nbh_sm3", "body-hand + smoothing 3"),
    ],
    # stage 2: number of segments K (time clock, HWGAT normalization, signer 5-fold, chosen on val)
    "k": [(f"K{k}", dict(G, MOTION_K=k, SEGMENT="time", NORM="hwgat"),
           f"tsl_gcn_transformer_mv{k}t_disp_pos_nhwgat", f"K = {k} ({k * 54 * 4:,} values)") for k in (6, 8, 12, 16, 24)],
    # stage 3: per-segment features (K12 time clock, HWGAT normalization)
    "feat": [(f, dict(T12, NORM="hwgat", MOTION_FEAT=f), f"tsl_gcn_transformer_mv12t_{f}_nhwgat", d)
             for f, d in (("disp_pos", "(dx,dy)+position"), ("disp", "(dx,dy) only"),
                          ("disp_bone", "(dx,dy)+bone"), ("disp_pos_bone", "(dx,dy)+position+bone"))],
    # stage 4a: deep backbones for the vectors (K12 time clock, disp_pos, HWGAT normalization)
    "model": [(m, dict(MODEL=m, MOTION_K=12, SEGMENT="time", NORM="hwgat"), f"tsl_{m}_mv12t_disp_pos_nhwgat", d)
              for m, d in (("gcn_transformer", "GCN-Transformer"), ("gcn_transformer_s", "GCN-Transformer small"),
                           ("stgcn", "ST-GCN"), ("transformer", "Transformer encoder"), ("mlp", "MLP"))],
    # stage 4b: classical classifiers on CPU (separate scripts, not included; this stage only reads results)
    "classic": [(f"{m}_{fs}", None, f"tsl_classic_{m}_{ft}_nhwgat", f"{d} on {fd}")
                for fs, ft, fd in (("vec", "mv12t_disp_pos", "vectors"), ("frm", "frames12", "12-frame coordinates"))
                for m, d in (("rf", "Random Forest"), ("et", "Extra Trees"), ("lgbm", "LightGBM"), ("svm", "SVM"),
                             ("knn", "kNN"))],
    # final stage: (dx,dy)+bone vectors with full/small GCN-Transformer, both clocks (used in eval_ensemble.py)
    "final": [
        ("timeB", dict(T12, NORM="hwgat", MOTION_FEAT="disp_bone"), "tsl_gcn_transformer_mv12t_disp_bone_nhwgat",
         "time clock, bone (full)"),
        ("timeBs", dict(T12, MODEL="gcn_transformer_s", NORM="hwgat", MOTION_FEAT="disp_bone"),
         "tsl_gcn_transformer_s_mv12t_disp_bone_nhwgat", "time clock, bone (small)"),
        ("motionB", dict(G, MOTION_K=12, NORM="hwgat", MOTION_FEAT="disp_bone"),
         "tsl_gcn_transformer_mv12m_disp_bone_nhwgat", "motion clock, bone (full)"),
        ("motionBs", dict(MODEL="gcn_transformer_s", MOTION_K=12, NORM="hwgat", MOTION_FEAT="disp_bone"),
         "tsl_gcn_transformer_s_mv12m_disp_bone_nhwgat", "motion clock, bone (small)"),
    ],
    # baselines on the signer/region splits (raw keypoints, SPOTER normalization as on the official split)
    "baselines": [(m, dict(MODEL=m), f"tsl_{m}", d) for m, d in
                  (("lstm", "LSTM"), ("gru", "GRU"), ("pose_tgcn", "Pose-TGCN"), ("transformer", "Transformer"),
                   ("stgcn", "ST-GCN"), ("gcn_transformer", "GCN–Transformer (norm SPOTER)"))]
                 + [("spoter", dict(MODEL="spoter"), "tsl_spoter", "SPOTER")],
    # ensemble control: raw keypoints, seeds 2 and 3 (paired with seed 1 in eval_ensemble.py) -- default --seeds 2,3
    "seeds": [("raw", dict(G, NORM="hwgat"), "tsl_gcn_transformer_nhwgat", "raw keypoints")],
    # extra models for the speed tests (eval_speed.py): raw keypoints + speed augmentation, pure motion clock
    "speed": [
        ("raw_sa", dict(G, NORM="hwgat", SPEED_AUG=1.5), "tsl_gcn_transformer_nhwgat_sa1.5", "raw keypoints + speed augmentation"),
        ("motion", dict(G, MOTION_K=12, NORM="hwgat"), "tsl_gcn_transformer_mv12m_disp_pos_nhwgat",
         "K12 vectors, motion clock"),
        ("raw", dict(G, NORM="hwgat"), "tsl_gcn_transformer_nhwgat", "raw keypoints"),
        ("time", dict(T12, NORM="hwgat"), _T + "_nhwgat", "K12 vectors, time clock"),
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
        for f in PROTOCOLS[proto]:                 # ordered by fold -> complete pairs appear early
            for s in seeds:
                for short, env, _, _ in STAGES[stage]:
                    if env is None:                    # e.g. classic: run by another script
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
        print(f"{env['DATA']} not found - run python make_splits.py first", flush=True)
        return 1
    full_env = dict(os.environ, **{k: str(v) for k, v in env.items()})
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] start ({idx}/{total}) {name}", flush=True)
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call(["bash", os.path.join(ROOT, "run_models.sh")], cwd=ROOT, env=full_env,
                             stdout=f, stderr=subprocess.STDOUT)
    txt = open(log, encoding="utf-8", errors="ignore").read()
    m = re.search(r"TEST ACC ([0-9.]+) \| macro-F1 ([0-9.]+)", txt)
    status = "skipped (results exist)" if "=== skip" in txt else (
        f"test {float(m.group(1)) * 100:.2f}% F1 {float(m.group(2)):.4f}" if m else f"error (rc={rc}) see {log}")
    print(f"[{time.strftime('%H:%M:%S')}] done  ({idx}/{total}) {name} -> {status} [{(time.time() - t0) / 60:.1f} min]",
          flush=True)
    return 0 if (m or "=== skip" in txt) else (rc or 1)   # an error only if the job produced no TEST ACC


# ------------------------------ summary ------------------------------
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
    """res[proto][short][fold] = mean over seeds (%)"""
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
    print("Short names: " + " | ".join(f"{k} = {v}" for k, v in label.items()))
    for metric in metrics:
        res = load(stage, metric)
        if not res:
            print(f"no results yet for stage {stage}")
            return
        mname = {"best_val_acc": "VAL (used for selection)", "test_acc": "TEST", "test_macro_f1": "TEST macro-F1"}[metric]
        for proto in PROTOCOLS:
            if proto not in res or proto not in (protos or STAGE_PROTOCOLS[stage]):
                continue
            r = res[proto]
            title = "signer 5-fold" if proto == "signer" else "leave-one-region-out (fold = test region)"
            print(f"\n=== [{stage}] {title} | {mname} ===")
            w = max(9, max(len(x) for x in shorts) + 1)
            print(f"{'fold':>6} " + " ".join(f"{x:>{w}}" for x in shorts))
            for f in PROTOCOLS[proto]:
                print(f"{f:>6} " + " ".join(f"{r[x][f]:{w}.2f}" if f in r.get(x, {}) else f"{'-':>{w}}" for x in shorts))
            print(f"{'mean':>6} " + " ".join(f"{st.mean(r[x].values()):{w}.2f}" if r.get(x) else f"{'-':>{w}}"
                                              for x in shorts))
            print(f"{'SD':>6} " + " ".join(f"{st.stdev(r[x].values()):{w}.2f}" if len(r.get(x, {})) > 1
                                            else f"{'-':>{w}}" for x in shorts))
            print("paired t-test across folds | * p<0.05, ** p<0.01")
            for a_, b_ in STAGE_PAIRS[stage]:
                folds = sorted(set(r.get(a_, {})) & set(r.get(b_, {})))
                if len(folds) < 2:
                    print(f"  {label[a_]} vs {label[b_]}: not enough paired folds ({folds})")
                    continue
                d = [r[a_][f] - r[b_][f] for f in folds]
                n, md, sd = len(d), st.mean(d), st.stdev(d)
                t = md / (sd / math.sqrt(n)) if sd > 0 else float("inf")
                p = t_pvalue(t, n - 1) if sd > 0 else 0.0
                sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
                print(f"  {label[a_]} vs {label[b_]}: difference {md:+.2f} (SD {sd:.2f}) | wins {sum(x > 0 for x in d)}/{n} folds "
                      f"| t({n - 1}) = {t:.2f}, p = {p:.4f}{sig}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--stage", default="main", choices=list(STAGES), help="experiment stage: main | norm | k | feat | model | classic | seeds | final | baselines | speed")
    ap.add_argument("--protocols", default=None, help="signer,region (default per stage: main = both, norm = signer)")
    ap.add_argument("--seeds", default=None, help="e.g. 1 or 1,2,3 (default: 1 seed per fold; stage seeds = 2,3)")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--metric", default=None, choices=["test_acc", "test_macro_f1", "best_val_acc"],
                    help="default: show both val and test")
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
    print(f"=== split queue started {time.strftime('%F %T')} | {len(jobs)} jobs | {args.parallel} in parallel ===",
          flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futs = [ex.submit(run_job, j, i, len(jobs)) for i, j in enumerate(jobs, 1)]
        fails = sum(1 for f in as_completed(futs) if f.result() != 0)
    print(f"\n=== queue finished {time.strftime('%F %T')} | {(time.time() - t0) / 3600:.1f} h | {fails} errors ===")
    summary(args.stage, metrics)


if __name__ == "__main__":
    sys.exit(main())
