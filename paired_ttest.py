"""
paired_ttest.py - compare two configurations with a paired t-test over the same seeds (seeds 1-5)

    cd ~/work/TSL-ONE
    python paired_ttest.py                       # main comparisons defined in DEFAULT_PAIRS
    python paired_ttest.py --list                # configurations with results
    python paired_ttest.py --a tsl_gcn_transformer_mv12ma0.5_disp_pos --b tsl_gcn_transformer
    python paired_ttest.py --metric val_acc      # use validation instead of test accuracy

Each seed uses the same split and the same initial weights, so results can be paired.
Reports: mean difference, SD of the difference, number of seeds won, paired t-test, Wilcoxon signed-rank.
Note: with 5 seeds the two-sided Wilcoxon test cannot give p < 0.0625 (never < 0.05); it is supplementary only.
"""
import argparse
import glob
import json
import math
import os
import re
import statistics as st

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS = [1, 2, 3, 4, 5]

G = "tsl_gcn_transformer"
DEFAULT_PAIRS = [
    # (A = method of interest, B = reference, description)
    (f"{G}_mv12ma0.5_disp_pos", f"{G}_mv12m_disp_pos", "K12: mixed clock vs pure motion clock (holds)"),
    (f"{G}_mv16ma0.5_disp_pos", f"{G}_mv16m_disp_pos", "K16: mixed clock vs pure motion clock (holds)"),
    (f"{G}_mv12ma0.5_disp_pos", f"{G}_mv12t_disp_pos", "K12: mixed clock vs time clock"),
    (f"{G}_mv16ma0.5_disp_pos", f"{G}_mv16t_disp_pos", "K16: mixed clock vs time clock"),
    (f"{G}_mv12ma0.5_disp_pos", G, "K12 mixed clock vs raw keypoints"),
    (f"{G}_mv16ma0.5_disp_pos", G, "K16 mixed clock vs raw keypoints"),
    (f"{G}_mv12ma0.5_disp_pos_nhwgat", f"{G}_nhwgat", "[norm=hwgat] K12 mixed clock vs raw keypoints"),
    (f"{G}_mv16ma0.5_disp_pos_nhwgat", f"{G}_nhwgat", "[norm=hwgat] K16 mixed clock vs raw keypoints"),
    (f"{G}_nhwgat", G, "raw keypoints: norm=hwgat vs norm=frame"),
    (G, "tsl_spoter", "GCN-Transformer vs SPOTER"),
]


def load():
    data = {}
    for f in glob.glob(os.path.join(ROOT, "spoter", "out-checkpoints", "*", "summary.json")):
        s = json.load(open(f, encoding="utf-8")).get("summary", {})
        m = re.match(r"(.*)_s(\d+)(.*)$", s.get("experiment", ""))
        if not m or "test_acc" not in s:
            continue
        cfg, seed = m.group(1) + m.group(3), int(m.group(2))
        if seed in SEEDS:
            data.setdefault(cfg, {})[seed] = s
    return data


def t_sf(t, df):
    """P(T > t) of the t-distribution (scipy if available, otherwise a numerical incomplete beta)"""
    try:
        from scipy import stats
        return float(stats.t.sf(t, df))
    except ImportError:
        x = df / (df + t * t)
        # regularized incomplete beta I_x(df/2, 1/2) by continued fraction (Numerical Recipes)
        a, b = df / 2, 0.5
        lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x)) / a
        f, c, d = 1.0, 1.0, 0.0
        for i in range(200):
            m = i // 2
            num = 1.0 if i == 0 else (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)) if i % 2 == 0
                                      else -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1)))
            d = 1 + num * d; d = 1 / d if abs(d) > 1e-30 else 1e30
            c = 1 + num / c if abs(c) > 1e-30 else 1e30
            f *= c * d
            if abs(1 - c * d) < 1e-10:
                break
        ib = front * (f - 1)
        return 0.5 * ib if t > 0 else 1 - 0.5 * ib


def wilcoxon_p(diffs):
    try:
        from scipy import stats
        if all(d == 0 for d in diffs):
            return 1.0
        return float(stats.wilcoxon(diffs).pvalue)
    except Exception:  # noqa: BLE001
        return float("nan")


def compare(data, a, b, metric, label=""):
    if a not in data or b not in data:
        miss = [c for c in (a, b) if c not in data]
        print(f"- {label or a + ' vs ' + b}: no results yet for {', '.join(miss)}")
        return
    seeds = sorted(set(data[a]) & set(data[b]))
    if len(seeds) < 2:
        print(f"- {label}: only seeds {seeds} can be paired (at least 2 needed)")
        return
    xa = [data[a][s][metric] * (100 if metric.endswith("acc") else 1) for s in seeds]
    xb = [data[b][s][metric] * (100 if metric.endswith("acc") else 1) for s in seeds]
    d = [p - q for p, q in zip(xa, xb)]
    n, md = len(d), st.mean(d)
    sd = st.stdev(d)
    if sd == 0:
        t, p = float("inf") if md else 0.0, 0.0 if md else 1.0
    else:
        t = md / (sd / math.sqrt(n))
        p = 2 * t_sf(abs(t), n - 1)
    wins = sum(x > 0 for x in d)
    unit = " points" if metric.endswith("acc") else ""
    sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
    print(f"- {label or a + ' vs ' + b}")
    print(f"    A = {a}: {st.mean(xa):.2f} | B = {b}: {st.mean(xb):.2f} | n = {n} seed {seeds}")
    print(f"    difference A-B = {md:+.2f}{unit} (SD {sd:.2f}) | A wins {wins}/{n} seeds | "
          f"paired t({n - 1}) = {t:.2f}, p = {p:.4f}{sig} | Wilcoxon p = {wilcoxon_p(d):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--metric", default="test_acc", choices=["test_acc", "test_macro_f1", "best_val_acc"])
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    data = load()
    if args.list:
        for c in sorted(data):
            print(f"{c:55s} seeds {sorted(data[c])}")
        return
    print(f"=== paired t-test ({args.metric}) | * p<0.05, ** p<0.01 ===")
    if args.a and args.b:
        compare(data, args.a, args.b, args.metric)
    else:
        for a, b, label in DEFAULT_PAIRS:
            compare(data, a, b, args.metric, label)


if __name__ == "__main__":
    main()
