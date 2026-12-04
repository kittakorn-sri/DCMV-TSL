"""
analyze_motion.py
วิเคราะห์ว่าควรแทนการเคลื่อนที่ของแต่ละจุดด้วยเวกเตอร์กี่อัน (K) บน TSL-ONE-S

แนวคิด: แบ่งคลิปเป็น K ช่วงด้วย "นาฬิกาการเคลื่อนไหว" (motion clock) ร่วมกันทุกจุด
         = ระยะสะสมที่แขน/มือทั้งสองข้างเคลื่อนที่  แล้วแทนแต่ละช่วงด้วยเวกเตอร์การกระจัด
         เทียบกับการแบ่งช่วงตามเวลาเท่า ๆ กัน (time clock)

วิเคราะห์ 3 อย่าง:
  A) ความคลาดเคลื่อนของการประมาณเส้นทางด้วยเส้นตรง K ท่อน (reconstruction error) เทียบ K
  B) จำนวนท่อนการเคลื่อนที่ของข้อมือด้วย Ramer-Douglas-Peucker (RDP)
  C) ความสามารถแยกคำ: ระยะภายในคำเดียวกัน (ต่างผู้แสดง) / ระยะระหว่างคำ  (ยิ่งต่ำยิ่งดี)

ใช้ CPU อย่างเดียว:
    python analyze_motion.py --json data/tsl_one_s_dataset.json \
        --labels data/tsl_one_s_id_to_label.json --npy_dir data/TSL-ONE-Pose --out analysis_motion
"""
import argparse
import json
import os

import numpy as np

# ดัชนีใน .npy (75 จุด): ลำตัว 0-32 (BlazePose), มือซ้าย 33-53, มือขวา 54-74
L_SH, R_SH = 11, 12
ARM = [13, 14, 15, 16]                       # ศอกซ้าย/ขวา, ข้อมือซ้าย/ขวา
L_WRIST, R_WRIST = 15, 16
TIPS = [0, 4, 8, 12, 16, 20]                 # ข้อมือ + ปลายนิ้ว 5 นิ้วของมือ
JOINTS = ARM + [33 + i for i in TIPS] + [54 + i for i in TIPS]  # จุดที่ใช้วิเคราะห์ (16 จุด)
K_LIST = [2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32]


def load_clip(path):
    p = np.load(path).reshape(-1, 75, 2).astype(np.float64)
    # มือที่ตรวจไม่เจอ (=0) -> เติมจากเฟรมใกล้สุด เพื่อไม่ให้เกิดการกระโดดปลอม
    for off in (33, 54):
        hand = p[:, off:off + 21]
        ok = ~(hand == 0).all(axis=(1, 2))
        if ok.any():
            idx = np.where(ok)[0]
            nearest = idx[np.abs(np.arange(len(p))[:, None] - idx[None]).argmin(1)]
            p[:, off:off + 21] = hand[nearest]
        else:
            p[:, off:off + 21] = np.nan                         # ไม่มีมือข้างนี้ทั้งคลิป
    sw = np.nanmedian(np.linalg.norm(p[:, L_SH] - p[:, R_SH], axis=1))
    return p / (sw if sw > 1e-6 else 1.0)                       # หน่วย = ความกว้างไหล่


def motion_clock(p):
    """ระยะสะสมการเคลื่อนที่ของแขนทั้งสองข้าง ปรับเป็น 0..1 (ถ้าแทบไม่ขยับ -> ใช้เวลาแทน)"""
    d = np.linalg.norm(np.diff(p[:, ARM], axis=0), axis=2).sum(1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] < 1e-6:
        return np.linspace(0, 1, len(p)), True
    return s / s[-1], False


def time_clock(p):
    return np.linspace(0, 1, len(p))


def segment_points(p, clock, K):
    """ตำแหน่งของทุกจุดที่ขอบช่วง k/K (k=0..K) ตามนาฬิกาที่กำหนด -> (K+1, V, 2)"""
    u = np.linspace(0, 1, K + 1)
    t = np.interp(u, clock, np.arange(len(p)))                 # เวลา (เศษส่วนเฟรม) ที่ขอบช่วง
    lo = np.floor(t).astype(int).clip(0, len(p) - 1)
    hi = np.minimum(lo + 1, len(p) - 1)
    w = (t - lo)[:, None, None]
    return p[lo] * (1 - w) + p[hi] * w


def recon_error(p, clock, K, joints):
    """ประมาณเส้นทางด้วย K ท่อนตาม clock แล้ววัดระยะเฉลี่ยจากเส้นทางจริง"""
    P = segment_points(p[:, joints], clock, K)                  # (K+1, J, 2)
    u = np.linspace(0, 1, K + 1)
    seg = np.clip(np.searchsorted(u, clock, side="right") - 1, 0, K - 1)
    frac = ((clock - u[seg]) / (u[seg + 1] - u[seg]))[:, None, None]
    rec = P[seg] * (1 - frac) + P[seg + 1] * frac               # จุดบนเส้นตรงที่ตำแหน่งนาฬิกาเดียวกัน
    err = np.linalg.norm(rec - p[:, joints], axis=2)            # (T, J)
    return np.nanmean(err)


def rdp(points, eps):
    """Ramer-Douglas-Peucker: คืนดัชนีจุดหักมุมของเส้นทาง"""
    if len(points) < 3:
        return [0, len(points) - 1]
    a, b = points[0], points[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    if n < 1e-9:
        dist = np.linalg.norm(points - a, axis=1)
    else:
        dist = np.abs(ab[0] * (points[:, 1] - a[1]) - ab[1] * (points[:, 0] - a[0])) / n
    i = int(np.argmax(dist))
    if dist[i] > eps:
        left = rdp(points[: i + 1], eps)
        right = rdp(points[i:], eps)
        return left[:-1] + [x + i for x in right]
    return [0, len(points) - 1]


def separability(feats, labels):
    """(ระยะเฉลี่ยภายในคำเดียวกัน) / (ระยะเฉลี่ยระหว่างจุดศูนย์กลางของคำ) — ยิ่งต่ำยิ่งแยกคำได้ดี"""
    X = np.nan_to_num(np.stack(feats))
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    labels = np.array(labels)
    within, cents = [], []
    for g in np.unique(labels):
        Xi = X[labels == g]
        cents.append(Xi.mean(0))
        if len(Xi) > 1:
            D = np.linalg.norm(Xi[:, None] - Xi[None], axis=2)
            within.append(D[np.triu_indices(len(Xi), 1)].mean())
    C = np.stack(cents)
    if len(C) < 2 or not within:
        return float("nan")
    Dc = np.linalg.norm(C[:, None] - C[None], axis=2)
    return float(np.mean(within) / Dc[np.triu_indices(len(C), 1)].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--npy_dir", required=True)
    ap.add_argument("--out", default="analysis_motion")
    ap.add_argument("--rdp_eps", type=float, default=0.15, help="เกณฑ์ RDP หน่วยความกว้างไหล่")
    ap.add_argument("--max_clips", type=int, default=0, help="จำกัดจำนวนคลิป (0 = ทั้งหมด)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = json.load(open(args.json, encoding="utf-8"))
    items = [(i["video_id"], g["gloss"]) for g in data for i in g["instances"]]
    items = [(v, g) for v, g in items if os.path.exists(os.path.join(args.npy_dir, v + ".npy"))]
    if args.max_clips:
        items = items[: args.max_clips]
    print(f"คลิปที่วิเคราะห์: {len(items)}", flush=True)

    err = {c: {K: [] for K in K_LIST} for c in ("time", "motion")}
    feats = {c: {K: [] for K in K_LIST} for c in ("time", "motion")}
    labels, rdp_rows, static = [], [], 0
    for n, (vid, gloss) in enumerate(items):
        p = load_clip(os.path.join(args.npy_dir, vid + ".npy"))
        clocks = {"time": time_clock(p)}
        clocks["motion"], is_static = motion_clock(p)
        static += is_static
        for c, clk in clocks.items():
            for K in K_LIST:
                err[c][K].append(recon_error(p, clk, K, JOINTS))
                P = segment_points(p[:, JOINTS], clk, K)
                feats[c][K].append((P[1:] - P[:-1]).ravel())   # เวกเตอร์การกระจัด K ท่อน
        labels.append(gloss)
        segs = [len(rdp(p[:, w], args.rdp_eps)) - 1 for w in (L_WRIST, R_WRIST)]
        path_len = [np.linalg.norm(np.diff(p[:, w], axis=0), axis=1).sum() for w in (L_WRIST, R_WRIST)]
        rdp_rows.append((vid, gloss, len(p), segs[0], segs[1], path_len[0], path_len[1]))
        if (n + 1) % 500 == 0:
            print(f"  ... {n + 1}/{len(items)}", flush=True)

    # ---------- A + C: ตารางเทียบ K ----------
    rows = []
    for K in K_LIST:
        r = {"K": K, "feature_values": K * len(JOINTS) * 2}
        for c in ("time", "motion"):
            e = np.array(err[c][K])
            r[f"{c}_err_median"] = np.nanmedian(e)
            r[f"{c}_err_p95"] = np.nanpercentile(e, 95)
            r[f"{c}_separability"] = separability(feats[c][K], labels)
        rows.append(r)
    keys = list(rows[0].keys())
    with open(os.path.join(args.out, "k_analysis.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.5f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    with open(os.path.join(args.out, "rdp_segments.csv"), "w", encoding="utf-8") as f:
        f.write("video_id,gloss,frames,left_wrist_segments,right_wrist_segments,left_path,right_path\n")
        for r in rdp_rows:
            f.write(",".join(str(x) if not isinstance(x, float) else f"{x:.4f}" for x in r) + "\n")

    # ---------- สรุป ----------
    print("\n=== A/C: เทียบจำนวนเวกเตอร์ K (หน่วยความคลาดเคลื่อน = ความกว้างไหล่) ===")
    print(f"{'K':>3} {'ค่า/คลิป':>8} | {'time p50':>8} {'time p95':>8} {'sep':>6} | "
          f"{'motion p50':>10} {'motion p95':>10} {'sep':>6}")
    for r in rows:
        print(f"{r['K']:>3} {r['feature_values']:>8} | {r['time_err_median']:8.4f} {r['time_err_p95']:8.4f} "
              f"{r['time_separability']:6.3f} | {r['motion_err_median']:10.4f} {r['motion_err_p95']:10.4f} "
              f"{r['motion_separability']:6.3f}")

    e_m = np.array([r["motion_err_p95"] for r in rows])
    gain = (e_m[0] - e_m) / max(e_m[0] - e_m[-1], 1e-9)          # สัดส่วนที่ลดความคลาดเคลื่อนได้
    k90 = K_LIST[int(np.argmax(gain >= 0.9))]
    sep_m = np.array([r["motion_separability"] for r in rows])
    k_sep = K_LIST[int(np.nanargmin(sep_m))] if np.isfinite(sep_m).any() else None
    segs = np.array([max(r[3], r[4]) for r in rdp_rows])
    print(f"\nK ที่ลดความคลาดเคลื่อน (p95) ได้ 90% ของทั้งหมด (จุดหักศอก): K = {k90}")
    print(f"K ที่แยกคำได้ดีที่สุด (separability ต่ำสุด, motion clock): K = {k_sep}")
    print(f"\n=== B: จำนวนท่อนการเคลื่อนที่ของข้อมือ (RDP, eps={args.rdp_eps}) ===")
    print(f"มัธยฐาน {np.median(segs):.0f} | เฉลี่ย {segs.mean():.2f} | p90 {np.percentile(segs, 90):.0f} | "
          f"สูงสุด {segs.max()}")
    for k in range(1, 7):
        print(f"  {k}{'+' if k == 6 else ' '} ท่อน: {((segs >= k) if k == 6 else (segs == k)).mean() * 100:5.1f}%")
    print(f"คลิปที่แทบไม่ขยับแขน (ใช้ time clock แทน): {static}")

    # ---------- กราฟ ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        for c, mk in (("time", "o--"), ("motion", "s-")):
            ax[0].plot(K_LIST, [r[f"{c}_err_median"] for r in rows], mk, label=f"{c} clock (median)")
            ax[0].plot(K_LIST, [r[f"{c}_err_p95"] for r in rows], mk, alpha=0.4, label=f"{c} clock (p95)")
            ax[2].plot(K_LIST, [r[f"{c}_separability"] for r in rows], mk, label=f"{c} clock")
        ax[0].axvline(k90, color="gray", lw=0.8, ls=":")
        ax[0].set(xlabel="K (vectors per joint)", ylabel="Reconstruction error (shoulder widths)",
                  title="A. Trajectory approximation error")
        ax[0].legend(fontsize=8)
        ax[1].hist(segs, bins=np.arange(0.5, segs.max() + 1.5), rwidth=0.85)
        ax[1].set(xlabel="Movement segments (RDP)", ylabel="Clips", title="B. Wrist movement segments")
        ax[2].set(xlabel="K", ylabel="Within-gloss / between-gloss distance", title="C. Gloss separability (lower = better)")
        ax[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "k_analysis.png"), dpi=150)
        print(f"\nกราฟ: {os.path.join(args.out, 'k_analysis.png')}")
    except ImportError:
        print("ไม่มี matplotlib — ข้ามการวาดกราฟ")
    print(f"ตาราง: {os.path.join(args.out, 'k_analysis.csv')}, {os.path.join(args.out, 'rdp_segments.csv')}")


if __name__ == "__main__":
    main()
