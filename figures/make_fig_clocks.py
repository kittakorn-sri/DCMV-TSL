"""
make_fig_clocks.py — รูปประกอบบทความ: นาฬิกาสองแบบกับเวกเตอร์การกระจัด K ช่วง
  (a) นาฬิกาตามเวลา: ความสูงของมือ + ขอบช่วงเท่ากัน + ลูกศร (dx, dy) ในกล่อง K ช่วง
  (b) นาฬิกาตามการเคลื่อนไหว: แบบเดียวกัน แต่ขอบช่วงถี่ตอนเคลื่อนไหว ห่างตอนค้างท่า
  (รูปจุด 54 จุดแยกไว้ใน make_fig_keypoints.py)

    python make_fig_clocks.py --npy data/TSL-ONE-Pose/07_06_0205.npy --formats pdf
ต้องมี make_fig_vectors.py อยู่ในโฟลเดอร์เดียวกัน
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.patches import FancyArrowPatch

from make_fig_vectors import fill_missing, boundaries, at, JOINTS

C_TRJ = "#333333"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", default="data/TSL-ONE-Pose/07_06_0205.npy")
    ap.add_argument("--mark_frame", type=int, default=-1, help="วาดเส้นประที่เฟรมนี้ (ค่าเริ่มต้น = ไม่วาด)")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--joint", default="auto", help="auto = ปลายนิ้วชี้ของมือที่เคลื่อนไหวมากกว่า | " + ",".join(JOINTS))
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--out", default="fig_clocks")
    ap.add_argument("--formats", default="pdf,png")
    a = ap.parse_args()

    if any("Inter" in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Inter"

    raw = np.load(a.npy).reshape(-1, 75, 2).astype(float)
    raw[..., 0] *= a.aspect
    A = fill_missing(raw)
    L, K = len(A), a.K
    mv = {s_: np.linalg.norm(np.diff(A[:, i], axis=0), axis=-1).sum() for s_, i in (("r", 16), ("l", 15))}
    side = max(mv, key=mv.get)
    if a.joint == "auto":
        a.joint = side + "index"
    j, jlab = JOINTS[a.joint]
    sw = np.median(np.linalg.norm(A[:, 11] - A[:, 12], axis=-1))
    # สีไล่ระดับเข้ม (ไม่มีสีเหลืองอ่อน) อ่านชัดบนพื้นขาวและเมื่อพิมพ์
    cmap = colors.LinearSegmentedColormap.from_list(
        "seg", ["#1b2a6b", "#2c6fbb", "#1a9c8c", "#5a9b2f", "#d17a00", "#b3261e"])
    norm = colors.Normalize(vmin=1, vmax=K)
    y = -(A[:, j, 1] - A[:, j, 1].max()) / sw

    rows = []
    for clock in ("time", "motion"):
        tb = boundaries(A, K, clock)
        Pk = at(A, tb)
        rows.append((clock, tb, (Pk[1:, j] - Pk[:-1, j]) / sw))
    vmax = np.percentile(np.concatenate([np.linalg.norm(v, axis=1) for *_, v in rows]), 85) + 1e-9

    fig = plt.figure(figsize=(10.5, 6.6))
    x0, wd = 0.07, 0.90
    for r, (clock, tb, v) in enumerate(rows):
        base = 0.50 - r * 0.49
        name = {"time": "(a) Time clock — equal-duration segments",
                "motion": "(b) Motion clock — equal arm-motion segments"}[clock]
        axc = fig.add_axes([x0, base + 0.22, wd, 0.20])
        axc.plot(np.arange(L), y, color=C_TRJ, lw=1.4)
        for k in range(K + 1):
            axc.axvline(tb[k], color="#bbbbbb", lw=0.7, zorder=0)
        if a.mark_frame >= 0:
            axc.axvline(a.mark_frame, color="#444444", lw=1.0, ls=(0, (3, 2)), zorder=1)
        axc.scatter(tb, np.interp(tb, np.arange(L), y), s=16, color="black", zorder=3)
        for k in range(K):
            axc.axvspan(tb[k], tb[k + 1], ymin=0, ymax=0.06, color=cmap(norm(k + 1)), lw=0)
        axc.set_xlim(-0.5, L - 0.5)
        axc.set_ylim(-0.02 * max(y.max(), 1e-3), y.max() * 1.12 + 1e-3)
        axc.tick_params(labelsize=8)
        axc.set_ylabel("hand height", fontsize=8.5)
        axc.text(1.005, 0.0, "frame", transform=axc.transAxes, fontsize=8, ha="left", va="center", color="#555555")
        for s_ in ("top", "right"):
            axc.spines[s_].set_visible(False)
        axc.set_title(name, fontsize=12, loc="left")
        # กล่องลูกศร K กล่อง
        gap = 0.006
        bw = (wd - gap * (K - 1)) / K
        for k in range(K):
            axb = fig.add_axes([x0 + k * (bw + gap), base + 0.045, bw, 0.10])
            c = cmap(norm(k + 1))
            d = v[k] / vmax * 0.38
            n_ = np.linalg.norm(d)
            if n_ > 0.45:
                d = d / n_ * 0.45
            d = np.array([d[0], -d[1]])
            if np.linalg.norm(d) < 0.05:
                axb.scatter(0, 0, s=14, color=c)
            else:
                axb.add_patch(FancyArrowPatch(tuple(-d / 2), tuple(d / 2), arrowstyle="-|>",
                                              mutation_scale=min(11, 5 + 16 * np.linalg.norm(d)),
                                              color=c, lw=2.0, shrinkA=0, shrinkB=0))
            axb.set_xlim(-0.5, 0.5); axb.set_ylim(-0.5, 0.5); axb.set_aspect("equal")
            axb.set_xticks([]); axb.set_yticks([])
            for s_ in axb.spines.values():
                s_.set_color("#dddddd")
            axb.set_xlabel(str(k + 1), fontsize=8, color="#666666", labelpad=3)
    fig.text(x0, -0.01, f"Arrows: displacement (dx, dy) of the {jlab} in each of the K = {K} segments "
             "(same scale in both rows; dot = almost no movement).\n"
             "Hand height in shoulder widths above its lowest point; black dots = segment boundaries.",
             fontsize=8.5, color="#444444", va="top")
    for ext in a.formats.split(","):
        fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight")
    print("saved", a.out)


if __name__ == "__main__":
    main()
