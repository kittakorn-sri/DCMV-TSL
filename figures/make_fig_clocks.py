"""
make_fig_clocks.py - paper figure: the two clocks with K segment displacement vectors, two files of equal size (half-page subfigures)
  <out>_time   : time clock: hand height + equal-duration boundaries + (dx, dy) arrows of the K segments in a strip above the curve
  <out>_motion : motion clock: boundaries are dense during motion and sparse during holds
  Arrows use the same scale in both files; no titles in the figure (LaTeX adds them)

    python make_fig_clocks.py --npy data/TSL-ONE-Pose/07_06_0205.npy --formats pdf
Requires make_fig_vectors.py in the same folder.
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager, transforms
from matplotlib.patches import FancyArrowPatch

from make_fig_vectors import fill_missing, boundaries, at, JOINTS

C_TRJ = "#333333"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", default="data/TSL-ONE-Pose/07_06_0205.npy")
    ap.add_argument("--mark_frame", type=int, default=-1, help="draw a dashed line at this frame (default: none)")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--joint", default="auto", help="auto = index fingertip of the more active hand | " + ",".join(JOINTS))
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--out", default="fig_clocks")
    ap.add_argument("--formats", default="pdf,png")
    ap.add_argument("--width", type=float, default=3.4, help="width of each figure (inches), about half a page")
    ap.add_argument("--height", type=float, default=2.0)
    ap.add_argument("--arrow_pt", type=float, default=20, help="maximum arrow length (pt)")
    ap.add_argument("--fs", type=float, default=1.2, help="font size factor")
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
    # dark color ramp (no light yellow), readable on white and in print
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

    # two files of equal size (half-page subfigures): <out>_time, <out>_motion
    #   one axes: bottom = hand height + boundaries, top = (dx, dy) arrow of each segment at its center, no boxes or numbers
    FS = a.fs
    LMAX = a.arrow_pt                                  # maximum arrow length (pt)
    ytop = y.max()
    for clock, tb, v in rows:
        fig = plt.figure(figsize=(a.width, a.height))
        axc = fig.add_axes([0.14, 0.20, 0.83, 0.77])
        y_lo = -0.02 * max(ytop, 1e-3)
        y_curve = ytop * 1.03                          # top of the curve area
        y_hi = ytop * 1.36                             # arrow strip above the curve (close to it)
        frac = (y_curve - y_lo) / (y_hi - y_lo)
        axc.plot(np.arange(L), y, color=C_TRJ, lw=1.3)
        for k in range(K + 1):
            axc.axvline(tb[k], ymax=frac, color="#bbbbbb", lw=0.6, zorder=0)
        if a.mark_frame >= 0:
            axc.axvline(a.mark_frame, ymax=frac, color="#444444", lw=1.0, ls=(0, (3, 2)), zorder=1)
        axc.scatter(tb, np.interp(tb, np.arange(L), y), s=10, color="black", zorder=3)
        for k in range(K):
            axc.axvspan(tb[k], tb[k + 1], ymin=0, ymax=0.045, color=cmap(norm(k + 1)), lw=0)
        axc.set_xlim(-0.5, L - 0.5)
        axc.set_ylim(y_lo, y_hi)
        yt = [t for t in axc.get_yticks() if 0 <= t <= y_curve]
        axc.set_yticks(yt)
        axc.spines["left"].set_bounds(y_lo, y_curve)
        axc.tick_params(labelsize=6.5 * FS, length=2, pad=1.5)
        axc.set_ylabel("hand height", fontsize=7 * FS, labelpad=2, y=frac / 2)
        axc.set_xlabel("frame", fontsize=7 * FS, labelpad=1)
        for s_ in ("top", "right"):
            axc.spines[s_].set_visible(False)
        # arrows in the top strip: centered on each segment, length in pt (same scale in both files)
        y_arr = ytop * 1.19
        for k in range(K):
            col = cmap(norm(k + 1))
            cx = (tb[k] + tb[k + 1]) / 2
            d = v[k] / vmax * LMAX * 0.8
            n_ = np.linalg.norm(d)
            if n_ > LMAX:
                d = d / n_ * LMAX
            d = np.array([d[0], -d[1]])               # image y points down -> flip so that up is up
            if np.linalg.norm(d) < 2.0:
                axc.scatter(cx, y_arr, s=8, color=col, zorder=4)
                continue
            tA = transforms.offset_copy(axc.transData, fig=fig, x=-d[0] / 2, y=-d[1] / 2, units="points")
            tB = transforms.offset_copy(axc.transData, fig=fig, x=d[0] / 2, y=d[1] / 2, units="points")
            axc.annotate("", xy=(cx, y_arr), xycoords=tB, xytext=(cx, y_arr), textcoords=tA,
                         arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, shrinkA=0, shrinkB=0,
                                         mutation_scale=min(8, 3.5 + 0.25 * np.linalg.norm(d))),
                         zorder=4)
        for ext in a.formats.split(","):
            fig.savefig(f"{a.out}_{clock}.{ext}", dpi=300)
        plt.close(fig)
    print(f"saved {a.out}_time, {a.out}_motion  (arrows: {jlab}, same scale in both)")


if __name__ == "__main__":
    main()
