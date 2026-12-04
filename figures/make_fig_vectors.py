"""
make_fig_vectors.py - paper figure: K segment displacement vectors from a real clip
  (a) trajectory of the selected point (index fingertip of the more active hand) over the signer silhouette
  (b) time clock: hand height over time + equal-duration boundaries + (dx, dy) arrows of the 12 segments
  (c) motion clock: the same, with boundaries dense during motion and sparse during holds

    python make_fig_vectors.py --npy data/TSL-ONE-Pose/07_06_0205.npy --out fig_vectors
    python make_fig_vectors.py --npy ... --joint rwrist --K 12 --formats pdf
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Rectangle, FancyArrowPatch
from matplotlib import cm, colors

BODY = {"nose": 0, "leftEye": 2, "rightEye": 5, "leftEar": 7, "rightEar": 8, "leftShoulder": 11,
        "rightShoulder": 12, "leftElbow": 13, "rightElbow": 14, "leftWrist": 15, "rightWrist": 16}
BODY_EDGES = [("nose", "neck"), ("nose", "rightEye"), ("nose", "leftEye"), ("rightEye", "rightEar"),
              ("leftEye", "leftEar"), ("neck", "rightShoulder"), ("neck", "leftShoulder"),
              ("rightShoulder", "rightElbow"), ("leftShoulder", "leftElbow"), ("rightElbow", "rightWrist"),
              ("leftElbow", "leftWrist")]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
# points with arrows (indices into the 75 MediaPipe points; left hand = 33+, right hand = 54+)
JOINTS = {"rwrist": (16, "right wrist"), "lwrist": (15, "left wrist"), "rindex": (54 + 8, "right index tip"),
          "lindex": (33 + 8, "left index tip"), "rthumb": (54 + 4, "right thumb tip"), "lthumb": (33 + 4, "left thumb tip")}
ARM = [13, 14, 15, 16]          # elbows + wrists (same as _arm_idx in train_models.py)
C_SIL = "#e6e6e6"


def fill_missing(A):
    """Fill undetected points (=0) by linear interpolation in time"""
    A = A.copy()
    T = len(A)
    t = np.arange(T)
    miss = (A == 0).all(-1)
    for j in range(A.shape[1]):
        ok = ~miss[:, j]
        if ok.all() or not ok.any():
            continue
        for c in range(2):
            A[:, j, c] = np.interp(t, t[ok], A[ok, j, c])
    return A


def boundaries(A, K, clock):
    """Times (fractional frames) of the K+1 segment boundaries"""
    L = len(A)
    if clock == "time":
        return np.linspace(0, L - 1, K + 1)
    d = np.linalg.norm(A[1:, ARM] - A[:-1, ARM], axis=-1).sum(-1)
    s = np.r_[0, np.cumsum(d)]
    s = s / s[-1] if s[-1] > 1e-9 else np.linspace(0, 1, L)
    return np.interp(np.linspace(0, 1, K + 1), s, np.arange(L))


def at(A, t):
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, len(A) - 1)
    w = (t - lo)[:, None, None]
    return A[lo] * (1 - w) + A[hi] * w


def silhouette(ax, P, sw):
    b = {k: P[i] for k, i in BODY.items()}
    b["neck"] = (b["leftShoulder"] + b["rightShoulder"]) / 2

    def limb(p, q, w):
        d = q - p
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9) * w / 2
        ax.add_patch(Polygon([p + n, q + n, q - n, p - n], color=C_SIL, zorder=0, lw=0))
        for c in (p, q):
            ax.add_patch(Ellipse(c, w, w, color=C_SIL, zorder=0, lw=0))
    ls, rs = b["leftShoulder"], b["rightShoulder"]
    bottom = b["neck"][1] + 1.25 * sw
    ax.add_patch(Polygon([rs, ls, [ls[0], bottom], [rs[0], bottom]], color=C_SIL, zorder=0, lw=0))
    ew = np.linalg.norm(b["leftEar"] - b["rightEar"])
    head = (b["leftEar"] + b["rightEar"]) / 4 + b["nose"] / 2
    ax.add_patch(Rectangle((b["neck"][0] - 0.16 * sw, head[1]), 0.32 * sw, b["neck"][1] - head[1],
                           color=C_SIL, zorder=0, lw=0))
    ax.add_patch(Ellipse(head + [0, -0.12 * ew], ew * 1.25, ew * 1.6, color=C_SIL, zorder=0, lw=0))
    w = sw * 0.30
    for s, e, k in (("rightShoulder", "rightElbow", 1), ("rightElbow", "rightWrist", .85),
                    ("leftShoulder", "leftElbow", 1), ("leftElbow", "leftWrist", .85)):
        limb(b[s], b[e], w * k)
    for off in (33, 54):
        H = P[off:off + 21]
        ax.add_patch(Polygon(H[[0, 1, 5, 9, 13, 17]], color=C_SIL, zorder=0, lw=0))
        for i, j in HAND_EDGES:
            limb(H[i], H[j], sw * 0.12)
    for u, v in BODY_EDGES:
        ax.plot(*zip(b[u], b[v]), color="#b5b5b5", lw=1.0, zorder=1)
    return bottom, head, ew


def mini_pose(ax, P, cx, cy, scale, side, j, color_j):
    """Draw a small upper-body outline + the active hand at (cx, cy) (axis units)"""
    neck = (P[11] + P[12]) / 2
    T = lambda q: np.array([cx + (q[0] - neck[0]) * scale, cy - (q[1] - neck[1]) * scale])  # noqa: E731
    sw = np.linalg.norm(P[11] - P[12])
    ew = np.linalg.norm(P[7] - P[8])
    head = T((P[7] + P[8]) / 4 + P[0] / 2)
    ax.add_patch(Ellipse(head + [0, 0.12 * ew * scale], ew * 1.2 * scale, ew * 1.5 * scale,
                         color="#e6e6e6", zorder=1, lw=0))
    ls, rs = T(P[11]), T(P[12])
    ax.add_patch(Polygon([rs, ls, ls + [0, -0.55 * sw * scale], rs + [0, -0.55 * sw * scale]],
                         color="#e6e6e6", zorder=1, lw=0))
    for u, v in ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16)):
        ax.plot(*zip(T(P[u]), T(P[v])), color="#9a9a9a", lw=1.0, zorder=2, solid_capstyle="round")
    off = 54 if side == "r" else 33
    H = P[off:off + 21]
    for i, k in HAND_EDGES:
        ax.plot(*zip(T(H[i]), T(H[k])), color="#6b6b6b", lw=0.6, zorder=2)
    ax.scatter(*T(P[j]), s=14, color=color_j, edgecolor="black", linewidth=0.4, zorder=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", default="data/TSL-ONE-Pose/07_06_0205.npy")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--joint", default="auto", help="auto = index fingertip of the more active hand | or: " + ",".join(JOINTS))
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--out", default="fig_vectors")
    ap.add_argument("--formats", default="pdf,png")
    a = ap.parse_args()

    A = np.load(a.npy).reshape(-1, 75, 2).astype(float)
    A[..., 0] *= a.aspect
    A = fill_missing(A)
    L, K = len(A), a.K
    mv = {s_: np.linalg.norm(np.diff(A[:, i], axis=0), axis=-1).sum() for s_, i in (("r", 16), ("l", 15))}
    side = max(mv, key=mv.get)
    if a.joint == "auto":
        a.joint = side + "index"
    j, jlab = JOINTS[a.joint]
    sw = np.median(np.linalg.norm(A[:, 11] - A[:, 12], axis=-1))
    cmap = matplotlib.colormaps["viridis"]
    norm = colors.Normalize(vmin=1, vmax=K)
    C_TRJ = "#c0392b"
    y = -(A[:, j, 1] - A[:, j, 1].max()) / sw

    rows = []
    for clock in ("time", "motion"):
        tb = boundaries(A, K, clock)
        Pk = at(A, tb)
        rows.append((clock, tb, Pk, (Pk[1:, j] - Pk[:-1, j]) / sw))
    vmax = np.percentile(np.concatenate([np.linalg.norm(v, axis=1) for *_, v in rows]), 85) + 1e-9

    fig = plt.figure(figsize=(12, 5.8))
    for r, (clock, tb, Pk, v) in enumerate(rows):
        base = 0.50 - r * 0.48
        name = {"time": "(a) Time clock — equal-duration segments",
                "motion": "(b) Motion clock — equal arm-motion segments"}[clock]
        # hand height over time + boundaries
        axc = fig.add_axes([0.07, base + 0.36, 0.86, 0.09])
        axc.plot(np.arange(L), y, color=C_TRJ, lw=1.3)
        for k in range(K + 1):
            axc.axvline(tb[k], color="#cccccc", lw=0.7, zorder=0)
        axc.scatter(tb, np.interp(tb, np.arange(L), y), s=14, color="black", zorder=3)
        for k in range(K):
            axc.axvspan(tb[k], tb[k + 1], ymin=0, ymax=0.08, color=cmap(norm(k + 1)), lw=0)
        axc.set_xlim(-0.5, L - 0.5); axc.set_ylim(-0.05 * max(y.max(), 1e-3), y.max() * 1.15 + 1e-3)
        axc.tick_params(labelsize=7)
        axc.set_ylabel("hand\nheight", fontsize=7.5)
        axc.text(1.005, 0.0, "frame", transform=axc.transAxes, fontsize=7, ha="left", va="center", color="#555555")
        for s_ in ("top", "right"):
            axc.spines[s_].set_visible(False)
        axc.set_title(name, fontsize=10.5, loc="left")
        # row of poses at the boundaries (K+1 drawings) + arrows between them
        axp = fig.add_axes([0.07, base + 0.06, 0.86, 0.25])
        scale = 0.50 / sw
        for k in range(K + 1):
            mini_pose(axp, Pk[k], k, 0.62, scale, side, j, C_TRJ)
            fr = tb[k]
            axp.text(k, -0.42, f"f{fr:.0f}" if abs(fr - round(fr)) < 0.05 else f"f{fr:.1f}", ha="center",
                     fontsize=6.5, color="#666666")
        for k in range(K):
            cx = k + 0.5
            d = v[k] / vmax * 0.34
            n_ = np.linalg.norm(d)
            if n_ > 0.42:
                d = d / n_ * 0.42
            d = np.array([d[0], -d[1]])
            c = cmap(norm(k + 1))
            if np.linalg.norm(d) < 0.05:
                axp.scatter(cx, -0.08, s=12, color=c, zorder=3)
            else:
                axp.add_patch(FancyArrowPatch((cx - d[0] / 2, -0.08 - d[1] / 2), (cx + d[0] / 2, -0.08 + d[1] / 2),
                                              arrowstyle="-|>", mutation_scale=min(10, 4 + 16 * np.linalg.norm(d)),
                                              color=c, lw=1.8, shrinkA=0, shrinkB=0, zorder=3))
            axp.text(cx, -0.30, str(k + 1), ha="center", fontsize=6.5, color=c, fontweight="bold")
        axp.text(-0.62, 0.62, "pose at\nboundary", fontsize=7, ha="right", va="center", color="#444444")
        axp.text(-0.62, -0.08, "segment\nvector", fontsize=7, ha="right", va="center", color="#444444")
        axp.set_xlim(-0.5, K + 0.5); axp.set_ylim(-0.48, 1.32)
        axp.set_aspect("equal"); axp.axis("off")
    fig.text(0.07, 0.005, f"Poses are the interpolated skeletons at the K + 1 = {K + 1} segment boundaries "
             f"(f = frame); red dot = {jlab}. Arrows = its displacement (dx, dy) within each segment "
             "(same scale in both rows; dot = almost no movement).", fontsize=7.5, color="#444444")
    for ext in a.formats.split(","):
        fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight")
    print("saved", a.out)


if __name__ == "__main__":
    main()
