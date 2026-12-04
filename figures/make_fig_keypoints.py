"""
make_fig_keypoints.py - paper figure: person silhouette + the 54 keypoints used (body 12 + hands 2 x 21)
    python make_fig_keypoints.py --npy data/TSL-ONE-Pose/01_01_0002.npy --frame 20 --out fig_keypoints
    python make_fig_keypoints.py --random 10 --formats pdf                       # random frames from the .npy files
    python make_fig_keypoints.py --csv data/csv/tsl_train.csv --random 10 --formats pdf   # random clips from a training CSV
Writes .png (300 dpi), .pdf and .svg files from real dataset coordinates (no images of people).
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Rectangle, ConnectionPatch

BODY = {"nose": 0, "leftEye": 2, "rightEye": 5, "leftEar": 7, "rightEar": 8, "leftShoulder": 11,
        "rightShoulder": 12, "leftElbow": 13, "rightElbow": 14, "leftWrist": 15, "rightWrist": 16}
BODY_EDGES = [("nose", "neck"), ("nose", "rightEye"), ("nose", "leftEye"), ("rightEye", "rightEar"),
              ("leftEye", "leftEar"), ("neck", "rightShoulder"), ("neck", "leftShoulder"),
              ("rightShoulder", "rightElbow"), ("leftShoulder", "leftElbow"), ("rightElbow", "rightWrist"),
              ("leftElbow", "leftWrist")]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
C_BODY, C_L, C_R, C_SIL = "#2b6cb0", "#dd6b20", "#2f855a", "#e2e2e2"


C_SKIN, C_EDGE, C_HAIR, C_SHIRT, C_SLEEVE = "#efe9e4", "#b9b2ab", "#a39d97", "#d3d8df", "#dce0e6"


def _taper(p, q, w1, w2, n=14):
    """Tapered limb/finger shape: width w1 at p, width w2 at q, rounded ends"""
    d = q - p
    L = np.linalg.norm(d) + 1e-9
    u, nrm = d / L, np.array([-d[1], d[0]]) / L
    a0 = np.arctan2(nrm[1], nrm[0])
    cap_q = [q + w2 / 2 * np.array([np.cos(a0 - t), np.sin(a0 - t)]) for t in np.linspace(0, np.pi, n)]
    cap_p = [p + w1 / 2 * np.array([np.cos(a0 + np.pi - t), np.sin(a0 + np.pi - t)]) for t in np.linspace(0, np.pi, n)]
    return np.array(cap_q + cap_p)


def _ellipse_pts(c, w, h, n=60):
    t = np.linspace(0, 2 * np.pi, n)
    return np.c_[c[0] + w / 2 * np.cos(t), c[1] + h / 2 * np.sin(t)]


def _bezier(p0, p1, p2, n=16):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def _bezier3(p0, p1, p2, p3, n=20):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def _head_outline(c, hw, hh):
    """Face outline: round skull on top, cheekbones, then a jaw tapering to the chin (not an ellipse)"""
    a, H = hw / 2, hh
    P = lambda x, y: np.array([x * a, y * H])  # noqa: E731
    right = np.r_[_bezier3(P(0, -0.50), P(0.58, -0.50), P(1.00, -0.33), P(1.00, -0.06)),      # skull
                  _bezier3(P(1.00, -0.06), P(1.00, 0.06), P(0.96, 0.16), P(0.90, 0.24))[1:],  # cheek
                  _bezier3(P(0.90, 0.24), P(0.82, 0.36), P(0.62, 0.45), P(0.38, 0.48))[1:],   # jaw
                  _bezier3(P(0.38, 0.48), P(0.24, 0.51), P(0.10, 0.51), P(0.00, 0.51))[1:]]   # chin
    left = right[::-1] * np.array([-1, 1])
    return np.r_[right, left[1:-1]] + c


def draw_person(ax, P, b, LH, RH, sw):
    """Draw a smooth silhouette: head, neck, rounded shoulders, shirt, tapered arms, hands and fingers from the real points.
    Thick outlines are drawn first and filled over, giving a single outer contour."""
    up = np.array([0, -1.0])                        # image coordinates: y points down
    n_ = b["neck"]
    ew = np.linalg.norm(b["leftEar"] - b["rightEar"])
    ew = max(ew, 0.38 * sw)
    hw = float(np.clip(ew * 1.10, 0.38 * sw, 0.48 * sw))
    hh = hw * 1.32
    head_c = (b["leftEye"] + b["rightEye"]) / 2 + np.array([0, 0.02 * hh])
    bottom = n_[1] + 1.00 * sw
    sh = sorted([b["leftShoulder"], b["rightShoulder"]], key=lambda q: q[0])   # image left, image right
    nw = 0.50 * ew

    # torso (shirt): neck -> curved trapezius -> rounded shoulder -> sides tapering to the waist
    def side(s, sgn):
        top = np.array([n_[0] + sgn * nw * 0.55, n_[1] - 0.20 * sw])
        shoulder_top = s + np.array([sgn * 0.02 * sw, -0.11 * sw])
        trap = _bezier(top, np.array([top[0] + sgn * 0.05 * sw, s[1] - 0.10 * sw]), shoulder_top)
        arm_pit = np.array([s[0] - sgn * 0.04 * sw, s[1] + 0.32 * sw])          # armpit: slightly inside the shoulder
        delt = _bezier3(shoulder_top, s + np.array([sgn * 0.20 * sw, -0.02 * sw]),
                        arm_pit + np.array([sgn * 0.01 * sw, -0.14 * sw]), arm_pit)
        hip = np.array([s[0] - sgn * 0.13 * sw, bottom])                          # torso tapers smoothly to the waist
        flank = _bezier3(arm_pit, arm_pit + np.array([-sgn * 0.01 * sw, 0.35 * sw]),
                         hip + np.array([sgn * 0.01 * sw, -0.35 * sw]), hip)[1:]
        return np.r_[trap, delt, flank]
    left, right = side(sh[0], -1), side(sh[1], +1)
    torso = np.r_[left, right[::-1]]

    # arms: upper arm wider than forearm
    arms = []                                        # long sleeves: [upper arm, forearm] per side (right, left)
    for s_, e_, w_ in (("rightShoulder", "rightElbow", "rightWrist"), ("leftShoulder", "leftElbow", "leftWrist")):
        arms.append([_taper(b[s_], b[e_], 0.30 * sw, 0.22 * sw), _taper(b[e_], b[w_], 0.22 * sw, 0.16 * sw)])

    # hands: palm + tapered fingers following the real points
    hands = {}                                       # side -> (wrist, [palm + fingers])
    for key, H, wr, el in (("right", RH, b["rightWrist"], b["rightElbow"]), ("left", LH, b["leftWrist"], b["leftElbow"])):
        if not (H != 0).any():
            continue
        hs = np.linalg.norm(H[9] - H[0]) + 1e-9
        wrist = _taper(wr + (el - wr) * 0.12, H[0], 0.13 * sw, 0.50 * hs)
        hand = []
        palm = H[[0, 1, 2, 5, 9, 13, 17]]
        cen = palm.mean(0)
        ang = np.arctan2(palm[:, 1] - cen[1], palm[:, 0] - cen[0])
        palm = palm[np.argsort(ang)]
        hand.append(palm + (palm - cen) * 0.12)
        for f in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
            wf = 0.30 * hs if f[0] != 17 else 0.25 * hs
            for k in range(3):
                hand.append(_taper(H[f[k]], H[f[k + 1]], wf * (1 - 0.08 * k), wf * (0.92 - 0.08 * k), n=8))
        hands[key] = (wrist, hand)

    # neck: from below the head down over the neck point, ending in a U-shaped collar below it
    nl, nr = np.array([n_[0] - nw * 0.80, n_[1] - 0.06 * sw]), np.array([n_[0] + nw * 0.80, n_[1] - 0.06 * sw])
    neck = np.r_[[[n_[0] - nw / 2, head_c[1] + hh * 0.3], [n_[0] + nw / 2, head_c[1] + hh * 0.3]],
                 _bezier(nr, n_ + np.array([0, 0.36 * sw]), nl)]
    head = _head_outline(head_c, hw, hh)
    ears = [_ellipse_pts(head_c + np.array([sg * hw * 0.48, 0.04 * hh]), 0.16 * hw, 0.26 * hh) for sg in (-1, 1)]

    lw_edge = 2.0
    # 1) torso -> neck (with collar) -> head + ears
    ax.add_patch(Polygon(torso, closed=True, fc=C_SHIRT, ec=C_EDGE, lw=lw_edge, zorder=0.50, joinstyle="round"))
    ax.add_patch(Polygon(neck, closed=True, fc=C_SKIN, ec=C_EDGE, lw=1.2, zorder=0.52, joinstyle="round"))
    for poly in ears + [head]:
        ax.add_patch(Polygon(poly, closed=True, fc=C_EDGE, ec=C_EDGE, lw=lw_edge, zorder=0.53, joinstyle="round"))
    for poly in ears + [head]:
        ax.add_patch(Polygon(poly, closed=True, fc=C_SKIN, ec="none", zorder=0.54))
    # 2) per side: wrist (under the sleeve) -> sleeve -> palm + fingers
    z = 0.60
    def layer(polys, fc, lw, z):
        for poly in polys:
            ax.add_patch(Polygon(poly, closed=True, fc=C_EDGE, ec=C_EDGE, lw=lw, zorder=z, joinstyle="round"))
        for poly in polys:
            ax.add_patch(Polygon(poly, closed=True, fc=fc, ec="none", zorder=z + 0.001))
    for key, arm in zip(("right", "left"), arms):
        if key in hands:
            layer([hands[key][0]], C_SKIN, 1.4, z)
        layer(arm, C_SLEEVE, lw_edge, z + 0.01)
        if key in hands:
            layer(hands[key][1], C_SKIN, 1.4, z + 0.02)
        z += 0.05
    return bottom, head_c + np.array([0, -0.15 * hh]), ew


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", default="data/TSL-ONE-Pose/01_01_0002.npy")
    ap.add_argument("--frame", type=int, default=20)
    ap.add_argument("--out", default="fig_keypoints")
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--formats", default="png,pdf,svg", help="e.g. pdf")
    ap.add_argument("--random", type=int, default=0,
                    help="draw N random frames from --npy_dir (only frames with both hands detected)")
    ap.add_argument("--npy_dir", default="data/TSL-ONE-Pose")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="fig_random")
    ap.add_argument("--csv", default=None,
                    help="random clips from a training CSV, e.g. data/csv/tsl_train.csv or data/splits/signer_f0/tsl_train.csv"
                         " (use with --random)")
    a = ap.parse_args()
    if a.csv:
        return from_csv(a)
    if a.random:
        import glob, os, random
        rng = random.Random(a.seed)
        files = sorted(glob.glob(os.path.join(a.npy_dir, "*.npy")))
        os.makedirs(a.out_dir, exist_ok=True)
        picks, tries = [], 0
        while len(picks) < a.random and tries < 50 * a.random:
            tries += 1
            f = rng.choice(files)
            A = np.load(f).reshape(-1, 75, 2)
            ok = [t for t in range(len(A)) if (A[t, 33:54] != 0).any() and (A[t, 54:75] != 0).any()
                  and (A[t, [0, 11, 12, 13, 14, 15, 16]] != 0).all()]
            if not ok:
                continue
            t = rng.choice(ok)
            if (f, t) in picks:
                continue
            picks.append((f, t))
        for f, t in picks:
            stem = os.path.splitext(os.path.basename(f))[0]
            draw(np.load(f).reshape(-1, 75, 2)[t].astype(float), a,
                 os.path.join(a.out_dir, f"fig_keypoints_{stem}_f{t}"), f"{stem}, frame {t}")
        print(f"{len(picks)} random figures -> {a.out_dir}/")
        return
    draw(np.load(a.npy).reshape(-1, 75, 2)[a.frame].astype(float), a, a.out, None)


HAND_NAMES = ["wrist", "thumbCMC", "thumbMP", "thumbIP", "thumbTip", "indexMCP", "indexPIP", "indexDIP", "indexTip",
              "middleMCP", "middlePIP", "middleDIP", "middleTip", "ringMCP", "ringPIP", "ringDIP", "ringTip",
              "littleMCP", "littlePIP", "littleDIP", "littleTip"]


def from_csv(a):
    """Draw figures for random clips of a training CSV (format of prepare_tsl_spoter.py)"""
    import json, os, random
    import pandas as pd
    df = pd.read_csv(a.csv, dtype={"signer": str}, low_memory=False)
    rng = random.Random(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    n = a.random or 10
    done, tries = 0, 0
    order = list(range(len(df)))
    rng.shuffle(order)
    for r in order:
        if done >= n or tries > 50 * n:
            break
        tries += 1
        row = df.iloc[r]
        col = lambda c: np.array(json.loads(row[c]), dtype=float)  # noqa: E731
        T = len(col("nose_X"))
        P = np.zeros((T, 75, 2))
        for name, i in BODY.items():
            P[:, i, 0], P[:, i, 1] = col(f"{name}_X"), col(f"{name}_Y")
        for suf, off in (("_0", 33), ("_1", 54)):
            for k, hn in enumerate(HAND_NAMES):
                P[:, off + k, 0], P[:, off + k, 1] = col(f"{hn}{suf}_X"), col(f"{hn}{suf}_Y")
        ok = [t for t in range(T) if (P[t, 33:54] != 0).any() and (P[t, 54:75] != 0).any()
              and (P[t, [0, 11, 12, 13, 14, 15, 16]] != 0).all()]
        if not ok:
            continue
        t = rng.choice(ok)
        vid = str(row.get("video_id", r))
        lab = row.get("labels", "")
        draw(P[t], a, os.path.join(a.out_dir, f"fig_keypoints_{vid}_f{t}"),
             f"{vid}, frame {t}, class {lab}  ({os.path.basename(a.csv)})")
        done += 1
    print(f"{done} random figures from {a.csv} -> {a.out_dir}/")


def draw(P, a, out, src):
    P[:, 0] *= a.aspect                                   # 16:9 image coordinates -> true proportions
    b = {k: P[i] for k, i in BODY.items()}
    b["neck"] = (b["leftShoulder"] + b["rightShoulder"]) / 2
    LH, RH = P[33:54], P[54:75]                           # MediaPipe: signer's left/right hand
    sw = np.linalg.norm(b["leftShoulder"] - b["rightShoulder"])

    fig = plt.figure(figsize=(9.2, 6.2))
    ax = fig.add_axes([0.0, 0.0, 0.56, 1.0])
    # ---------- silhouette (realistic person) ----------
    bottom, head_c, ew = draw_person(ax, P, b, LH, RH, sw)
    # ---------- skeleton + points ----------
    for u, v in BODY_EDGES:
        ax.plot(*zip(b[u], b[v]), color=C_BODY, lw=1.6, zorder=3)
    names = ["nose", "leftEye", "rightEye", "leftEar", "rightEar", "neck", "leftShoulder", "rightShoulder",
             "leftElbow", "rightElbow", "leftWrist", "rightWrist"]
    for n in names:
        ax.scatter(*b[n], s=42, color=C_BODY, edgecolor="white", linewidth=0.8, zorder=5)
    for H, c, wr in ((LH, C_L, "leftWrist"), (RH, C_R, "rightWrist")):
        if not (H != 0).any():
            continue
        for i, j in HAND_EDGES:
            ax.plot(*zip(H[i], H[j]), color=c, lw=0.9, zorder=3)
        ax.plot(*zip(H[0], b[wr]), color="#888888", lw=0.8, ls="--", zorder=3)
        ax.scatter(H[:, 0], H[:, 1], s=9, color=c, edgecolor="white", linewidth=0.3, zorder=5)
    xs = np.r_[P[[0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16], 0], LH[:, 0], RH[:, 0]]
    ax.set_xlim(xs.min() - 0.45 * sw, xs.max() + 0.45 * sw)
    ax.set_ylim(max(bottom, np.r_[LH[:, 1], RH[:, 1], P[[13, 14, 15, 16], 1]].max() + 0.12 * sw), head_c[1] - 0.95 * ew)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(a) 54 keypoints on the signer", fontsize=11, loc="left")

    # ---------- (b) diagram of the 21 hand points (idealized spread hand, drawn so that numbers are readable) ----------
    Hs = np.array([[0, 0], [-0.42, 0.22], [-0.72, 0.52], [-0.93, 0.80], [-1.10, 1.06],      # wrist, thumb
                   [-0.36, 1.00], [-0.44, 1.45], [-0.49, 1.76], [-0.53, 2.03],                # index
                   [0.00, 1.06], [0.00, 1.55], [0.00, 1.88], [0.00, 2.16],                    # middle
                   [0.33, 0.98], [0.39, 1.43], [0.43, 1.74], [0.46, 1.99],                    # ring
                   [0.62, 0.84], [0.74, 1.18], [0.82, 1.40], [0.89, 1.62]])                   # little
    ax2 = fig.add_axes([0.60, 0.30, 0.36, 0.62])
    fing = {0: "#555555"}
    for i, j in HAND_EDGES:
        ax2.plot(*zip(Hs[i], Hs[j]), color=C_R, lw=2.2, zorder=2, solid_capstyle="round")
    ax2.scatter(Hs[:, 0], Hs[:, 1], s=90, color=C_R, edgecolor="white", linewidth=1.2, zorder=3)
    # label positions chosen in empty space, not over lines (unit: points from the keypoint)
    off = {0: (0, -15), 1: (-12, -6), 2: (-12, -4), 3: (-12, -2), 4: (-11, 5),
           5: (-14, 0), 9: (-11, 9), 13: (13, 8), 17: (14, -2),
           6: (-13, 0), 7: (-13, 0)}
    for k, p in enumerate(Hs):
        dx, dy = off.get(k, (0, 11) if k in (8, 12, 16, 20) else (11, -2))
        ax2.annotate(str(k), p, xytext=(dx, dy), textcoords="offset points", fontsize=8.5,
                     ha="center", va="center", zorder=4,
                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    for txt, (x, y) in (("thumb", (-1.45, 0.92)), ("index", (-0.62, 2.32)), ("middle", (0.0, 2.45)),
                        ("ring", (0.50, 2.28)), ("little", (1.02, 1.90)), ("wrist", (0.42, -0.02))):
        ax2.text(x, y, txt, fontsize=8, color="#555555", ha="center", style="italic")
    ax2.set_xlim(-1.6, 1.4); ax2.set_ylim(-0.4, 2.65)
    ax2.set_aspect("equal"); ax2.axis("off")
    ax2.set_title("(b) Hand keypoint indices (schematic)", fontsize=11, loc="left")

    # ---------- legend ----------
    ax3 = fig.add_axes([0.58, 0.02, 0.40, 0.26]); ax3.axis("off")
    items = [(C_BODY, "Body: 11 BlazePose points + neck (12)"), (C_L, "Left hand: 21 points"),
             (C_R, "Right hand: 21 points")]
    for k, (cc, t) in enumerate(items):
        ax3.scatter(0.03, 0.85 - k * 0.22, s=50, color=cc)
        ax3.text(0.08, 0.85 - k * 0.22, t, va="center", fontsize=9.5)
    ax3.text(0.0, 0.08, "Each finger: MCP/CMC → tip. Dashed line in (a): hand wrist linked to body wrist.\n"
             "Coordinates in (a) are a real frame of TSL-ONE-S (MediaPipe), no image of the signer.",
             fontsize=8, color="#444444", va="center")
    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
    if src:
        ax.text(0.0, 0.0, src, transform=ax.transAxes, fontsize=7, color="#999999")
    for ext in a.formats.split(","):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
