"""
make_fig_method.py - figure explaining the vectors of one segment, three files of equal size (LaTeX subfigures)
  <out>_a : realistic person at t_{k+1} + 54-point skeleton, pose at t_k (faint dashed) and displacement arrows d
  <out>_b : bone vector b = p_j - p_parent(j) on a hand diagram (distal index bone highlighted)
  <out>_c : formulas for d and b and the K x 54 x 4 input tensor
Each file is --size x --size inches (default 3 x 3); no (a)(b)(c) labels in the figure, LaTeX adds them.
Requires make_fig_vectors.py and make_fig_keypoints.py in the same folder.

    python make_fig_method.py --npy data/TSL-ONE-Pose/07_06_0205.npy --formats pdf --out fig_method
    -> fig_method_a.pdf, fig_method_b.pdf, fig_method_c.pdf
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from make_fig_vectors import fill_missing, boundaries, at
from make_fig_keypoints import draw_person, BODY, BODY_EDGES, HAND_EDGES, C_BODY, C_L, C_R

C_DISP, C_BONE, C_GHOST = "#c0392b", "#1f6feb", "#8a8a8a"
C_DISP_TXT, C_BONE_TXT = "#9b1c13", "#0b3fa8"     # dark red/blue for text (more readable than the arrow colors)
HAND_PARENT = {1: 0, 2: 1, 3: 2, 4: 3, 5: 0, 6: 5, 7: 6, 8: 7, 9: 0, 10: 9, 11: 10, 12: 11,
               13: 0, 14: 13, 15: 14, 16: 15, 17: 0, 18: 17, 19: 18, 20: 19}


def body_dict(P):
    b = {k: P[i] for k, i in BODY.items()}
    b["neck"] = (b["leftShoulder"] + b["rightShoulder"]) / 2
    return b


MARGIN = 0.06   # margin around the content (inches), equal in all figures
FS = 1.2        # font size factor for all text


def save(fig, out, formats):
    """Crop to a square around the actual content: the longer side gets MARGIN on both ends in every figure, the shorter side is centered"""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    boxes = []
    for ax in fig.axes:
        for art in ax.get_children():
            if not art.get_visible() or art is ax.patch or art in ax.spines.values() or \
                    art in (ax.xaxis, ax.yaxis):
                continue
            try:
                e = art.get_window_extent(r)
            except Exception:
                continue
            if e.width <= 0 and e.height <= 0:
                continue
            e = Bbox.intersection(e, fb)            # parts outside the figure are already clipped; ignore them
            if e is not None and e.width > 0 and e.height > 0:
                boxes.append(e)
    bb = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())
    side = max(bb.width, bb.height) + 2 * MARGIN
    cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
    box = Bbox.from_bounds(cx - side / 2, cy - side / 2, side, side)
    for ext in formats.split(","):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches=box)
    plt.close(fig)


def panel_a(P0, P1, wr, off, tb, k, size):
    """Realistic person at t_{k+1} + colored skeleton, pose at t_k as a faint dashed line, displacement arrows"""
    b1, b0 = body_dict(P1), body_dict(P0)
    LH, RH = P1[33:54], P1[54:75]
    sw = np.linalg.norm(b1["leftShoulder"] - b1["rightShoulder"])
    fig = plt.figure(figsize=(size, size))
    ax = fig.add_axes([0, 0, 1, 1])
    bottom, head_c, ew = draw_person(ax, P1, b1, LH, RH, sw)
    # pose at t_k (faint, dashed)
    for u, v in BODY_EDGES:
        ax.plot(*zip(b0[u], b0[v]), color=C_GHOST, lw=1.1, ls=(0, (3, 2)), zorder=2.5)
    for o in (33, 54):
        H = P0[o:o + 21]
        for i, j in HAND_EDGES:
            ax.plot(*zip(H[i], H[j]), color=C_GHOST, lw=0.6, ls=(0, (2, 1.5)), zorder=2.5)
    # 54-point skeleton at t_{k+1}
    for u, v in BODY_EDGES:
        ax.plot(*zip(b1[u], b1[v]), color=C_BODY, lw=1.5, zorder=3)
    for n in list(BODY) + ["neck"]:
        ax.scatter(*b1[n], s=26, color=C_BODY, edgecolor="white", linewidth=0.6, zorder=5)
    for H, c, w in ((LH, C_L, "leftWrist"), (RH, C_R, "rightWrist")):
        for i, j in HAND_EDGES:
            ax.plot(*zip(H[i], H[j]), color=c, lw=0.8, zorder=3)
        ax.plot(*zip(H[0], b1[w]), color="#888888", lw=0.7, ls="--", zorder=3)
        ax.scatter(H[:, 0], H[:, 1], s=6, color=c, edgecolor="white", linewidth=0.2, zorder=5)
    # displacement arrows d of the wrist and index fingertip (no labels on the figure to avoid covering the person; see legend)
    tip = off + 8
    for j in (wr, tip):
        ax.add_patch(FancyArrowPatch(P0[j], P1[j], arrowstyle="-|>", mutation_scale=12, color=C_DISP, lw=2.0,
                                     zorder=7, shrinkA=1, shrinkB=1))
    ax.scatter(*P0[tip], s=16, color="white", edgecolor=C_GHOST, zorder=7)
    # limits: both poses, made square
    pts = np.r_[P0[[0, 7, 8, 11, 12, 13, 14, 15, 16]], P1[[0, 7, 8, 11, 12, 13, 14, 15, 16]],
                P0[33:75], P1[33:75]]
    x0, x1 = pts[:, 0].min() - 0.30 * sw, pts[:, 0].max() + 0.30 * sw
    y_top = min(pts[:, 1].min(), head_c[1] - 0.6 * ew) - 0.15 * sw
    y_bot = max(pts[:, 1].max() + 0.15 * sw, b1["neck"][1] + 0.6 * sw)
    side = max(x1 - x0, y_bot - y_top)
    cx, cy = (x0 + x1) / 2, (y_top + y_bot) / 2
    ax.set_xlim(cx - side / 2, cx + side / 2)
    ax.set_ylim(cy + side / 2, cy - side / 2)
    ax.set_aspect("equal"); ax.axis("off")

    # legend: placed in the emptiest corner (counting person points, joints and silhouette, inside each corner box)
    from matplotlib.lines import Line2D
    from matplotlib.path import Path
    sil = []
    for p in ax.patches:                                   # outline points of the silhouette
        try:
            sil.append(p.get_path().vertices @ np.eye(2) if p.get_transform() is ax.transData else
                       ax.transData.inverted().transform(p.get_transform().transform(p.get_path().vertices)))
        except Exception:
            pass
    allp = np.vstack([pts] + [v for v in sil if len(v)])
    fx = (allp[:, 0] - (cx - side / 2)) / side             # relative coordinates in the box (0..1), y = 0 at the top
    fy = (allp[:, 1] - (cy - side / 2)) / side
    bw, bh = 0.50, 0.17
    corners = {"upper left": (0, 0), "upper right": (1 - bw, 0), "lower left": (0, 1 - bh),
               "lower right": (1 - bw, 1 - bh)}
    score = {n: int(((fx >= x) & (fx <= x + bw) & (fy >= y) & (fy <= y + bh)).sum()) for n, (x, y) in corners.items()}
    loc = min(score, key=score.get)
    handles = [Line2D([], [], color=C_BODY, lw=1.5, marker="o", ms=3.5, label=r"pose at $t_{k+1}$ (54 joints)"),
               Line2D([], [], color=C_GHOST, lw=1.2, ls=(0, (3, 2)), label=r"pose at $t_k$"),
               Line2D([], [], color=C_DISP, lw=2.0, marker=">", ms=5, label=r"displacement $\mathbf{d}$ (wrist, index tip)")]
    ax.legend(handles=handles, loc=loc, fontsize=7.5 * FS, frameon=False, handlelength=1.8, borderaxespad=0.3,
              numpoints=1)
    return fig


def panel_b(size):
    """Bone vectors on a spread hand diagram"""
    fig = plt.figure(figsize=(size, size))
    ax = fig.add_axes([0, 0, 1, 1])
    H = np.array([[0, 0], [-0.42, 0.22], [-0.72, 0.52], [-0.93, 0.80], [-1.10, 1.06],
                  [-0.36, 1.00], [-0.44, 1.45], [-0.49, 1.76], [-0.53, 2.03],
                  [0.00, 1.06], [0.00, 1.55], [0.00, 1.88], [0.00, 2.16],
                  [0.33, 0.98], [0.39, 1.43], [0.43, 1.74], [0.46, 1.99],
                  [0.62, 0.84], [0.74, 1.18], [0.82, 1.40], [0.89, 1.62]])
    # lines across the palm (index-middle-ring-little MCPs) to match the hand skeleton in (a) -- outline only, not bone vectors
    for i, j in ((5, 9), (9, 13), (13, 17)):
        ax.plot(*zip(H[i], H[j]), color="#b5b5b5", lw=1.4, zorder=2, solid_capstyle="round")
    for c, p in HAND_PARENT.items():
        hl = (c == 8)
        ax.add_patch(FancyArrowPatch(H[p], H[c], arrowstyle="-|>", mutation_scale=14 if hl else 10,
                                     color=C_BONE if hl else "#9dbdf2", lw=2.8 if hl else 1.4,
                                     zorder=4 if hl else 3, shrinkA=4, shrinkB=4))
    ax.scatter(H[:, 0], H[:, 1], s=22, color="#555555", zorder=5)
    ax.annotate(r"$\mathbf{b} = \mathbf{p}_{\mathrm{tip}} - \mathbf{p}_{\mathrm{DIP}}$",
                (H[7] + H[8]) / 2, xytext=(-1.55, 2.25), textcoords="data", fontsize=9 * FS, color="#222222",
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.8))
    ax.text(0.08, -0.10, "wrist (root)", fontsize=8 * FS, color="#555555", ha="left", va="top")
    ax.set_xlim(-1.7, 1.3); ax.set_ylim(-0.75, 2.5)          # 3.0 wide, 3.25 high, close to square
    ax.set_aspect("equal", adjustable="datalim"); ax.axis("off")
    return fig


def panel_c(K, k, size, jcol=41):
    """Formulas + K x 54 x 4 tensor"""
    fig = plt.figure(figsize=(size, size))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(-0.12, 1.10); ax.set_ylim(-0.24, 1.02)   # room for text (cropped to the content when saving)
    # name first, then the equation, in dark red/blue by variable
    for y, col, name, eq in ((0.93, C_DISP_TXT, "Displacement (dx, dy)",
                              r"$\mathbf{d}_k^{\,j} = K\,(\mathbf{p}^{j}(t_{k+1}) - \mathbf{p}^{j}(t_k))$"),
                             (0.75, C_BONE_TXT, "Bone vector (bx, by)",
                              r"$\mathbf{b}_k^{\,j} = \mathbf{p}^{j}(t_k) - \mathbf{p}^{\pi(j)}(t_k)$")):
        ax.text(0.04, y, name, fontsize=8.5 * FS, color=col, va="bottom")
        ax.text(0.04, y - 0.085, eq, fontsize=9.5 * FS, color=col, va="bottom")
    # actual K x 54 x 4 tensor: K rows (segments) x 54 columns (points), square cells, 4 stacked layers (channels)
    x0, w = 0.17, 0.64
    h = w * K / 54
    y0, ddx, ddy = 0.19, 0.022, 0.048
    fills = ["#dbe8fd", "#dbe8fd", "#fde2e1", "#fde2e1"]          # back -> front: by, bx, dy, dx
    for i in range(3, -1, -1):
        ax.add_patch(Rectangle((x0 + i * ddx, y0 + i * ddy), w, h, fc=fills[3 - i], ec="#888888", lw=0.6,
                               zorder=10 - i))
    for r in range(1, K):
        ax.plot([x0, x0 + w], [y0 + h * r / K] * 2, color="#e3a9a4", lw=0.25, zorder=11)
    for c in range(1, 54):
        ax.plot([x0 + w * c / 54] * 2, [y0, y0 + h], color="#e3a9a4", lw=0.25, zorder=11)
    # point groups: body 12 | left hand 21 | right hand 21
    for c in (12, 33):
        ax.plot([x0 + w * c / 54] * 2, [y0, y0 + h], color="#888888", lw=0.7, zorder=11)
    for c0, c1, lab in ((0, 12, "body\n12"), (12, 33, "left hand\n21"), (33, 54, "right hand\n21")):
        xa, xb = x0 + w * c0 / 54, x0 + w * c1 / 54
        ax.plot([xa + 0.004, xb - 0.004], [y0 - 0.025] * 2, color="#555555", lw=0.8)
        for xx in (xa + 0.004, xb - 0.004):
            ax.plot([xx, xx], [y0 - 0.025, y0 - 0.012], color="#555555", lw=0.8)
        ax.text((xa + xb) / 2, y0 - 0.035, lab, ha="center", va="top", fontsize=7 * FS, color="#222222")
    ax.text(x0 + w / 2, y0 - 0.175, "54 joints", ha="center", va="top", fontsize=8 * FS, color="#222222")
    # highlighted cell: index fingertip of the hand used in (a) in segment k (columns: body 0-11, left hand 12-32, right hand 33-53)
    ry = y0 + h * (K - 1 - k) / K
    cx_ = x0 + w * jcol / 54
    ax.add_patch(Rectangle((cx_, ry), w / 54, h / K, fc=C_DISP, ec="none", zorder=12))
    ax.annotate("4 values of joint j in segment k", (cx_ + w / 108, ry + h / K / 2), xytext=(0.20, y0 + h + 4 * ddy + 0.035),
                fontsize=7.5 * FS, color="#222222", va="bottom", ha="left",
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7), zorder=13)
    ax.text(x0 - 0.015, y0 + h / 2, f"K = {K}\nsegments", ha="right", va="center", fontsize=7.5 * FS, color="#222222")
    # name of each layer (channel) on the right edge: front dx -> back by
    for i, lab in enumerate(("dx", "dy", "bx", "by")):
        yy = y0 + h + i * ddy - 0.010
        ax.plot([x0 + w + i * ddx, x0 + w + 3 * ddx + 0.012], [yy, yy], color="#999999", lw=0.5, zorder=20)
        ax.text(x0 + w + 3 * ddx + 0.016, yy, lab, ha="left", va="center", fontsize=6.5 * FS, zorder=21,
                color=C_DISP_TXT if i < 2 else C_BONE_TXT)
    ax.text(0.5, y0 - 0.27, f"{K} × 54 × 4 = {K * 54 * 4:,} values\nper clip, for any clip length",
            ha="center", va="top", fontsize=8 * FS, color="#222222")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", default="data/TSL-ONE-Pose/07_06_0205.npy")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--segment", type=int, default=0, help="segment to show (1..K); 0 = the segment with the largest wrist motion")
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--size", type=float, default=3.0, help="size of each figure (inches), width = height")
    ap.add_argument("--out", default="fig_method")
    ap.add_argument("--formats", default="pdf,png")
    a = ap.parse_args()

    A = np.load(a.npy).reshape(-1, 75, 2).astype(float)
    A[..., 0] *= a.aspect
    A = fill_missing(A)
    K = a.K
    mv = {s: np.linalg.norm(np.diff(A[:, i], axis=0), axis=-1).sum() for s, i in (("r", 16), ("l", 15))}
    side = max(mv, key=mv.get)
    wr, off = (16, 54) if side == "r" else (15, 33)
    tb = boundaries(A, K, "time")
    Pk = at(A, tb)
    disp_w = np.linalg.norm(Pk[1:, wr] - Pk[:-1, wr], axis=-1)
    k = (a.segment - 1) if a.segment else int(np.argmax(disp_w))

    save(panel_a(Pk[k].copy(), Pk[k + 1].copy(), wr, off, tb, k, a.size), f"{a.out}_a", a.formats)
    save(panel_b(a.size), f"{a.out}_b", a.formats)
    save(panel_c(K, k, a.size, jcol=(33 if side == "r" else 12) + 8), f"{a.out}_c", a.formats)
    print(f"saved {a.out}_a/_b/_c (segment {k + 1}, frames {tb[k]:.1f}-{tb[k + 1]:.1f})")


if __name__ == "__main__":
    main()
