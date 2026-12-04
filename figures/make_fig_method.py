"""
make_fig_method.py — รูปอธิบายวิธีคำนวณเวกเตอร์ของหนึ่งช่วง แยกเป็น 3 ไฟล์ขนาดเท่ากัน (ใช้กับ subfigure ใน LaTeX)
  <out>_a : คนเสมือนจริง ณ t_{k+1} + โครงกระดูก 54 จุด, ท่า ณ t_k (เส้นประจาง) และลูกศรการกระจัด d
  <out>_b : เวกเตอร์กระดูก b = p_j - p_parent(j) บนผังมือ (เน้นกระดูกปลายนิ้วชี้)
  <out>_c : สูตร d, b และเทนเซอร์ข้อมูลเข้า K x 54 x 4
ทุกไฟล์ขนาด --size x --size นิ้ว (ค่าเริ่มต้น 4 x 4) ไม่มีหัวข้อ (a)(b)(c) ในภาพ เพราะ LaTeX ใส่ให้
ต้องมี make_fig_vectors.py และ make_fig_keypoints.py ในโฟลเดอร์เดียวกัน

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
HAND_PARENT = {1: 0, 2: 1, 3: 2, 4: 3, 5: 0, 6: 5, 7: 6, 8: 7, 9: 0, 10: 9, 11: 10, 12: 11,
               13: 0, 14: 13, 15: 14, 16: 15, 17: 0, 18: 17, 19: 18, 20: 19}


def body_dict(P):
    b = {k: P[i] for k, i in BODY.items()}
    b["neck"] = (b["leftShoulder"] + b["rightShoulder"]) / 2
    return b


def save(fig, out, formats):
    for ext in formats.split(","):
        fig.savefig(f"{out}.{ext}", dpi=300)          # ไม่ใช้ bbox tight เพื่อให้ทุกไฟล์ขนาดเท่ากันพอดี
    plt.close(fig)


def panel_a(P0, P1, wr, off, tb, k, size):
    """คนเสมือนจริง ณ t_{k+1} + โครงกระดูกสี, ท่า ณ t_k เป็นเส้นประจาง, ลูกศรการกระจัด"""
    b1, b0 = body_dict(P1), body_dict(P0)
    LH, RH = P1[33:54], P1[54:75]
    sw = np.linalg.norm(b1["leftShoulder"] - b1["rightShoulder"])
    fig = plt.figure(figsize=(size, size))
    ax = fig.add_axes([0, 0, 1, 1])
    bottom, head_c, ew = draw_person(ax, P1, b1, LH, RH, sw)
    # ท่า ณ t_k (จาง เส้นประ)
    for u, v in BODY_EDGES:
        ax.plot(*zip(b0[u], b0[v]), color=C_GHOST, lw=1.1, ls=(0, (3, 2)), zorder=2.5)
    for o in (33, 54):
        H = P0[o:o + 21]
        for i, j in HAND_EDGES:
            ax.plot(*zip(H[i], H[j]), color=C_GHOST, lw=0.6, ls=(0, (2, 1.5)), zorder=2.5)
    # โครงกระดูก 54 จุด ณ t_{k+1}
    for u, v in BODY_EDGES:
        ax.plot(*zip(b1[u], b1[v]), color=C_BODY, lw=1.5, zorder=3)
    for n in list(BODY) + ["neck"]:
        ax.scatter(*b1[n], s=26, color=C_BODY, edgecolor="white", linewidth=0.6, zorder=5)
    for H, c, w in ((LH, C_L, "leftWrist"), (RH, C_R, "rightWrist")):
        for i, j in HAND_EDGES:
            ax.plot(*zip(H[i], H[j]), color=c, lw=0.8, zorder=3)
        ax.plot(*zip(H[0], b1[w]), color="#888888", lw=0.7, ls="--", zorder=3)
        ax.scatter(H[:, 0], H[:, 1], s=6, color=c, edgecolor="white", linewidth=0.2, zorder=5)
    # ลูกศรการกระจัด d ของข้อมือและปลายนิ้วชี้ (ไม่มีป้ายบนภาพ เพื่อไม่ให้ทับคน; อธิบายในคำอธิบายสัญลักษณ์)
    tip = off + 8
    for j in (wr, tip):
        ax.add_patch(FancyArrowPatch(P0[j], P1[j], arrowstyle="-|>", mutation_scale=12, color=C_DISP, lw=2.0,
                                     zorder=7, shrinkA=1, shrinkB=1))
    ax.scatter(*P0[tip], s=16, color="white", edgecolor=C_GHOST, zorder=7)
    # ขอบเขต: ทั้งท่าเดิมและท่าใหม่ จัดให้เป็นสี่เหลี่ยมจัตุรัส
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

    # คำอธิบายสัญลักษณ์: วางที่มุมที่ว่างที่สุด (นับจุดของคน ทั้งข้อต่อและเงา ที่ตกในกรอบมุมนั้น)
    from matplotlib.lines import Line2D
    from matplotlib.path import Path
    sil = []
    for p in ax.patches:                                   # จุดขอบของเงาคน
        try:
            sil.append(p.get_path().vertices @ np.eye(2) if p.get_transform() is ax.transData else
                       ax.transData.inverted().transform(p.get_transform().transform(p.get_path().vertices)))
        except Exception:
            pass
    allp = np.vstack([pts] + [v for v in sil if len(v)])
    fx = (allp[:, 0] - (cx - side / 2)) / side             # พิกัดสัดส่วนในกรอบ (0..1), y = 0 ด้านบน
    fy = (allp[:, 1] - (cy - side / 2)) / side
    bw, bh = 0.50, 0.17
    corners = {"upper left": (0, 0), "upper right": (1 - bw, 0), "lower left": (0, 1 - bh),
               "lower right": (1 - bw, 1 - bh)}
    score = {n: int(((fx >= x) & (fx <= x + bw) & (fy >= y) & (fy <= y + bh)).sum()) for n, (x, y) in corners.items()}
    loc = min(score, key=score.get)
    handles = [Line2D([], [], color=C_BODY, lw=1.5, marker="o", ms=3.5, label=r"pose at $t_{k+1}$ (54 joints)"),
               Line2D([], [], color=C_GHOST, lw=1.2, ls=(0, (3, 2)), label=r"pose at $t_k$"),
               Line2D([], [], color=C_DISP, lw=2.0, marker=">", ms=5, label=r"displacement $\mathbf{d}$ (wrist, index tip)")]
    ax.legend(handles=handles, loc=loc, fontsize=7.5, frameon=False, handlelength=1.8, borderaxespad=0.3,
              numpoints=1)
    return fig


def panel_b(size):
    """เวกเตอร์กระดูกบนผังมือกาง"""
    fig = plt.figure(figsize=(size, size))
    ax = fig.add_axes([0, 0, 1, 1])
    H = np.array([[0, 0], [-0.42, 0.22], [-0.72, 0.52], [-0.93, 0.80], [-1.10, 1.06],
                  [-0.36, 1.00], [-0.44, 1.45], [-0.49, 1.76], [-0.53, 2.03],
                  [0.00, 1.06], [0.00, 1.55], [0.00, 1.88], [0.00, 2.16],
                  [0.33, 0.98], [0.39, 1.43], [0.43, 1.74], [0.46, 1.99],
                  [0.62, 0.84], [0.74, 1.18], [0.82, 1.40], [0.89, 1.62]])
    for c, p in HAND_PARENT.items():
        hl = (c == 8)
        ax.add_patch(FancyArrowPatch(H[p], H[c], arrowstyle="-|>", mutation_scale=14 if hl else 10,
                                     color=C_BONE if hl else "#9dbdf2", lw=2.8 if hl else 1.4,
                                     zorder=4 if hl else 3, shrinkA=4, shrinkB=4))
    ax.scatter(H[:, 0], H[:, 1], s=22, color="#555555", zorder=5)
    ax.annotate(r"$\mathbf{b} = \mathbf{p}_{\mathrm{tip}} - \mathbf{p}_{\mathrm{DIP}}$",
                (H[7] + H[8]) / 2, xytext=(-1.55, 2.25), textcoords="data", fontsize=9, color=C_BONE,
                arrowprops=dict(arrowstyle="-", color=C_BONE, lw=0.8))
    ax.text(0.08, -0.10, "wrist (root)", fontsize=8, color="#555555", ha="left", va="top")
    ax.set_xlim(-1.7, 1.3); ax.set_ylim(-0.75, 2.5)          # กว้าง 3.0 สูง 3.25 ใกล้สี่เหลี่ยมจัตุรัส
    ax.set_aspect("equal", adjustable="datalim"); ax.axis("off")
    return fig


def panel_c(K, k, size):
    """สูตร + เทนเซอร์ K x 54 x 4"""
    fig = plt.figure(figsize=(size, size))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.03, 0.93, r"$\mathbf{d}_k^{\,j} = K\,(\mathbf{p}^{j}(t_{k+1}) - \mathbf{p}^{j}(t_k))$",
            fontsize=10, color=C_DISP)
    ax.text(0.03, 0.865, "displacement (dx, dy)", fontsize=8, color=C_DISP)
    ax.text(0.03, 0.78, r"$\mathbf{b}_k^{\,j} = \mathbf{p}^{j}(t_k) - \mathbf{p}^{\pi(j)}(t_k)$",
            fontsize=10, color=C_BONE)
    ax.text(0.03, 0.715, "bone vector (bx, by)", fontsize=8, color=C_BONE)
    # เทนเซอร์: หน้าแรกเป็นตาราง K x 54 ชั้นอื่นซ้อนไปด้านหลัง
    x0, y0, w, h, ddx, ddy = 0.22, 0.16, 0.40, 0.40, 0.03, 0.025
    fills = ["#dbe8fd", "#dbe8fd", "#fde2e1", "#fde2e1"]
    for i in range(3, -1, -1):
        ax.add_patch(Rectangle((x0 + i * ddx, y0 + i * ddy), w, h, fc=fills[3 - i], ec="#888888", lw=0.7,
                               zorder=10 - i))
    for r in range(1, K):
        ax.plot([x0, x0 + w], [y0 + h * r / K] * 2, color="#e8b4b0", lw=0.4, zorder=11)
    for c in range(1, 9):
        ax.plot([x0 + w * c / 9] * 2, [y0, y0 + h], color="#e8b4b0", lw=0.4, zorder=11)
    ry = y0 + h * (K - 1 - k) / K
    cx_ = x0 + w * 6 / 9
    ax.add_patch(Rectangle((cx_, ry), w / 9, h / K, fc=C_DISP, ec="none", zorder=12))
    ax.annotate("dx, dy,\nbx, by", (cx_ + w / 18, ry + h / K / 2), xytext=(x0 + w + 0.12, ry - 0.12),
                fontsize=7.5, color=C_DISP, va="center", arrowprops=dict(arrowstyle="-", color=C_DISP, lw=0.8),
                zorder=13)
    ax.text(x0 - 0.02, y0 + h / 2, f"K = {K}\nsegments", ha="right", va="center", fontsize=8)
    ax.text(x0 + w / 2, y0 - 0.02, "54 joints", ha="center", va="top", fontsize=8)
    ax.text(x0 + w + 3 * ddx + 0.01, y0 + h + 3 * ddy, "4 channels", ha="left", va="center", fontsize=8)
    ax.text(0.5, 0.0, f"{K} × 54 × 4 = {K * 54 * 4:,} values\nper clip, for any clip length",
            ha="center", va="bottom", fontsize=8)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", default="data/TSL-ONE-Pose/07_06_0205.npy")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--segment", type=int, default=0, help="ช่วงที่ใช้ (1..K); 0 = เลือกช่วงที่ข้อมือเคลื่อนที่มากที่สุด")
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--size", type=float, default=3.0, help="ขนาดแต่ละภาพ (นิ้ว) กว้าง = สูง")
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
    save(panel_c(K, k, a.size), f"{a.out}_c", a.formats)
    print(f"saved {a.out}_a/_b/_c (segment {k + 1}, frames {tb[k]:.1f}-{tb[k + 1]:.1f})")


if __name__ == "__main__":
    main()
