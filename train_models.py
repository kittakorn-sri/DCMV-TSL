"""
train_models.py
Trains and compares sign-language classifiers on TSL-ONE-S with the same data, splits, normalization,
augmentation, optimizer and model selection for every model.

    --model spoter           SPOTER (Bohacek & Hruz, 2022)               Transformer encoder-decoder
    --model lstm / gru       MediaPipe + LSTM/GRU as in Thai SLR work      RNN
    --model transformer      Encoder-only Transformer (Woods & Rana, 2023)
    --model stgcn            ST-GCN (Yan et al., 2018)                   GCN + temporal conv
    --model pose_tgcn        Pose-TGCN (Li et al., 2020; WLASL)          GCN, node = whole time series
    --model gcn_transformer  Hybrid: per-frame GCN + Transformer (sinusoidal PE)
    --model hwgat            HWGAT (Patra et al., 2025), original code; needs the sl-hwgat repo

Run from inside the spoter/ folder:
    cd spoter
    python ../train_models.py --model stgcn --experiment_name tsl_stgcn \
        --train ../data/csv/tsl_train.csv --val ../data/csv/tsl_val.csv --test ../data/csv/tsl_test.csv
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.getcwd())  # import SPOTER modules from the spoter/ folder

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from datasets.czech_slr_dataset import CzechSLRDataset
from normalization.body_normalization import BODY_IDENTIFIERS
from normalization.hand_normalization import HAND_IDENTIFIERS
from spoter.gaussian_noise import GaussianNoise
from spoter.spoter_model import SPOTER


# =====================================================================
# 1) Skeleton graph of 54 keypoints (same order as SPOTER feeds the model)
#    0-11 body | 12-32 hand _0 (left) | 33-53 hand _1 (right)
# =====================================================================
def build_skeleton_edges():
    b = {n: i for i, n in enumerate(BODY_IDENTIFIERS)}
    h = {n: i for i, n in enumerate(HAND_IDENTIFIERS)}
    H0, H1 = len(BODY_IDENTIFIERS), len(BODY_IDENTIFIERS) + len(HAND_IDENTIFIERS)

    edges = [("nose", "neck"), ("nose", "rightEye"), ("nose", "leftEye"),
             ("rightEye", "rightEar"), ("leftEye", "leftEar"),
             ("neck", "rightShoulder"), ("neck", "leftShoulder"),
             ("rightShoulder", "rightElbow"), ("leftShoulder", "leftElbow"),
             ("rightElbow", "rightWrist"), ("leftElbow", "leftWrist")]
    E = [(b[u], b[v]) for u, v in edges]

    hand = [("wrist", "thumbCMC"), ("thumbCMC", "thumbMP"), ("thumbMP", "thumbIP"), ("thumbIP", "thumbTip")]
    for f in ("index", "middle", "ring", "little"):
        hand += [("wrist", f + "MCP"), (f + "MCP", f + "PIP"), (f + "PIP", f + "DIP"), (f + "DIP", f + "Tip")]
    hand += [("indexMCP", "middleMCP"), ("middleMCP", "ringMCP"), ("ringMCP", "littleMCP")]
    for off in (H0, H1):
        E += [(off + h[u], off + h[v]) for u, v in hand]

    # connect each body wrist to the wrist of its hand
    E += [(b["leftWrist"], H0 + h["wrist"]), (b["rightWrist"], H1 + h["wrist"])]
    return E, H1 + len(HAND_IDENTIFIERS)


def normalized_adjacency(edges, V):
    A = np.eye(V, dtype=np.float32)
    for u, v in edges:
        A[u, v] = A[v, u] = 1.0
    d = A.sum(1)
    D = np.diag(1.0 / np.sqrt(d))
    return torch.tensor(D @ A @ D)


# =====================================================================
# 2.5) Normalization variants (ablation)
#   frame : SPOTER style - new body and hand boxes in every frame (default)
#   clip  : origin at the clip-mean neck, divided by the clip shoulder width (once per clip)
#   none  : raw image coordinates (only 16:9 aspect correction and centering at 0)
#   hwgat : original HWGAT (fill missing hands + one box per clip from nose/shoulders, values ~0..1)
#   bh    : body-hand normalization (proposed here, designed for motion vectors)
#           1) correct 16:9 aspect  2) fill every missing point by temporal interpolation
#           3) clip-level body frame: origin = neck, unit = shoulder width (clip median)
#           4) rotate so that the shoulder line is horizontal (median angle, at most +-30 deg)
#           5) two-level hands: hand wrist in the body frame, other 20 points relative to the wrist / hand size
#   bh_norot  : bh without rotation (ablation of step 4)
#   bh_global : bh with all hand points in the body frame, no separate hand shape (ablation of step 5)
#   --smooth N: (bh* only) moving average over N frames after filling missing points
#   All variants use the same augmentation (on raw coordinates before normalization); undetected points = -0.5 as in SPOTER
# =====================================================================
# =====================================================================
# 2.4) Changing the speed of a clip (used for training augmentation and for speed-robustness tests)
#   applied to raw coordinates (T,54,2) with undetected points = 0, before normalization
#   warp_uniform  : speed factor s for the whole clip (test A) -> new length = L / s
#   warp_rhythm   : change the rhythm inside the clip (test B), total length unchanged
#                   profile = "fastslow" (first half r times faster, second half slower) | "slowfast" | "random" (smooth random)
# =====================================================================
def resample_clip(a, src):
    """a (T,V,2) raw coordinates, src = (fractional) frame positions to sample -> (len(src),V,2)
       Linear interpolation; if one of the two frames is undetected (=0), the nearer frame is used."""
    T = len(a)
    src = np.clip(np.asarray(src, dtype=np.float64), 0, T - 1)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo)[:, None, None]
    A, B = a[lo], a[hi]
    out = A * (1 - w) + B * w
    miss = (A == 0).all(-1, keepdims=True) | (B == 0).all(-1, keepdims=True)
    near = np.where(w < 0.5, A, B)
    return np.where(miss, near, out)


def warp_uniform(a, s, min_len=8):
    L = len(a)
    Ln = max(min_len, int(round(L / s))) if L >= min_len else L
    return resample_clip(a, np.linspace(0, L - 1, Ln))


def _speed_profile(profile, r, n=200, rng=None):
    """Relative speed s(tau) on the original time tau in [0,1] (geometric mean = 1)"""
    tau = np.linspace(0, 1, n)
    if profile in ("fastslow", "slowfast"):
        z = np.tanh((tau - 0.5) / 0.08)                     # smooth step -1 -> +1
        z = -z if profile == "fastslow" else z              # fastslow: log s > 0 (fast) in the first half
    elif profile == "random":
        rng = rng or np.random.default_rng(0)
        z = np.zeros(n)
        for k in (1, 2, 3):
            z += rng.normal() / k * np.sin(2 * np.pi * k * tau + rng.uniform(0, 2 * np.pi))
        z = z / (np.abs(z).max() + 1e-9)
    else:
        raise ValueError(profile)
    return tau, np.exp(np.log(r) * z)


def warp_rhythm(a, profile, r, rng=None):
    """Change the rhythm: faster parts get fewer frames, slower parts more frames; total length unchanged"""
    L = len(a)
    if L < 3 or r == 1:
        return a.copy()
    tau, sp = _speed_profile(profile, r, rng=rng)
    O = np.concatenate([[0], np.cumsum((1 / sp[1:] + 1 / sp[:-1]) / 2 * np.diff(tau))])   # cumulative new time
    O = O / O[-1]
    src = np.interp(np.linspace(0, 1, L), O, tau) * (L - 1)
    return resample_clip(a, src)


class TSLDataset(CzechSLRDataset):
    def __init__(self, path, norm="frame", aspect=16 / 9, smooth=0, speed_aug=0.0, **kw):
        super().__init__(path, normalize=(norm == "frame"), **kw)
        self.norm, self.aspect, self.smooth = norm, aspect, smooth
        self.speed_aug = speed_aug          # >1 = random whole-clip speed in [1/a, a] during training (control)
        b = {n: i for i, n in enumerate(BODY_IDENTIFIERS)}
        self.neck, self.lsh, self.rsh = b["neck"], b["leftShoulder"], b["rightShoulder"]
        self.nose, self.lwr, self.rwr = b["nose"], b["leftWrist"], b["rightWrist"]
        nb = len(BODY_IDENTIFIERS)
        self.hands = [(nb, nb + 21, self.lwr), (nb + 21, nb + 42, self.rwr)]   # left/right hand + body wrist
        h = {n: i for i, n in enumerate(HAND_IDENTIFIERS)}
        self.h_wrist, self.h_mmcp = h["wrist"], h["middleMCP"]

    def __getitem__(self, idx):
        if self.speed_aug and self.speed_aug > 1 and self.augmentations:
            orig = self.data[idx]
            s_ = float(np.exp(np.random.uniform(-np.log(self.speed_aug), np.log(self.speed_aug))))
            self.data[idx] = warp_uniform(orig, s_)
            try:
                return self._getitem(idx)
            finally:
                self.data[idx] = orig
        return self._getitem(idx)

    def _getitem(self, idx):
        x, y = super().__getitem__(idx)
        if self.norm == "frame":
            return x, y
        miss = torch.from_numpy((self.data[idx] == 0).all(-1))           # (T,54) undetected points
        p = x.clone().float() + 0.5                                      # back to image coordinates (after augmentation)
        p[..., 0] = p[..., 0] * self.aspect                              # same unit horizontally and vertically
        if self.norm == "hwgat":
            return self._hwgat(x.clone().float() + 0.5, miss), y
        if self.norm.startswith("bh"):
            return self._bodyhand(p, miss), y
        if self.norm == "clip":
            ok_n = ~miss[:, self.neck]
            ok_s = ~(miss[:, self.lsh] | miss[:, self.rsh])
            center = p[ok_n, self.neck].mean(0) if ok_n.any() else p[~miss].mean(0)
            sw = (p[ok_s, self.lsh] - p[ok_s, self.rsh]).norm(dim=-1).median() if ok_s.any() else torch.tensor(0.2)
            p = (p - center) / (4 * sw.clamp(min=1e-3))                  # shoulders 0.25 wide ~ scale close to 'frame' (0.21)
        else:
            p = p - torch.tensor([0.5 * self.aspect, 0.5])
        p[miss] = -0.5
        return p, y

    @staticmethod
    def _fill_missing(P, miss):
        """Fill missing values of each point by linear interpolation in time (before/after detected span = nearest value).
           Returns present (V,) = whether the point was ever detected in the clip."""
        T, V = miss.shape
        t = np.arange(T)
        present = np.zeros(V, dtype=bool)
        for j in range(V):
            ok = ~miss[:, j]
            if ok.all():
                present[j] = True
                continue
            if not ok.any():
                continue
            present[j] = True
            idx = np.where(ok)[0]
            for c in range(2):
                P[:, j, c] = np.interp(t, idx, P[idx, j, c])
        return present

    def _bodyhand(self, p, miss):
        """Body-hand normalization (see above); p = image coordinates corrected to 16:9 (T,54,2)"""
        P = p.numpy().astype(np.float64).copy()
        M = miss.numpy()
        T = len(P)
        present = self._fill_missing(P, M)
        # a hand never detected in the clip -> all its points at the body wrist (hand shape = 0)
        for a, b, wr in self.hands:
            if not present[a:b].any():
                P[:, a:b] = P[:, wr:wr + 1]
        if self.smooth and self.smooth > 1 and T >= self.smooth:
            k = np.ones(self.smooth) / self.smooth
            pad = self.smooth // 2
            Q = np.pad(P, ((pad, self.smooth - 1 - pad), (0, 0), (0, 0)), mode="edge")
            P = np.stack([np.stack([np.convolve(Q[:, j, c], k, mode="valid") for c in range(2)], -1)
                          for j in range(P.shape[1])], 1)
        # clip-level body frame (median -> robust to frames with wrong detections)
        sh = P[:, self.lsh] - P[:, self.rsh]                            # shoulder vector (T,2)
        sw = float(np.median(np.linalg.norm(sh, axis=-1)))
        sw = sw if sw > 1e-3 else 0.2
        origin = np.median(P[:, self.neck], axis=0)
        theta = 0.0
        if self.norm != "bh_norot":
            v = np.median(sh, axis=0)
            if abs(v[0]) > 1e-6:
                theta = float(np.clip(np.arctan(v[1] / v[0]), -np.pi / 6, np.pi / 6))   # never upside down
        c, s_ = np.cos(-theta), np.sin(-theta)
        R = np.array([[c, -s_], [s_, c]])
        out = ((P - origin) @ R.T) / sw
        if self.norm != "bh_global":
            for a, b, wr in self.hands:
                w = P[:, a + self.h_wrist]                              # hand wrist (T,2)
                hs = np.linalg.norm(P[:, a + self.h_mmcp] - w, axis=-1)
                hsz = float(np.median(hs))
                rel = ((P[:, a:b] - w[:, None]) @ R.T) / (hsz if hsz > 1e-4 else 1.0)
                rel[:, self.h_wrist] = out[:, a + self.h_wrist]          # wrist = hand position in the body frame
                out[:, a:b] = rel
        return torch.from_numpy(out).float()

    def _hwgat(self, p, miss):
        """Original HWGAT preprocessing (HandCorrection + NormalizeKeypoints of sl-hwgat):
           - undetected hands: linear interpolation between frames with the hand; before/after that span, the body wrist
           - one box per clip from the first frame with nose + shoulders: top-left = nose - (3u, 2u), side 6u (u = shoulder width)"""
        P = p.numpy().copy()
        T = len(P)
        t = np.arange(T)
        for a, b, wr in self.hands:
            present = ~miss[:, a:b].all(1).numpy()
            if present.sum() == 0:
                P[:, a:b] = P[:, wr:wr + 1]
                continue
            idx = np.where(present)[0]
            for j in range(a, b):
                for c in range(2):
                    P[:, j, c] = np.interp(t, idx, P[idx, j, c])
            P[: idx[0], a:b] = P[: idx[0], wr:wr + 1]
            P[idx[-1] + 1:, a:b] = P[idx[-1] + 1:, wr:wr + 1]
        ok = (~miss[:, self.nose] & ~miss[:, self.lsh] & ~miss[:, self.rsh]).numpy()
        f = int(np.argmax(ok)) if ok.any() else 0
        u = float(np.linalg.norm(P[f, self.lsh] - P[f, self.rsh])) or 0.2
        left_top = np.array([P[f, self.nose, 0] - 3 * u, P[f, self.nose, 1] - 2 * u])
        return torch.from_numpy((P - left_top) / (6 * u)).float()


# =====================================================================
# 2) Data: pad clips in a batch to the same length + mask
# =====================================================================
def collate_pad(batch):
    xs, ys = zip(*batch)
    T = max(x.shape[0] for x in xs)
    out = torch.zeros(len(xs), T, *xs[0].shape[1:], dtype=torch.float32)
    mask = torch.ones(len(xs), T, dtype=torch.bool)  # True = padded frame
    for i, x in enumerate(xs):
        out[i, : x.shape[0]] = x.float()
        mask[i, : x.shape[0]] = False
    return out, mask, torch.cat([y.long().view(1) for y in ys])


def add_velocity(x, mask):
    """x (B,T,V,2) -> (B,T,V,4) = position + velocity (difference to the previous frame)"""
    vel = torch.zeros_like(x)
    vel[:, 1:] = x[:, 1:] - x[:, :-1]
    vel[mask] = 0
    vel[:, 1:][mask[:, :-1] & ~mask[:, 1:]] = 0
    return torch.cat([x, vel], dim=-1)


# ---------------------------------------------------------------------
# Motion-vector representation (core idea of this work)
#   split the clip into K segments with a clock shared by all points (time, or cumulative motion of both arms)
#   and represent each segment of each point by its displacement (dx, dy) [+ start position (x, y) or bone vector]
#   -> every clip has K steps, independent of its length; features are small
#   segment="time" = equal-duration segments (time clock); segment="motion" = motion clock
#   alpha (clock_mix) = mix of motion clock and time clock, so that holds are not squeezed away
# ---------------------------------------------------------------------
_ARM_IDX = None


def _arm_idx():
    global _ARM_IDX
    if _ARM_IDX is None:
        b = {n: i for i, n in enumerate(BODY_IDENTIFIERS)}
        _ARM_IDX = [b["leftElbow"], b["rightElbow"], b["leftWrist"], b["rightWrist"]]
    return _ARM_IDX


FEAT_CHANNELS = {"disp": 2, "disp_pos": 4, "disp_bone": 4, "disp_pos_bone": 6}


def _parents():
    """Parent of each keypoint in the skeleton (BFS tree from the neck); bone vector = point - parent"""
    if not hasattr(_parents, "cache"):
        edges, V = build_skeleton_edges()
        adj = {i: [] for i in range(V)}
        for u, v in edges:
            adj[u].append(v); adj[v].append(u)
        root = BODY_IDENTIFIERS.index("neck")
        par, seen, q = list(range(V)), {root}, [root]
        while q:
            u = q.pop(0)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); par[v] = u; q.append(v)
        _parents.cache = torch.tensor(par)
    return _parents.cache


def motion_vectors(x, mask, K, segment="motion", feat="disp_pos", alpha=1.0):
    """x (B,T,54,2), mask (B,T) -> tokens (B,K,54,C), new mask (B,K) all False
       C = 2 (dx,dy) if feat="disp" | 4 (dx,dy,x,y) if feat="disp_pos"
           | 4 (dx,dy,bx,by) if feat="disp_bone" (bx,by = bone vector point - parent at the segment start; no absolute position)
           | 6 (dx,dy,x,y,bx,by) if feat="disp_pos_bone"
       Computed for the whole batch at once (no per-clip loop, no GPU-to-CPU transfers).
       Gives exactly the same values as the per-clip version (_motion_vectors_loop)."""
    B, T, V, _ = x.shape
    dev = x.device
    H0, H1 = len(BODY_IDENTIFIERS), len(BODY_IDENTIFIERS) + len(HAND_IDENTIFIERS)
    L = (~mask).sum(1).clamp(min=1)                                    # (B,)
    Lm1 = (L - 1).clamp(min=1)
    ar = torch.arange(T, device=dev)
    valid = ar[None] < L[:, None]                                      # (B,T)

    # time clock: t/(L-1) within the valid frames, 1 afterwards
    t_clock = (ar[None].float() / Lm1[:, None].float()).clamp(max=1.0)
    clock = t_clock
    if segment == "motion" and alpha > 0:
        arm = _arm_idx()
        d = (x[:, 1:, arm] - x[:, :-1, arm]).norm(dim=-1).sum(-1)      # (B,T-1)
        d = d * valid[:, 1:]                                           # ignore padded frames
        s = torch.cat([d.new_zeros(B, 1), d.cumsum(1)], 1)            # (B,T)
        total = s.gather(1, (L - 1)[:, None])                          # total motion of each clip
        moving = (total > 1e-6) & (L[:, None] > 1)
        m_clock = torch.where(moving, s / total.clamp(min=1e-12), t_clock).clamp(max=1.0)
        # mixed (hold-aware) clock: alpha=1 pure motion, alpha=0 pure time
        clock = alpha * m_clock + (1 - alpha) * t_clock
    clock = torch.where(valid, clock, torch.ones_like(clock)).contiguous()

    # find t (fractional frame) with clock(t) = u_k by linear interpolation
    u = torch.linspace(0, 1, K + 1, device=dev).expand(B, K + 1).contiguous()
    j = torch.searchsorted(clock, u, right=True)
    j = torch.minimum(j.clamp(min=1), Lm1[:, None])
    c0, c1 = clock.gather(1, j - 1), clock.gather(1, j)
    t = (j - 1).float() + ((u - c0) / (c1 - c0).clamp(min=1e-9)).clamp(0, 1)
    t = torch.minimum(t.clamp(min=0), (L - 1)[:, None].float())
    lo = t.floor().long()
    hi = torch.minimum(lo + 1, (L - 1)[:, None])
    w = (t - lo.float())[..., None, None]
    g = lambda idx: x.gather(1, idx[..., None, None].expand(-1, -1, V, x.shape[-1]))  # noqa: E731
    P = g(lo) * (1 - w) + g(hi) * w                                     # (B,K+1,V,2)
    disp = P[:, 1:] - P[:, :-1]
    # undetected hand (SPOTER stores -0.5 for all its points) -> ignore its displacement in that segment
    for a, b in ((H0, H0 + 21), (H1, H1 + 21)):
        miss = ((P[:, :, a:b] + 0.5).abs() < 0.02).all(-1).all(-1)    # (B,K+1)
        drop = (miss[:, 1:] | miss[:, :-1])[..., None, None]
        disp[:, :, a:b] = torch.where(drop, torch.zeros_like(disp[:, :, a:b]), disp[:, :, a:b])
    disp = disp * K                                                     # multiply by K so values stay large enough for large K
    pos = P[:, :-1]
    if feat == "disp":
        out = disp
    elif feat == "disp_pos":
        out = torch.cat([disp, pos], -1)
    else:
        bone = pos - pos[:, :, _parents().to(dev)]
        out = torch.cat([disp, bone], -1) if feat == "disp_bone" else torch.cat([disp, pos, bone], -1)
    return out, torch.zeros(B, K, dtype=torch.bool, device=dev)


def _motion_vectors_loop(x, mask, K, segment="motion", feat="disp_pos", alpha=1.0):
    """x (B,T,54,2), mask (B,T) -> tokens (B,K,54,C), new mask (B,K) all False
       C = 2 (dx,dy) if feat="disp" | 4 (dx,dy,x,y) if feat="disp_pos" """
    B, T, V, _ = x.shape
    H0, H1 = len(BODY_IDENTIFIERS), len(BODY_IDENTIFIERS) + len(HAND_IDENTIFIERS)
    lengths = (~mask).sum(1)
    u = torch.linspace(0, 1, K + 1, device=x.device)
    out = x.new_zeros(B, K, V, 4 if feat == "disp_pos" else 2)
    for i in range(B):
        L = int(lengths[i])
        xi = x[i, :L]
        t_clock = torch.linspace(0, 1, max(L, 2), device=x.device)[:L]
        if segment == "motion" and L > 1 and alpha > 0:
            d = (xi[1:, _arm_idx()] - xi[:-1, _arm_idx()]).norm(dim=-1).sum(-1)
            s = torch.cat([d.new_zeros(1), d.cumsum(0)])
            m_clock = s / s[-1] if s[-1] > 1e-6 else t_clock
            # mixed (hold-aware) clock: alpha=1 pure motion, alpha=0 pure time
            # intermediate values keep segments on holds, preserving hand shape and position
            clock = alpha * m_clock + (1 - alpha) * t_clock
        else:
            clock = t_clock
        # time (fractional frame) at segment boundaries: t with clock(t) = u_k by linear interpolation
        j = torch.searchsorted(clock.contiguous(), u, right=True).clamp(1, max(L - 1, 1))
        c0, c1 = clock[j - 1], clock[j]
        t = (j - 1).float() + ((u - c0) / (c1 - c0).clamp(min=1e-9)).clamp(0, 1)
        t = t.clamp(0, L - 1)
        lo = t.floor().long(); hi = (lo + 1).clamp(max=L - 1); w = (t - lo.float())[:, None, None]
        P = xi[lo] * (1 - w) + xi[hi] * w                              # (K+1, V, 2)
        disp = P[1:] - P[:-1]
        # undetected hand (SPOTER stores -0.5 for all its points) -> ignore its displacement in that segment
        for a, b in ((H0, H0 + 21), (H1, H1 + 21)):
            miss = ((P[:, a:b] + 0.5).abs() < 0.02).all(-1).all(-1)    # (K+1,)
            disp[miss[1:] | miss[:-1], a:b] = 0
        out[i, :, :, :2] = disp * K                                    # multiply by K so values stay large enough for large K
        if feat == "disp_pos":
            out[i, :, :, 2:] = P[:-1]
    return out, torch.zeros(B, K, dtype=torch.bool, device=x.device)


def sinusoidal_pe(T, d, device):
    pos = torch.arange(T, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


# =====================================================================
# 3) Models
# =====================================================================
class SpoterWrapper(nn.Module):
    """Original SPOTER with batch + mask (same result as feeding one clip at a time)"""

    def __init__(self, num_classes, in_ch=2):
        super().__init__()
        assert in_ch == 2, "original SPOTER takes positions (x,y) only"
        self.m = SPOTER(num_classes=num_classes, hidden_dim=108)

    def forward(self, x, mask):
        B = x.shape[0]
        h = x.flatten(start_dim=2).permute(1, 0, 2)
        tgt = self.m.class_query.unsqueeze(0).repeat(1, B, 1)
        out = self.m.transformer(self.m.pos + h, tgt, src_key_padding_mask=mask, memory_key_padding_mask=mask)
        return self.m.linear_class(out[0])


class GraphConv(nn.Module):
    """Spatial graph convolution: A (fixed skeleton) + B (learnable, lets the model add connections)"""

    def __init__(self, cin, cout, A):
        super().__init__()
        self.register_buffer("A", A)
        self.B = nn.Parameter(torch.zeros_like(A))
        self.lin = nn.Conv2d(cin, cout, 1)

    def forward(self, x):  # x (B,C,T,V)
        x = torch.einsum("bctv,vw->bctw", x, self.A + self.B)
        return self.lin(x)


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, A, stride=1, kt=9, dropout=0.1):
        super().__init__()
        self.gcn = nn.Sequential(GraphConv(cin, cout, A), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.tcn = nn.Sequential(nn.Conv2d(cout, cout, (kt, 1), (stride, 1), (kt // 2, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(dropout))
        if cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU(inplace=True)
        self.stride = stride

    def forward(self, x, valid):  # valid (B,1,T,1)
        y = self.relu(self.tcn(self.gcn(x) * valid) + self.res(x))  # mask before temporal conv to block padded frames
        if self.stride > 1:
            valid = valid[:, :, :: self.stride]
        return y * valid, valid


class STGCN(nn.Module):
    """ST-GCN (Yan et al., AAAI 2018), compact version + adaptive adjacency (as in 2s-AGCN)"""

    def __init__(self, num_classes, A, in_ch=2):
        super().__init__()
        V = A.shape[0]
        self.data_bn = nn.BatchNorm1d(in_ch * V)
        cfg = [(in_ch, 64, 1), (64, 64, 1), (64, 64, 1), (64, 128, 2), (128, 128, 1),
               (128, 128, 1), (128, 256, 2), (256, 256, 1), (256, 256, 1)]
        self.blocks = nn.ModuleList([STGCNBlock(i, o, A, s) for i, o, s in cfg])
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x, mask):  # x (B,T,V,C)
        B, T, V, C = x.shape
        x = self.data_bn(x.permute(0, 2, 3, 1).reshape(B, V * C, T))
        x = x.reshape(B, V, C, T).permute(0, 2, 3, 1)           # (B,C,T,V)
        valid = (~mask).float()[:, None, :, None]
        x = x * valid
        for blk in self.blocks:
            x, valid = blk(x, valid)
        feat = (x * valid).sum(dim=(2, 3)) / (valid.sum(dim=(2, 3)) * V).clamp(min=1)  # masked mean
        return self.fc(self.drop(feat))


class GCNTransformer(nn.Module):
    """Hybrid: a per-frame GCN learns hand shape/pose from the skeleton -> one vector per frame,
       then a Transformer encoder (sinusoidal PE + CLS token) models the sequence"""

    def __init__(self, num_classes, A, in_ch=2, d=256, layers=4, heads=8):
        super().__init__()
        V = A.shape[0]
        self.data_bn = nn.BatchNorm1d(in_ch * V)
        self.g1, self.g2, self.g3 = GraphConv(in_ch, 64, A), GraphConv(64, 64, A), GraphConv(64, 64, A)
        self.n1, self.n2, self.n3 = nn.LayerNorm(64), nn.LayerNorm(64), nn.LayerNorm(64)
        self.proj = nn.Linear(64 * V, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Linear(d, num_classes)

    def _g(self, x, g, n):  # x (B,C,T,V) -> graph conv -> LayerNorm per node -> GELU
        y = g(x).permute(0, 2, 3, 1)
        return torch.nn.functional.gelu(n(y)).permute(0, 3, 1, 2)

    def forward(self, x, mask):
        B, T, V, C = x.shape
        x = self.data_bn(x.permute(0, 2, 3, 1).reshape(B, V * C, T))
        x = x.reshape(B, V, C, T).permute(0, 2, 3, 1)           # (B,C,T,V)
        x = self._g(x, self.g1, self.n1)
        x = x + self._g(x, self.g2, self.n2)
        x = x + self._g(x, self.g3, self.n3)
        h = self.proj(x.permute(0, 2, 3, 1).reshape(B, T, -1))  # (B,T,d)
        h = h + sinusoidal_pe(T, h.shape[-1], h.device)
        h = torch.cat([self.cls.expand(B, -1, -1), h], dim=1)
        m = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mask.device), mask], dim=1)
        h = self.encoder(h, src_key_padding_mask=m)
        return self.fc(self.norm(h[:, 0]))


# ---------------------------------------------------------------------
# Helper: fixed clip length of N frames (for models that need a fixed length)
#   longer than N -> evenly spaced random frames | shorter than N -> centered, padded with the first/last frame
#   (as TemporalSample of HWGAT and the 50-frame selection of Pose-TGCN)
# ---------------------------------------------------------------------
def resample_fixed(x, mask, N):
    B, T = x.shape[:2]
    lengths = (~mask).sum(1)
    out = x.new_zeros(B, N, *x.shape[2:])
    for i in range(B):
        L = int(lengths[i])
        xi = x[i, :L]
        if L >= N:
            idx = torch.linspace(0, L - 1, N, device=x.device).long()
            out[i] = xi[idx]
        else:
            s = (N - L) // 2
            out[i, :s] = xi[0]
            out[i, s:s + L] = xi
            out[i, s + L:] = xi[-1]
    return out


# ---------------------------------------------------------------------
# RNN: MediaPipe keypoints + LSTM/GRU as used in Thai sign language work
#   (Jintanachaiwat et al., 2024; Thammasit & Sompong)
# ---------------------------------------------------------------------
class RNNClassifier(nn.Module):
    def __init__(self, num_classes, in_ch=2, cell="lstm", hidden=256, layers=2, V=54):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.inp = nn.Sequential(nn.Linear(V * in_ch, hidden), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.rnn = rnn(hidden, hidden, num_layers=layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, num_classes))

    def forward(self, x, mask):
        B, T = x.shape[:2]
        h = self.inp(x.reshape(B, T, -1))
        lengths = (~mask).sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
        last = out[torch.arange(B, device=x.device), (lengths - 1).to(x.device)]  # hidden state of the last real frame
        return self.fc(last)


# ---------------------------------------------------------------------
# Encoder-only Transformer on keypoints (as in Woods & Rana, 2023)
# ---------------------------------------------------------------------
class EncoderTransformer(nn.Module):
    def __init__(self, num_classes, in_ch=2, d=128, layers=4, heads=8, V=54):
        super().__init__()
        self.inp = nn.Linear(V * in_ch, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Linear(d, num_classes)

    def forward(self, x, mask):
        B, T = x.shape[:2]
        h = self.inp(x.reshape(B, T, -1)) + sinusoidal_pe(T, self.cls.shape[-1], x.device)
        h = torch.cat([self.cls.expand(B, -1, -1), h], dim=1)
        m = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mask.device), mask], dim=1)
        return self.fc(self.norm(self.encoder(h, src_key_padding_mask=m)[:, 0]))


# ---------------------------------------------------------------------
# Pose-TGCN (Li et al., WACV 2020 - WLASL baseline), re-implemented after the original:
#   every node = joint, node feature = its coordinates over all frames (50 frames x C) concatenated,
#   graph conv with a fully learnable adjacency + residual blocks
# ---------------------------------------------------------------------
class GraphConvAtt(nn.Module):
    def __init__(self, cin, cout, V):
        super().__init__()
        self.W = nn.Linear(cin, cout)
        self.att = nn.Parameter(torch.empty(V, V).uniform_(-1 / math.sqrt(V), 1 / math.sqrt(V)))

    def forward(self, x):  # (B,V,C)
        return torch.einsum("vw,bwc->bvc", self.att, self.W(x))


class GCBlock(nn.Module):
    def __init__(self, dim, V, p=0.3):
        super().__init__()
        self.g1, self.b1 = GraphConvAtt(dim, dim, V), nn.BatchNorm1d(V * dim)
        self.g2, self.b2 = GraphConvAtt(dim, dim, V), nn.BatchNorm1d(V * dim)
        self.act, self.drop = nn.Tanh(), nn.Dropout(p)

    def _bn(self, bn, y):
        B, V, C = y.shape
        return bn(y.reshape(B, -1)).reshape(B, V, C)

    def forward(self, x):
        y = self.drop(self.act(self._bn(self.b1, self.g1(x))))
        y = self.drop(self.act(self._bn(self.b2, self.g2(y))))
        return x + y


class PoseTGCN(nn.Module):
    def __init__(self, num_classes, in_ch=2, V=54, frames=50, hidden=256, stages=4, p=0.3):
        super().__init__()
        self.frames = frames
        self.g_in, self.b_in = GraphConvAtt(frames * in_ch, hidden, V), nn.BatchNorm1d(V * hidden)
        self.blocks = nn.ModuleList([GCBlock(hidden, V, p) for _ in range(stages)])
        self.act, self.drop = nn.Tanh(), nn.Dropout(p)
        self.fc = nn.Linear(V * hidden, num_classes)

    def forward(self, x, mask):
        x = resample_fixed(x, mask, self.frames)                  # (B,50,V,C)
        B, N, V, C = x.shape
        h = x.permute(0, 2, 1, 3).reshape(B, V, N * C)           # node feature = whole time series
        h = self.g_in(h)
        h = self.drop(self.act(self.b_in(h.reshape(B, -1)).reshape(B, V, -1)))
        for blk in self.blocks:
            h = blk(h)
        return self.fc(h.reshape(B, -1))


# ---------------------------------------------------------------------
# HWGAT / HWGATE (Patra et al., 2025) - original code from github.com/suvajit-patra/sl-hwgat
#   map our 54 points -> the 29 points used by HWGAT -> 4 windows x 16 points = 64 points
#   and a fixed length of 64 frames (src_len of HWGAT for WLASL/AUTSL/LSA64)
# ---------------------------------------------------------------------
def _hwgat_index_map():
    b = {n: i for i, n in enumerate(BODY_IDENTIFIERS)}
    h = {n: i for i, n in enumerate(HAND_IDENTIFIERS)}
    H0, H1 = len(BODY_IDENTIFIERS), len(BODY_IDENTIFIERS) + len(HAND_IDENTIFIERS)
    hand10 = ["wrist", "thumbTip", "indexMCP", "indexTip", "middleMCP", "middleTip",
              "ringMCP", "ringTip", "littleMCP", "littleTip"]  # = MediaPipe hand 0,4,5,8,9,12,13,16,17,20
    kp29 = [b["nose"], b["leftEye"], b["rightEye"], b["leftShoulder"], b["rightShoulder"],
            b["leftElbow"], b["rightElbow"], b["leftWrist"], b["rightWrist"]]
    kp29 += [H0 + h[n] for n in hand10] + [H1 + h[n] for n in hand10]
    head, l_arm, r_arm = [0, 1, 2], [3, 5, 7], [4, 6, 8]
    l_hand, r_hand = list(range(9, 19)), list(range(19, 29))
    windows = [head + l_arm + l_hand, head + r_arm + r_hand, head + l_arm + r_hand, head + r_arm + l_hand]
    return [kp29[i] for w in windows for i in w]  # 64 indices into our 54 points


def _load_hwgat(hwgat_dir):
    import importlib.util
    import types
    try:  # HWGAT only needs trunc_normal_ from timm; without timm the PyTorch version is used
        import timm.models.layers  # noqa: F401
    except ImportError:
        timm = types.ModuleType("timm"); timm.models = types.ModuleType("timm.models")
        timm.models.layers = types.ModuleType("timm.models.layers")
        timm.models.layers.trunc_normal_ = nn.init.trunc_normal_
        sys.modules.update({"timm": timm, "timm.models": timm.models, "timm.models.layers": timm.models.layers})
    mods = {}
    for name in ("HWGATE", "model_params"):
        path = os.path.join(hwgat_dir, "models", name + ".py")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found - download github.com/suvajit-patra/sl-hwgat "
                                    f"and point --hwgat_dir to its sl-hwgat/hwgat folder")
        spec = importlib.util.spec_from_file_location("hwgat_" + name, path)
        mods[name] = importlib.util.module_from_spec(spec); spec.loader.exec_module(mods[name])
    return mods["HWGATE"].Model, mods["model_params"].HWGATEParams


class HWGATWrapper(nn.Module):
    def __init__(self, num_classes, in_ch=2, hwgat_dir="../sl-hwgat/hwgat", frames=64, device=None):
        super().__init__()
        Model, Params = _load_hwgat(hwgat_dir)
        prm = Params({"src_len": frames, "num_class": num_classes}, in_ch, device)
        self.m = Model(*prm.get_model_params())   # original defaults (embed 128, depths [2,2,4], heads [2,4,8])
        self.register_buffer("idx", torch.tensor(_hwgat_index_map()))
        self.frames = frames

    def forward(self, x, mask):
        x = resample_fixed(x, mask, self.frames)[:, :, self.idx]   # (B,64,64,C)
        return self.m(x)


class MLPClassifier(nn.Module):
    """MLP on motion vectors flattened to length K*54*C (fixed-length input only)"""

    def __init__(self, num_classes, in_dim, hidden=(1024, 512), p=0.5):
        super().__init__()
        layers, d = [nn.BatchNorm1d(in_dim)], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(p)]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, num_classes))

    def forward(self, x, mask):
        x = x.reshape(x.shape[0], -1)
        if self.training and x.shape[0] == 1:
            # the last batch has a single clip (e.g. train 2,833 clips, batch 16) -> BatchNorm cannot compute statistics
            # use running statistics for this batch only (does not change the results of other folds)
            self.net.eval()
            out = self.net(x)
            self.net.train()
            return out
        return self.net(x)


def build_model(name, num_classes, in_ch, hwgat_dir="../sl-hwgat/hwgat", device=None, K=None):
    if name == "spoter":
        return SpoterWrapper(num_classes, in_ch)
    if name in ("lstm", "gru"):
        return RNNClassifier(num_classes, in_ch, cell=name)
    if name == "transformer":
        return EncoderTransformer(num_classes, in_ch)
    if name == "pose_tgcn":
        return PoseTGCN(num_classes, in_ch)
    if name == "hwgat":
        return HWGATWrapper(num_classes, in_ch, hwgat_dir, device=device)
    edges, V = build_skeleton_edges()
    if name == "mlp":
        if not K:
            raise SystemExit("mlp works only with motion vectors (--motion_k)")
        return MLPClassifier(num_classes, K * V * in_ch)
    A = normalized_adjacency(edges, V)
    if name == "stgcn":
        return STGCN(num_classes, A, in_ch)
    if name == "gcn_transformer":
        return GCNTransformer(num_classes, A, in_ch)
    if name == "gcn_transformer_s":                       # small: d=128, 2 layers, 4 heads
        return GCNTransformer(num_classes, A, in_ch, d=128, layers=2, heads=4)
    raise ValueError(name)


# =====================================================================
# 4) Training / evaluation (identical for all models)
# =====================================================================
@torch.no_grad()
def evaluate(model, loader, device, prep):
    model.eval()
    correct = total = 0
    preds, gts = [], []
    for x, mask, y in loader:
        x, mask, y = x.to(device), mask.to(device), y.to(device)
        x, mask = prep(x, mask)
        p = model(x, mask).argmax(1)
        correct += (p == y).sum().item(); total += y.numel()
        preds += p.tolist(); gts += y.tolist()
    model.train()
    return correct / total, preds, gts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["spoter", "lstm", "gru", "transformer", "stgcn", "pose_tgcn",
                                        "gcn_transformer", "gcn_transformer_s", "mlp", "hwgat"], required=True)
    ap.add_argument("--hwgat_dir", default="../sl-hwgat/hwgat", help="hwgat folder of the sl-hwgat repo")
    ap.add_argument("--experiment_name", default=None)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--num_classes", type=int, default=184)
    ap.add_argument("--velocity", action="store_true", help="add joint velocity as a feature (not for spoter)")
    ap.add_argument("--norm", choices=["frame", "clip", "none", "hwgat", "bh", "bh_norot", "bh_global"],
                    default="frame",
                    help="frame = SPOTER per frame | clip = once per clip | none = raw coordinates | hwgat = original HWGAT"
                         " | bh = body-hand (bh_norot, bh_global = ablations)")
    ap.add_argument("--smooth", type=int, default=0, help="(bh* only) moving average over N frames, 0 = off")
    ap.add_argument("--speed_aug", type=float, default=0.0,
                    help="training speed augmentation: random whole-clip stretch in [1/a, a] (0 = off)")
    ap.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    ap.add_argument("--scheduler", choices=["none", "cosine"], default="none",
                    help="cosine = CosineAnnealingLR(T_max=20) as in the original HWGAT")
    ap.add_argument("--aspect", type=float, default=16 / 9, help="image aspect ratio width/height (1280x720 videos)")
    ap.add_argument("--motion_k", type=int, default=0, help="represent a clip by motion vectors over K segments (0 = off)")
    ap.add_argument("--segment", choices=["motion", "time"], default="motion", help="segment by motion (motion clock) or by time (time clock)")
    ap.add_argument("--clock_mix", type=float, default=1.0,
                    help="alpha of the mixed clock: 1 = pure motion, 0 = pure time, 0.5 = mixed (hold-aware)")
    ap.add_argument("--motion_feat", choices=list(FEAT_CHANNELS), default="disp_pos",
                    help="disp = (dx,dy) | disp_pos = (dx,dy) + segment start position | disp_bone = (dx,dy) + bone vector"
                         " | disp_pos_bone = all three")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=379)
    args = ap.parse_args()
    args.experiment_name = args.experiment_name or f"tsl_{args.model}"

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | {vars(args)}", flush=True)

    train_set = TSLDataset(args.train, norm=args.norm, aspect=args.aspect, smooth=args.smooth,
                           speed_aug=args.speed_aug, transform=transforms.Compose([GaussianNoise(0, 0.001)]), augmentations=True)
    val_set = TSLDataset(args.val, norm=args.norm, aspect=args.aspect, smooth=args.smooth)
    test_set = TSLDataset(args.test, norm=args.norm, aspect=args.aspect, smooth=args.smooth)
    g = torch.Generator(); g.manual_seed(args.seed)
    kw = dict(collate_fn=collate_pad, num_workers=args.workers, persistent_workers=args.workers > 0)
    # if the last training batch has a single clip, drop it (BatchNorm1d of Pose-TGCN cannot use 1 sample)
    # nothing changes otherwise, so earlier results are unaffected
    drop1 = len(train_set) % args.batch_size == 1
    if drop1:
        print(f"train {len(train_set)} clips % batch {args.batch_size} = 1 -> dropping the last 1-clip batch", flush=True)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=g, drop_last=drop1, **kw)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, **kw)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False, **kw)

    if args.motion_k and args.velocity:
        raise SystemExit("--motion_k cannot be combined with --velocity")
    if args.motion_k:
        in_ch = FEAT_CHANNELS[args.motion_feat]
        prep = lambda x, m: motion_vectors(x, m, args.motion_k, args.segment, args.motion_feat, args.clock_mix)  # noqa: E731
    elif args.velocity:
        in_ch = 4
        prep = lambda x, m: (add_velocity(x, m), m)  # noqa: E731
    else:
        in_ch = 2
        prep = lambda x, m: (x, m)  # noqa: E731
    model = build_model(args.model, args.num_classes, in_ch, args.hwgat_dir, device, K=args.motion_k).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {args.model} | parameters: {n_params:,}", flush=True)
    Opt = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    opt = Opt(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20) if args.scheduler == "cosine" else None
    ce = nn.CrossEntropyLoss()

    out_dir = os.path.join("out-checkpoints", args.experiment_name)
    os.makedirs(out_dir, exist_ok=True)
    best_val, best_epoch, wait, history = -1.0, 0, 0, []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        te = time.time()
        loss_sum = correct = total = 0
        for x, mask, y in train_loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            x, mask = prep(x, mask)
            logits = model(x, mask)
            loss = ce(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item(); total += y.numel()
        if sched is not None:
            sched.step()
        val_acc, _, _ = evaluate(model, val_loader, device, prep)
        history.append({"epoch": epoch, "loss": loss_sum / total, "train_acc": correct / total, "val_acc": val_acc})
        flag = ""
        if val_acc > best_val:
            best_val, best_epoch, wait = val_acc, epoch, 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best_val.pt"))
            flag = "  <- best val"
        else:
            wait += 1
        print(f"[{epoch:3d}] loss {loss_sum/total:.4f} train_acc {correct/total:.4f} "
              f"val_acc {val_acc:.4f} ({time.time()-te:.0f}s){flag}", flush=True)
        if args.patience and wait >= args.patience:
            print(f"early stopping at epoch {epoch}", flush=True)
            break

    model.load_state_dict(torch.load(os.path.join(out_dir, "best_val.pt"), map_location=device))
    test_acc, preds, gts = evaluate(model, test_loader, device, prep)
    try:
        from sklearn.metrics import f1_score
        f1 = f1_score(gts, preds, average="macro")
    except ImportError:
        f1 = float("nan")

    summary = {"experiment": args.experiment_name, "model": args.model, "parameters": n_params,
               "best_epoch": best_epoch, "best_val_acc": best_val, "test_acc": test_acc,
               "test_macro_f1": f1, "minutes": (time.time() - t0) / 60, "args": vars(args)}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "history": history}, f, ensure_ascii=False, indent=1)
    np.save(os.path.join(out_dir, "test_preds.npy"), np.array([gts, preds]))

    print("\n=== Results (model with the best validation accuracy) ===", flush=True)
    print(f"{args.model} | params {n_params:,} | best epoch {best_epoch} | val {best_val:.4f} | "
          f"TEST ACC {test_acc:.4f} | macro-F1 {f1:.4f} | {summary['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
