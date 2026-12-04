"""
prepare_tsl_spoter.py
Converts TSL-ONE-S pose files (.npy, 150 values per frame) to CSV files in the SPOTER format
(https://github.com/maty-bohacek/spoter), split into train / val / test by the official split file.

TSL-ONE-S .npy format (checked on sample files):
    shape = (frames, 150) -> reshaped to (frames, 75 points, 2) ordered as (x, y)
    points 0-32  = MediaPipe BlazePose body
    points 33-53 = left hand, 21 points
    points 54-74 = right hand, 21 points
    undetected = 0

Output: 54 points are kept (head 5 + upper body 6 + neck 1 + hands 2x21) = 108 values, as used by SPOTER.
The "labels" column starts at 1 (SPOTER subtracts 1 when loading).

Usage:
    python prepare_tsl_spoter.py \
        --json  data/tsl_one_s_dataset.json \
        --labels data/tsl_one_s_id_to_label.json \
        --npy_dir data/TSL-ONE-Pose \
        --out_dir data/csv
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

# ---------- MediaPipe BlazePose indices (33 points) -> names used by SPOTER ----------
BODY_MAP = {
    "nose": 0,
    "leftEye": 2,
    "rightEye": 5,
    "leftEar": 7,
    "rightEar": 8,
    "leftShoulder": 11,
    "rightShoulder": 12,
    "leftElbow": 13,
    "rightElbow": 14,
    "leftWrist": 15,
    "rightWrist": 16,
}
# neck is not in BlazePose -> computed as the mean of the left and right shoulders

# ---------- MediaPipe Hands indices (21 points) -> names used by SPOTER ----------
HAND_MAP = {
    "wrist": 0,
    "thumbCMC": 1, "thumbMP": 2, "thumbIP": 3, "thumbTip": 4,
    "indexMCP": 5, "indexPIP": 6, "indexDIP": 7, "indexTip": 8,
    "middleMCP": 9, "middlePIP": 10, "middleDIP": 11, "middleTip": 12,
    "ringMCP": 13, "ringPIP": 14, "ringDIP": 15, "ringTip": 16,
    "littleMCP": 17, "littlePIP": 18, "littleDIP": 19, "littleTip": 20,
}
LEFT_HAND_OFFSET = 33   # left hand starts at point 33  -> SPOTER suffix "_0"
RIGHT_HAND_OFFSET = 54  # right hand starts at point 54 -> SPOTER suffix "_1"


def to_list_str(arr: np.ndarray) -> str:
    """Convert a 1-D array (one value per frame) to a list string, as SPOTER reads it with ast.literal_eval"""
    return "[" + ", ".join(f"{v:.6f}" for v in arr) + "]"


def npy_to_row(path: str) -> dict:
    a = np.load(path, allow_pickle=False)
    if a.ndim != 2 or a.shape[1] != 150:
        raise ValueError(f"unexpected shape {a.shape} (expected (frames, 150))")
    p = a.reshape(a.shape[0], 75, 2)
    row = {}

    for name, idx in BODY_MAP.items():
        row[f"{name}_X"] = to_list_str(p[:, idx, 0])
        row[f"{name}_Y"] = to_list_str(p[:, idx, 1])

    # neck = mean of the shoulders (0 if either shoulder is 0)
    ls, rs = p[:, 11], p[:, 12]
    valid = (ls != 0).any(axis=1) & (rs != 0).any(axis=1)
    neck = np.where(valid[:, None], (ls + rs) / 2.0, 0.0)
    row["neck_X"] = to_list_str(neck[:, 0])
    row["neck_Y"] = to_list_str(neck[:, 1])

    for suffix, off in (("_0", LEFT_HAND_OFFSET), ("_1", RIGHT_HAND_OFFSET)):
        for name, idx in HAND_MAP.items():
            row[f"{name}{suffix}_X"] = to_list_str(p[:, off + idx, 0])
            row[f"{name}{suffix}_Y"] = to_list_str(p[:, off + idx, 1])

    row["n_frames"] = a.shape[0]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="tsl_one_s_dataset.json")
    ap.add_argument("--labels", required=True, help="tsl_one_s_id_to_label.json")
    ap.add_argument("--npy_dir", required=True, help="TSL-ONE-Pose folder")
    ap.add_argument("--out_dir", required=True, help="output folder for the CSV files")
    args = ap.parse_args()

    with open(args.json, encoding="utf-8") as f:
        dataset = json.load(f)
    with open(args.labels, encoding="utf-8") as f:
        id_to_label = json.load(f)
    label_to_id = {v: int(k) for k, v in id_to_label.items()}

    rows = {"train": [], "val": [], "test": []}
    missing, bad = [], []

    for g in dataset:
        label = label_to_id[g["gloss"]] + 1  # SPOTER labels start at 1
        for inst in g["instances"]:
            vid, split = inst["video_id"], inst["split"]
            path = os.path.join(args.npy_dir, vid + ".npy")
            if not os.path.exists(path):
                missing.append(vid)
                continue
            try:
                r = npy_to_row(path)
            except Exception as e:  # noqa: BLE001
                bad.append((vid, str(e)))
                continue
            r.update({"labels": label, "video_id": vid, "gloss": g["gloss"],
                      "signer": vid[:2], "region": inst.get("region", -1)})
            rows[split].append(r)

    os.makedirs(args.out_dir, exist_ok=True)
    for split, rs in rows.items():
        out = os.path.join(args.out_dir, f"tsl_{split}.csv")
        pd.DataFrame(rs).to_csv(out, index=False, encoding="utf-8")
        n_cls = len(set(r["labels"] for r in rs))
        print(f"{split:5s}: {len(rs):5d} clips, {n_cls:3d} classes -> {out}")

    print(f".npy files not found: {len(missing)}" + (f" e.g. {missing[:5]}" if missing else ""))
    if bad:
        print(f"malformed files: {len(bad)} e.g. {bad[:3]}")
    if not any(rows.values()):
        sys.exit("no data converted; check --npy_dir")


if __name__ == "__main__":
    main()
