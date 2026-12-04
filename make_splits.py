"""
make_splits.py - signer-independent splits

    cd ~/work/TSL-ONE
    python make_splits.py                  # reads data/csv/tsl_{train,val,test}.csv -> writes data/splits/

Creates two protocols (5 folds each); no signer is shared between train / val / test in any fold.
  signer_f0..f4  : the 29 signers are split into 5 groups (similar numbers of clips); each fold tests on one group
  region_f0..f4  : leave-one-region-out; all signers of region r (field "region" 0-4) form the test set
  val            : signers from the rest, chosen with a fixed seed to give about 10% of the clips (epoch selection)

Output: data/splits/<protocol>_f<k>/tsl_{train,val,test}.csv and data/splits/splits_info.txt
"""
import argparse
import os
import random

import pandas as pd

VAL_FRAC = 0.10


def load(csv_dir):
    parts = [pd.read_csv(os.path.join(csv_dir, f"tsl_{s}.csv"), dtype={"signer": str}, low_memory=False)
             for s in ("train", "val", "test")]
    df = pd.concat(parts, ignore_index=True)
    df["signer"] = df["signer"].astype(str).str.zfill(2)
    return df


def pick_val(df, pool, seed):
    """Pick signers from the pool until about VAL_FRAC of all clips is reached"""
    rng = random.Random(seed)
    pool = sorted(pool)
    rng.shuffle(pool)
    target, got, val = VAL_FRAC * len(df), 0, []
    counts = df["signer"].value_counts()
    for s in pool:
        if got >= target:
            break
        if got + counts[s] > 2.0 * target and got > 0:   # skip a signer that is too large once some are chosen
            continue
        val.append(s)
        got += counts[s]
    return val


def signer_folds(df, k=5):
    """Split signers into k groups with similar numbers of clips (greedy, largest first)"""
    counts = df["signer"].value_counts()
    order = sorted(counts.index, key=lambda s: (-counts[s], s))
    folds, size = [[] for _ in range(k)], [0] * k
    for s in order:
        i = min(range(k), key=lambda j: (size[j], j))
        folds[i].append(s)
        size[i] += counts[s]
    return [sorted(f) for f in folds]


def write(df, out_dir, name, test_s, val_s, info):
    test = df[df["signer"].isin(test_s)]
    val = df[df["signer"].isin(val_s)]
    train = df[~df["signer"].isin(set(test_s) | set(val_s))]
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    for split, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(os.path.join(d, f"tsl_{split}.csv"), index=False, encoding="utf-8")
    unseen = set(test["labels"]) - set(train["labels"])
    line = (f"{name:10s} train {len(train):5d} ({train['labels'].nunique():3d} classes) | "
            f"val {len(val):4d} signer {','.join(sorted(val_s))} | "
            f"test {len(test):5d} ({test['labels'].nunique():3d} classes) signer {','.join(sorted(test_s))}"
            + (f" | WARNING classes in test but not in train: {len(unseen)}" if unseen else ""))
    print(line)
    info.append(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_dir", default="data/csv")
    ap.add_argument("--out_dir", default="data/splits")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load(args.csv_dir)
    signers = sorted(df["signer"].unique())
    print(f"total {len(df)} clips, {len(signers)} signers, {df['labels'].nunique()} classes")
    info = [f"total {len(df)} clips, {len(signers)} signers"]

    # ---- 1) signer 5-fold ----
    folds = signer_folds(df)
    for k, test_s in enumerate(folds):
        pool = [s for s in signers if s not in test_s]
        write(df, args.out_dir, f"signer_f{k}", test_s, pick_val(df, pool, args.seed + k), info)

    # ---- 2) leave-one-region-out ----
    for r in sorted(df["region"].unique()):
        test_s = sorted(df.loc[df["region"] == r, "signer"].unique())
        pool = [s for s in signers if s not in test_s]
        write(df, args.out_dir, f"region_f{int(r)}", test_s, pick_val(df, pool, args.seed + 100 + int(r)), info)

    with open(os.path.join(args.out_dir, "splits_info.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(info) + "\n")
    print(f"details saved to: {os.path.join(args.out_dir, 'splits_info.txt')}")


if __name__ == "__main__":
    main()
