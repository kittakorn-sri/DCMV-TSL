"""
make_splits.py — สร้าง split แบบไม่ขึ้นกับผู้แสดงภาษามือ (signer-independent)

    cd ~/work/TSL-ONE
    python make_splits.py                  # อ่าน data/csv/tsl_{train,val,test}.csv -> เขียน data/splits/

สร้าง 2 โปรโตคอล (โปรโตคอลละ 5 fold) ทุก fold ไม่มี signer ซ้ำกันระหว่าง train / val / test
  signer_f0..f4  : แบ่ง 29 signer เป็น 5 กลุ่ม (จำนวนคลิปใกล้เคียงกัน) แต่ละ fold ใช้ 1 กลุ่มเป็น test
  region_f0..f4  : leave-one-region-out ใช้ภูมิภาค r (field "region" 0-4) ทั้งหมดเป็น test
  val            : signer จากส่วนที่เหลือ สุ่มแบบกำหนดได้ ให้มีคลิปประมาณ 10% (ใช้เลือก epoch ที่ดีที่สุด)

ผลลัพธ์: data/splits/<protocol>_f<k>/tsl_{train,val,test}.csv และ data/splits/splits_info.txt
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
    """เลือก signer จาก pool จนได้คลิปประมาณ VAL_FRAC ของทั้งหมด"""
    rng = random.Random(seed)
    pool = sorted(pool)
    rng.shuffle(pool)
    target, got, val = VAL_FRAC * len(df), 0, []
    counts = df["signer"].value_counts()
    for s in pool:
        if got >= target:
            break
        if got + counts[s] > 2.0 * target and got > 0:   # ข้าม signer ที่ใหญ่เกินไปถ้ามีแล้ว
            continue
        val.append(s)
        got += counts[s]
    return val


def signer_folds(df, k=5):
    """แบ่ง signer เป็น k กลุ่มให้จำนวนคลิปใกล้เคียงกัน (greedy จากมากไปน้อย)"""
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
    line = (f"{name:10s} train {len(train):5d} ({train['labels'].nunique():3d} คลาส) | "
            f"val {len(val):4d} signer {','.join(sorted(val_s))} | "
            f"test {len(test):5d} ({test['labels'].nunique():3d} คลาส) signer {','.join(sorted(test_s))}"
            + (f" | ⚠ คลาสใน test ที่ไม่มีใน train: {len(unseen)}" if unseen else ""))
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
    print(f"รวม {len(df)} คลิป, {len(signers)} signer, {df['labels'].nunique()} คลาส")
    info = [f"รวม {len(df)} คลิป, {len(signers)} signer"]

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
    print(f"บันทึกรายละเอียด: {os.path.join(args.out_dir, 'splits_info.txt')}")


if __name__ == "__main__":
    main()
