"""
per_region.py — ความแม่นยำบน test ราย fold ของ LORO (region_f0..f4) แยกตามโมเดล พร้อมชื่อภาค
ชื่อภาคได้จาก signer ใน test ของแต่ละ fold (data/splits/region_f*/tsl_test.csv) เทียบกับ Table 8 ของ TSL-ONE-S

    cd <โฟลเดอร์ kit>      # โฟลเดอร์เดียวกับที่รัน run_splits.py
    python per_region.py               # ทุกโมเดล
    python per_region.py --grep spoter # เฉพาะชื่อที่มีคำนี้
ผล: พิมพ์ตาราง และบันทึก per_region.csv
"""
import argparse, glob, json, os, re, statistics as st
import pandas as pd

# Table 8 ของ TSL-ONE-S: signer -> ภาค
REGION = {}
for s in [1, 2, 6, 7, 8, 9, 15, 16, 17, 18]: REGION[s] = "South"
for s in [3, 4, 5] + list(range(23, 30)):  REGION[s] = "Central"
for s in [10]:                             REGION[s] = "North"
for s in [11, 12, 13, 14]:                 REGION[s] = "East"
for s in [19, 20, 21, 22]:                 REGION[s] = "Northeast"

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--grep", default="")
a = ap.parse_args()

# 1) fold -> ชื่อภาค + จำนวน signer/คลิป
fold_name = {}
for d in sorted(glob.glob(os.path.join(a.root, "data", "splits", "region_f*"))):
    k = int(d.rsplit("_f", 1)[1])
    t = pd.read_csv(os.path.join(d, "tsl_test.csv"))
    sig = sorted({int(str(x)[:2]) for x in t["signer"]})
    names = sorted({REGION.get(s, "?") for s in sig})
    fold_name[k] = f"{'/'.join(names)} ({len(sig)} signer, {len(t)} clips)"
for k, v in sorted(fold_name.items()):
    print(f"region_f{k}: {v}")

# 2) ผล test ราย fold (เฉลี่ยข้าม seed)
raw = {}
for f in glob.glob(os.path.join(a.root, "spoter", "out-checkpoints", "*", "summary.json")):
    s = json.load(open(f, encoding="utf-8")).get("summary", {})
    m = re.match(r"(.*)_s(\d+)_region_f(\d+)$", s.get("experiment", ""))
    if not m or "test_acc" not in s or a.grep not in m.group(1):
        continue
    raw.setdefault((m.group(1), int(m.group(3))), []).append(100 * s["test_acc"])

rows = {}
for (cfg, k), v in raw.items():
    rows.setdefault(cfg, {})[f"f{k}"] = round(st.mean(v), 2)
df = pd.DataFrame(rows).T.sort_index()
df = df[[c for c in sorted(df.columns)]]
df["mean"] = df.mean(axis=1).round(2)
print()
print("fold:", ", ".join(f"f{k} = {fold_name.get(k, '?').split(' (')[0]}" for k in sorted(fold_name)))
pd.set_option("display.width", 200, "display.max_rows", 200)
print(df.to_string())
print("\nfold ที่ต่ำที่สุดของแต่ละโมเดล:")
print(df.drop(columns="mean").idxmin(axis=1).value_counts().to_string())
df.to_csv("per_region.csv")
print("\nบันทึก per_region.csv")
