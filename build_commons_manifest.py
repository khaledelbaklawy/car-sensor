"""Turn the Wikimedia Commons brand folders into manifest rows and merge with Stanford.

Each brand folder (commons/<Brand>/*.jpg + meta.json) becomes one extra class
named "<Brand> (Commons)". Photos are split 80/20 into train/test, grouped by
filename series (so two shots of the same car never straddle the split).

Writes manifest_all.csv = Stanford rows + Commons rows, with a `source` column.
"""
import json, os, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
BRANDS = ["Kia", "Renault", "Skoda", "MG", "Chery"]

def group_key(title):
    t = title.replace("File:", "").rsplit(".", 1)[0]
    return re.sub(r"[^A-Za-z]+", "", t).lower()

rows = []
next_id = 196
rng = np.random.default_rng(0)
for brand in BRANDS:
    d = os.path.join(ROOT, "commons", brand)
    if not os.path.isdir(d):
        continue
    meta = json.load(open(os.path.join(d, "meta.json")))
    files = [m for m in meta if os.path.exists(os.path.join(d, m["file"]))]
    groups = {}
    for m in files:
        groups.setdefault(group_key(m["title"]), []).append(m["file"])
    keys = sorted(groups)
    perm = rng.permutation(len(keys))
    n_test = max(1, int(round(len(keys) * 0.2)))
    test_keys = {keys[i] for i in perm[:n_test]}
    cname = f"{brand} (Commons)"
    n_tr = n_te = 0
    for k, fs in groups.items():
        split = "test" if k in test_keys else "train"
        for f in fs:
            rows.append({"path": os.path.relpath(os.path.join(d, f), ROOT), "split": split,
                         "class_id": next_id, "class_name": cname, "make": brand,
                         "source": "commons"})
            n_tr += split == "train"; n_te += split == "test"
    print(f"{brand}: {n_tr} train / {n_te} test  ({len(groups)} series)")
    next_id += 1

base = pd.read_csv(os.path.join(ROOT, "manifest.csv"))
base["source"] = "stanford"
out = pd.concat([base, pd.DataFrame(rows)], ignore_index=True)
out.to_csv(os.path.join(ROOT, "manifest_all.csv"), index=False)
print("manifest_all.csv:", len(out), "rows;", out.groupby("source").size().to_dict())
