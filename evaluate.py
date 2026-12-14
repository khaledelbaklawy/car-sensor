"""One-pass held-out evaluation of the fine-tuned make+model checkpoint.

Writes work/ft_report.json:
  model top-1 / top-3, make top-1 / top-3 on the official Stanford test split,
  per-make recall, per-model sample, and the confusion pairs that matter.

Usage: python3 evaluate.py [--ckpt work/ft_<tag>.pt] [--limit N]
"""
import argparse, json, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(ROOT, "work")

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.path.join(W, "ft_mobilenet_v3_small_192_model.pt"))
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--out", default=None)
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
classes = ck["classes"]
backbone, size = ck["backbone"], ck["size"]
model = getattr(torchvision.models, backbone)(weights=None)
if hasattr(model, "classifier"):
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, len(classes))
else:
    model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(ck["model"])
model.eval()

man = pd.read_csv(os.path.join(ROOT, args.manifest))
man = man[man["class_name"].isin(classes)]
te = man[man.split == "test"].reset_index(drop=True)
if args.limit:
    te = te.iloc[: args.limit]
class_make = man.groupby("class_name")["make"].first().to_dict()
makes = sorted(set(class_make.values()))
make2idx = {m: i for i, m in enumerate(makes)}
CM = torch.zeros(len(classes), len(makes))
for i, c in enumerate(classes):
    CM[i, make2idx[class_make[c]]] = 1.0
cls2idx = {c: i for i, c in enumerate(classes)}

tf = transforms.Compose([
    transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

P, Y = [], []
with torch.no_grad():
    for s in range(0, len(te), args.batch):
        chunk = te.iloc[s:s + args.batch]
        xs = []
        for p in chunk["path"]:
            try:
                xs.append(tf(Image.open(os.path.join(ROOT, p)).convert("RGB")))
            except Exception:
                xs.append(torch.zeros(3, size, size))
        out = model(torch.stack(xs))
        P.append(torch.softmax(out, 1))
        Y.append(torch.tensor([cls2idx[c] for c in chunk["class_name"]]))
        if s % (args.batch * 20) == 0:
            print(f"  {s}/{len(te)}", flush=True)

P = torch.cat(P); Y = torch.cat(Y)
mp = P.argmax(1)
make_true = torch.tensor([make2idx[class_make[classes[i]]] for i in Y.tolist()])
mk = (P @ CM).argmax(1)
res = {
    "checkpoint": os.path.basename(args.ckpt),
    "test_images": int(len(Y)),
    "model_top1": round(float((mp == Y).float().mean()), 4),
    "model_top3": round(float((P.topk(3, 1).indices == Y.unsqueeze(1)).any(1).float().mean()), 4),
    "make_top1": round(float((mk == make_true).float().mean()), 4),
    "make_top3": round(float((P @ CM).topk(3, 1).indices.eq(make_true.unsqueeze(1)).any(1).float().mean()), 4),
    "n_makes": len(makes), "n_classes": len(classes),
}
print(json.dumps({k: v for k, v in res.items() if k != "checkpoint"}, indent=1), flush=True)

per = []
for m, i in make2idx.items():
    mask = make_true == i
    if int(mask.sum()):
        per.append({"make": m, "test_images": int(mask.sum()), "recall": round(float((mk[mask] == i).float().mean()), 3)})
per = sorted(per, key=lambda r: -r["recall"])
res["per_make"] = per

# top confusions at make level
cm = torch.zeros(len(makes), len(makes), dtype=torch.int64)
for t, p in zip(make_true.tolist(), mk.tolist()):
    cm[t, p] += 1
pairs = [(makes[i], makes[j], int(cm[i, j])) for i in range(len(makes)) for j in range(len(makes)) if i != j and cm[i, j] > 0]
res["top_confusions"] = [{"true": a, "predicted": b, "count": c} for a, b, c in sorted(pairs, key=lambda t: -t[2])[:10]]
outp = args.out or os.path.join(W, "ft_report.json")
res["by_source"] = {}
if "source" in man.columns:
    src_of = man.set_index("class_name")["source"].to_dict()
    src = np.array([src_of[classes[i]] for i in Y.tolist()])
    for s_ in sorted(set(src)):
        m_ = src == s_
        res["by_source"][s_] = {"n": int(m_.sum()),
            "make_top1": round(float((mk[m_] == make_true[m_]).float().mean()), 4),
            "model_top1": round(float((mp[m_] == Y[m_]).float().mean()), 4)}
    print("by source:", res["by_source"], flush=True)
json.dump(res, open(outp, "w"), indent=1)
print("\nper make (top 12 / bottom 6):")
for r in per[:12] + per[-6:]:
    print(f"  {r['make']:14s} n={r['test_images']:4d} recall={r['recall']:.3f}")
print("\nworst make confusions:")
for c in res["top_confusions"][:6]:
    print(f"  {c['true']} -> {c['predicted']}: {c['count']}")
print("\nwrote", outp)
