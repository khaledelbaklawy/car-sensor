"""Package the fine-tuned network into one self-contained file for inference.

work/car_model.pt holds: the weights, the 195 class names, class -> make map,
the make list, input size, the unknown-make confidence threshold, and the
measured accuracy numbers. inference.py needs nothing else.
"""
import json, os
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

import argparse
ap=argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.path.join(W,"ft_mobilenet_v3_small_192_model.pt"))
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--report", default=os.path.join(W,"ft_report.json"))
ap.add_argument("--out", default=os.path.join(W,"car_model.pt"))
args=ap.parse_args()
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
classes, size, backbone = ck["classes"], ck["size"], ck["backbone"]

man = pd.read_csv(os.path.join(ROOT, args.manifest))
man = man[man["class_name"].isin(classes)]
class_make = man.groupby("class_name")["make"].first().to_dict()
makes = sorted(set(class_make.values()))
make2idx = {m: i for i, m in enumerate(makes)}

model = getattr(torchvision.models, backbone)(weights=None)
last = model.classifier[-1]
model.classifier[-1] = nn.Linear(last.in_features, len(classes))
model.load_state_dict(ck["model"])
model.eval()

# ---- calibrate the unknown-make threshold on the validation split ----
from sklearn.model_selection import train_test_split
tr = man[man.split == "train"].reset_index(drop=True)
_, val = train_test_split(tr, test_size=0.15, random_state=0, stratify=tr["class_name"].values)
val = val.reset_index(drop=True)
tf = transforms.Compose([
    transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
CM = torch.zeros(len(classes), len(makes))
for i, c in enumerate(classes):
    CM[i, make2idx[class_make[c]]] = 1.0

conf = []
with torch.no_grad():
    for s in range(0, len(val), 64):
        chunk = val.iloc[s:s + 64]
        xs = []
        for p in chunk["path"]:
            try:
                xs.append(tf(Image.open(os.path.join(ROOT, p)).convert("RGB")))
            except Exception:
                xs.append(torch.zeros(3, size, size))
        p = torch.softmax(model(torch.stack(xs)), 1)
        conf.append((p @ CM).max(1).values)
conf = torch.cat(conf).numpy()
thr = float(np.percentile(conf, 10))
print(f"validation make-confidence: median {np.median(conf):.3f}, 10th pct {thr:.3f}")

report = json.load(open(args.report)) if os.path.exists(args.report) else {}
torch.save({
    "model": ck["model"], "backbone": backbone, "size": size,
    "classes": classes, "class_make": class_make, "makes": makes,
    "threshold": thr, "val_epochs": ck["epoch"],
    "metrics": {k: report.get(k) for k in ("test_images", "make_top1", "make_top3",
                                           "model_top1", "model_top3")},
}, args.out)
print("wrote", args.out, os.path.getsize(args.out) / 1e6, "MB")
