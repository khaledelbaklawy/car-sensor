"""Fine-tune a small pretrained CNN for car MAKE + MODEL classification (CPU friendly, resumable).

Labels are the 196 Stanford model classes ("Mercedes-Benz C-Class Sedan 2012").
The make is derived from each class, so one model reports both:
  - model level: which of the 196 classes
  - make level : probabilities summed per make, then argmax
Both are measured on the held-out official test split.

- backbone: MobileNetV3 (torchvision, ImageNet weights), whole network fine-tuned
- preprocessing: full-frame resize (squash to a square), no centre crop
- augmentation: random resized crop + horizontal flip
- resumable: trains for --budget seconds, saves work/ft_<tag>.pt, exits; re-run to continue

Usage:
  python3 finetune.py --backbone mobilenet_v3_small --size 192 --epochs 12 --budget 90
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision import transforms

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(ROOT, "work")

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="mobilenet_v3_small")
ap.add_argument("--size", type=int, default=192)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--budget", type=int, default=90)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--min-train", type=int, default=25, help="min train images per MODEL class")
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--tag", default=None)
ap.add_argument("--fresh", action="store_true")
ap.add_argument("--no-final-eval", action="store_true")
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--init-from", default=None, help="warm-start weights (classifier layer is re-initialised)")
args = ap.parse_args()

TAG = args.tag or f"{args.backbone}_{args.size}_model"
CKPT = os.path.join(W, f"ft_{TAG}.pt")
REPORT = os.path.join(W, f"ft_report_{TAG}.json")

# ---------------- data ----------------
man = pd.read_csv(os.path.join(ROOT, args.manifest))
cnt = man[man.split == "train"].groupby("class_name").size()
keep_classes = sorted(cnt[cnt >= args.min_train].index)
man = man[man["class_name"].isin(keep_classes)].reset_index(drop=True)
cls2idx = {c: i for i, c in enumerate(keep_classes)}
class_make = man.groupby("class_name")["make"].first().to_dict()
makes = sorted(set(class_make.values()))
make2idx = {m: i for i, m in enumerate(makes)}
# class -> make aggregation matrix (num_classes x num_makes)
CM = torch.zeros(len(keep_classes), len(makes))
for c, i in cls2idx.items():
    CM[i, make2idx[class_make[c]]] = 1.0

tr_df = man[man.split == "train"].reset_index(drop=True)
te_df = man[man.split == "test"].reset_index(drop=True)
tr_idx, val_idx = train_test_split(np.arange(len(tr_df)), test_size=0.15,
                                   random_state=0, stratify=tr_df["class_name"].values)
train_rows = tr_df.iloc[tr_idx].reset_index(drop=True)
val_rows = tr_df.iloc[val_idx].reset_index(drop=True)
print(f"{len(keep_classes)} model classes / {len(makes)} makes | train {len(train_rows)} | "
      f"val {len(val_rows)} | test {len(te_df)}", flush=True)

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(args.size, scale=(0.65, 1.0), ratio=(0.85, 1.18)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
eval_tf = transforms.Compose([                      # full frame, squashed to a square
    transforms.Resize((args.size, args.size), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class DS(torch.utils.data.Dataset):
    def __init__(self, rows, tf):
        self.rows, self.tf = rows, tf
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows.iloc[i]
        try:
            img = Image.open(os.path.join(ROOT, r["path"])).convert("RGB")
        except Exception:
            img = Image.new("RGB", (args.size, args.size))
        return self.tf(img), cls2idx[r["class_name"]]

# ---------------- model ----------------
model = getattr(torchvision.models, args.backbone)(weights="IMAGENET1K_V1")
if hasattr(model, "classifier"):
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, len(keep_classes))
else:
    model.fc = nn.Linear(model.fc.in_features, len(keep_classes))

if args.init_from and not os.path.exists(CKPT):
    src = torch.load(args.init_from, map_location="cpu", weights_only=False)
    sd = {k: v for k, v in src["model"].items() if not k.startswith("classifier.3")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"warm start from {os.path.basename(args.init_from)}: "
          f"{len(sd)} tensors loaded, re-initialised {[k for k in missing][:3]}", flush=True)

opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
for g in opt.param_groups:
    g["initial_lr"] = args.lr
lossf = nn.CrossEntropyLoss(label_smoothing=0.1)

start_epoch, step, history = 0, 0, []
if os.path.exists(CKPT) and not args.fresh:
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    if ck.get("tag") == TAG and ck.get("classes") == keep_classes:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_epoch, step, history = ck["epoch"], ck["step"], ck.get("history", [])
        print(f"resumed at epoch {start_epoch}, step {step}", flush=True)
    else:
        print("checkpoint mismatch; starting fresh", flush=True)

def save(epoch, step):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                "step": step, "classes": keep_classes, "tag": TAG, "backbone": args.backbone,
                "size": args.size, "history": history}, CKPT)

@torch.no_grad()
def evaluate(rows, tf):
    model.eval()
    dl = torch.utils.data.DataLoader(DS(rows, tf), batch_size=args.batch, num_workers=0)
    P, Y, M = [], [], []
    for x, y in dl:
        out = model(x)
        p = torch.softmax(out, dim=1)
        P.append(p); Y.append(y)
        M.append((p @ CM).argmax(1))
    model.train()
    P = torch.cat(P); Y = torch.cat(Y); M = torch.cat(M)
    model_pred = P.argmax(1)
    make_true = torch.tensor([make2idx[class_make[keep_classes[i]]] for i in Y.tolist()])
    top1_model = float((model_pred == Y).float().mean())
    top3_model = float((P.topk(3, 1).indices == Y.unsqueeze(1)).any(1).float().mean())
    top1_make = float((M == make_true).float().mean())
    top3_make = float((P @ CM).topk(3, 1).indices.eq(make_true.unsqueeze(1)).any(1).float().mean())
    return dict(model_top1=top1_model, model_top3=top3_model,
                make_top1=top1_make, make_top3=top3_make, n=len(Y))

# ---------------- train ----------------
t0 = time.time()
ds = DS(train_rows, train_tf)
steps_per_epoch = (len(ds) + args.batch - 1) // args.batch
sched = torch.optim.lr_scheduler.CosineAnnealingLR(
    opt, T_max=args.epochs * steps_per_epoch,
    last_epoch=max(0, start_epoch * steps_per_epoch + step - 1))

model.train()
epoch, steps_done = start_epoch, 0
if args.eval_only:
    epoch = args.epochs
    start_epoch = args.epochs
for ep in range(start_epoch, args.epochs):
    order = np.random.default_rng(2000 + ep).permutation(len(ds))
    stop = False
    for s in range(0, len(ds), args.batch):
        if ep == start_epoch and s < step * args.batch:
            continue
        idx = order[s:s + args.batch]
        x = torch.stack([ds[i][0] for i in idx])
        y = torch.tensor([ds[i][1] for i in idx])
        opt.zero_grad()
        loss = lossf(model(x), y)
        loss.backward()
        opt.step()
        sched.step()
        steps_done += 1
        if time.time() - t0 > args.budget:
            save(ep, s // args.batch + 1)
            print(f"paused mid-epoch {ep} at step {s//args.batch+1}/{steps_per_epoch} "
                  f"({steps_done*args.batch/(time.time()-t0):.1f} img/s) loss {loss.item():.3f}", flush=True)
            stop = True
            break
    if stop:
        break
    ev = evaluate(val_rows, eval_tf)
    history.append({"epoch": ep + 1, **{k: round(v, 4) for k, v in ev.items() if k != "n"},
                    "loss": round(float(loss.item()), 4), "sec": round(time.time() - t0, 1)})
    print(f"epoch {ep+1}/{args.epochs} loss {loss.item():.3f} | val model {ev['model_top1']:.4f}/"
          f"{ev['model_top3']:.4f} | val make {ev['make_top1']:.4f}/{ev['make_top3']:.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    save(ep + 1, 0)
    epoch = ep + 1

if epoch >= args.epochs and not args.no_final_eval:
    ev = evaluate(te_df, eval_tf)
    print(f"FINAL held-out test: model {ev['model_top1']:.4f}/{ev['model_top3']:.4f} | "
          f"make {ev['make_top1']:.4f}/{ev['make_top3']:.4f} | n={ev['n']}", flush=True)
    # per make recall on test
    model.eval()
    with torch.no_grad():
        dl = torch.utils.data.DataLoader(DS(te_df, eval_tf), batch_size=args.batch, num_workers=0)
        Ms, Ys = [], []
        for x, y in dl:
            Ms.append((torch.softmax(model(x), 1) @ CM).argmax(1)); Ys.append(y)
    M = torch.cat(Ms).numpy(); Y = torch.cat(Ys).numpy()
    make_true = np.array([make2idx[class_make[keep_classes[i]]] for i in Y])
    per = []
    for m, i in make2idx.items():
        mask = make_true == i
        if mask.sum():
            per.append({"make": m, "test_images": int(mask.sum()),
                        "recall": round(float((M[mask] == i).mean()), 3)})
    json.dump({"backbone": args.backbone, "size": args.size, "epochs": args.epochs,
               "classes": len(keep_classes), "makes": makes, "test": ev,
               "history": history, "per_make": sorted(per, key=lambda r: -r["recall"])},
              open(REPORT, "w"), indent=1)
    print("wrote", REPORT, flush=True)
