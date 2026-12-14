"""Photo of a car in, make + model + confidence out.

    python3 inference.py --image car.jpg
    python3 inference.py --image a.jpg b.jpg c.jpg --topk 3 --json
    python3 inference.py --image car.jpg --save-annotated out.png

Prints the make, the model and the confidence, plus the next two candidates. If
the make confidence is below the calibrated threshold it says "unknown make"
instead of guessing: the network only knows the 49 makes it was trained on.

Model file: work/car_model.pt (MobileNetV3-Small fine-tuned on Stanford Cars,
~10 MB, 195 model classes). ~30 ms per photo on one CPU core.
"""
import argparse, json, os, re
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
_local = os.path.join(HERE, "car_model.pt")
DEFAULT_MODEL = _local if os.path.exists(_local) else os.path.join(HERE, "work", "car_model.pt")

ap = argparse.ArgumentParser()
ap.add_argument("--image", nargs="+", required=True)
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--topk", type=int, default=3)
ap.add_argument("--threshold", type=float, default=None)
ap.add_argument("--save-annotated", default=None)
ap.add_argument("--json", action="store_true")
args = ap.parse_args()

ck = torch.load(args.model, map_location="cpu", weights_only=False)
classes, class_make, makes = ck["classes"], ck["class_make"], ck["makes"]
size, backbone = ck["size"], ck["backbone"]
thr = ck["threshold"] if args.threshold is None else args.threshold

make2idx = {m: i for i, m in enumerate(makes)}
CM = torch.zeros(len(classes), len(makes))
for i, c in enumerate(classes):
    CM[i, make2idx[class_make[c]]] = 1.0

model = getattr(torchvision.models, backbone)(weights=None)
last = model.classifier[-1]
model.classifier[-1] = nn.Linear(last.in_features, len(classes))
model.load_state_dict(ck["model"])
model.eval()

tf = transforms.Compose([
    transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def split_label(label):
    """'Mercedes-Benz C-Class Sedan 2012' -> ('Mercedes-Benz', 'C-Class Sedan')"""
    make = class_make[label]
    rest = label[len(make):].strip()
    rest = re.sub(r"\s+(19|20)\d\d$", "", rest).strip()
    return make, rest

def predict(path):
    img = Image.open(path).convert("RGB")
    with torch.no_grad():
        p = torch.softmax(model(tf(img).unsqueeze(0)), 1)[0]
    mk = (p @ CM)
    mk_p, mk_i = mk.topk(min(args.topk, len(makes)))
    cls_p, cls_i = p.topk(min(args.topk, len(classes)))
    best_make = makes[mk_i[0]]
    best_cls = classes[cls_i[0]]
    res = {
        "image": os.path.basename(path),
        "make": best_make if mk_p[0] >= thr else "unknown make",
        "model": split_label(best_cls)[1] if mk_p[0] >= thr else "",
        "confidence": round(float(mk_p[0]), 4),
        "known_make": bool(mk_p[0] >= thr),
        "top3": [{"make": makes[i], "confidence": round(float(v), 4)} for v, i in zip(mk_p, mk_i)],
        "best_model_label": best_cls,
        "model_confidence": round(float(cls_p[0]), 4),
    }
    return res, img

def annotate(img, res, dest):
    img = img.copy()
    img.thumbnail((640, 640))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font = small = ImageFont.load_default()
    line1 = f"{res['make']}  {res['confidence']*100:.0f}%"
    line2 = res["model"] or res["best_model_label"]
    d.rectangle([0, 0, 640, 58], fill=(0, 0, 0))
    d.text((8, 6), line1, fill=(255, 255, 255), font=font)
    d.text((8, 32), line2, fill=(200, 220, 255), font=small)
    img.save(dest)

out = []
for p in args.image:
    res, img = predict(p)
    out.append(res)
    if not args.json:
        print(f"{p}")
        print(f"  -> {res['make']} {res['model']}   {res['confidence']*100:.1f}%")
        for t in res["top3"][1:]:
            print(f"     also: {t['make']} {t['confidence']*100:.1f}%")
    if args.save_annotated:
        if len(args.image) == 1 and args.save_annotated.endswith(".png"):
            dest = args.save_annotated
        else:
            os.makedirs(args.save_annotated, exist_ok=True)
            dest = os.path.join(args.save_annotated, os.path.basename(p))
        annotate(img, res, dest)

if args.json:
    print(json.dumps(out if len(out) > 1 else out[0], indent=1))
