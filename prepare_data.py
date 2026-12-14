"""Turn the Stanford Cars parquet files (HuggingFace mirror) into a JPEG folder tree
grouped by car MAKE, with a manifest CSV.

Input : data/train-*.parquet, data/test-*.parquet  (columns: image, label)
Output: images/<split>/<label>/<n>.jpg  (label = original 196 class id)
        manifest.csv  (path,split,class_id,class_name,make)
"""
import io, os, sys, csv, json
import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "images")
MAXSIDE = 400

class_names = json.load(open(os.path.join(ROOT, "work", "class_names.json")))

# make = the leading brand token(s) of the Stanford class name ("BMW M3 Coupe 2012")
def make_of(name):
    toks = name.split()
    if toks[0] == "AM":
        return "AM General"
    if toks[0] == "Mercedes-Benz":
        return "Mercedes-Benz"
    if toks[0] == "Land":
        return "Land Rover"
    if toks[0] == "Rolls-Royce":
        return "Rolls-Royce"
    if toks[0] == "Aston":
        return "Aston Martin"
    if toks[0] == "Alfa":
        return "Alfa Romeo"
    return toks[0]

def main():
    rows = []
    for split, pattern in (("train", ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]),
                           ("test", ["test-00000-of-00002.parquet", "test-00001-of-00002.parquet"])):
        n = 0
        for fn in pattern:
            path = os.path.join(DATA, fn)
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=16, columns=["image", "label"]):
                imgs = batch.column("image").to_pylist()
                labs = batch.column("label").to_pylist()
                for im, lab in zip(imgs, labs):
                    if isinstance(im, dict):
                        im = im["bytes"]
                    cname = class_names[lab]
                    mk = make_of(cname)
                    d = os.path.join(OUT, split, f"{lab:03d}")
                    os.makedirs(d, exist_ok=True)
                    fp = os.path.join(d, f"{n:05d}.jpg")
                    with Image.open(io.BytesIO(im)) as img:
                        img = img.convert("RGB")
                        img.thumbnail((MAXSIDE, MAXSIDE), Image.LANCZOS)
                        img.save(fp, "JPEG", quality=92)
                    rows.append((os.path.relpath(fp, ROOT), split, lab, cname, mk))
                    n += 1
            print(f"  {fn}: total {n}", flush=True)
        print(f"{split}: {n} images", flush=True)

    with open(os.path.join(ROOT, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "class_id", "class_name", "make"])
        w.writerows(rows)
    print("manifest rows:", len(rows))

if __name__ == "__main__":
    main()
