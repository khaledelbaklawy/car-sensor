"""Fetch car photos for one brand from Wikimedia Commons (no account needed).

Usage: python3 fetch_commons.py <brand_label> <max_images> <out_dir> [--probe]

Filters: filename must contain the brand, must not contain obvious non-exterior
junk (logos, interiors, engines...), original must be >= 600px wide.
Saves 480px-wide thumbnails plus metadata.json (title, url, author, licence).
"""
import json, os, re, sys, time, urllib.parse, urllib.request

UA = "CarBrandClassifier/1.0 (car research project)"
API = "https://commons.wikimedia.org/w/api.php"

JUNK = ["logo", "badge", "emblem", "engine", "interior", "dashboard", "seat", "steering",
        "wheel", "gear", "key", "brochure", "manual", "factory", "plant", "assembly",
        "sign", "building", "dealership", "showroom", "map", "bus", "truck", "lorry",
        "motorcycle", "bike", "bicycle", "aircraft", "airplane", "boat", "toy", "diecast",
        "miniature", "drawing", "sketch", "patent", "diagram", "poster", "advert",
        "advertisement", "stamp", "coin", "catalog", "chassis", "crash", "wreck",
        "cutaway", "diagram", "blueprint", "graffiti", "night", "engine bay",
        "img_", "img ", "image", "dsc_", "dscn"]


def api(params):
    params = dict(params, format="json")
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                data = json.loads(r.read().decode())
            if "error" in data:
                raise RuntimeError(str(data["error"])[:120])
            time.sleep(0.7)
            return data
        except Exception as e:
            wait = 3 * (attempt + 1)
            print(f"  api retry {attempt+1} after {wait}s: {e}", flush=True)
            time.sleep(wait)
    raise RuntimeError("api gave up")


def search_titles(query, want, seen):
    out, offset = [], 0
    while len(out) < want and offset < 250:
        d = api({"action": "query", "list": "search", "srsearch": query,
                 "srnamespace": 6, "srlimit": 50, "sroffset": offset})
        hits = d.get("query", {}).get("search", [])
        if not hits:
            break
        for h in hits:
            t = h["title"]
            if t in seen:
                continue
            seen.add(t)
            out.append(t)
        offset += 50
        if "continue" not in d:
            break
    return out


def imageinfo(titles):
    res = []
    for i in range(0, len(titles), 40):
        chunk = titles[i:i + 40]
        d = api({"action": "query", "titles": "|".join(chunk), "prop": "imageinfo",
                 "iiprop": "url|size|extmetadata", "iiurlwidth": 480})
        for p in d.get("query", {}).get("pages", {}).values():
            ii = p.get("imageinfo")
            if not ii:
                continue
            ii = ii[0]
            em = ii.get("extmetadata", {})
            res.append({
                "title": p["title"],
                "thumb": ii.get("thumburl"),
                "width": ii.get("width"),
                "height": ii.get("height"),
                "page": ii.get("descriptionurl"),
                "artist": re.sub("<[^>]+>", "", em.get("Artist", {}).get("value", ""))[:120],
                "licence": em.get("LicenseShortName", {}).get("value", ""),
            })
        time.sleep(0.2)
    return res


def main():
    brand, want, outdir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    queries = sys.argv[4].split("|") if len(sys.argv) > 4 else [brand]
    os.makedirs(outdir, exist_ok=True)
    brand_key = brand.lower().replace("-", " ").replace("skoda", "škoda")
    brand_tokens = [brand.lower(), brand.lower().replace("skoda", "škoda"), brand.lower().replace("mercedes-benz", "mercedes")]

    seen, titles = set(), []
    for q in queries:
        for t in search_titles(q, want * 2, seen):
            low = t.lower()
            if brand.upper() == "MG":
                if re.search(r"\bMG\b", t) is None:
                    continue
            elif not any(b in low for b in brand_tokens):
                continue
            if any(j in low for j in JUNK):
                continue
            titles.append(t)
        if len(titles) >= want * 2:
            break

    meta = imageinfo(titles[: want * 4])
    meta = [m for m in meta if m["thumb"] and (m["width"] or 0) >= 600]
    meta.sort(key=lambda m: m["title"])
    saved = []
    for i, m in enumerate(meta[:want]):
        fn = os.path.join(outdir, f"{i:04d}.jpg")
        data = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(m["thumb"], headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                break
            except Exception as e:
                wait = 3 * (attempt + 1)
                print(f"  retry {attempt+1} after {wait}s: {e}", flush=True)
                time.sleep(wait)
        if data is None or len(data) < 8000:
            continue
        try:
            with open(fn, "wb") as f:
                f.write(data)
            m["file"] = os.path.basename(fn)
            m["brand"] = brand
            saved.append(m)
        except Exception as e:
            print("  skip", m["title"], e, flush=True)
        time.sleep(0.22)
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(saved, f, indent=1, ensure_ascii=False)
    print(f"{brand}: candidates={len(titles)} with_info={len(meta)} saved={len(saved)}", flush=True)


if __name__ == "__main__":
    main()
