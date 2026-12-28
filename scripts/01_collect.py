"""Collect candidate furniture: Amazon Berkeley Objects (CC BY 4.0) + Cleveland Museum of Art (CC0)."""
import collections, csv, gzip, io, json, re, tarfile, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

RAW = Path("data/raw"); THUMB = RAW / "thumbs"; THUMB.mkdir(parents=True, exist_ok=True)
KINDS = {"CHAIR": "chair", "SOFA": "sofa", "TABLE": "table", "LAMP": "lamp", "LIGHT_FIXTURE": "lighting",
         "OTTOMAN": "ottoman", "STOOL_SEATING": "stool", "HEADBOARD": "bed", "BED": "bed", "SHELF": "storage",
         "CABINET": "storage", "DRESSER": "storage", "DESK": "desk", "BENCH": "bench", "RUG": "rug",
         "HOME_MIRROR": "mirror", "VASE": "vase", "PLANTER": "vase"}
MUSEUM = [("sofa", r"\b(settee|sofa|canap)"), ("chair", r"chair|fauteuil|berg[eè]re"), ("stool", r"\bstool"),
          ("bench", r"\bbench"), ("desk", r"\bdesk|secr[eé]taire|bureau"), ("table", r"\btable|\bstand\b|console"),
          ("mirror", r"mirror|looking glass"), ("storage", r"cabinet|chest|commode|cupboard|sideboard|armoire|bookcase|buffet"),
          ("lamp", r"\blamp|candelabr|lantern"), ("bed", r"\bbed\b")]

def get(url, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "taste-demo/1.0"}), timeout=timeout)

def english(rec, key):
    vals = [v["value"] for v in rec.get(key, []) if v.get("language_tag", "en").startswith("en")]
    return vals[0].strip() if vals else ""

def abo():
    paths = {r["image_id"]: r["path"] for r in csv.DictReader(gzip.open(RAW / "images.csv.gz", "rt"))}
    seen, seen_img = set(), set()
    with tarfile.open(RAW / "abo-listings.tar") as tar:
        for m in tar:
            if not m.name.endswith(".json.gz"): continue
            for line in gzip.open(tar.extractfile(m), "rt", encoding="utf8"):
                r = json.loads(line); kind = KINDS.get((r.get("product_type") or [{}])[0].get("value"))
                img = r.get("main_image_id"); title = english(r, "item_name")
                if not kind or not title or img not in paths or r["item_id"] in seen or img in seen_img: continue
                seen.add(r["item_id"]); seen_img.add(img)
                yield dict(id="abo-" + r["item_id"], kind=kind, title=title, maker=english(r, "brand"), color=english(r, "color"),
                           material=english(r, "material"), style=english(r, "style"), date="", source="Amazon Berkeley Objects",
                           thumb=f"https://amazon-berkeley-objects.s3.amazonaws.com/images/small/{paths[img]}",
                           full=f"https://amazon-berkeley-objects.s3.amazonaws.com/images/original/{paths[img]}")

def museum():
    q = urllib.parse.urlencode(dict(type="Furniture and woodwork", cc0=1, has_image=1, limit=1000,
                                    fields="id,title,creation_date,technique,images,share_license_status"))
    data = json.load(get("https://openaccess-api.clevelandart.org/api/artworks/?" + q, 60))["data"]
    for r in data:
        kind = next((k for k, rx in MUSEUM if re.search(rx, r["title"], re.I)), None)
        web = ((r.get("images") or {}).get("web") or {}).get("url")
        if kind and web and r["share_license_status"] == "CC0":
            yield dict(id=f"cma-{r['id']}", kind=kind, title=r["title"], maker="", color="", material=r.get("technique") or "",
                       style="", date=r.get("creation_date") or "", source="Cleveland Museum of Art", thumb=web, full=web)

def fetch(item):
    out = THUMB / f"{item['id']}.jpg"
    if out.exists(): return item
    for _ in range(3):
        try:
            im = Image.open(io.BytesIO(get(item["thumb"]).read())).convert("RGB")
            im.thumbnail((384, 384)); im.save(out, quality=90); return item
        except Exception as e: err = e
    print("skip", item["id"], err); return None

if __name__ == "__main__":
    items = list(abo()) + list(museum())
    print("candidates", len(items), collections.Counter(i["kind"] for i in items))
    with ThreadPoolExecutor(32) as ex: items = [i for i in ex.map(fetch, items) if i]
    Path(RAW / "candidates.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf8")
    print("saved", len(items))
