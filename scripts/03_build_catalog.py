"""Pick a varied catalogue from the candidates, build the style space, fetch display photos.

Style space = two views of the SigLIP 2 vector, each PCA'd to unit length, side by side:
  1. minus the average of its furniture type, so three lamps don't teach it "likes lamps"
  2. as it is
I expected view 1 alone to win. The benchmark said half and half is better, so that's what ships.
"""
import collections, hashlib, io, json, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib, numpy as np
from PIL import Image, ImageOps
get = importlib.import_module("01_collect").get

RAW, IMG = Path("data/raw"), Path("data/images"); IMG.mkdir(parents=True, exist_ok=True)
CAP = dict(chair=420, sofa=260, table=320, lamp=200, lighting=200, stool=160, storage=240, rug=120,
           ottoman=100, bed=140, bench=100, desk=100, mirror=100, vase=140)
JUNK = re.compile(r"\b(cover|pad|parts?|replacement|bulb|kit|mat|swatch|gaming|office|task|folding|utility|desk lamp|protector|set of \d+ covers|mattress|foundation|caster|leg extension|fabric sample|swatch|night light|plug.?in|part of|top for|drawers? (for|from)|tray|leg|frame only|recycling|trays?|stretch|wrap|film|compostable|lockers?|safe|organi[sz]ers?|suction|soap|shed|ufo|highbay|classroom|hooks?|baskets?|(chaise|lounger?|sunlounger|chair|seat|bench) cushions?|cart|laptop|bundle|sample|ottoman bed|storage bin|laundry|garment|shoe)\b", re.I)
DIMS, DUP = 160, 0.955

NOUN = re.compile(r"chair|sofa|couch|loveseat|settee|sectional|table|desk|lamp|light|sconce|pendant|chandelier|stool|ottoman|pouf|bench|bed|headboard|rug|mirror|vase|planter|\bpots?\b|shel(f|v)|cabinet|dresser|chest|bookcase|nightstand|console|recliner|armoire|commode|glider|rocker|sideboard|buffet|\bstand|lantern|candelab|hutch|credenza|runner|fauteuil|berg|secr|cupboard|wardrobe|chaise|torchiere|flush mount|seater", re.I)

def clean(t):
    """Shop titles are written for search engines. Keep the part a person would say."""
    t = re.sub(r"^(an )?(amazon (brand|marke)|brand of amazon)\s*[-\u2013:]*\s*", "", t, flags=re.I)
    size = r"\s*\(?\b[\d.]+(\s?/\s?\d+)?\s*(\"|''|\u201d|-?inch(es)?\b|cm\b|ft\b|feet\b|[xXwWhHdDlL]\b).*$"
    parts = [re.sub(size, "", p, flags=re.I).strip(" -\u2013.") for p in re.split(r",|\s[-\u2013|]\s|\(|\bwith\b", t, flags=re.I)]; out = ""
    for p in [p for p in parts if p]:
        out = f"{out} {p}".strip()
        if NOUN.search(out): break                       # stop as soon as it says what the thing is
    return re.sub(r"\s+", " ", out)

def plain_background(it):
    """Room scenes and fabric close-ups teach the wrong thing, so we need clean corners."""
    if it["kind"] == "rug" or it["id"].startswith("cma"): return True      # nearly all rug photos are room scenes, so allow a few
    a = np.asarray(Image.open(RAW / "thumbs" / f"{it['id']}.jpg")); return sum(a[y, x].min() > 238 for y in (2, -3) for x in (2, -3)) >= 3

def style_space(v, kinds, centre=True):
    z = v.copy()
    if centre:
        for k in set(kinds): z[kinds == k] -= v[kinds == k].mean(0)
    else: z -= z.mean(0)
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    p = z @ vt[:DIMS].T; return (p / np.linalg.norm(p, axis=1, keepdims=True)).astype(np.float32), (s ** 2)[:DIMS].sum() / (s ** 2).sum()

def spread(v, n, seed=0):
    """Farthest-point order: keeps the unusual pieces, drops the hundredth plain grey sofa."""
    rng = np.random.default_rng(seed); out = [int(rng.integers(len(v)))]; near = v @ v[out[0]]
    while len(out) < min(n, len(v)):
        j = int(np.argmin(near)); out.append(j); near = np.maximum(near, v @ v[j]); near[out] = 9
        if near.min() > DUP: break
    return out

def display(it):
    p = IMG / f"{it['id']}.webp"
    if not p.exists():
        for _ in range(3):
            try:
                cut = RAW / "cut" / f"{it['id']}.png"
                im = Image.open(cut if cut.exists() else io.BytesIO(get(it["full"], 60).read())).convert("RGB"); im.thumbnail((640, 640), Image.LANCZOS); im.save(p, quality=80); break
            except Exception as e: err = e
        else: print("skip", it["id"], err); return None
    it["w"], it["h"] = Image.open(p).size; return it

if __name__ == "__main__":
    items = json.loads((RAW / "candidates.json").read_text(encoding="utf8")); V = np.load(RAW / "siglip2.npy"); D = np.load(RAW / "dinov2s.npy")
    ok = [i for i, it in enumerate(items) if not JUNK.search(re.sub(r"\b(with|w/|and|,|includes?|no)\b.*\bbulbs?\b.*", "", it["title"], flags=re.I)) and NOUN.search(clean(it["title"])) and plain_background(it) and (not it["id"].startswith("cma") or (RAW / "cut" / f"{it['id']}.png").exists())]; keep = []
    for k, cap in CAP.items():
        idx = np.array([i for i in ok if items[i]["kind"] == k])
        # half the places go to the most unusual pieces, half to a random draw, so it stays realistic
        a = idx[spread(V[idx], cap // 2)]; rest = np.setdiff1d(idx, a); np.random.default_rng(1).shuffle(rest); got = list(a)
        for i in rest:
            if len(got) >= cap: break
            if (V[got] @ V[i]).max() < DUP: got.append(i)
        keep += [int(i) for i in got]; print(k, len(idx), "->", len(got))
    # logos, "coming soon" cards and the like pass the checks above, so these were picked out by eye
    bad = {l.strip() for l in Path("scripts/not_furniture.txt").read_text(encoding="utf8").splitlines() if l and l[0] != "#"}
    keep = [i for i in keep if items[i]["id"] not in bad]
    with ThreadPoolExecutor(32) as ex: done = list(ex.map(display, [items[i] for i in keep]))
    keep = [i for i, d in zip(keep, done) if d]; items = [d for d in done if d]; kinds = np.array([i["kind"] for i in items])
    C, var = style_space(V[keep], kinds); R, _ = style_space(V[keep], kinds, centre=False); S, _ = style_space(D[keep], kinds); X = np.hstack([C, R]) / 2 ** .5
    from sklearn.manifold import TSNE
    xy = TSNE(perplexity=35, random_state=0, init="pca").fit_transform(X); xy = (xy - xy.min(0)) / np.ptp(xy, axis=0)   # only for drawing the map
    np.savez_compressed("data/style.npz", X=X, xy=xy.astype(np.float32)); np.savez_compressed("data/bench.npz", centred=C, raw=R, dino=S)
    for i in items: i.pop("thumb"); i["url"] = i.pop("full"); i["title"] = clean(i["title"])
    Path("data/catalog.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf8")
    names = {f"{i['id']}.webp" for i in items}
    for f in IMG.glob("*.webp"):
        if f.name not in names: f.unlink()               # photos from an earlier build
    print(len(items), "pieces, variance kept", round(float(var), 3), collections.Counter(i["source"] for i in items), "MB", sum(f.stat().st_size for f in IMG.iterdir()) / 1e6)
