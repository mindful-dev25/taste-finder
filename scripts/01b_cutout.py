"""Put museum pieces on a white background.

Museum photos have grey studio backdrops and shop photos are on white. Left alone, the vision
model would partly learn "grey backdrop" and call it a taste for antiques.
"""
import importlib, io, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image
get = importlib.import_module("01_collect").get
RAW = Path("data/raw"); CUT = RAW / "cut"; CUT.mkdir(exist_ok=True)

if __name__ == "__main__":
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    s = ort.InferenceSession(str(RAW / "models/isnet.onnx"), so, providers=["CPUExecutionProvider"])
    items = [i for i in json.loads((RAW / "candidates.json").read_text(encoding="utf8")) if i["id"].startswith("cma") and not (CUT / f"{i['id']}.png").exists()]
    def load(it):
        try: return it, Image.open(io.BytesIO(get(it["full"], 60).read())).convert("RGB")
        except Exception as e: print("skip", it["id"], e); return it, None
    with ThreadPoolExecutor(8) as ex:
        for it, im in ex.map(load, items):
            if im is None: continue
            im.thumbnail((900, 900), Image.LANCZOS)
            x = np.asarray(im.resize((1024, 1024), Image.BILINEAR), np.float32); x = (x / x.max() - .5).transpose(2, 0, 1)[None]
            m = s.run(None, {s.get_inputs()[0].name: x})[0][0, 0]; m = (m - m.min()) / (np.ptp(m) + 1e-9)
            mask = Image.fromarray((np.clip((m - .15) / .7, 0, 1) * 255).astype(np.uint8)).resize(im.size, Image.LANCZOS)
            box = mask.point(lambda v: 255 * (v > 40)).getbbox()
            if not box or np.asarray(mask).mean() < 12: print("skip, no clear object", it["id"]); continue
            out = Image.new("RGB", im.size, "white"); out.paste(im, mask=mask); out = out.crop(box)
            pad = int(max(out.size) * .04); sheet = Image.new("RGB", (out.width + 2 * pad, out.height + 2 * pad), "white"); sheet.paste(out, (pad, pad))
            sheet.save(CUT / f"{it['id']}.png"); t = sheet.copy(); t.thumbnail((384, 384)); t.save(RAW / "thumbs" / f"{it['id']}.jpg", quality=92)
    print("cut out", len(list(CUT.glob("*.png"))))
