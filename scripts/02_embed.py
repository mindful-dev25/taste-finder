"""Embed every candidate with two vision models.

SigLIP 2 is what the product uses. DINOv2 is used ONLY to simulate designers in the
benchmark, so a method can't look good just because the test shares its embedding space.
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image

RAW = Path("data/raw")
MODELS = {"siglip2": dict(size=224, crop=224, mean=[.5] * 3, std=[.5] * 3),
          "dinov2s": dict(size=256, crop=224, mean=[.485, .456, .406], std=[.229, .224, .225])}

def load(path, c):
    im = Image.open(path).convert("RGB")
    side = max(im.size); sq = Image.new("RGB", (side, side), im.getpixel((2, 2)))   # pad, so long sofas aren't squashed
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    sq = sq.resize((c["crop"],) * 2, Image.BICUBIC)
    return ((np.asarray(sq, np.float32) / 255 - c["mean"]) / c["std"]).transpose(2, 0, 1).astype(np.float32)

if __name__ == "__main__":
    items = json.loads((RAW / "candidates.json").read_text(encoding="utf8"))
    name = sys.argv[1]; c = MODELS[name]
    only = sys.argv[2] if len(sys.argv) > 2 else ""            # e.g. "cma": redo just the museum rows
    rows = [n for n, it in enumerate(items) if it["id"].startswith(only)]; items = [items[n] for n in rows]
    so = ort.SessionOptions(); so.intra_op_num_threads = 10
    s = ort.InferenceSession(str(RAW / "models" / f"{name}.onnx"), so, providers=["CPUExecutionProvider"])
    outs = [o.name for o in s.get_outputs()]; pick = "pooler_output" if "pooler_output" in outs else outs[0]
    vecs, t = [], time.time()
    with ThreadPoolExecutor(6) as ex:
        for i in range(0, len(items), 32):
            x = np.stack(list(ex.map(lambda it: load(RAW / "thumbs" / f"{it['id']}.jpg", c), items[i:i + 32])))
            y = s.run([pick], {s.get_inputs()[0].name: x})[0]
            vecs.append(y[:, 0] if y.ndim == 3 else y)          # DINOv2: CLS token
            if i % 1600 == 0: print(name, i, len(items), round(time.time() - t), "s", flush=True)
    v = np.concatenate(vecs); v /= np.linalg.norm(v, axis=1, keepdims=True)
    if only: old = np.load(RAW / f"{name}.npy"); old[rows] = v; v = old
    np.save(RAW / f"{name}.npy", v.astype(np.float32)); print("done", v.shape)
