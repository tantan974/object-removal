"""Build the ground-truth triplets. python scripts/build_evalset.py [--n 200]
Downloads COCO val2017 annotations (~240 MB, once) and ~2n images (~160 KB each) into data/coco_cache."""
import argparse, json, sys, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from src.config import load_config, ROOT
from src.evalset import polygon_mask, paste_object

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int)
a = ap.parse_args()
cfg = load_config(); ec = cfg["evalset"]; n = a.n or ec["n"]
data = ROOT / "data"; cache = data / "coco_cache"; cache.mkdir(parents=True, exist_ok=True)
ann_json = data / "instances_val2017.json"
if not ann_json.exists():
    z = data / "annotations_trainval2017.zip"
    if not z.exists():
        print("downloading annotations (~240 MB)"); urllib.request.urlretrieve("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", z)
    with zipfile.ZipFile(z) as f: ann_json.write_bytes(f.read("annotations/instances_val2017.json"))
coco = json.load(open(ann_json))
imgs = {i["id"]: i for i in coco["images"]}
cats = {c["id"]: c["name"] for c in coco["categories"]}
lo, hi = ec["obj_area"]
cands = [x for x in coco["annotations"] if not x["iscrowd"] and isinstance(x["segmentation"], list) and lo <= x["area"] <= hi]
rng = np.random.default_rng(cfg["seed"])
picked = rng.choice(len(cands), n, replace=False)
objs = [cands[i] for i in picked]
bg_pool = sorted(imgs)
bg_ids = []
for o in objs:                                   # background must be a different image than the object's source
    while True:
        b = int(rng.choice(bg_pool))
        if b != o["image_id"] and b not in bg_ids: break
    bg_ids.append(b)

def fetch(i):
    p = cache / f"{i:012d}.jpg"
    if not p.exists(): urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{i:012d}.jpg", p)
    return p
need = sorted(set(bg_ids) | {o["image_id"] for o in objs})
with ThreadPoolExecutor(8) as ex: list(ex.map(fetch, need))
read = lambda i: cv2.cvtColor(cv2.imread(str(cache / f"{i:012d}.jpg")), cv2.COLOR_BGR2RGB)

out = ROOT / ec["dir"]; out.mkdir(parents=True, exist_ok=True); meta = []
for k, (o, b) in enumerate(zip(objs, bg_ids)):
    oi = read(o["image_id"]); om = polygon_mask(o["segmentation"], *oi.shape[:2])
    bg = read(b)
    comp, mask = paste_object(bg, oi, om, rng, ec["obj_size_frac"])
    for name, arr in (("input", comp), ("clean", bg), ("mask", mask)):
        cv2.imwrite(str(out / f"{k:04d}_{name}.png"), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr)
    meta.append({"id": k, "bg_image": b, "obj_image": o["image_id"], "category": cats[o["category_id"]],
                 "mask_area_frac": round(float((mask > 127).mean()), 4)})
json.dump(meta, open(out / "meta.json", "w"), indent=1)
print(f"{n} triplets -> {out}; mean mask area {np.mean([m['mask_area_frac'] for m in meta]) * 100:.1f}% of image")
