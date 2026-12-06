"""Remove an object. Examples:
  python scripts/remove.py --image in.jpg --points 320,240 --out out.png
  python scripts/remove.py --image in.jpg --text "remote control" --out out.png
Methods: lama (default), sd_full, sd_crop, sd_crop_blend."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from src.config import load_config
from src.segment import Segmenter
from src.pipeline import remove_object

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--points", nargs="*", help="x,y clicks on the object")
ap.add_argument("--text", help="text prompt (Grounding DINO)")
ap.add_argument("--method", default="lama")
ap.add_argument("--dilate", type=int); ap.add_argument("--down", type=int)
ap.add_argument("--out", default="outputs/result.png")
a = ap.parse_args()
assert a.points or a.text, "give --points or --text"
cfg = load_config()
img = Image.open(a.image).convert("RGB")
seg = Segmenter(cfg["sam2"]["model_id"], cfg["device"])
if a.text:
    from src.ground import Grounder
    g = cfg["grounding"]
    dets = Grounder(g["model_id"], cfg["device"]).detect(img, a.text, g["box_threshold"], g["text_threshold"])
    assert dets, "nothing found for that text; try another phrase or use --points"
    mask, _, _ = seg.segment(img, box=dets[0][0])
else:
    mask, _, _ = seg.segment(img, [tuple(map(float, p.split(","))) for p in a.points])
ref = dict(cfg["refine"])
if a.dilate is not None: ref["dilate_px"] = a.dilate
if a.down is not None: ref["down_px"] = a.down
from src.methods import build_method, METHODS
assert a.method in METHODS, f"method must be one of {METHODS}"
fn, soft = build_method(a.method, cfg)
res, _ = remove_object(img, mask, fn, ref, cfg["blend"]["ring_px"], soft)
Path(a.out).parent.mkdir(parents=True, exist_ok=True); res.save(a.out); print("->", a.out)
