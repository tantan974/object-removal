"""Run the evaluation. Resumable: finished (group, method, setting) blocks in results/per_image.csv are skipped.
  python scripts/evaluate.py                 # main comparison + both ablations (~1-1.5 h on a 4060)
  python scripts/evaluate.py --n 8 --out results_smoke   # tiny smoke test
Groups: main = 4 methods x all triplets; dilation = {lama, sd_crop_blend} x dilations; steps = sd_crop_blend x steps;
context = sd_crop_blend x crop context padding.
The mask given to every method is the GROUND-TRUTH mask (so we score inpainting, not segmentation)."""
import argparse, copy, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from PIL import Image
from src.config import load_config, ROOT
from src.methods import METHODS, build_method
from src.metrics import MaskedLPIPS, psnr_in_mask, ssim_in_mask
from src.pipeline import remove_object

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, help="use only the first N triplets (main group)")
ap.add_argument("--groups", nargs="+", default=["main", "dilation", "steps", "context"])
ap.add_argument("--out", default="results")
a = ap.parse_args()
cfg = load_config(); ec = cfg["eval"]
out_dir = ROOT / a.out; out_dir.mkdir(exist_ok=True)
csv_path = out_dir / "per_image.csv"
rows = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame(
    columns=["group", "method", "setting", "id", "lpips", "psnr", "ssim", "seconds"])
ev = ROOT / cfg["evalset"]["dir"]
n_all = a.n or len(list(ev.glob("*_mask.png")))
n_abl = min(ec["ablation_n"], n_all)
load = lambda i, k: np.array(Image.open(ev / f"{i:04d}_{k}.png").convert("RGB" if k != "mask" else "L"))

plan = [("main", m, "-", {}, n_all) for m in METHODS]
plan += [("dilation", m, f"dilate={d}", {"dilate_px": d}, n_abl) for d in ec["dilations"] for m in ("lama", "sd_crop_blend")]
plan += [("steps", "sd_crop_blend", f"steps={s}", {"steps": s}, n_abl) for s in ec["steps"]]
plan += [("context", "sd_crop_blend", f"context={c}", {"context": c}, n_abl) for c in ec["contexts"]]
plan = [p for p in plan if p[0] in a.groups]

models, lp = {}, MaskedLPIPS(cfg["device"])
sync = torch.cuda.synchronize if cfg["device"] == "cuda" else (lambda: None)
for group, method, setting, over, n in plan:
    done = rows[(rows.group == group) & (rows.method == method) & (rows.setting == setting)]
    if len(done) >= n:
        print(f"skip {group}/{method}/{setting}"); continue
    rows = rows.drop(done.index)
    run_cfg = copy.deepcopy(cfg)
    if "context" in over: run_cfg["sd"]["context"] = over["context"]
    fn, soft = build_method(method, run_cfg, models)
    if "sd" in models: models["sd"].steps = over.get("steps", cfg["sd"]["steps"])   # reset: a steps run must not leak into later groups
    ref = dict(cfg["refine"]); ref.update({k: v for k, v in over.items() if k == "dilate_px"})
    new = []
    warm = Image.fromarray(load(0, "input")); wm = load(0, "mask"); remove_object(warm, wm, fn, ref, cfg["blend"]["ring_px"], soft)  # untimed warm-up
    for i in range(n):
        inp, gt, mask = Image.fromarray(load(i, "input")), load(i, "clean"), load(i, "mask")
        sync(); t = time.time()
        res, _ = remove_object(inp, mask, fn, ref, cfg["blend"]["ring_px"], soft)
        sync(); dt = time.time() - t
        pred = np.array(res)
        if group == "main":
            p = out_dir / "outputs" / method; p.mkdir(parents=True, exist_ok=True); res.save(p / f"{i:04d}.png")
        new.append(dict(group=group, method=method, setting=setting, id=i, lpips=lp(pred, gt, mask),
                        psnr=psnr_in_mask(pred, gt, mask), ssim=ssim_in_mask(pred, gt, mask), seconds=dt))
    rows = pd.concat([rows, pd.DataFrame(new)], ignore_index=True)
    rows.to_csv(csv_path, index=False)                      # save after every block -> safe to interrupt
    print(f"{group}/{method}/{setting}: LPIPS {np.mean([r['lpips'] for r in new]):.4f}  {np.mean([r['seconds'] for r in new]):.2f}s/img")
