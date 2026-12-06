"""LaMa (big-lama, TorchScript) inpainting. Fully convolutional, so any size works if divisible by 8."""
import urllib.request
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


class Lama:
    def __init__(self, url, path="checkpoints/big-lama.pt", device="cuda", max_side=1024):
        p = ROOT / path
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading LaMa weights (~200 MB) to {p}")
            urllib.request.urlretrieve(url, str(p) + ".part")   # atomic: an interrupted download never looks complete
            Path(str(p) + ".part").replace(p)
        self.model = torch.jit.load(str(p), map_location=device).eval()
        self.device, self.max_side = device, max_side

    @torch.inference_mode()
    def inpaint(self, image, mask):
        """image: RGB uint8 (H, W, 3); mask: uint8 0/255 (H, W). Returns RGB uint8 at the SAME size.
        Large images are downscaled for the model and the result upscaled back."""
        h, w = mask.shape
        s = min(1.0, self.max_side / max(h, w))
        if s < 1.0:
            image = cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        hh, ww = mask.shape
        ph, pw = (-hh) % 8, (-ww) % 8                       # pad to a multiple of 8
        img = np.pad(image, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        msk = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255).to(self.device)
        m = torch.from_numpy((msk > 127).astype(np.float32))[None, None].to(self.device)
        out = self.model(x, m)[0].permute(1, 2, 0).cpu().numpy()
        out = np.clip(out * 255, 0, 255).astype(np.uint8)[:hh, :ww]
        if s < 1.0:
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        return out
