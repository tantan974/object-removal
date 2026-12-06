"""Metrics computed INSIDE the mask only (the rest of the image is identical by construction).
pred, gt: uint8 RGB (H, W, 3); mask: uint8 0/255 (H, W)."""
import numpy as np
import torch
from skimage.metrics import structural_similarity


def psnr_in_mask(pred, gt, mask):
    m = mask > 127
    mse = np.mean((pred[m].astype(np.float64) - gt[m].astype(np.float64)) ** 2)
    return 100.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim_in_mask(pred, gt, mask):
    # SSIM is computed on the whole image (it needs a window), then averaged over mask pixels only.
    _, smap = structural_similarity(gt, pred, channel_axis=2, full=True, win_size=7)
    return float(smap.mean(axis=2)[mask > 127].mean())


class MaskedLPIPS:
    """LPIPS (AlexNet) as a per-pixel map, averaged over the mask. Lower = perceptually closer to the truth."""
    def __init__(self, device="cuda"):
        import lpips
        self.net = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, pred, gt, mask):
        t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(self.device)
        d = self.net(t(pred), t(gt))[0, 0].cpu().numpy()          # (H, W) distance map
        return float(d[mask > 127].mean())
