"""Colour matching and soft paste-back. Shared by every inpainting method."""
import cv2
import numpy as np


def ring_mask(mask, ring_px):
    """Pixels just outside the mask: the trusted context whose colours the fill should agree with."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    return (cv2.dilate(mask, k) > 127) & ~(mask > 127)


def match_color(inpainted, original, mask, ring_px=25):
    """Shift/scale inpainted colours so the ring around the mask has the same mean/std in both images.
    No-op when the model left the context untouched (LaMa); fixes the tint/brightness drift of SD's VAE."""
    ring = ring_mask(mask, ring_px)
    if ring.sum() < 50:
        return inpainted
    a = inpainted.astype(np.float32); b = original.astype(np.float32)
    out = a.copy()
    for c in range(3):
        mu_a, sd_a = a[..., c][ring].mean(), a[..., c][ring].std() + 1e-6
        mu_b, sd_b = b[..., c][ring].mean(), b[..., c][ring].std() + 1e-6
        gain = np.clip(sd_b / sd_a, 0.8, 1.25)               # clamp: never amplify noise wildly
        out[..., c] = (a[..., c] - mu_a) * gain + mu_b
    return np.clip(out, 0, 255).astype(np.uint8)


def paste_back(original, inpainted, alpha):
    """original/inpainted: uint8 (H, W, 3); alpha: float (H, W) soft mask. Pixels outside alpha stay bit-exact."""
    a = alpha[..., None].astype(np.float32)
    out = original.astype(np.float32) * (1 - a) + inpainted.astype(np.float32) * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
