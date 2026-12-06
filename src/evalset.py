"""Ground-truth triplets for object removal: (clean background, background + pasted COCO object, object mask).
Removing the pasted object should give back the clean background, so we can score inpainting objectively."""
import cv2
import numpy as np


def polygon_mask(segmentation, h, w):
    """COCO polygon list -> uint8 0/255 mask (crowd/RLE annotations are filtered out earlier)."""
    m = np.zeros((h, w), np.uint8)
    for poly in segmentation:
        pts = np.array(poly, np.float32).reshape(-1, 2).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
    return m


def paste_object(bg, obj_img, obj_mask, rng, size_frac=(0.12, 0.35)):
    """Cut the object out of obj_img (via obj_mask), rescale it, paste at a random spot fully inside bg.
    Returns (composite uint8, full-size mask uint8 0/255). Edge is anti-aliased with a 1 px blur."""
    ys, xs = np.where(obj_mask > 127)
    crop = obj_img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    m = obj_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    bh, bw = bg.shape[:2]
    target = rng.uniform(*size_frac) * min(bh, bw)
    s = min(target / max(crop.shape[:2]), (bh - 2) / crop.shape[0], (bw - 2) / crop.shape[1])
    nw, nh = max(int(crop.shape[1] * s), 8), max(int(crop.shape[0] * s), 8)
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    m = (cv2.resize(m, (nw, nh), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255
    x = int(rng.integers(0, bw - nw + 1)); y = int(rng.integers(0, bh - nh + 1))
    alpha = np.zeros((bh, bw), np.float32); alpha[y:y + nh, x:x + nw] = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.0)
    full = np.zeros_like(bg); full[y:y + nh, x:x + nw] = crop
    a = alpha[..., None]
    comp = np.clip(bg * (1 - a) + full * a + 0.5, 0, 255).astype(np.uint8)
    mask = np.zeros((bh, bw), np.uint8); mask[y:y + nh, x:x + nw] = m
    return comp, mask
