"""Mask utilities. Binary masks are uint8 0/255 (H, W); soft alphas are float32 in [0, 1]."""
import cv2
import numpy as np
from scipy import ndimage


def dilate(mask, px):
    if px <= 0:
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask, k)


def extend_down(mask, px):
    """Grow the mask downward only (shadows fall below objects). Every mask pixel is copied
    to the px pixels beneath it. Implemented as a dilation with a kernel anchored at its bottom."""
    if px <= 0:
        return mask.copy()
    k = np.ones((px + 1, 1), np.uint8)
    return cv2.dilate(mask, k, anchor=(0, px))


def fill_holes(mask):
    return (ndimage.binary_fill_holes(mask > 127) * 255).astype(np.uint8)


def feather(mask, sigma):
    """Binary mask -> soft alpha in [0, 1] by Gaussian blur (used to blend inpainted pixels back)."""
    m = (mask > 127).astype(np.float32)
    if sigma <= 0:
        return m
    return np.clip(cv2.GaussianBlur(m, (0, 0), sigma), 0, 1)


def refine_mask(mask, dilate_px=15, down_px=0, feather_sigma=5, fill=True):
    """SAM mask -> (inpaint_mask uint8, alpha float32).
    inpaint_mask is what the inpainter must fill; alpha is the soft version for blending."""
    m = (mask > 127).astype(np.uint8) * 255
    if fill:
        m = fill_holes(m)
    m = dilate(m, dilate_px)
    m = extend_down(m, down_px)
    return m, feather(m, feather_sigma)


def bbox(mask, pad=0):
    """(x1, y1, x2, y2) of the mask (x2, y2 exclusive), clipped to the image. None if empty."""
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    return (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
            min(xs.max() + 1 + pad, w), min(ys.max() + 1 + pad, h))
