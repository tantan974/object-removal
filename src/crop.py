"""Crop-and-paste geometry for diffusion inpainting (pure numpy/cv2, no models).

Why: SD works at 512x512. A small object in a 4000 px photo is a few pixels after downscaling the
whole image, so SD has no detail to work with. Cropping a square around the mask (plus context)
and resizing THAT to 512 gives the model the full resolution it needs, then we resize back and paste.
"""
import cv2
import numpy as np


def crop_box(mask, context=0.3, min_side=192):
    """Square crop (x1, y1, x2, y2) around the mask bbox, with `context` * (larger bbox side) of
    padding on every side, at least min_side wide, shifted to stay inside the image.
    Returns None if the mask doesn't fit in any square inside the image (caller falls back to full image)."""
    h, w = mask.shape
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return None
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    big = max(x2 - x1, y2 - y1)
    side = int(round(max(big * (1 + 2 * context), min_side)))
    side = min(side, h, w)
    if side < big:                         # mask bigger than the largest possible square
        return None
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    left = int(np.clip(cx - side // 2, 0, w - side))
    top = int(np.clip(cy - side // 2, 0, h - side))
    # shifting for the image border must not cut the mask off
    if left > x1 or top > y1 or left + side < x2 or top + side < y2:
        return None
    return left, top, left + side, top + side


def _resize(img, size, interp_down, interp_up):
    cur = img.shape[0]
    return cv2.resize(img, (size, size), interpolation=interp_down if size < cur else interp_up)


def crop_inpaint(rgb, mask, inpaint_fn, work_res=512, context=0.3, min_side=192):
    """rgb: uint8 (H, W, 3); mask: uint8 0/255. inpaint_fn(img, mask) works on work_res x work_res.
    Returns a full-size image equal to `rgb` outside the crop. Falls back to the whole image if needed."""
    box = crop_box(mask, context, min_side)
    if box is None:
        return full_inpaint(rgb, mask, inpaint_fn, work_res)
    x1, y1, x2, y2 = box
    side = x2 - x1
    c_img = _resize(rgb[y1:y2, x1:x2], work_res, cv2.INTER_AREA, cv2.INTER_CUBIC)
    c_msk = _resize(mask[y1:y2, x1:x2], work_res, cv2.INTER_NEAREST, cv2.INTER_NEAREST)
    out = inpaint_fn(c_img, c_msk)
    out = _resize(out, side, cv2.INTER_AREA, cv2.INTER_CUBIC)
    res = rgb.copy()
    res[y1:y2, x1:x2] = out
    return res


def full_inpaint(rgb, mask, inpaint_fn, work_res=512):
    """Baseline: squash the WHOLE image to work_res x work_res, inpaint, resize back (aspect not kept; SD copes)."""
    h, w = mask.shape
    img = cv2.resize(rgb, (work_res, work_res), interpolation=cv2.INTER_AREA)
    msk = cv2.resize(mask, (work_res, work_res), interpolation=cv2.INTER_NEAREST)
    out = inpaint_fn(img, msk)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
