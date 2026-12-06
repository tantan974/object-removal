"""End to end: SAM mask -> refine -> inpaint -> colour match -> soft paste at full resolution."""
import numpy as np
from PIL import Image
from .blend import match_color, paste_back
from .masks import refine_mask


def remove_object(image, mask, inpaint_fn, refine=None, ring_px=25, soft_blend=True):
    """image: PIL RGB; mask: uint8 0/255 raw SAM mask; inpaint_fn(rgb_uint8, hard_mask) -> rgb_uint8 (same size).
    soft_blend=False gives the plain hard paste used by the sd_full / sd_crop baselines.
    Returns (result PIL, inpaint_mask uint8)."""
    refine = refine or {}
    rgb = np.array(image.convert("RGB"))
    # Pixel settings are defined for a ref_side-px image (COCO ~640) and scale with the image,
    # otherwise 15 px is a hair-thin margin on a 3000 px photo and the object's fuzzy edge leaks into the fill.
    sc = max(rgb.shape[:2]) / refine.get("ref_side", 640)
    hard, alpha = refine_mask(mask, round(refine.get("dilate_px", 15) * sc), round(refine.get("down_px", 0) * sc),
                              refine.get("feather_sigma", 5) * sc, refine.get("fill_holes", True))
    ring_px = round(ring_px * sc)
    filled = inpaint_fn(rgb, hard)
    if soft_blend:
        filled = match_color(filled, rgb, hard, ring_px)
    else:
        alpha = (hard > 127).astype(np.float32)          # hard paste: no feathering, no colour matching
    # With soft blending alpha is feathered, so the fill fades into the original.
    return Image.fromarray(paste_back(rgb, filled, alpha)), hard
