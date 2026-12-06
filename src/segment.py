"""SAM 2 wrapper: clicks and/or a box -> binary mask (uint8 0/255, same HxW as the image)."""
import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor


class Segmenter:
    def __init__(self, model_id="facebook/sam2.1-hiera-small", device="cuda"):
        self.device = device
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def segment(self, image, points=None, labels=None, box=None):
        """image: PIL RGB. points: [(x, y), ...] in pixels. labels: 1 = on object, 0 = background.
        box: (x1, y1, x2, y2). Returns (best_mask, all_masks, scores)."""
        assert points or box, "need at least one click or a box"
        kwargs = {}
        if points:
            labels = labels or [1] * len(points)
            # HF nesting: [image][object][point] -> (x, y)
            kwargs["input_points"] = [[[list(map(float, p)) for p in points]]]
            kwargs["input_labels"] = [[list(map(int, labels))]]
        if box:
            kwargs["input_boxes"] = [[list(map(float, box))]]
        inputs = self.processor(images=image, return_tensors="pt", **kwargs).to(self.device)
        # One ambiguous click -> 3 candidates (part / object / group); extra prompts disambiguate.
        multimask = box is None and len(points) == 1
        out = self.model(**inputs, multimask_output=multimask)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0][0]
        scores = out.iou_scores.float().cpu().numpy().reshape(-1)
        masks = (masks.numpy() > 0).astype(np.uint8) * 255      # (n_candidates, H, W)
        best = int(scores.argmax())
        return masks[best], masks, scores


def overlay(image, mask, points=None, color=(255, 0, 0), alpha=0.5):
    """Red mask overlay + click markers, for previews."""
    arr = np.array(image.convert("RGB")).astype(np.float32)
    m = (mask > 127)[..., None]
    arr = np.where(m, arr * (1 - alpha) + np.array(color) * alpha, arr).astype(np.uint8)
    out = Image.fromarray(arr)
    if points:
        from PIL import ImageDraw
        d = ImageDraw.Draw(out)
        for x, y in points:
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(0, 255, 0), outline=(0, 0, 0), width=2)
    return out
