"""Text prompt -> boxes with Grounding DINO. Boxes then go to SAM 2 as box prompts."""
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


class Grounder:
    def __init__(self, model_id="IDEA-Research/grounding-dino-tiny", device="cuda"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def detect(self, image, text, box_threshold=0.35, text_threshold=0.25):
        """Returns a list of (box_xyxy, score), best first. Grounding DINO wants lowercase text ending in '.'"""
        text = text.lower().strip()
        if not text.endswith("."):
            text += "."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=box_threshold, text_threshold=text_threshold,
            target_sizes=[(image.height, image.width)])[0]
        dets = [(b.tolist(), float(s)) for b, s in zip(res["boxes"], res["scores"])]
        return sorted(dets, key=lambda d: -d[1])
