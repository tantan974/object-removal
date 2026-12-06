"""Stable Diffusion 1.5 inpainting wrapper: works on one work_res x work_res image/mask pair."""
import numpy as np
import torch
from PIL import Image


class SDInpainter:
    def __init__(self, model_id, device="cuda", steps=30, guidance=7.5, prompt="", negative_prompt="", seed=0):
        from diffusers import StableDiffusionInpaintPipeline
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model_id, torch_dtype=dtype, variant="fp16" if device == "cuda" else None, safety_checker=None).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.device, self.steps, self.guidance = device, steps, guidance
        self.prompt, self.negative_prompt, self.seed = prompt, negative_prompt, seed

    @torch.inference_mode()
    def __call__(self, img, mask):
        """img: uint8 (S, S, 3); mask: uint8 0/255 (S, S). Returns uint8 (S, S, 3)."""
        gen = torch.Generator(self.device).manual_seed(self.seed)   # same seed every call -> reproducible
        s = img.shape[0]
        out = self.pipe(prompt=self.prompt, negative_prompt=self.negative_prompt,
                        image=Image.fromarray(img), mask_image=Image.fromarray(mask),
                        height=s, width=s, num_inference_steps=self.steps,
                        guidance_scale=self.guidance, generator=gen).images[0]
        return np.array(out)
