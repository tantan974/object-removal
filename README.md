# object-removal

Remove an object from a photo with a click or a text prompt: Grounding DINO, then SAM 2, then mask refinement, then LaMa or Stable Diffusion inpainting, then paste back at full resolution. Evaluated on 200 ground-truth triplets.

![Original | LaMa | SD full-image | SD crop-and-paste | SD crop-and-paste + blending](results/demo_compare.png)
*One example (prompt "remote control"), not a result. Columns: original, LaMa, SD full-image, SD crop-and-paste, SD crop-and-paste + blending.*

## How it works

1. Mask. A click goes to SAM 2; a text prompt goes to Grounding DINO for a box, and the box to SAM 2.
2. Refine. Fill holes, dilate, optionally extend downward for shadows, feather the edge.
3. Inpaint. LaMa, or Stable Diffusion 1.5 inpainting. For SD, the image is cropped around the mask (+30% context), inpainted at 512 px, resized back and pasted in.
4. Blend. Match colour to a ring around the mask and composite with the soft mask at full resolution.

## Results

200 triplets: a COCO object pasted onto another COCO photo, with the clean photo as ground truth. Metrics are computed inside the mask. Details: [`results/results.md`](results/results.md).

| Method | LPIPS (95% CI) | PSNR | SSIM | s / image |
|---|---|---|---|---|
| LaMa | 0.319 (0.298-0.340) | 19.70 | 0.421 | 0.19 |
| SD full-image | 0.331 (0.312-0.352) | 18.19 | 0.379 | 5.48 |
| SD crop-and-paste | 0.475 (0.445-0.507) | 13.90 | 0.251 | 5.61 |
| SD crop-and-paste + blending | 0.470 (0.439-0.502) | 13.99 | 0.250 | 4.44 |

- LaMa is best and about 25x faster. It is statistically tied with SD full-image on LPIPS.
- Crop-and-paste was clearly worse, which I did not expect. Blending changed little.
- Timings were measured on an RTX 4060 laptop GPU with 30 SD steps and are noisy by about a second.

## Ablations (first 50 triplets, LPIPS, lower is better)

| Experiment | Result |
|---|---|
| Mask dilation 0/5/15/30 px | No dilation is much worse. 5 px was best (LaMa 0.239, SD 0.334). The default of 15 px was not re-tuned on this data. |
| Diffusion steps 10/20/30/50 | Steady improvement: 0.546, 0.488, 0.466, 0.416, with no saturation by 50 steps. |
| Crop context 0.1/0.3/0.6/1.0 | More context is better: 0.506, 0.466, 0.442, 0.328. Consistent with SD hallucinating when it sees little surrounding, but not tested directly. |

Charts are in `results/ablation_*.png`.
