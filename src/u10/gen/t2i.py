"""Generate counterfactual Waterbirds samples with text-to-image diffusion.

Two rare combinations are generated:
    waterbird on land      (label=waterbird, place=land)
    landbird on water      (label=landbird, place=water)

Prompt sets
    base      original prompts (v3)
    style     species-specific prompts + low-quality/cluttered style words
"""
import json
import numpy as np
import torch
from PIL import Image

from u10.utils import ensure_dir

NEGATIVE = ("text, watermark, letters, signature, blurry, low quality, "
            "cartoon, painting, deformed")

# each entry: (label, place, [prompts], extra_negative)
PROMPT_SETS = {
    "base": [
        (1, 0, ["a photo of a waterbird standing on green grass, dry land, meadow, "
                "natural habitat, realistic photograph"],
         "water, lake, river, pond, ocean, sea, stream, reflection, swimming, wet"),
        (0, 1, ["a photo of a landbird standing in shallow water, lake surface, "
                "wetland, reflections, realistic photograph"],
         "grass, lawn, meadow, dry land, soil, dirt, tree branch, forest"),
    ],
    "style": [
        (1, 0, [
            "a photo of a duck standing on green grass, dry land, low resolution, "
            "natural wildlife photograph, cluttered background",
            "a photo of a gull standing on dry soil, meadow, low resolution, "
            "wildlife photograph, cluttered background",
            "a photo of a heron standing on grass, field, low resolution, "
            "wildlife photograph, blurred background",
            "a photo of a goose standing on dry land, lawn, low resolution, "
            "amateur wildlife photo, cluttered background",
            "a photo of a coot standing on grass, low resolution, natural "
            "wildlife photograph, cluttered background",
            "a photo of a moorhen standing on soil, dry land, low resolution, "
            "wildlife photograph, cluttered background",
        ],
         "water, lake, river, pond, ocean, sea, stream, reflection, swimming, wet, "
         "studio, clean background, bokeh, illustration, cartoon"),
        (0, 1, [
            "a photo of a sparrow standing in shallow water, low resolution, "
            "natural wildlife photograph, cluttered background",
            "a photo of a finch standing in puddle water, low resolution, "
            "wildlife photograph, cluttered background",
            "a photo of a warbler standing in water, lake, low resolution, "
            "wildlife photograph, blurred background",
            "a photo of a cardinal standing in shallow water, low resolution, "
            "amateur wildlife photo, cluttered background",
            "a photo of a jay standing in water, wetland, low resolution, "
            "natural wildlife photograph, cluttered background",
            "a photo of an oriole standing in shallow water, lake, low resolution, "
            "wildlife photograph, cluttered background",
        ],
         "grass, lawn, meadow, dry land, soil, dirt, tree branch, forest, "
         "studio, clean background, bokeh, illustration, cartoon"),
    ],
}


class T2IGenerator:
    def __init__(self, model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
                 device=None, steps=25, guidance=7.5, out_size=512):
        from diffusers import AutoPipelineForText2Image

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        kw = dict(torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                  safety_checker=None, requires_safety_checker=False)
        if self.device.type == "cuda":
            kw["variant"] = "fp16"
        self.pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kw).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.steps = steps
        self.guidance = guidance
        self.out_size = out_size

    @torch.no_grad()
    def sample(self, prompt, n, batch=8, seed=0, out_size=224, extra_negative=""):
        """prompt may be a string or a list (cycled over the batch)."""
        torch.manual_seed(seed)
        neg = f"{NEGATIVE}, {extra_negative}" if extra_negative else NEGATIVE
        prompts = [prompt] * n if isinstance(prompt, str) else \
            [prompt[i % len(prompt)] for i in range(n)]
        imgs = []
        for i in range(0, n, batch):
            k = min(batch, n - i)
            out = self.pipe(
                prompt=prompts[i:i + k],
                negative_prompt=[neg] * k,
                num_inference_steps=self.steps,
                guidance_scale=self.guidance,
                height=self.out_size,
                width=self.out_size,
            ).images
            imgs += [np.asarray(im.resize((out_size, out_size), Image.BICUBIC))
                     for im in out]
            print(f"[t2i] {min(i + k, n)}/{n}", flush=True)
        return np.stack(imgs) if imgs else np.empty((0, out_size, out_size, 3), np.uint8)


def generate_counterfactual(out_dir, per_combo, model_id, steps=25, guidance=7.5,
                            seed=0, device=None, batch=8, prompt_set="base"):
    out_dir = ensure_dir(out_dir)
    combos = PROMPT_SETS[prompt_set]
    gen = T2IGenerator(model_id=model_id, device=device, steps=steps,
                       guidance=guidance)
    xs, ys, ps = [], [], []
    for li, (label, place, prompts, extra_neg) in enumerate(combos):
        imgs = gen.sample(prompts, per_combo, batch=batch, seed=seed + li,
                          extra_negative=extra_neg)
        xs.append(imgs)
        ys.append(np.full(len(imgs), label, dtype=np.int16))
        ps.append(np.full(len(imgs), place, dtype=np.int16))
    x, y, p = np.concatenate(xs), np.concatenate(ys), np.concatenate(ps)
    np.save(out_dir / "syn_x.npy", x)
    np.save(out_dir / "syn_y.npy", y)
    np.save(out_dir / "syn_place.npy", p)
    with open(out_dir / "syn_meta.json", "w", encoding="utf-8") as f:
        json.dump({"n": int(len(x)), "per_combo": per_combo, "model": model_id,
                   "steps": steps, "guidance": guidance, "seed": seed,
                   "prompt_set": prompt_set}, f)
    print(f"[t2i] generated {len(x)} images (prompt_set={prompt_set})", flush=True)
    return x, y, p
