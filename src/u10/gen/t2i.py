"""Generate counterfactual Waterbirds samples with text-to-image diffusion.

We ask for the two combinations that are rare in the training set:
    waterbird on land      (label=waterbird, place=land)
    landbird on water      (label=landbird, place=water)
No mask, detector or donor image is involved: the model simply generates the
counterfactual combination from the prompt, which is what diffusion does best.
"""
import json
import numpy as np
import torch
from PIL import Image

from u10.utils import ensure_dir

# (label, place, prompt)
COMBOS = [
    (1, 0, "a photo of a waterbird standing on green grass, dry land, meadow, "
           "natural habitat, realistic photograph"),
    (0, 1, "a photo of a landbird standing in shallow water, lake surface, "
           "wetland, reflections, realistic photograph"),
]
NEGATIVE = ("text, watermark, letters, signature, blurry, low quality, "
            "cartoon, painting, deformed")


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
    def sample(self, prompt, n, batch=8, seed=0, out_size=224):
        torch.manual_seed(seed)
        imgs = []
        for i in range(0, n, batch):
            k = min(batch, n - i)
            out = self.pipe(
                prompt=[prompt] * k,
                negative_prompt=[NEGATIVE] * k,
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
                            seed=0, device=None, batch=8):
    """Generate `per_combo` images for each rare (label, place) combination."""
    out_dir = ensure_dir(out_dir)
    gen = T2IGenerator(model_id=model_id, device=device, steps=steps,
                       guidance=guidance)
    xs, ys, ps = [], [], []
    for li, (label, place, prompt) in enumerate(COMBOS):
        imgs = gen.sample(prompt, per_combo, batch=batch, seed=seed + li)
        xs.append(imgs)
        ys.append(np.full(len(imgs), label, dtype=np.int16))
        ps.append(np.full(len(imgs), place, dtype=np.int16))
    x, y, p = np.concatenate(xs), np.concatenate(ys), np.concatenate(ps)
    np.save(out_dir / "syn_x.npy", x)
    np.save(out_dir / "syn_y.npy", y)
    np.save(out_dir / "syn_place.npy", p)
    with open(out_dir / "syn_meta.json", "w", encoding="utf-8") as f:
        json.dump({"n": int(len(x)), "per_combo": per_combo, "model": model_id,
                   "steps": steps, "guidance": guidance, "seed": seed}, f)
    print(f"[t2i] generated {len(x)} images", flush=True)
    return x, y, p
