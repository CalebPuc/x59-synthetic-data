"""Generate synthetic X-59 images with Stable Diffusion (plain, or with the X-59 LoRA).

Images go to data/synthetic/<set>/NNNN.png. Rerunning continues where it stopped.

Usage:
    python -m src.generate --method text
    python -m src.generate --method lora --shots 10

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
[TODO 9 written by: Caleb Pucylowski]
"""
import argparse
import json
import time

import torch
from diffusers import StableDiffusionPipeline

from . import config


def make_images(pipe, name, start, count, guidance, steps, extra=None):
    """Generate `count` images of one subject (here, the X-59).

    Args:
        pipe:     StableDiffusionPipeline (already on the GPU)
        name:     what to draw, e.g. config.RARE_NAME
        start:    number of the first image (used for prompts and seeds)
        count:    how many images to make in this call
        guidance: classifier-free guidance scale (HW7 Task 2)
        steps:    number of denoising steps
        extra:    dict of extra keyword arguments to pass to pipe (LoRA strength), or None
    Returns:
        list of `count` PIL images
    """
    # ---------------------------------------------------------------- TODO 9
    #   1. build a list of `count` prompts. Image number (start + j) should use
    #      config.PROMPT_TEMPLATES[(start + j) % len(config.PROMPT_TEMPLATES)].format(name)
    #      so the prompts rotate for variety.
    #   2. build a list of `count` random generators, one per image, each seeded with
    #      its own image number so every image is reproducible:
    #      torch.Generator(device=...).manual_seed(<seed>), using pipe.device
    #   3. call the pipeline like in HW7 Task 2, passing the prompt list,
    #      num_inference_steps=steps, guidance_scale=guidance, generator=<your list>,
    #      plus **(extra or {}), and return the .images list  
    templates = config.PROMPT_TEMPLATES
    prompts = [templates[(start + j) % len(templates)].format(name) for j in range(count)]
    generators = [torch.Generator(device=pipe.device).manual_seed(start + j) for j in range(count)]
    result = pipe(prompts,
                  num_inference_steps=steps,
                  guidance_scale=guidance,
                  generator=generators,
                  **(extra or {}))
    return result.images


# ======================================================================
# Provided below.
# ======================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["text", "lora"], required=True)
    p.add_argument("--shots", type=int, default=10, help="which LoRA (lora only)")
    p.add_argument("--n", type=int, default=config.N_GENERATE)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lora_scale", type=float, default=0.8)
    a = p.parse_args()

    set_name = "text" if a.method == "text" else f"lora_k{a.shots}"
    folder = config.SYN_DIR / set_name
    folder.mkdir(parents=True, exist_ok=True)
    i = len(list(folder.glob("*.png")))
    if i >= a.n:
        print(f"{set_name}: already has {i} images"); return
    pipe = StableDiffusionPipeline.from_pretrained(config.SD_MODEL_ID, torch_dtype=torch.float16,
                                                   safety_checker=None, requires_safety_checker=False)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    extra = None
    if a.method == "lora":
        pipe.load_lora_weights(str(config.LORA_DIR / f"k{a.shots}"))
        extra = {"cross_attention_kwargs": {"scale": a.lora_scale}}   # LoRA strength

    print(f"{set_name}: {a.n - i} images to make")
    made, seconds = 0, 0.0
    while i < a.n:
        n = min(a.batch, a.n - i)
        t0 = time.time()
        images = make_images(pipe, config.RARE_NAME, i, n, a.guidance, a.steps, extra)
        seconds += time.time() - t0
        for j, img in enumerate(images):
            img.resize((256, 256)).save(folder / f"{i + j:04d}.png")
        i, made = i + n, made + n

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)   # generation speed ("inference time" rubric item)
    with open(config.RESULTS_DIR / f"generation_{set_name}.json", "w") as f:
        json.dump({"images": made, "seconds_per_image": round(seconds / made, 3),
                   "gpu": torch.cuda.get_device_name(0)}, f, indent=2)


if __name__ == "__main__":
    main()
