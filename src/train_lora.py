"""Teach Stable Diffusion 1.5 what the X-59 looks like from its k real photos, using LoRA.

Only small LoRA adapter weights inside the UNet's attention layers are trained;
the rest of Stable Diffusion stays frozen. Memory settings for an 11 GB GPU:
16-bit frozen weights, 32-bit LoRA weights, gradient checkpointing, and
gradient accumulation.

Usage:
    python -m src.train_lora --shots 10

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
[TODO 8 written by: Caleb Pucylowski]
"""
import argparse
import json
import random

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTokenizer

from . import config
from PIL import Image

from .data import x59_train_photos


def diffusion_loss(unet, noise_scheduler, latents, text_emb):
    """The Stable Diffusion training objective for one batch.

    Args:
        unet:            the UNet (with LoRA adapters) that predicts noise
        noise_scheduler: DDPMScheduler; noise_scheduler.config.num_train_timesteps == 1000
        latents:         clean image latents from the VAE, shape (B, 4, 64, 64)
        text_emb:        prompt embedding, shape (B, 77, 768)
    Returns:
        scalar loss tensor (must still be connected to the graph so .backward() works)
    """
    # ---------------------------------------------------------------- TODO 8
    # This is the same idea as your HW7 Part 1 training loop, now in latent space:
    #   1. noise = random Gaussian noise with the same shape as latents
    #   2. t = random integer timesteps, one per image in the batch,
    #      in [0, num_train_timesteps), on the same device as latents (dtype long)
    #   3. noisy = forward diffusion of latents to timestep t
    #      (you may use noise_scheduler.add_noise(latents, noise, t), which applies
    #       x_t = sqrt(alpha_t) * x_0 + sqrt(1 - alpha_t) * noise, the HW7 formula)
    #   4. pred = unet(noisy, t, encoder_hidden_states=text_emb).sample
    #   5. return the mean squared error between pred and the TRUE noise
    #      (convert both to float32 first with .float() for a stable loss)
    noise = torch.randn_like(latents)
    t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device).long()
    noisy = noise_scheduler.add_noise(latents, noise, t)
    pred = unet(noisy, t, encoder_hidden_states=text_emb).sample
    return F.mse_loss(pred.float(), noise.float())


# ======================================================================
# Provided below: loading Stable Diffusion, adding LoRA, the loop, saving.
# ======================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    a = p.parse_args()

    out_dir = config.LORA_DIR / f"k{a.shots}"
    if (out_dir / "pytorch_lora_weights.safetensors").exists():
        print(f"{out_dir} already trained, skipping"); return
    torch.manual_seed(0); random.seed(0)
    device, fp16 = "cuda", torch.float16

    # the same k real X-59 photos the classifier trains on
    photos = [Image.open(f).convert("RGB") for f in x59_train_photos(a.shots)]
    prompt = config.PROMPT_TEMPLATES[0].format(config.RARE_NAME)
    print(f"LoRA for '{config.RARE_NAME}' from {len(photos)} photos")

    sd = config.SD_MODEL_ID
    tokenizer = CLIPTokenizer.from_pretrained(sd, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(sd, subfolder="text_encoder").to(device, dtype=fp16)
    vae = AutoencoderKL.from_pretrained(sd, subfolder="vae", torch_dtype=fp16).to(device)
    unet = UNet2DConditionModel.from_pretrained(sd, subfolder="unet", torch_dtype=fp16).to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(sd, subfolder="scheduler")
    for m in (text_encoder, vae, unet):
        m.requires_grad_(False)

    # LoRA on the attention projections, like HW6's LoraConfig on q/k/v
    unet.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    for prm in lora_params:
        prm.data = prm.data.float()
    unet.enable_gradient_checkpointing()
    unet.train()
    n_lora, n_all = sum(p.numel() for p in lora_params), sum(p.numel() for p in unet.parameters())
    print(f"training {n_lora:,} LoRA parameters = {100 * n_lora / n_all:.2f}% of the UNet")

    optimizer = torch.optim.AdamW(lora_params, lr=a.lr)
    scaler = torch.amp.GradScaler("cuda")
    tf = transforms.Compose([transforms.Resize(512), transforms.RandomCrop(512),
                             transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                             transforms.Normalize([0.5], [0.5])])   # VAE expects [-1, 1]
    with torch.no_grad():
        ids = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids.to(device)
        text_emb = text_encoder(ids)[0]

    losses = []
    for step in range(1, a.steps + 1):
        total = 0.0
        for _ in range(a.grad_accum):                 # gradient accumulation
            image = tf(random.choice(photos)).unsqueeze(0).to(device, dtype=fp16)
            with torch.no_grad():                     # VAE encode: image -> latent
                latents = vae.encode(image).latent_dist.sample() * vae.config.scaling_factor
            with torch.autocast("cuda", dtype=fp16):
                loss = diffusion_loss(unet, noise_scheduler, latents, text_emb) / a.grad_accum
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
        losses.append(total)
        if step % 50 == 0:
            print(f"step {step}/{a.steps}  loss {sum(losses[-50:]) / 50:.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(out_dir), safe_serialization=True,
        unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)))
    with open(out_dir / "info.json", "w") as f:
        json.dump({"class": config.RARE_NAME, "shots": a.shots, "steps": a.steps,
                   "lora_params": n_lora, "losses": losses}, f)
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
