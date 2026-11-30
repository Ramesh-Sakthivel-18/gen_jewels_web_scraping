import os
import sys
import io
import math
import time
from pathlib import Path
from collections import Counter

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
import pandas as pd
from PIL import Image
from safetensors.torch import load_file

from diffusers import UNet2DConditionModel, DDPMScheduler, EulerDiscreteScheduler, AutoencoderKL, StableDiffusionXLPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
import bitsandbytes as bnb

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ==============================================================================
# 1. TRAINING MODE & PATH CONFIGURATION
# ==============================================================================
# STEP A: Keep True first to test on 3 images & verify LoRA .safetensors export (~1-2 mins).
# STEP B: Change to False to run full 4,273-image balanced training!
SMOKE_TEST_MODE = True
SMOKE_TEST_NUM_IMAGES = 3
SMOKE_TEST_MAX_STEPS = 12

# Paths (Matched to your local setup)
SDXL_BASE_DIR = Path(r"D:\ramesh\jewelry ipa\training\model\SDXL_base")
VAE_FP16_FIX_DIR = Path(r"D:\ramesh\jewelry ipa\training\model\sdxl-vae-fp16-fix")
MANIFEST_CSV = Path(r"D:\ramesh\jewelry ipa\training\cache_sdxl_1024\cached_dataset_manifest.csv")

OUTPUT_DIR = Path(r"D:\ramesh\jewelry ipa\training\output\sdxl_gj_jewels_lora")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
SAMPLES_DIR = OUTPUT_DIR / "validation_samples"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 2. HYPERPARAMETERS (TUNED FOR RTX 3060 12GB VRAM + JEWELRY MICRO-DETAIL)
# ==============================================================================
SEED = 42
RESOLUTION = 1024
TRAIN_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 4              # Effective batch size = 4 (1,068 steps/epoch on 4,273 images)
NUM_EPOCHS = 5                    # ~5,340 total steps for full dataset
LEARNING_RATE = 1e-4
LR_WARMUP_STEPS = 200
WEIGHT_DECAY = 1e-2
MAX_GRAD_NORM = 1.0

LORA_RANK = 32
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "to_q", "to_k", "to_v", "to_out.0",
    "proj_in", "proj_out",
    "ff.net.0.proj", "ff.net.2"
]

OFFSET_NOISE_STRENGTH = 0.04      # Essential for pure #000000 solid black studio backgrounds
SNR_GAMMA = 5.0                   # Min-SNR weighting for crisp facets, chains, and stone settings
COND_DROP_PROB = 0.10             # 10% unconditional dropout for strong CFG guidance at inference
SAVE_AND_VAL_EVERY_STEPS = 1000   # Save LoRA .safetensors + render validation preview every 1,000 steps

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==============================================================================
# 3. CACHED DATASET & BALANCED SAMPLER
# ==============================================================================
class CachedSDXLJewelryDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        latent_data = load_file(str(row["latent_path"]))
        embed_data = load_file(str(row["embed_path"]))

        # Reparameterization sampling from cached VAE posterior
        mean = latent_data["latent_mean"].to(torch.float32)
        std = latent_data["latent_std"].to(torch.float32)
        latents = mean + std * torch.randn_like(mean)

        prompt_embeds = embed_data["prompt_embeds"].to(torch.float32)
        pooled_prompt_embeds = embed_data["pooled_prompt_embeds"].to(torch.float32)

        return {
            "latents": latents,
            "prompt_embeds": prompt_embeds,
            "pooled_prompt_embeds": pooled_prompt_embeds,
            "caption": str(row["caption"]),
            "sample_id": str(row["sample_id"]),
        }

def build_dataloader(manifest_csv: Path, smoke_test: bool):
    df = pd.read_csv(manifest_csv)

    if smoke_test:
        # Pick 3 distinct categories so the smoke test verifies multi-category learning
        picked_rows = []
        seen_cats = set()
        for _, r in df.iterrows():
            cat_key = f"{r['brand']}/{r['category']}"
            if cat_key not in seen_cats:
                seen_cats.add(cat_key)
                picked_rows.append(r)
            if len(picked_rows) >= SMOKE_TEST_NUM_IMAGES:
                break
        sub_df = pd.DataFrame(picked_rows).reset_index(drop=True)
        dataset = CachedSDXLJewelryDataset(sub_df)
        loader = DataLoader(dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=0)
        return loader, sub_df

    # Full dataset: dampened inverse square-root category balancing
    cat_keys = [f"{r['brand']}/{r['category']}" for _, r in df.iterrows()]
    counts = Counter(cat_keys)
    sample_weights = [1.0 / (counts[k] ** 0.5) for k in cat_keys]

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(df),
        replacement=True
    )
    dataset = CachedSDXLJewelryDataset(df)
    loader = DataLoader(dataset, batch_size=TRAIN_BATCH_SIZE, sampler=sampler, num_workers=0, pin_memory=True)
    return loader, df

# ==============================================================================
# 4. MIN-SNR GAMMA LOSS & SDXL TIME-IDS HELPER
# ==============================================================================
def compute_snr(noise_scheduler, timesteps):
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)
    sqrt_alphas_cumprod = alphas_cumprod[timesteps] ** 0.5
    sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod[timesteps]) ** 0.5
    snr = (sqrt_alphas_cumprod / sqrt_one_minus_alphas_cumprod) ** 2
    return snr

def get_sdxl_time_ids(batch_size: int, device: str, dtype: torch.dtype):
    # [orig_h, orig_w, crop_top, crop_left, target_h, target_w]
    add_time_ids = torch.tensor([[RESOLUTION, RESOLUTION, 0, 0, RESOLUTION, RESOLUTION]], device=device, dtype=dtype)
    return add_time_ids.repeat(batch_size, 1)

# ==============================================================================
# 5. LORA EXPORT, INTEGRITY VERIFICATION & PREVIEW RENDERER
# ==============================================================================
def save_and_verify_lora(unet, save_dir: Path, weight_name: str) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    unet_lora_state_dict = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))

    StableDiffusionXLPipeline.save_lora_weights(
        save_directory=str(save_dir),
        unet_lora_layers=unet_lora_state_dict,
        weight_name=weight_name,
        safe_serialization=True
    )

    saved_file = save_dir / weight_name
    if not saved_file.exists() or saved_file.stat().st_size == 0:
        raise RuntimeError(f"Failed to write LoRA file: {saved_file}")

    # Verify compatibility with Diffusers / ComfyUI loader
    loaded_sd, _ = StableDiffusionXLPipeline.lora_state_dict(str(save_dir), weight_name=weight_name)
    size_mb = saved_file.stat().st_size / (1024 ** 2)
    print(f"   💾 [SAVED & VERIFIED LORA] {saved_file} ({size_mb:.2f} MB | {len(loaded_sd)} tensor keys)", flush=True)
    return saved_file

@torch.no_grad()
def render_validation_preview(unet, sample_row: pd.Series, out_png_path: Path, num_steps: int = 25):
    """Generates a 1024x1024 validation image using cached CLIP embeds + fp16-fix VAE."""
    print(f"   🎨 [VALIDATION PREVIEW] Generating 1024x1024 preview for: {sample_row['sample_id']}...", flush=True)
    unet.eval()
    unet.disable_gradient_checkpointing()

    embed_data = load_file(str(sample_row["embed_path"]))
    cond_prompt_embeds = embed_data["prompt_embeds"].unsqueeze(0).to(device=DEVICE, dtype=torch.float16)
    cond_pooled_embeds = embed_data["pooled_prompt_embeds"].unsqueeze(0).to(device=DEVICE, dtype=torch.float16)

    uncond_prompt_embeds = torch.zeros_like(cond_prompt_embeds)
    uncond_pooled_embeds = torch.zeros_like(cond_pooled_embeds)

    prompt_embeds = torch.cat([uncond_prompt_embeds, cond_prompt_embeds], dim=0)
    pooled_embeds = torch.cat([uncond_pooled_embeds, cond_pooled_embeds], dim=0)
    time_ids = get_sdxl_time_ids(2, DEVICE, torch.float16)

    scheduler = EulerDiscreteScheduler.from_pretrained(str(SDXL_BASE_DIR), subfolder="scheduler", local_files_only=True)
    scheduler.set_timesteps(num_steps, device=DEVICE)

    generator = torch.Generator(device=DEVICE).manual_seed(SEED)
    latents = torch.randn((1, 4, RESOLUTION // 8, RESOLUTION // 8), generator=generator, device=DEVICE, dtype=torch.float16)
    latents = latents * scheduler.init_noise_sigma

    guidance_scale = 7.5
    for t in scheduler.timesteps:
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, t)

        noise_pred = unet(
            latent_model_input,
            t,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs={"text_embeds": pooled_embeds, "time_ids": time_ids},
        ).sample

        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    # Decode with fp16-fix VAE and immediately free VRAM
    vae = AutoencoderKL.from_pretrained(str(VAE_FP16_FIX_DIR), torch_dtype=torch.float16, local_files_only=True).to(DEVICE)
    vae.eval()
    image_tensor = vae.decode(latents / vae.config.scaling_factor).sample
    del vae
    torch.cuda.empty_cache()

    image_tensor = (image_tensor / 2 + 0.5).clamp(0, 1)
    image_np = (image_tensor.squeeze(0).permute(1, 2, 0).cpu().float().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(image_np).save(out_png_path)
    print(f"   🖼️  [PREVIEW SAVED] {out_png_path}", flush=True)

    unet.enable_gradient_checkpointing()
    unet.train()

# ==============================================================================
# 6. MAIN TRAINING ENGINE
# ==============================================================================
def main():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if not MANIFEST_CSV.exists():
        raise FileNotFoundError(f"Cached manifest CSV not found: {MANIFEST_CSV}")

    mode_label = f"SMOKE TEST ({SMOKE_TEST_NUM_IMAGES} Images, {SMOKE_TEST_MAX_STEPS} Steps)" if SMOKE_TEST_MODE else f"FULL TRAINING (4,273 Images, {NUM_EPOCHS} Epochs)"
    print("=" * 95, flush=True)
    print(f"🚀 INITIALIZING CUSTOM SDXL JEWELRY LORA TRAINER — {mode_label}", flush=True)
    print("=" * 95, flush=True)

    # 1. Load Dataloader
    dataloader, active_df = build_dataloader(MANIFEST_CSV, SMOKE_TEST_MODE)
    print(f"📦 Dataset Loaded: {len(active_df)} active images", flush=True)
    if SMOKE_TEST_MODE:
        for i, r in active_df.iterrows():
            print(f"   • Sample {i+1}: {r['sample_id']} | Caption: {r['caption'][:75]}...", flush=True)

    # 2. Load SDXL UNet Only (Frozen fp16 base) + Noise Scheduler
    print(f"\n🧠 Loading SDXL UNet (fp16) from: {SDXL_BASE_DIR}...", flush=True)
    try:
        unet = UNet2DConditionModel.from_pretrained(
            str(SDXL_BASE_DIR), subfolder="unet", torch_dtype=torch.float16, variant="fp16", local_files_only=True
        )
    except Exception:
        unet = UNet2DConditionModel.from_pretrained(
            str(SDXL_BASE_DIR), subfolder="unet", torch_dtype=torch.float16, local_files_only=True
        )

    noise_scheduler = DDPMScheduler.from_pretrained(str(SDXL_BASE_DIR), subfolder="scheduler", local_files_only=True)

    unet.requires_grad_(False)
    unet.to(DEVICE)
    unet.enable_gradient_checkpointing()

    # Diffusers UNet2DConditionModel input-grad hook required for gradient checkpointing with frozen base weights
    def make_inputs_require_grad(module, inp, out):
        if torch.is_grad_enabled():
            out.requires_grad_(True)

    unet.conv_in.register_forward_hook(make_inputs_require_grad)

    # 3. Inject PEFT LoRA Adapter
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        init_lora_weights="gaussian",
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
    )
    unet.add_adapter(lora_config)

    # Keep trainable LoRA weights in float32 for precision stability while base UNet stays float16
    trainable_params = []
    for param in unet.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)
            trainable_params.append(param)

    total_trainable = sum(p.numel() for p in trainable_params)
    print(f"✅ PEFT LoRA Injected (Rank={LORA_RANK}, Alpha={LORA_ALPHA}) | Trainable Params: {total_trainable:,} ({total_trainable/1e6:.2f}M)", flush=True)

    # 4. Optimizer & Cosine LR Scheduler
    optimizer = bnb.optim.AdamW8bit(
        trainable_params,
        lr=LEARNING_RATE,
        betas=(0.9, 0.999),
        weight_decay=WEIGHT_DECAY,
        eps=1e-8
    )

    steps_per_epoch = max(1, math.ceil(len(dataloader) / GRAD_ACCUM_STEPS))
    max_train_steps = SMOKE_TEST_MAX_STEPS if SMOKE_TEST_MODE else (NUM_EPOCHS * steps_per_epoch)
    warmup_steps = 2 if SMOKE_TEST_MODE else LR_WARMUP_STEPS

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, max_train_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    print(f"⚙️  Optimizer: AdamW8bit | Target Optimizer Steps: {max_train_steps} | Grad Accum: {GRAD_ACCUM_STEPS}", flush=True)
    print("=" * 95, flush=True)

    # 5. Training Loop
    unet.train()
    global_step = 0
    accum_loss = 0.0
    micro_step = 0
    t_start = time.time()

    while global_step < max_train_steps:
        for batch in dataloader:
            latents = batch["latents"].to(device=DEVICE, dtype=torch.float16)
            prompt_embeds = batch["prompt_embeds"].to(device=DEVICE, dtype=torch.float16)
            pooled_prompt_embeds = batch["pooled_prompt_embeds"].to(device=DEVICE, dtype=torch.float16)
            bsz = latents.shape[0]

            # 10% text conditioning dropout (skip in smoke test so 3-image test learns pure prompt alignment)
            if not SMOKE_TEST_MODE and torch.rand(1).item() < COND_DROP_PROB:
                prompt_embeds = torch.zeros_like(prompt_embeds)
                pooled_prompt_embeds = torch.zeros_like(pooled_prompt_embeds)

            # Sample noise + Offset Noise for pure #000000 black backgrounds
            noise = torch.randn_like(latents)
            if OFFSET_NOISE_STRENGTH > 0:
                offset_noise = torch.randn((bsz, latents.shape[1], 1, 1), device=DEVICE, dtype=latents.dtype)
                noise = noise + OFFSET_NOISE_STRENGTH * offset_noise

            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=DEVICE).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            add_time_ids = get_sdxl_time_ids(bsz, DEVICE, torch.float16)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs={"text_embeds": pooled_prompt_embeds, "time_ids": add_time_ids},
                ).sample

                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type: {noise_scheduler.config.prediction_type}")

                # Compute Min-SNR Gamma weighted MSE loss in fp32
                loss_per_sample = F.mse_loss(model_pred.float(), target.float(), reduction="none").mean(dim=[1, 2, 3])
                snr = compute_snr(noise_scheduler, timesteps)
                mse_loss_weights = torch.stack([snr, SNR_GAMMA * torch.ones_like(timesteps)], dim=1).min(dim=1)[0] / snr
                loss = (loss_per_sample * mse_loss_weights).mean() / GRAD_ACCUM_STEPS

            scaler.scale(loss).backward()
            accum_loss += loss.item()
            micro_step += 1

            if micro_step % GRAD_ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()

                global_step += 1
                vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                elapsed = time.time() - t_start
                curr_lr = lr_scheduler.get_last_lr()[0]

                if SMOKE_TEST_MODE or global_step % 25 == 0 or global_step == 1:
                    print(
                        f"Step [{global_step}/{max_train_steps}] | Loss: {accum_loss:.4f} | "
                        f"LR: {curr_lr:.2e} | Peak VRAM: {vram_gb:.2f} GB | Elapsed: {elapsed:.1f}s",
                        flush=True
                    )
                accum_loss = 0.0

                # Periodic Checkpoint + Validation during Full Training
                if not SMOKE_TEST_MODE and (global_step % SAVE_AND_VAL_EVERY_STEPS == 0):
                    ckpt_name = f"gj_jewels_lora_step_{global_step:04d}.safetensors"
                    save_and_verify_lora(unet, CHECKPOINT_DIR, ckpt_name)
                    val_row = active_df.iloc[global_step % len(active_df)]
                    render_validation_preview(unet, val_row, SAMPLES_DIR / f"val_step_{global_step:04d}.png")

                if global_step >= max_train_steps:
                    break

    # Final Export & Verification
    print("\n" + "=" * 95, flush=True)
    if SMOKE_TEST_MODE:
        final_name = "gj_jewels_lora_smoke_test.safetensors"
        save_and_verify_lora(unet, OUTPUT_DIR, final_name)
        render_validation_preview(unet, active_df.iloc[0], SAMPLES_DIR / "smoke_test_preview.png")
        print("=" * 95, flush=True)
        print("🎉 SMOKE TEST COMPLETE! Your LoRA file & preview image are verified.", flush=True)
        print(f"   • LoRA File:     {OUTPUT_DIR / final_name}", flush=True)
        print(f"   • Preview Image: {SAMPLES_DIR / 'smoke_test_preview.png'}", flush=True)
        print("👉 Next: Set SMOKE_TEST_MODE = False in train_sdxl_jewelry_lora.py to launch full 4,273-image training!", flush=True)
    else:
        final_name = "gj_jewels_lora_final.safetensors"
        save_and_verify_lora(unet, OUTPUT_DIR, final_name)
        render_validation_preview(unet, active_df.iloc[0], SAMPLES_DIR / "final_preview.png")
        print("=" * 95, flush=True)
        print("🎉 FULL 4,273-IMAGE SDXL LORA TRAINING COMPLETE!", flush=True)
        print(f"   • Final LoRA File: {OUTPUT_DIR / final_name}", flush=True)
    print("=" * 95, flush=True)

if __name__ == "__main__":
    main()