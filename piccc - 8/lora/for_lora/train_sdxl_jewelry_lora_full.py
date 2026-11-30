import os
import sys
import io
import math
import time
import shutil
from pathlib import Path
from collections import Counter, deque

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
import pandas as pd
from PIL import Image
from safetensors.torch import load_file, save_file

from diffusers import UNet2DConditionModel, DDPMScheduler, EulerDiscreteScheduler, AutoencoderKL, StableDiffusionXLPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
import bitsandbytes as bnb

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Enable Ampere TF32 Tensor Cores on RTX 3060 for faster fp32 accumulation & matmuls
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# ==============================================================================
# 1. PATHS & FOLDER CONFIGURATION
# ==============================================================================
SDXL_BASE_DIR = Path(r"D:\ramesh\jewelry ipa\training\model\SDXL_base")
VAE_FP16_FIX_DIR = Path(r"D:\ramesh\jewelry ipa\training\model\sdxl-vae-fp16-fix")
MANIFEST_CSV = Path(r"D:\ramesh\jewelry ipa\training\cache_sdxl_1024\cached_dataset_manifest.csv")

OUTPUT_DIR = Path(r"D:\ramesh\jewelry ipa\training\output\orginal_full_sdxl_gj_jewels_lora")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
SAMPLES_DIR = OUTPUT_DIR / "validation_samples"
RESUME_BASE_DIR = OUTPUT_DIR / "resume_state"
LATEST_RESUME_DIR = RESUME_BASE_DIR / "latest_resume_state"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
RESUME_BASE_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 2. PRECISION TRAINING HYPERPARAMETERS (10 EPOCHS | LR = 5e-5 | FULL RTX 3060)
# ==============================================================================
SEED = 42
RESOLUTION = 1024
TRAIN_BATCH_SIZE = 2              # Maximizes RTX 3060 12GB VRAM (~9.7 GB peak)
GRAD_ACCUM_STEPS = 2              # Effective batch size = 2 x 2 = 4 (1,069 steps/epoch)
NUM_EPOCHS = 10                   # 10 Epochs = 10,690 total optimizer steps
LEARNING_RATE = 5e-5              # Low precision LR for delicate filigree & facet learning
LR_WARMUP_STEPS = 300             # Smooth warmup over first ~0.28 epochs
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

OFFSET_NOISE_STRENGTH = 0.04      # Locks pure #000000 solid black studio backgrounds
SNR_GAMMA = 5.0                   # Min-SNR weighting for crisp facets, chains, and stone settings
COND_DROP_PROB = 0.10             # 10% unconditional dropout for strong CFG guidance at inference
SAVE_AND_VAL_EVERY_STEPS = 1000   # Save LoRA checkpoint + resume state + preview every 1,000 steps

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

def build_full_dataloader(manifest_csv: Path):
    df = pd.read_csv(manifest_csv)

    # Dampened inverse square-root category balancing across all 16 brand/category folders
    cat_keys = [f"{r['brand']}/{r['category']}" for _, r in df.iterrows()]
    counts = Counter(cat_keys)
    sample_weights = [1.0 / (counts[k] ** 0.5) for k in cat_keys]

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(df),
        replacement=True
    )
    dataset = CachedSDXLJewelryDataset(df)
    loader = DataLoader(
        dataset,
        batch_size=TRAIN_BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=True,
        drop_last=False
    )

    # Build a diverse list of validation rows (one per category) for rotating 1,000-step previews
    val_rows = []
    seen = set()
    for _, r in df.iterrows():
        ck = f"{r['brand']}/{r['category']}"
        if ck not in seen:
            seen.add(ck)
            val_rows.append(r)

    return loader, df, val_rows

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
    add_time_ids = torch.tensor([[RESOLUTION, RESOLUTION, 0, 0, RESOLUTION, RESOLUTION]], device=device, dtype=dtype)
    return add_time_ids.repeat(batch_size, 1)

# ==============================================================================
# 5. AUTO-RESUME STATE SAVE & LOAD (ATOMIC & HYPERPARAMETER-VERIFIED)
# ==============================================================================
def save_resume_snapshot(unet, optimizer, lr_scheduler, scaler, global_step: int, reason: str = "periodic"):
    tmp_dir = RESUME_BASE_DIR / "tmp_resume_state"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save trainable PEFT LoRA weights in float32
    peft_sd = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(unet).items()}
    save_file(peft_sd, str(tmp_dir / "lora_weights.safetensors"))

    # 2. Save optimizer, LR scheduler, GradScaler, step counter, config signature, and RNG states
    state_payload = {
        "global_step": global_step,
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state_payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    torch.save(state_payload, tmp_dir / "training_state.pt")

    # 3. Atomically swap into latest_resume_state
    if LATEST_RESUME_DIR.exists():
        shutil.rmtree(LATEST_RESUME_DIR, ignore_errors=True)
    tmp_dir.rename(LATEST_RESUME_DIR)
    print(f"   🔄 [RESUME STATE SAVED ({reason})] Step {global_step} -> {LATEST_RESUME_DIR}", flush=True)

def load_resume_snapshot_if_available(unet, optimizer, lr_scheduler, scaler) -> int:
    lora_file = LATEST_RESUME_DIR / "lora_weights.safetensors"
    state_file = LATEST_RESUME_DIR / "training_state.pt"

    if not (lora_file.exists() and state_file.exists()):
        return 0

    state_payload = torch.load(state_file, map_location="cpu", weights_only=False)
    saved_epochs = state_payload.get("num_epochs", None)
    saved_lr = state_payload.get("learning_rate", None)

    if saved_epochs != NUM_EPOCHS or saved_lr != LEARNING_RATE:
        print(
            f"\n⚠️  Found previous resume state (Epochs={saved_epochs}, LR={saved_lr}) that differs from "
            f"current config (Epochs={NUM_EPOCHS}, LR={LEARNING_RATE}). Starting cleanly from Step 0!\n",
            flush=True
        )
        return 0

    print(f"\n♻️  FOUND SAVED RESUME STATE AT: {LATEST_RESUME_DIR}", flush=True)
    peft_sd = load_file(str(lora_file))
    try:
        set_peft_model_state_dict(unet, peft_sd)
    except Exception:
        unet.load_state_dict(peft_sd, strict=False)

    for param in unet.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)

    optimizer.load_state_dict(state_payload["optimizer"])
    lr_scheduler.load_state_dict(state_payload["lr_scheduler"])
    scaler.load_state_dict(state_payload["scaler"])

    if "torch_rng_state" in state_payload:
        torch.set_rng_state(state_payload["torch_rng_state"])
    if torch.cuda.is_available() and "cuda_rng_state" in state_payload:
        torch.cuda.set_rng_state_all(state_payload["cuda_rng_state"])

    resumed_step = int(state_payload["global_step"])
    print(f"✅ RESUMED SUCCESSFULLY FROM STEP {resumed_step} (LR: {lr_scheduler.get_last_lr()[0]:.2e})\n", flush=True)
    return resumed_step

# ==============================================================================
# 6. LORA EXPORT, INTEGRITY VERIFICATION & PREVIEW RENDERER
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

    loaded_sd, _ = StableDiffusionXLPipeline.lora_state_dict(str(save_dir), weight_name=weight_name)
    size_mb = saved_file.stat().st_size / (1024 ** 2)
    print(f"   💾 [SAVED & VERIFIED LORA] {saved_file} ({size_mb:.2f} MB | {len(loaded_sd)} tensor keys)", flush=True)
    return saved_file

@torch.no_grad()
def render_validation_preview(unet, sample_row: pd.Series, out_png_path: Path, num_steps: int = 25):
    print(f"   🎨 [VALIDATION PREVIEW] Generating 1024x1024 preview for: {sample_row['sample_id']}...", flush=True)
    unet.eval()
    unet.disable_gradient_checkpointing()
    torch.cuda.empty_cache()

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
# 7. MAIN TRAINING ENGINE
# ==============================================================================
def main():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if not MANIFEST_CSV.exists():
        raise FileNotFoundError(f"Cached manifest CSV not found: {MANIFEST_CSV}")

    print("=" * 105, flush=True)
    print(f"🚀 INITIALIZING PRECISION SDXL JEWELRY LORA TRAINER (4,273 IMAGES | {NUM_EPOCHS} EPOCHS | LR = {LEARNING_RATE:.1e})", flush=True)
    print(f"📁 Output Directory: {OUTPUT_DIR}", flush=True)
    print("=" * 105, flush=True)

    # 1. Build Full Balanced Dataloader
    dataloader, active_df, val_rows = build_full_dataloader(MANIFEST_CSV)
    steps_per_epoch = math.ceil(len(dataloader) / GRAD_ACCUM_STEPS)
    max_train_steps = NUM_EPOCHS * steps_per_epoch

    print(f"📦 Dataset Loaded: {len(active_df)} images | Batch Size: {TRAIN_BATCH_SIZE} x Grad Accum: {GRAD_ACCUM_STEPS} (Effective Batch = {TRAIN_BATCH_SIZE * GRAD_ACCUM_STEPS})", flush=True)
    print(f"📊 Schedule: {steps_per_epoch} steps/epoch x {NUM_EPOCHS} epochs = {max_train_steps} total optimizer steps", flush=True)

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

    def lr_lambda(current_step: int):
        if current_step < LR_WARMUP_STEPS:
            return float(current_step + 1) / float(max(1, LR_WARMUP_STEPS))
        progress = float(current_step - LR_WARMUP_STEPS) / float(max(1, max_train_steps - LR_WARMUP_STEPS))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    # 5. Check & Load Auto-Resume Snapshot if Interrupted Previously
    global_step = load_resume_snapshot_if_available(unet, optimizer, lr_scheduler, scaler)

    if global_step >= max_train_steps:
        print(f"🎉 Training already reached target {global_step}/{max_train_steps} steps!", flush=True)
        save_and_verify_lora(unet, OUTPUT_DIR, "gj_jewels_lora_final.safetensors")
        return

    print(f"⚙️  Optimizer: AdamW8bit | Peak LR: {LEARNING_RATE:.1e} | Starting Step: {global_step} -> Target Step: {max_train_steps}", flush=True)
    print("=" * 105, flush=True)

    # 6. Main Training Loop (Line-by-Line Logging + Graceful Ctrl+C Resume Save)
    unet.train()
    accum_loss = 0.0
    micro_step = 0
    t_start = time.time()
    start_step = global_step
    loss_history = deque(maxlen=50)

    try:
        while global_step < max_train_steps:
            for batch in dataloader:
                latents = batch["latents"].to(device=DEVICE, dtype=torch.float16, non_blocking=True)
                prompt_embeds = batch["prompt_embeds"].to(device=DEVICE, dtype=torch.float16, non_blocking=True)
                pooled_prompt_embeds = batch["pooled_prompt_embeds"].to(device=DEVICE, dtype=torch.float16, non_blocking=True)
                bsz = latents.shape[0]

                # 10% text conditioning dropout for strong CFG guidance
                if torch.rand(1).item() < COND_DROP_PROB:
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

                    # Min-SNR Gamma weighted MSE loss in fp32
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
                    current_epoch = min(NUM_EPOCHS, (global_step - 1) // steps_per_epoch + 1)
                    loss_history.append(accum_loss)
                    avg50_loss = sum(loss_history) / len(loss_history)

                    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    elapsed = time.time() - t_start
                    steps_done = max(1, global_step - start_step)
                    sec_per_step = elapsed / steps_done
                    eta_hrs = ((max_train_steps - global_step) * sec_per_step) / 3600.0
                    curr_lr = lr_scheduler.get_last_lr()[0]

                    # Print EVERY single optimizer step line-by-line
                    print(
                        f"Epoch [{current_epoch}/{NUM_EPOCHS}] | Step [{global_step}/{max_train_steps}] | "
                        f"Loss: {accum_loss:.4f} (Avg50: {avg50_loss:.4f}) | LR: {curr_lr:.2e} | "
                        f"VRAM: {vram_gb:.2f} GB | {sec_per_step:.2f}s/step | ETA: {eta_hrs:.2f}h",
                        flush=True
                    )
                    accum_loss = 0.0

                    # Save Checkpoint + Auto-Resume State + Validation Image every 1,000 steps
                    if global_step % SAVE_AND_VAL_EVERY_STEPS == 0:
                        print("-" * 105, flush=True)
                        ckpt_name = f"gj_jewels_lora_step_{global_step:05d}.safetensors"
                        save_and_verify_lora(unet, CHECKPOINT_DIR, ckpt_name)
                        save_resume_snapshot(unet, optimizer, lr_scheduler, scaler, global_step, reason=f"step_{global_step}")
                        val_idx = (global_step // SAVE_AND_VAL_EVERY_STEPS) % len(val_rows)
                        render_validation_preview(unet, val_rows[val_idx], SAMPLES_DIR / f"val_step_{global_step:05d}.png")
                        print("-" * 105, flush=True)

                    if global_step >= max_train_steps:
                        break

    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user (Ctrl+C)! Saving exact resume state before exiting...", flush=True)
        optimizer.zero_grad(set_to_none=True)
        save_resume_snapshot(unet, optimizer, lr_scheduler, scaler, global_step, reason="ctrl_c_interrupt")
        print(f"🛑 Safely paused at Step {global_step}/{max_train_steps}. Run the same command again to resume!", flush=True)
        return

    # 7. Final Standalone Model Export & Verification
    print("\n" + "=" * 105, flush=True)
    final_name = "gj_jewels_lora_final.safetensors"
    save_and_verify_lora(unet, OUTPUT_DIR, final_name)
    save_resume_snapshot(unet, optimizer, lr_scheduler, scaler, global_step, reason="final_complete")
    render_validation_preview(unet, val_rows[0], SAMPLES_DIR / "final_preview.png")
    print("=" * 105, flush=True)
    print(f"🎉 FULL {NUM_EPOCHS}-EPOCH SDXL LORA TRAINING COMPLETE ({global_step} STEPS)!", flush=True)
    print(f"   • Final Standalone LoRA: {OUTPUT_DIR / final_name}", flush=True)
    print(f"   • Checkpoints Folder:    {CHECKPOINT_DIR}", flush=True)
    print(f"   • Final Preview Image:   {SAMPLES_DIR / 'final_preview.png'}", flush=True)
    print("=" * 105, flush=True)

if __name__ == "__main__":
    main()