import os
import sys
import io
import time
from pathlib import Path
from collections import Counter

import torch
import numpy as np
import pandas as pd
from PIL import Image
from safetensors.torch import save_file
from diffusers import AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextModelWithProjection

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ==========================================
# 1. PATHS & CONFIGURATION
# ==========================================
DATASET_DIR = Path(r"D:\ramesh\jewelry ipa\training\dataset_1024_framing")
SDXL_BASE_DIR = Path(r"D:\ramesh\jewelry ipa\training\model\SDXL_base")
VAE_FP16_FIX_DIR = Path(r"D:\ramesh\jewelry ipa\training\model\sdxl-vae-fp16-fix")

CACHE_DIR = Path(r"D:\ramesh\jewelry ipa\training\cache_sdxl_1024")
LATENTS_DIR = CACHE_DIR / "latents"
EMBEDS_DIR = CACHE_DIR / "text_embeds"
MANIFEST_CSV = CACHE_DIR / "cached_dataset_manifest.csv"

LATENTS_DIR.mkdir(parents=True, exist_ok=True)
EMBEDS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_RES = 1024
BATCH_SIZE_TEXT = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16

# ==========================================
# STEP 1: DATASET HYGIENE, RGB & PAIRING AUDIT
# ==========================================
def run_step_1_dataset_audit(dataset_dir: Path) -> list:
    print("=" * 95, flush=True)
    print("🔍 [STEP 1/3] RUNNING PRE-FLIGHT DATASET HYGIENE & PAIRING AUDIT...", flush=True)
    print("=" * 95, flush=True)

    valid_items = []
    missing_txt = []
    corrupt_imgs = []
    category_counts = Counter()
    brand_counts = Counter()
    resolutions = Counter()

    all_imgs = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in sorted(dataset_dir.rglob(ext)):
            if "output_with_sam" in p.parts or "csv" in p.parts:
                continue
            all_imgs.append(p)

    for img_path in all_imgs:
        txt_path = img_path.with_suffix(".txt")
        if not txt_path.exists():
            missing_txt.append(str(img_path))
            continue

        caption = txt_path.read_text(encoding="utf-8").strip()
        if not caption:
            missing_txt.append(f"{img_path} (EMPTY TXT)")
            continue

        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                w, h = im.size
                mode = im.mode
        except Exception as e:
            corrupt_imgs.append((str(img_path), str(e)))
            continue

        brand = img_path.parent.parent.name
        category = img_path.parent.name
        rel_id = f"{brand}__{category}__{img_path.stem}"

        category_counts[f"{brand}/{category}"] += 1
        brand_counts[brand] += 1
        resolutions[f"{w}x{h} ({mode})"] += 1

        valid_items.append({
            "sample_id": rel_id,
            "image_path": str(img_path),
            "txt_path": str(txt_path),
            "brand": brand,
            "category": category,
            "caption": caption,
            "orig_size": f"{w}x{h}"
        })

    print(f"   • Total Image Files Scanned:  {len(all_imgs)}", flush=True)
    print(f"   • Valid Paired Samples:       {len(valid_items)}", flush=True)
    print(f"   • Missing/Empty .txt Files:   {len(missing_txt)}", flush=True)
    print(f"   • Corrupt/Unreadable Images:  {len(corrupt_imgs)}", flush=True)
    print(f"   • Image Resolutions & Modes:  {dict(resolutions)}", flush=True)
    print("\n   📊 Category Distribution:", flush=True)
    for k, v in sorted(category_counts.items()):
        print(f"      - {k:<45}: {v} images", flush=True)

    if missing_txt or corrupt_imgs:
        print("\n   ⚠️ Issues Found:", flush=True)
        for m in missing_txt[:10]:
            print(f"      [Missing .txt] {m}", flush=True)
        for c, err in corrupt_imgs[:10]:
            print(f"      [Corrupt Img]  {c} -> {err}", flush=True)

    print("✅ [STEP 1 COMPLETE]\n", flush=True)
    return valid_items

# ==========================================
# STEP 2: PRE-CACHE VAE LATENTS (FP16-FIX)
# ==========================================
@torch.no_grad()
def run_step_2_cache_vae_latents(items: list):
    print("=" * 95, flush=True)
    print(f"🎨 [STEP 2/3] PRE-CACHING VAE LATENTS USING: {VAE_FP16_FIX_DIR}", flush=True)
    print("=" * 95, flush=True)

    vae = AutoencoderKL.from_pretrained(
        str(VAE_FP16_FIX_DIR),
        torch_dtype=DTYPE,
        local_files_only=True
    ).to(DEVICE)
    vae.eval()
    scaling_factor = vae.config.scaling_factor

    t0 = time.time()
    cached_now = 0
    skipped = 0

    for idx, item in enumerate(items, start=1):
        out_file = LATENTS_DIR / f"{item['sample_id']}.safetensors"
        item["latent_path"] = str(out_file)

        if out_file.exists():
            skipped += 1
            continue

        with Image.open(item["image_path"]) as im:
            im = im.convert("RGB")
            if im.size != (TARGET_RES, TARGET_RES):
                im = im.resize((TARGET_RES, TARGET_RES), Image.Resampling.LANCZOS)
            arr = np.array(im, dtype=np.float32) / 127.5 - 1.0  # Scale to [-1, 1]

        pixel_tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=DEVICE, dtype=DTYPE)
        posterior = vae.encode(pixel_tensor).latent_dist
        latent_mean = (posterior.mean * scaling_factor).squeeze(0).cpu().contiguous()
        latent_std = (posterior.std * scaling_factor).squeeze(0).cpu().contiguous()

        if torch.isnan(latent_mean).any() or torch.isinf(latent_mean).any():
            raise ValueError(f"NaN/Inf detected in VAE latent for {item['image_path']}")

        save_file({"latent_mean": latent_mean, "latent_std": latent_std}, str(out_file))
        cached_now += 1

        if idx % 250 == 0 or idx == len(items):
            elapsed = time.time() - t0
            print(f"   [{idx}/{len(items)}] VAE Cached: {cached_now} | Skipped: {skipped} | Elapsed: {elapsed:.1f}s", flush=True)

    del vae
    torch.cuda.empty_cache()
    print(f"✅ [STEP 2 COMPLETE] All {len(items)} VAE latents saved to: {LATENTS_DIR}\n", flush=True)

# ==========================================
# STEP 3: PRE-CACHE DUAL SDXL CLIP EMBEDDINGS
# ==========================================
def load_sdxl_text_encoder(cls, model_dir: Path, subfolder: str):
    """Loads from SDXL_base subfolder regardless of whether weights are fp16 or standard safetensors."""
    try:
        return cls.from_pretrained(
            str(model_dir), subfolder=subfolder, torch_dtype=DTYPE, variant="fp16", local_files_only=True
        ).to(DEVICE)
    except Exception:
        return cls.from_pretrained(
            str(model_dir), subfolder=subfolder, torch_dtype=DTYPE, local_files_only=True
        ).to(DEVICE)

@torch.no_grad()
def run_step_3_cache_text_embeddings(items: list):
    print("=" * 95, flush=True)
    print(f"📝 [STEP 3/3] PRE-CACHING SDXL DUAL CLIP EMBEDDINGS FROM: {SDXL_BASE_DIR}", flush=True)
    print("=" * 95, flush=True)

    tokenizer_1 = CLIPTokenizer.from_pretrained(str(SDXL_BASE_DIR), subfolder="tokenizer", local_files_only=True)
    tokenizer_2 = CLIPTokenizer.from_pretrained(str(SDXL_BASE_DIR), subfolder="tokenizer_2", local_files_only=True)

    text_encoder_1 = load_sdxl_text_encoder(CLIPTextModel, SDXL_BASE_DIR, "text_encoder")
    text_encoder_2 = load_sdxl_text_encoder(CLIPTextModelWithProjection, SDXL_BASE_DIR, "text_encoder_2")

    text_encoder_1.eval()
    text_encoder_2.eval()

    pending = []
    skipped = 0
    for item in items:
        out_file = EMBEDS_DIR / f"{item['sample_id']}.safetensors"
        item["embed_path"] = str(out_file)
        if out_file.exists():
            skipped += 1
        else:
            pending.append((item, out_file))

    t0 = time.time()
    cached_now = 0

    for start in range(0, len(pending), BATCH_SIZE_TEXT):
        batch = pending[start : start + BATCH_SIZE_TEXT]
        captions = [b[0]["caption"] for b in batch]

        tokens_1 = tokenizer_1(
            captions, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
        ).input_ids.to(DEVICE)

        tokens_2 = tokenizer_2(
            captions, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
        ).input_ids.to(DEVICE)

        out_1 = text_encoder_1(tokens_1, output_hidden_states=True)
        out_2 = text_encoder_2(tokens_2, output_hidden_states=True)

        # SDXL concatenates penultimate hidden states along dim=-1 -> [B, 77, 2048]
        prompt_embeds_1 = out_1.hidden_states[-2]
        prompt_embeds_2 = out_2.hidden_states[-2]
        prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)
        pooled_prompt_embeds = out_2[0]  # [B, 1280]

        for i, (_, out_file) in enumerate(batch):
            save_file(
                {
                    "prompt_embeds": prompt_embeds[i].cpu().contiguous(),
                    "pooled_prompt_embeds": pooled_prompt_embeds[i].cpu().contiguous(),
                },
                str(out_file)
            )
            cached_now += 1

        done_total = skipped + cached_now
        if done_total % 256 == 0 or done_total == len(items):
            elapsed = time.time() - t0
            print(f"   [{done_total}/{len(items)}] Text Embeds Cached: {cached_now} | Skipped: {skipped} | Elapsed: {elapsed:.1f}s", flush=True)

    del text_encoder_1, text_encoder_2
    torch.cuda.empty_cache()
    print(f"✅ [STEP 3 COMPLETE] All {len(items)} CLIP embeddings saved to: {EMBEDS_DIR}\n", flush=True)

# ==========================================
# MAIN RUNNER
# ==========================================
def main():
    if not SDXL_BASE_DIR.exists():
        raise FileNotFoundError(f"SDXL Base folder not found: {SDXL_BASE_DIR}")
    if not VAE_FP16_FIX_DIR.exists():
        raise FileNotFoundError(f"SDXL VAE FP16 Fix folder not found: {VAE_FP16_FIX_DIR}")

    items = run_step_1_dataset_audit(DATASET_DIR)
    if not items:
        print("❌ No valid paired images found. Exiting.")
        return

    run_step_2_cache_vae_latents(items)
    run_step_3_cache_text_embeddings(items)

    manifest_df = pd.DataFrame(items)
    manifest_df.to_csv(MANIFEST_CSV, index=False, encoding="utf-8")

    print("=" * 95, flush=True)
    print("🎉 STEPS 1 TO 3 COMPLETE! YOUR RTX 3060 LORA CACHE IS READY.", flush=True)
    print(f"   • Manifest CSV:    {MANIFEST_CSV}", flush=True)
    print(f"   • Cached Latents:  {LATENTS_DIR}", flush=True)
    print(f"   • Cached Embeds:   {EMBEDS_DIR}", flush=True)
    print("=" * 95, flush=True)

if __name__ == "__main__":
    main()