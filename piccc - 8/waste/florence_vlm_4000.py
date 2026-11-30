import os
import warnings
import torch
import pandas as pd
from pathlib import Path
from PIL import Image
from unittest.mock import patch
from transformers.dynamic_module_utils import get_imports

# ==============================================================================
# --- CLEAN ENVIRONMENT & WINDOWS COMPATIBILITY ---
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Bypass flash_attn requirement on Windows
def fixed_get_imports(filename):
    imports = get_imports(filename)
    if "flash_attn" in imports:
        imports.remove("flash_attn")
    return imports
# ==============================================================================

from transformers import AutoProcessor, AutoModelForCausalLM

# --- Specific Local Paths ---
MODEL_DIR = r"D:\ramesh\jewelry ipa\training\model\Florence-2-large"
DATASET_DIR = r"D:\ramesh\jewelry ipa\training\dataset_1024_framing"
OUTPUT_CSV = os.path.join(DATASET_DIR, "florence2_full_dataset_captions.csv")

def run_florence2_inference(model, processor, image, task_prompt):
    """
    Standard native Florence-2 inference pass.
    """
    inputs = processor(text=task_prompt, images=image, return_tensors="pt")
    inputs = {k: v.to('cuda:0') for k, v in inputs.items()}
    
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
        
    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs.get("pixel_values"),
            max_new_tokens=1024,
            num_beams=3,
            do_sample=False
        )
        
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    
    parsed_answer = processor.post_process_generation(
        generated_text, 
        task=task_prompt, 
        image_size=(image.width, image.height)
    )
    
    if isinstance(parsed_answer, dict) and task_prompt in parsed_answer:
        return parsed_answer[task_prompt]
    return parsed_answer

def main():
    print("=" * 80)
    print("🚀 [1/4] Loading Florence-2-large to GPU 0 (Native FP16 Precision)...")
    print("=" * 80)
    
    with patch("transformers.dynamic_module_utils.get_imports", fixed_get_imports):
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, 
            torch_dtype=torch.float16, 
            trust_remote_code=True
        ).to("cuda:0").eval()

        processor = AutoProcessor.from_pretrained(
            MODEL_DIR, 
            trust_remote_code=True
        )

    print("\n📁 [2/4] Scanning Dataset Directory for all images...")
    image_paths = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        image_paths.extend(Path(DATASET_DIR).rglob(ext))
    
    # Deterministic alphabetical ordering
    image_paths = sorted(image_paths)
    total_images = len(image_paths)
    
    if total_images == 0:
        print(f"❌ No images found in: {DATASET_DIR}")
        return

    print(f"✅ Found {total_images} total images in dataset.")

    # --------------------------------------------------------------------------
    # --- RESUME CAPABILITY ---
    # --------------------------------------------------------------------------
    processed_paths = set()
    if os.path.exists(OUTPUT_CSV):
        try:
            existing_df = pd.read_csv(OUTPUT_CSV)
            if "image_path" in existing_df.columns:
                processed_paths = set(existing_df["image_path"].dropna().astype(str).tolist())
            print(f"🔄 [3/4] Resume Mode Active: Found {len(processed_paths)} previously processed images.")
        except Exception as e:
            print(f"⚠️ Notice: Could not read existing CSV ({e}), starting fresh.")
    else:
        print("🆕 [3/4] Starting fresh run (CSV will be created on the first image).")

    remaining_count = total_images - len(processed_paths)
    print(f"📊 Images remaining to process: {remaining_count} / {total_images}")
    print("=" * 80 + "\n")

    # --------------------------------------------------------------------------
    # --- 2-PHASE BATCH INFERENCE LOOP ---
    # --------------------------------------------------------------------------
    for idx, img_path in enumerate(image_paths, start=1):
        img_str_path = str(img_path)
        
        # Skip if already processed in previous runs
        if img_str_path in processed_paths:
            continue
            
        # Metadata extraction
        sub_folder = img_path.parent.name          # Category (e.g. Bangles, Earrings)
        main_folder = img_path.parent.parent.name  # Brand (e.g. Candere, BhimaJewellery)
        
        print("=" * 80)
        print(f"🔍 [{idx} / {total_images}] Brand: '{main_folder}' | Category: '{sub_folder}'")
        print(f"📁 Image: {img_path.name}")
        print("-" * 80)
        
        try:
            # 1. Load and scale image to safeguard VRAM
            image = Image.open(img_str_path).convert('RGB')
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            
            # ------------------------------------------------------------------
            # PHASE 1: Overall Scene, Layout, Solid Background (<MORE_DETAILED_CAPTION>)
            # ------------------------------------------------------------------
            phase_1_out = run_florence2_inference(
                model, processor, image, 
                task_prompt="<MORE_DETAILED_CAPTION>"
            )
            phase_1_visual_scene = str(phase_1_out).strip()
            
            # ------------------------------------------------------------------
            # PHASE 2: Craft, Metal Karat, Deity Motifs, Gemstones (<DETAILED_CAPTION>)
            # ------------------------------------------------------------------
            phase_2_out = run_florence2_inference(
                model, processor, image, 
                task_prompt="<DETAILED_CAPTION>"
            )
            phase_2_craft_materials = str(phase_2_out).strip()
            
            # Close PIL Image
            image.close()
            
            # ------------------------------------------------------------------
            # TERMINAL LOGGING (Per Image)
            # ------------------------------------------------------------------
            print("➤ [Phase 1 - Visual Scene]:")
            print(f"  {phase_1_visual_scene}")
            print("\n➤ [Phase 2 - Craft & Materials]:")
            print(f"  {phase_2_craft_materials}")
            print("=" * 80 + "\n")
            
            # ------------------------------------------------------------------
            # INCREMENTAL CSV WRITE (Crash-Proof)
            # ------------------------------------------------------------------
            row_df = pd.DataFrame([{
                "brand": main_folder,
                "category": sub_folder,
                "image_path": img_str_path,
                "phase_1_visual_scene": phase_1_visual_scene,
                "phase_2_craft_materials": phase_2_craft_materials
            }])
            
            # Append row immediately; only write headers if file doesn't exist
            file_exists = os.path.exists(OUTPUT_CSV)
            row_df.to_csv(
                OUTPUT_CSV, 
                mode='a', 
                header=not file_exists, 
                index=False, 
                encoding='utf-8'
            )
            
            # Track processed path in memory
            processed_paths.add(img_str_path)
            
        except Exception as e:
            print(f"❌ Error processing '{img_path.name}': {e}")
            print("Continuing batch without stopping...\n")

    print(f"\n🎉 ALL PROCESSING COMPLETE! Output successfully written to:\n👉 {OUTPUT_CSV}")

if __name__ == "__main__":
    main()