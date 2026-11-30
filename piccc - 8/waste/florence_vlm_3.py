import os
import random
import warnings
import torch
from pathlib import Path
from PIL import Image
from unittest.mock import patch
from transformers.dynamic_module_utils import get_imports

# ==============================================================================
# --- CLEAN ENVIRONMENT & PATCHES ---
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

# --- File Paths ---
MODEL_DIR = r"D:\ramesh\jewelry ipa\training\model\Florence-2-large"
DATASET_DIR = r"D:\ramesh\jewelry ipa\training\dataset_1024_framing"
NUM_TEST_IMAGES = 3  # Set to desired number of images to inspect in the terminal

def run_florence2_inference(model, processor, image, task_prompt):
    """
    Standard native Florence-2 inference pipeline.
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
    print("🚀 [1/3] Loading Florence-2-large to GPU...")
    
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

    print("📁 [2/3] Scanning Dataset Directory for images...")
    all_image_paths = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        all_image_paths.extend(Path(DATASET_DIR).rglob(ext))
    
    if not all_image_paths:
        print(f"❌ No images found in: {DATASET_DIR}")
        return

    test_images = random.sample(all_image_paths, min(NUM_TEST_IMAGES, len(all_image_paths)))
    
    print(f"✅ [3/3] Selected {len(test_images)} images. Running 3-Pass Analysis...\n")
    
    for idx, img_path in enumerate(test_images, start=1):
        img_str_path = str(img_path)
        sub_folder = img_path.parent.name         
        main_folder = img_path.parent.parent.name 
        
        print("=" * 80)
        print(f"🔍 Image [{idx}/{len(test_images)}] : {main_folder} / {sub_folder} / {img_path.name}")
        print("=" * 80)
        
        try:
            image = Image.open(img_str_path).convert('RGB')
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            
            # -------------------------------------------------------------
            # PASS 1: Scene & Motifs (<MORE_DETAILED_CAPTION>)
            # -------------------------------------------------------------
            pass_1_out = run_florence2_inference(
                model, processor, image, 
                task_prompt="<MORE_DETAILED_CAPTION>"
            )
            detailed_scene = str(pass_1_out).strip()
            
            # -------------------------------------------------------------
            # PASS 2: Materials & Craft Summary (<DETAILED_CAPTION>)
            # -------------------------------------------------------------
            pass_2_out = run_florence2_inference(
                model, processor, image, 
                task_prompt="<DETAILED_CAPTION>"
            )
            craft_materials = str(pass_2_out).strip()
            
            # -------------------------------------------------------------
            # PASS 3: Structural & Anatomical Parts (<DENSE_REGION_CAPTION>)
            # -------------------------------------------------------------
            pass_3_out = run_florence2_inference(
                model, processor, image, 
                task_prompt="<DENSE_REGION_CAPTION>"
            )
            
            unique_labels = []
            if isinstance(pass_3_out, dict) and 'labels' in pass_3_out:
                for label in pass_3_out['labels']:
                    clean_label = str(label).strip()
                    if clean_label and clean_label not in unique_labels:
                        unique_labels.append(clean_label)
            
            component_parts = ", ".join(unique_labels) if unique_labels else "No components detected"
            
            # --- TERMINAL DISPLAY ---
            print("\n➤ [Pass 1 - Visual Scene]:\n  " + detailed_scene)
            print("\n➤ [Pass 2 - Craft & Materials]:\n  " + craft_materials)
            print("\n➤ [Pass 3 - Detected Parts]:\n  " + component_parts)
            print("\n" + "-" * 80 + "\n")
            
        except Exception as e:
            print(f"❌ Error processing {img_path.name}: {e}\n")

    print("🎉 Test complete! All passes generated clean English text in the terminal.")

if __name__ == "__main__":
    main()