import os
import torch
import pandas as pd
from pathlib import Path
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# --- Specific Local Paths ---
MODEL_DIR = r"D:\ramesh\jewelry ipa\training\model\Qwen2-VL-2B-Instruct"
DATASET_DIR = r"D:\ramesh\jewelry ipa\training\dataset_1024_framing"

# Automatically create the CSV inside the dataset folder
OUTPUT_CSV = os.path.join(DATASET_DIR, "jewelry_captions_dataset.csv")

# --- The Perfected Dense Paragraph Prompt ---
PROMPT = (
    "Describe this jewelry piece in one dense, factual, and highly detailed visual paragraph. "
    "Do not write conversational filler like 'The image depicts' or 'This photo shows'. "
    "Start directly with the item.\n\n"
    "You must clearly detail:\n"
    "1. The exact jewelry type (bangle, earring pair, necklace, ring) and whether it is rigid, open-cuff, or hinged.\n"
    "2. The metal color, karat tone (yellow gold, rose gold, antique patina), and surface finish (high-polish, matte, brushed).\n"
    "3. The center focal motif, carved patterns, filigree work, or geometric shapes.\n"
    "4. All gemstones, their cut (round, brilliant, cabochon), their color, and their exact mounting architecture (prong-set, bezel, micro-pavé cluster).\n"
    "5. Edge borders, clasps, or hanging drop details.\n"
    "6. Note that it is displayed on a solid black background."
)

def main():
    print("🚀 [1/4] Loading Qwen2-VL-2B-Instruct strictly to GPU 0 (Max Performance, bfloat16)...")
    
    # Load model in native bfloat16 precision for max performance/accuracy
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16, 
        device_map="cuda:0"
    )
    
    # Load the Qwen processor
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    
    print("📁 [2/4] Scanning Dataset Directory for images...")
    image_paths = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        image_paths.extend(Path(DATASET_DIR).rglob(ext))
    
    total_images = len(image_paths)
    print(f"✅ Found {total_images} images. Starting bulk processing...\n")
    print("=" * 80)
    
    results = []
    
    for idx, img_path in enumerate(image_paths):
        img_str_path = str(img_path)
        
        # --- FOLDER EXTRACTION LOGIC FOR TERMINAL VISIBILITY ---
        sub_folder = img_path.parent.name         # e.g., 'Bangles'
        main_folder = img_path.parent.parent.name # e.g., 'Candere' or 'BhimaJewellery'
        
        print(f"🔍 [{idx + 1}/{total_images}] Brand: '{main_folder}' | Category: '{sub_folder}' | Image: '{img_path.name}'")
        
        try:
            # Load Image
            image = Image.open(img_str_path).convert('RGB')
            
            # Format the input exactly how Qwen2-VL expects it
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ]
            
            # Prepare inputs
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to("cuda:0") # Move to GPU
            
            # Generate output
            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=512)
                
            # Trim the prompt tokens out of the generated response
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()
            
            # Append the data to results list
            results.append({
                "Image_Path": img_str_path,
                "Brand_Name": main_folder,
                "Category": sub_folder,
                "Caption": output_text
            })
            
            # Instant save after every single generation (prevents data loss if crashed/stopped)
            pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
            
        except Exception as e:
            print(f"❌ Error processing {img_path.name}: {e}")

    print(f"\n🎉 ALL DONE! 100% complete. CSV successfully saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()