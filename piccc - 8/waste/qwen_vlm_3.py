import os
import torch
from pathlib import Path
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# --- Specific Local Paths ---
MODEL_DIR = r"D:\ramesh\jewelry ipa\training\model\Qwen2-VL-2B-Instruct"
DATASET_DIR = r"D:\ramesh\jewelry ipa\training\dataset_1024_framing"

# --- The Perfected Strict Attribute Prompt ---
prompt = (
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
    print("🚀 [1/3] Loading Qwen2-VL-2B-Instruct strictly to GPU 0 (Max Performance, Unquantized)...")
    
    # Load Qwen2-VL model in its native bfloat16 precision for max performance/accuracy.
    # No bitsandbytes quantization is used.
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16, 
        device_map="cuda:0"
    )
    
    # Load the Qwen processor
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    
    print("📁 [2/3] Scanning Dataset Directory for images...")
    image_paths = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        image_paths.extend(Path(DATASET_DIR).rglob(ext))
    
    # Limit strictly to 3 images as requested
    image_paths = image_paths[:3]
    
    print(f"✅ Found and selected {len(image_paths)} images. Starting processing...\n")
    print("=" * 80)
    
    for idx, img_path in enumerate(image_paths):
        # Extract folder context for console output
        sub_folder = img_path.parent.name         
        main_folder = img_path.parent.parent.name 
        
        print(f"🔍 Testing Image [{idx + 1}/3]")
        print(f"📁 Path: {main_folder} / {sub_folder} / {img_path.name}")
        print("-" * 40)
        
        try:
            # Load Image
            image = Image.open(img_path).convert('RGB')
            
            # Format the input exactly how Qwen2-VL expects it
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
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
            ).to("cuda:0") # Move tensors to GPU
            
            # Generate output
            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=512)
                
            # Trim the prompt tokens out of the generated response
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            
            # Print the direct output to terminal
            print("\n🤖 QWEN2-VL RAW ATTRIBUTE OUTPUT:\n")
            print(output_text.strip())
            print("\n" + "=" * 80 + "\n")
            
        except Exception as e:
            print(f"❌ Error processing {img_path.name}: {e}")

    print("🎉 Test complete! Unquantized model delivered maximum accuracy. No files were saved.")

if __name__ == "__main__":
    main()