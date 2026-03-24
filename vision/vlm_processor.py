import os
import torch
from typing import List
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# Model ID for local loading
MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"

# Global references for lazy loading
_model = None
_processor = None

def get_vlm_model():
    """Lazy loads the SmolVLM model and processor with memory optimizations."""
    global _model, _processor
    if _model is None:
        print(f"Loading local VLM model: {MODEL_ID} (Memory Optimized)...")
        _processor = AutoProcessor.from_pretrained(MODEL_ID, token=HF_TOKEN)
        _model = AutoModelForVision2Seq.from_pretrained(
            MODEL_ID, 
            torch_dtype=torch.float16, # float16 is more compatible for offloading
            device_map="auto",
            low_cpu_mem_usage=True, # Critical for RAM limited systems
            token=HF_TOKEN
        )
    return _model, _processor

def extract_text_from_images(image_paths: List[str]) -> str:
    """
    Uses local SmolVLM to extract semantic text from resume images.
    Uses lazy loading and memory-efficient configuration.
    """
    model, processor = get_vlm_model()
    full_text = ""
    print(f"Using local SmolVLM for extraction...")
    
    for i, image_path in enumerate(image_paths):
        # Open image
        image = Image.open(image_path).convert("RGB")
        
        # Prepare prompt
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Extract all text from this resume page image. Preserve the semantic structure (e.g., Skills, Education, Experience). Output ONLY the extracted text."}
                ]
            }
        ]
        
        # Apply chat template
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        
        # Process inputs
        inputs = processor(text=prompt, images=[image], return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # Generate output
        print(f"Processing page {i + 1}/{len(image_paths)}...")
        with torch.no_grad(): # Disable gradient calculation for inference (saves memory)
            generated_ids = model.generate(
                **inputs, 
                max_new_tokens=600, 
                do_sample=False # Explicitly use greedy search for speed/accuracy in OCR
            )
        
        generated_text = processor.batch_decode(
            generated_ids, 
            skip_special_tokens=True, 
            clean_up_tokenization_spaces=False
        )[0]
        
        # Clean up
        if "assistant\n" in generated_text:
            extracted_text = generated_text.split("assistant\n")[-1].strip()
        else:
            extracted_text = generated_text.strip()

        full_text += f"\n--- Page {i + 1} ---\n" + extracted_text
        print(f"Processed page {i + 1}/{len(image_paths)}")
        
        # Clear VRAM/RAM for next page
        del inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
    return full_text

def clear_vlm_model():
    """Unloads the VLM model to free up memory/VRAM."""
    global _model, _processor
    print("Unloading VLM model...")
    del _model
    del _processor
    _model = None
    _processor = None
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Test block
    pass
