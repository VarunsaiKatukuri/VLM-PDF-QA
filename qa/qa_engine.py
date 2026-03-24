import os
import torch
from typing import List
from transformers import AutoTokenizer, AutoModelForCausalLM
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# Model ID for local loading
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

# Global references for lazy loading
_model = None
_tokenizer = None

def get_qa_model():
    """Lazy loads the SmolLM2 model and tokenizer with memory optimizations."""
    global _model, _tokenizer
    if _model is None:
        print(f"Loading local QA model: {MODEL_ID} (Memory Optimized)...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
            token=HF_TOKEN
        )
    return _model, _tokenizer

def generate_answer(question: str, context_chunks: List[str]) -> str:
    """
    Generates an answer to the user's question based on the provided resume context.
    Uses lazy loading and memory-efficient configuration.
    """
    model, tokenizer = get_qa_model()
    context_text = "\n\n".join(context_chunks)
    
    messages = [
        {
            "role": "system",
            "content": "You are an expert resume assistant. Your task is to answer questions about the candidate based ONLY on the provided resume context. If the answer is not in the context, say 'I'm sorry, I couldn't find that information in the resume.' Be professional and concise."
        },
        {
            "role": "user",
            "content": f"Context: {context_text}\n\nQuestion: {question}"
        }
    ]
    
    # Apply chat template
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    # Process inputs
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate output
    print(f"Generating answer locally using {MODEL_ID}...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=250, 
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Clean up
    del inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Extract only the assistant's part
    if "assistant\n" in full_output:
        answer = full_output.split("assistant\n")[-1].strip()
    else:
        answer = full_output.replace(prompt, "").strip()
        
    return answer

if __name__ == "__main__":
    # Test block
    pass
