import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os

BASE_MODEL = "t-tech/T-lite-it-2.1"
LORA_PATH = "./tlite_lora_output/lora_adapter"

tokenizer = None
model = None

HF_TOKEN = os.getenv("HF_TOKEN")

def load_model():
    global tokenizer, model

    if model is not None:
        return tokenizer, model

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    print("Loading base model (CPU)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map={"": "cpu"},
        dtype=torch.bfloat16,
        trust_remote_code=True,
        token=HF_TOKEN
    )

    if LORA_PATH:
        print("Loading LoRA adapter...")
        model = PeftModel.from_pretrained(base_model, LORA_PATH)
    else:
        model = base_model

    model.eval()
    print("Model ready.")

    return tokenizer, model

print("RAM usage before load")
import psutil
print(psutil.virtual_memory())
