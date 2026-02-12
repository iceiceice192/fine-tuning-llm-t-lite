import torch
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_NAME = "t-tech/T-lite-it-2.1"
LORA_PATH = "./tlite_lora_output/lora_adapter"  # если уже дообучал

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map={"": "cpu"},
        dtype=torch.float32,
        trust_remote_code=True,
    )

    if os.path.exists(LORA_PATH):
        model = PeftModel.from_pretrained(model, LORA_PATH)

    model.eval()
    return tokenizer, model


def generate(text):
    tokenizer, model = load_model()
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True,
        )
    return tokenizer.decode(output[0], skip_special_tokens=True)


if __name__ == "__main__":
    while True:
        q = input(">> ")
        print(generate(q))
