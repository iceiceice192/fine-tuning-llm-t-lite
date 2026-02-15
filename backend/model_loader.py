import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os
import requests

# 1. Сначала скачаем сертификат Сбера вручную в надежное место
def download_sber_ca():
    path = "sber_ca.pem"
    if not os.path.exists(path):
        url = "https://developers.sberbank.ru"
        # Скачиваем без проверки, так как это сам сертификат
        r = requests.get(url, verify=False)
        with open(path, "wb") as f:
            f.write(r.content)
    return os.path.abspath(path)

SBER_CERT = download_sber_ca()

# 2. Функции Сбера (используют SBER_CERT)
def salute_asr(audio_bytes: bytes, token: str) -> str:
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "audio/wav"}
    # Передаем сертификат ТОЛЬКО сюда
    r = requests.post("https://smartspeech.sber.ru", 
                     headers=headers, data=audio_bytes, verify=SBER_CERT)
    r.raise_for_status()
    return r.json().get("result", [""])[0]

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
