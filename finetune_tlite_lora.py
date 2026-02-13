import os
import json
import torch
import argparse
import sys
import json
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from safetensors.torch import load_file
import math

# ==== ПАРАМЕТРЫ ====
MODEL_NAME = "t-tech/T-lite-it-2.1"
DATA_PATH = "russian_teacher_dataset.jsonl"
OUT_DIR = "./tlite_lora_output"
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "down_proj", "up_proj"]
BATCH_SIZE = 1  # Reduced batch size
EPOCHS = 3
MAX_LENGTH = 1024
GRAD_ACCUM_STEPS = 4  # Increased gradient accumulation steps
LEARNING_RATE = 2e-4
SAVE_PEFT_DIR = os.path.join(OUT_DIR, "lora_adapter")
HF_TOKEN = os.getenv("HF_TOKEN")

# Add this line to avoid CUDA memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Если токен не установлен, добавь здесь:
if not HF_TOKEN:
    HF_TOKEN = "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"  # ← ВСТАВЬ СВОЙ ТОКЕН
    print(f"✓ Using HF_TOKEN: {HF_TOKEN[:10]}...")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SAVE_PEFT_DIR, exist_ok=True)

# ==== ИСПРАВЛЕНА ФУНКЦИЯ ДЛЯ ПАРСИНГА ДАТАСЕТА ====
def build_prompt_from_record(rec):
    """
    Парсит датасет в формате messages (ChatML).
    """
    if isinstance(rec, dict):
        # ✅ ДОБАВЛЕН ПАРСИНГ ДЛЯ ФОРМАТА MESSAGES!
        if "messages" in rec:
            messages = rec["messages"]
            system_msg = ""
            user_msg = ""
            assistant_msg = ""
            
            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", "")
                
                if role == "system":
                    system_msg = content
                elif role == "user":
                    user_msg = content
                elif role == "assistant":
                    assistant_msg = content
            
            # Формируем промпт
            if system_msg:
                prompt = f"System: {system_msg}\n\nUser: {user_msg}\n\nAssistant:"
            else:
                prompt = f"User: {user_msg}\n\nAssistant:"
            
            return prompt, assistant_msg
        
        # Старые форматы (на всякий случай)
        if "instruction" in rec and "output" in rec:
            instr = rec.get("instruction", "")
            inp = rec.get("input", "")
            if inp:
                prompt = f"### Instruction:\n{instr}\n\n### Input:\n{inp}\n\n### Response:\n"
            else:
                prompt = f"### Instruction:\n{instr}\n\n### Response:\n"
            target = rec.get("output", "")
            return prompt, target

        if "prompt" in rec and "answer" in rec:
            return rec["prompt"], rec["answer"]

        if "text" in rec and "label" in rec:
            return rec["text"], rec["label"]

        if "input" in rec and "output" in rec:
            return rec["input"], rec["output"]

    # fallback
    return json.dumps(rec, ensure_ascii=False), ""

# ==== Загрузка датасета ====
def load_local_jsonl(path):
    try:
        ds = load_dataset("json", data_files=path, split="train")
        print(f"✓ Loaded {len(ds)} examples from {path}")
        # Выведем первый пример для проверки
        if len(ds) > 0:
            print(f"✓ First example keys: {ds[0].keys()}")
            prompt, target = build_prompt_from_record(ds[0])
            print(f"✓ Parsed prompt length: {len(prompt)}, target length: {len(target)}")
        return ds
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset: {e}")

# ==== Подготовка данных ====
def prepare_dataset(tokenizer, ds):
    data = []
    skipped = 0
    
    for idx, rec in enumerate(ds):
        prompt, target = build_prompt_from_record(rec)
        
        # Проверка что данные парсятся
        if not target:
            skipped += 1
            continue
            
        full = (prompt + " " + target).strip()
        enc_full = tokenizer(full, truncation=True, max_length=MAX_LENGTH)
        ids = enc_full["input_ids"]
        
        # Маскируем промпт
        enc_prompt = tokenizer(prompt, truncation=True, max_length=MAX_LENGTH)
        prompt_len = len(enc_prompt["input_ids"])
        labs = ids.copy()
        for i in range(min(prompt_len, len(labs))):
            labs[i] = -100
        
        data.append({"input_ids": ids, "labels": labs})
    
    print(f"✓ Prepared {len(data)} examples (skipped {skipped})")
    
    import datasets as dsmod
    new_ds = dsmod.Dataset.from_list(data)
    return new_ds

# ==== Загрузка модели ====
def load_model_and_tokenizer(model_name):
    print(f"Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        token=HF_TOKEN
    )

    # Добавляем pad_token если его нет
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")

    if cuda_available:
        print("Loading model with BitsAndBytesConfig for 4-bit...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, # Changed to 4-bit quantization
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        max_memory = {0: "13GiB", "cpu": "60GiB"} # Adjust these values based on actual GPU/CPU resources

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            max_memory=max_memory,
            trust_remote_code=True,
            token=HF_TOKEN
        )
        model = prepare_model_for_kbit_training(model)
    else:
        print("Loading OPTIMIZED CPU model...")
        # ✅ Квантизация на CPU через bitsandbytes
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            token=HF_TOKEN
        )

    return model, tokenizer

# ==== LoRA конфигурация ====
def apply_lora(model):
    config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM"
    )
    peft_model = get_peft_model(model, config)
    peft_model.print_trainable_parameters()  # Покажет сколько параметров обучается
    return peft_model

# ==== Тренировка ====
def train():
    print("=" * 50)
    print("Starting training...")
    print("=" * 50)

    # Set locale for proper character encoding handling
    os.environ["LC_ALL"] = "en_US.UTF-8"
    os.environ["LANG"] = "en_US.UTF-8"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    print("✓ Environment locale set to UTF-8")

    # Загрузка данных
    raw = load_local_jsonl(DATA_PATH)
    model, tokenizer = load_model_and_tokenizer(MODEL_NAME)
    train_ds = prepare_dataset(tokenizer, raw)

    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    # Применяем LoRA
    model = apply_lora(model)

    # Training args
    training_args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        dataloader_pin_memory=False,  # Для CPU
        fp16=torch.cuda.is_available(),
        logging_steps=10,  # Чаще логировать
        save_strategy="epoch",  # ✅ СОХРАНЯТЬ ПОСЛЕ КАЖДОЙ ЭПОХИ
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        gradient_checkpointing=True, # Enable gradient checkpointing
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=data_collator,
    )

    # Обучение
    print("\n" + "=" * 50)
    print("Training started...")
    print("=" * 50 + "\n")
    trainer.train()

    # ✅ ПРАВИЛЬНОЕ СОХРАНЕНИЕ
    print(f"\n{'='*50}")
    print(f"Saving LoRA adapter to {SAVE_PEFT_DIR}")
    print("=" * 50)

    model.save_pretrained(SAVE_PEFT_DIR)
    tokenizer.save_pretrained(SAVE_PEFT_DIR)

    print(f"✓ LoRA adapter saved successfully!")
    print(f"✓ Location: {SAVE_PEFT_DIR}")

    # Проверяем что файлы созданы
    files = os.listdir(SAVE_PEFT_DIR)
    print(f"✓ Saved files: {files}")

# ==== ✅ ИСПРАВЛЕНА ФУНКЦИЯ INFERENCE ====
def inference_example(prompt, adapter_dir=SAVE_PEFT_DIR):
    print(f"Loading model for inference from {adapter_dir}...")

    cuda = torch.cuda.is_available()
    base = None

    # Загружаем базовую модель
    if cuda:
        print("Loading base model with BitsAndBytesConfig for 4-bit...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, # Changed to 4-bit quantization
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        max_memory = {0: "13GiB", "cpu": "60GiB"} # Adjust these values based on actual GPU/CPU resources

        base = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            max_memory=max_memory,
            trust_remote_code=True,
            token=HF_TOKEN
        )
    else:
        print("Loading OPTIMIZED CPU model...")
        # ✅ Квантизация на CPU через bitsandbytes
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cpu",
        trust_remote_code=True,
        token=HF_TOKEN
    )
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, token=HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # РАБОЧАЯ ЗАГРУЗКА LoRA БЕЗ HF HUB
    # Config
    config_path = os.path.join(adapter_dir, "adapter_config.json")
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = json.load(f)
    peft_config = LoraConfig(**config_dict)
    
    # Модель + веса
    peft_model = get_peft_model(base, peft_config)
    peft_model.load_state_dict(
        load_file(os.path.join(adapter_dir, "adapter_model.safetensors"), device="cpu"), 
        strict=False
    )
    peft_model.eval()
    
    # Генерация
    inputs = tokenizer(prompt, return_tensors="pt").to(peft_model.device)
    with torch.no_grad():
        outputs = peft_model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.7)
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if generated.startswith(prompt):
        generated = generated[len(prompt):].strip()
    
    return generated

# ==== Запуск ====
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "inference"], default="train")
    parser.add_argument("--prompt", type=str, default=None)

    # Use parse_known_args to ignore unknown arguments passed by the kernel
    args, unknown = parser.parse_known_args()

    if args.mode == "train":
        train()
    else:
        if not args.prompt:
            raise SystemExit("Для inference укажите --prompt 'ваш текст'")
        result = inference_example(args.prompt)
        print(f"\n{'='*50}")
        print("РЕЗУЛЬТАТ:")
        print("=" * 50)
        print(result)