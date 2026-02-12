from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response
import torch
import os 

from model_loader import load_model
from salute_speech import salute_asr, salute_tts

SALUTE_TOKEN = os.getenv("SALUTE_TOKEN")

app = FastAPI()

tokenizer, model = load_model()

SYSTEM_PROMPT = (
    "Ты — голосовой помощник SlovoVed, учитель русского языка. "
    "Ты корректно исправляешь ошибки, объясняешь правила и даёшь примеры."
)

@app.post("/voice")
async def voice_chat(audio: UploadFile = File(...)):
    audio_bytes = await audio.read()

    # 1. ASR
    user_text = salute_asr(audio_bytes, SALUTE_TOKEN)

    # 2. Prompt
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Ученик: {user_text}\n"
        f"Учитель:"
    )

    # 3. LLM
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.6,
            do_sample=True,
        )

    answer = tokenizer.decode(output[0], skip_special_tokens=True)
    answer = answer.split("Учитель:")[-1].strip()

    # 4. TTS
    audio_out = salute_tts(answer, SALUTE_TOKEN)

    return Response(
        content=audio_out,
        media_type="audio/wav"
    )
