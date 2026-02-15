from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
import os 
import sys

# Добавляем текущую директорию в путь для импортов
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_loader import load_model
from salute_speech import salute_asr, salute_tts

SALUTE_TOKEN = os.getenv("SALUTE_TOKEN")

app = FastAPI(title="SlovoVed API", version="1.0.0")

# CORS для работы с фронтендом
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # Vite dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Глобальные переменные для модели
tokenizer = None
model = None

@app.on_event("startup")
async def startup_event():
    """Загрузка модели при старте сервера"""
    global tokenizer, model
    print("=" * 50)
    print("Загрузка модели SlovoVed...")
    print("=" * 50)
    tokenizer, model = load_model()
    print("✓ Модель загружена и готова к работе")

SYSTEM_PROMPT = (
    "Ты — голосовой помощник SlovoVed, учитель русского языка. "
    "Ты корректно исправляешь ошибки, объясняешь правила и даёшь примеры. "
    "Отвечай кратко и понятно, по-русски."
)

@app.post("/voice")
async def voice_chat(audio: UploadFile = File(...)):
    """Голосовой чат: аудио → текст → LLM → аудио ответ"""
    try:
        audio_bytes = await audio.read()
        
        # Проверка формата
        valid_extensions = ('.wav', '.webm', '.mp3', '.ogg', '.m4a', '.mp4')
        if not audio.filename.lower().endswith(valid_extensions):
            raise HTTPException(400, f"Поддерживаются форматы: {', '.join(valid_extensions)}")

        # 1. ASR (Speech-to-Text)
        if not SALUTE_TOKEN:
            raise HTTPException(500, "SALUTE_TOKEN не настроен")
            
        user_text = salute_asr(audio_bytes, SALUTE_TOKEN)
        if not user_text or not user_text.strip():
            raise HTTPException(400, "Не удалось распознать речь")

        print(f"🎤 Распознано: {user_text}")

        # 2. Формируем промпт
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Ученик: {user_text}\n"
            f"Учитель:"
        )

        # 3. LLM генерация ответа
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
        
        # Очищаем от повторов промпта
        if "Ученик:" in answer:
            answer = answer.split("Ученик:")[0].strip()

        print(f"🤖 Ответ: {answer}")

        # 4. TTS (Text-to-Speech)
        audio_out = salute_tts(answer, SALUTE_TOKEN)

        return Response(
            content=audio_out,
            media_type="audio/wav",
            headers={"X-Response-Text": answer}  # Передаём текст в заголовке
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Ошибка обработки: {str(e)}")

@app.post("/text")
async def text_chat(request: dict):
    """Текстовый чат: текст → LLM → текст"""
    try:
        user_text = request.get("text", "").strip()
        if not user_text:
            raise HTTPException(400, "Текст запроса пуст")

        print(f"💬 Текст: {user_text}")

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Ученик: {user_text}\n"
            f"Учитель:"
        )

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
        
        if "Ученик:" in answer:
            answer = answer.split("Ученик:")[0].strip()

        print(f"🤖 Ответ: {answer}")

        return JSONResponse({"response": answer})
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Ошибка обработки: {str(e)}")

@app.get("/health")
async def health_check():
    """Проверка работоспособности"""
    return {
        "status": "ok", 
        "model_loaded": model is not None,
        "timestamp": str(torch.cuda.is_available()) if torch.cuda.is_available() else "CPU mode"
    }

@app.get("/")
async def root():
    """Корневой endpoint с информацией"""
    return {
        "service": "SlovoVed API",
        "version": "1.0.0",
        "endpoints": {
            "POST /text": "Текстовый чат",
            "POST /voice": "Голосовой чат",
            "GET /health": "Проверка статуса"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)