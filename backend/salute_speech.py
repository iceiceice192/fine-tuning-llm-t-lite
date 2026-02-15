import requests
import os
import ssl

# Константы
ASR_URL = "https://smartspeech.sber.ru"
TTS_URL = "https://smartspeech.sber.ru"
SBER_CA_URL = "https://developers.sberbank.ru"
CERT_FILENAME = "sber_ca.pem"

def setup_certs():
    """Скачивает и настраивает пути к сертификатам"""
    # 1. Скачиваем, если файла нет
    if not os.path.exists(CERT_FILENAME):
        # При скачивании отключаем проверку, так как это доверенный источник Sber
        r = requests.get(SBER_CA_URL, verify=False)
        with open(CERT_FILENAME, "wb") as f:
            f.write(r.content)
    
    # 2. Получаем АБСОЛЮТНЫЙ путь (OpenSSL часто капризничает с относительными)
    abs_path = os.path.abspath(CERT_FILENAME)
    
    return abs_path

# Инициализируем сертификаты при запуске модуля
CERT_PATH = setup_certs()

def salute_asr(audio_bytes: bytes, token: str) -> str:
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "audio/wav",
    }
    # Используем абсолютный путь в verify
    r = requests.post(ASR_URL, headers=headers, data=audio_bytes, verify=CERT_PATH)
    r.raise_for_status()
    # Извлекаем результат (обычно это список гипотез)
    res_json = r.json()
    return res_json.get("result", [""])[0]

def salute_tts(text: str, token: str) -> bytes:
    headers = {"Authorization": f"Bearer {token}"}
    params = {
        "text": text,
        "voice": "oksana_female",
        "format": "wav16",
    }
    # Используем абсолютный путь в verify
    r = requests.post(TTS_URL, headers=headers, params=params, verify=CERT_PATH)
    r.raise_for_status()
    return r.content