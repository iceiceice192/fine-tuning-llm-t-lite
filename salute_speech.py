import requests

ASR_URL = "https://smartspeech.sber.ru/api/v1/asr"
TTS_URL = "https://smartspeech.sber.ru/api/v1/tts"

def salute_asr(audio_bytes: bytes, token: str) -> str:
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "audio/wav",
    }
    r = requests.post(ASR_URL, headers=headers, data=audio_bytes)
    r.raise_for_status()
    return r.json()["result"]


def salute_tts(text: str, token: str) -> bytes:
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "text": text,
        "voice": "oksana",
        "format": "wav",
    }
    r = requests.post(TTS_URL, headers=headers, json=payload)
    r.raise_for_status()
    return r.content
