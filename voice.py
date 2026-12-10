# voice.py - the ears and the mouth of the agent.
#   transcribe(): speech -> text   (Groq Whisper)
#   speak():      text -> speech   (edge-tts, has Urdu and English voices)
import asyncio
import os
import re

from groq import Groq

STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")

VOICES = {                                   # (language, gender) -> neural voice name
    ("ur", "female"): "ur-PK-UzmaNeural",
    ("ur", "male"): "ur-PK-AsadNeural",
    ("en", "female"): "en-IN-NeerjaNeural",
    ("en", "male"): "en-IN-PrabhatNeural",
}

YES_WORDS = {"yes", "yeah", "yep", "ok", "okay", "confirm", "sure", "approve", "proceed", "haan", "han", "ji", "jee",
             "theek", "thik", "جی", "ہاں", "ہان", "ٹھیک", "کنفرم", "تصدیق"}
NO_WORDS = {"no", "nope", "cancel", "reject", "stop", "dont", "don't", "nahi", "nahin", "nai", "mat",
            "نہیں", "نہی", "نا", "مت", "کینسل", "منسوخ", "رد"}


def transcribe(audio_bytes: bytes, language: str | None = None, filename: str = "voice.wav") -> str:
    """Turn recorded speech into text. language: 'en', 'ur' or None for auto-detect."""
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    kwargs = {"file": (filename, audio_bytes), "model": STT_MODEL, "temperature": 0}
    if language:
        kwargs["language"] = language
    return client.audio.transcriptions.create(**kwargs).text.strip()


def is_urdu(text: str) -> bool:
    return bool(re.search(r"[؀-ۿ]", text or ""))


def clean_for_speech(text: str, limit: int = 450) -> str:
    """Remove markdown, emojis and symbols that sound bad when read aloud."""
    text = re.sub(r"[*_`#>|~]", "", text or "")
    text = re.sub(r"[\U00010000-\U0010ffff☀-➿️]", "", text)    # emojis
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


async def _tts(text: str, voice: str) -> bytes:
    import edge_tts
    audio = b""
    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    return audio


def speak(text: str, gender: str = "female") -> bytes:
    """Turn text into mp3 bytes. The voice (Urdu or English) is chosen from the text itself."""
    text = clean_for_speech(text)
    if not text:
        return b""
    voice = VOICES[("ur" if is_urdu(text) else "en", gender)]
    return asyncio.run(_tts(text, voice))


def yes_no(text: str):
    """Understand a spoken answer to 'Do you confirm?'. Returns 'yes', 'no' or None."""
    words = set(re.findall(r"[\w']+", (text or "").lower()))
    if words & NO_WORDS:            # 'no' wins, so we never act when the customer is unsure
        return "no"
    if words & YES_WORDS:
        return "yes"
    return None


def approval_prompt(calls: list, urdu: bool) -> str:
    """What the agent says out loud when it is waiting for the customer's confirmation."""
    c = calls[0]
    a = c["args"]
    if c["name"] == "create_booking":
        if urdu:
            return f"کیا میں {a.get('slot')} کے لیے بکنگ کنفرم کر دوں؟ ہاں یا نہیں بولیں۔"
        return f"Shall I confirm the booking for {a.get('slot')}? Please say yes or no."
    if urdu:
        return "کیا میں آپ کے لیے سپورٹ ٹکٹ بنا دوں؟ ہاں یا نہیں بولیں۔"
    return "Shall I open a support ticket for you? Please say yes or no."