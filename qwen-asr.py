from pathlib import Path

from openai import OpenAI

BASE = "http://127.0.0.1:8888"
KEY = "sk-unsloth-bac63c1a71d355ae5546e2659c80cd44"
AUDIO_FILE = Path(__file__).with_name("evrimagaci.mp3")

client = OpenAI(base_url=f"{BASE}/v1", api_key=KEY)

with AUDIO_FILE.open("rb") as audio:
    transcript = client.audio.transcriptions.create(
        model="qwen3-asr-1.7b",
        file=audio,
    )
print(transcript.text)