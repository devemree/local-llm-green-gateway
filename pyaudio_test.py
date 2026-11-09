import argparse
import os
from pathlib import Path

from audio_client import AudioAPIError, ask_audio, require_env
from dotenv import load_dotenv


load_dotenv(override=True)

BASE_URL = os.getenv("LLM_BASE_URL_OVERRIDE", require_env("LLM_BASE_URL")).rstrip("/")
MODEL = os.getenv("LLM_MODEL_OVERRIDE", require_env("LLM_MODEL"))
API_KEY = os.getenv("LLM_API_KEY", "not-needed")

DEFAULT_AUDIO_FILE = Path(__file__).with_name("english_test.wav")
REQUEST_TIMEOUT = int(os.getenv("AUDIO_REQUEST_TIMEOUT", "300"))

QUESTION = (
    "Listen carefully to this audio. "
    "First transcribe exactly what was said. "
    "Then identify the language. "
    "Finally answer: what number and what color were mentioned?"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Bir WAV dosyasını yerel ses modeline gönderir."
    )
    parser.add_argument(
        "audio",
        nargs="?",
        type=Path,
        default=DEFAULT_AUDIO_FILE,
        help=f"Gönderilecek ses dosyası (varsayılan: {DEFAULT_AUDIO_FILE.name}).",
    )
    args = parser.parse_args()

    if not args.audio.is_file():
        print(f"Ses dosyası bulunamadı: {args.audio}")
        return 1

    print(f"Sunucu: {BASE_URL}")
    print(f"Model:  {MODEL}")
    print(f"Ses:    {args.audio}")

    try:
        result = ask_audio(
            BASE_URL,
            MODEL,
            args.audio,
            QUESTION,
            api_key=API_KEY,
            timeout=REQUEST_TIMEOUT,
            temperature=0,
        )
    except AudioAPIError as exc:
        print("ERROR:")
        print(exc)
        return 1

    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
