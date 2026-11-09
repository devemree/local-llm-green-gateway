import argparse
import os
from pathlib import Path

from audio_client import AudioAPIError, build_audio_message
from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, OpenAIError


load_dotenv(override=True)

# Yerel OpenAI uyumlu sunucu ayarları (.env üzerinden değiştirilebilir).
BASE_URL = os.getenv("UNSLOTH_BASE_URL", "http://127.0.0.1:8888/v1").rstrip("/")
API_KEY = os.getenv("UNSLOTH_API_KEY", "not-needed")
MODEL = os.getenv("LFM25_MODEL", "LiquidAI/LFM2.5-Audio-1.5B-GGUF")
REQUEST_TIMEOUT = float(os.getenv("UNSLOTH_TIMEOUT", "300"))
AUDIO_PROMPT = (
    "Bu sesi dikkatlice dinle. Önce duyduğun konuşmayı mümkün olduğunca "
    "aynen yaz, sonra konuşulan dili belirt ve kısa bir özet ver. "
    "Yalnızca seste duyduklarına dayan."
)


def build_messages(audio_path: Path | None) -> list[dict[str, object]]:
    if audio_path is None:
        return [
            {
                "role": "system",
                "content": "Respond with text only. Do not repeat the user's prompt.",
            },
            {
                "role": "user",
                "content": "What is your model name? Answer in one short sentence.",
            },
        ]

    return [build_audio_message(audio_path, AUDIO_PROMPT)]


def response_text(response: object) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""

    content = getattr(choices[0].message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
            if text:
                parts.append(text)
        return "".join(parts)
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="LFM2.5-Audio GGUF modelini yerel OpenAI-uyumlu sunucuda test eder."
    )
    parser.add_argument(
        "--audio",
        type=Path,
        help="Modele gönderilecek ses dosyası; verilmezse metin sağlık testi yapılır.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=int(os.getenv("LFM25_MAX_TOKENS", "512")),
        help="Yanıt için en fazla token sayısı (varsayılan: 512).",
    )
    args = parser.parse_args()

    if args.audio is not None and not args.audio.is_file():
        print(f"Ses dosyası bulunamadı: {args.audio}")
        return 1

    try:
        messages = build_messages(args.audio)
    except (AudioAPIError, OSError) as exc:
        print(f"Ses dosyası hazırlanamadı: {exc}")
        return 1

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=REQUEST_TIMEOUT)

    try:
        available_models = [model.id for model in client.models.list().data]
        print(f"Sunucu: {BASE_URL}")
        print(f"İstenen model: {MODEL}")
        print(f"Sunucudaki modeller: {', '.join(available_models) or '(yok)'}")

        if MODEL not in available_models:
            print(
                "Model ID sunucunun listesindekiyle eşleşmiyor. "
                "Unsloth/llama.cpp model adını kontrol edin veya "
                "LFM25_MODEL ortam değişkenini ayarlayın."
            )
            return 1

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0,
            max_tokens=args.max_tokens,
        )
    except APIConnectionError as exc:
        print(f"Model sunucusuna erişilemedi ({BASE_URL}). Sunucu açık mı?")
        print(f"Ayrıntı: {exc}")
        return 1
    except (OpenAIError, ValueError, OSError) as exc:
        if getattr(exc, "status_code", None) == 401:
            print(
                "Kimlik doğrulama başarısız. UNSLOTH_API_KEY ortam değişkenini "
                "sunucunun geçerli anahtarıyla ayarlayın."
            )
        print(f"İstek başarısız: {exc}")
        return 1

    content = response_text(response)
    if not content.strip():
        print("Model boş yanıt döndürdü.")
        return 1

    print("\nModel yanıtı:\n")
    print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
