import argparse
import os
import time

from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, OpenAIError


load_dotenv(override=True)

# Yerel OpenAI uyumlu sunucu ayarları (.env üzerinden değiştirilebilir).
BASE_URL = os.getenv("UNSLOTH_BASE_URL", "http://127.0.0.1:8888/v1").rstrip("/")
API_KEY = os.getenv("UNSLOTH_API_KEY", "not-needed")
MODEL = os.getenv("SALUKI_MODEL", "ConwayResearch/Underdog-Saluki-27B-1.0")
REQUEST_TIMEOUT = float(os.getenv("UNSLOTH_TIMEOUT", "300"))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Underdog-Saluki modelini yerel OpenAI-uyumlu sunucuda test eder."
    )
    parser.add_argument(
        "--prompt",
        default="Hello. Introduce yourself briefly and explain what you can do.",
        help="Modele gönderilecek kullanıcı mesajı.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=int(os.getenv("SALUKI_MAX_TOKENS", "300")),
        help="Yanıt için en fazla token sayısı (varsayılan: 300).",
    )
    args = parser.parse_args()

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=REQUEST_TIMEOUT)

    try:
        available_models = [model.id for model in client.models.list().data]
        print(f"Sunucu: {BASE_URL}")
        print(f"İstenen model: {MODEL}")
        print(f"Sunucudaki modeller: {', '.join(available_models) or '(yok)'}")

        if MODEL not in available_models:
            print(
                "Model ID sunucunun listesindekiyle eşleşmiyor. "
                "SALUKI_MODEL ortam değişkenini kontrol edin."
            )
            return 1

        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer clearly and directly.",
            },
            {"role": "user", "content": args.prompt},
        ]
        started = time.perf_counter()
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=args.max_tokens,
        )
    except APIConnectionError as exc:
        print(f"Model sunucusuna erişilemedi ({BASE_URL}). Sunucu açık mı?")
        print(f"Ayrıntı: {exc}")
        return 1
    except OpenAIError as exc:
        if getattr(exc, "status_code", None) == 401:
            print(
                "Kimlik doğrulama başarısız. UNSLOTH_API_KEY ortam değişkenini "
                "kontrol edin."
            )
        print(f"İstek başarısız: {exc}")
        return 1

    finished = time.perf_counter()
    choices = getattr(response, "choices", None) or []
    content = getattr(choices[0].message, "content", "") if choices else ""
    if not isinstance(content, str) or not content.strip():
        print("Model boş yanıt döndürdü.")
        return 1

    print("\nModel yanıtı:\n")
    print(content)
    print(f"Toplam süre: {finished - started:.2f} sn")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
