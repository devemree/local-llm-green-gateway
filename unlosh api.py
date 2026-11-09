import os
import time

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


load_dotenv(override=True)

BASE_URL = os.getenv("UNSLOTH_BASE_URL", "http://127.0.0.1:8888/v1").rstrip("/")
API_KEY = os.getenv("UNSLOTH_API_KEY", "not-needed")
MODEL = os.getenv("UNSLOTH_MODEL")
REQUEST_TIMEOUT = float(os.getenv("UNSLOTH_TIMEOUT", "300"))


def create_stream(client: OpenAI, model_id: str):
    """`stream_options` desteklemeyen sunucularda da çalışacak şekilde dener."""
    common = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "Sen yardımcı bir asistansın."},
            {"role": "user", "content": "Merhaba, kendini kısaca tanıt."},
        ],
        "temperature": 0.7,
        "max_tokens": 512,
        "stream": True,
    }

    try:
        return client.chat.completions.create(
            **common,
            stream_options={"include_usage": True},
        )
    except OpenAIError as exc:
        if "stream_options" not in str(exc).lower():
            raise
        print("(Sunucu stream_options desteklemiyor; token sayısı alınamayacak.)")
        return client.chat.completions.create(**common)


def main() -> int:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=REQUEST_TIMEOUT)

    try:
        models = client.models.list().data
    except OpenAIError as exc:
        print(f"Model sunucusuna erişilemedi ({BASE_URL}): {exc}")
        return 1

    if not models:
        print("Sunucuda yüklü model yok. Unsloth'ta modeli yükleyin.")
        return 1

    available_model_ids = {model.id for model in models}
    model_id = MODEL or models[0].id
    if model_id not in available_model_ids:
        print(f"Model bulunamadı: {model_id}")
        print(f"Mevcut modeller: {', '.join(sorted(available_model_ids))}")
        return 1
    print(f"Kullanılan model: {model_id}")

    start = time.perf_counter()
    first_content_time = None
    chunk_count = 0
    completion_tokens = None

    try:
        stream = create_stream(client, model_id)

        for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                completion_tokens = getattr(usage, "completion_tokens", None)
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                if first_content_time is None:
                    first_content_time = time.perf_counter()
                chunk_count += 1
                print(delta, end="", flush=True)
    except OpenAIError as exc:
        print(f"\nYanıt alınamadı: {exc}")
        return 1

    end = time.perf_counter()
    print("\n" + "-" * 40)

    if first_content_time is None:
        print("Model yanıt üretmedi.")
        return 0

    generation_time = end - first_content_time
    print(f"İlk içerik süresi : {first_content_time - start:.2f} sn")
    print(f"Toplam süre       : {end - start:.2f} sn")
    if completion_tokens is not None:
        print(f"Üretilen token    : {completion_tokens}")
        if generation_time > 0:
            print(f"Üretim hızı       : {completion_tokens / generation_time:.2f} token/sn")
    else:
        print(f"Alınan stream parçası: {chunk_count} (token sayısı değil)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
