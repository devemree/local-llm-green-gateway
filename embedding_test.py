import json
import math
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(override=True)

BASE_URL = os.getenv("EMBEDDING_BASE_URL", "http://127.0.0.1:9932/v1").rstrip("/")
MODEL = os.getenv("EMBEDDING_MODEL", "embeddinggemma-2-BF16")
MODEL_PATH = Path(
    os.getenv(
        "EMBEDDING_MODEL_PATH",
        r"C:\Users\emreq\.cache\huggingface\hub\embeddinggemma-2-BF16.gguf",
    )
)
LLAMA_EXE = (
    os.getenv("LLAMA_EXE")
    or shutil.which("llama-server")
    or shutil.which("llama")
    or "llama-server"
)
API_KEY = os.getenv("LLM_API_KEY", "not-needed")
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 9932
SERVER_TIMEOUT = 180

TEXTS = [
    "Arşimet prensibi, bir cismin yer değiştirdiği sıvının ağırlığı kadar kaldırma kuvveti görmesini açıklar.",
    "Bir cismin yüzmesi, kaldırma kuvveti ve sıvının yoğunluğu ile ilişkilidir.",
]


def request_json(path: str, payload: dict | None = None) -> dict:
    data = None
    headers = {"Authorization": f"Bearer {API_KEY}"}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def embed(texts: list[str]) -> list[list[float]]:
    try:
        result = request_json("/embeddings", {"model": MODEL, "input": texts})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Embedding API HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Embedding API bağlantı hatası: {exc}") from exc

    try:
        return [item["embedding"] for item in result["data"]]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(
            "Beklenmeyen embedding API cevabı:\n"
            + json.dumps(result, indent=2, ensure_ascii=False)
        ) from exc


def server_models() -> list[str] | None:
    """Sunucu hazırsa model listesini, değilse None döndürür."""
    try:
        result = request_json("/models")
    except (urllib.error.URLError, TimeoutError):
        return None
    except urllib.error.HTTPError:
        return None

    return [item["id"] for item in result.get("data", [])]


def find_model_path() -> Path:
    if MODEL_PATH.is_file():
        return MODEL_PATH

    hub = Path.home() / ".cache" / "huggingface" / "hub"
    candidates = sorted(hub.rglob("*.gguf")) if hub.is_dir() else []

    # Model adıyla eşleşen dosyayı otomatik bul (ör. embeddinggemma-2-BF16.gguf).
    preferred = [path for path in candidates if MODEL.lower() in path.name.lower()]
    if preferred:
        print(f"GGUF otomatik bulundu: {preferred[0]}")
        return preferred[0]

    hint = ""
    if candidates:
        listed = "\n".join(f"  - {path}" for path in candidates[:5])
        hint = f"\nBulunan GGUF dosyaları:\n{listed}"

    raise FileNotFoundError(
        f"Embedding GGUF bulunamadı: {MODEL_PATH}\n"
        "EMBEDDING_MODEL_PATH ortam değişkenini gerçek .gguf dosyasına "
        "yönlendirin." + hint
    )


def start_embedding_server() -> subprocess.Popen[str] | None:
    models = server_models()
    if models is not None:
        if MODEL not in models:
            raise RuntimeError(
                f"{BASE_URL} adresinde zaten bir sunucu çalışıyor ama "
                f"'{MODEL}' modeli yüklü değil. Mevcut modeller: "
                f"{', '.join(models) or '(yok)'}. Sunucuyu kapatıp tekrar deneyin."
            )
        print(f"Mevcut embedding sunucusu kullanılacak ({MODEL}).")
        return None

    model_path = find_model_path()

    if shutil.which(LLAMA_EXE) is None and not Path(LLAMA_EXE).is_file():
        raise FileNotFoundError(
            f"llama-server bulunamadı: {LLAMA_EXE}\n"
            "llama.cpp'yi kurun veya LLAMA_EXE ortam değişkenini ayarlayın."
        )

    command = [
        LLAMA_EXE,
        "serve",
        "--model",
        str(model_path),
        "--embedding",
        "--host",
        SERVER_HOST,
        "--port",
        str(SERVER_PORT),
        "--alias",
        MODEL,
    ]

    print(f"Embedding modeli başlatılıyor: {model_path}")
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    deadline = time.monotonic() + SERVER_TIMEOUT
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = process.stdout.read() if process.stdout is not None else ""
            raise RuntimeError(
                "Llama embedding sunucusu başlatılamadı.\n"
                f"Çıkış kodu: {process.returncode}\n"
                f"Llama çıktısı:\n{output}"
            )
        if server_models() is not None:
            print("Embedding sunucusu hazır.")
            return process
        time.sleep(1)

    process.kill()
    process.wait(timeout=10)
    raise TimeoutError(
        f"Embedding sunucusu {SERVER_TIMEOUT} saniye içinde hazır olmadı."
    )


def cosine_similarity(left: list[float], right: list[float]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))

    if left_norm == 0 or right_norm == 0:
        return 0.0

    dot_product = sum(a * b for a, b in zip(left, right))
    return dot_product / (left_norm * right_norm)


def main() -> int:
    print(f"Embedding URL: {BASE_URL}")
    print(f"Model: {MODEL}")
    print()

    try:
        server_process = start_embedding_server()
    except (FileNotFoundError, RuntimeError, TimeoutError) as exc:
        print(f"HATA: {exc}")
        return 1

    try:
        vectors = embed(TEXTS)
        print(f"Metin sayısı: {len(vectors)}")
        print(f"Vektör boyutu: {len(vectors[0])}")
        print(f"Cosine similarity: {cosine_similarity(vectors[0], vectors[1]):.4f}")
    except RuntimeError as exc:
        print(f"HATA: {exc}")
        return 1
    finally:
        if server_process is not None:
            server_process.terminate()
            try:
                server_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_process.kill()
            print("Embedding sunucusu kapatıldı.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
