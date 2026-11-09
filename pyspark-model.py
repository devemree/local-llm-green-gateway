"""Run Spark-X2.6 locally with llama.cpp's OpenAI-compatible server.

Usage:
    python pyspark-model.py
    python pyspark-model.py "Explain Python generators simply."
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv(override=True)

DEFAULT_LLAMA_DIR = Path(r"C:\Users\emreq\llama")
DEFAULT_SERVER_PATH = DEFAULT_LLAMA_DIR / "llama-server.exe"

_llama_exe = os.getenv("LLAMA_EXE") or shutil.which("llama-server")
SERVER_PATH = Path(_llama_exe) if _llama_exe else DEFAULT_SERVER_PATH
LLAMA_DIR = SERVER_PATH.parent if SERVER_PATH.parent.is_dir() else DEFAULT_LLAMA_DIR

MODEL_PATH = Path(
    os.getenv(
        "SPARK_MODEL_PATH",
        r"C:\Users\emreq\Downloads\Spark-X2.6-4B-Q8_0.gguf",
    )
)
HOST = os.getenv("SPARK_SERVER_HOST", "127.0.0.1")
PORT = int(os.getenv("SPARK_SERVER_PORT", "9931"))
BASE_URL = f"http://{HOST}:{PORT}"


def wait_for_server(timeout: float) -> None:
    """Wait until llama-server reports that the model is ready."""
    deadline = time.monotonic() + timeout
    health_url = f"{BASE_URL}/health"
    while time.monotonic() < deadline:
        try:
            with urlopen(health_url, timeout=2) as response:
                if response.status == 200:
                    return
        except (HTTPError, URLError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError(
        f"llama-server {timeout:.0f} saniye içinde hazır olmadı. "
        "Model yolu, CUDA kurulumu ve sunucu çıktısını kontrol edin."
    )


def start_server() -> subprocess.Popen[bytes]:
    """Start llama-server with the local GGUF model."""
    missing = [
        str(path)
        for path in (SERVER_PATH, MODEL_PATH)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Gerekli dosya bulunamadı:\n- " + "\n- ".join(missing)
        )

    command = [
        str(SERVER_PATH),
        "--model",
        str(MODEL_PATH),
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--n-gpu-layers",
        "999",
        "--ctx-size",
        "8192",
    ]
    return subprocess.Popen(
        command,
        cwd=LLAMA_DIR,
        stdout=subprocess.DEVNULL,
        stderr=None,
    )


def ask_model(prompt: str, temperature: float = 0.7) -> str:
    """Send one chat request to llama-server and return its text response."""
    payload = {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Sen yardımcı bir Türkçe asistansın. "
                    "Kullanıcı açıkça başka bir dil istemedikçe her zaman Türkçe cevap ver. "
                    "Çince veya İngilizce cevap verme. "
                    "Basit sorulara kısa ve doğrudan cevap ver."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": 1024,
        "stream": False,
        "chat_template_kwargs": {
            "enable_thinking": False,
        },
    }
    request = Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Model isteği başarısız ({error.code}): {details}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(
            "llama-server'a bağlanılamadı. Sunucunun çalıştığını kontrol edin."
        ) from error

    try:
        return result["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(f"Sunucudan beklenmeyen yanıt geldi: {result!r}") from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Tek seferlik soru. Verilmezse etkileşimli sohbet açılır.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Yanıt rastgeleliği (varsayılan: 0.7).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    server: subprocess.Popen[bytes] | None = None
    try:
        server = start_server()
        print("llama-server başlatıldı; model yükleniyor...")
        wait_for_server(timeout=300)
        print(f"Model hazır: {MODEL_PATH.name}")

        if args.prompt:
            print(ask_model(args.prompt, args.temperature))
            return 0

        print("Çıkmak için 'exit' veya 'quit' yazın.")
        while True:
            try:
                prompt = input("\nSiz: ").strip()
            except EOFError:
                break
            if prompt.lower() in {"exit", "quit"}:
                break
            if prompt:
                print(f"\nModel: {ask_model(prompt, args.temperature)}")
        return 0
    except (FileNotFoundError, RuntimeError, TimeoutError) as error:
        print(f"Hata: {error}", file=sys.stderr)
        return 1
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    raise SystemExit(main())