"""OpenAI uyumlu sunuculara ses göndermek için ortak yardımcılar.

`main.py`, `audio_url_test.py`, `pyaudio_test.py` ve `lfm25_audio_test.py`
aynı istek gövdesini tekrar tekrar kuruyordu. Bu modül tek bir yerde toplar.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SUPPORTED_AUDIO_FORMATS = frozenset({"wav", "mp3", "m4a", "ogg", "flac"})
DEFAULT_TIMEOUT = 300.0


class AudioAPIError(RuntimeError):
    """Ses isteği hazırlanırken veya gönderilirken oluşan hatalar."""


def require_env(name: str) -> str:
    """Zorunlu bir ortam değişkenini okur; yoksa anlaşılır hata verir."""
    value = os.getenv(name)
    if not value or not value.strip():
        raise SystemExit(
            f"Eksik ortam değişkeni: {name}. "
            ".env dosyasını (.env.example ile) karşılaştırın."
        )
    return value.strip()


def detect_audio_format(audio_path: Path) -> str:
    """Dosya uzantısından API'nin beklediği ses formatını üretir."""
    audio_format = Path(audio_path).suffix.lower().lstrip(".")
    if audio_format not in SUPPORTED_AUDIO_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_FORMATS))
        raise AudioAPIError(
            f"Desteklenmeyen ses uzantısı: .{audio_format or '(yok)'}. "
            f"Şunlardan birini kullanın: {supported}."
        )
    return audio_format


def encode_audio(audio_path: Path) -> str:
    """Ses dosyasını base64 metnine çevirir."""
    path = Path(audio_path)
    if not path.is_file():
        raise AudioAPIError(f"Ses dosyası bulunamadı: {path}")
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_audio_message(audio_path: Path, prompt: str) -> dict[str, Any]:
    """Tek bir ses + metin içeren kullanıcı mesajı kurar."""
    return {
        "role": "user",
        "content": [
            {
                "type": "input_audio",
                "input_audio": {
                    "data": encode_audio(audio_path),
                    "format": detect_audio_format(audio_path),
                },
            },
            {
                "type": "text",
                "text": prompt,
            },
        ],
    }


def build_payload(
    model: str,
    audio_path: Path | None = None,
    prompt: str | None = None,
    *,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    enable_thinking: bool | None = False,
) -> dict[str, Any]:
    """`/chat/completions` için istek gövdesini kurar.

    `audio_path` verilmezse yalnızca metin mesajı gönderilir.
    `enable_thinking=None` ise `chat_template_kwargs` hiç eklenmez.
    """
    if audio_path is None and prompt is None:
        raise AudioAPIError("İstek için en az bir ses dosyası veya metin gerekli.")

    payload: dict[str, Any] = {
        "model": model,
        "messages": [],
        "temperature": temperature,
    }

    if audio_path is not None:
        payload["messages"].append(build_audio_message(audio_path, prompt or ""))
    else:
        payload["messages"].append({"role": "user", "content": prompt})

    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

    return payload


def post_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """İsteği gönderir ve ham JSON yanıtını döndürür."""
    url = f"{base_url.rstrip('/')}/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise AudioAPIError(
            f"Sunucu HTTP {exc.code} döndürdü ({url}):\n{body[-4000:]}"
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise AudioAPIError(
                f"İstek {timeout:.0f} saniye içinde yanıtlanmadı ({url})."
            ) from exc
        raise AudioAPIError(f"Sunucuya bağlanılamadı ({url}): {exc.reason}") from exc
    except TimeoutError as exc:
        raise AudioAPIError(
            f"İstek {timeout:.0f} saniye içinde yanıtlanmadı ({url})."
        ) from exc

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        text = raw.decode("utf-8", errors="replace")
        raise AudioAPIError(
            f"Sunucu geçerli JSON döndürmedi ({url}):\n{text[-2000:]}"
        ) from exc


def extract_message_text(result: dict[str, Any]) -> str:
    """Yanıttan asistan metnini çıkarır; boş/bozuk yanıtta hata verir."""
    try:
        message = result["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise AudioAPIError(
            "Beklenmeyen API yanıtı:\n"
            + json.dumps(result, indent=2, ensure_ascii=False)
        ) from exc

    content = message.get("content") if isinstance(message, dict) else None

    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            value = item.get("text") if isinstance(item, dict) else None
            if value:
                parts.append(value)
        text = "".join(parts)
    else:
        text = ""

    if not text.strip():
        raise AudioAPIError(
            "API boş yanıt döndürdü. Ham yanıt:\n"
            + json.dumps(result, indent=2, ensure_ascii=False)
        )

    return text


def ask_audio(
    base_url: str,
    model: str,
    audio_path: Path,
    question: str,
    *,
    api_key: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    enable_thinking: bool | None = False,
) -> str:
    """Sesi gönderir ve modelin metin yanıtını döndürür."""
    payload = build_payload(
        model,
        audio_path,
        question,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
    )
    result = post_chat_completion(
        base_url,
        payload,
        api_key=api_key,
        timeout=timeout,
    )
    return extract_message_text(result)
