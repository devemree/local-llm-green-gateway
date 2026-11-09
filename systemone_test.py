"""TypeSafe /v1/systemone karar modeli (Decision Model) kontrol ve test aracı.

1. /api/settings/systemone üzerinden SystemOne ayarlarını, aktif modeli ve mevcut karar modellerini listeler.
2. /v1/models üzerinden sunucudaki genel GGUF/ASR/TTS modellerini listeler.
3. /v1/systemone uç noktasını evet/hayır (noul), çoktan seçmeli (choice) ve puanlama (score) sorularıyla test eder.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from typing import Any

from dotenv import load_dotenv

load_dotenv(override=True)

DEFAULT_BASE_URL = os.getenv("UNSLOTH_BASE_URL", "http://127.0.0.1:8888/v1").rstrip("/")
_env_key = os.getenv("UNSLOTH_API_KEY", "").strip()
DEFAULT_API_KEY = (
    _env_key
    if _env_key and _env_key != "not-needed"
    else "sk-unsloth-f47676a2cd83f89a3b1644bad7a04b0a"
)
DEFAULT_MODEL = os.getenv("SYSTEMONE_MODEL", "jev-latest")
TIMEOUT = float(os.getenv("UNSLOTH_TIMEOUT", "300"))


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    api_key: str | None = None,
    timeout: float = TIMEOUT,
) -> tuple[int, Any]:
    headers = {"Accept": "application/json"}
    if api_key and api_key != "not-needed":
        headers["Authorization"] = f"Bearer {api_key}"

    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = raw
        return exc.code, parsed


def check_systemone_settings(base_url: str, api_key: str) -> dict[str, Any]:
    root = base_url.removesuffix("/v1")
    url = f"{root}/api/settings/systemone"
    print(f"[1] SystemOne Ayarları ve Modelleri: GET {url}")
    try:
        status, data = http_json(url, api_key=api_key)
    except urllib.error.URLError as exc:
        print(f"    Sunucuya bağlanılamadı: {exc.reason}")
        return {}

    print(f"    HTTP {status}")
    if isinstance(data, dict):
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return data
    return {}


def check_models(base_url: str, api_key: str) -> list[dict[str, Any]]:
    url = f"{base_url}/models"
    print(f"\n[2] Sunucudaki Tüm Modeller: GET {url}")
    try:
        status, data = http_json(url, api_key=api_key)
    except urllib.error.URLError as exc:
        print(f"    Sunucuya bağlanılamadı: {exc.reason}")
        return []

    print(f"    HTTP {status}")
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        models = data["data"]
        for m in models:
            mid = m.get("id")
            quant = m.get("quant", "-")
            task = m.get("task", "llm/multimodal")
            loaded = "Yüklü" if m.get("loaded") else "Yüklü değil"
            print(f"    - {mid} (quant: {quant}, görev: {task}, durum: {loaded})")
        return models
    return []


def test_systemone(
    base_url: str,
    api_key: str,
    model: str,
    text: str,
) -> int:
    url = f"{base_url}/systemone"
    print(f"\n[3] Karar Modeli Testi: POST {url} (model={model})")

    payload: dict[str, Any] = {
        "model": model,
        "state": text,
        "questions": {
            "iade_talebi_mi": {
                "type": "noul",
                "instructions": "Kullanıcı ücret iadesi veya iptal talep ediyor mu?",
            },
            "departman": {
                "type": "choice",
                "instructions": "Bu mesaj hangi departmana yönlendirilmeli?",
                "criteria": {
                    "fatura": "Ödeme, çift çekim, iade ve abonelik ücret sorunları.",
                    "teknik": "Uygulama hatası, çökme, bağlantı veya performans sorunları.",
                    "hesap": "Şifre sıfırlama, giriş yapamama ve profil ayarları.",
                },
            },
            "aciliyet": {
                "type": "score",
                "instructions": "Bu talebin aciliyet seviyesi nedir?",
                "criteria": [
                    "Düşük - genel soru veya öneri",
                    "Orta - kullanımı zorlaştıran sorun",
                    "Yüksek - ödeme kaybı veya hizmeti tamamen engelleyen kritik sorun",
                ],
            },
        },
    }

    try:
        status, result = http_json(url, payload, api_key=api_key)
    except urllib.error.URLError as exc:
        print(f"\n    Bağlantı hatası: {exc.reason}")
        return 1

    print(f"\n    Yanıt (HTTP {status}):")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if 200 <= status < 300 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Sunucu adresi (varsayılan: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--api-key",
        default=DEFAULT_API_KEY,
        help="API anahtarı",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Karar modeli adı (varsayılan: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--state",
        default=(
            "Bu ay aboneliğim için kartımdan iki kez ücret çekilmiş! "
            "Hizmete de erişemiyorum, lütfen fazla çekilen tutarı hemen iade edin."
        ),
        help="Değerlendirilecek metin (state)",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    check_systemone_settings(base_url, args.api_key)
    check_models(base_url, args.api_key)
    return test_systemone(base_url, args.api_key, args.model, args.state)


if __name__ == "__main__":
    raise SystemExit(main())
