import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from audio_client import AudioAPIError, ask_audio, require_env
from dotenv import load_dotenv


load_dotenv(override=True)

BASE_URL = os.getenv("LLM_BASE_URL_OVERRIDE", require_env("LLM_BASE_URL")).rstrip("/")
MODEL = os.getenv("LLM_MODEL_OVERRIDE", require_env("LLM_MODEL"))
URL = require_env("AUDIO_TEST_URL")

# Boş bırakılırsa tam video işlenir; sayı verilirse ilk N saniye alınır.
_audio_seconds = os.getenv("AUDIO_TEST_SECONDS", "").strip()
AUDIO_SECONDS: int | None = int(_audio_seconds) if _audio_seconds else None
REQUEST_TIMEOUT = int(os.getenv("AUDIO_REQUEST_TIMEOUT", "300"))
PROGRESS_INTERVAL = 10
MAX_TOKENS = int(os.getenv("AUDIO_TEST_MAX_TOKENS", "150"))

QUESTION = (
    "Listen carefully to this audio. "
    "What language is being spoken? "
    "Then explain in one or two sentences what is being said. "
    "Base your answer only on the audio."
)


def run_command(command: list[str], name: str, timeout: int) -> None:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        print(f"\n{name} {timeout} saniye içinde tamamlanmadı.")
        raise SystemExit(1)

    if result.returncode != 0:
        print(f"\n{name} FAILED")
        print("=" * 60)
        print(result.stderr)
        raise SystemExit(1)


def ytdlp_command() -> list[str]:
    executable = shutil.which("yt-dlp")
    return [executable] if executable else [sys.executable, "-m", "yt_dlp"]


def download_audio(tmp: Path) -> Path:
    print("1. YouTube audio indiriliyor...")

    output = tmp / "source.%(ext)s"

    run_command(
        [
            *ytdlp_command(),
            "--no-playlist",
            "-f",
            "bestaudio/best",
            "-o",
            str(output),
            URL,
        ],
        "yt-dlp",
        timeout=300,
    )

    files = sorted(tmp.glob("source.*"))

    if not files:
        raise RuntimeError("yt-dlp herhangi bir audio dosyası oluşturmadı.")

    source = files[0]

    print(f"   İndirildi: {source.name}")
    print(f"   Boyut: {source.stat().st_size / 1024 / 1024:.2f} MB")

    return source


def convert_audio(source: Path, tmp: Path) -> Path:
    duration_text = (
        f"ilk {AUDIO_SECONDS} saniye"
        if AUDIO_SECONDS is not None
        else "tam video"
    )
    print(f"\n2. {duration_text} hazırlanıyor...")

    output = tmp / "audio.wav"

    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
    ]

    if AUDIO_SECONDS is not None:
        command.extend(["-t", str(AUDIO_SECONDS)])

    command.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output),
        ]
    )

    run_command(command, "ffmpeg", timeout=300)

    if not output.exists():
        raise RuntimeError("FFmpeg audio.wav oluşturamadı.")

    print(f"   Hazır: {output.name}")
    print(f"   Boyut: {output.stat().st_size / 1024:.1f} KB")

    return output


def print_request_progress(started: float, stop_event: threading.Event) -> None:
    while not stop_event.wait(PROGRESS_INTERVAL):
        elapsed = time.monotonic() - started
        print(f"   Model yanıtı bekleniyor... {elapsed:.0f} saniye geçti", flush=True)


def ask_gemma(audio_file: Path) -> str:
    print("\n3. Audio Gemma'ya gönderiliyor...")
    print(f"   İstek boyutu: {audio_file.stat().st_size / 1024:.1f} KB (WAV)", flush=True)

    started = time.monotonic()
    stop_progress = threading.Event()
    progress_thread = threading.Thread(
        target=print_request_progress,
        args=(started, stop_progress),
        daemon=True,
    )
    progress_thread.start()

    try:
        return ask_audio(
            BASE_URL,
            MODEL,
            audio_file,
            QUESTION,
            timeout=REQUEST_TIMEOUT,
            temperature=0,
            max_tokens=MAX_TOKENS,
            enable_thinking=False,
        )
    except AudioAPIError as exc:
        print()
        print("=" * 60)
        print("AUDIO API ERROR")
        print("=" * 60)
        print(exc)
        raise SystemExit(1)
    finally:
        stop_progress.set()
        progress_thread.join()
        print(
            f"   İstek tamamlandı: {time.monotonic() - started:.1f} saniye",
            flush=True,
        )


def main():
    print("=" * 60)
    print("GEMMA AUDIO TEST")
    print("=" * 60)

    print(f"Model: {MODEL}")
    print(f"URL:   {URL}")
    print(
        f"Audio: {AUDIO_SECONDS} saniye"
        if AUDIO_SECONDS is not None
        else "Audio: tam video"
    )
    print()

    with tempfile.TemporaryDirectory() as temp_dir:
        tmp = Path(temp_dir)

        source = download_audio(tmp)
        audio = convert_audio(source, tmp)

        result = ask_gemma(audio)

    print()
    print("=" * 60)
    print("GEMMA AUDIO RESULT")
    print("=" * 60)
    print(result)


if __name__ == "__main__":
    main()
