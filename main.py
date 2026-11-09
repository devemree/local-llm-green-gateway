import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from audio_client import AudioAPIError, ask_audio, require_env

load_dotenv(override=True)

os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
os.environ.setdefault("BROWSER_USE_CLOUD_SYNC", "false")

from browser_use import Agent, ChatOpenAI, Tools

BASE_URL = os.getenv("LLM_BASE_URL_OVERRIDE", require_env("LLM_BASE_URL")).rstrip("/")
API_KEY = os.getenv("LLM_API_KEY", "not-needed")
MODEL = os.getenv("LLM_MODEL_OVERRIDE", require_env("LLM_MODEL"))

TASK = os.getenv(
    "TASK_OVERRIDE",
    os.getenv(
        "TASK",
    "Open https://example.com and tell me the page title.",
    ),
)

MAX_STEPS = int(os.getenv("MAX_STEPS", "20"))

# 0 veya negatif değer "tam ses" anlamına gelir.
MAX_AUDIO_SECONDS = int(os.getenv("MAX_AUDIO_SECONDS", "120"))
REQUEST_TIMEOUT = int(os.getenv("AUDIO_REQUEST_TIMEOUT", "300"))
MEDIA_DOWNLOAD_TIMEOUT = int(os.getenv("MEDIA_DOWNLOAD_TIMEOUT", "300"))
FFMPEG_TIMEOUT = int(os.getenv("FFMPEG_TIMEOUT", "300"))

vision_setting = os.getenv("USE_VISION", "auto").lower()

if vision_setting == "auto":
    USE_VISION = "auto"
else:
    USE_VISION = vision_setting == "true"


tools = Tools()


def ask_model_with_audio(audio_path: Path, question: str) -> str:
    return ask_audio(
        BASE_URL,
        MODEL,
        audio_path,
        question,
        api_key=API_KEY,
        timeout=REQUEST_TIMEOUT,
        enable_thinking=False,
    )


def ytdlp_command() -> list[str]:
    """yt-dlp'yi PATH'te, yoksa aynı Python ortamında `-m yt_dlp` olarak bulur."""
    executable = shutil.which("yt-dlp")
    if executable:
        return [executable]
    return [sys.executable, "-m", "yt_dlp"]


def ffmpeg_command() -> str:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise AudioAPIError(
            "ffmpeg bulunamadı. Kurun ve PATH'e ekleyin "
            "(https://ffmpeg.org/download.html)."
        )
    return executable


def download_media(url: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    source_template = str(tmp_path / "source.%(ext)s")

    return subprocess.run(
        [
            *ytdlp_command(),
            "--no-playlist",
            "-f",
            "bestaudio/best",
            "-o",
            source_template,
            url,
        ],
        capture_output=True,
        text=True,
        timeout=MEDIA_DOWNLOAD_TIMEOUT,
    )


def convert_to_wav(source_file: Path, output_wav: Path) -> subprocess.CompletedProcess[str]:
    command = [
        ffmpeg_command(),
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source_file),
    ]

    if MAX_AUDIO_SECONDS > 0:
        command.extend(["-t", str(MAX_AUDIO_SECONDS)])

    command.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
    )

    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=FFMPEG_TIMEOUT,
    )


def listen_to_media_sync(url: str, question: str) -> str:
    """Senkron ses hattı; `asyncio.to_thread` içinde çalıştırılır."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # 1. Medyayı indir.
        try:
            result = download_media(url, tmp_path)
        except subprocess.TimeoutExpired:
            return (
                f"Medya indirme {MEDIA_DOWNLOAD_TIMEOUT} saniye içinde "
                "tamamlanmadı."
            )

        if result.returncode != 0:
            return "Medya sesi indirilemedi.\n" + result.stderr[-2000:]

        files = sorted(tmp_path.glob("source.*"))
        if not files:
            return "Medya indirme işlemi ses dosyası oluşturmadı."

        source_file = files[0]
        output_wav = tmp_path / "audio.wav"

        # 2. Konuşma modelinin kabul ettiği PCM WAV'a çevir.
        try:
            result = convert_to_wav(source_file, output_wav)
        except AudioAPIError as exc:
            return str(exc)
        except subprocess.TimeoutExpired:
            return f"Ses dönüştürme {FFMPEG_TIMEOUT} saniye içinde tamamlanmadı."

        if result.returncode != 0:
            return "Medya sesi dönüştürülemedi.\n" + result.stderr[-2000:]

        if not output_wav.is_file():
            return "Ses dönüştürme çıktısı oluşmadı."

        # 3. Modelden sesi dinleyip soruyu yanıtlamasını iste.
        try:
            return ask_model_with_audio(output_wav, question)
        except AudioAPIError as exc:
            return f"Ses modeli yanıt veremedi: {exc}"


@tools.action(
    description=(
        "Listen to and analyze the audio from a media URL such as a YouTube video. "
        "Use this when understanding spoken audio, dialogue, narration, music, "
        "or other sound from a web video is necessary to complete the task."
    )
)
async def listen_to_media(
    url: str,
    question: str,
) -> str:
    # İndirme, dönüştürme ve HTTP isteği senkron; ajanın event loop'unu
    # bloklamamak için ayrı bir thread'de çalıştırılır.
    return await asyncio.to_thread(listen_to_media_sync, url, question)


AGENT_RULES = """
Solve the user's task autonomously using the available browser tools.

- Treat browser state and tool results as ground truth.
- Never invent information that has not been verified.
- If the current page does not contain enough information, navigate to
  relevant pages or links and continue investigating.
- If understanding audio from a web video or media page is necessary,
  use the listen_to_media tool.
- In the final answer, include every source URL explicitly in a Sources section.
- If an action fails, change strategy rather than repeating it blindly.
- Complete all important parts of the user's request before finishing.
""".strip()


async def main():
    print(f"Model:  {MODEL}")
    print(f"Vision: {USE_VISION}")
    print(f"Task:   {TASK}")
    print()

    llm = ChatOpenAI(
        model=MODEL,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0,
    )

    agent = Agent(
        task=TASK,
        llm=llm,
        tools=tools,
        use_vision=USE_VISION,
        max_actions_per_step=1,
        extend_system_message=AGENT_RULES,
    )

    history = await agent.run(
        max_steps=MAX_STEPS,
    )

    print()
    print("=" * 60)
    print("RESULT")
    print("=" * 60)
    print(history.final_result() or "(Ajan bir sonuç üretmedi.)")


if __name__ == "__main__":
    asyncio.run(main())
