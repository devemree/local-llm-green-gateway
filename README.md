# Llama Cpp — Yerel Model Denemeleri

Yerel **llama.cpp** ve **Unsloth / OpenAI uyumlu** sunucularda çalışan modelleri
denemek için küçük bir araç seti. En önemli parça, bir web sayfasındaki sesi
dinleyip web'de araştırma yapan **browser-use** ajanıdır.

## Gereksinimler

| Araç | Ne için | Not |
|---|---|---|
| Python 3.13 + [uv](https://docs.astral.sh/uv/) | Bağımlılıklar | `.python-version` 3.13 |
| `ffmpeg` | Sesi 16 kHz mono PCM WAV'a çevirmek | `ffmpeg -version` ile kontrol edin |
| `yt-dlp` | YouTube vb. medya indirmek | `.venv` içinde gelir |
| llama.cpp (`llama-server`) | Gemma ses modeli + embedding | PATH'te veya `LLAMA_EXE` |
| Unsloth / LM Studio (isteğe bağlı) | 8888'deki diğer modeller | Kapalıyken ilgili testler atlanır |

## Kurulum

```powershell
uv sync
Copy-Item .env.example .env
# .env içindeki adresleri, model adlarını ve yolları düzenleyin
```

`.env` git tarafından izlenmez. Anahtarları asla `.py` dosyalarına yazmayın.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `main.py` | browser-use ajanı; `listen_to_media` aracı ile video sesini dinler |
| `audio_client.py` | Tüm ses istekleri için ortak yardımcılar (payload, base64, HTTP, hata) |
| `audio_url_test.py` | Bir medya URL'sini indirip modele soran ayrıntılı test |
| `pyaudio_test.py` | Yerel bir WAV dosyasını modele gönderen mini CLI |
| `embedding_test.py` | llama.cpp embedding sunucusunu başlatır ve benzerlik ölçer |
| `lfm25_audio_test.py` | LFM2.5-Audio modelini 8888'deki sunucuda test eder |
| `underdog_saluki_test.py` | Saluki 27B modelini 8888'deki sunucuda test eder |
| `unlosh api.py` | Unsloth sunucusunda streaming, TTFT ve token/sn ölçümü |
| `pyspark-model.py` | Spark-X2.6 GGUF modelini yerel `llama-server` ile başlatıp Türkçe sohbet sunar |
| `flint-model.py` | Unsloth sunucusunda `flint` modelini `web_search` aracı açık şekilde stream eder |
| `qwen-asr.py` | `qwen3-asr-1.7b` ile ses dosyasını (`/v1/audio/transcriptions`) metne döker |
| `systemone_test.py` | `/v1/systemone` karar modelini ve sunucudaki tüm modelleri kontrol eder |
| `smart_router.py` | SystemOne (`laya-multilingual`) ile Akıllı Model Yönlendirici ve Güvenlik Kalkanı |
| `ibb_ai_gateway.py` | "Şehrin Geleceğini Kodla" Hackathon Prototipi: KVKK Maskeleme + Yeşil AI Gateway + AIOps 153 + Canlı Web Paneli |
| `tests/` | Ağ gerektirmeyen birim testleri |

## Kullanım

```powershell
# Ajan (görev .env içindeki TASK ile verilir)
uv run python main.py

# URL'den ses testi
uv run python audio_url_test.py

# Yerel WAV dosyası (varsayılan: english_test.wav)
uv run python pyaudio_test.py english_test.wav

# LFM2.5-Audio (metin sağlık testi / ses testi)
uv run python lfm25_audio_test.py
uv run python lfm25_audio_test.py --audio english_test.wav

# Saluki 27B
uv run python underdog_saluki_test.py --prompt "Merhaba, kendini tanıt."

# Unsloth streaming ölçümü
uv run python "unlosh api.py"

# Spark-X2.6 (etkileşimli sohbet / tek seferlik soru)
uv run python pyspark-model.py
uv run python pyspark-model.py "Python generator'ları kısaca açıkla."

# Flint web arama aracı testi
uv run python flint-model.py

# Qwen3-ASR ses transkripsiyonu
uv run python qwen-asr.py

# SystemOne (/v1/systemone) karar modeli kontrolü
uv run python systemone_test.py

# Akıllı Model Yönlendirici, Güvenlik Kalkanı ve Otomatik Model Yükseltme (Self-Healing)
uv run python smart_router.py
uv run python smart_router.py --demo-escalation
uv run python smart_router.py "Python'da hızlı sıralama (quicksort) fonksiyonu yaz." --execute
uv run python smart_router.py "Karmaşık bir LRU Cache yaz" --force-profile fast --execute

# Embedding
uv run python embedding_test.py

# İBB "Şehrin Geleceğini Kodla" — Yeşil & Güvenli AI Gateway + AIOps 153
uv run python ibb_ai_gateway.py --execute
uv run python ibb_ai_gateway.py --execute --cpu-mode    # Harici GPU'suz kurumsal ofis PC'leri (Zero-GPU Edge Mode)
uv run python ibb_ai_gateway.py --audio evrimagaci.mp3 --execute   # Yerel Türkçe Ses (qwen3-asr-1.7b) + Triyaj
uv run python ibb_ai_gateway.py --serve                # Canlı web kontrol paneli (http://127.0.0.1:8090)

# Testler
uv run python -m unittest discover -s tests -v
```

## Ses hattı nasıl çalışır?

1. `yt-dlp` sesi indirir (`--no-playlist`, en iyi ses).
2. `ffmpeg` sesi **16 kHz, mono, 16-bit PCM WAV**'a çevirir.
3. WAV base64'lenir ve OpenAI uyumlu `/chat/completions` ucuna
   `input_audio` parçası olarak gönderilir.
4. Modelin metin yanıtı ajana döner.

Süre sınırı `MAX_AUDIO_SECONDS` ile ayarlanır (varsayılan 120 sn; `0` = tam ses).
120 sn 16 kHz mono PCM ≈ 3,8 MB, base64 ile ≈ 5 MB istek demektir. Çok uzun
videolarda bu sınırı yükseltmek sunucu tarafında bellek/bağlam sorununa yol
açabilir.

## Yapılandırma

Tüm değişkenler `.env.example` içinde açıklanmıştır. Öne çıkanlar:

- `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` — ana ses/ajan modeli (9931)
- `MAX_AUDIO_SECONDS`, `AUDIO_REQUEST_TIMEOUT` — ses hattı
- `UNSLOTH_BASE_URL`, `UNSLOTH_API_KEY`, `UNSLOTH_MODEL` — 8888 sunucusu
- `LFM25_MODEL`, `SALUKI_MODEL` — test edilen model kimlikleri
- `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, `EMBEDDING_MODEL_PATH`, `LLAMA_EXE`
- `SPARK_MODEL_PATH`, `SPARK_SERVER_HOST`, `SPARK_SERVER_PORT` — `pyspark-model.py` ayarları
- `MAX_STEPS`, `USE_VISION`, `TASK` — ajan davranışı

`LLM_BASE_URL_OVERRIDE`, `LLM_MODEL_OVERRIDE`, `TASK_OVERRIDE` ve `MAX_STEPS`
geçici denemeler için `.env`'i değiştirmeden kullanılabilir.

## Sorun giderme

| Belirti | Çözüm |
|---|---|
| `Eksik ortam değişkeni: ...` | `.env` dosyasını `.env.example` ile karşılaştırın |
| `Sunucuya bağlanılamadı` | İlgili portta sunucu var mı? (`9931`, `9932`, `8888`) |
| `ffmpeg bulunamadı` | ffmpeg'i kurup PATH'e ekleyin |
| `llama-server bulunamadı` | `LLAMA_EXE` değişkenini ayarlayın |
| `Embedding GGUF bulunamadı` | `EMBEDDING_MODEL_PATH` gerçek `.gguf` dosyasını göstermeli |
| `Model ID ... eşleşmiyor` | Sunucudaki model kimliğini `*_MODEL` değişkenine yazın |
| 8888 kapalı | `lfm25_audio_test.py`, `underdog_saluki_test.py`, `unlosh api.py` çalışmaz; diğerleri etkilenmez |

## Notlar

- `main.py` içindeki `listen_to_media` indirme/dönüştürme/HTTP işlerini
  `asyncio.to_thread` ile ayrı thread'de yapar; ajanın event loop'u bloklanmaz.
- `unlosh api.py` dosya adı tarihsel nedenlerle böyledir; içerik Unsloth
  sunucusuna bağlanır.
- Ses dosyaları (`.wav`, `.mp3`) ve `.env` git'e eklenmez.
