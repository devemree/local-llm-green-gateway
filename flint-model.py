import json
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8888/v1"),
    api_key=os.getenv("LLM_API_KEY", "sk-unsloth-cc1277a664d2bd1418092f8edb9740d7"),
)

stream = client.chat.completions.create(
    model="unsloth/flint-GGUF:UD-IQ3_XXS",
    messages=[{"role": "user", "content": "What is Unsloth? Web'de ara ve güncel bilgi ver."}],
    extra_body={
        "enable_tools": True,
        "enabled_tools": ["web_search"],
        "permission_mode": "off",
    },
    stream=True,
)

search_used = False

for chunk in stream:
    if not chunk.choices:
        continue

    choice = chunk.choices[0]
    delta = choice.delta

    # 1) Standart OpenAI araç çağrısı: model web_search fonksiyonunu çağırdığında gelir
    if delta.tool_calls:
        for tc in delta.tool_calls:
            if tc.function and tc.function.name:
                search_used = True
                print(f"\n[ARAÇ ÇAĞRISI] {tc.function.name}", flush=True)
            if tc.function and tc.function.arguments:
                print(f"[ARAMA PARAMETRELERİ] {tc.function.arguments}", end="", flush=True)

    # 2) Sunucu özel alanlar gönderiyorsa (ör. tool_result, tool_event) onları da göster
    extra = getattr(delta, "model_extra", None) or {}
    for key in ("tool_event", "tool_result", "tool_calls_info"):
        if key in extra:
            search_used = True
            print(f"\n[{key}] {json.dumps(extra[key], ensure_ascii=False)}", flush=True)

    # 3) Normal metin yanıtı
    if delta.content:
        print(delta.content, end="", flush=True)

    if choice.finish_reason == "tool_calls":
        print("\n[Model araç çağrısı yaptı, sonuçlar bekleniyor...]", flush=True)

print()
if not search_used:
    print("\n[UYARI] Web araması algılanmadı. Sunucu aramayı kendi içinde yapıp "
          "bu akışta göstermiyor olabilir. Unsloth sunucusunun konsol/log çıktısına bakın.")