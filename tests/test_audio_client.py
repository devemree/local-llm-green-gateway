import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import audio_client
from audio_client import (
    AudioAPIError,
    ask_audio,
    build_payload,
    detect_audio_format,
    extract_message_text,
    require_env,
)


class AudioFormatTests(unittest.TestCase):
    def test_detects_supported_formats(self):
        for suffix in (".wav", ".MP3", ".m4a", ".ogg", ".flac"):
            with self.subTest(suffix=suffix):
                self.assertEqual(
                    detect_audio_format(Path(f"sample{suffix}")),
                    suffix.lstrip(".").lower(),
                )

    def test_rejects_unknown_format(self):
        with self.assertRaises(AudioAPIError):
            detect_audio_format(Path("sample.txt"))


class PayloadTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.audio = Path(self._tmp.name) / "sample.wav"
        self.audio.write_bytes(b"RIFF0000WAVE")

    def test_audio_payload_contains_base64_and_prompt(self):
        payload = build_payload("model-x", self.audio, "Sesi yaz.")

        self.assertEqual(payload["model"], "model-x")
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(
            payload["chat_template_kwargs"],
            {"enable_thinking": False},
        )

        content = payload["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "input_audio")
        self.assertEqual(content[0]["input_audio"]["format"], "wav")
        self.assertEqual(content[0]["input_audio"]["data"], "UklGRjAwMDBXQVZF")
        self.assertEqual(content[1], {"type": "text", "text": "Sesi yaz."})

    def test_text_only_payload(self):
        payload = build_payload("model-x", prompt="Merhaba")

        self.assertEqual(payload["messages"], [{"role": "user", "content": "Merhaba"}])
        self.assertNotIn("max_tokens", payload)

    def test_optional_fields(self):
        payload = build_payload(
            "model-x",
            prompt="Merhaba",
            temperature=0.5,
            max_tokens=10,
            enable_thinking=None,
        )

        self.assertEqual(payload["temperature"], 0.5)
        self.assertEqual(payload["max_tokens"], 10)
        self.assertNotIn("chat_template_kwargs", payload)

    def test_missing_audio_file(self):
        with self.assertRaises(AudioAPIError):
            build_payload("model-x", Path(self._tmp.name) / "yok.wav", "?")


class ExtractTextTests(unittest.TestCase):
    def test_string_content(self):
        result = {"choices": [{"message": {"content": " merhaba "}}]}
        self.assertEqual(extract_message_text(result), " merhaba ")

    def test_list_content(self):
        result = {
            "choices": [
                {"message": {"content": [{"text": "a"}, {"text": "b"}]}}
            ]
        }
        self.assertEqual(extract_message_text(result), "ab")

    def test_empty_content_raises(self):
        for result in (
            {"choices": [{"message": {"content": ""}}]},
            {"choices": []},
            {},
        ):
            with self.subTest(result=result):
                with self.assertRaises(AudioAPIError):
                    extract_message_text(result)


class FakeServerTests(unittest.TestCase):
    """Gerçek HTTP üzerinden istek gövdesi ve başlıkları doğrular."""

    @classmethod
    def setUpClass(cls):
        cls.received = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                cls.received["path"] = self.path
                cls.received["auth"] = self.headers.get("Authorization")
                cls.received["body"] = json.loads(self.rfile.read(length))
                body = json.dumps(
                    {"choices": [{"message": {"content": "tamam"}}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_ask_audio_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "sample.wav"
            audio.write_bytes(b"RIFF0000WAVE")

            answer = ask_audio(
                self.base_url,
                "model-x",
                audio,
                "Sesi yaz.",
                api_key="secret",
                timeout=10,
            )

        self.assertEqual(answer, "tamam")
        self.assertEqual(type(self).received["path"], "/v1/chat/completions")
        self.assertEqual(type(self).received["auth"], "Bearer secret")
        self.assertEqual(type(self).received["body"]["model"], "model-x")


class RequireEnvTests(unittest.TestCase):
    def test_missing_variable_exits(self):
        import os

        name = "AUDIO_CLIENT_TEST_MISSING"
        old = os.environ.pop(name, None)
        try:
            with self.assertRaises(SystemExit):
                require_env(name)
        finally:
            if old is not None:
                os.environ[name] = old

    def test_present_variable_is_trimmed(self):
        import os

        name = "AUDIO_CLIENT_TEST_PRESENT"
        os.environ[name] = "  deger  "
        try:
            self.assertEqual(require_env(name), "deger")
        finally:
            del os.environ[name]


if __name__ == "__main__":
    unittest.main()
