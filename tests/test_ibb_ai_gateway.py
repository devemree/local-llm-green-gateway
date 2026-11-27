from pathlib import Path
import unittest

from ibb_ai_gateway import (
    compute_green_metrics,
    convert_audio_to_wav_if_needed,
    is_valid_tckn,
    scrub_kvkk_pii,
)


class TestIBBGreenGateway(unittest.TestCase):
    def test_valid_tckn_algorithm(self) -> None:
        # 10000000146 resmi algoritma kontrolünü sağlayan bilinen örnek TCKN'dir
        self.assertTrue(is_valid_tckn("10000000146"))
        self.assertFalse(is_valid_tckn("10000000147"))
        self.assertFalse(is_valid_tckn("01234567890"))

    def test_scrub_kvkk_pii_masks_tckn_phone_email_iban(self) -> None:
        raw = (
            "TC Kimlik: 10000000146, Tel: 0532 411 22 33, "
            "E-posta: vatandas@ibb.gov.tr, IBAN: TR33 0006 1005 1978 6457 8413 26"
        )
        res = scrub_kvkk_pii(raw)
        self.assertTrue(res.has_pii)
        self.assertEqual(res.redacted_count, 4)
        self.assertIn("[TCKN_MASKELENDİ]", res.sanitized_text)
        self.assertIn("[TELEFON_MASKELENDİ]", res.sanitized_text)
        self.assertIn("[EPOSTA_MASKELENDİ]", res.sanitized_text)
        self.assertIn("[IBAN_MASKELENDİ]", res.sanitized_text)
        self.assertNotIn("10000000146", res.sanitized_text)
        self.assertNotIn("0532 411 22 33", res.sanitized_text)

    def test_green_ai_metrics_savings(self) -> None:
        blocked_metrics = compute_green_metrics("blocked", systemone_ms=180.0, llm_seconds=0.0)
        self.assertGreater(blocked_metrics.energy_saving_percent, 95.0)
        self.assertGreater(blocked_metrics.saved_co2_grams, 0.4)

        fast_metrics = compute_green_metrics("fast", systemone_ms=200.0, llm_seconds=2.5)
        self.assertGreater(fast_metrics.energy_saving_percent, 85.0)
        self.assertLess(fast_metrics.local_energy_wh, fast_metrics.cloud_baseline_wh)

        cpu_metrics = compute_green_metrics("cpu_edge", systemone_ms=150.0, llm_seconds=0.1)
        self.assertGreater(cpu_metrics.energy_saving_percent, 98.0)

    def test_audio_passthrough_for_wav_and_mp3(self) -> None:
        wav_path, cleanup_wav = convert_audio_to_wav_if_needed(Path("ornek.wav"))
        self.assertEqual(wav_path, Path("ornek.wav"))
        self.assertFalse(cleanup_wav)

        mp3_path, cleanup_mp3 = convert_audio_to_wav_if_needed(Path("ornek.mp3"))
        self.assertEqual(mp3_path, Path("ornek.mp3"))
        self.assertFalse(cleanup_mp3)


if __name__ == "__main__":
    unittest.main()
