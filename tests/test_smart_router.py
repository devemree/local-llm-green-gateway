import unittest

from smart_router import (
    AttemptRecord,
    OutputAudit,
    RouteSelection,
    TriageDecision,
    build_healing_messages,
    clean_model_output,
    escalate_route,
    select_route,
)


class TriageAndRoutingTests(unittest.TestCase):
    def test_blocks_security_violation_category(self):
        decision = TriageDecision(
            injection_prob=0.95,
            harmful_prob=0.90,
            needs_web_search_prob=0.10,
            complexity_score=1.50,
            task_category="guvenlik_ihlali",
            category_confidence=0.96,
            latency_ms=40.0,
            raw_answers={},
        )
        self.assertTrue(decision.is_blocked)
        self.assertIn("Güvenlik İhlali", decision.block_reason or "")

    def test_routes_simple_chat_to_fast_profile(self):
        decision = TriageDecision(
            injection_prob=0.02,
            harmful_prob=0.01,
            needs_web_search_prob=0.10,
            complexity_score=0.05,
            task_category="sohbet",
            category_confidence=0.95,
            latency_ms=35.0,
            raw_answers={},
        )
        self.assertFalse(decision.is_blocked)
        route = select_route(decision, {"LiquidAI/LFM3-1.7B-GGUF"})
        self.assertEqual(route.profile, "fast")
        self.assertEqual(route.model_id, "LiquidAI/LFM3-1.7B-GGUF")
        self.assertFalse(route.enable_web_search)

    def test_routes_coding_and_web_search(self):
        coding_decision = TriageDecision(
            injection_prob=0.05,
            harmful_prob=0.01,
            needs_web_search_prob=0.02,
            complexity_score=1.40,
            task_category="kodlama",
            category_confidence=0.98,
            latency_ms=40.0,
            raw_answers={},
        )
        route = select_route(coding_decision, {"unsloth/Qwen3.5-4B-MTP-GGUF"})
        self.assertEqual(route.profile, "coding")
        self.assertEqual(route.model_id, "unsloth/Qwen3.5-4B-MTP-GGUF")

        web_decision = TriageDecision(
            injection_prob=0.10,
            harmful_prob=0.10,
            needs_web_search_prob=0.90,
            complexity_score=1.30,
            task_category="kodlama",
            category_confidence=0.10,
            latency_ms=40.0,
            raw_answers={},
        )
        web_route = select_route(web_decision, {"unsloth/flint-GGUF"})
        self.assertEqual(web_route.profile, "web_search")
        self.assertTrue(web_route.enable_web_search)


class AutoEscalationTests(unittest.TestCase):
    def test_climbs_ladder_from_fast_to_coding_to_reasoning(self):
        available = {
            "LiquidAI/LFM3-1.7B-GGUF",
            "unsloth/Qwen3.5-4B-MTP-GGUF",
            "unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",
            "unsloth/flint-GGUF",
        }
        fast_route = RouteSelection(
            profile="fast",
            model_id="LiquidAI/LFM3-1.7B-GGUF",
            enable_web_search=False,
            reason="initial",
        )
        low_quality_audit = OutputAudit(
            answers_goal_prob=0.80,
            quality_score=0.90,
            diagnosis="yetersiz_derinlik_veya_mantik",
            diagnosis_confidence=0.75,
            latency_ms=30.0,
        )
        self.assertFalse(low_quality_audit.passed)

        step2 = escalate_route(
            fast_route,
            low_quality_audit,
            available,
            tried_models={fast_route.model_id},
        )
        self.assertIsNotNone(step2)
        assert step2 is not None
        self.assertEqual(step2.profile, "coding")
        self.assertEqual(step2.model_id, "unsloth/Qwen3.5-4B-MTP-GGUF")

        step3 = escalate_route(
            step2,
            low_quality_audit,
            available,
            tried_models={fast_route.model_id, step2.model_id},
        )
        self.assertIsNotNone(step3)
        assert step3 is not None
        self.assertEqual(step3.profile, "reasoning")
        self.assertEqual(step3.model_id, "unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF")

    def test_jumps_directly_to_web_search_on_missing_current_info(self):
        available = {
            "LiquidAI/LFM3-1.7B-GGUF",
            "unsloth/Qwen3.5-4B-MTP-GGUF",
            "unsloth/flint-GGUF",
        }
        fast_route = RouteSelection(
            profile="fast",
            model_id="LiquidAI/LFM3-1.7B-GGUF",
            enable_web_search=False,
            reason="initial",
        )
        missing_info_audit = OutputAudit(
            answers_goal_prob=0.50,
            quality_score=0.40,
            diagnosis="eksik_bilgi_veya_guncellik",
            diagnosis_confidence=0.85,
            latency_ms=35.0,
        )
        next_route = escalate_route(
            fast_route,
            missing_info_audit,
            available,
            tried_models={fast_route.model_id},
        )
        self.assertIsNotNone(next_route)
        assert next_route is not None
        self.assertEqual(next_route.profile, "web_search")
        self.assertEqual(next_route.model_id, "unsloth/flint-GGUF")
        self.assertTrue(next_route.enable_web_search)

    def test_healing_messages_include_critique_and_clean_think_tags(self):
        raw = "<think>internal thoughts</think>Kısa taslak yanıt."
        self.assertEqual(clean_model_output(raw), "Kısa taslak yanıt.")

        audit = OutputAudit(
            answers_goal_prob=0.50,
            quality_score=0.75,
            diagnosis="yetersiz_derinlik_veya_mantik",
            diagnosis_confidence=0.80,
            latency_ms=25.0,
        )
        attempt = AttemptRecord(
            attempt_number=1,
            route=RouteSelection("fast", "LiquidAI/LFM3-1.7B-GGUF", False, "init"),
            response_text=raw,
            generation_seconds=0.5,
            audit=audit,
        )
        messages = build_healing_messages("Detaylı algoritma yaz", attempt)
        self.assertEqual(len(messages), 2)
        self.assertIn("0.75 / 2.00", messages[0]["content"])
        self.assertIn("Kısa taslak yanıt.", messages[1]["content"])
        self.assertNotIn("<think>", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
