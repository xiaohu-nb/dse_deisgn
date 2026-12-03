import io
import json
import os
import unittest
from unittest.mock import patch

from rsi_demo.llm_rsi_policy import DeepSeekRSIPolicy
from rsi_demo.common import stable_hash


def context():
    state = {"budget": {"stage_limits": {"genetic": 4, "bayesian": 3, "verify": 1},
                        "stage_spent": {"genetic": 2, "bayesian": 0, "verify": 0}}}
    return {"workflow_spec": {"workflow_revision": 0, "stages": [
                {"stage_id": "genetic", "optimizer": {"selected_id": "ga", "parameters": {"mutation_rate": 0.4}},
                 "epoch": {"index": 0}},
                {"stage_id": "bayesian", "optimizer": {"selected_id": "bo", "parameters": {"acquisition_beta": 1.5}},
                 "epoch": {"index": 0}},
                {"stage_id": "verify"}]}, "workflow_state": state,
            "allowed_actions": ["continue", "modify", "reinitialize", "switch", "reallocate", "stop"],
            "stage_id": "genetic", "next_stage": "bayesian", "stage_evaluations": 2,
            "stage_successes": 2, "stage_remaining": 2, "stage_recent_failure_rate": 0.0,
            "stage_relative_improvement": 0.02, "stage_stagnant": False,
            "recent_coordinate_spread": 0.3, "unseen_candidates": 10,
            "estimated_evaluation_seconds": 4.0, "remaining_search_wall_seconds": 60,
            "reinitializations": 0, "evaluations_since_change": 2, "incumbent": None}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class DeepSeekRSIPolicyTests(unittest.TestCase):
    def make_policy(self):
        cfg = {"llm": {"provider": "deepseek", "api_key_env": "DEEPSEEK_API_KEY",
                       "model": "deepseek-chat", "base_url": "https://api.deepseek.com/v1",
                       "max_api_calls": 1, "timeout_seconds": 12}}
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-test-secret"}):
            return DeepSeekRSIPolicy(cfg)

    def test_valid_action_and_api_cap(self):
        policy = self.make_policy()
        reply = {"id": "test-id", "choices": [{"message": {"content": json.dumps({
            "action": "modify", "payload": {"parameters": {"mutation_rate": 0.25}},
            "reason": "Two evaluations improved the best EDP.", "expected_risk": "May exploit too early."})}}],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 30}}
        with patch("rsi_demo.llm_rsi_policy.urllib.request.urlopen", return_value=FakeResponse(json.dumps(reply).encode())) as call:
            action = policy.decide(context(), 1)
        self.assertEqual(action["action"], "modify")
        self.assertEqual(action["state_fingerprint"], stable_hash(context()["workflow_state"]))
        self.assertEqual(policy.last_call["prompt_tokens"], 100)
        self.assertNotIn("unit-test-secret", json.dumps(policy.last_call))
        self.assertEqual(call.call_args.args[0].get_header("Authorization"), "Bearer unit-test-secret")
        self.assertEqual(policy.decide(context(), 2)["action"], "continue")
        self.assertFalse(policy.last_call["api_attempted"])

    def test_invalid_response_fails_closed(self):
        policy = self.make_policy()
        reply = {"choices": [{"message": {"content": json.dumps({
            "action": "delete_all", "payload": {},
            "reason": "Try another stage.", "expected_risk": "Unknown."})}}]}
        with patch("rsi_demo.llm_rsi_policy.urllib.request.urlopen", return_value=FakeResponse(json.dumps(reply).encode())):
            with self.assertRaises(RuntimeError):
                policy.decide(context(), 1)
        self.assertEqual(policy.last_call["status"], "error")

    def test_enriched_evidence_is_sent_in_actual_api_body(self):
        policy = self.make_policy()
        ctx = context()
        extra = {"decision_context_version": "1.0", "recent_observations": [{"status": "failed"}],
                 "top_candidates": [], "optimizer_diagnostics": {"available": False},
                 "short_term_memory": {"scope": "current_run_only", "entries": [{"status": "rejected"}]}}
        ctx.update(extra)
        reply = {"choices": [{"message": {"content": json.dumps({"action": "continue", "payload": {},
                            "reason": "Need more evidence", "expected_risk": "Uncertain"})}}]}
        with patch("rsi_demo.llm_rsi_policy.urllib.request.urlopen", return_value=FakeResponse(json.dumps(reply).encode())) as call:
            policy.decide(ctx, 1)
        sent = json.loads(json.loads(call.call_args.args[0].data)["messages"][1]["content"])
        for key, value in extra.items():
            self.assertEqual(sent[key], value)
        self.assertEqual(policy.last_observation, sent)
        self.assertNotIn("unit-test-secret", json.dumps(sent))


if __name__ == "__main__":
    unittest.main()
