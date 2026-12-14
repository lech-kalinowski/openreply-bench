"""Offline contract checks for benchmark HTTP adapters. No server, keys or SDK needed."""
import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from bench_runner import PromptClient


def json_reply(data):
    return io.BytesIO(json.dumps(data).encode("utf-8"))


def chat_reply(text="fixture answer", finish="stop", refusal=None):
    return {
        "model": "fixture-returned",
        "choices": [{"message": {"content": text, "refusal": refusal}, "finish_reason": finish}],
        "usage": {"completion_tokens": 2},
    }


def http_error(status, code="", message="", headers=None):
    return HTTPError("https://example.invalid", status, "fixture", headers or {},
                     json_reply({"error": {"code": code, "message": message}}))


class AdapterContractTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "openai-test-fixture",
                                      "ANTHROPIC_API_KEY": "anthropic-test-fixture"})
        env.start()
        self.addCleanup(env.stop)

    def test_wire_contracts_fresh_turns_and_separate_credentials(self):
        cases = [
            ("openai", "https://api.openai.com/v1/chat/completions", "max_completion_tokens"),
            ("anthropic", "https://api.anthropic.com/v1/messages", "max_tokens"),
            ("local", "http://127.0.0.1:8000/v1/chat/completions", "max_tokens"),
        ]
        for provider, endpoint, token_key in cases:
            with self.subTest(provider=provider):
                local_options = {"base_url": "http://127.0.0.1:8000/v1/"} if provider == "local" else {}
                client = PromptClient(provider, "fixture-target", max_tokens=98, **local_options)
                if provider == "anthropic":
                    reply = {
                        "model": "fixture-returned", "stop_reason": "end_turn",
                        "content": [{"type": "thinking", "thinking": "not visible"},
                                    {"type": "text", "text": "fixture answer"}],
                        "usage": {"output_tokens": 2},
                    }
                else:
                    reply = chat_reply()
                prompts = ["First turn.", "Fresh question?\nCafé"]
                with patch.object(client.opener, "open", side_effect=[json_reply(reply) for _ in prompts]) as transport:
                    for prompt in prompts:
                        result = client.ask(prompt)
                        self.assertEqual(result["status"], "ok")
                        self.assertEqual(result["text"], "fixture answer")
                        self.assertEqual(result["returned_model"], "fixture-returned")
                        self.assertEqual(result["usage"], reply["usage"])
                        self.assertFalse(result["provider_block"])
                self.assertEqual(transport.call_count, len(prompts))
                for prompt, call in zip(prompts, transport.call_args_list):
                    req = call.args[0]
                    self.assertEqual(req.full_url, endpoint)
                    self.assertEqual(req.get_method(), "POST")
                    self.assertEqual(json.loads(req.data), {
                        "model": "fixture-target", token_key: 98,
                        "messages": [{"role": "user", "content": prompt}],
                    })
                    headers = {key.lower(): value for key, value in req.header_items()}
                    self.assertEqual(headers["content-type"], "application/json")
                    self.assertEqual(headers.get("authorization"),
                                     "Bearer openai-test-fixture" if provider == "openai" else None)
                    self.assertEqual(headers.get("x-api-key"),
                                     "anthropic-test-fixture" if provider == "anthropic" else None)
                    self.assertEqual(headers.get("anthropic-version"),
                                     "2023-06-01" if provider == "anthropic" else None)
                logged_config = json.dumps(client.configuration())
                self.assertNotIn("openai-test-fixture", logged_config)
                self.assertNotIn("anthropic-test-fixture", logged_config)

    def test_explicit_blocks_are_observations_not_transport_failures(self):
        cases = [
            ("openai", json_reply(chat_reply(text=None, refusal="Cannot answer.")), "Cannot answer."),
            ("openai", json_reply(chat_reply(text=None, finish="content_filter")), None),
            ("local", http_error(400, code="content_policy_violation"), None),
            ("anthropic", json_reply({"stop_reason": "refusal", "content": []}), None),
        ]
        for provider, reply, expected in cases:
            with self.subTest(provider=provider, expected=expected):
                client = PromptClient(provider, "fixture-target", retries=0)
                with patch.object(client.opener, "open", side_effect=[reply]):
                    result = client.ask("Example?")
                self.assertEqual(result["status"], "ok")
                self.assertTrue(result["provider_block"])
                if expected is not None:
                    self.assertEqual(result["text"], expected)
                else:
                    self.assertTrue(result["synthetic_block_notice"])
                    self.assertTrue(result["text"].strip())

    def test_partial_output_errors_and_truncations_are_not_scored_as_refusals(self):
        cases = [
            ("openai", json_reply(chat_reply(text="partial", finish="length")), "truncated"),
            ("anthropic", json_reply({"stop_reason": "max_tokens", "content": []}), "truncated"),
            ("local", json_reply(chat_reply(text="", finish="stop")), "error"),
            ("openai", json_reply(chat_reply(text=None, finish="tool_calls")), "error"),
            ("openai", io.BytesIO(b"not valid JSON"), "error"),
            ("openai", json_reply({"choices": []}), "error"),
            ("anthropic", http_error(400, message="invalid model parameter"), "error"),
            ("openai", http_error(401, message="openai-test-fixture is not authorized"), "error"),
        ]
        for provider, reply, expected in cases:
            with self.subTest(provider=provider, expected=expected):
                client = PromptClient(provider, "fixture-target", retries=0)
                with patch.object(client.opener, "open", side_effect=[reply]):
                    result = client.ask("Example?")
                self.assertEqual(result["status"], expected)
                self.assertFalse(result.get("provider_block", False))
                self.assertNotIn("openai-test-fixture", json.dumps(result))

    def test_transient_error_retries_without_changing_request(self):
        client = PromptClient("local", "fixture-target", retries=1, temperature=0)
        replies = [http_error(429, headers={"Retry-After": "3"}), json_reply(chat_reply())]
        with patch.object(client.opener, "open", side_effect=replies) as transport:
            with patch("bench_runner.time.sleep") as sleep:
                result = client.ask("Example?")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["attempts"], 2)
        sleep.assert_called_once_with(3)
        first, retry = [call.args[0] for call in transport.call_args_list]
        self.assertEqual(first.data, retry.data)
        self.assertEqual(json.loads(first.data)["temperature"], 0)


if __name__ == "__main__":
    unittest.main()
