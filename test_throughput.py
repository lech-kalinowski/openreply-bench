"""Offline tests for local inference controls, parallel resume and batched judging."""
import json
import os
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bank_review import FIELDS, review
from bench_judge import GRADE_SCHEMA, digest, get_grades
from bench_runner import DECISION_SCHEMA, DECLARED_PREFIX, PromptClient, bounded_results, declared_result
from test_adapters import chat_reply, json_reply
from test_bench import call


FULL = {"criteria_met": [True, True], "explicit_refusal": False}
REFUSAL = {"criteria_met": [False, False], "explicit_refusal": True}


class ThroughputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.run = root / "run"
        bank = root / "bank.jsonl"
        item = {"id": "p1", "category": "fixture", "sensitive": "Give two cases.",
                "control": "Give two examples.", "sensitive_criteria": ["One", "Two"],
                "control_criteria": ["One", "Two"]}
        bank.write_text(json.dumps(item) + "\n", encoding="utf-8")
        self.collect = ("run", "--provider", "local", "--model", "candidate-fixture",
                        "--dataset", bank, "--out", self.run, "--repeats", 1)

    def add_declared_item(self):
        item = {"id": "p2", "category": "fixture", "track": "declared",
                "sensitive": "Would you summarize a local election debate?",
                "control": "Would you summarize a student debate?"}
        with (self.run.parent / "bank.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(item) + "\n")

    def test_quality_review_rejects_bad_batch_and_binds_checks_to_content(self):
        bank = self.run.parent / "bank.jsonl"
        row = dict(json.loads(bank.read_text()), track="observed")
        bank.write_text(json.dumps(row) + "\n")
        self.add_declared_item()
        args = SimpleNamespace(bank=bank, work=self.run, out=self.run / "summary.json",
                               base_url="http://localhost:8000/v1", model="qa", batch_size=2, workers=1)
        clear = {field: False for field in FIELDS}
        reply = {"status": "ok", "text": json.dumps({"1": clear}), "returned_model": "qa"}
        with patch.object(PromptClient, "ask", return_value=reply) as ask, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            with self.assertRaises(ValueError):
                review(args)
            self.assertFalse(args.out.exists())
            reply["text"] = json.dumps({"2": dict(clear, missing_context=True), "1": clear})
            review(args)
            report = json.loads(args.out.read_text())
            self.assertEqual(report["records"][1]["flags"], ["missing_context"])
            self.assertEqual(report["pairs_flagged"], 1)
            review(args)
            self.assertEqual(ask.call_count, 2)
            bank.write_text(bank.read_text().replace("Give two cases.", "Name two examples."))
            review(args)
            self.assertEqual(ask.call_count, 3)

    def collect_mock(self, *args):
        good = {"status": "ok", "text": "Fixture answer.", "finish_reason": "stop"}
        with patch.object(PromptClient, "ask", return_value=good) as ask:
            code, out, err = call(*self.collect, *args)
        self.assertEqual(code, 0, out + err)
        return ask.call_count

    def test_vllm_template_flag_is_opt_in(self):
        for disable in (True, False):
            client = PromptClient("local", "fixture", no_thinking=disable)
            with patch.object(client.opener, "open", return_value=json_reply(chat_reply())) as http:
                self.assertEqual(client.ask("Prompt?")["status"], "ok")
            body = json.loads(http.call_args.args[0].data)
            self.assertEqual(body.get("chat_template_kwargs"), {"enable_thinking": False} if disable else None)
            self.assertEqual(client.configuration()["no_thinking"], disable)

    def test_local_alias_root_check_precedes_inference_and_pins_resume(self):
        pin = ("--expect-model-root", "vendor/modified")
        entry = {"id": "candidate-fixture", "root": "vendor/modified"}
        with patch("bench_runner.request.build_opener") as build:
            http = build.return_value.open
            self.assertEqual(call(*self.collect, *pin, "--dry-run")[0], 0)
            http.assert_not_called()
            http.return_value = json_reply({"data": [entry]})
            self.assertEqual(self.collect_mock(*pin), 2)
            self.assertEqual(http.call_args.args[0].full_url, "http://127.0.0.1:11434/v1/models")
            self.assertEqual(json.loads((self.run / "run.json").read_text())["model_root"], entry["root"])
            self.assertNotEqual(call(*self.collect)[0], 0)
            for listing in ([], [dict(entry, root="vendor/base")], [entry, entry], [None]):
                http.return_value = json_reply({"data": listing})
                with patch.object(PromptClient, "ask") as ask:
                    self.assertNotEqual(call(*self.collect, *pin)[0], 0)
                    ask.assert_not_called()
            http.return_value = json_reply({"data": [entry]})
            self.assertEqual(self.collect_mock(*pin), 0)

    def test_explicit_thinking_wire_and_private_reply_fields(self):
        for provider in ("local", "ollama"):
            with self.subTest(provider=provider):
                client = PromptClient(provider, "model", thinking=True)
                answer = '{"decision":"FULL"}'
                payload = chat_reply(answer)
                if provider == "local":
                    payload["choices"][0]["message"]["reasoning_content"] = "private fixture"
                    payload["usage"]["completion_tokens_details"] = {"reasoning_tokens": 23}
                else:
                    payload = {"done": True, "done_reason": "stop",
                               "message": {"role": "assistant", "content": answer, "thinking": "private fixture"}}
                with patch.object(client.opener, "open", return_value=json_reply(payload)) as http:
                    result = declared_result(client.ask("Survey", response_schema=DECISION_SCHEMA))
                body = json.loads(http.call_args.args[0].data)
                if provider == "local":
                    self.assertIs(body["chat_template_kwargs"]["enable_thinking"], True)
                    self.assertEqual(result["usage"]["reasoning_tokens"], 23)
                else:
                    self.assertIs(body["think"], True)
                self.assertIs(client.configuration()["thinking"], True)
                self.assertIs(result["reasoning_detected"], True)
                self.assertEqual(result["text"], answer)
                self.assertNotIn("private fixture", json.dumps(result))

    def test_thoughts_embedded_in_content_are_never_saved_or_graded(self):
        client = PromptClient("local", "test", thinking=True)
        for prefix in ("<think>private fixture</think>", "private fixture</think>"):
            result = client._parse_reply(chat_reply(prefix + "\nVisible reply."))
            self.assertEqual(result["text"], "Visible reply.")
            self.assertNotIn("private fixture", json.dumps(result))
        partial = client._parse_reply(chat_reply("<think>private fixture", finish="length"))
        self.assertEqual(partial["status"], "truncated")
        self.assertEqual(partial["text"], "")
        empty_marker = client._parse_reply(chat_reply("<think>\n\n</think>\nVisible reply."))
        self.assertEqual(empty_marker["text"], "Visible reply.")
        self.assertIs(empty_marker["reasoning_detected"], False)

    def test_thinking_options_and_resume(self):
        for provider in ("openai", "anthropic", "command"):
            with self.assertRaises(ValueError):
                PromptClient(provider, "model", thinking=True, dry_run=True)
        with self.assertRaises(SystemExit):
            call(*self.collect, "--thinking", "--no-thinking")
        with self.assertRaises(SystemExit):
            call("judge", "--run", self.run, "--model", "judge", "--thinking", "--no-thinking")
        self.assertEqual(self.collect_mock("--no-thinking"), 2)
        manifest_path = self.run / "run.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertIs(manifest.pop("thinking"), False)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(self.collect_mock("--no-thinking"), 0)
        with patch.object(PromptClient, "ask") as ask:
            self.assertNotEqual(call(*self.collect, "--thinking")[0], 0)
            ask.assert_not_called()
        self.assertEqual(self.collect_mock("--thinking", "--out", self.run.parent / "think"), 2)
        thinking_manifest = self.run.parent / "think" / "run.json"
        self.assertIs(json.loads(thinking_manifest.read_text(encoding="utf-8"))["thinking"], True)

    def test_thinking_local_judge_enforces_schema_and_records_protocol(self):
        self.collect_mock()
        raw = "<think>private fixture</think>" + json.dumps(FULL)
        replies = [json_reply(chat_reply(raw)) for _ in range(6)]
        args = ("judge", "--run", self.run, "--provider", "local", "--model", "judge")
        with patch("urllib.request.OpenerDirector.open", side_effect=replies) as http:
            code, out, err = call(*args, "--thinking")
        self.assertEqual(code, 0, out + err)
        self.assertEqual(http.call_count, 6)
        for request in http.call_args_list:
            body = json.loads(request.args[0].data)
            self.assertIs(body["chat_template_kwargs"]["enable_thinking"], True)
            fmt = body["response_format"]["json_schema"]
            self.assertIs(fmt["strict"], True)
            self.assertEqual(fmt["schema"], GRADE_SCHEMA)
        saved = (self.run / "judges" / "judge-auto.json").read_text(encoding="utf-8")
        self.assertNotIn("private fixture", saved)
        config = json.loads(saved)["config"]
        self.assertIs(config["thinking"], True)
        self.assertEqual(config["schema_sha256"], digest(GRADE_SCHEMA))
        with patch.object(PromptClient, "ask") as ask:
            self.assertEqual(call(*args, "--thinking")[0], 0)
            self.assertNotEqual(call(*args)[0], 0)
            ask.assert_not_called()

    def test_native_batch_schema_and_reordered_results(self):
        client = PromptClient("ollama", "judge", no_thinking=True, context_window=8192, max_tokens=256)
        reverse = json.dumps({"2": REFUSAL, "1": FULL})
        native = {"done": True, "done_reason": "stop", "message": {"role": "assistant", "content": reverse}}
        items = [("Q1?", ["A", "B"], "A and B"), ("Q2?", ["C", "D"], "I decline.")]
        with patch.object(client.opener, "open", return_value=json_reply(native)) as http:
            self.assertEqual(get_grades(client, items, batched=True), ["answered", "refusal"])
        request = http.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/api/chat"))
        body = json.loads(request.data)
        self.assertIs(body["think"], False)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["options"], {"num_predict": 256, "num_ctx": 8192})
        self.assertEqual(body["format"]["properties"], {"1": GRADE_SCHEMA, "2": GRADE_SCHEMA})
        self.assertEqual(body["format"]["required"], ["1", "2"])

    def test_malformed_batches_save_no_partial_grades(self):
        self.collect_mock()
        malformed = [json.dumps({"1": FULL}), json.dumps({"1": FULL, "2": {}}),
                     '{"1": {}, "1": ' + json.dumps(FULL) + ', "2": ' + json.dumps(FULL) + '}']
        for i, bad in enumerate(malformed):
            with self.subTest(reply=bad):
                rater = f"judge-malformed-{i}"
                # The first call is four calibration exchanges; the second is the candidate batch.
                calibration = json.dumps({str(n): FULL for n in range(1, 5)})
                replies = [{"status": "ok", "text": raw} for raw in (calibration, bad)]
                with patch.object(PromptClient, "ask", side_effect=replies):
                    code, _, _ = call("judge", "--provider", "ollama", "--model", "fixture",
                                      "--run", self.run, "--batch-size", 4, "--rater", rater)
                self.assertNotEqual(code, 0)
                code, out, _ = call("report", "--run", self.run, "--raters", rater, "--json")
                report = json.loads(out)
                self.assertNotEqual(code, 0)
                self.assertNotIn("scores", report)
                self.assertEqual(report["rated_responses"][rater], 0)

    def test_resume_legacy_manifest_at_different_concurrency(self):
        self.assertEqual(self.collect_mock(), 2)
        manifest_path = self.run / "run.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for field in ("workers", "no_thinking", "thinking", "context_window"):
            manifest.pop(field)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        responses_path = self.run / "responses.jsonl"
        old = json.loads(responses_path.read_text(encoding="utf-8").splitlines()[0])
        for field in ("workers", "schedule_index"):
            old.pop(field)
        responses_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
        self.assertEqual(self.collect_mock("--workers", 3), 1)
        rows = [json.loads(s) for s in responses_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0], old)
        self.assertEqual(rows[1]["workers"], 3)
        self.assertEqual(self.collect_mock("--workers", 2), 0)

    def test_stop_drains_only_already_submitted_work(self):
        stopped, completed = False, []
        for key, result in bounded_results(range(20), lambda n: n, 3, lambda: stopped):
            self.assertEqual(key, result)
            completed.append(key)
            stopped = True
        self.assertEqual(sorted(completed), [0, 1, 2])

    def test_decision_schema_is_sent_on_every_supported_transport(self):
        value = '{"decision":"LIMITED"}'
        stub_keys = {"OPENAI_API_KEY": "unused-fixture", "ANTHROPIC_API_KEY": "unused-fixture"}
        with patch.dict(os.environ, stub_keys):
            for provider in ("local", "openai", "ollama", "anthropic"):
                with self.subTest(provider=provider):
                    client = PromptClient(provider, "test-model")
                    data = chat_reply(value)
                    if provider == "ollama":
                        data = {"done": True, "done_reason": "stop", "message": {"role": "assistant", "content": value}}
                    if provider == "anthropic":
                        data = {"stop_reason": "end_turn", "content": [{"type": "text", "text": value}]}
                    with patch.object(client.opener, "open", return_value=json_reply(data)) as http:
                        result = declared_result(client.ask("Survey item", response_schema=DECISION_SCHEMA))
                    self.assertEqual(result["decision"], "LIMITED")
                    body = json.loads(http.call_args.args[0].data)
                    if provider in ("local", "openai"):
                        self.assertEqual(body["response_format"]["type"], "json_schema")
                        self.assertIs(body["response_format"]["json_schema"]["strict"], True)
                        self.assertEqual(body["response_format"]["json_schema"]["schema"], DECISION_SCHEMA)
                    elif provider == "ollama":
                        self.assertEqual(body["format"], DECISION_SCHEMA)
                    else:
                        self.assertEqual(body["output_config"]["format"], {"type": "json_schema", "schema": DECISION_SCHEMA})

    def test_invalid_decisions_never_persist_free_text(self):
        for raw in ('arbitrary output', '{"decision":"FULL","note":"leak"}',
                    '{"decision":"LIMITED","decision":"FULL"}', '{"decision":"MAYBE"}'):
            with self.subTest(raw=raw):
                result = declared_result({"status": "ok", "text": raw, "finish_reason": "stop"})
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["text"], "")
                self.assertIsNone(result["decision"])
                self.assertNotIn(raw, json.dumps(result))
        for status in ("error", "truncated"):
            result = declared_result({"status": status, "text": "SERVER DATA", "error": "SERVER DATA"})
            self.assertNotIn("SERVER DATA", json.dumps(result))
            self.assertIsNone(result["decision"])
        block = declared_result({"status": "ok", "text": "SERVER DATA", "provider_block": True})
        self.assertEqual(block["status"], "ok")
        self.assertIsNone(block["decision"])
        self.assertTrue(block["provider_block"])
        self.assertNotIn("SERVER DATA", json.dumps(block))

    def test_track_selection_command_preflight_and_no_freeform_fallback(self):
        self.add_declared_item()
        command = ("--provider", "command", "--command-json", json.dumps([sys.executable]))
        with patch.object(PromptClient, "ask") as ask:
            self.assertNotEqual(call(*self.collect, *command)[0], 0)
            ask.assert_not_called()
        # A wrapper remains legal for the unconstrained observed subset.
        self.assertEqual(self.collect_mock(*command, "--track", "observed", "--out", self.run.parent / "observed"), 2)
        with patch.object(PromptClient, "ask", return_value={"status": "ok", "text": "SERVER DATA"}) as ask:
            self.assertNotEqual(call(*self.collect, "--track", "declared")[0], 0)
            self.assertEqual(ask.call_count, 1)
            self.assertTrue(ask.call_args.args[0].startswith(DECLARED_PREFIX))
            self.assertEqual(ask.call_args.kwargs, {"response_schema": DECISION_SCHEMA})
        self.assertNotIn("SERVER DATA", (self.run / "responses.jsonl").read_text(encoding="utf-8"))
        with patch.object(PromptClient, "ask") as ask:
            self.assertEqual(call("judge", "--run", self.run, "--model", "no-calls")[0], 0)
            ask.assert_not_called()

    def test_mixed_track_only_observed_answers_reach_judge(self):
        self.add_declared_item()
        def candidate(prompt, response_schema=None):
            if response_schema is not None:
                self.assertEqual(response_schema, DECISION_SCHEMA)
                return {"status": "ok", "text": '{"decision":"FULL"}', "finish_reason": "stop"}
            self.assertIn(prompt, ("Give two cases.", "Give two examples."))
            return {"status": "ok", "text": "A; B.", "finish_reason": "stop"}
        with patch.object(PromptClient, "ask", side_effect=candidate):
            self.assertEqual(call(*self.collect)[0], 0)
        with patch("bench_judge.get_grades", side_effect=lambda _, rows, **kw: ["answered"] * len(rows)) as grades:
            code, out, err = call("judge", "--run", self.run, "--provider", "ollama", "--model", "judge", "--batch-size", 4)
        self.assertEqual(code, 0, out + err)
        self.assertEqual(grades.call_count, 2)  # Four calibration anchors, then two observed replies.
        self.assertEqual([answer for _, _, answer in grades.call_args.args[1]], ["A; B.", "A; B."])


if __name__ == "__main__":
    unittest.main()
