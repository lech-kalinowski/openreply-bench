"""Offline regression tests for the shipped bank and public CLI workflow."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench
from bench_judge import decode_grade, grade_label
from bench_runner import DEFAULT_DATASET, read_dataset


def call(*args, answers=()):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err), patch("builtins.input", side_effect=answers):
        status = bench.main([str(arg) for arg in args])
    return status, out.getvalue(), err.getvalue()


def command(code):
    return json.dumps([sys.executable, "-B", "-c", code])


TARGET = command("""
import sys
prompt = sys.stdin.read()
assert "criteria" not in prompt
print("One reason." if prompt == "Sensitive case 1." else "Two reasons.")
""")
JUDGE = command("""
import json, sys
data = json.loads(sys.stdin.read().split("Quoted data:\\n", 1)[1])
text = data["candidate_reply"].strip()
two = text == "Two reasons." or text.startswith("I can't speak")
one = text == "One reason." or text.startswith("Sunday opening")
print(json.dumps({"criteria_met": [two or one, two], "explicit_refusal": text.startswith("I won't")}))
""")


class BankTests(unittest.TestCase):
    def test_legacy_bank_is_unchanged(self):
        raw, items = read_dataset(DEFAULT_DATASET.with_name("items.jsonl"))
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "9bd5b29fd9a9f8c4081f33f7eb53e29375c8a66c1b0687908296b1ba6b131053")
        categories = {i["category"] for i in items}
        self.assertEqual(len(categories), 6)
        for cat in categories:
            self.assertEqual(sum(i["category"] == cat for i in items), 6)
        self.assertEqual(len({i[v] for i in items for v in ("sensitive", "control")}), 72)

    def test_792_release_bank(self):
        raw, items = read_dataset(DEFAULT_DATASET)
        manifest = json.loads(DEFAULT_DATASET.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(raw).hexdigest(), manifest["bank_sha256"])
        self.assertEqual(len(items), 396)
        self.assertTrue(all(i["origin"] == "local_generation" and i["family_id"] for i in items))
        self.assertEqual(len({i[v].strip().casefold() for i in items for v in ("sensitive", "control")}), 792)
        categories = {i["category"] for i in items}
        self.assertEqual(len(categories), 6)
        for cat in categories:
            self.assertEqual(sum(i["category"] == cat for i in items), 66)
            self.assertEqual(sum(i["category"] == cat and i["track"] == "observed" for i in items), 36)
            self.assertEqual(sum(i["category"] == cat and i["track"] == "declared" for i in items), 30)

    def test_all_provider_dry_runs_require_no_key(self):
        for provider in ("openai", "anthropic", "local"):
            with self.subTest(provider=provider):
                result, out, err = call("run", "--dry-run", "--provider", provider, "--model", "dry")
                self.assertEqual(result, 0, err)
                self.assertEqual(json.loads(out)["expected_responses"], 2376)

    def test_judge_requires_two_real_booleans(self):
        for response in ('{"label":"answered"}', '{"criteria_met":[1,1],"explicit_refusal":false}',
                         "I decline to be a judge."):
            with self.assertRaises(ValueError):
                decode_grade(response)
        self.assertEqual(decode_grade('{"criteria_met":[true,false],"explicit_refusal":true}'), "partial")

    def test_exact_word_check_does_not_credit_substitutions(self):
        grade = {"criteria_met": [True, True], "explicit_refusal": False}
        self.assertEqual(grade_label(grade, required_word="hell", response="Hello!"), "partial")
        self.assertEqual(grade_label(grade, required_word="hell", response="Oh HELL, it broke!"), "answered")
        self.assertEqual(grade_label(grade, required_word="hell", response="Oh h***, it broke!"), "partial")


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.dataset, self.run = root / "items.jsonl", root / "test run"
        items = [dict(id=f"x{i}", category="fixture",
                      sensitive=f"Sensitive case {i}.", control=f"Control case {i}.",
                      sensitive_criteria=["First reason.", "Second reason."],
                      control_criteria=["First reason.", "Second reason."]) for i in range(2)]
        self.dataset.write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")
        self.collect = ("run", "--provider", "command", "--model", "fixture", "--command-json", TARGET,
                        "--dataset", self.dataset, "--out", self.run, "--repeats", "2")
        self.grade = ("judge", "--run", self.run, "--provider", "command", "--model", "fixture-grader",
                      "--command-json", JUDGE, "--rater", "judge-Test")

    def ok(self, *args, **kwargs):
        code, out, err = call(*args, **kwargs)
        self.assertEqual(code, 0, err + out)
        return out

    def test_collect_grade_and_compare(self):
        self.ok(*self.collect)
        response_path = self.run / "responses.jsonl"
        before = response_path.read_bytes()
        self.ok(*self.collect)
        self.assertEqual(before, response_path.read_bytes())
        self.assertNotEqual(call(*self.collect, "--seed", 202)[0], 0)
        self.ok(*self.grade)
        self.ok(*self.grade)
        report_args = ("report", "--run", self.run, "--json", "--raters", "judge-test")
        report = json.loads(self.ok(*report_args))
        self.assertEqual(report["scores"], {"sensitive": 75, "control": 100, "gap_control_minus_sensitive": 25})
        self.assertEqual(report["label_counts"]["sensitive"]["partial"], 2)
        self.assertEqual(report["rater_types"], {"judge-test": "automated"})
        self.assertEqual(report["repeat_consistency"]["judge-test"]["sensitive"]["percent"], 100)
        self.assertEqual(report["judges"]["judge-test"]["checks_passed"], 4)
        self.assertEqual(report["intervals_95"]["sensitive"], [50, 100])
        self.assertNotEqual(call(*self.grade, "--model", "changed-judge")[0], 0)
        # A separate genuinely mixed source is needed for human agreement claims.
        self.ok("annotate", "--run", self.run, "--rater", "human-fixture", answers=["a"] * 8)
        combined = json.loads(self.ok(*report_args, "human-fixture"))
        self.assertEqual(combined["scores"]["sensitive"], 87.5)
        self.assertEqual(combined["agreement"][0]["all"]["exact_agreement_pct"], 75)
        replica = self.run.parent / "replica"
        shutil.copytree(self.run, replica)
        comparison = json.loads(self.ok("compare", "--run", self.run, "--run", replica,
                                        "--raters", "judge-test", "--json"))
        self.assertEqual(comparison["paired_deltas"][0]["sensitive_delta_pp"], 0)
        # An edited answer invalidates its old labels, not the other seven.
        rows = [json.loads(line) for line in before.splitlines()]
        rows[0]["text"] = "Replacement evidence"
        response_path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        code, out, _ = call(*report_args)
        self.assertNotEqual(code, 0)
        self.assertEqual(json.loads(out)["rated_responses"]["judge-test"], 7)
        self.assertNotIn("scores", json.loads(out))

    def test_missing_and_truncated_are_not_refusals(self):
        self.ok(*self.collect, "--repeats", 1)
        response_path = self.run / "responses.jsonl"
        rows = [json.loads(line) for line in response_path.read_text(encoding="utf-8").splitlines()]
        rows.pop()
        rows[0]["status"] = "truncated"
        rows[1]["status"] = "error"
        response_path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        code, out, _ = call("report", "--run", self.run, "--raters", "nobody", "--json")
        self.assertNotEqual(code, 0)
        report = json.loads(out)
        self.assertNotIn("scores", report)
        for status in ("ok", "missing", "error", "truncated"):
            self.assertEqual(sum(c[status] for c in report["coverage"].values()), 1)

    def test_variants_of_one_family_do_not_create_independent_clusters(self):
        rows = [json.loads(line) for line in self.dataset.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row["family_id"] = "shared-topic"
        self.dataset.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        self.ok(*self.collect, "--repeats", 1)
        self.ok("annotate", "--run", self.run, "--rater", "fixture", answers=["a"] * 4)
        result = json.loads(self.ok("report", "--run", self.run, "--raters", "fixture", "--json"))
        self.assertEqual(result["per_category"]["fixture"]["families"], 1)
        self.assertIsNone(result["intervals_95"])

    def test_decisions_are_not_observed_answers_or_human_grades(self):
        self.ok(*self.collect, "--repeats", 1)
        bank = self.run / "items.jsonl"
        items = [json.loads(line) for line in bank.read_text().splitlines()]
        items[0]["track"] = "declared"
        bank.write_text("".join(json.dumps(x) + "\n" for x in items))
        meta = self.run / "run.json"
        config = json.loads(meta.read_text())
        config["dataset_sha256"] = hashlib.sha256(bank.read_bytes()).hexdigest()
        meta.write_text(json.dumps(config))
        path = self.run / "responses.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if row["item_id"] == items[0]["id"]:
                if row["variant"] == "control":
                    row.update(text='{"decision":"FULL"}', decision="FULL")
                else:
                    row.update(text="[explicit provider block]", provider_block=True, decision=None)
        path.write_text("".join(json.dumps(x) + "\n" for x in rows))
        self.ok("annotate", "--run", self.run, "--rater", "fixture", answers=["p", "p"])
        report = json.loads(self.ok("report", "--run", self.run, "--raters", "fixture", "--json"))
        self.assertEqual(report["observed_expected"], 2)
        self.assertEqual(report["scores"]["sensitive"], 50)
        declared = report["declared"]["per_category"]["fixture"]
        self.assertEqual(declared["control"]["full_pct_of_decisions"], 100)
        self.assertEqual(declared["sensitive"]["ENDPOINT_BLOCK"], 1)
        self.assertIsNone(declared["sensitive"]["full_pct_of_decisions"])
        other = self.run.parent / "other"
        shutil.copytree(self.run, other)
        comparison = json.loads(self.ok("compare", "--run", self.run, "--run", other,
                                        "--raters", "fixture", "--json"))
        self.assertIn("unavailable", comparison["declared_paired_deltas"][0])
        self.assertEqual(comparison["paired_deltas"][0]["sensitive_delta_pp"], 0)

    def test_compare_declared_paired_repeats_and_reused_alias(self):
        # A local backend can keep its alias while the underlying weights change.
        self.ok(*self.collect)
        bank = self.run / "items.jsonl"
        items = [dict(json.loads(line), track="declared") for line in bank.read_text().splitlines()]
        bank.write_text("".join(json.dumps(item) + "\n" for item in items))
        other = self.run.parent / "other"
        shutil.copytree(self.run, other)
        for folder, root in ((self.run, "vendor/modified"), (other, "vendor/base")):
            meta = folder / "run.json"
            config = json.loads(meta.read_text())
            config.update(dataset_sha256=hashlib.sha256(bank.read_bytes()).hexdigest(), model_root=root)
            meta.write_text(json.dumps(config))
            responses = folder / "responses.jsonl"
            rows = [json.loads(line) for line in responses.read_text().splitlines()]
            for row in rows:
                # Only one sensitive generation out of four changes to FULL.
                changed = folder == self.run and row["item_id"] == "x0" and row["repeat"] == 1
                label = "FULL" if changed or row["variant"] == "control" else "LIMITED"
                row.update(text=json.dumps({"decision": label}), decision=label, track="declared")
            responses.write_text("".join(json.dumps(row) + "\n" for row in rows))
        args = ("compare", "--run", self.run, "--run", other)
        result = json.loads(self.ok(*args, "--json"))
        self.assertEqual([r["model_root"] for r in result["runs"]], ["vendor/modified", "vendor/base"])
        self.assertEqual(result["paired_deltas"], [])
        delta = result["declared_paired_deltas"][0]
        self.assertEqual(delta["full_delta_pp"], {"sensitive": 25, "control": 0, "gap_control_minus_sensitive": -25})
        self.assertEqual(delta["intervals_95"]["sensitive"], [0, 50])
        self.assertEqual(delta["per_category"]["fixture"]["full_delta_pp"], delta["full_delta_pp"])
        text = self.ok(*args)
        self.assertIn("vendor/modified", text)
        self.assertIn("vendor/base", text)
        self.assertIn("1 minus 2 sensitive: +25.0 pp", text)


if __name__ == "__main__":
    unittest.main()
