import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from retrieval_eval.core import DataError, compare_predictions, evaluate, load_json
from retrieval_eval.__main__ import write_report

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_json(ROOT / "examples/documents.json")
CASES = load_json(ROOT / "examples/cases.json")
PREDS = load_json(ROOT / "examples/predictions.json")


class EvaluationTests(unittest.TestCase):
    def test_demo_metrics(self):
        report = evaluate(DOCS, CASES, PREDS, k=5)
        self.assertEqual(report["metrics"]["decision_accuracy"], 0.6)
        self.assertEqual(report["metrics"]["citation_precision"], 0.666667)
        self.assertEqual(report["metrics"]["evidence_recall_at_k"], 0.5)
        self.assertEqual(report["metrics"]["unanswerable_abstention_rate"], 0.5)
        self.assertEqual(report["metrics"]["answerable_abstention_rate"], 0.333333)
        self.assertEqual(report["metrics"]["citation_recall"], 0.5)
        self.assertIn("unknown_citation", report["cases"][4]["issues"])
        self.assertIn("missing_cited_evidence", report["cases"][1]["issues"])

    def test_cutoff(self):
        example = copy.deepcopy(PREDS)
        example[0]["retrieved_ids"] = ["power-policy", "warehouse-hours"]
        report = evaluate(DOCS, CASES, example, k=1)
        self.assertEqual(report["cases"][0]["evidence_recall_at_k"], 0)
        self.assertIn("citation_not_retrieved_at_k", report["cases"][0]["issues"])

    def test_ranking_metrics_are_order_sensitive(self):
        predictions = copy.deepcopy(PREDS)
        predictions[1]["retrieved_ids"] = ["power-policy", "return-window", "return-method"]
        report = evaluate(DOCS, CASES, predictions, 3)
        q2 = report["cases"][1]
        self.assertEqual(q2["evidence_recall_at_k"], 1)
        self.assertEqual(q2["reciprocal_rank_at_k"], 0.5)
        self.assertEqual(q2["ndcg_at_k"], 0.693426)
        self.assertEqual(report["metrics"]["mean_reciprocal_rank_at_k"], 0.5)
        self.assertEqual(report["cases"][3]["reciprocal_rank_at_k"], 0)
        self.assertIsNone(report["cases"][2]["ndcg_at_k"])
        cutoff = evaluate(DOCS, CASES, predictions, 1)
        self.assertEqual(cutoff["cases"][1]["ndcg_at_k"], 0)

    def test_ranking_metrics_undefined_without_answerable_cases(self):
        report = evaluate(DOCS, [CASES[2]], [PREDS[2]])
        self.assertIsNone(report["metrics"]["mean_reciprocal_rank_at_k"])
        self.assertIsNone(report["metrics"]["mean_ndcg_at_k"])

    def test_paired_comparison_exposes_decision_regressions_and_resolved_issues(self):
        baseline = copy.deepcopy(PREDS)
        baseline[0].update(answer="", abstain=True, citation_ids=[])
        baseline[4].update(answer="", abstain=True, citation_ids=[])
        report = compare_predictions(DOCS, CASES, PREDS, baseline)
        compare = report["baseline_comparison"]
        self.assertEqual(compare["metric_deltas_current_minus_baseline"]["decision_accuracy"], 0)
        self.assertEqual(compare["decision_improvements"], 1)
        self.assertEqual(compare["decision_regressions"], 1)
        self.assertEqual(compare["changed_cases"][0]["id"], "q1")
        self.assertEqual(compare["changed_cases"][0]["resolved_issues"], ["false_abstention"])
        self.assertIn("unknown_citation", compare["changed_cases"][1]["introduced_issues"])

    def test_comparison_keeps_undefined_metrics_null(self):
        comparison = compare_predictions(DOCS, [CASES[2]], [PREDS[2]], [PREDS[2]])
        self.assertIsNone(comparison["baseline_comparison"]["metric_deltas_current_minus_baseline"]["citation_precision"])
        self.assertEqual(comparison["baseline_comparison"]["changed_cases"], [])

    def test_reject_missing_prediction(self):
        with self.assertRaisesRegex(DataError, "missing="):
            evaluate(DOCS, CASES, PREDS[1:])

    def test_reject_duplicates(self):
        with self.assertRaisesRegex(DataError, "duplicate"):
            evaluate(DOCS + DOCS[:1], CASES, PREDS)

    def test_reject_invalid_gold(self):
        gold = copy.deepcopy(CASES)
        gold[0]["evidence_ids"] = ["unknown"]
        with self.assertRaisesRegex(DataError, "valid evidence"):
            evaluate(DOCS, gold, PREDS)

    def test_reject_cited_abstention(self):
        pred = copy.deepcopy(PREDS)
        pred[2]["citation_ids"] = ["warehouse-hours"]
        with self.assertRaisesRegex(DataError, "abstention"):
            evaluate(DOCS, CASES, pred)

    def test_zero_denominator(self):
        report = evaluate(DOCS, [CASES[2]], [PREDS[2]])
        self.assertIsNone(report["metrics"]["citation_precision"])
        self.assertIsNone(report["metrics"]["evidence_recall_at_k"])
        self.assertEqual(report["metrics"]["unanswerable_abstention_rate"], 1)

    def test_exact_evidence_grounding(self):
        report = evaluate(DOCS, [CASES[0]], [PREDS[0]])
        self.assertEqual(report["metrics"]["exact_evidence_grounded_rate_among_answered_answerable"], 1)
        # Even perfect evidence IDs do not prove that the generated text is true.
        self.assertTrue(report["cases"][0]["exact_evidence_grounded"])

    def test_bad_cutoff(self):
        with self.assertRaises(DataError):
            evaluate(DOCS, CASES, PREDS, 0)


class StrictJsonTests(unittest.TestCase):
    def test_reject_duplicate_keys_in_nested_objects(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.json"
            path.write_text('[{"extra":{"label":0,"label":1}}]')
            with self.assertRaisesRegex(DataError, "duplicate JSON key 'label'"):
                load_json(path)

    def test_reject_nonfinite_json_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.json"
            for value in ("NaN", "Infinity", "-Infinity", "1e9999"):
                with self.subTest(value=value):
                    path.write_text('[{"extra":' + value + '}]')
                    with self.assertRaisesRegex(DataError, "non-finite|finite float range"):
                        load_json(path)

    def test_reject_excessive_nesting_as_input_error(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.json"
            path.write_text("[" * 10000 + "]" * 10000)
            with self.assertRaises(DataError):
                load_json(path)

    def test_accept_valid_unicode_and_finite_number(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.json"
            path.write_text('[{"text":"Rivermint – fictional","value":2.5}]', encoding="utf-8")
            self.assertEqual(load_json(path)[0]["value"], 2.5)


class CliTests(unittest.TestCase):
    def run_cli(self, *extra):
        command = [
            sys.executable, "-m", "retrieval_eval",
            "--docs", "examples/documents.json",
            "--cases", "examples/cases.json",
            "--predictions", "examples/predictions.json",
            *extra,
        ]
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True)

    def test_cli_pass(self):
        p = self.run_cli("--min", "decision_accuracy=0.6")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(json.loads(p.stdout)["quality_gates"]["passed"])

    def test_cli_regression_failure(self):
        p = self.run_cli("--min", "decision_accuracy=0.9")
        self.assertEqual(p.returncode, 1)
        self.assertFalse(json.loads(p.stdout)["quality_gates"]["passed"])

    def test_cli_unknown_gate(self):
        p = self.run_cli("--min", "typo_metric=0.6")
        self.assertEqual(p.returncode, 2)
        self.assertIn("unknown metric", p.stderr)

    def test_cli_upper_gate(self):
        passed = self.run_cli("--max", "answerable_abstention_rate=0.333333")
        self.assertEqual(passed.returncode, 0, passed.stderr)
        failed = self.run_cli("--max", "answerable_abstention_rate=0.2")
        self.assertEqual(failed.returncode, 1, failed.stderr)
        gates = json.loads(failed.stdout)["quality_gates"]
        self.assertEqual(gates["maximums"], {"answerable_abstention_rate": 0.2})
        self.assertEqual(gates["failures"], [{"metric": "answerable_abstention_rate",
                                             "maximum": 0.2, "actual": 0.333333}])

    def test_cli_interval_and_invalid_bounds(self):
        valid = self.run_cli("--min", "decision_accuracy=0.5", "--max", "decision_accuracy=0.7")
        self.assertEqual(valid.returncode, 0, valid.stderr)
        invalid = self.run_cli("--min", "decision_accuracy=0.8", "--max", "decision_accuracy=0.4")
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("inconsistent gate bounds", invalid.stderr)
        duplicate = self.run_cli("--max", "decision_accuracy=0.6", "--max", "decision_accuracy=0.7")
        self.assertEqual(duplicate.returncode, 2)
        self.assertIn("duplicate gate", duplicate.stderr)

    def test_cli_null_metric_fails_upper_gate(self):
        with tempfile.TemporaryDirectory() as d:
            cases_path, predictions_path = Path(d) / "cases.json", Path(d) / "predictions.json"
            cases_path.write_text(json.dumps([CASES[2]]))
            predictions_path.write_text(json.dumps([PREDS[2]]))
            p = self.run_cli("--cases", str(cases_path), "--predictions", str(predictions_path),
                             "--max", "citation_precision=1")
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertIsNone(json.loads(p.stdout)["quality_gates"]["failures"][0]["actual"])

    def test_cli_baseline_comparison(self):
        p = self.run_cli("--baseline-predictions", "examples/predictions.json")
        self.assertEqual(p.returncode, 0, p.stderr)
        comparison = json.loads(p.stdout)["baseline_comparison"]
        self.assertEqual(comparison["metric_deltas_current_minus_baseline"]["decision_accuracy"], 0)
        self.assertEqual(comparison["changed_cases"], [])
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "baseline.json"
            target.write_text(json.dumps(PREDS[:-1]))
            bad = self.run_cli("--baseline-predictions", str(target))
            self.assertEqual(bad.returncode, 2)
            self.assertIn("prediction IDs differ", bad.stderr)

    def test_cli_reports_ambiguous_json_as_input_error(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "docs.json"
            path.write_text('[{"id":"x","id":"y","text":"fictional"}]')
            p = self.run_cli("--docs", str(path))
            self.assertEqual(p.returncode, 2)
            self.assertIn("duplicate JSON key", p.stderr)
            self.assertEqual(p.stdout, "")

    def test_cli_refuses_overwrite_of_input_and_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "predictions.json"
            original = json.dumps(PREDS)
            path.write_text(original)
            for flag in ("--predictions", "--baseline-predictions"):
                with self.subTest(flag=flag):
                    p = self.run_cli(flag, str(path), "--output", str(path))
                    self.assertEqual(p.returncode, 2, p.stderr)
                    self.assertIn("output must not overwrite", p.stderr)
                    self.assertEqual(path.read_text(), original)

    def test_cli_refuses_symlink_and_hardlink_to_input(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "input.json"
            source.write_text(json.dumps(PREDS))
            hardlink, symlink = Path(d) / "hard.json", Path(d) / "symbolic.json"
            os.link(source, hardlink)
            symlink.symlink_to(source)
            for target in (hardlink, symlink):
                p = self.run_cli("--predictions", str(source), "--output", str(target))
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertEqual(json.loads(source.read_text()), PREDS)

    def test_cli_refuses_dangling_symlinks_and_loop(self):
        with tempfile.TemporaryDirectory() as d:
            destination = Path(d) / "report.json"
            for target in (Path(d) / "missing", destination):
                destination.symlink_to(target)
                p = self.run_cli("--output", str(destination))
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn("symbolic link", p.stderr)
                self.assertTrue(destination.is_symlink())
                destination.unlink()

    def test_atomic_write_preserves_old_report_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "report.json"
            output.write_text("old report")
            with patch("retrieval_eval.__main__.os.replace", side_effect=OSError("simulated write error")):
                with self.assertRaisesRegex(OSError, "simulated write error"):
                    write_report(str(output), "new report", [])
            self.assertEqual(output.read_text(), "old report")
            self.assertEqual(list(Path(d).iterdir()), [output])
            write_report(str(output), "new report", [])
            self.assertEqual(output.read_text(), "new report")
            self.assertEqual(list(Path(d).iterdir()), [output])

    def test_cli_file(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "output.json"
            p = self.run_cli("--output", str(target))
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(target.read_text())["counts"]["cases"], 5)


if __name__ == "__main__":
    unittest.main()
