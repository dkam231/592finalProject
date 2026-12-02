"""Offline regression checks for held-out settings, audit exports, and scoring denominators.

Run with PYTHONPATH=src python -m unittest discover -s tests
-p test_evaluation_additions.py -v. No pytest, GPU, or inference is needed.
"""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from math_rag.config import PROJECT_ROOT, load_config
from math_rag.experiment import evaluate
from math_rag.grading_audit import audit_grading
from math_rag.io import read_jsonl, write_json
from math_rag.no_rag_analysis import summarize_rows


class EvaluationAdditionTests(unittest.TestCase):
    def test_math500_matches_internal_generation_conditions(self):
        for suffix in ("", "_uncapped"):
            internal = load_config(f"configs/no_rag_internal_test{suffix}.yaml")
            heldout = load_config(f"configs/no_rag_math500{suffix}.yaml")
            self.assertEqual(internal["model"], heldout["model"])
            self.assertEqual(internal["generation"], heldout["generation"])
            self.assertEqual(heldout["data"]["records"], "data/splits/math500.jsonl")
            self.assertIsNone(heldout["experiment"]["limit"])
            self.assertTrue(heldout["experiment"]["allow_heldout"])
            self.assertTrue(heldout["experiment"]["live"])

    @unittest.skipUnless(find_spec("nbformat") and find_spec("IPython"), "install the analysis extra for notebook tests")
    def test_final_notebook_builds_and_each_cell_keeps_its_own_display_output(self):
        import nbformat
        from math_rag import notebook as builder
        final = builder.build_notebook(PROJECT_ROOT / builder.SOURCE)
        nbformat.validate(final)
        self.assertEqual(final.cells[0].cell_type, "markdown")
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "cells.py"
            source.write_text("# %%\nfrom IPython.display import display\ndisplay('first')\n"
                              "# %%\ndisplay('second')\n")
            executed = builder.execute_analysis(builder.build_notebook(source), source.name)
        outputs = [[output["data"]["text/plain"] for output in cell.outputs] for cell in executed.cells]
        self.assertEqual(outputs, [["'first'"], ["'second'"]])

    def test_primary_rate_includes_ungraded_and_full_score_requires_completion(self):
        rows = [{"outcome": outcome, "parse_success": outcome != "Truncated"}
                for outcome in ("Correct", "Incorrect", "Truncated", "Ungraded")]
        full = summarize_rows(rows, 4)
        self.assertEqual(full["accuracy_among_graded"], .5)
        self.assertEqual(full["confirmed_correct_share_of_attempted"], .25)
        self.assertEqual(full["benchmark_accuracy"], .25)
        self.assertIsNone(summarize_rows(rows, 500)["benchmark_accuracy"])

    def test_truncated_final_answer_never_becomes_a_correct_label(self):
        runtime = {"run_id": "fixture", "example_id": "0", "system": "S0",
                   "run_config_hash": "fixture", "error_type": None,
                   "finish_reason": "length", "parsed_answer": "2"}
        with patch("math_rag.experiment.grade_answer") as grader:
            score = evaluate(runtime, {"gold_answer": "2"})
        grader.assert_not_called()
        self.assertIsNone(score["correct"])

    def test_review_samples_both_labels_and_all_ungraded_without_changing_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "run"
            source.mkdir()
            write_json(source / "manifest.json", {"untouched": True})
            original = (source / "manifest.json").read_bytes()
            rows = [{"example_id": str(i), "question": "Compute 1 + 1", "gold_answer": "2",
                     "raw_answer": "FINAL_ANSWER: 2", "parsed_answer": "2", "parse_success": True,
                     "outcome": outcome, "correct": outcome == "Correct", "scoring_success": True,
                     "finish_reason": "stop", "error_type": None}
                    for i, outcome in enumerate(("Correct", "Correct", "Incorrect", "Ungraded"))]
            report = {"rows": rows, "summary": {}, "manifest": {"run_id": "fixture", "run_config_hash": "fixture"}}
            output = root / "audit"
            with patch("math_rag.grading_audit.load_no_rag_run", return_value=report), \
                    patch("math_rag.grading_audit.grade_answer") as grader:
                summary = audit_grading(source, root, output, sample_size=1)
            grader.assert_not_called()
            self.assertEqual(summary["review_questions"], 3)
            self.assertEqual(len(read_jsonl(output / "decisions.jsonl")), 4)
            self.assertEqual((source / "manifest.json").read_bytes(), original)
            self.assertTrue((output / "review.csv").exists())
            with patch("math_rag.grading_audit.load_no_rag_run", return_value=report):
                with self.assertRaises(FileExistsError):
                    audit_grading(source, root, output)
                with self.assertRaises(ValueError):
                    audit_grading(source, root, source / "audit")

    def test_audit_regrade_preserves_truncation_and_reports_disagreement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "run"
            source.mkdir()
            report = {"summary": {}, "manifest": {"run_id": "fixture", "run_config_hash": "fixture"},
                      "rows": [{"example_id": str(i), "raw_answer": "FINAL_ANSWER: 2",
                                "parsed_answer": "3", "gold_answer": "2", "outcome": outcome,
                                "correct": None if i else False, "scoring_success": not i,
                                "finish_reason": "length" if i else "stop", "error_type": None}
                               for i, outcome in enumerate(("Incorrect", "Truncated"))]}
            with patch("math_rag.grading_audit.load_no_rag_run", return_value=report), \
                    patch("math_rag.grading_audit.require_grader_ready"), \
                    patch("math_rag.grading_audit.grade_answer", return_value={
                        "correct": True, "scoring_success": True, "scoring_error": None}) as grader:
                summary = audit_grading(source, root, root / "audit", regrade=True)
            self.assertEqual(grader.call_count, 1)
            self.assertEqual(summary["regraded_questions"], 1)
            self.assertEqual(summary["decision_changes"], 1)


if __name__ == "__main__":
    unittest.main()
