"""Check analysis denominators, provenance, and missing data using synthetic records."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from math_rag.io import digest, file_hash, read_json, write_json, write_jsonl
from math_rag.no_rag_analysis import difficulty_summary, load_no_rag_run, summarize_rows


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = self.root / "run"
        self.directory.mkdir()
        self.problems = [{"example_id": str(i), "question": f"Fixture {i}", "question_hash": f"h{i}",
                          "source_revision": "fixture", "gold_answer": "2", "difficulty": i + 1,
                          "subject": None} for i in range(3)]
        path = self.root / "problems.jsonl"
        write_jsonl(path, self.problems)
        config = {"data": {"records": "problems.jsonl"}, "experiment": {"limit": None}}
        self.config_hash = digest({"config": config, "data_sha256": file_hash(path)})
        write_json(self.directory / "manifest.json", {
            "config": config, "run_id": "fixture-run", "run_config_hash": self.config_hash,
            "systems": ["S0"], "problem_count": 3, "status": "completed"})
        self.runtime, self.grades = [], []
        for i in range(3):
            row = {"example_id": str(i), "question_hash": f"h{i}", "source_revision": "fixture",
                   "run_id": "fixture-run", "run_config_hash": self.config_hash, "system": "S0",
                   "selected_route": "NO_RAG", "retrieval_index_hash": None, "retrieved_chunk_ids": [],
                   "retrieved_context_tokens": 0, "embedding_ms": 0, "search_ms": 0,
                   "model_identity_hash": "fixture-model", "llm_input_tokens": 10,
                   "llm_output_tokens": 20, "llm_total_tokens": 30,
                   "finish_reason": "length" if i == 1 else "stop", "parse_success": i != 1,
                   "error_type": None, "measurement_mode": "live", "cache_hit": False,
                   "total_end_to_end_ms": (i + 1) * 1000}
            grade = {"example_id": str(i), "run_id": "fixture-run", "system": "S0",
                     "run_config_hash": self.config_hash, "gold_answer": "2",
                     "correct": True if i == 0 else None if i == 1 else False,
                     "scoring_success": i != 1, "scoring_error": None}
            self.runtime.append(row)
            self.grades.append(grade)
        self.save()

    def save(self):
        write_jsonl(self.directory / "runtime.jsonl", self.runtime)
        write_jsonl(self.directory / "evaluation.jsonl", self.grades)

    def test_coverage_denominators_and_live_cost(self):
        report = load_no_rag_run(self.directory, self.root)
        summary = report["summary"]
        self.assertEqual(summary["attempted_questions"], 3)
        self.assertEqual(summary["graded_questions"], 2)
        self.assertEqual(summary["accuracy_among_graded"], .5)
        self.assertEqual(summary["grading_coverage"], 2 / 3)
        self.assertEqual(summary["confirmed_correct_share_of_attempted"], 1 / 3)
        self.assertEqual(summary["truncated_questions"], 1)
        self.assertEqual(summary["live_latency_seconds"]["median"], 2)
        self.assertEqual(summary["total_tokens"]["total"], 90)

    def test_missing_run_has_no_fabricated_score(self):
        self.assertIsNone(load_no_rag_run(self.root / "not-started", self.root))
        summary = summarize_rows([], 1118)
        self.assertIsNone(summary["accuracy_among_graded"])
        self.assertIsNone(summary["grading_coverage"])
        self.assertIsNone(summary["total_tokens"]["total"])

    def test_duplicate_answers_rejected(self):
        self.runtime.append(self.runtime[0])
        self.save()
        with self.assertRaisesRegex(ValueError, "Duplicate runtime"):
            load_no_rag_run(self.directory, self.root)

    def test_retrieval_work_rejected(self):
        self.runtime[0]["retrieved_chunk_ids"] = ["unexpected"]
        self.save()
        with self.assertRaisesRegex(ValueError, "retrieval work"):
            load_no_rag_run(self.directory, self.root)

    def test_wrong_token_total_rejected(self):
        self.runtime[0]["llm_total_tokens"] = 999
        self.save()
        with self.assertRaisesRegex(ValueError, "Token accounting"):
            load_no_rag_run(self.directory, self.root)

    def test_cache_replay_not_live_latency(self):
        self.runtime[0].update(cache_hit=True, measurement_mode="cache_replay", total_end_to_end_ms=1)
        self.save()
        summary = load_no_rag_run(self.directory, self.root)["summary"]
        self.assertEqual(summary["live_latency_seconds"]["n"], 2)
        self.assertEqual(summary["live_latency_seconds"]["median"], 2.5)

    def test_missing_usage_not_zero_tokens(self):
        self.runtime[0].update(llm_input_tokens=None, llm_output_tokens=None, llm_total_tokens=None)
        self.save()
        summary = load_no_rag_run(self.directory, self.root)["summary"]
        self.assertEqual(summary["usage_rows"], 2)
        self.assertEqual(summary["missing_usage_rows"], 1)
        self.assertEqual(summary["total_tokens"]["mean"], 30)

    def test_partial_difficulty_counts_include_unattempted_questions(self):
        report = load_no_rag_run(self.directory, self.root)
        report["rows"] = report["rows"][:1]
        report["problems"][1]["difficulty"] = 1
        report["problems"][2]["difficulty"] = None
        groups = difficulty_summary(report)
        self.assertEqual([g["difficulty"] for g in groups], ["1", "Unknown"])
        self.assertEqual(sum(g["expected"] for g in groups), 3)
        self.assertEqual(sum(g["attempted"] for g in groups), 1)
        self.assertEqual(groups[0]["completion_fraction"], .5)
        self.assertEqual(groups[0]["confirmed_correct_share_of_attempted"], 1)
        self.assertEqual(groups[1]["remaining"], 1)
        self.assertIsNone(groups[1]["coverage"])
        self.assertIsNone(groups[1]["median_latency_s"])
        self.assertIsNone(groups[1]["mean_llm_tokens"])

    def test_difficulty_retains_ungraded_and_excludes_replayed_latency(self):
        report = load_no_rag_run(self.directory, self.root)
        for problem in report["problems"]:
            problem["difficulty"] = 2
        for row in report["rows"]:
            row["difficulty"] = 2
        report["rows"][0].update(cache_hit=True, measurement_mode="cache_replay",
                                  llm_input_tokens=None, llm_output_tokens=None, llm_total_tokens=None)
        group, = difficulty_summary(report)
        self.assertEqual(group["correct"], 1)
        self.assertEqual(group["ungraded"], 1)
        self.assertEqual(group["truncated"], 1)
        self.assertEqual(group["confirmed_correct_share_of_attempted"], 1 / 3)
        self.assertEqual(group["accuracy_among_graded"], .5)
        self.assertEqual(group["coverage"], 2 / 3)
        self.assertEqual(group["live_latency_rows"], 2)
        self.assertEqual(group["median_latency_s"], 2.5)
        self.assertEqual(group["mean_llm_tokens"], 30)
        self.assertEqual(group["missing_usage_rows"], 1)


if __name__ == "__main__":
    unittest.main()
