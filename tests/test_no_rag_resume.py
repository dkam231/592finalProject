"""Check checkpoint resumption, backend identity, and writer locks using fake solvers."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from math_rag.config import load_config
from math_rag.experiment import run_experiment
from math_rag.io import exclusive_lock, read_json, read_jsonl, write_json, write_jsonl
from math_rag.solver import FakeMathSolver


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.output = root / "run"
        self.config = load_config("configs/smoke.yaml")
        self.config["experiment"].update(limit=4, cache_dir=str(root / "cache"))
        self.solver = FakeMathSolver()
        self.grader = patch("math_rag.experiment.require_grader_ready")
        self.grader.start()
        self.addCleanup(self.grader.stop)
        self.factory = patch("math_rag.experiment.make_solver", return_value=self.solver)
        self.mock_factory = self.factory.start()
        self.addCleanup(self.factory.stop)

    def test_complete_resume_does_not_load_a_model(self):
        run_experiment(self.config, ["S0"], self.output)
        self.mock_factory.reset_mock()
        run_experiment(self.config, ["S0"], self.output, resume=True)
        self.mock_factory.assert_not_called()
        self.assertEqual(len(read_jsonl(self.output / "runtime.jsonl")), 4)

    def test_budget_checkpoint_then_resume_preserves_sessions(self):
        run_experiment(self.config, ["S0"], self.output, time_budget_minutes=1e-12)
        first = read_json(self.output / "manifest.json")
        self.assertEqual(first["status"], "partial")
        self.assertEqual(first["completed_answers"], 0)
        run_experiment(self.config, ["S0"], self.output, resume=True)
        final = read_json(self.output / "manifest.json")
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["completed_answers"], 4)
        self.assertEqual(len(final["sessions"]), 2)
        self.assertTrue((self.output / "backend-session-001.json").is_file())
        self.assertTrue((self.output / "backend-session-002.json").is_file())

    def test_resume_rejects_changed_backend(self):
        run_experiment(self.config, ["S0"], self.output)
        write_jsonl(self.output / "runtime.jsonl", read_jsonl(self.output / "runtime.jsonl")[:3])
        write_jsonl(self.output / "evaluation.jsonl", read_jsonl(self.output / "evaluation.jsonl")[:3])
        changed = FakeMathSolver()
        changed.identity = dict(changed.identity, revision="different-fixture")
        original_backend = (self.output / "backend.json").read_bytes()
        with patch("math_rag.experiment.make_solver", return_value=changed):
            with self.assertRaisesRegex(RuntimeError, "identity changed.*revision"):
                run_experiment(self.config, ["S0"], self.output, resume=True)
        manifest = read_json(self.output / "manifest.json")
        failed_backend = read_json(self.output / manifest["sessions"][-1]["backend_file"])
        self.assertEqual(failed_backend["identity"], changed.identity)
        self.assertEqual((self.output / "backend.json").read_bytes(), original_backend)
        self.assertEqual(len(read_jsonl(self.output / "runtime.jsonl")), 3)

    def test_nonempty_partial_resume_only_generates_missing_answer(self):
        # Match the full baseline's live mode: an old generation cache must
        # not substitute for a new measured generation of the missing answer.
        self.config["experiment"]["live"] = True
        run_experiment(self.config, ["S0"], self.output)
        initial_runtime = read_jsonl(self.output / "runtime.jsonl")[:3]
        initial_grades = read_jsonl(self.output / "evaluation.jsonl")[:3]
        write_jsonl(self.output / "runtime.jsonl", initial_runtime)
        write_jsonl(self.output / "evaluation.jsonl", initial_grades)
        original_backend = (self.output / "backend.json").read_bytes()
        with patch.object(self.solver, "generate", wraps=self.solver.generate) as generate:
            run_experiment(self.config, ["S0"], self.output, resume=True)
        self.assertEqual(generate.call_count, 1)
        final_runtime = read_jsonl(self.output / "runtime.jsonl")
        self.assertEqual(len(final_runtime), 4)
        self.assertEqual(final_runtime[:3], initial_runtime)
        self.assertEqual(read_jsonl(self.output / "evaluation.jsonl")[:3], initial_grades)
        self.assertEqual((self.output / "backend.json").read_bytes(), original_backend)
        self.assertEqual(read_json(self.output / "manifest.json")["status"], "completed")

    def test_two_writers_cannot_share_one_run(self):
        with exclusive_lock(self.output / ".run.lock"):
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                run_experiment(self.config, ["S0"], self.output)
        self.mock_factory.assert_not_called()

    def test_complete_resume_repairs_interrupted_manifest(self):
        run_experiment(self.config, ["S0"], self.output)
        manifest = read_json(self.output / "manifest.json")
        manifest.update(status="failed", error="interrupted after final append", completed_answers=3)
        write_json(self.output / "manifest.json", manifest)
        self.mock_factory.reset_mock()
        run_experiment(self.config, ["S0"], self.output, resume=True)
        fixed = read_json(self.output / "manifest.json")
        self.assertEqual(fixed["status"], "completed")
        self.assertEqual(fixed["completed_answers"], 4)
        self.assertNotIn("error", fixed)
        self.mock_factory.assert_not_called()

    def test_changed_grader_cannot_append_recovery_scores(self):
        run_experiment(self.config, ["S0"], self.output)
        write_jsonl(self.output / "evaluation.jsonl", read_jsonl(self.output / "evaluation.jsonl")[:3])
        original = (self.output / "evaluation.jsonl").read_bytes()
        manifest = read_json(self.output / "manifest.json")
        manifest["environment"]["packages"]["math-verify"] = "different-grader"
        write_json(self.output / "manifest.json", manifest)
        with self.assertRaisesRegex(RuntimeError, "Grader dependency changed"):
            run_experiment(self.config, ["S0"], self.output, resume=True)
        self.assertEqual((self.output / "evaluation.jsonl").read_bytes(), original)

    def test_duplicate_evaluation_is_rejected(self):
        run_experiment(self.config, ["S0"], self.output)
        grades = read_jsonl(self.output / "evaluation.jsonl")
        write_jsonl(self.output / "evaluation.jsonl", grades + grades[:1])
        with self.assertRaisesRegex(RuntimeError, "Duplicate or unexpected saved evaluation"):
            run_experiment(self.config, ["S0"], self.output, resume=True)


if __name__ == "__main__":
    unittest.main()
