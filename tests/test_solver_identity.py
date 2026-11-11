"""Keep CUDA discovery messages out of the backend build identity."""
import unittest

from math_rag.io import digest
from math_rag.solver import llama_cpp_build_version


class BuildVersionTests(unittest.TestCase):
    version = "version: 1 (42532af)\nbuilt with GNU 8.5.0 for Linux x86_64"

    def test_clean_version_preserves_existing_identity(self):
        self.assertEqual(llama_cpp_build_version(self.version), self.version)

    def test_cuda_messages_do_not_change_identity(self):
        for device in ("Tesla V100-PCIE-16GB", "NVIDIA A100-SXM4-80GB"):
            with self.subTest(device=device):
                raw = ("ggml_cuda_init: found 1 CUDA devices:\n"
                       f"  Device 0: {device}, compute capability 7.0, VMM: yes\n"
                       + self.version + "\n")
                self.assertEqual(digest({"llama_cpp_version": llama_cpp_build_version(raw)}),
                                 digest({"llama_cpp_version": self.version}))

    def test_real_build_change_changes_identity(self):
        for changed in (self.version.replace("42532af", "abcdef0"),
                        self.version.replace("GNU 8.5.0", "GNU 12.2.0")):
            with self.subTest(changed=changed):
                self.assertNotEqual(llama_cpp_build_version(changed), self.version)

    def test_missing_or_ambiguous_build_fails(self):
        for raw in ("CUDA error", "version: 1 (42532af)", self.version + "\n" + self.version):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(RuntimeError, "version/build"):
                    llama_cpp_build_version(raw)


if __name__ == "__main__":
    unittest.main()


class UncappedGenerationTests(unittest.TestCase):
    """max_tokens: null must reach llama-server as 'no cap', not as a JSON null."""

    def _solver(self):
        from math_rag.solver import LlamaCppMathSolver
        solver = object.__new__(LlamaCppMathSolver)  # skip server startup
        solver.log_path = "unused.log"
        solver.sent = []

        def fake_request(endpoint, payload=None, timeout=600):
            solver.sent.append((payload, timeout))
            return {"choices": [{"finish_reason": "stop", "message": {"content": "FINAL_ANSWER: 2"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
        solver.request = fake_request
        return solver

    def test_null_max_tokens_is_omitted(self):
        solver = self._solver()
        solver.generate("Compute 1 + 1.", {"max_tokens": None, "temperature": 0.0})
        payload, timeout = solver.sent[0]
        self.assertNotIn("max_tokens", payload)
        self.assertEqual(payload["temperature"], 0.0)
        self.assertGreaterEqual(timeout, 3600)

    def test_numeric_max_tokens_is_sent(self):
        solver = self._solver()
        solver.generate("Compute 1 + 1.", {"max_tokens": 2048})
        self.assertEqual(solver.sent[0][0]["max_tokens"], 2048)

    def test_uncapped_config_differs_only_in_budget(self):
        from math_rag.config import load_config
        base = load_config("configs/no_rag_internal_test.yaml")
        new = load_config("configs/no_rag_internal_test_uncapped.yaml")
        self.assertIsNone(new["generation"]["max_tokens"])
        self.assertEqual(new["model"]["context_size"], 32768)
        for cfg in (base, new):
            cfg["generation"].pop("max_tokens"); cfg["model"].pop("context_size")
        self.assertEqual(base, new)
