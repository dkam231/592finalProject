"""Run a local GGUF math model through a CUDA-enabled llama.cpp server.

Real inference requires a Slurm GPU allocation and confirmed full layer offload.
The server runs on loopback, reports actual usage, and is closed after the run.
FakeMathSolver is restricted to synthetic plumbing tests.
"""
from dataclasses import asdict
from http import HTTPStatus
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from .config import PROJECT_ROOT
from .io import digest, file_hash, read_json
from .registry import verified_entry
from .schemas import GenerationRecord

# Uncapped generations can run to the full context window; allow them time to finish.
GENERATION_TIMEOUT_S = 3600
MAX_PARALLEL_SLOTS = 64


def parallel_slots():
    """Return how many questions the server answers at once, from LLAMA_PARALLEL (default 1)."""
    value = os.environ.get("LLAMA_PARALLEL", "1").strip()
    if not value.isdigit() or not 1 <= int(value) <= MAX_PARALLEL_SLOTS:
        raise ValueError(f"LLAMA_PARALLEL must be an integer from 1 to {MAX_PARALLEL_SLOTS}, not {value!r}")
    return int(value)


def require_allocation(gpu=True):
    """Require a Slurm allocation and, by default, a visible assigned CUDA GPU."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Real model work requires a Slurm compute allocation")
    if gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1", "NoDevFiles"):
        raise RuntimeError("Slurm did not expose a GPU; CPU inference is disabled")


def llama_cpp_build_version(output):
    """Keep build identity stable when --version also emits CUDA diagnostics."""
    versions = re.findall(r"^version: [^\r\n]+$", output, re.M)
    builds = re.findall(r"^built with [^\r\n]+$", output, re.M)
    if len(versions) != 1 or len(builds) != 1:
        raise RuntimeError("Could not identify llama-server version/build in --version output: "
                           + output)
    return versions[0] + "\n" + builds[0]


class FakeMathSolver:
    """Fixture-only solver; its token counts are never research measurements."""
    identity = {"model_id": "fixture/fake", "revision": "fixture-v1",
                "quantization": None, "backend": "fake", "checkpoint_sha256": None}
    load_ms = warmup_ms = 0.0

    def count_tokens(self, text):
        """Count simple text tokens for fixture checks; this is not model tokenization."""
        return len(re.findall(r"\w+|[^\w\s]", text))

    def generate(self, prompt, settings):
        """Solve toy addition fixtures, including a deterministic retrieval-benefit case."""
        started = time.perf_counter()
        match = re.search(r"TARGET PROBLEM:\n(.*?)\nSolve the target", prompt, re.S)
        question = match.group(1) if match else prompt
        number = re.search(r"Compute (\d+) \+ (\d+)", question)
        answer = str(int(number[1]) + int(number[2])) if number else "unsupported_fixture"
        # A deterministic fixture demonstrates a retrieval-fix transition.
        if "needs reference" in question and "REFERENCE MATERIAL" not in prompt:
            answer = "-1"
        raw = f"SOLUTION: Fixture arithmetic.\nFINAL_ANSWER: {answer}"
        return GenerationRecord(raw, self.count_tokens(prompt), self.count_tokens(raw),
                                (time.perf_counter() - started) * 1000, "stop",
                                {"fixture_only": True})

    def close(self):
        """Satisfy the solver cleanup interface; fixture mode owns no external resources."""
        pass


class LlamaCppMathSolver:
    """Own the authenticated local llama-server process for an existing GGUF model."""
    def __init__(self, config, *, cpu=False):
        """Verify weights and start the solver inside an allocated Slurm job."""
        import json

        require_allocation(gpu=not cpu)
        started = time.perf_counter()
        self.process = self.log_stream = None
        # Each slot keeps the configured per-question context, so a question
        # still ends at the same token limit as in a one-slot run.
        self.parallel_slots = parallel_slots()
        context_size = config["model"]["context_size"]
        print("[model] Verifying local checkpoint size and SHA-256...",
              file=sys.stderr, flush=True)
        entry = verified_entry(config["model"]["name"])
        print("[model] Checkpoint verified. Checking llama-server...",
              file=sys.stderr, flush=True)
        executable = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server")
        if not executable or not Path(executable).is_file():
            raise RuntimeError("Set LLAMA_SERVER to a CUDA-enabled llama-server executable")
        self.version_output = subprocess.check_output([executable, "--version"],
                                                      stderr=subprocess.STDOUT, text=True).strip()
        self.identity = {
            "model_id": entry["repo_id"], "revision": entry["revision"],
            "quantization": entry["quantization"], "checkpoint_sha256": entry["sha256"],
            "backend": "llama_cpp", "executable_sha256": file_hash(executable),
            "llama_cpp_version": llama_cpp_build_version(self.version_output),
            "context_size": config["model"]["context_size"],
            "reasoning_mode": ("enabled" if config["model"]["qwen_thinking"] else "disabled")
            if config["model"]["name"] == "qwen" else
            ("intrinsic" if config["model"]["name"] == "phi" else "not_applicable"),
        }
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self.api_key = secrets.token_hex(24)
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        directory = PROJECT_ROOT / "artifacts/backend" / os.environ["SLURM_JOB_ID"]
        directory.mkdir(parents=True, exist_ok=True)
        worker = f"-cpu-{os.environ.get('SLURM_PROCID', '0')}" if cpu else ""
        self.log_path = directory / f"{config['model']['name']}{worker}-{port}.log"
        self.log_stream = self.log_path.open("w")
        command = [
            executable, "--model", entry["local_path"], "--host", "127.0.0.1",
            "--port", str(port), "--api-key", self.api_key,
            "--alias", config["model"]["name"], "--n-gpu-layers", "0" if cpu else "999",
            "--ctx-size", str(context_size * self.parallel_slots), "--parallel", str(self.parallel_slots),
            "--threads", os.environ.get("SLURM_CPUS_PER_TASK", "4"), "--jinja",
        ]
        if self.parallel_slots > 1:
            # A unified KV buffer would let one question grow past its own share.
            command.append("--no-kv-unified")
        if cpu:
            command += ["--device", "none"]
            self.identity["device"] = "cpu"
        if config["model"]["name"] == "qwen":
            command += ["--chat-template-kwargs", json.dumps({
                "enable_thinking": config["model"]["qwen_thinking"]})]
        try:
            print(f"[model] Starting llama-server. Backend log: {self.log_path}",
                  file=sys.stderr, flush=True)
            self.process = subprocess.Popen(
                command, stdout=self.log_stream, stderr=subprocess.STDOUT,
                env=dict(os.environ, HF_HUB_OFFLINE="1"),
            )
            deadline = time.monotonic() + 600
            waiting_started = time.monotonic()
            next_status = waiting_started + 15
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"llama-server exited. Inspect {self.log_path}")
                try:
                    health = self.request("/health", timeout=5)
                except urllib.error.HTTPError as error:
                    if error.code != HTTPStatus.SERVICE_UNAVAILABLE:
                        raise
                except urllib.error.URLError as error:
                    if not isinstance(error.reason, ConnectionRefusedError):
                        raise
                else:
                    if health.get("status") == "ok":
                        break
                    raise RuntimeError(f"Unexpected llama-server health response: {health!r}")
                if time.monotonic() >= next_status:
                    print(f"[model] Waiting for startup "
                          f"({time.monotonic() - waiting_started:.0f}s elapsed)... "
                          f"Log: {self.log_path}", file=sys.stderr, flush=True)
                    next_status = time.monotonic() + 15
                time.sleep(1)
            else:
                raise RuntimeError(f"Model startup timed out. Inspect {self.log_path}")
            log = self.log_path.read_text(errors="replace")
            offloads = re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", log)
            if not cpu and (not re.search(r"CUDA\d", log)
                            or not any(int(a) == int(b) > 0 for a, b in offloads)):
                raise RuntimeError(f"Full CUDA layer offload not confirmed: {self.log_path}")
            if not cpu:
                print(f"[model] CUDA offload confirmed: {offloads[-1][0]}/{offloads[-1][1]} layers.",
                      file=sys.stderr, flush=True)
            properties = self.request("/props")
            if not properties.get("chat_template"):
                raise RuntimeError("Backend did not expose the model chat template")
            if self.parallel_slots > 1:
                slots = properties.get("total_slots")
                slot_context = properties.get("default_generation_settings", {}).get("n_ctx")
                if (slots, slot_context) != (self.parallel_slots, context_size):
                    raise RuntimeError(f"Expected {self.parallel_slots} slots of {context_size} tokens; "
                                       f"server reports {slots} slots of {slot_context}")
                print(f"[model] Serving {slots} questions at once, {slot_context} tokens each.",
                      file=sys.stderr, flush=True)
            self.identity["chat_template_hash"] = digest(properties.get("chat_template"))
            self.identity["gpu_offload_evidence"] = offloads
            self.environment = None if cpu else subprocess.check_output(["nvidia-smi"], text=True)
            self.load_ms = (time.perf_counter() - started) * 1000
            print("[model] Running one-token warmup...", file=sys.stderr, flush=True)
            warmup = time.perf_counter()
            self.generate("Compute 1 + 1.", dict(config["generation"], max_tokens=1,
                                                seed=config["seed"]))
            self.warmup_ms = (time.perf_counter() - warmup) * 1000
            print(f"[model] Ready. Load={self.load_ms / 1000:.1f}s; "
                  f"warmup={self.warmup_ms / 1000:.1f}s.", file=sys.stderr, flush=True)
        except BaseException:
            self.close()
            raise

    def request(self, endpoint, payload=None, timeout=600):
        """Send authenticated JSON to the loopback server with a bounded request timeout."""
        import json
        request = urllib.request.Request(
            self.base_url + endpoint,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        with self.http.open(request, timeout=timeout) as response:
            return json.load(response)

    def count_tokens(self, text):
        """Ask the model tokenizer for text-token count without special tokens."""
        return len(self.request("/tokenize", {"content": text, "add_special": False})["tokens"])

    def generate(self, prompt, settings):
        """Request one chat completion and require actual backend input/output counters."""
        started = time.perf_counter()
        # max_tokens: null means no output cap: the server generates until the
        # model stops or the context window is full (finish_reason "length").
        payload = {k: v for k, v in settings.items() if not (k == "max_tokens" and v is None)}
        raw = self.request("/v1/chat/completions", {
            "messages": [{"role": "user", "content": prompt}],
            "cache_prompt": False, **payload,
        }, timeout=GENERATION_TIMEOUT_S)
        usage = raw.get("usage", {})
        if not all(isinstance(usage.get(key), int) for key in ("prompt_tokens", "completion_tokens")):
            raise RuntimeError("Backend did not return actual prompt/completion token counters")
        choice = raw["choices"][0]
        message = choice["message"]
        return GenerationRecord(
            message.get("content") or "", usage["prompt_tokens"], usage["completion_tokens"],
            (time.perf_counter() - started) * 1000, choice.get("finish_reason", "unknown"),
            {"raw_response": raw, "log_path": str(self.log_path)},
        )

    def close(self):
        """Terminate the owned server, kill it if needed, and close its log file."""
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
        if self.log_stream is not None:
            self.log_stream.close()
            self.log_stream = None


def make_solver(config):
    """Select the configured real llama.cpp backend or the fixture-only fake backend."""
    if config["model"]["backend"] == "fake":
        return FakeMathSolver()
    if config["model"]["backend"] == "llama_cpp":
        return LlamaCppMathSolver(config)
    raise ValueError("Unknown solver backend")
