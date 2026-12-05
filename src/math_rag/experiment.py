"""Coordinate experiments, incremental result saving, and checked resumption.

Load selected questions and backends, save runtime and grading rows separately,
and retain configuration/data identity and per-session initialization records.
A session budget stops between answers; saved attempts are not regenerated.
"""
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import platform
import sys
import time
import uuid

from tqdm import tqdm

from .answers import grade_answer, require_grader_ready
from .config import PROJECT_ROOT, project_path
from .data import load_problems
from .instrumentation import GenerationCache
from .io import append_jsonl, digest, exclusive_lock, file_hash, read_json, read_jsonl, write_json
from .pipeline import ExperimentPipeline
from .router import Router
from .solver import make_solver


def environment():
    """Record Python, relevant package versions, Conda prefix, and Slurm job identity."""
    packages = {}
    for name in ("numpy", "scikit-learn", "datasets", "huggingface_hub", "math-verify",
                 "sympy", "antlr4-python3-runtime", "latex2sympy2_extended",
                 "sentence-transformers", "faiss-cpu", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "packages": packages}


def evaluate(runtime, problem):
    """Grade a saved completed response; retain runtime errors and truncations as ungraded."""
    if runtime["error_type"]:
        score = {"correct": None, "scoring_success": False, "scoring_mode": "ungraded",
                 "scoring_error": "runtime_error"}
    elif runtime.get("action") == "ASK":
        score = {"correct": False if problem.get("answerable", True) else None,
                 "scoring_success": False, "scoring_mode": "abstained", "scoring_error": None}
    elif not problem.get("answerable", True):
        score = {"correct": None, "scoring_success": False,
                 "scoring_mode": "answer_to_unanswerable", "scoring_error": None}
    elif problem["gold_answer"] is None:
        score = {"correct": None, "scoring_success": False,
                 "scoring_mode": "no_gold_answer", "scoring_error": None}
    elif runtime["finish_reason"] != "stop":
        score = {"correct": None, "scoring_success": False, "scoring_mode": "ungraded",
                 "scoring_error": "truncated_or_incomplete_generation"}
    else:
        score = grade_answer(runtime["parsed_answer"], problem["gold_answer"])
    if runtime.get("action") == "ASK" and problem.get("gold_answer") is not None \
            and problem.get("answerable", True) and runtime["finish_reason"] == "stop":
        attempts = runtime.get("branch_attempts", {})
        branch = attempts.get("rag", attempts.get("base", {}))
        score["counterfactual_correct"] = grade_answer(
            branch.get("parsed_answer"), problem["gold_answer"])["correct"]
    return {"run_id": runtime["run_id"], "example_id": runtime["example_id"],
            "system": runtime["system"], "run_config_hash": runtime["run_config_hash"],
            "gold_answer": problem["gold_answer"], "subject": problem.get("subject"),
            "difficulty": problem.get("difficulty"), **score}


def run_experiment(config, systems, output=None, resume=False, time_budget_minutes=None):
    """Validate the session budget and lock the output directory before running or resuming."""
    if time_budget_minutes is not None and time_budget_minutes <= 0:
        raise ValueError("Time budget must be positive")
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = PROJECT_ROOT / "artifacts/runs" / (stamp + "-" + uuid.uuid4().hex[:8])
    output = project_path(output)
    with exclusive_lock(output / ".run.lock"):
        return _run_experiment(config, systems, output, resume, time_budget_minutes)


def _run_experiment(config, systems, output, resume, time_budget_minutes):
    """Run selected question/system pairs and incrementally save runtime and grading rows.

    Validate resume provenance, skip all saved attempts, and load only required
    backends. Session budgets stop between answers, and solver cleanup runs even
    on failure. Failed saved attempts are retained rather than silently retried.
    """
    session_started = time.monotonic()
    records_path = project_path(config["data"]["records"])
    problems = load_problems(records_path, config["experiment"]["limit"])
    if not problems:
        raise RuntimeError("No problems selected")
    from .research_workflow import check_freeze
    check_freeze(config, systems, problems)
    external = {"HuggingFaceH4/MATH-500", "Ayushnangia/unanswerable-math-question", "openai/gsm8k"}
    if any(p["source"] in external for p in problems):
        if not config["experiment"].get("allow_heldout") or len(systems) != 1:
            raise RuntimeError("External benchmarks are reserved. Freeze settings and use "
                               "run --allow-heldout with one system for final evaluation")
    config_hash = digest({"config": config, "data_sha256": file_hash(records_path)})
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    completed = set()
    runtime_rows = []
    old = None
    current_environment = environment()
    stop_on_error = config["experiment"].get("stop_on_runtime_error", False)
    expected_keys = {(p["example_id"], s) for p in problems for s in systems}
    if manifest_path.exists():
        if not resume:
            raise FileExistsError(
                f"Output run already exists: {output}. Existing results are preserved. "
                "Use --resume to skip already saved answers, or a new --output-dir "
                "to perform a fresh run."
            )
        old = read_json(manifest_path)
        if old["run_config_hash"] != config_hash or old["systems"] != systems:
            raise RuntimeError("Resume configuration/data differ from the original run")
        run_id = old["run_id"]
        runtime_rows = read_jsonl(output / "runtime.jsonl") if (output / "runtime.jsonl").exists() else []
        eval_rows = read_jsonl(output / "evaluation.jsonl") if (output / "evaluation.jsonl").exists() else []
        previous_packages = old.get("environment", {}).get("packages", {})
        # Check before recovering a missing score: otherwise a changed grader
        # can append a new decision before the resume is rejected.
        for package in ("math-verify", "sympy", "antlr4-python3-runtime", "latex2sympy2_extended"):
            if package in previous_packages and previous_packages[package] != current_environment["packages"][package]:
                raise RuntimeError(f"Grader dependency changed while resuming: {package}")
        scored = set()
        lookup = {p["example_id"]: p for p in problems}
        runtime_keys = {(r["example_id"], r["system"]) for r in runtime_rows}
        for row in eval_rows:
            key = row["example_id"], row["system"]
            if key in scored or key not in expected_keys or key not in runtime_keys:
                raise RuntimeError("Duplicate or unexpected saved evaluation pair")
            if row["run_id"] != run_id or row["run_config_hash"] != config_hash or \
                    row["gold_answer"] != lookup[row["example_id"]]["gold_answer"]:
                raise RuntimeError("Saved evaluation provenance differs from this run")
            scored.add(key)
        # Recover a runtime record written just before a crash during grading.
        for row in runtime_rows:
            key = row["example_id"], row["system"]
            if key in completed or key not in expected_keys:
                raise RuntimeError("Duplicate or unexpected saved question/system pair")
            if row["run_id"] != run_id or row["run_config_hash"] != config_hash or \
                    row["question_hash"] != lookup[row["example_id"]]["question_hash"]:
                raise RuntimeError("Saved answer provenance differs from this run")
            if stop_on_error and row["error_type"]:
                raise RuntimeError(
                    f"Saved runtime error in {row['system']} for {row['example_id']}: "
                    f"{row['error_type']}: {row.get('error_message')}. Inspect {output / 'runtime.jsonl'}."
                )
            completed.add(key)
        # Validate every saved row before appending any recovery records.
        for row in runtime_rows:
            if (row["example_id"], row["system"]) not in scored:
                append_jsonl(output / "evaluation.jsonl", evaluate(row, lookup[row["example_id"]]))
        if completed == expected_keys:
            # A job may finish the final append and die before finalizing the
            # manifest. Repair its completion status without starting inference.
            old.update(status="completed", completed_answers=len(completed),
                       expected_answers=len(expected_keys),
                       runtime_errors=sum(bool(r["error_type"]) for r in runtime_rows),
                       parse_failures=sum(not r["parse_success"] for r in runtime_rows),
                       truncated_generations=sum(r["finish_reason"] == "length" for r in runtime_rows))
            old.pop("error", None)
            write_json(manifest_path, old)
            print(f"All {len(completed)} answers are already saved. No inference started. "
                  f"Results: {output}", flush=True)
            return output
    elif any(path.name != ".run.lock" for path in output.iterdir()):
        raise FileExistsError("Output directory is nonempty and has no matching run manifest")
    manifest = dict(old or {}, run_id=run_id, run_config_hash=config_hash, config=config,
                    systems=systems, status="initializing", problem_count=len(problems),
                    environment=(old or {}).get("environment", current_environment))
    if config["retrieval"].get("method") or any(s.startswith("B") for s in systems):
        from .research_workflow import git_revision
        manifest.setdefault("git_commit", git_revision(PROJECT_ROOT))
        manifest.setdefault("dataset_revisions", sorted({(p["source"], p["source_revision"])
                                                         for p in problems}))
    manifest.setdefault("sessions", [])
    session_number = len(manifest["sessions"]) + 1
    session = {"session": session_number, "environment": current_environment,
               "started_utc": datetime.now(timezone.utc).isoformat(),
               "completed_at_start": len(completed), "time_budget_minutes": time_budget_minutes}
    manifest["sessions"].append(session)
    write_json(manifest_path, manifest)
    solver = None
    try:
        print(f"[startup] Selected {len(problems)} questions; systems={','.join(systems)}. "
              f"Results: {output}", file=sys.stderr, flush=True)
        print("[startup] Checking math grader...", file=sys.stderr, flush=True)
        require_grader_ready()
        retrieval = config["retrieval"]
        if any(system not in ("S0", "B0", "B1", "B2") for system in systems) and (
                retrieval.get("method") == "R4" or retrieval.get("method") == "R6"
                and retrieval.get("reranker", {}).get("enabled")):
            from .retrieval_methods import local_reranker
            local_reranker(retrieval.get("reranker", {}))
        print(f"[startup] Loading {config['model']['name']} "
              f"with backend={config['model']['backend']}...", file=sys.stderr, flush=True)
        solver = make_solver(config)
        backend = {
            "identity": solver.identity, "model_load_ms": solver.load_ms,
            "warmup_ms": solver.warmup_ms, "gpu_environment": getattr(solver, "environment", None),
            "version_output": getattr(solver, "version_output", None),
        }
        # Slots change throughput and per-question timing, not the answer settings.
        workers = getattr(solver, "parallel_slots", 1)
        backend["parallel_slots"] = session["parallel_slots"] = workers
        session_backend = f"backend-session-{session_number:03d}.json"
        write_json(output / session_backend, backend)
        session["backend_file"] = session_backend
        write_json(manifest_path, manifest)
        previous_identities = {r["model_identity_hash"] for r in runtime_rows}
        if previous_identities and previous_identities != {digest(solver.identity)}:
            detail = ""
            if (output / "backend.json").exists():
                previous = read_json(output / "backend.json")["identity"]
                changes = {key: {"previous": previous.get(key), "current": solver.identity.get(key)}
                           for key in previous.keys() | solver.identity.keys()
                           if previous.get(key) != solver.identity.get(key)}
                detail = f" Changed fields: {changes}."
            raise RuntimeError("Model/backend identity changed; choose a separate run directory."
                               + detail + f" Current backend saved to {output / session_backend}")
        if any(s in systems for s in ("S1", "S2", "B2", "B3", "B4", "B5", "B6", "B7", "B8")):
            print("[startup] Loading local retrieval index and encoder...",
                  file=sys.stderr, flush=True)
        from .retrieval_methods import make_retriever
        retrieval_systems = {"S1", "S2", "B3", "B4", "B5", "B6", "B7", "B8"}
        retrieval_config = config["retrieval"]
        retriever = make_retriever(retrieval_config) if retrieval_systems.intersection(systems) else None
        if any(s in {"B3", "B4", "B5", "B6", "B7", "B8"} for s in systems) and not getattr(
                retriever, "method", None):
            raise ValueError("Optimized systems require an explicit retrieval.method")
        if "S2" in systems:
            print("[startup] Loading fitted router...", file=sys.stderr, flush=True)
        router = Router(project_path(config["router"]["artifact"]), config) if "S2" in systems else None
        cache = GenerationCache(project_path(config["experiment"]["cache_dir"]))
        pipeline = ExperimentPipeline(config, solver, cache, retriever, router)
        baseline_index = None
        if "B2" in systems:
            baseline = {k: v for k, v in retrieval_config.items() if k not in
                        {"method", "layout", "attach_proofs", "relevance"}}
            baseline["index_dir"] = baseline.get("baseline_index_dir", baseline["index_dir"])
            dense = make_retriever(baseline)
            baseline_index = dense.index_hash
            pipeline.baseline_pipeline = ExperimentPipeline(config, solver, cache, dense)
        research_run = bool(getattr(retriever, "method", None)) or any(s.startswith("B") for s in systems)
        if research_run:
            from .research_router import Policy, required_policies
            required = required_policies(systems)
            pipeline.policies = {
                stage: Policy(project_path(config["research_router"][f"{stage}_artifact"]), stage)
                for stage in required
            }
            policy_identity = {stage: policy.identity for stage, policy in pipeline.policies.items()}
            for policy in pipeline.policies.values():
                policy.check(pipeline.model_hash, pipeline.generation_hash,
                             getattr(retriever, "identity", None))
            session["research_policy_hashes"] = policy_identity
            session["research_retrieval_hash"] = getattr(retriever, "identity", None)
            session["baseline_index_hash"] = baseline_index
            frozen = config.get("research_freeze")
            if frozen and (frozen["model_identity_hash"] != pipeline.model_hash
                           or any(frozen["policies"].get(k) != v for k, v in policy_identity.items())
                           or session["research_retrieval_hash"] is not None
                           and frozen["retrieval_identity"] != session["research_retrieval_hash"]):
                raise ValueError("Frozen solver, policy, or index contents have changed")
            previous = manifest["sessions"][:-1]
            for saved in previous:
                if "research_policy_hashes" in saved and (
                        saved["research_policy_hashes"] != policy_identity or
                        saved["research_retrieval_hash"] != session["research_retrieval_hash"] or
                        saved.get("baseline_index_hash") != baseline_index):
                    raise RuntimeError("Policy or retrieval identity changed since the original run")
            write_json(manifest_path, manifest)
        if not (output / "backend.json").exists():
            write_json(output / "backend.json", backend)
        selected = {(p["example_id"], system) for p in problems for system in systems}
        finished_count = len(completed & selected)
        print("[startup] Ready. Progress advances after each answer is saved and graded.",
              file=sys.stderr, flush=True)
        with tqdm(total=len(selected), initial=finished_count,
                  desc=f"{config['model']['name']} {','.join(systems)}",
                  unit="answer", dynamic_ncols=True,
                  disable=not sys.stderr.isatty()) as progress:
            pending = [(index, problem, system) for index, problem in enumerate(problems, 1)
                       for system in systems if (problem["example_id"], system) not in completed]

            def budget_spent():
                return (time_budget_minutes is not None
                        and time.monotonic() - session_started >= time_budget_minutes * 60)

            def save(problem, system, runtime):
                # Saving and grading stay on the main thread: Math-Verify's
                # timeouts rely on signals, which only work there.
                nonlocal finished_count
                append_jsonl(output / "runtime.jsonl", runtime)
                append_jsonl(output / "evaluation.jsonl", evaluate(runtime, problem))
                if stop_on_error and runtime["error_type"]:
                    raise RuntimeError(
                        f"{system} failed for {problem['example_id']}: "
                        f"{runtime['error_type']}: {runtime['error_message']}. "
                        f"Inspect {output / 'runtime.jsonl'}."
                    )
                finished_count += 1
                progress.update(1)
                message = (f"[{finished_count}/{len(selected)}] {system} "
                           f"{problem['example_id']}: {runtime['parsed_answer']} "
                           f"output_tokens={runtime['llm_output_tokens']} "
                           f"elapsed={runtime['total_end_to_end_ms'] / 1000:.1f}s "
                           f"finish={runtime['finish_reason']} "
                           f"parse_success={runtime['parse_success']} "
                           f"cache_hit={runtime['cache_hit']} error={runtime['error_type']}")
                if runtime.get("ask_message"):
                    message += " ASK=" + " ".join(runtime["ask_message"].split())
                progress.write(message, file=sys.stdout)
                sys.stdout.flush()
                progress.set_postfix(system=system, stage="saved", refresh=True)

            if workers == 1:
                for index, problem, system in pending:
                    if budget_spent():
                        break
                    progress.set_postfix(system=system, question=f"{index}/{len(problems)}",
                                         stage="solving", refresh=True)
                    save(problem, system, pipeline.answer(problem, system, run_id, config_hash))
            else:
                _answer_in_parallel(pipeline, pending, workers, run_id, config_hash,
                                    budget_spent, save, progress)
        manifest = read_json(manifest_path)
        saved_rows = read_jsonl(output / "runtime.jsonl") if (output / "runtime.jsonl").exists() else []
        manifest["completed_answers"] = len(saved_rows)
        manifest["expected_answers"] = len(selected)
        manifest["status"] = "completed" if len(saved_rows) == len(selected) else "partial"
        manifest.pop("error", None)
        manifest["sessions"][-1].update(
            finished_utc=datetime.now(timezone.utc).isoformat(),
            session_wall_ms=(time.monotonic() - session_started) * 1000,
            completed_at_end=len(saved_rows))
        manifest["runtime_errors"] = sum(bool(r["error_type"]) for r in saved_rows)
        manifest["parse_failures"] = sum(not r["parse_success"] for r in saved_rows)
        manifest["truncated_generations"] = sum(r["finish_reason"] == "length" for r in saved_rows)
        write_json(manifest_path, manifest)
        print(f"[finished] Status: {manifest['status']}; answers: {len(saved_rows)}/{len(selected)}; "
              f"runtime errors: {manifest['runtime_errors']}; "
              f"parse failures: {manifest['parse_failures']}; "
              f"truncated generations: {manifest['truncated_generations']}. Results: {output}",
              file=sys.stderr, flush=True)
    except BaseException as error:
        manifest = read_json(manifest_path)
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(manifest_path, manifest)
        raise
    finally:
        if solver is not None:
            solver.close()
    return output


def _answer_in_parallel(pipeline, pending, workers, run_id, config_hash, budget_spent, save, progress):
    """Keep up to `workers` questions in flight and save each answer as it finishes.

    New questions stop starting once the time budget is spent; questions already
    in flight are allowed to finish and are saved. Answers finishing together are
    saved in question order.
    """
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    queue = iter(pending)
    running = {}
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="solver")
    try:
        while True:
            while len(running) < workers and not budget_spent():
                item = next(queue, None)
                if item is None:
                    break
                _, problem, system = item
                running[pool.submit(pipeline.answer, problem, system, run_id, config_hash)] = item
            if not running:
                break
            progress.set_postfix(stage=f"solving {len(running)} at once", refresh=True)
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda f: running[f][0]):
                _, problem, system = running.pop(future)
                save(problem, system, future.result())
    finally:
        # On an error, don't wait for questions still in flight: closing the
        # solver afterwards ends their requests.
        pool.shutdown(wait=not running, cancel_futures=True)


def export_evaluation(run_directory, output):
    """Join existing runtime/scoring records and export tables without regrading answers."""
    import pandas as pd

    run_directory, output = Path(run_directory), Path(output)
    runtime = read_jsonl(run_directory / "runtime.jsonl")
    scored = {(r["run_id"], r["example_id"], r["system"], r["run_config_hash"]): r
              for r in read_jsonl(run_directory / "evaluation.jsonl")}
    rows = []
    for row in runtime:
        key = tuple(row[k] for k in ("run_id", "example_id", "system", "run_config_hash"))
        if key not in scored:
            raise RuntimeError(f"Missing evaluation row: {key}")
        rows.append(dict(row, **scored[key]))
    output.mkdir(parents=True, exist_ok=True)
    from .io import write_jsonl
    write_jsonl(output / "evaluation.jsonl", rows)
    # Nested metadata remains JSON in CSV; Parquet retains the principal flat fields.
    flat = [{k: v for k, v in r.items() if k not in ("generation_metadata", "generation_settings")}
            for r in rows]
    pd.DataFrame(flat).to_csv(output / "evaluation.csv", index=False)
    pd.DataFrame(flat).to_parquet(output / "evaluation.parquet", index=False)
    return output
