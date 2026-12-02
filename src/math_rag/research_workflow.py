"""Command-line entry points for the saved-results research workflow."""
from pathlib import Path
import subprocess

from .config import project_path
from .io import digest, file_hash, read_json, read_jsonl, write_json

SYSTEMS = tuple(f"B{i}" for i in range(9))


def git_revision(root):
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _arguments(commands, name, description):
    return commands.add_parser(name, help=description, description=description)


def _path(command, *names, required=True):
    for name in names:
        command.add_argument(f"--{name}", type=project_path, required=required)


def _runs(command):
    command.add_argument("--run", action="append", required=True, metavar="LABEL=SYSTEM=DIRECTORY")
    _path(command, "records", "output")


def add_research_parser(commands):
    research = commands.add_parser("research", help="Prepare and analyze the retrieval and routing study")
    sub = research.add_subparsers(dest="research_command", required=True)

    sample = _arguments(sub, "sample-validation", "Create a fixed stratified development subset")
    _path(sample, "records", "output")
    sample.add_argument("--count", type=int, default=150)
    sample.add_argument("--seed", type=int, default=592)

    variants = _arguments(sub, "variant-templates", "Create human-review forms for missing-information variants")
    _path(variants, "records", "output")
    variants.add_argument("--split", choices=("train", "validation"), required=True)
    variants.add_argument("--count", type=int, default=200)
    variants.add_argument("--seed", type=int, default=592)

    review = _arguments(sub, "reviewed-variants", "Import reviewed variants and their original questions")
    _path(review, "records", "reviews", "output")
    review.add_argument("--split", choices=("train", "validation"), required=True)

    external = _arguments(sub, "prepare-external", "Normalize a pinned local SUM or GSM8K test file")
    _path(external, "input", "output")
    external.add_argument("--dataset", choices=("sum", "gsm8k"), required=True)
    external.add_argument("--revision", required=True)

    features = _arguments(sub, "router-features", "Materialize features from matching saved S0 and S1 runs")
    _path(features, "records", "base-run", "rag-run", "output")
    features.add_argument("--stage", choices=("a", "b"), required=True)

    fit = _arguments(sub, "fit-router", "Fit lightweight routing rules and classifiers from saved features")
    _path(fit, "train", "validation", "output")
    fit.add_argument("--stage", choices=("a", "b"), required=True)
    fit.add_argument("--seed", type=int, default=592)
    fit.add_argument("--min-class", type=int, default=5)
    fit.add_argument("--retrieval-penalty", type=float, default=.01)

    report = _arguments(sub, "report", "Compare matching completed runs and write tables of measured results")
    _runs(report)
    report.add_argument("--baseline", required=True)
    report.add_argument("--seed", type=int, default=592)
    report.add_argument("--figures", action="store_true")

    routers = _arguments(sub, "router-report", "Generate router validation tables and curves")
    routers.add_argument("--validation", type=project_path, action="append", required=True)
    _path(routers, "output")
    routers.add_argument("--figures", action="store_true")

    annotation = _arguments(sub, "annotation-pool", "Pool retrieved theorem IDs for human relevance judgments")
    _runs(annotation)
    _path(annotation, "corpus", required=False)
    annotation.add_argument("--count", type=int, default=75)
    annotation.add_argument("--seed", type=int, default=592)

    relevance = _arguments(sub, "relevance-report", "Report graded pooled retrieval relevance")
    _path(relevance, "annotations", "output")
    relevance.add_argument("--k", type=int, default=4)

    errors = _arguments(sub, "error-sample", "Sample saved validation errors for human review")
    _runs(errors)
    errors.add_argument("--baseline", required=True)
    errors.add_argument("--count", type=int, default=50)
    errors.add_argument("--seed", type=int, default=592)

    assessment = _arguments(sub, "assess-router-b", "Compare forced and deployed answerability decisions")
    _path(assessment, "records", "base-run", "rag-run", "policy-a", "policy-b", "output")

    selection = _arguments(sub, "freeze", "Freeze a validated retrieval choice and, optionally, fitted policies")
    _path(selection, "report", "output")
    _path(selection, "policy-a", "policy-b", required=False)
    selection.add_argument("--selection", required=True, help="Label of the chosen run in runs.json")
    return research


def _resolved_runs(specifications):
    result = []
    for spec in specifications:
        parts = spec.split("=", 2)
        if len(parts) != 3 or not all(parts):
            raise ValueError("Use --run LABEL=SYSTEM=DIRECTORY")
        label, system, path = parts
        result.append((label, system, project_path(path)))
    return result


def freeze(report_path, label, output, policy_a=None, policy_b=None):
    """Record a validation choice as a complete reusable YAML/JSON config."""
    result = read_json(report_path)
    if result["dataset"] != "PrimeIntellect/Hendrycks-Math" or result["split"] != ["validation"]:
        raise ValueError("Configuration may only be frozen from Hendrycks validation results")
    selected = result["runs"][label]
    config = selected["config"]
    if not config["retrieval"].get("method") or not selected["retrieval_identity"]:
        raise ValueError("Choose a completed optimized research retrieval condition")
    from .research_router import Policy

    paths = {"a": policy_a, "b": policy_b}
    policies = {}
    for stage, path in paths.items():
        if path is None:
            continue
        policy = Policy(path, stage)
        if policy.artifact["provenance"]["retrieval_identity"] != selected["retrieval_identity"]:
            raise ValueError(f"Router {stage.upper()} uses a different retrieval condition")
        if (policy.artifact["provenance"]["model_identity_hash"] != selected["model_identity_hash"]
                or policy.artifact["provenance"]["generation_config_hash"] != selected["generation_config_hash"]):
            raise ValueError(f"Router {stage.upper()} uses a different solver")
        config.setdefault("research_router", {})[f"{stage}_artifact"] = str(path)
        policies[stage] = policy.identity
    config["research_freeze"] = {
        "validation_report_sha256": file_hash(report_path), "selection": label,
        "retrieval_identity": selected["retrieval_identity"], "policies": policies,
        "conditions_hash": digest({k: config[k] for k in ("seed", "model", "generation", "retrieval")}),
        "model_identity_hash": selected["model_identity_hash"],
    }
    config["experiment"].update(limit=None, allow_heldout=False)
    if Path(output).exists():
        raise FileExistsError(f"Use a new frozen configuration path: {output}")
    write_json(output, config)
    return config["research_freeze"]


def check_freeze(config, systems, problems):
    if not any(s == "B1" or s in SYSTEMS[3:] or s == "S1" and config["retrieval"].get("method")
               for s in systems):
        return
    if all(p["split"] in {"train", "validation", "fixture"} for p in problems):
        return
    selection = config.get("research_freeze")
    if not selection:
        raise ValueError("Use a configuration frozen from a Hendrycks validation report for final evaluation")
    if selection["conditions_hash"] != digest({k: config[k] for k in ("seed", "model", "generation", "retrieval")}):
        raise ValueError("Frozen model, generation, or retrieval configuration has changed")


def run_research(args):
    from . import research_data as data
    from . import research_report as report
    from .research_router import Policy, train_policy

    command = args.research_command
    if command == "sample-validation":
        result = data.sample_validation(args.records, args.count, args.output, args.seed)
    elif command == "variant-templates":
        result = data.variant_templates(args.records, args.split, args.count, args.output, args.seed)
    elif command == "reviewed-variants":
        result = data.reviewed_variants(args.records, args.reviews, args.split, args.output)
    elif command == "prepare-external":
        result = data.prepare_external(args.input, {"sum": data.SUM, "gsm8k": data.GSM8K}[args.dataset],
                                       args.revision, args.output)
    elif command == "router-features":
        result = data.router_features(args.records, args.base_run, args.rag_run, args.stage, args.output)
    elif command == "fit-router":
        result = train_policy(read_jsonl(args.train), read_jsonl(args.validation), args.stage,
                              args.output, args.seed, args.min_class, args.retrieval_penalty)
    elif command == "report":
        result = report.report_runs(args.records, _resolved_runs(args.run), args.baseline,
                                    args.output, args.seed, args.figures)
    elif command == "router-report":
        result = report.policy_report(args.validation, args.output, args.figures)
    elif command == "annotation-pool":
        result = report.annotation_pool(args.records, _resolved_runs(args.run), args.output,
                                        args.count, args.seed, args.corpus)
    elif command == "relevance-report":
        result = report.relevance_metrics(args.annotations, args.output, args.k)
    elif command == "error-sample":
        result = report.error_sample(args.records, _resolved_runs(args.run), args.baseline,
                                     args.output, args.count, args.seed)
    elif command == "assess-router-b":
        result = report.assess_b(args.records, args.base_run, args.rag_run, Policy(args.policy_a, "a"),
                                 Policy(args.policy_b, "b"), args.output)
    elif command == "freeze":
        result = freeze(args.report, args.selection, args.output, args.policy_a, args.policy_b)
    else:
        raise ValueError(f"Unknown research operation: {command}")
    print(f"Saved {args.output}" + (f" ({result} records)" if isinstance(result, int) else ""))
