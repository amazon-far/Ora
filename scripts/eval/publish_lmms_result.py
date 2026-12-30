"""Publish stable automation output from an lmms-eval results file."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from scripts.eval.eval_io import write_json_atomic

SCHEMA = "ora.lmms_eval.result.v1"


def _finite_number(value: Any) -> int | float | None:
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    return None


def _flatten_numeric(value: Any, prefix: str) -> dict[str, int | float]:
    scalar = _finite_number(value)
    if scalar is not None:
        return {prefix: scalar}
    if not isinstance(value, dict):
        return {}
    flattened: dict[str, int | float] = {}
    for key, nested in sorted(value.items()):
        flattened.update(_flatten_numeric(nested, f"{prefix}/{key}"))
    return flattened


def normalize_metrics(results: dict, higher_is_better: dict, expected_tasks: set[str]) -> dict[str, int | float]:
    """Select declared benchmark metrics and flatten finite numeric leaves."""
    normalized: dict[str, int | float] = {}
    tasks_with_metrics: set[str] = set()
    for task, declarations in sorted(higher_is_better.items()):
        task_results = results.get(task)
        if not isinstance(task_results, dict) or not isinstance(declarations, dict) or not declarations:
            continue
        task_has_metric = False
        for metric in sorted(declarations):
            matches = [(key, value) for key, value in task_results.items() if key.split(",", maxsplit=1)[0] == metric]
            metric_values: dict[str, int | float] = {}
            for key, value in matches:
                filter_name = key.split(",", maxsplit=1)[1] if "," in key else ""
                prefix = f"{task}/{metric}"
                if filter_name and filter_name != "none":
                    prefix = f"{prefix}/{filter_name}"
                metric_values.update(_flatten_numeric(value, prefix))
            if not metric_values:
                continue
            task_has_metric = True
            for flat_key, scalar in metric_values.items():
                if flat_key in normalized:
                    raise ValueError(f"duplicate normalized metric: {flat_key}")
                normalized[flat_key] = scalar
        if task_has_metric:
            tasks_with_metrics.add(task)
    missing = expected_tasks - tasks_with_metrics
    if missing:
        raise ValueError(f"lmms-eval tasks have no declared finite numeric metric: {sorted(missing)}")
    return normalized


def _resolved_leaf_tasks(raw: dict, requested: list[str]) -> set[str]:
    resolved = raw.get("config", {}).get("resolved_cli_args", {}).get("tasks")
    if not isinstance(resolved, str) or not resolved:
        raise ValueError("lmms-eval results do not declare resolved tasks")
    groups = raw.get("group_subtasks", {})
    pending = [task.strip() for task in resolved.split(",") if task.strip()]
    if set(pending) != set(requested):
        raise ValueError(f"Resolved tasks differ from requested tasks: {pending!r} != {requested!r}")
    leaves: set[str] = set()
    while pending:
        task = pending.pop()
        subtasks = groups.get(task, [])
        if subtasks:
            pending.extend(subtasks)
        else:
            leaves.add(task)
    return leaves


def validate_sample_counts(
    sample_counts: dict,
    expected_tasks: set[str],
    *,
    allow_partial: bool,
    limit: int | float | None = None,
    offset: int = 0,
    sample_files: dict[str, Path] | None = None,
) -> dict:
    """Verify each split's requested document range and report the number actually scored."""
    if not sample_counts:
        raise ValueError("lmms-eval results contain no sample counts")
    if type(offset) is not int or offset < 0:
        raise ValueError(f"lmms-eval offset must be a nonnegative integer, got {offset!r}")
    if limit is not None and (_finite_number(limit) is None or limit <= 0 or (limit >= 1 and limit != int(limit))):
        raise ValueError(f"Invalid lmms-eval sample limit: {limit!r}")
    if (limit is not None or offset != 0) != allow_partial:
        raise ValueError("Partial evaluation settings differ between launcher and resolved lmms-eval arguments")
    if set(sample_counts) != expected_tasks:
        raise ValueError(
            "sample-count tasks differ from resolved tasks: "
            f"counts={sorted(sample_counts)}, expected={sorted(expected_tasks)}"
        )
    verified = {}
    for task, counts in sample_counts.items():
        if not isinstance(counts, dict):
            raise TypeError(f"sample counts for {task} must be a mapping")
        original = counts.get("original")
        effective = counts.get("effective")
        if type(original) is not int or type(effective) is not int:
            raise TypeError(f"sample counts for {task} must be integers")
        if original <= 0 or effective <= 0 or effective > original:
            raise ValueError(f"invalid sample counts for {task}: {effective}/{original}")
        # get_sample_size in the pinned lmms-eval rounds fractional limits up before applying the offset.
        requested = original
        if limit is not None:
            requested = math.ceil(original * limit) if limit < 1 else int(limit)
        expected = min(original - offset, requested)
        if expected <= 0:
            raise ValueError(f"No documents remaining for {task} after offset {offset}")
        if sample_files is not None:
            remaining = set(range(offset, offset + expected))
            with sample_files[task].open() as stream:
                for line in stream:
                    doc_id = json.loads(line)["doc_id"]
                    if type(doc_id) is not int or doc_id not in remaining:
                        raise ValueError(f"Duplicate or unexpected {task} sample ID: {doc_id!r}")
                    remaining.remove(doc_id)
            if remaining:
                raise ValueError(f"Missing {len(remaining)} requested {task} samples")
        # The pinned evaluator's raw effective count ignores offset. Accept its overcount only
        # when the current run's per-example log verified the exact IDs up to the end of the split.
        if effective != expected and not (sample_files is not None and effective == min(original, requested)):
            raise ValueError(f"Expected {expected} samples for {task}, got {effective}")
        verified[task] = {"original": original, "effective": expected}
    return verified


def _validate_finite_json(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite JSON number at {path}")
    if isinstance(value, dict):
        for key, nested in value.items():
            _validate_finite_json(nested, f"{path}.{key}")
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            _validate_finite_json(nested, f"{path}[{index}]")


def _relative_artifact(path: Path, output_dir: Path) -> str:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(output_dir):
        raise ValueError(f"artifact must stay within output directory: {path}")
    return resolved.relative_to(output_dir).as_posix()


def publish(
    *,
    results_file: Path,
    output_dir: Path,
    backend: str,
    checkpoint: Path,
    model_name: str,
    tasks: str,
    server_log: Path,
    lmms_log: Path,
    allow_partial: bool = False,
) -> Path:
    """Normalize one completed lmms result and publish ``result.json`` atomically."""
    output_dir = output_dir.resolve(strict=True)
    results_file = results_file.resolve(strict=True)
    if not results_file.is_relative_to(output_dir):
        raise ValueError("results file must stay within output directory")
    raw = json.loads(
        results_file.read_text(),
        parse_constant=lambda constant: (_ for _ in ()).throw(ValueError(f"invalid JSON number: {constant}")),
    )
    _validate_finite_json(raw)
    requested_tasks = [task.strip() for task in tasks.split(",") if task.strip()]
    expected_tasks = _resolved_leaf_tasks(raw, requested_tasks)
    metrics = normalize_metrics(raw.get("results", {}), raw.get("higher_is_better", {}), expected_tasks)
    resolved_cli_args = raw.get("config", {}).get("resolved_cli_args", {})
    limit = resolved_cli_args.get("limit")
    offset = resolved_cli_args.get("offset", 0)
    sample_files = None
    if resolved_cli_args.get("log_samples"):
        prefix = results_file.name.removesuffix("_results.json")
        sample_files = {task: results_file.with_name(f"{prefix}_samples_{task}.jsonl") for task in expected_tasks}
        for path in sample_files.values():
            _relative_artifact(path, output_dir)
    sample_counts = validate_sample_counts(
        raw.get("n-samples", {}),
        expected_tasks,
        allow_partial=allow_partial,
        limit=limit,
        offset=offset,
        sample_files=sample_files,
    )

    raw_dir = output_dir / "raw"
    if raw_dir.is_symlink():
        raise ValueError("raw artifact directory must not be a symlink")
    raw_dir.mkdir(exist_ok=True)
    if not raw_dir.resolve(strict=True).is_relative_to(output_dir):
        raise ValueError("raw artifact directory must stay within output directory")
    raw_result = raw_dir / "lmms_results.json"
    artifacts = [
        "raw/lmms_results.json",
        _relative_artifact(server_log, output_dir),
        _relative_artifact(lmms_log, output_dir),
    ]
    write_json_atomic(raw_result, raw)

    result = {
        "schema": SCHEMA,
        "status": "complete",
        "backend": backend,
        "checkpoint": str(checkpoint.resolve(strict=True)),
        "model_name": model_name,
        "tasks": requested_tasks,
        "partial": allow_partial,
        "limit": limit,
        "offset": offset,
        "metrics": metrics,
        "sample_counts": sample_counts,
        "throughput": raw.get("throughput", {}),
        "usage": raw.get("usage", {}),
        "provenance": {
            "git_hash": raw.get("git_hash"),
            "git_branch": raw.get("git_branch"),
            "lmms_eval_version": raw.get("lmms_eval_version"),
            "task_hashes": raw.get("task_hashes", {}),
        },
        "artifacts": artifacts,
    }
    _validate_finite_json(result)
    destination = output_dir / "result.json"
    write_json_atomic(destination, result)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("sglang", "vllm"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--lmms-log", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    print(
        publish(
            results_file=args.results_file,
            output_dir=args.output_dir,
            backend=args.backend,
            checkpoint=args.checkpoint,
            model_name=args.model_name,
            tasks=args.tasks,
            server_log=args.server_log,
            lmms_log=args.lmms_log,
            allow_partial=args.allow_partial,
        )
    )


if __name__ == "__main__":
    main()
