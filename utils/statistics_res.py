#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pvariance
from typing import Dict, Iterable, List


DEFAULT_RESULTS_ROOT = Path(
	"/mnt/project_ai4edu/yubin/workspace/starVLA-v2.1/results/wct/wct_GR00T_bridge_qwen3-4b-select26d5k_randomb"
)


@dataclass(frozen=True)
class EvalRecord:
	task: str
	final_acc: float


@dataclass(frozen=True)
class ValueStats:
	n: int
	mean: float
	min: float
	max: float
	var: float
	span: float


def iter_jsonl(path: Path) -> Iterable[dict]:
	# Some SimplerEnv result files are JSON streams (pretty-printed objects
	# concatenated one after another) instead of strict one-line JSONL.
	text = path.read_text(encoding="utf-8")
	decoder = json.JSONDecoder()
	idx = 0
	n = len(text)
	record_i = 0

	while idx < n:
		while idx < n and text[idx].isspace():
			idx += 1
		if idx >= n:
			break
		try:
			obj, end = decoder.raw_decode(text, idx)
		except json.JSONDecodeError as e:
			raise RuntimeError(
				f"Invalid JSON stream near char {idx} in {path}: {e}"
			) from e
		record_i += 1
		if not isinstance(obj, dict):
			raise RuntimeError(f"Record #{record_i} in {path} is not a JSON object")
		yield obj
		idx = end


def parse_step_from_name(path: Path) -> int | None:
	m = re.search(r"steps_(\d+)", path.name)
	return int(m.group(1)) if m else None


def list_checkpoint_result_files(checkpoints_dir: Path) -> List[Path]:
	if not checkpoints_dir.exists():
		raise RuntimeError(f"Checkpoints directory not found: {checkpoints_dir}")

	files = sorted(checkpoints_dir.glob("*.jsonl"))
	files = [p for p in files if p.name.endswith(".final_acc.jsonl")]
	if not files:
		raise RuntimeError(f"No *.final_acc.jsonl files found in {checkpoints_dir}")

	return sorted(files, key=lambda p: (parse_step_from_name(p) is None, parse_step_from_name(p) or 0, p.name))


def load_eval_records(path: Path) -> List[EvalRecord]:
	records: List[EvalRecord] = []
	for row in iter_jsonl(path):
		if "final_acc" not in row or "env_name" not in row:
			continue
		records.append(EvalRecord(task=str(row["env_name"]), final_acc=float(row["final_acc"])))
	return records


def compute_stats(values: List[float]) -> ValueStats:
	if not values:
		raise RuntimeError("Cannot compute stats on empty values")
	v_min = min(values)
	v_max = max(values)
	return ValueStats(
		n=len(values),
		mean=float(mean(values)),
		min=float(v_min),
		max=float(v_max),
		var=float(pvariance(values)),
		span=float(v_max - v_min),
	)


def summarize_by_task(records: List[EvalRecord]) -> Dict[str, ValueStats]:
	per_task: Dict[str, List[float]] = {}
	for r in records:
		per_task.setdefault(r.task, []).append(r.final_acc)
	return {task: compute_stats(values) for task, values in per_task.items()}


def print_checkpoint_summary(file_path: Path, records: List[EvalRecord]) -> None:
	step = parse_step_from_name(file_path)
	step_text = str(step) if step is not None else "unknown"
	print(f"\n=== Checkpoint: {file_path.name} (step={step_text}) ===")

	if not records:
		print("No valid SimplerEnv records found (need env_name + final_acc).")
		return

	task_stats = summarize_by_task(records)
	all_values = [r.final_acc for r in records]
	task_means = [s.mean for s in task_stats.values()]

	overall_all = compute_stats(all_values)
	overall_task_mean = compute_stats(task_means)

	print(
		"Overall(all eval rows): "
		f"n={overall_all.n}, mean={overall_all.mean:.6f}, "
		f"range=[{overall_all.min:.6f}, {overall_all.max:.6f}], "
		f"span={overall_all.span:.6f}, var={overall_all.var:.6f}"
	)
	print(
		"Overall(task means):   "
		f"n={overall_task_mean.n}, mean={overall_task_mean.mean:.6f}, "
		f"range=[{overall_task_mean.min:.6f}, {overall_task_mean.max:.6f}], "
		f"span={overall_task_mean.span:.6f}, var={overall_task_mean.var:.6f}"
	)

	print("Task breakdown:")
	for task in sorted(task_stats.keys()):
		s = task_stats[task]
		print(
			f"  - {task}: "
			f"n={s.n}, mean={s.mean:.6f}, "
			f"range=[{s.min:.6f}, {s.max:.6f}], "
			f"span={s.span:.6f}, var={s.var:.6f}"
		)


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(
		description="Summarize SimplerEnv jsonl results under checkpoints by checkpoint/task"
	)
	p.add_argument(
		"--results-root",
		type=Path,
		default=DEFAULT_RESULTS_ROOT,
		help="Root results directory that contains checkpoints/",
	)
	return p.parse_args()


def main() -> None:
	args = parse_args()
	checkpoints_dir = args.results_root / "checkpoints"
	files = list_checkpoint_result_files(checkpoints_dir)

	print("===================================================")
	print(f"Results root: {args.results_root}")
	print(f"Checkpoints dir: {checkpoints_dir}")
	print(f"Found checkpoint result files: {len(files)}")

	for fp in files:
		records = load_eval_records(fp)
		print_checkpoint_summary(fp, records)


if __name__ == "__main__":
	main()

