#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np


Sequence = Tuple[int, ...]


def iter_jsonl(path: Path) -> Iterable[dict]:
	with path.open("r", encoding="utf-8") as f:
		for i, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			try:
				yield json.loads(line)
			except json.JSONDecodeError as e:
				raise RuntimeError(f"Invalid jsonl at line {i} in {path}: {e}") from e


def parse_sequence_field(row: dict, line_no: int) -> Sequence:
	if "primitive_sequence" not in row:
		raise RuntimeError(f"Missing primitive_sequence at line {line_no}")
	seq = row["primitive_sequence"]
	if not isinstance(seq, list):
		raise RuntimeError(f"primitive_sequence must be list at line {line_no}")
	return tuple(int(x) for x in seq)


def collect_sequence_counter(input_jsonl: Path) -> tuple[Counter[Sequence], int]:
	sequence_counter: Counter[Sequence] = Counter()
	n_rows = 0
	for line_no, row in enumerate(iter_jsonl(input_jsonl), start=1):
		seq = parse_sequence_field(row, line_no)
		sequence_counter[seq] += 1
		n_rows += 1
	if n_rows == 0:
		raise RuntimeError(f"No valid rows found in {input_jsonl}")
	return sequence_counter, n_rows


def plot_sequence_distribution_full(counter: Counter[Sequence], output_dir: Path) -> Path:
	sorted_items = counter.most_common()
	vals = [v for _, v in sorted_items]
	fig_width = max(20, len(vals) * 0.15)
	fig, ax = plt.subplots(figsize=(fig_width, 8))

	x = np.arange(len(vals))
	ax.bar(x, vals, color="darkorange", width=0.8)
	ax.set_xticks([])
	ax.set_ylabel("#selected episodes")
	ax.set_title("Selected Episode Primitive-Sequence Distribution")
	ax.set_xlim(-0.5, len(vals) - 0.5)
	ax.margins(x=0)

	fig.subplots_adjust(left=0.04, right=0.995, bottom=0.10, top=0.92)
	out_path = output_dir / "selected_sequence_distribution_full.png"
	fig.savefig(out_path, dpi=160, bbox_inches="tight")
	plt.close(fig)
	return out_path


def save_summary(counter: Counter[Sequence], n_rows: int, output_dir: Path, top_k: int) -> Path:
	freq = np.asarray(list(counter.values()), dtype=np.int64)
	summary = {
		"selected_total": int(n_rows),
		"unique_sequence_count": int(len(counter)),
		"samples_per_sequence": {
			"min": int(freq.min()) if freq.size else 0,
			"max": int(freq.max()) if freq.size else 0,
			"median": float(np.median(freq)) if freq.size else 0.0,
			"mean": float(freq.mean()) if freq.size else 0.0,
		},
		"sequences": [
			{"primitive_sequence": [int(x) for x in seq], "episodes": int(cnt)}
			for seq, cnt in counter.most_common()
		],
	}
	out_path = output_dir / "summary.json"
	with out_path.open("w", encoding="utf-8") as f:
		json.dump(summary, f, ensure_ascii=False, indent=2)
	return out_path


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Visualize selected primitive-sequence distribution from select.py output")
	p.add_argument(
		"--input-jsonl",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/selected_episodes_37d1k.jsonl"),
		help="Input jsonl produced by select.py",
	)
	p.add_argument(
		"--output-dir",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/visual_select_37d1k"),
		help="Directory for figure and summary",
	)
	p.add_argument("--top-k", type=int, default=100, help="Top-k sequences stored in summary.json")
	return p.parse_args()


def main() -> None:
	args = parse_args()
	args.output_dir.mkdir(parents=True, exist_ok=True)

	counter, n_rows = collect_sequence_counter(args.input_jsonl)
	fig_path = plot_sequence_distribution_full(counter, args.output_dir)
	summary_path = save_summary(counter, n_rows, args.output_dir, top_k=args.top_k)

	print(f"Done. Selected rows: {n_rows}")
	print(f"Unique sequences: {len(counter)}")
	print(f"  - {fig_path}")
	print(f"  - {summary_path}")


if __name__ == "__main__":
	main()
