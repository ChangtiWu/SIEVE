#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


DEFAULT_CLUSTER_SUMMARY = Path(
	"/mnt/project_eai/wct/RoboDataSelection/outputs/visual_cluster/summary.json"
)
DEFAULT_SELECT_SUMMARY = Path(
	"/mnt/project_eai/wct/RoboDataSelection/outputs/visual_select_26d5k/summary.json"
)
DEFAULT_OUTPUT = Path(
	"/mnt/project_eai/wct/RoboDataSelection/outputs/visual_bar/top_sequence_patterns.png"
)


def load_json(path: Path) -> dict[str, Any]:
	with path.open("r", encoding="utf-8") as f:
		data = json.load(f)
	if not isinstance(data, dict):
		raise RuntimeError(f"Expected JSON object in {path}")
	return data


def sequence_to_list(seq: Any, source: str) -> list[int]:
	if isinstance(seq, str):
		try:
			seq = ast.literal_eval(seq)
		except (SyntaxError, ValueError) as e:
			raise RuntimeError(f"Invalid sequence string in {source}: {seq!r}") from e
	if not isinstance(seq, (list, tuple)):
		raise RuntimeError(f"Expected sequence list/tuple in {source}, got {type(seq).__name__}")
	return [int(x) for x in seq]


def load_top_sequences(
	summary_path: Path,
	field_name: str,
	sequence_key: str,
	top_k: int,
) -> tuple[list[str], list[int]]:
	summary = load_json(summary_path)
	items = summary.get(field_name)
	if not isinstance(items, list):
		raise RuntimeError(f"Missing list field {field_name!r} in {summary_path}")

	labels: list[str] = []
	counts: list[int] = []
	for i, item in enumerate(items[:top_k], start=1):
		if not isinstance(item, dict):
			raise RuntimeError(f"Expected object at {field_name}[{i - 1}] in {summary_path}")
		if sequence_key not in item:
			raise RuntimeError(f"Missing key {sequence_key!r} at {field_name}[{i - 1}] in {summary_path}")
		if "episodes" not in item:
			raise RuntimeError(f"Missing key 'episodes' at {field_name}[{i - 1}] in {summary_path}")
		seq = sequence_to_list(item[sequence_key], f"{summary_path}:{field_name}[{i - 1}]")
		labels.append("[" + ",".join(str(x) for x in seq) + "]")
		counts.append(int(item["episodes"]))

	if not labels:
		raise RuntimeError(f"No sequence rows found in {summary_path}:{field_name}")
	return labels, counts


def draw_bar(
	ax: plt.Axes,
	labels: list[str],
	counts: list[int],
	title: str,
	ymax: int,
	title_size: int,
	axis_label_size: int,
	pattern_label_size: int,
	value_label_size: int,
) -> None:
	x = np.arange(len(labels))
	cmap = LinearSegmentedColormap.from_list("single_bright_blue", ["#0284C7", "#E0F2FE"])
	colors = cmap(np.linspace(0.0, 1.0, len(labels)))
	ax.bar(x, counts, color=colors, edgecolor="white", linewidth=0.25, width=0.82)
	ax.set_xticks(x)
	ax.set_xticklabels(labels, fontsize=pattern_label_size, rotation=60, ha="right", rotation_mode="anchor")
	ax.set_ylabel("#Samples", fontsize=axis_label_size)
	ax.set_title(title, fontsize=title_size)
	ax.grid(axis="y", linestyle="--", alpha=0.35)
	ax.set_axisbelow(True)

	ax.set_xlim(-0.5, len(labels) - 0.5)
	ax.margins(x=0)
	ax.set_ylim(0, ymax * 1.12 if ymax > 0 else 1)
	ax.tick_params(axis="y", labelsize=13)
	for xi, count in zip(x, counts):
		ax.text(xi, count + ymax * 0.012, str(count), ha="center", va="bottom", fontsize=value_label_size)


def plot_top_sequence_bars(
	cluster_labels: list[str],
	cluster_counts: list[int],
	select_labels: list[str],
	select_counts: list[int],
	output_path: Path,
	top_k: int,
) -> Path:
	base_height = max(6.5, min(18.0, top_k * 0.22))
	cluster_ymax = max(cluster_counts)
	select_ymax = 400
	cluster_height_ratio = float(cluster_ymax)
	select_height_ratio = float(select_ymax)
	cluster_height = base_height * 2.2 / 3.2
	height = cluster_height * (cluster_height_ratio + select_height_ratio) / cluster_height_ratio
	fig, axes = plt.subplots(
		2,
		1,
		figsize=(18, height),
		constrained_layout=True,
		gridspec_kw={"height_ratios": [cluster_height_ratio, select_height_ratio]},
	)
	title_size = 20
	axis_label_size = 17
	pattern_label_size = 18
	value_label_size = 10

	draw_bar(
		axes[0],
		cluster_labels,
		cluster_counts,
		f"Top-{len(cluster_labels)} Composition Patterns of Bridge-V2",
		cluster_ymax,
		title_size,
		axis_label_size,
		pattern_label_size,
		value_label_size,
	)
	draw_bar(
		axes[1],
		select_labels,
		select_counts,
		f"Top-{len(select_labels)} Composition Patterns of Selected Samples (Selection Budget=50%)",
		select_ymax,
		title_size,
		axis_label_size,
		pattern_label_size,
		value_label_size,
	)

	output_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(output_path, dpi=300, bbox_inches="tight")
	pdf_path = output_path.with_suffix(".pdf")
	fig.savefig(pdf_path, bbox_inches="tight")
	plt.close(fig)
	return output_path


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(
		description="Plot top-k sequence-pattern bar charts from cluster and selected summaries."
	)
	p.add_argument("--cluster-summary", type=Path, default=DEFAULT_CLUSTER_SUMMARY)
	p.add_argument("--select-summary", type=Path, default=DEFAULT_SELECT_SUMMARY)
	p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
	p.add_argument("--top-k", type=int, default=50)
	return p.parse_args()


def main() -> None:
	args = parse_args()
	if args.top_k <= 0:
		raise RuntimeError("--top-k must be positive")

	cluster_labels, cluster_counts = load_top_sequences(
		args.cluster_summary,
		field_name="top_episode_cluster_sequences",
		sequence_key="cluster_sequence",
		top_k=args.top_k,
	)
	select_labels, select_counts = load_top_sequences(
		args.select_summary,
		field_name="sequences",
		sequence_key="primitive_sequence",
		top_k=args.top_k,
	)
	out_path = plot_top_sequence_bars(
		cluster_labels,
		cluster_counts,
		select_labels,
		select_counts,
		args.output,
		args.top_k,
	)
	print(f"Saved top sequence-pattern bars: {out_path}")
	print(f"Saved top sequence-pattern bars PDF: {out_path.with_suffix('.pdf')}")


if __name__ == "__main__":
	main()
