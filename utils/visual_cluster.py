#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import zarr
from tqdm import tqdm


def list_worker_paths(input_dir: Path) -> List[Path]:
	paths = sorted(input_dir.glob("worker*.zarr"))
	if not paths:
		raise RuntimeError(f"No worker zarr found in {input_dir}")
	return paths


def iter_ranges(n: int, batch_rows: int) -> Iterable[Tuple[int, int]]:
	for s in range(0, n, batch_rows):
		yield s, min(n, s + batch_rows)


def choose_order_array(group: zarr.Group, s: int, e: int) -> np.ndarray:
	if "start_frame" in group:
		return np.asarray(group["start_frame"][s:e], dtype=np.int64)
	if "mid_frame" in group:
		return np.asarray(group["mid_frame"][s:e], dtype=np.int64)
	if "start_index" in group:
		return np.asarray(group["start_index"][s:e], dtype=np.int64)
	return np.arange(s, e, dtype=np.int64)


def collect_stats(worker_paths: List[Path], batch_rows: int):
	cluster_counts: Counter[int] = Counter()
	episode_to_clusters: Dict[str, set[int]] = defaultdict(set)
	episode_to_cluster_seq: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
	segments_total = 0

	total_rows = 0
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		total_rows += int(g["cluster_id"].shape[0])

	bar = tqdm(total=total_rows, desc="Collect stats")
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		cluster_arr = g["cluster_id"]
		dataset_arr = g.get("dataset_name")
		chunk_arr = g["chunk"]
		ep_arr = g["episode_index"]
		n = int(cluster_arr.shape[0])

		for s, e in iter_ranges(n, batch_rows):
			clusters = np.asarray(cluster_arr[s:e]).astype(np.int64)
			if dataset_arr is not None:
				datasets = np.asarray(dataset_arr[s:e]).astype(str)
			else:
				datasets = np.full((e - s,), "__unknown__", dtype=object)
			chunks = np.asarray(chunk_arr[s:e]).astype(str)
			eps = np.asarray(ep_arr[s:e]).astype(np.int64)
			orders = choose_order_array(g, s, e)

			cluster_counts.update(clusters.tolist())
			for d, c, ep, cid, od in zip(
				datasets.tolist(), chunks.tolist(), eps.tolist(), clusters.tolist(), orders.tolist()
			):
				episode_key = f"{d}|{c}|{ep}"
				episode_to_clusters[episode_key].add(int(cid))
				episode_to_cluster_seq[episode_key].append((int(od), int(cid)))

			segments_total += int(e - s)
			bar.update(e - s)
	bar.close()

	if segments_total == 0:
		raise RuntimeError("No segments found in input")

	cluster_reuse_counts: Counter[int] = Counter()
	episode_set_counter: Counter[str] = Counter()
	episode_sequence_counter: Counter[str] = Counter()
	clusters_per_episode: List[int] = []
	seq_len_per_episode: List[int] = []

	for cset in episode_to_clusters.values():
		sorted_set = tuple(sorted(cset))
		episode_set_counter[str(sorted_set)] += 1
		clusters_per_episode.append(len(sorted_set))
		for cid in sorted_set:
			cluster_reuse_counts[cid] += 1

	for seq_events in episode_to_cluster_seq.values():
		seq_events.sort(key=lambda x: x[0])
		seq = tuple(cid for _, cid in seq_events)
		episode_sequence_counter[str(seq)] += 1
		seq_len_per_episode.append(len(seq))

	return {
		"segments_total": segments_total,
		"episodes_total": len(episode_to_clusters),
		"cluster_counts": cluster_counts,
		"cluster_reuse_counts": cluster_reuse_counts,
		"episode_set_counter": episode_set_counter,
		"episode_sequence_counter": episode_sequence_counter,
		"clusters_per_episode": clusters_per_episode,
		"sequence_len_per_episode": seq_len_per_episode,
	}


def plot_overview_figure(stats: dict, output_dir: Path, top_k: int, top_k_sets: int) -> None:
	cluster_counts: Counter[int] = stats["cluster_counts"]
	items = sorted(cluster_counts.items(), key=lambda x: x[1], reverse=True)
	top = items[:top_k]
	episode_set_counter: Counter[str] = stats["episode_set_counter"]
	clusters_per_episode: List[int] = stats["clusters_per_episode"]
	top_sets = episode_set_counter.most_common(min(100, top_k_sets)) # set top-max

	fig, axes = plt.subplots(2, 2, figsize=(18, 12))
	ax0, ax1, ax2, ax3 = axes.flatten()

	# 1) Top-K clusters by segment count (横轴cluster_id，纵轴片段数量)
	if top:
		labels = [str(k) for k, _ in top]
		vals = [v for _, v in top]
		ax0.bar(range(len(vals)), vals)
		ax0.set_xticks(range(len(vals)))
		ax0.set_xticklabels(labels, rotation=90)
	ax0.set_title(f"Top-{top_k} Cluster Segment Counts")
	ax0.set_xlabel("cluster_id")
	ax0.set_ylabel("#segments")

	# 2) Old cluster_reuse_distribution second subplot.
	cluster_reuse_counts: Counter[int] = stats["cluster_reuse_counts"]
	reuse_items = sorted(cluster_reuse_counts.items(), key=lambda x: x[1], reverse=True)
	reuse_top = reuse_items[:top_k]
	
	if reuse_top:
		labels = [str(k) for k, _ in reuse_top]
		vals = [v for _, v in reuse_top]
		ax1.bar(range(len(vals)), vals)
		ax1.set_xticks(range(len(vals)))
		ax1.set_xticklabels(labels, rotation=90)
	ax1.set_title(f"Top-{top_k} Clusters by Reuse Count")
	ax1.set_xlabel("cluster_id")
	ax1.set_ylabel("#episodes using cluster")

	# 3) Old episode_labelset_distribution first subplot.
	if clusters_per_episode:
		ax2.hist(clusters_per_episode, bins=min(30, max(10, len(set(clusters_per_episode)))))
	ax2.set_title("#Unique Cluster Labels per Episode")
	ax2.set_xlabel("unique cluster count in one episode")
	ax2.set_ylabel("#episodes")

	# 4) Old episode_labelset_distribution second subplot.
	if top_sets:
		labels = [k if len(k) <= 64 else (k[:61] + "...") for k, _ in top_sets]
		vals = [v for _, v in top_sets]
		y = np.arange(len(vals))
		ax3.barh(y, vals)
		ax3.set_yticks(y)
		ax3.set_yticklabels(labels)
		ax3.invert_yaxis()
	ax3.set_title(f"Top-{top_k_sets} Episode Cluster-Set Patterns")
	ax3.set_xlabel("#episodes")

	fig.tight_layout()
	fig.savefig(output_dir / "cluster_overview.png", dpi=160)
	plt.close(fig)


def plot_episode_set_distribution_full(stats: dict, output_dir: Path) -> None:
	"""绘制所有episode_set的完整分布，竖直长图"""
	episode_set_counter: Counter[str] = stats["episode_set_counter"]
	if not episode_set_counter:
		return
	
	sorted_sets = episode_set_counter.most_common()  # 所有集合按样本量排序
	vals = [v for _, v in sorted_sets]
	
	# 根据集合数量调整图宽
	fig_width = max(20, len(vals) * 0.15)
	fig, ax = plt.subplots(figsize=(fig_width, 8))
	
	x = np.arange(len(vals))
	ax.bar(x, vals, color='steelblue', width=0.8)
	ax.set_xticks([])  # 不显示x轴刻度文本
	ax.set_ylabel("#episodes")
	ax.set_title("Complete Episode Cluster-Set Distribution")
	ax.set_xlim(-0.5, len(vals) - 0.5)
	ax.margins(x=0)
	
	fig.subplots_adjust(left=0.04, right=0.995, bottom=0.10, top=0.92)
	fig.savefig(output_dir / "episode_set_distribution_full.png", dpi=160, bbox_inches='tight')
	plt.close(fig)


def plot_episode_sequence_distribution_full(stats: dict, output_dir: Path) -> None:
	"""绘制所有episode类别序列(保序且可重复)的完整分布，竖直长图"""
	episode_sequence_counter: Counter[str] = stats["episode_sequence_counter"]
	if not episode_sequence_counter:
		return

	sorted_seqs = episode_sequence_counter.most_common()
	vals = [v for _, v in sorted_seqs]

	fig_width = max(20, len(vals) * 0.15)
	fig, ax = plt.subplots(figsize=(fig_width, 8))

	x = np.arange(len(vals))
	ax.bar(x, vals, color='darkorange', width=0.8)
	ax.set_xticks([])
	ax.set_ylabel("#episodes")
	ax.set_title("Complete Episode Cluster-Sequence Distribution")
	ax.set_xlim(-0.5, len(vals) - 0.5)
	ax.margins(x=0)

	fig.subplots_adjust(left=0.04, right=0.995, bottom=0.10, top=0.92)
	fig.savefig(output_dir / "episode_sequence_distribution_full.png", dpi=160, bbox_inches='tight')
	plt.close(fig)


def save_summary(stats: dict, output_dir: Path, top_k: int, top_k_sets: int) -> None:
	cluster_counts: Counter[int] = stats["cluster_counts"]
	reuse_counts: Counter[int] = stats["cluster_reuse_counts"]
	clusters_per_episode: List[int] = stats["clusters_per_episode"]
	sequence_len_per_episode: List[int] = stats["sequence_len_per_episode"]

	cluster_sizes = np.asarray(list(cluster_counts.values()), dtype=np.int64)
	reuse_vals = np.asarray(list(reuse_counts.values()), dtype=np.int64)
	clu_per_ep = np.asarray(clusters_per_episode, dtype=np.int64)
	seq_len_ep = np.asarray(sequence_len_per_episode, dtype=np.int64)
	episode_set_freq = np.asarray(list(stats["episode_set_counter"].values()), dtype=np.int64)
	episode_seq_freq = np.asarray(list(stats["episode_sequence_counter"].values()), dtype=np.int64)

	summary = {
		"segments_total": int(stats["segments_total"]),
		"episodes_total": int(stats["episodes_total"]),
		"clusters_total": int(len(cluster_counts)),
		"cluster_size": {
			"min": int(cluster_sizes.min()) if cluster_sizes.size else 0,
			"max": int(cluster_sizes.max()) if cluster_sizes.size else 0,
			"median": float(np.median(cluster_sizes)) if cluster_sizes.size else 0.0,
			"mean": float(cluster_sizes.mean()) if cluster_sizes.size else 0.0,
		},
		"cluster_reuse": {
			"min": int(reuse_vals.min()) if reuse_vals.size else 0,
			"max": int(reuse_vals.max()) if reuse_vals.size else 0,
			"median": float(np.median(reuse_vals)) if reuse_vals.size else 0.0,
			"mean": float(reuse_vals.mean()) if reuse_vals.size else 0.0,
		},
		"clusters_per_episode": {
			"min": int(clu_per_ep.min()) if clu_per_ep.size else 0,
			"max": int(clu_per_ep.max()) if clu_per_ep.size else 0,
			"median": float(np.median(clu_per_ep)) if clu_per_ep.size else 0.0,
			"mean": float(clu_per_ep.mean()) if clu_per_ep.size else 0.0,
		},
		"episode_cluster_set_distribution": {
			"unique_set_count": int(len(stats["episode_set_counter"])),
			"min_samples_per_set": int(episode_set_freq.min()) if episode_set_freq.size else 0,
			"max_samples_per_set": int(episode_set_freq.max()) if episode_set_freq.size else 0,
		},
		"episode_cluster_sequence_distribution": {
			"unique_sequence_count": int(len(stats["episode_sequence_counter"])),
			"min_samples_per_sequence": int(episode_seq_freq.min()) if episode_seq_freq.size else 0,
			"max_samples_per_sequence": int(episode_seq_freq.max()) if episode_seq_freq.size else 0,
		},
		"sequence_len_per_episode": {
			"min": int(seq_len_ep.min()) if seq_len_ep.size else 0,
			"max": int(seq_len_ep.max()) if seq_len_ep.size else 0,
			"median": float(np.median(seq_len_ep)) if seq_len_ep.size else 0.0,
			"mean": float(seq_len_ep.mean()) if seq_len_ep.size else 0.0,
		},
		"top_cluster_sizes": [
			{"cluster_id": int(k), "segments": int(v)}
			for k, v in sorted(cluster_counts.items(), key=lambda x: x[1], reverse=True)[:top_k]
		],
		"top_episode_cluster_sets": [
			{"cluster_set": str(k), "episodes": int(v)}
			for k, v in stats["episode_set_counter"].most_common(min(100, top_k_sets))
		],
		"top_episode_cluster_sequences": [
			{"cluster_sequence": str(k), "episodes": int(v)}
			for k, v in stats["episode_sequence_counter"].most_common(min(100, top_k_sets))
		],
	}

	with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
		json.dump(summary, f, ensure_ascii=False, indent=2)


def main() -> None:
	args = parse_args()
	worker_paths = list_worker_paths(args.input_dir)
	args.output_dir.mkdir(parents=True, exist_ok=True)

	stats = collect_stats(worker_paths=worker_paths, batch_rows=args.batch_rows)
	plot_overview_figure(stats, args.output_dir, top_k=args.top_k_clusters, top_k_sets=args.top_k_episode_sets)
	plot_episode_set_distribution_full(stats, args.output_dir)
	plot_episode_sequence_distribution_full(stats, args.output_dir)
	save_summary(stats, args.output_dir, top_k=args.top_k_clusters, top_k_sets=args.top_k_episode_sets)

	print(f"Done. Figures and summary saved to: {args.output_dir}")
	print(f"  - {args.output_dir / 'cluster_overview.png'}")
	print(f"  - {args.output_dir / 'episode_set_distribution_full.png'}")
	print(f"  - {args.output_dir / 'episode_sequence_distribution_full.png'}")
	print(f"  - {args.output_dir / 'summary.json'}")

def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Visualize clustered segment outputs from cluster.py")
	p.add_argument(
		"--input-dir",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/robocasa_segment_features_pca256_cluster"),
		help="Input directory containing clustered worker*.zarr",
	)
	p.add_argument(
		"--output-dir",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/visual_cluster_robocasa"),
		help="Directory to save visualization figures and summary",
	)
	p.add_argument("--batch-rows", type=int, default=16384, help="Rows per batch for reading zarr")
	p.add_argument("--top-k-clusters", type=int, default=100, help="Top clusters shown in cluster-level plots")
	p.add_argument("--top-k-episode-sets", type=int, default=100, help="Top episode cluster-set patterns to show")
	return p.parse_args()

if __name__ == "__main__":
	main()
