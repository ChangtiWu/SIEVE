#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import zarr
from tqdm import tqdm


EpisodeKey = str
Pattern = Tuple[int, ...]
Transition = Tuple[int, int]


def list_worker_paths(input_dir: Path) -> List[Path]:
	paths = sorted(input_dir.glob("worker*.zarr"))
	if not paths:
		raise RuntimeError(f"No worker zarr found in {input_dir}")
	return paths


def choose_order_array(group: zarr.Group, s: int, e: int) -> np.ndarray:
	if "start_frame" in group:
		return np.asarray(group["start_frame"][s:e], dtype=np.int64)
	if "mid_frame" in group:
		return np.asarray(group["mid_frame"][s:e], dtype=np.int64)
	if "start_index" in group:
		return np.asarray(group["start_index"][s:e], dtype=np.int64)
	return np.arange(s, e, dtype=np.int64)


def collect_episode_patterns(
	worker_paths: List[Path],
	batch_rows: int,
) -> tuple[Dict[EpisodeKey, Pattern], Dict[Pattern, List[EpisodeKey]], Dict[EpisodeKey, tuple[str, str, int]]]:
	episode_events: Dict[EpisodeKey, List[Tuple[int, int]]] = defaultdict(list)
	total_rows = 0
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		if "cluster_id" not in g or "chunk" not in g or "episode_index" not in g:
			raise RuntimeError(f"Missing required arrays in {p}")
		total_rows += int(g["cluster_id"].shape[0])

	bar = tqdm(total=total_rows, desc="Collect episode patterns")
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		cluster_arr = g["cluster_id"]
		dataset_arr = g.get("dataset_name")
		chunk_arr = g["chunk"]
		ep_arr = g["episode_index"]
		n = int(cluster_arr.shape[0])
		for s in range(0, n, batch_rows):
			e = min(n, s + batch_rows)
			clusters = np.asarray(cluster_arr[s:e], dtype=np.int64)
			if dataset_arr is not None:
				datasets = np.asarray(dataset_arr[s:e]).astype(str)
			else:
				datasets = np.full((e - s,), "__unknown__", dtype=object)
			chunks = np.asarray(chunk_arr[s:e]).astype(str)
			eps = np.asarray(ep_arr[s:e], dtype=np.int64)
			orders = choose_order_array(g, s, e)
			for d, c, ep, cid, od in zip(datasets.tolist(), chunks.tolist(), eps.tolist(), clusters.tolist(), orders.tolist()):
				ep_key = f"{d}|{c}|{ep}"
				episode_events[ep_key].append((int(od), int(cid)))
			bar.update(e - s)
	bar.close()

	if not episode_events:
		raise RuntimeError("No episodes found from clustered data")

	episode_to_pattern: Dict[EpisodeKey, Pattern] = {}
	pattern_to_episodes: Dict[Pattern, List[EpisodeKey]] = defaultdict(list)
	episode_meta: Dict[EpisodeKey, tuple[str, str, int]] = {}
	for ep_key, events in episode_events.items():
		events.sort(key=lambda x: x[0])
		seq = tuple(cid for _, cid in events)
		if len(seq) == 0:
			continue
		dataset_name, chunk, ep = ep_key.split("|", 2)
		episode_meta[ep_key] = (dataset_name, chunk, int(ep))
		episode_to_pattern[ep_key] = seq
		pattern_to_episodes[seq].append(ep_key)

	if not episode_to_pattern:
		raise RuntimeError("No non-empty episode patterns found")

	return episode_to_pattern, pattern_to_episodes, episode_meta


def transitions_of_pattern(pattern: Pattern) -> List[Transition]:
	if len(pattern) == 1:
		# Cluster-specific no-transition case for single-cluster trajectories.
		# Use (c, -1) so it is distinct from a real transition (c, c),
		# while keeping transition representation as fixed-length int tuples.
		c = int(pattern[0])
		return [(c, -1)]
	if len(pattern) < 2:
		return []
	return list(zip(pattern[:-1], pattern[1:]))


def compute_feature_weights(
	patterns: List[Pattern],
	optimize_primitives: bool,
	optimize_transitions: bool,
) -> tuple[Dict[int, float], Dict[Transition, float]]:
	q_c: Counter[int] = Counter()
	q_e: Counter[Transition] = Counter()

	for p in patterns:
		if optimize_primitives:
			for c in set(p):
				q_c[c] += 1
		if optimize_transitions:
			for e in set(transitions_of_pattern(p)):
				q_e[e] += 1

	w_c: Dict[int, float] = {}
	w_e: Dict[Transition, float] = {}

	if optimize_primitives and q_c:
		mean_q_c = float(sum(q_c.values()) / len(q_c))
		if mean_q_c > 0.0:
			w_c = {k: float(v / mean_q_c) for k, v in q_c.items()}

	if optimize_transitions and q_e:
		mean_q_e = float(sum(q_e.values()) / len(q_e))
		if mean_q_e > 0.0:
			w_e = {k: float(v / mean_q_e) for k, v in q_e.items()}

	return w_c, w_e


def pattern_occurrence_features(
	pattern: Pattern,
	optimize_primitives: bool,
	optimize_transitions: bool,
) -> tuple[Counter[int], Counter[Transition]]:
	occ_c: Counter[int] = Counter(pattern) if optimize_primitives else Counter()
	occ_e: Counter[Transition] = Counter(transitions_of_pattern(pattern)) if optimize_transitions else Counter()
	return occ_c, occ_e


def marginal_gain(
	occ_c: Counter[int],
	occ_e: Counter[Transition],
	n_c: Dict[int, int],
	n_e: Dict[Transition, int],
	w_c: Dict[int, float],
	w_e: Dict[Transition, float],
) -> float:
	gain = 0.0
	for c, occ in occ_c.items():
		w = w_c.get(c, 0.0)
		if w <= 0.0:
			continue
		now = n_c.get(c, 0)
		gain += w * (math.log1p(now + occ) - math.log1p(now))
	for e, occ in occ_e.items():
		w = w_e.get(e, 0.0)
		if w <= 0.0:
			continue
		now = n_e.get(e, 0)
		gain += w * (math.log1p(now + occ) - math.log1p(now))
	return float(gain)


def stage_a_allocate_budget(
	pattern_to_episodes: Dict[Pattern, List[EpisodeKey]],
	budget: int,
	optimize_primitives: bool,
	optimize_transitions: bool,
) -> Dict[Pattern, int]:
	if budget <= 0:
		raise RuntimeError("--budget must be > 0")
	if not optimize_primitives and not optimize_transitions:
		raise RuntimeError("At least one objective must be enabled: primitive or transition")

	patterns = sorted(pattern_to_episodes.keys(), key=lambda p: (len(p), p))
	total_episodes = sum(len(v) for v in pattern_to_episodes.values())
	if total_episodes == 0:
		raise RuntimeError("No episodes available for StageA")

	budget = min(budget, total_episodes)
	w_c, w_e = compute_feature_weights(patterns, optimize_primitives, optimize_transitions)

	occ_by_pattern: Dict[Pattern, tuple[Counter[int], Counter[Transition]]] = {}
	for p in patterns:
		occ_by_pattern[p] = pattern_occurrence_features(
			pattern=p,
			optimize_primitives=optimize_primitives,
			optimize_transitions=optimize_transitions,
		)

	n_c: Dict[int, int] = defaultdict(int)
	n_e: Dict[Transition, int] = defaultdict(int)
	m_p: Dict[Pattern, int] = {p: 0 for p in patterns}
	cap_p: Dict[Pattern, int] = {p: len(pattern_to_episodes[p]) for p in patterns}

	bar = tqdm(total=budget, desc="StageA greedy allocation")
	for _ in range(budget):
		best_pattern = None
		best_gain = float("-inf")
		best_remaining = -1
		for p in patterns:
			remaining = cap_p[p] - m_p[p]
			if remaining <= 0:
				continue
			occ_c, occ_e = occ_by_pattern[p]
			gain = marginal_gain(occ_c=occ_c, occ_e=occ_e, n_c=n_c, n_e=n_e, w_c=w_c, w_e=w_e)
			if gain > best_gain or (gain == best_gain and remaining > best_remaining):
				best_gain = gain
				best_pattern = p
				best_remaining = remaining

		if best_pattern is None:
			break

		m_p[best_pattern] += 1
		occ_c, occ_e = occ_by_pattern[best_pattern]
		for c, occ in occ_c.items():
			n_c[c] = n_c.get(c, 0) + int(occ)
		for e, occ in occ_e.items():
			n_e[e] = n_e.get(e, 0) + int(occ)
		bar.update(1)
	bar.close()

	return {p: m for p, m in m_p.items() if m > 0}


def collect_episode_vectors_for_keys(
	worker_paths: List[Path],
	target_episode_keys: set[EpisodeKey],
	batch_rows: int,
) -> Dict[EpisodeKey, np.ndarray]:
	episode_segments: Dict[EpisodeKey, List[Tuple[int, np.ndarray]]] = defaultdict(list)
	total_rows = 0
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		total_rows += int(g["emb"].shape[0])

	bar = tqdm(total=total_rows, desc="Collect episode vectors")
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		dataset_arr = g.get("dataset_name")
		chunk_arr = g["chunk"]
		ep_arr = g["episode_index"]
		emb_arr = g["emb"]
		n = int(emb_arr.shape[0])
		for s in range(0, n, batch_rows):
			e = min(n, s + batch_rows)
			if dataset_arr is not None:
				datasets = np.asarray(dataset_arr[s:e]).astype(str)
			else:
				datasets = np.full((e - s,), "__unknown__", dtype=object)
			chunks = np.asarray(chunk_arr[s:e]).astype(str)
			eps = np.asarray(ep_arr[s:e], dtype=np.int64)
			orders = choose_order_array(g, s, e)
			embs = np.asarray(emb_arr[s:e], dtype=np.float32)
			for d, c, ep, od, emb in zip(datasets.tolist(), chunks.tolist(), eps.tolist(), orders.tolist(), embs):
				ep_key = f"{d}|{c}|{ep}"
				if ep_key in target_episode_keys:
					episode_segments[ep_key].append((int(od), emb.copy()))
			bar.update(e - s)
	bar.close()

	episode_vectors: Dict[EpisodeKey, np.ndarray] = {}
	for ep_key in target_episode_keys:
		segs = episode_segments.get(ep_key, [])
		if not segs:
			continue
		segs.sort(key=lambda x: x[0])
		vec = np.concatenate([x[1] for x in segs], axis=0)
		episode_vectors[ep_key] = vec.astype(np.float32, copy=False)

	missing = sorted(target_episode_keys - set(episode_vectors.keys()))
	if missing:
		raise RuntimeError(f"Failed to collect vectors for {len(missing)} episodes")

	return episode_vectors


def stage_b_select_random(
	pattern_to_episodes: Dict[Pattern, List[EpisodeKey]],
	allocation: Dict[Pattern, int],
	seed: int,
) -> List[EpisodeKey]:
	rng = np.random.default_rng(seed)
	selected: List[EpisodeKey] = []
	for p, m in allocation.items():
		cands = pattern_to_episodes[p]
		if m > len(cands):
			raise RuntimeError("StageB random got allocation larger than pattern capacity")
		idx = rng.choice(len(cands), size=m, replace=False)
		selected.extend([cands[int(i)] for i in idx.tolist()])
	return selected


def stage_b_select_centre(
	worker_paths: List[Path],
	pattern_to_episodes: Dict[Pattern, List[EpisodeKey]],
	allocation: Dict[Pattern, int],
	batch_rows: int,
) -> List[EpisodeKey]:
	needed = {ep for p, m in allocation.items() if m > 0 for ep in pattern_to_episodes[p]}
	episode_vectors = collect_episode_vectors_for_keys(worker_paths, needed, batch_rows=batch_rows)

	selected: List[EpisodeKey] = []
	for p, m in allocation.items():
		if m <= 0:
			continue
		cands = pattern_to_episodes[p]
		if m > len(cands):
			raise RuntimeError("StageB centre got allocation larger than pattern capacity")
		mat = np.stack([episode_vectors[k] for k in cands], axis=0).astype(np.float32, copy=False)
		norm = np.linalg.norm(mat, axis=1, keepdims=True)
		norm = np.maximum(norm, 1e-12)
		unit = mat / norm

		# Medoid by cosine distance: argmin_i sum_j(1-cos(i,j)) == argmax_i sum_j cos(i,j)
		sim_sums = np.zeros((unit.shape[0],), dtype=np.float64)
		block = 512
		for s in range(0, unit.shape[0], block):
			e = min(unit.shape[0], s + block)
			sim_sums[s:e] = (unit[s:e] @ unit.T).sum(axis=1)
		medoid_idx = int(np.argmax(sim_sums))
		medoid = unit[medoid_idx]

		# Higher similarity to medoid means more typical in this pattern.
		dists = 1.0 - (unit @ medoid)
		order = np.argsort(dists, kind="stable")
		selected.extend([cands[int(i)] for i in order[:m].tolist()])
	return selected


def stage_b_select_unsim(
	worker_paths: List[Path],
	pattern_to_episodes: Dict[Pattern, List[EpisodeKey]],
	allocation: Dict[Pattern, int],
	batch_rows: int,
) -> List[EpisodeKey]:
	needed = {ep for p, m in allocation.items() if m > 0 for ep in pattern_to_episodes[p]}
	episode_vectors = collect_episode_vectors_for_keys(worker_paths, needed, batch_rows=batch_rows)

	selected: List[EpisodeKey] = []
	for p, m in allocation.items():
		if m <= 0:
			continue
		cands = pattern_to_episodes[p]
		if m > len(cands):
			raise RuntimeError("StageB unsim got allocation larger than pattern capacity")

		if len(cands) == 1:
			selected.append(cands[0])
			continue

		mat = np.stack([episode_vectors[k] for k in cands], axis=0).astype(np.float32, copy=False)
		norm = np.linalg.norm(mat, axis=1, keepdims=True)
		norm = np.maximum(norm, 1e-12)
		unit = mat / norm

		# Mean cosine similarity to all OTHER samples; lower means more dissimilar.
		sim_sums = np.zeros((unit.shape[0],), dtype=np.float64)
		block = 512
		for s in range(0, unit.shape[0], block):
			e = min(unit.shape[0], s + block)
			sim_sums[s:e] = (unit[s:e] @ unit.T).sum(axis=1)

		n = unit.shape[0]
		mean_other_sim = (sim_sums - 1.0) / max(1, n - 1)
		order = np.argsort(mean_other_sim, kind="stable")
		selected.extend([cands[int(i)] for i in order[:m].tolist()])
	return selected


def write_selected_jsonl(
	selected_episode_keys: List[EpisodeKey],
	episode_meta: Dict[EpisodeKey, tuple[str, str, int]],
	episode_to_pattern: Dict[EpisodeKey, Pattern],
	output_jsonl: Path,
) -> None:
	output_jsonl.parent.mkdir(parents=True, exist_ok=True)
	rows = []
	for ep_key in selected_episode_keys:
		dataset_name, chunk, episode = episode_meta[ep_key]
		rows.append(
			{
				"dataset_name": dataset_name,
				"chunk": chunk,
				"episode": int(episode),
				"primitive_sequence": [int(x) for x in episode_to_pattern[ep_key]],
			}
		)

	# Keep stable deterministic output order.
	rows.sort(key=lambda x: (x["dataset_name"], x["chunk"], x["episode"]))
	with output_jsonl.open("w", encoding="utf-8") as f:
		for r in rows:
			f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
	args = parse_args()
	worker_paths = list_worker_paths(args.input_dir)

	episode_to_pattern, pattern_to_episodes, episode_meta = collect_episode_patterns(
		worker_paths=worker_paths,
		batch_rows=args.io_batch_rows,
	)

	total_episodes = len(episode_to_pattern)
	total_patterns = len(pattern_to_episodes)
	print(f"Episodes: {total_episodes}")
	print(f"Patterns: {total_patterns}")

	allocation = stage_a_allocate_budget(
		pattern_to_episodes=pattern_to_episodes,
		budget=args.budget,
		optimize_primitives=args.optimize_primitives,
		optimize_transitions=args.optimize_transitions,
	)
	allocated_total = int(sum(allocation.values()))
	print(f"StageA allocated: {allocated_total}")
	print(f"StageA active patterns: {len(allocation)}")

	if args.stageb_mode == "random":
		selected = stage_b_select_random(
			pattern_to_episodes=pattern_to_episodes,
			allocation=allocation,
			seed=args.seed,
		)
	elif args.stageb_mode == "unsim":
		selected = stage_b_select_unsim(
			worker_paths=worker_paths,
			pattern_to_episodes=pattern_to_episodes,
			allocation=allocation,
			batch_rows=args.io_batch_rows,
		)
	else:
		selected = stage_b_select_centre(
			worker_paths=worker_paths,
			pattern_to_episodes=pattern_to_episodes,
			allocation=allocation,
			batch_rows=args.io_batch_rows,
		)

	if len(selected) != allocated_total:
		raise RuntimeError(
			f"Selected {len(selected)} episodes but StageA allocated {allocated_total}; this should not happen"
		)

	write_selected_jsonl(
		selected_episode_keys=selected,
		episode_meta=episode_meta,
		episode_to_pattern=episode_to_pattern,
		output_jsonl=args.output_jsonl,
	)

	print(f"Done. Wrote selected episodes: {len(selected)}")
	print(f"Output jsonl: {args.output_jsonl}")


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Select episodes from clustered primitive sequences (StageA + StageB)")
	p.add_argument(
		"--input-dir",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/oxe_bridge_segment_features_pca256_cluster"),
		help="Input directory containing clustered worker*.zarr from cluster.py",
	)
	p.add_argument(
		"--output-jsonl",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/selected_episodes_26d5k_unsim.jsonl"),
		help="Output selected episodes jsonl; each line has chunk and episode",
	)
	p.add_argument("--budget", type=int, required=True, help="Total episode selection budget")
	p.add_argument("--io-batch-rows", type=int, default=8192, help="Rows per I/O batch")
	p.add_argument("--seed", type=int, default=42, help="Random seed (used by random mode)")
	p.add_argument(
		"--optimize-primitives",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="Enable primitive objective in StageA",
	)
	p.add_argument(
		"--optimize-transitions",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="Enable transition objective in StageA",
	)
	p.add_argument(
		"--stageb-mode",
		type=str,
		default="random",
		choices=["random", "centre", "unsim"],
		help="StageB realization mode: random, centre, or unsim (unsim selects least average-cosine-similar samples)",
	)
	return p.parse_args()

if __name__ == "__main__":
	main()
