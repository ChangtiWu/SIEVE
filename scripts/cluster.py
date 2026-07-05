#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from statistics import median
from typing import Iterable, List

# Keep BLAS/OpenMP thread counts bounded to avoid OpenBLAS NUM_THREADS crashes.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "16")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "16")
os.environ.setdefault("BLOSC_NTHREADS", "8")

import numpy as np
import zarr
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm


def list_worker_paths(input_dir: Path) -> List[Path]:
	paths = sorted(input_dir.glob("worker*.zarr"))
	if not paths:
		raise RuntimeError(f"No worker zarr found in {input_dir}")
	return paths


def iter_emb_batches(arr: zarr.Array, batch_rows: int) -> Iterable[np.ndarray]:
	n = int(arr.shape[0])
	for s in range(0, n, batch_rows):
		e = min(n, s + batch_rows)
		yield np.asarray(arr[s:e], dtype=np.float32)


def total_rows(worker_paths: List[Path]) -> int:
	count = 0
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		if "emb" not in g:
			raise RuntimeError(f"Missing emb array in {p}")
		count += int(g["emb"].shape[0])
	return count


def build_k_candidates(total_n: int, min_k: int, min_avg_cluster_size: int, num_candidates: int) -> List[int]:
	if min_k < 2:
		raise RuntimeError("--min-k must be >= 2")
	if min_avg_cluster_size <= 0:
		raise RuntimeError("--min-avg-cluster-size must be > 0")

	max_k = max(min_k, total_n // min_avg_cluster_size)
	if max_k < min_k:
		raise RuntimeError(
			f"No valid K range: min_k={min_k}, total_n={total_n}, min_avg_cluster_size={min_avg_cluster_size}"
		)

	if min_k == max_k or num_candidates <= 1:
		return [min_k]

	# Uniformly sample integer Ks in [min_k, max_k], deduplicate while preserving order.
	grid = np.linspace(min_k, max_k, num=max(2, num_candidates))
	cands: List[int] = []
	seen = set()
	for v in grid:
		k = int(round(v))
		k = min(max(k, min_k), max_k)
		if k not in seen:
			seen.add(k)
			cands.append(k)

	if min_k not in seen:
		cands.insert(0, min_k)
	if max_k not in seen:
		cands.append(max_k)

	return sorted(cands)


def collect_episode_ids(worker_paths: List[Path], batch_rows: int) -> List[str]:
	episodes: set[str] = set()
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		if "dataset_name" not in g or "chunk" not in g or "episode_index" not in g:
			raise RuntimeError(f"Missing dataset_name/chunk/episode_index arrays in {p}")
		dataset_arr = g["dataset_name"]
		chunk_arr = g["chunk"]
		ep_arr = g["episode_index"]
		n = int(ep_arr.shape[0])
		for s in range(0, n, batch_rows):
			e = min(n, s + batch_rows)
			datasets = np.asarray(dataset_arr[s:e]).astype(str)
			chunks = np.asarray(chunk_arr[s:e]).astype(str)
			eps = np.asarray(ep_arr[s:e]).astype(np.int64)
			for d, c, ep in zip(datasets.tolist(), chunks.tolist(), eps.tolist()):
				episodes.add(f"{d}|{c}|{ep}")
	if not episodes:
		raise RuntimeError("No episodes found in input data")
	return sorted(episodes)


def sample_episode_keys(all_episode_keys: List[str], ratio: float, seed: int) -> set[str]:
	if not (0 < ratio <= 1.0):
		raise RuntimeError("--subset-ratio must be in (0, 1]")
	rng = np.random.default_rng(seed)
	n = len(all_episode_keys)
	count = max(2, int(round(n * ratio)))
	count = min(count, n)
	idx = rng.choice(n, size=count, replace=False)
	return {all_episode_keys[int(i)] for i in idx.tolist()}


def sample_subset_by_episode(
	worker_paths: List[Path],
	sample_batch_rows: int,
	selected_episode_keys: set[str],
) -> tuple[np.ndarray, np.ndarray]:
	chunks: List[np.ndarray] = []
	episode_keys: List[np.ndarray] = []
	total = total_rows(worker_paths)
	bar = tqdm(total=total, desc="Sample subset")

	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		dataset_arr = g["dataset_name"]
		chunk_arr = g["chunk"]
		ep_arr = g["episode_index"]
		emb = g["emb"]
		n = int(emb.shape[0])
		for s in range(0, n, sample_batch_rows):
			e = min(n, s + sample_batch_rows)
			x = np.asarray(emb[s:e], dtype=np.float32)
			datasets_batch = np.asarray(dataset_arr[s:e]).astype(str)
			chunks_batch = np.asarray(chunk_arr[s:e]).astype(str)
			eps_batch = np.asarray(ep_arr[s:e]).astype(np.int64)
			keys_batch = np.asarray(
				[f"{d}|{c}|{ep}" for d, c, ep in zip(datasets_batch.tolist(), chunks_batch.tolist(), eps_batch.tolist())],
				dtype=object,
			)
			mask = np.asarray([k in selected_episode_keys for k in keys_batch.tolist()], dtype=bool)
			if np.any(mask):
				chunks.append(x[mask])
				episode_keys.append(keys_batch[mask])
			bar.update(x.shape[0])
	bar.close()

	if not chunks:
		raise RuntimeError("Episode subset sampling got 0 rows; increase --subset-ratio")

	subset_x = np.concatenate(chunks, axis=0)
	subset_episode_keys = np.concatenate(episode_keys, axis=0)
	return subset_x, subset_episode_keys


def pairwise_jaccard_quantile(episode_cluster_sets: dict[str, set[int]], q: float) -> float:
	if not (0.0 <= q <= 1.0):
		raise RuntimeError("jaccard quantile q must be in [0, 1]")
	keys = sorted(episode_cluster_sets.keys())
	if len(keys) < 2:
		return 0.0
	mean_vals: List[float] = []
	for i in range(len(keys)):
		a = episode_cluster_sets[keys[i]]
		sum_j = 0.0
		cnt = 0
		for j in range(len(keys)):
			if j == i:
				continue
			b = episode_cluster_sets[keys[j]]
			u = len(a | b)
			sum_j += 0.0 if u == 0 else len(a & b) / u
			cnt += 1
		mean_vals.append(sum_j / max(cnt, 1))
	return float(np.quantile(np.asarray(mean_vals, dtype=np.float64), q=q)) if mean_vals else 0.0


def median_cluster_reuse(episode_cluster_sets: dict[str, set[int]], k: int) -> float:
	counts = [0 for _ in range(k)]
	for cset in episode_cluster_sets.values():
		for c in cset:
			if 0 <= c < k:
				counts[c] += 1
	return float(median(counts)) if counts else 0.0


def evaluate_k_on_episode_subset(
	x_subset: np.ndarray,
	episode_keys_subset: np.ndarray,
	k: int,
	jaccard_quantile: float,
	seed: int,
	batch_size: int,
	max_iter: int,
) -> tuple[float, float, float]:
	if x_subset.shape[0] <= k:
		return float("-inf"), 1.0, 0.0

	model = MiniBatchKMeans(
		n_clusters=k,
		random_state=seed,
		batch_size=batch_size,
		max_iter=max_iter,
		n_init="auto",
	)
	labels = model.fit_predict(x_subset)

	episode_cluster_sets: dict[str, set[int]] = {}
	for ep_key, lb in zip(episode_keys_subset.tolist(), labels.tolist()):
		episode_cluster_sets.setdefault(str(ep_key), set()).add(int(lb))

	j_med = pairwise_jaccard_quantile(episode_cluster_sets, q=jaccard_quantile)
	r_med = median_cluster_reuse(episode_cluster_sets, k=k)
	score = (1.0 - j_med) * np.log1p(r_med) # np.log1p
	return float(score), float(j_med), float(r_med)


def choose_best_k_by_custom_score(
	x_subset: np.ndarray,
	episode_keys_subset: np.ndarray,
	k_candidates: List[int],
	jaccard_quantile: float,
	seed: int,
	batch_size: int,
	max_iter: int,
) -> int:
	best_k = -1
	best_score = float("-inf")

	for k in k_candidates:
		score, j_med, r_med = evaluate_k_on_episode_subset(
			x_subset=x_subset,
			episode_keys_subset=episode_keys_subset,
			k=k,
			jaccard_quantile=jaccard_quantile,
			seed=seed,
			batch_size=batch_size,
			max_iter=max_iter,
		)
		print(
			f"K={k}, "
			f"j_med={j_med:.12f} ({j_med:.3e}), "
			f"r_med={r_med:.12f} ({r_med:.3e}), "
			f"score={score:.12f} ({score:.3e})"
		)
		if score > best_score:
			best_score = score
			best_k = k

	if best_k <= 0:
		raise RuntimeError("Failed to select a valid K from candidates; try increasing subset ratio or adjusting K range")

	print(f"Best K={best_k}, score={best_score:.12f} ({best_score:.3e})")
	return best_k


def fit_full_kmeans(
	worker_paths: List[Path],
	k: int,
	fit_batch_rows: int,
	seed: int,
	batch_size: int,
	max_iter: int,
) -> MiniBatchKMeans:
	model = MiniBatchKMeans(
		n_clusters=k,
		random_state=seed,
		batch_size=batch_size,
		max_iter=max_iter,
		n_init="auto",
	)

	total = total_rows(worker_paths)
	bar = tqdm(total=total, desc="Full KMeans fit")
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		emb = g["emb"]
		for x in iter_emb_batches(emb, fit_batch_rows):
			model.partial_fit(x)
			bar.update(x.shape[0])
	bar.close()
	return model


def copy_1d_array(src_arr: zarr.Array, dst_group: zarr.Group, name: str, batch_rows: int) -> None:
	dst_arr = dst_group.create_dataset(
		name,
		shape=src_arr.shape,
		chunks=src_arr.chunks,
		dtype=src_arr.dtype,
		compressor=src_arr.compressor,
	)
	n = int(src_arr.shape[0])
	for s in range(0, n, batch_rows):
		e = min(n, s + batch_rows)
		dst_arr[s:e] = src_arr[s:e]


def write_clustered_workers(
	worker_paths: List[Path],
	output_dir: Path,
	model: MiniBatchKMeans,
	batch_rows: int,
) -> int:
	output_dir.mkdir(parents=True, exist_ok=True)
	total = 0

	bar = tqdm(total=len(worker_paths), desc="Write clustered workers")
	for src_path in worker_paths:
		src = zarr.open_group(str(src_path), mode="r")
		dst = zarr.open_group(str(output_dir / src_path.name), mode="w")

		for name in ["key", "dataset_name", "chunk", "episode_index", "start_frame", "mid_frame", "end_frame", "start_index"]:
			if name in src:
				copy_1d_array(src[name], dst, name, batch_rows=batch_rows)

		src_emb = src["emb"]
		n_rows = int(src_emb.shape[0])
		n_dim = int(src_emb.shape[1])
		row_chunk = int(src_emb.chunks[0]) if src_emb.chunks and src_emb.chunks[0] else max(1024, batch_rows)

		dst_emb = dst.create_dataset(
			"emb",
			shape=(n_rows, n_dim),
			chunks=(row_chunk, n_dim),
			dtype=src_emb.dtype,
			compressor=src_emb.compressor,
		)
		dst_cluster = dst.create_dataset(
			"cluster_id",
			shape=(n_rows,),
			chunks=(row_chunk,),
			dtype=np.int32,
			compressor=src_emb.compressor,
		)

		for s in range(0, n_rows, batch_rows):
			e = min(n_rows, s + batch_rows)
			x = np.asarray(src_emb[s:e], dtype=np.float32)
			labels = model.predict(x).astype(np.int32) + 1  # 1-based positive ids
			dst_emb[s:e, :] = src_emb[s:e, :]
			dst_cluster[s:e] = labels

		total += n_rows
		bar.update(1)
	bar.close()
	return total


def main() -> None:
	args = parse_args()
	worker_paths = list_worker_paths(args.input_dir)
	total_n = total_rows(worker_paths)

	print(f"Found workers: {len(worker_paths)}")
	print(f"Total samples: {total_n}")

	k_candidates = build_k_candidates(
		total_n=total_n,
		min_k=args.min_k,
		min_avg_cluster_size=args.min_avg_cluster_size,
		num_candidates=args.num_k_candidates,
	)
	print(f"K candidates: {k_candidates}")

	all_episode_keys = collect_episode_ids(worker_paths, batch_rows=args.io_batch_rows)
	selected_episode_keys = sample_episode_keys(all_episode_keys, ratio=args.subset_ratio, seed=args.seed)
	print(f"Subset episodes: {len(selected_episode_keys)} / {len(all_episode_keys)}")

	x_subset, episode_keys_subset = sample_subset_by_episode(
		worker_paths=worker_paths,
		sample_batch_rows=args.io_batch_rows,
		selected_episode_keys=selected_episode_keys,
	)
	if x_subset.shape[0] < max(3, max(k_candidates) + 1):
		raise RuntimeError(
			f"Subset rows ({x_subset.shape[0]}) are too few for candidate K; increase --subset-ratio"
		)
	print(f"Subset rows: {x_subset.shape[0]}")

	best_k = choose_best_k_by_custom_score(
		x_subset=x_subset,
		episode_keys_subset=episode_keys_subset,
		k_candidates=k_candidates,
		jaccard_quantile=args.jaccard_quantile,
		seed=args.seed,
		batch_size=args.kmeans_batch_size,
		max_iter=args.kmeans_max_iter,
	)

	model = fit_full_kmeans(
		worker_paths=worker_paths,
		k=best_k,
		fit_batch_rows=args.fit_batch_rows,
		seed=args.seed,
		batch_size=args.kmeans_batch_size,
		max_iter=args.kmeans_max_iter,
	)

	total_written = write_clustered_workers(
		worker_paths=worker_paths,
		output_dir=args.output_dir,
		model=model,
		batch_rows=args.io_batch_rows,
	)

	print(f"Done. Best K: {best_k}")
	print(f"Output dir: {args.output_dir}")
	print(f"Total clustered rows: {total_written}")


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Cluster reduced segment embeddings from dim_reduction.py")
	p.add_argument(
		"--input-dir",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/oxe_bridge_segment_features_pca256"),
		help="Input directory containing reduced worker*.zarr",
	)
	p.add_argument(
		"--output-dir",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/oxe_bridge_segment_features_pca256_cluster"),
		help="Output directory containing clustered worker*.zarr",
	)
	p.add_argument("--min-k", type=int, default=2, help="Minimum K to consider")
	p.add_argument(
		"--min-avg-cluster-size",
		type=int,
		default=2000,
		help="Minimum average samples per cluster to derive upper bound of K",
	)
	p.add_argument("--num-k-candidates", type=int, default=20, help="Number of uniformly sampled K candidates")
	p.add_argument("--subset-ratio", type=float, default=0.1, help="Episode subset ratio used for candidate K evaluation")
	p.add_argument("--jaccard-quantile", type=float, default=0.5, help="Quantile for pairwise episode Jaccard aggregation (0.75 means 75th percentile)")
	p.add_argument("--seed", type=int, default=42, help="Random seed")
	p.add_argument("--kmeans-batch-size", type=int, default=4096, help="MiniBatchKMeans batch size")
	p.add_argument("--kmeans-max-iter", type=int, default=100, help="MiniBatchKMeans max_iter")
	p.add_argument("--fit-batch-rows", type=int, default=8192, help="Rows per full fit partial_fit step")
	p.add_argument("--io-batch-rows", type=int, default=8192, help="Rows per I/O copy/predict step")
	return p.parse_args()

if __name__ == "__main__":
	main()
