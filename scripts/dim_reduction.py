#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

import numpy as np
import zarr
from sklearn.decomposition import IncrementalPCA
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


def fit_incremental_pca(worker_paths: List[Path], n_components: int, fit_batch_rows: int) -> IncrementalPCA:
	ipca = IncrementalPCA(n_components=n_components)

	# IncrementalPCA requires first fit batch to have >= n_components samples.
	warmup: List[np.ndarray] = []
	warmup_rows = 0
	has_fit = False

	total_rows = 0
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		total_rows += int(g["emb"].shape[0])

	if total_rows < n_components:
		raise RuntimeError(
			f"Total samples ({total_rows}) < n_components ({n_components}), cannot fit PCA."
		)

	bar = tqdm(total=total_rows, desc="PCA fit")
	for p in worker_paths:
		g = zarr.open_group(str(p), mode="r")
		emb = g["emb"]
		for x in iter_emb_batches(emb, fit_batch_rows):
			if not has_fit:
				warmup.append(x)
				warmup_rows += x.shape[0]
				if warmup_rows >= n_components:
					x0 = np.concatenate(warmup, axis=0)
					ipca.partial_fit(x0)
					has_fit = True
					warmup = []
					warmup_rows = 0
			else:
				ipca.partial_fit(x)
			bar.update(x.shape[0])
	bar.close()

	if not has_fit:
		raise RuntimeError("IncrementalPCA did not fit any data.")

	return ipca


def copy_array_1d(src_arr: zarr.Array, dst_group: zarr.Group, name: str, copy_batch_rows: int) -> None:
	dst_arr = dst_group.create_dataset(
		name,
		shape=src_arr.shape,
		chunks=src_arr.chunks,
		dtype=src_arr.dtype,
		compressor=src_arr.compressor,
	)
	n = int(src_arr.shape[0])
	for s in range(0, n, copy_batch_rows):
		e = min(n, s + copy_batch_rows)
		dst_arr[s:e] = src_arr[s:e]


def transform_worker(
	worker_path: Path,
	output_worker_path: Path,
	ipca: IncrementalPCA,
	transform_batch_rows: int,
	output_dtype: str,
) -> int:
	src = zarr.open_group(str(worker_path), mode="r")
	output_worker_path.parent.mkdir(parents=True, exist_ok=True)
	dst = zarr.open_group(str(output_worker_path), mode="w")

	for name in ["key", "dataset_name", "chunk", "episode_index", "start_frame", "mid_frame", "end_frame", "start_index"]:
		if name in src:
			copy_array_1d(src[name], dst, name, copy_batch_rows=transform_batch_rows)

	src_emb = src["emb"]
	n_rows = int(src_emb.shape[0])
	n_components = int(ipca.n_components)

	row_chunk = int(src_emb.chunks[0]) if src_emb.chunks and src_emb.chunks[0] else max(1024, transform_batch_rows)
	dst_emb = dst.create_dataset(
		"emb",
		shape=(n_rows, n_components),
		chunks=(row_chunk, n_components),
		dtype=np.dtype(output_dtype),
		compressor=src_emb.compressor,
	)

	for s in range(0, n_rows, transform_batch_rows):
		e = min(n_rows, s + transform_batch_rows)
		x = np.asarray(src_emb[s:e], dtype=np.float32)
		y = ipca.transform(x).astype(output_dtype, copy=False)
		dst_emb[s:e, :] = y

	return n_rows


def main() -> None:
	args = parse_args()
	worker_paths = list_worker_paths(args.input_dir)

	first = zarr.open_group(str(worker_paths[0]), mode="r")
	if "emb" not in first:
		raise RuntimeError(f"Missing emb array in {worker_paths[0]}")
	input_dim = int(first["emb"].shape[1])

	if args.n_components <= 0:
		raise RuntimeError("--n-components must be > 0")
	if args.n_components > input_dim:
		raise RuntimeError(f"--n-components ({args.n_components}) > input dim ({input_dim})")

	args.output_dir.mkdir(parents=True, exist_ok=True)

	print(f"Found workers: {len(worker_paths)}")
	print(f"Input dim: {input_dim}")
	print(f"Output dim: {args.n_components}")

	ipca = fit_incremental_pca(worker_paths, args.n_components, args.fit_batch_rows)

	total_rows = 0
	bar = tqdm(total=len(worker_paths), desc="PCA transform")
	for src_path in worker_paths:
		dst_path = args.output_dir / src_path.name
		n_rows = transform_worker(
			worker_path=src_path,
			output_worker_path=dst_path,
			ipca=ipca,
			transform_batch_rows=args.transform_batch_rows,
			output_dtype=args.output_dtype,
		)
		total_rows += n_rows
		bar.update(1)
	bar.close()

	print(f"Done. Workers: {len(worker_paths)}, total rows transformed: {total_rows}")
	print(f"Output dir: {args.output_dir}")


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="PCA dim-reduction for per-worker zarr embeddings from feature.py")
	p.add_argument(
		"--input-dir",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/oxe_bridge_segment_features"),
		help="Input directory containing worker*.zarr",
	)
	p.add_argument(
		"--output-dir",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/oxe_bridge_segment_features_pca256"),
		help="Output directory containing worker*.zarr after PCA",
	)
	p.add_argument("--n-components", type=int, default=256, help="PCA output dimension")
	p.add_argument("--fit-batch-rows", type=int, default=8192, help="Rows per IncrementalPCA partial_fit step")
	p.add_argument("--transform-batch-rows", type=int, default=8192, help="Rows per transform/write step")
	p.add_argument(
		"--output-dtype",
		type=str,
		default="float16",
		choices=["float16", "float32"],
		help="Output dtype for reduced embeddings",
	)
	return p.parse_args()

if __name__ == "__main__":
	main()
