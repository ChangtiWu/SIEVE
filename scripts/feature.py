#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path
from queue import Empty
from typing import Dict, List, Tuple

import av
import numpy as np
import torch
import zarr
from numcodecs import Blosc
from tqdm import tqdm
from transformers import AutoModel, AutoVideoProcessor


@dataclass(frozen=True)
class SegmentTask:
	dataset_name: str
	chunk: str
	episode_index: int
	start_frame: int
	end_frame: int
	mid_frame: int
	start_index: int

	@property
	def key(self) -> str:
		return f"{self.dataset_name}|{self.chunk}|{self.episode_index}|{self.start_frame}"


def ensure_output_dir(output_dir: Path) -> None:
	output_dir.mkdir(parents=True, exist_ok=True)


def worker_zarr_path(output_dir: Path, worker_id: int) -> Path:
	return output_dir / f"worker{worker_id:02d}.zarr"


def load_done_keys(output_dir: Path) -> set[str]:
	if not output_dir.exists():
		return set()
	keys: set[str] = set()
	for p in sorted(output_dir.glob("worker*.zarr")):
		try:
			g = zarr.open_group(str(p), mode="r")
			if "key" not in g:
				continue
			arr = g["key"][:]
			keys.update(np.asarray(arr).astype(str).tolist())
		except Exception:
			# Ignore broken/partial zarr files and continue resume scan.
			continue
	return keys


class PyAVReader:
	"""Small wrapper for indexed frame access using PyAV."""

	def __init__(self, video_path: Path):
		self.video_path = video_path
		# Constrain decoder threading to reduce per-process memory pressure,
		# especially for AV1/dav1d on multi-worker runs.
		self.container = av.open(str(video_path), options={"threads": "1"})
		self.stream = self.container.streams.video[0]
		self.stream.thread_type = "SLICE"
		self.stream.codec_context.thread_count = 1
		self.fps = float(self.stream.average_rate) if self.stream.average_rate else 30.0
		self.time_base = float(self.stream.time_base)
		self.frame_count = int(self.stream.frames) if self.stream.frames else -1

	def _seek_to_frame(self, frame_idx: int) -> None:
		target_sec = frame_idx / max(self.fps, 1e-6)
		target_pts = int(target_sec / max(self.time_base, 1e-12))
		self.container.seek(max(target_pts, 0), stream=self.stream, any_frame=False, backward=True)

	def read_frame(self, frame_idx: int) -> np.ndarray:
		if frame_idx < 0:
			raise RuntimeError(f"Invalid frame index: {frame_idx}")
		self._seek_to_frame(frame_idx)

		best = None
		best_idx = -1
		for frame in self.container.decode(self.stream):
			if frame.pts is None:
				continue
			cur_sec = frame.pts * self.time_base
			cur_idx = int(round(cur_sec * self.fps))
			if cur_idx >= frame_idx:
				return frame.to_ndarray(format="rgb24")
			if cur_idx > best_idx:
				best = frame
				best_idx = cur_idx

		if best is not None:
			return best.to_ndarray(format="rgb24")
		raise RuntimeError(f"Failed to read frame {frame_idx} from {self.video_path}")

	def read_frames(self, frame_indices: List[int]) -> List[np.ndarray]:
		"""Read multiple frames with one seek/decode pass. Returns frames in input order."""
		if not frame_indices:
			return []

		idx_arr = np.asarray(frame_indices, dtype=np.int64)
		if np.any(idx_arr < 0):
			raise RuntimeError(f"Invalid frame indices: {frame_indices}")

		sorted_unique = np.unique(idx_arr)
		targets = sorted_unique.tolist()
		results: Dict[int, np.ndarray] = {}
		last_frame = None

		self._seek_to_frame(targets[0])
		ptr = 0
		for frame in self.container.decode(self.stream):
			if frame.pts is None:
				continue
			cur_sec = frame.pts * self.time_base
			cur_idx = int(round(cur_sec * self.fps))
			if ptr >= len(targets):
				break

			# When decoder has reached/passed target index, use current frame as best match.
			while ptr < len(targets) and cur_idx >= targets[ptr]:
				rgb = frame.to_ndarray(format="rgb24")
				results[targets[ptr]] = rgb
				last_frame = rgb
				ptr += 1

		if ptr < len(targets):
			if last_frame is None:
				raise RuntimeError(f"Failed to decode requested frames from {self.video_path}")
			# Fallback: assign last decoded frame for trailing targets near video end.
			for j in range(ptr, len(targets)):
				results[targets[j]] = last_frame

		return [results[int(i)] for i in idx_arr.tolist()]

	def close(self) -> None:
		self.container.close()


def get_episode_total_frames(video_path: Path) -> int:
	reader = PyAVReader(video_path)
	count = reader.frame_count
	reader.close()
	if count <= 0:
		raise RuntimeError(f"Invalid frame count for video: {video_path}")
	return count


def _resolve_dataset_roots(
	data_root: Path,
	data_roots: List[Path] | None,
	dataset_names: List[str] | None,
) -> Dict[str, Path]:
	roots = list(data_roots) if data_roots else [data_root]
	if dataset_names is not None and len(dataset_names) != len(roots):
		raise RuntimeError("--dataset-names length must match number of dataset roots")

	resolved: Dict[str, Path] = {}
	for i, root in enumerate(roots):
		name = str(dataset_names[i]) if dataset_names is not None else root.name
		resolved[name] = root
	return resolved


def load_segments(segments_jsonl: Path, dataset_roots: Dict[str, Path], video_key: str) -> List[SegmentTask]:
	starts_by_ep: Dict[Tuple[str, str, int], List[Tuple[int, int, bool]]] = {}
	with segments_jsonl.open("r", encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			rec = json.loads(line)
			dataset_name = str(rec.get("dataset_name") or "")
			if not dataset_name:
				if len(dataset_roots) == 1:
					dataset_name = next(iter(dataset_roots.keys()))
				else:
					raise RuntimeError("segments jsonl missing dataset_name for multi-dataset input")
			if dataset_name not in dataset_roots:
				raise RuntimeError(f"dataset_name '{dataset_name}' not found in provided dataset roots")
			chunk = str(rec["chunk"])
			episode_index = int(rec["episode_index"])
			has_explicit_frame_index = "frame_index" in rec
			frame_index_raw = rec.get("frame_index", rec.get("index"))
			if frame_index_raw is None:
				raise RuntimeError(
					"segments jsonl must contain frame_index or index for feature extraction "
					f"(line={line[:120]})"
				)
			frame_index = int(frame_index_raw)
			start_index = int(rec["index"])
			starts_by_ep.setdefault((dataset_name, chunk, episode_index), []).append(
				(frame_index, start_index, has_explicit_frame_index)
			)

	tasks: List[SegmentTask] = []
	for (dataset_name, chunk, episode_index), starts in tqdm(sorted(starts_by_ep.items()), desc="Build segment tasks"):
		has_explicit_any = any(flag for _, _, flag in starts)
		if has_explicit_any:
			starts_norm = sorted({(fi, si) for fi, si, _ in starts}, key=lambda x: x[0])
		else:
			# For datasets without frame_index, `index` is often global across episodes.
			# Convert to per-episode relative frame indices before building segments.
			min_idx = min(si for _, si, _ in starts)
			starts_norm = sorted({(si - min_idx, si) for _, si, _ in starts}, key=lambda x: x[0])

		data_root = dataset_roots[dataset_name]
		video_path = data_root / "videos" / chunk / video_key / f"episode_{episode_index:06d}.mp4"
		total_frames = get_episode_total_frames(video_path)

		for i, (start_frame, start_index) in enumerate(starts_norm):
			next_start = starts_norm[i + 1][0] if i + 1 < len(starts_norm) else total_frames
			end_frame = min(total_frames - 1, next_start - 1)
			if end_frame < start_frame:
				continue
			mid_frame = (start_frame + end_frame) // 2
			tasks.append(
				SegmentTask(
					dataset_name=dataset_name,
					chunk=chunk,
					episode_index=episode_index,
					start_frame=start_frame,
					end_frame=end_frame,
					mid_frame=mid_frame,
					start_index=start_index,
				)
			)

	return tasks


def read_frame(reader: PyAVReader, frame_idx: int) -> np.ndarray:
	return reader.read_frame(frame_idx)


def build_segment_clip(reader: PyAVReader, task: SegmentTask, frames_per_clip: int) -> np.ndarray:
	"""Sample whole segment uniformly into one [T, H, W, C] clip."""
	indices = np.linspace(task.start_frame, task.end_frame, num=frames_per_clip, dtype=np.int32)
	frames = reader.read_frames(indices.tolist())  # each: [H, W, C]
	return np.stack(frames, axis=0)  # [T, H, W, C]


def concat_start_mid_end_from_segment_feature(emb: np.ndarray) -> np.ndarray:
	"""
	From one segment embedding output, take start/mid/end temporal features and concatenate.
	- If emb is [T, D], choose 0 / T//2 / T-1.
	- If emb has extra token dims (e.g. [T, P, D]), average token dims first.
	- If emb is already [D], fallback to repeating 3 times.
	"""
	arr = np.asarray(emb)

	if arr.ndim >= 3:
		arr = arr.reshape(arr.shape[0], -1, arr.shape[-1]).mean(axis=1)

	if arr.ndim == 2:
		t = arr.shape[0]
		e0 = arr[0].reshape(-1)
		e1 = arr[t // 2].reshape(-1)
		e2 = arr[t - 1].reshape(-1)
		return np.concatenate([e0, e1, e2], axis=0)

	if arr.ndim == 1:
		v = arr.reshape(-1)
		return np.concatenate([v, v, v], axis=0)

	raise RuntimeError(f"Unsupported embedding shape: {arr.shape}")


def load_model(model_path: Path, device: torch.device):
	model = AutoModel.from_pretrained(model_path)
	processor = AutoVideoProcessor.from_pretrained(model_path)
	model.eval().to(device)
	return model, processor


def open_or_init_worker_store(output_dir: Path, worker_id: int):
	store_path = worker_zarr_path(output_dir, worker_id)
	g = zarr.open_group(str(store_path), mode="a")
	compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
	return g, compressor


def worker_main(
	worker_id: int,
	device_id: int,
	tasks: List[SegmentTask],
	args: argparse.Namespace,
	progress_q: Queue,
) -> None:
	device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
	model, processor = load_model(args.model_path, device)

	if args.frames_per_clip is None:
		frames_per_clip = int(getattr(model.config, "frames_per_clip", 64))  # default to model config if not specified
	else:
		frames_per_clip = args.frames_per_clip

	zg, compressor = open_or_init_worker_store(args.output_dir, worker_id)

	cache_caps: "OrderedDict[Tuple[str, int], PyAVReader]" = OrderedDict()
	max_open_readers = max(1, args.max_open_readers)
	batch_tasks: List[SegmentTask] = []
	batch_clips: List[np.ndarray] = []

	arr_key = zg.get("key")
	arr_dataset_name = zg.get("dataset_name")
	arr_chunk = zg.get("chunk")
	arr_episode_index = zg.get("episode_index")
	arr_start_frame = zg.get("start_frame")
	arr_mid_frame = zg.get("mid_frame")
	arr_end_frame = zg.get("end_frame")
	arr_start_index = zg.get("start_index")
	arr_emb = zg.get("emb")

	def ensure_arrays(emb_dim: int) -> None:
		nonlocal arr_key, arr_chunk, arr_episode_index, arr_start_frame
		nonlocal arr_mid_frame, arr_end_frame, arr_start_index, arr_emb
		nonlocal arr_dataset_name
		if arr_emb is not None:
			return
		rows_chunk = max(1024, args.batch_size * 500) # chunk size for resizing arrays; larger means less frequent resizing but more memory usage
		arr_key = zg.create_dataset(
			"key",
			shape=(0,),
			chunks=(rows_chunk,),
			dtype="<U256",
			compressor=compressor,
		)
		arr_dataset_name = zg.create_dataset(
			"dataset_name",
			shape=(0,),
			chunks=(rows_chunk,),
			dtype="<U128",
			compressor=compressor,
		)
		arr_chunk = zg.create_dataset(
			"chunk",
			shape=(0,),
			chunks=(rows_chunk,),
			dtype="<U128",
			compressor=compressor,
		)
		arr_episode_index = zg.create_dataset(
			"episode_index",
			shape=(0,),
			chunks=(rows_chunk,),
			dtype=np.int32,
			compressor=compressor,
		)
		arr_start_frame = zg.create_dataset(
			"start_frame",
			shape=(0,),
			chunks=(rows_chunk,),
			dtype=np.int32,
			compressor=compressor,
		)
		arr_mid_frame = zg.create_dataset(
			"mid_frame",
			shape=(0,),
			chunks=(rows_chunk,),
			dtype=np.int32,
			compressor=compressor,
		)
		arr_end_frame = zg.create_dataset(
			"end_frame",
			shape=(0,),
			chunks=(rows_chunk,),
			dtype=np.int32,
			compressor=compressor,
		)
		arr_start_index = zg.create_dataset(
			"start_index",
			shape=(0,),
			chunks=(rows_chunk,),
			dtype=np.int64,
			compressor=compressor,
		)
		arr_emb = zg.create_dataset(
			"emb",
			shape=(0, emb_dim),
			chunks=(rows_chunk, emb_dim),
			dtype=np.float16,
			compressor=compressor,
		)

	def append_rows(tasks_batch: List[SegmentTask], emb_batch: List[np.ndarray]) -> None:
		if not tasks_batch:
			return
		emb_np = np.stack(emb_batch, axis=0).astype(np.float16)
		ensure_arrays(emb_dim=int(emb_np.shape[1]))

		start = int(arr_key.shape[0])
		end = start + len(tasks_batch)

		arr_key.resize(end)
		arr_dataset_name.resize(end)
		arr_chunk.resize(end)
		arr_episode_index.resize(end)
		arr_start_frame.resize(end)
		arr_mid_frame.resize(end)
		arr_end_frame.resize(end)
		arr_start_index.resize(end)
		arr_emb.resize(end, emb_np.shape[1])

		arr_key[start:end] = np.asarray([t.key for t in tasks_batch], dtype="<U256")
		arr_dataset_name[start:end] = np.asarray([t.dataset_name for t in tasks_batch], dtype="<U128")
		arr_chunk[start:end] = np.asarray([t.chunk for t in tasks_batch], dtype="<U128")
		arr_episode_index[start:end] = np.asarray([t.episode_index for t in tasks_batch], dtype=np.int32)
		arr_start_frame[start:end] = np.asarray([t.start_frame for t in tasks_batch], dtype=np.int32)
		arr_mid_frame[start:end] = np.asarray([t.mid_frame for t in tasks_batch], dtype=np.int32)
		arr_end_frame[start:end] = np.asarray([t.end_frame for t in tasks_batch], dtype=np.int32)
		arr_start_index[start:end] = np.asarray([t.start_index for t in tasks_batch], dtype=np.int64)
		arr_emb[start:end, :] = emb_np

	def get_cap(t: SegmentTask) -> PyAVReader:
		k = (t.dataset_name, t.chunk, t.episode_index)
		if k in cache_caps:
			cache_caps.move_to_end(k)
			return cache_caps[k]

		if len(cache_caps) >= max_open_readers:
			_, old_cap = cache_caps.popitem(last=False)
			old_cap.close()

		dataset_roots = _resolve_dataset_roots(args.data_root, args.data_roots, args.dataset_names)
		vpath = dataset_roots[t.dataset_name] / "videos" / t.chunk / args.video_key / f"episode_{t.episode_index:06d}.mp4"
		cache_caps[k] = PyAVReader(vpath)
		return cache_caps[k]

	def flush_batch() -> None:
		nonlocal batch_tasks, batch_clips
		if not batch_tasks:
			return

		inputs = processor(videos=batch_clips, return_tensors="pt")
		inputs = {k: v.to(device) for k, v in inputs.items()}
		with torch.no_grad():
			feat = model.get_vision_features(**inputs)
		feat = feat.detach().float().cpu().numpy()

		emb_batch: List[np.ndarray] = []
		for bi in range(len(batch_tasks)):
			emb_concat = concat_start_mid_end_from_segment_feature(feat[bi])
			emb_batch.append(emb_concat.astype(np.float16, copy=False))

		append_rows(batch_tasks, emb_batch)
		progress_q.put(len(batch_tasks))
		batch_tasks = []
		batch_clips = []

	try:
		for t in tasks:
			cap = get_cap(t)
			clip = build_segment_clip(cap, t, frames_per_clip)
			batch_tasks.append(t)
			batch_clips.append(clip)

			if len(batch_tasks) >= args.batch_size:
				flush_batch()

		flush_batch()
	finally:
		for cap in cache_caps.values():
			cap.close()
		progress_q.put(None)


def split_tasks(tasks: List[SegmentTask], n_workers: int) -> List[List[SegmentTask]]:
	parts: List[List[SegmentTask]] = [[] for _ in range(n_workers)]
	for i, t in enumerate(tasks):
		parts[i % n_workers].append(t)
	return parts


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Extract V-JEPA2 features for segmented video clips.")
	p.add_argument("--segments-jsonl", type=Path, default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/oxe_bridge_segments.jsonl"), help="Output jsonl from gripper_pose_seg.py")
	p.add_argument("--data-root", type=Path, default=Path("/mnt/project_ai4edu/share/datasets/OpenX-LeRobot/bridge_orig_lerobot"), help="LeRobot dataset root")
	p.add_argument(
		"--data-roots",
		type=Path,
		nargs="+",
		default=None,
		help="Multiple LeRobot dataset roots; overrides --data-root when set",
	)
	p.add_argument(
		"--dataset-names",
		type=str,
		nargs="+",
		default=None,
		help="Optional dataset names aligned with --data-roots; default uses each root folder name",
	)
	p.add_argument("--model-path", type=Path, default=Path("/mnt/project_ai4edu/share/models/vjepa2-vitg-fpc64-384"), help="Local V-JEPA2 HF checkpoint")
	p.add_argument("--output-dir", type=Path, default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/oxe_bridge_segment_features_zarr"), help="Output directory for per-worker zarr stores")
	p.add_argument("--video-key", type=str, default="observation.images.image_0", help="Video stream key")
	p.add_argument("--batch-size", type=int, default=32, help="Segments per forward batch on each GPU")
	p.add_argument("--max-open-readers", type=int, default=4, help="Max opened video readers per worker to cap decoder memory")
	p.add_argument("--num-workers", type=int, default=0, help="Override GPU worker count; 0 means auto")
	p.add_argument("--max-segments", type=int, default=None, help="Only process first N segments")
	p.add_argument("--frames-per-clip", type=int, default=8, help="Number of frames to sample uniformly from each segment as model input; default to model config if not specified")
	return p.parse_args()
 
def main() -> None:
	args = parse_args()
	ensure_output_dir(args.output_dir)
	dataset_roots = _resolve_dataset_roots(args.data_root, args.data_roots, args.dataset_names)

	all_tasks = load_segments(args.segments_jsonl, dataset_roots, args.video_key)
	done = load_done_keys(args.output_dir)
	pending = [t for t in all_tasks if t.key not in done]

	if args.max_segments is not None:
		pending = pending[: args.max_segments]

	if not pending:
		print("No pending segments. All done.")
		return

	if torch.cuda.is_available():
		auto_workers = torch.cuda.device_count()
	else:
		auto_workers = 1
	n_workers = args.num_workers if args.num_workers > 0 else auto_workers
	n_workers = max(1, n_workers)

	print(f"Total segments: {len(all_tasks)}")
	print(f"Done segments: {len(done)}")
	print(f"Pending segments: {len(pending)}")
	print(f"Workers: {n_workers}")

	ctx = mp.get_context("spawn")
	parts = split_tasks(pending, n_workers)
	q = ctx.Queue(maxsize=max(64, n_workers * 8))
	procs = []

	for wid in range(n_workers):
		device_id = wid % max(1, torch.cuda.device_count())
		p = ctx.Process(target=worker_main, args=(wid, device_id, parts[wid], args, q), daemon=False)
		p.start()
		procs.append(p)

	finished_workers = 0
	bar = tqdm(total=len(pending), desc="Extract features")
	while finished_workers < n_workers:
		try:
			msg = q.get(timeout=1.0)
		except Empty:
			continue

		if msg is None:
			finished_workers += 1
		else:
			bar.update(int(msg))

	bar.close()
	for p in procs:
		p.join()
		if p.exitcode != 0:
			raise RuntimeError(f"Worker process failed with exit code {p.exitcode}")

	print(f"Done. Output zarr dir: {args.output_dir}")

if __name__ == "__main__":
	main()

