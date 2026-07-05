#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from tqdm import tqdm


class _offline_hf_env:
	def __enter__(self):
		self.prev_hf_hub_offline = os.environ.get("HF_HUB_OFFLINE")
		self.prev_hf_datasets_offline = os.environ.get("HF_DATASETS_OFFLINE")
		os.environ["HF_HUB_OFFLINE"] = "1"
		os.environ["HF_DATASETS_OFFLINE"] = "1"

	def __exit__(self, exc_type, exc, tb):
		if self.prev_hf_hub_offline is None:
			os.environ.pop("HF_HUB_OFFLINE", None)
		else:
			os.environ["HF_HUB_OFFLINE"] = self.prev_hf_hub_offline
		if self.prev_hf_datasets_offline is None:
			os.environ.pop("HF_DATASETS_OFFLINE", None)
		else:
			os.environ["HF_DATASETS_OFFLINE"] = self.prev_hf_datasets_offline


def load_lerobot_dataset_class():
	try:
		import lerobot  # noqa: F401
		from lerobot.datasets.lerobot_dataset import LeRobotDataset
		return LeRobotDataset
	except Exception as e:
		raise RuntimeError(
			"Failed to import lerobot in current Python environment. "
			"Please run this script with the same interpreter where lerobot is installed. "
			f"Original error: {e}"
		)


def open_lerobot_dataset(src_root: Path):
	LeRobotDataset = load_lerobot_dataset_class()
	errs: List[str] = []
	repo_id_candidates = [
		src_root.name,
		f"local/{src_root.name}",
		str(src_root),
	]
	attempts = [
		# Prefer local-root loading for older lerobot versions (e.g. 0.4.x).
		lambda rid=repo_id_candidates[0]: LeRobotDataset(repo_id=rid, root=str(src_root.parent)),
		lambda rid=repo_id_candidates[0]: LeRobotDataset(repo_id=rid, root=str(src_root)),
		lambda rid=repo_id_candidates[1]: LeRobotDataset(repo_id=rid, root=str(src_root)),
		lambda rid=repo_id_candidates[2]: LeRobotDataset(repo_id=rid, root=str(src_root)),
		# Legacy fallback patterns.
		lambda: LeRobotDataset(str(src_root)),
		lambda: LeRobotDataset(repo_id=str(src_root)),
	]
	for fn in attempts:
		try:
			with _offline_hf_env():
				return fn()
		except Exception as e:  # pragma: no cover
			errs.append(str(e))
	raise RuntimeError("Failed to open source dataset via lerobot library. " + " | ".join(errs))


def open_lerobot_dataset_for_episode(src_root: Path, episode_index: int):
	LeRobotDataset = load_lerobot_dataset_class()
	errs: List[str] = []
	repo_id_candidates = [
		src_root.name,
		f"local/{src_root.name}",
		str(src_root),
	]
	attempts = [
		# Prefer local-root loading for older lerobot versions (e.g. 0.4.x).
		lambda rid=repo_id_candidates[0]: LeRobotDataset(repo_id=rid, root=str(src_root.parent), episodes=[int(episode_index)]),
		lambda rid=repo_id_candidates[0]: LeRobotDataset(repo_id=rid, root=str(src_root), episodes=[int(episode_index)]),
		lambda rid=repo_id_candidates[1]: LeRobotDataset(repo_id=rid, root=str(src_root), episodes=[int(episode_index)]),
		lambda rid=repo_id_candidates[2]: LeRobotDataset(repo_id=rid, root=str(src_root), episodes=[int(episode_index)]),
		# Legacy fallback patterns.
		lambda: LeRobotDataset(str(src_root), episodes=[int(episode_index)]),
		lambda: LeRobotDataset(repo_id=str(src_root), episodes=[int(episode_index)]),
	]
	for fn in attempts:
		try:
			with _offline_hf_env():
				return fn()
		except Exception as e:  # pragma: no cover
			errs.append(str(e))
	raise RuntimeError(
		f"Failed to open source episode via lerobot library (episode={episode_index}). " + " | ".join(errs)
	)

@dataclass(frozen=True)
class SelectedEpisode:
	dataset_name: str
	orig_chunk: str
	orig_episode: int
	primitive_sequence: Tuple[int, ...]


@dataclass
class EpisodeBuildResult:
	orig_episode: int
	orig_chunk: str
	length: int
	tasks: List[str]
	videos_copied: int
	primitive_sequence: Tuple[int, ...]


def write_selection_mapping(results: List[EpisodeBuildResult], dst_meta: Path) -> None:
	with (dst_meta / "selection_mapping.jsonl").open("w", encoding="utf-8") as f:
		for r in results:
			f.write(
				json.dumps(
					{
						"orig_episode": int(r.orig_episode),
						"orig_chunk": r.orig_chunk,
						"length": int(r.length),
						"videos_copied": int(r.videos_copied),
						"primitive_sequence": [int(x) for x in r.primitive_sequence],
					},
					ensure_ascii=False,
				)
				+ "\n"
			)


def ensure_dir(path: Path) -> None:
	path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict:
	with path.open("r", encoding="utf-8") as f:
		return json.load(f)


def write_json(path: Path, obj: dict) -> None:
	with path.open("w", encoding="utf-8") as f:
		json.dump(obj, f, ensure_ascii=False, indent=2)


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


def load_selected(selected_jsonl: Path, default_dataset_name: str | None = None) -> List[SelectedEpisode]:
	selected: List[SelectedEpisode] = []
	seen = set()
	for i, row in enumerate(iter_jsonl(selected_jsonl), start=1):
		if "chunk" not in row or "episode" not in row:
			raise RuntimeError(f"Missing chunk/episode fields at line {i}")
		dataset_name = row.get("dataset_name")
		if dataset_name is None:
			if default_dataset_name is None:
				raise RuntimeError(
					f"Missing dataset_name at line {i}; please provide --default-dataset-name for legacy selection files"
				)
			dataset_name = default_dataset_name
		chunk = str(row["chunk"])
		episode = int(row["episode"])
		seq_raw = row.get("primitive_sequence", [])
		seq = tuple(int(x) for x in seq_raw) if isinstance(seq_raw, list) else tuple()
		key = (str(dataset_name), chunk, episode)
		if key in seen:
			continue
		seen.add(key)
		selected.append(
			SelectedEpisode(
				dataset_name=str(dataset_name),
				orig_chunk=chunk,
				orig_episode=episode,
				primitive_sequence=seq,
			)
		)

	if not selected:
		raise RuntimeError(f"No selected episodes found in {selected_jsonl}")
	return selected


def resolve_source_datasets(args: argparse.Namespace) -> Dict[str, Path]:
	if args.src_datasets:
		roots = [Path(p) for p in args.src_datasets]
		if args.dataset_names and len(args.dataset_names) != len(roots):
			raise RuntimeError("--dataset-names length must match --src-datasets")
		mapping: Dict[str, Path] = {}
		for i, root in enumerate(roots):
			name = str(args.dataset_names[i]) if args.dataset_names else root.name
			mapping[name] = root
		return mapping

	root = Path(args.src_dataset)
	name = str(args.default_dataset_name) if args.default_dataset_name else root.name
	return {name: root}


def group_selected_by_dataset(selected: List[SelectedEpisode]) -> Dict[str, List[SelectedEpisode]]:
	grouped: Dict[str, List[SelectedEpisode]] = {}
	for s in selected:
		grouped.setdefault(s.dataset_name, []).append(s)
	return grouped


def load_tasks(meta_dir: Path) -> Dict[int, str]:
	tasks: Dict[int, str] = {}
	path = meta_dir / "tasks.jsonl"
	for row in iter_jsonl(path):
		idx = int(row["task_index"])
		tasks[idx] = str(row["task"])
	return tasks


def load_episode_meta(meta_dir: Path) -> Dict[int, dict]:
	episodes: Dict[int, dict] = {}
	path = meta_dir / "episodes.jsonl"
	for row in iter_jsonl(path):
		episode_index = int(row["episode_index"])
		episodes[episode_index] = row
	return episodes


def src_episode_parquet_path(src_root: Path, data_path_template: str, orig_episode: int, chunks_size: int) -> Path:
	chunk = orig_episode // chunks_size
	rel = data_path_template.format(episode_chunk=chunk, episode_index=orig_episode)
	return src_root / rel


def dst_episode_parquet_path(dst_root: Path, data_path_template: str, new_episode: int, chunks_size: int) -> Path:
	chunk = new_episode // chunks_size
	rel = data_path_template.format(episode_chunk=chunk, episode_index=new_episode)
	return dst_root / rel


def copy_episode_videos(src_root: Path, dst_root: Path, orig_episode: int, new_episode: int, chunks_size: int) -> int:
	orig_chunk = orig_episode // chunks_size
	new_chunk = new_episode // chunks_size
	src_chunk_dir = src_root / "videos" / f"chunk-{orig_chunk:03d}"
	if not src_chunk_dir.exists():
		return 0

	copied = 0
	for video_dir in sorted(src_chunk_dir.iterdir()):
		if not video_dir.is_dir():
			continue
		src_video = video_dir / f"episode_{orig_episode:06d}.mp4"
		if not src_video.exists():
			continue
		dst_video_dir = dst_root / "videos" / f"chunk-{new_chunk:03d}" / video_dir.name
		ensure_dir(dst_video_dir)
		dst_video = dst_video_dir / f"episode_{new_episode:06d}.mp4"
		shutil.copy2(src_video, dst_video)
		copied += 1
	return copied


def build_subset_dataset_direct(
	selected: List[SelectedEpisode],
	src_root: Path,
	dst_root: Path,
	copy_stats: bool,
	copy_extra_meta_pkl: bool,
	chunks_size_out: int | None,
) -> tuple[List[EpisodeBuildResult], Dict[int, str], int]:
	meta_src = src_root / "meta"
	meta_dst = dst_root / "meta"
	ensure_dir(meta_dst)

	src_info = read_json(meta_src / "info.json")
	chunks_size_src = int(src_info["chunks_size"])
	if chunks_size_out is not None and int(chunks_size_out) != chunks_size_src:
		raise RuntimeError(
			"When keeping original indices, --chunks-size must be omitted or equal to source chunks_size"
		)
	chunks_size = chunks_size_src
	if chunks_size <= 0:
		raise RuntimeError("--chunks-size must be > 0")

	data_path_template = str(src_info["data_path"])
	task_map = load_tasks(meta_src)
	episode_meta_map = load_episode_meta(meta_src)
	# Keep full task mapping in direct mode to avoid dropping task_index entries
	# that may still appear in copied parquet files.
	used_task_map: Dict[int, str] = dict(task_map)
	results: List[EpisodeBuildResult] = []

	for sel in tqdm(selected, desc="Build LeRobot subset", unit="episode"):
		src_parquet = src_episode_parquet_path(src_root, data_path_template, sel.orig_episode, chunks_size_src)
		if not src_parquet.exists():
			raise RuntimeError(f"Missing source parquet: {src_parquet}")

		dst_parquet = dst_episode_parquet_path(dst_root, data_path_template, sel.orig_episode, chunks_size)
		ensure_dir(dst_parquet.parent)
		shutil.copy2(src_parquet, dst_parquet)

		episode_meta = episode_meta_map.get(sel.orig_episode)
		if episode_meta is None:
			raise RuntimeError(f"Missing episode meta for episode_index={sel.orig_episode}")
		episode_tasks = [str(x) for x in episode_meta.get("tasks", [])]
		episode_length = int(episode_meta.get("length", 0))

		copied_videos = copy_episode_videos(
			src_root=src_root,
			dst_root=dst_root,
			orig_episode=sel.orig_episode,
			new_episode=sel.orig_episode,
			chunks_size=chunks_size_src,
		)

		results.append(
			EpisodeBuildResult(
				orig_episode=sel.orig_episode,
				orig_chunk=sel.orig_chunk,
				length=episode_length,
				tasks=episode_tasks,
				videos_copied=int(copied_videos),
				primitive_sequence=sel.primitive_sequence,
			)
		)

	# Copy modality and optional stats/meta files.
	shutil.copy2(meta_src / "modality.json", meta_dst / "modality.json")
	# Intentionally do NOT copy stats files in direct mode. Let downstream
	# consumers (e.g. starVLA) recompute stats for the subset to avoid
	# normalization mismatch from source full-dataset statistics.
	if copy_extra_meta_pkl:
		for src in meta_src.glob("*.pkl"):
			shutil.copy2(src, meta_dst / src.name)

	return results, used_task_map, chunks_size


def build_subset_dataset_lerobot(
	selected: List[SelectedEpisode],
	src_root: Path,
	dst_root: Path,
	copy_stats: bool,
	copy_extra_meta_pkl: bool,
	chunks_size_out: int | None,
) -> tuple[List[EpisodeBuildResult], Dict[int, str], int]:
	# Use official command-line tool from docs: lerobot-edit-dataset.
	meta_src = src_root / "meta"

	src_info = read_json(meta_src / "info.json")
	src_codebase_version = str(src_info.get("codebase_version", "unknown"))
	chunks_size_src = int(src_info["chunks_size"])
	if chunks_size_out is not None and int(chunks_size_out) != chunks_size_src:
		raise RuntimeError(
			"When keeping original indices, --chunks-size must be omitted or equal to source chunks_size"
		)
	selected_episode_indices = sorted({int(sel.orig_episode) for sel in selected})
	if not selected_episode_indices:
		raise RuntimeError("No selected episodes provided for lerobot mode")

	def build_with_writer_fallback() -> tuple[List[EpisodeBuildResult], Dict[int, str], int]:
		# 0.3.x does not provide lerobot-edit-dataset; use official writer API:
		# LeRobotDataset.create -> add_frame -> save_episode
		if dst_root.exists():
			shutil.rmtree(dst_root)

		src_dataset = open_lerobot_dataset(src_root)
		try:
			fps = int(src_dataset.fps)
		except Exception:
			fps = int(src_info.get("fps", 0))
		if fps <= 0:
			raise RuntimeError("Could not determine source dataset fps for writer fallback")

		features = src_dataset.features
		use_videos = any(str(ft.get("dtype", "")) == "video" for ft in features.values())

		writer_repo_id = f"local/{dst_root.name}"
		writer = src_dataset.__class__.create(
			repo_id=writer_repo_id,
			fps=fps,
			features=features,
			root=dst_root,
			use_videos=use_videos,
		)

		default_keys = {"index", "episode_index", "frame_index", "timestamp", "task_index"}
		frame_keys = [k for k in writer.features.keys() if k not in default_keys]

		task_map = load_tasks(meta_src)
		episode_meta_map = load_episode_meta(meta_src)
		used_task_map: Dict[int, str] = {}
		results: List[EpisodeBuildResult] = []

		for sel in tqdm(selected, desc="Build LeRobot subset (writer fallback)", unit="episode"):
			ep_ds = open_lerobot_dataset_for_episode(src_root, sel.orig_episode)
			episode_tasks_set: set[str] = set()
			for i in range(len(ep_ds)):
				item = ep_ds[i]
				task_text = str(item.get("task", ""))
				if not task_text:
					task_idx = item.get("task_index")
					try:
						task_idx_int = int(task_idx.item() if hasattr(task_idx, "item") else task_idx)
					except Exception:
						task_idx_int = -1
					task_text = task_map.get(task_idx_int, "")
				if not task_text:
					raise RuntimeError(f"Missing task text for episode_index={sel.orig_episode}, frame={i}")

				frame = {k: item[k] for k in frame_keys if k in item and k != "task"}
				writer.add_frame(frame=frame, task=task_text)
				episode_tasks_set.add(task_text)

			writer.save_episode()

			episode_meta = episode_meta_map.get(sel.orig_episode)
			if episode_meta is None:
				raise RuntimeError(f"Missing episode meta for episode_index={sel.orig_episode}")
			episode_length = int(episode_meta.get("length", 0))

			for task_text in sorted(episode_tasks_set):
				for task_idx, text in task_map.items():
					if text == task_text:
						used_task_map[int(task_idx)] = text
						break

			results.append(
				EpisodeBuildResult(
					orig_episode=sel.orig_episode,
					orig_chunk=sel.orig_chunk,
					length=episode_length,
					tasks=sorted(episode_tasks_set),
					videos_copied=0,
					primitive_sequence=sel.primitive_sequence,
				)
			)

		if copy_stats:
			for name in ["stats.json", "stats_gr00t.json"]:
				src = meta_src / name
				if src.exists():
					shutil.copy2(src, dst_root / "meta" / name)
		if copy_extra_meta_pkl:
			for src in meta_src.glob("*.pkl"):
				shutil.copy2(src, dst_root / "meta" / src.name)

		return results, used_task_map, chunks_size_src

	def run_edit_dataset(cmd: List[str]) -> None:
		with _offline_hf_env():
			proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
		if proc.returncode != 0:
			stderr = proc.stderr.strip()
			if "BackwardCompatibilityError" in stderr or "NotImplementedError: Contact the maintainer" in stderr:
				raise RuntimeError(
					"lerobot-edit-dataset reported a dataset/codebase compatibility mismatch. "
					f"source codebase_version={src_codebase_version}. "
					"This aligns with v0.4.3 docs: port legacy v2 datasets to v3 before editing. "
					"Try official conversion first, then rerun split/merge:\n"
					f"python src/lerobot/datasets/v30/convert_dataset_v21_to_v30.py --repo-id {src_root.name}\n"
					f"(run from lerobot repo root, with local dataset root containing {src_root.name})."
				)
			raise RuntimeError(
				"Failed to run official lerobot-edit-dataset command. "
				f"exit={proc.returncode}; stderr={stderr}"
			)

	# Build command with local/offline hints when supported.
	try:
		help_out = subprocess.run(
			["lerobot-edit-dataset", "--help"],
			check=False,
			capture_output=True,
			text=True,
		).stdout
	except FileNotFoundError as e:
		return build_with_writer_fallback()

	def pick_flag(*candidates: str) -> str | None:
		for c in candidates:
			if c in help_out:
				return c
		return None

	repo_flag = pick_flag("--repo_id", "--repo-id")
	new_repo_flag = pick_flag("--new_repo_id", "--new-repo-id")
	root_flag = pick_flag("--root")
	mode_flag = pick_flag("--mode")
	if repo_flag is None:
		raise RuntimeError("Could not find repo_id flag in lerobot-edit-dataset --help output")

	base_cmd: List[str] = ["lerobot-edit-dataset"]
	if root_flag is not None:
		# Some 0.4.3 distributions resolve local datasets from the dataset root
		# directly (root/meta/info.json), so pass src_root to avoid path mismatch.
		base_cmd += [root_flag, str(src_root)]
	if mode_flag is not None:
		base_cmd += [mode_flag, "local"]
	supports_new_repo_id = new_repo_flag is not None

	# Avoid MAX_ARG_STRLEN by splitting the selection into smaller commands.
	chunk_size_cli = 1200
	episode_chunks = [
		selected_episode_indices[i : i + chunk_size_cli]
		for i in range(0, len(selected_episode_indices), chunk_size_cli)
	]

	part_repo_ids: List[str] = []
	for i, chunk in enumerate(episode_chunks):
		part_base = f"{dst_root.name}_part{i:03d}"
		split_name = "subset"

		cmd = list(base_cmd)
		cmd += [repo_flag, src_root.name]
		if supports_new_repo_id:
			cmd += [new_repo_flag, part_base]
		cmd += [
			"--operation.type",
			"split",
			"--operation.splits",
			json.dumps({split_name: chunk}, ensure_ascii=False),
		]
		run_edit_dataset(cmd)

		if supports_new_repo_id:
			part_repo_ids.append(f"{part_base}_{split_name}")
		else:
			# Without --new_repo_id we cannot safely create multiple parts.
			if len(episode_chunks) > 1:
				raise RuntimeError(
					"lerobot-edit-dataset does not support --new_repo_id in this environment, "
					"cannot process large episode lists safely."
				)
			part_repo_ids.append(f"{src_root.name}_{split_name}")

	# Merge temporary parts into final dataset when needed.
	if len(part_repo_ids) == 1:
		final_repo_id = part_repo_ids[0]
	else:
		merge_cmd = list(base_cmd)
		final_repo_id = dst_root.name
		merge_cmd += [
			repo_flag,
			final_repo_id,
			"--operation.type",
			"merge",
			"--operation.repo_ids",
			json.dumps(part_repo_ids, ensure_ascii=False),
		]
		run_edit_dataset(merge_cmd)

	# Resolve produced dataset path.
	candidates = [
		dst_root,
		src_root.parent / final_repo_id,
		src_root.parent / f"{final_repo_id}_subset",
		src_root.parent / f"{src_root.name}_subset",
	]
	new_root = next((p for p in candidates if p.exists() and p.is_dir()), None)
	if new_root is None:
		raise RuntimeError(
			"lerobot-edit-dataset completed but output dataset path could not be resolved. "
			f"Checked: {[str(p) for p in candidates]}"
		)

	# Materialize official split output into requested destination path.
	if dst_root.exists():
		shutil.rmtree(dst_root)
	shutil.copytree(new_root, dst_root)

	task_map = load_tasks(meta_src)
	episode_meta_map = load_episode_meta(meta_src)
	used_task_map: Dict[int, str] = {}
	results: List[EpisodeBuildResult] = []

	for sel in tqdm(selected, desc="Build LeRobot subset (lerobot tools)", unit="episode"):
		episode_meta = episode_meta_map.get(sel.orig_episode)
		if episode_meta is None:
			raise RuntimeError(f"Missing episode meta for episode_index={sel.orig_episode}")
		episode_tasks = [str(x) for x in episode_meta.get("tasks", [])]
		episode_length = int(episode_meta.get("length", 0))

		for task_text in episode_tasks:
			for task_idx, text in task_map.items():
				if text == task_text:
					used_task_map[int(task_idx)] = text
					break

		results.append(
			EpisodeBuildResult(
				orig_episode=sel.orig_episode,
				orig_chunk=sel.orig_chunk,
				length=episode_length,
				tasks=episode_tasks,
				videos_copied=0,
				primitive_sequence=sel.primitive_sequence,
			)
		)

	# Override metadata files to preserve original task_index/task strings and selection provenance.
	meta_dst = dst_root / "meta"
	ensure_dir(meta_dst)
	if copy_stats:
		for name in ["stats.json", "stats_gr00t.json"]:
			src = meta_src / name
			if src.exists():
				shutil.copy2(src, meta_dst / name)
	if copy_extra_meta_pkl:
		for src in meta_src.glob("*.pkl"):
			shutil.copy2(src, meta_dst / src.name)

	chunks_size = chunks_size_src
	return results, used_task_map, chunks_size


def write_subset_meta(
	results: List[EpisodeBuildResult],
	used_task_map: Dict[int, str],
	src_info: dict,
	chunks_size: int,
	dst_meta: Path,
) -> None:
	ensure_dir(dst_meta)

	# tasks.jsonl
	ordered_tasks = sorted(used_task_map.items(), key=lambda x: x[0])
	with (dst_meta / "tasks.jsonl").open("w", encoding="utf-8") as f:
		for idx, text in ordered_tasks:
			f.write(json.dumps({"task_index": int(idx), "task": text}, ensure_ascii=False) + "\n")

	# episodes.jsonl
	with (dst_meta / "episodes.jsonl").open("w", encoding="utf-8") as f:
		for r in results:
			row = {
				"episode_index": int(r.orig_episode),
				"tasks": r.tasks,
				"length": int(r.length),
			}
			f.write(json.dumps(row, ensure_ascii=False) + "\n")

	# info.json
	total_episodes = len(results)
	total_frames = int(sum(r.length for r in results))
	total_videos = int(sum(r.videos_copied for r in results))
	total_tasks = len(used_task_map)
	max_chunk = max((r.orig_episode // chunks_size for r in results), default=-1)
	total_chunks = int(max_chunk + 1) if max_chunk >= 0 else 0

	new_info = dict(src_info)
	new_info["total_episodes"] = int(total_episodes)
	new_info["total_frames"] = int(total_frames)
	new_info["total_tasks"] = int(total_tasks)
	new_info["total_videos"] = int(total_videos)
	new_info["total_chunks"] = int(total_chunks)
	new_info["chunks_size"] = int(chunks_size)
	new_info["splits"] = {"train": f"0:{total_episodes}"}
	write_json(dst_meta / "info.json", new_info)

	# Keep a provenance mapping for reproducibility/debugging.
	write_selection_mapping(results, dst_meta)


def main() -> None:
	args = parse_args()
	source_datasets = resolve_source_datasets(args)
	if len(source_datasets) > 1 and args.dst_root is None:
		raise RuntimeError("For multi-dataset selection, please set --dst-root")

	default_dataset_name = args.default_dataset_name
	if default_dataset_name is None and len(source_datasets) == 1:
		default_dataset_name = next(iter(source_datasets.keys()))

	selected = load_selected(args.selected_jsonl, default_dataset_name=default_dataset_name)
	selected_by_dataset = group_selected_by_dataset(selected)

	unknown = sorted(set(selected_by_dataset.keys()) - set(source_datasets.keys()))
	if unknown:
		raise RuntimeError(
			"Found dataset_name in selected jsonl not present in source dataset mapping: "
			+ ", ".join(unknown)
		)

	total_results = 0
	for dataset_name in sorted(selected_by_dataset.keys()):
		dataset_selected = selected_by_dataset[dataset_name]
		src_root = source_datasets[dataset_name]

		if args.dst_root is not None:
			dst_root = args.dst_root / dataset_name
		else:
			dst_root = args.dst_dataset

		ensure_dir(dst_root)
		ensure_dir(dst_root / "data")
		ensure_dir(dst_root / "videos")

		src_info = read_json(src_root / "meta" / "info.json")
		if args.build_mode == "direct":
			results, used_task_map, chunks_size = build_subset_dataset_direct(
				selected=dataset_selected,
				src_root=src_root,
				dst_root=dst_root,
				copy_stats=args.copy_stats,
				copy_extra_meta_pkl=args.copy_extra_meta_pkl,
				chunks_size_out=args.chunks_size,
			)
		else:
			results, used_task_map, chunks_size = build_subset_dataset_lerobot(
				selected=dataset_selected,
				src_root=src_root,
				dst_root=dst_root,
				copy_stats=args.copy_stats,
				copy_extra_meta_pkl=args.copy_extra_meta_pkl,
				chunks_size_out=args.chunks_size,
			)

		if args.build_mode == "direct":
			write_subset_meta(
				results=results,
				used_task_map=used_task_map,
				src_info=src_info,
				chunks_size=chunks_size,
				dst_meta=dst_root / "meta",
			)
		else:
			# Keep lerobot-produced metadata intact; only append provenance mapping.
			ensure_dir(dst_root / "meta")
			write_selection_mapping(results, dst_root / "meta")

		total_results += len(results)
		print(f"Done. dataset={dataset_name}, selected={len(results)}, output={dst_root}")

	print(f"Done. Selected episodes total: {total_results}")
	print(f"Build mode: {args.build_mode}")
	if args.build_mode == "direct":
		print("  - data/: copied parquet episodes with original indices")
		print("  - videos/: copied matching episode mp4 files with original episode names")
		print("  - meta/info.json, episodes.jsonl, tasks.jsonl, modality.json")
		print("  - meta/stats.json and meta/stats_gr00t.json are NOT copied (recommended for subset)")
	else:
		print("  - data/videos/meta: written via lerobot dataset writer")
		print("  - meta/selection_mapping.jsonl: added provenance mapping")
	if args.copy_stats and args.build_mode != "direct":
		print("  - meta/stats.json and meta/stats_gr00t.json copied from source (not recomputed)")
	if args.copy_extra_meta_pkl:
		print("  - meta/*.pkl copied from source as-is")


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Build LeRobot subset dataset from select.py output jsonl")
	p.add_argument(
		"--build-mode",
		type=str,
		default="direct",
		choices=["direct", "lerobot"],
		help="Subset build mode: direct=file-level copy; lerobot=load source via lerobot package",
	)
	p.add_argument(
		"--selected-jsonl",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/selected_episodes_26d5k_unsim.jsonl"),
		help="Input jsonl generated by select.py",
	)
	p.add_argument(
		"--src-dataset",
		type=Path,
		default=Path("/mnt/project_ai4edu/share/datasets/OpenX-LeRobot/bridge_orig_lerobot"),
		help="Single source LeRobot dataset root (legacy single-dataset mode)",
	)
	p.add_argument(
		"--src-datasets",
		type=Path,
		nargs="+",
		default=None,
		help="Multiple source LeRobot dataset roots; when set, each selected line uses dataset_name to route source",
	)
	p.add_argument(
		"--dataset-names",
		type=str,
		nargs="+",
		default=None,
		help="Optional dataset names aligned with --src-datasets; default uses each root folder name",
	)
	p.add_argument(
		"--default-dataset-name",
		type=str,
		default=None,
		help="Fallback dataset_name for legacy selected jsonl without dataset_name",
	)
	p.add_argument(
		"--dst-dataset",
		type=Path,
		default=Path("/mnt/project_ai4edu/share/datasets/OpenX-LeRobot-selected/bridge_orig_lerobot_select_26d5k_unsim"),
		help="Destination LeRobot dataset root for single-dataset mode",
	)
	p.add_argument(
		"--dst-root",
		type=Path,
		default=None,
		help="Destination root for multi-dataset mode; outputs to <dst-root>/<dataset_name>",
	)
	p.add_argument(
		"--chunks-size",
		type=int,
		default=None,
		help="Chunk size for output episodes; default uses source info.json chunks_size",
	)
	p.add_argument(
		"--copy-stats",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="Copy stats.json/stats_gr00t.json from source meta (used in lerobot mode; ignored in direct mode)",
	)
	p.add_argument(
		"--copy-extra-meta-pkl",
		action=argparse.BooleanOptionalAction,
		default=False,
		help="Copy optional meta/*.pkl files as-is (may be stale for subset)",
	)
	return p.parse_args()

if __name__ == "__main__":
	main()
