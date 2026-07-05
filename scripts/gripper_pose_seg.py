#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

@dataclass
class SegConfig:
	version: int = 2
	xyz_sign_eps: float = 1e-6
	confirm_frames: int = 2
	split_control: str = "gripper"


def wrap_to_pi(x: np.ndarray) -> np.ndarray:
	return (x + np.pi) % (2.0 * np.pi) - np.pi


def sliding_median(arr: np.ndarray, window: int) -> np.ndarray:
	if window <= 1:
		return arr.copy()
	pad = window // 2
	padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
	out = np.empty_like(arr)
	for i in range(arr.shape[0]):
		out[i] = np.median(padded[i : i + window], axis=0)
	return out


def sliding_mean(arr: np.ndarray, window: int) -> np.ndarray:
	if window <= 1:
		return arr.copy()
	pad = window // 2
	padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
	out = np.empty_like(arr)
	for i in range(arr.shape[0]):
		out[i] = padded[i : i + window].mean(axis=0)
	return out


def smooth_pose6(pose6: np.ndarray) -> np.ndarray:
	med = sliding_median(pose6, window=3)
	return sliding_mean(med, window=5)


def has_sign_flip(prev_xyz: np.ndarray, curr_xyz: np.ndarray, eps: float) -> bool:
	prev = np.where(np.abs(prev_xyz) <= eps, 0.0, prev_xyz)
	curr = np.where(np.abs(curr_xyz) <= eps, 0.0, curr_xyz)
	return bool(np.any((prev * curr) < 0.0))


def has_confirmed_sign_flip(
	prev_xyz: np.ndarray,
	future_xyz: np.ndarray,
	eps: float,
	confirm_frames: int,
) -> bool:
	"""For frame i, require i..i+N-1 all be opposite to frame i-1."""
	if confirm_frames <= 0:
		return False
	if future_xyz.shape[0] < confirm_frames:
		confirm_frames = future_xyz.shape[0]

	prev = np.where(np.abs(prev_xyz) <= eps, 0.0, np.sign(prev_xyz))
	future = np.where(np.abs(future_xyz[:confirm_frames]) <= eps, 0.0, np.sign(future_xyz[:confirm_frames]))
	all_opposite = np.all(future == (-prev), axis=0)
	return bool(np.any((prev != 0.0) & all_opposite))


def has_confirmed_gripper_flip(prev_cmd: int, future_cmd: np.ndarray, confirm_frames: int) -> bool:
	"""For frame i, require i..i+N-1 all differ from frame i-1 command."""
	if confirm_frames <= 0:
		return False
	if future_cmd.shape[0] < confirm_frames:
		confirm_frames = future_cmd.shape[0]
	return bool(np.all(future_cmd[:confirm_frames] != prev_cmd))


def collect_segment_starts(
	pose6_smoothed: np.ndarray,
	action: np.ndarray,
	cfg: SegConfig,
	dex_hand_slices: Tuple[slice, slice] | None = None,
) -> List[int]:
	n = pose6_smoothed.shape[0]
	if n <= 1:
		return [0] if n == 1 else []

	seg_starts = [0]
	seen = {0}

	def add_split(idx: int) -> None:
		if idx not in seen:
			seen.add(idx)
			seg_starts.append(idx)

	# xyz: use smoothed pose diff, sign flip -> split at current frame i.
	pose_diff = np.zeros((n, 6), dtype=np.float64)
	pose_diff[1:] = pose6_smoothed[1:] - pose6_smoothed[:-1]

	if cfg.split_control == "gripper":
		gripper_col = 7 if action.shape[1] > 7 else 6
		gripper_cmd = (action[:, gripper_col] > 0.5).astype(np.int32)
	else:
		if dex_hand_slices is None:
			raise RuntimeError("dexterous_hand split requires hand slices from modality.json")
		left_slice, right_slice = dex_hand_slices
		left_cmd = (action[:, left_slice].mean(axis=1) > 0.0).astype(np.int32)
		right_cmd = (action[:, right_slice].mean(axis=1) > 0.0).astype(np.int32)

	for i in range(1, n):
		if cfg.split_control == "gripper":
			# Rule: gripper uses binary command only (1=open, 0=close).
			# State change is confirmed only when next frame keeps the new state.
			if has_confirmed_gripper_flip(
				int(gripper_cmd[i - 1]),
				gripper_cmd[i:],
				cfg.confirm_frames,
			):
				add_split(i)
		else:
			# Rule: dexterous hands use sign(mean(first 5 dims)) as open/close command.
			# If either hand changes state and is confirmed, split at current frame.
			left_flip = has_confirmed_gripper_flip(
				int(left_cmd[i - 1]),
				left_cmd[i:],
				cfg.confirm_frames,
			)
			right_flip = has_confirmed_gripper_flip(
				int(right_cmd[i - 1]),
				right_cmd[i:],
				cfg.confirm_frames,
			)
			if left_flip or right_flip:
				add_split(i)

	return seg_starts


def resolve_dex_hand_slices(data_root: Path) -> Tuple[slice, slice]:
	modality_file = data_root / "meta" / "modality.json"
	if not modality_file.exists():
		raise RuntimeError(f"modality.json not found for dexterous_hand split: {modality_file}")

	with modality_file.open("r", encoding="utf-8") as f:
		modality = json.load(f)
	action_modal = modality.get("action", {})

	left_meta = action_modal.get("left_hand") or action_modal.get("lefthand")
	right_meta = action_modal.get("right_hand") or action_modal.get("righthand")
	if left_meta is None or right_meta is None:
		raise RuntimeError(
			"dexterous_hand split requires action.left_hand/right_hand (or lefthand/righthand) in modality.json"
		)

	l_start = int(left_meta["start"])
	l_end = int(left_meta["end"])
	r_start = int(right_meta["start"])
	r_end = int(right_meta["end"])
	if (l_end - l_start) < 5 or (r_end - r_start) < 5:
		raise RuntimeError(
			"dexterous_hand split requires at least 5 dims for both left and right hand action"
		)

	return slice(l_start, l_start + 5), slice(r_start, r_start + 5)


def read_episode_arrays(parquet_file: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, List[str]]:
	df = pd.read_parquet(parquet_file)

	if "observation.state" not in df.columns or "action" not in df.columns:
		raise ValueError(f"Missing required columns in {parquet_file}; need observation.state and action")

	index_columns = [c for c in df.columns if "index" in c.lower()]
	if not index_columns:
		raise ValueError(f"No index-like columns found in {parquet_file}")

	df = df[["observation.state", "action", *index_columns]]
	pose = np.asarray(df["observation.state"].to_list(), dtype=np.float64)
	action = np.asarray(df["action"].to_list(), dtype=np.float64)
	if pose.ndim != 2 or pose.shape[1] < 6:
		raise ValueError(f"Invalid observation.state shape in {parquet_file}: {pose.shape}")
	if action.ndim != 2 or action.shape[1] < 7:
		raise ValueError(f"Invalid action shape in {parquet_file}: {action.shape}")
	return pose[:, :6], action, df, index_columns


def iter_episode_files(data_root: Path) -> Iterable[Path]:
	data_dir = data_root / "data"
	for chunk_dir in sorted(data_dir.glob("chunk-*")):
		for ep in sorted(chunk_dir.glob("episode_*.parquet")):
			yield ep


def _resolve_dataset_specs(
	data_root: Path,
	data_roots: Sequence[Path] | None,
	dataset_names: Sequence[str] | None,
) -> List[Tuple[str, Path]]:
	roots = list(data_roots) if data_roots else [data_root]
	if dataset_names is not None and len(dataset_names) != len(roots):
		raise RuntimeError("--dataset-names length must match number of dataset roots")

	specs: List[Tuple[str, Path]] = []
	for i, root in enumerate(roots):
		name = str(dataset_names[i]) if dataset_names is not None else root.name
		specs.append((name, root))
	return specs


def process_datasets(
	dataset_specs: List[Tuple[str, Path]],
	output_jsonl: Path,
	cfg: SegConfig,
	max_episodes: int | None = None,
) -> None:
	if cfg.version != 2:
		raise NotImplementedError(f"Only LeRobot v2 is implemented now, got version={cfg.version}")

	output_jsonl.parent.mkdir(parents=True, exist_ok=True)

	episode_count = 0
	segment_count = 0

	with output_jsonl.open("w", encoding="utf-8") as wf:
		for dataset_name, data_root in dataset_specs:
			dex_hand_slices = None
			if cfg.split_control == "dexterous_hand":
				dex_hand_slices = resolve_dex_hand_slices(data_root)

			episode_files = list(iter_episode_files(data_root))
			for ep_file in tqdm(
				episode_files,
				total=len(episode_files),
				desc=f"Segment episodes [{dataset_name}]",
			):
				pose6, action, df, index_columns = read_episode_arrays(ep_file)
				pose6_smoothed = smooth_pose6(pose6)
				starts = collect_segment_starts(pose6_smoothed, action, cfg, dex_hand_slices=dex_hand_slices)

				chunk_name = ep_file.parent.name
				for s in starts:
					row = df.iloc[s]
					rec = {
						"dataset_name": dataset_name,
						"chunk": chunk_name,
					}
					for col in index_columns:
						val = row[col]
						try:
							rec[col] = int(val)
						except Exception:
							rec[col] = val.item() if hasattr(val, "item") else val
					wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
					segment_count += 1

				episode_count += 1
				if max_episodes is not None and episode_count >= max_episodes:
					break
			if max_episodes is not None and episode_count >= max_episodes:
				break

	print(f"Done. episodes={episode_count}, segments={segment_count}, output={output_jsonl}")


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Segment LeRobot v2 episodes by gripper/pose atomic actions.")
	p.add_argument("--data-root", type=Path, default=Path("/mnt/project_eai/datasets/oxe/oxe/bridge_orig_lerobot"), help="LeRobot dataset root path")
	p.add_argument(
		"--data-roots",
		type=Path,
		nargs="+",
		default=None,
		help="Multiple LeRobot dataset root paths; overrides --data-root when set",
	)
	p.add_argument(
		"--dataset-names",
		type=str,
		nargs="+",
		default=None,
		help="Optional dataset names aligned with --data-roots; default uses each root folder name",
	)
	p.add_argument("--output-jsonl", type=Path, default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/oxe_bridge_segments.jsonl"), help="Output jsonl path")
	p.add_argument("--version", type=int, default=2, help="LeRobot codebase major version (default: 2)")

	p.add_argument("--xyz-sign-eps", type=float, default=1e-3, help="Zero tolerance for xyz sign flip")
	p.add_argument("--confirm-frames", type=int, default=5, help="Consecutive frames required to confirm reversal/state change")
	p.add_argument(
		"--split-control",
		type=str,
		default="gripper",
		choices=["gripper", "dexterous_hand"],
		help="Segmentation control signal: gripper (default) or dexterous_hand",
	)

	p.add_argument("--max-episodes", type=int, default=None, help="Only process first N episodes for quick test")
	return p.parse_args()


def main() -> None:
	args = parse_args()
	cfg = SegConfig(
		version=args.version,
		xyz_sign_eps=args.xyz_sign_eps,
		confirm_frames=max(1, args.confirm_frames),
		split_control=args.split_control,
	)
	dataset_specs = _resolve_dataset_specs(
		data_root=args.data_root,
		data_roots=args.data_roots,
		dataset_names=args.dataset_names,
	)
	process_datasets(
		dataset_specs=dataset_specs,
		output_jsonl=args.output_jsonl,
		cfg=cfg,
		max_episodes=args.max_episodes,
	)


if __name__ == "__main__":
	main()
