#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
from tqdm import tqdm

@dataclass
class SegConfig:
	version: int = 2
	xyz_sign_eps: float = 1e-6
	confirm_frames: int = 2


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

	gripper_col = 7 if action.shape[1] > 7 else 6
	gripper_cmd = (action[:, gripper_col] > 0.5).astype(np.int32)

	for i in range(1, n):
		# Rule 1: xyz sign flip on smoothed pose velocity,
		# confirmed only when two consecutive frames are in opposite direction.
		# if i >= 2 and has_confirmed_sign_flip(
		# 	pose_diff[i - 1, :3],
		# 	pose_diff[i:, :3],
		# 	cfg.xyz_sign_eps,
		# 	cfg.confirm_frames,
		# ):
		# 	add_split(i)


		# Rule 2: gripper uses binary command only (1=open, 0=close).
		# State change is confirmed only when next frame keeps the new state.
		if has_confirmed_gripper_flip(
			int(gripper_cmd[i - 1]),
			gripper_cmd[i:],
			cfg.confirm_frames,
		):
			add_split(i)

	return seg_starts


def read_episode_arrays(parquet_file: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
	df = pd.read_parquet(parquet_file, columns=["observation.state", "action", "frame_index", "episode_index", "index"])
	pose = np.asarray(df["observation.state"].to_list(), dtype=np.float64)
	action = np.asarray(df["action"].to_list(), dtype=np.float64)
	if pose.ndim != 2 or pose.shape[1] < 6:
		raise ValueError(f"Invalid observation.state shape in {parquet_file}: {pose.shape}")
	if action.ndim != 2 or action.shape[1] < 7:
		raise ValueError(f"Invalid action shape in {parquet_file}: {action.shape}")
	return pose[:, :6], action, df


def iter_episode_files(data_root: Path) -> Iterable[Path]:
	data_dir = data_root / "data"
	for chunk_dir in sorted(data_dir.glob("chunk-*")):
		for ep in sorted(chunk_dir.glob("episode_*.parquet")):
			yield ep


def process_dataset(data_root: Path, output_jsonl: Path, cfg: SegConfig, max_episodes: int | None = None) -> None:
	if cfg.version != 2:
		raise NotImplementedError(f"Only LeRobot v2 is implemented now, got version={cfg.version}")

	output_jsonl.parent.mkdir(parents=True, exist_ok=True)

	episode_count = 0
	segment_count = 0
	episode_files = list(iter_episode_files(data_root))

	with output_jsonl.open("w", encoding="utf-8") as wf:
		for ep_file in tqdm(episode_files, total=len(episode_files), desc="Segment episodes"):
			pose6, action, df = read_episode_arrays(ep_file)
			pose6_smoothed = smooth_pose6(pose6)
			starts = collect_segment_starts(pose6_smoothed, action, cfg)

			chunk_name = ep_file.parent.name
			for s in starts:
				row = df.iloc[s]
				rec = {
					"chunk": chunk_name,
					"frame_index": int(row["frame_index"]),
					"episode_index": int(row["episode_index"]),
					"index": int(row["index"]),
				}
				wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
				segment_count += 1

			episode_count += 1
			if max_episodes is not None and episode_count >= max_episodes:
				break

	print(f"Done. episodes={episode_count}, segments={segment_count}, output={output_jsonl}")


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Segment LeRobot v2 episodes by gripper/pose atomic actions.")
	p.add_argument("--data-root", type=Path, default=Path("/mnt/project_eai/datasets/oxe/oxe/bridge_orig_lerobot"), help="LeRobot dataset root path")
	p.add_argument("--output-jsonl", type=Path, default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/oxe_bridge_segments.jsonl"), help="Output jsonl path")
	p.add_argument("--version", type=int, default=2, help="LeRobot codebase major version (default: 2)")

	p.add_argument("--xyz-sign-eps", type=float, default=1e-3, help="Zero tolerance for xyz sign flip")
	p.add_argument("--confirm-frames", type=int, default=5, help="Consecutive frames required to confirm reversal/state change")

	p.add_argument("--max-episodes", type=int, default=None, help="Only process first N episodes for quick test")
	return p.parse_args()


def main() -> None:
	args = parse_args()
	cfg = SegConfig(
		version=args.version,
		xyz_sign_eps=args.xyz_sign_eps,
		confirm_frames=max(1, args.confirm_frames),
	)
	process_dataset(args.data_root, args.output_jsonl, cfg, max_episodes=args.max_episodes)


if __name__ == "__main__":
	main()
