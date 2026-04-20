#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2


def find_ffmpeg() -> Path:
	local = Path("/mnt/project_eai/bin/ffmpeg")
	if local.exists():
		return local
	ffmpeg_in_path = shutil.which("ffmpeg")
	if ffmpeg_in_path:
		return Path(ffmpeg_in_path)
	raise RuntimeError("ffmpeg not found. Please install ffmpeg or provide /mnt/project_eai/bin/ffmpeg")


def transcode_to_h264(input_video: Path, temp_dir: Path) -> Path:
	"""Transcode to H264 with software decode to avoid AV1 hardware decode issues."""
	ffmpeg = find_ffmpeg()
	output_video = temp_dir / f"{input_video.stem}.h264.mp4"
	cmd = [
		str(ffmpeg),
		"-y",
		"-hwaccel",
		"none",
		"-i",
		str(input_video),
		"-an",
		"-c:v",
		"libx264",
		"-pix_fmt",
		"yuv420p",
		"-movflags",
		"+faststart",
		str(output_video),
	]

	result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if result.returncode != 0:
		raise RuntimeError(f"ffmpeg transcode failed for {input_video}:\n{result.stderr}")
	return output_video


def open_capture(video_path: Path) -> cv2.VideoCapture:
	return cv2.VideoCapture(
		str(video_path),
		cv2.CAP_FFMPEG,
		[cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE],
	)


def load_segment_starts(jsonl_path: Path) -> dict[tuple[str, int], list[int]]:
	"""Return {(chunk, episode_index): sorted_unique_frame_starts} from jsonl."""
	episode_to_starts: dict[tuple[str, int], list[int]] = defaultdict(list)
	with jsonl_path.open("r", encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			rec = json.loads(line)
			chunk = str(rec["chunk"])
			episode_index = int(rec["episode_index"])
			frame_index = int(rec["frame_index"])
			episode_to_starts[(chunk, episode_index)].append(frame_index)

	for key, starts in episode_to_starts.items():
		uniq_sorted = sorted(set(starts))
		if not uniq_sorted or uniq_sorted[0] != 0:
			uniq_sorted = [0] + uniq_sorted
		episode_to_starts[key] = uniq_sorted
	return episode_to_starts


def infer_segment_id(frame_idx: int, starts: list[int]) -> int:
	"""1-based segment id for current frame."""
	seg_id = 1
	for i, s in enumerate(starts):
		if frame_idx >= s:
			seg_id = i + 1
		else:
			break
	return seg_id


def render_episode(
	input_video: Path,
	output_video: Path,
	starts: list[int],
	font_scale: float = 1.0,
	thickness: int = 2,
) -> None:
	temp_dir: Path | None = None
	cap = open_capture(input_video)
	if not cap.isOpened():
		raise RuntimeError(f"Cannot open video: {input_video}")

	ok, first_frame = cap.read()
	if not ok:
		cap.release()
		temp_dir = Path(tempfile.mkdtemp(prefix="visseg_"))
		transcoded = transcode_to_h264(input_video, temp_dir)
		cap = open_capture(transcoded)
		if not cap.isOpened():
			shutil.rmtree(temp_dir, ignore_errors=True)
			raise RuntimeError(f"Cannot open transcoded video: {transcoded}")
		ok, first_frame = cap.read()
		if not ok:
			cap.release()
			shutil.rmtree(temp_dir, ignore_errors=True)
			raise RuntimeError(f"Cannot read frames even after transcoding: {input_video}")

	fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
	width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or int(first_frame.shape[1])
	height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or int(first_frame.shape[0])

	output_video.parent.mkdir(parents=True, exist_ok=True)
	fourcc = cv2.VideoWriter_fourcc(*"mp4v")
	writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
	if not writer.isOpened():
		cap.release()
		if temp_dir is not None:
			shutil.rmtree(temp_dir, ignore_errors=True)
		raise RuntimeError(f"Cannot create output video: {output_video}")

	try:
		frame_idx = 0
		frame = first_frame
		while True:
			seg_id = infer_segment_id(frame_idx, starts)
			text = f"segment: {seg_id}"

			# left-top black background + white text
			cv2.rectangle(frame, (10, 10), (260, 55), (0, 0, 0), -1)
			cv2.putText(
				frame,
				text,
				(18, 43),
				cv2.FONT_HERSHEY_SIMPLEX,
				font_scale,
				(255, 255, 255),
				thickness,
				cv2.LINE_AA,
			)

			writer.write(frame)
			frame_idx += 1

			ok, frame = cap.read()
			if not ok:
				break
	finally:
		cap.release()
		writer.release()
		if temp_dir is not None:
			shutil.rmtree(temp_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Visualize segment ids on LeRobot episode videos.")
	p.add_argument(
		"--segments-jsonl",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/output_gripper_pose.jsonl"),
		help="Segmentation jsonl from gripper_pose_seg.py",
	)
	p.add_argument(
		"--data-root",
		type=Path,
		default=Path("/mnt/project_eai/datasets/oxe/oxe/bridge_orig_lerobot"),
		help="LeRobot dataset root",
	)
	p.add_argument(
		"--video-key",
		type=str,
		default="observation.images.image_0",
		help="Video stream key under videos/chunk-xxx/",
	)
	p.add_argument(
		"--output-dir",
		type=Path,
		default=Path("/mnt/project_eai/wct/RoboDataSelection/outputs/visual_segments"),
		help="Directory to save annotated videos",
	)
	p.add_argument("--max-episodes", type=int, default=None, help="Only visualize first N episodes")
	return p.parse_args()


def main() -> None:
	args = parse_args()
	episode_to_starts = load_segment_starts(args.segments_jsonl)

	count = 0
	for (chunk, episode_index), starts in sorted(episode_to_starts.items()):
		video_name = f"episode_{episode_index:06d}.mp4"
		input_video = args.data_root / "videos" / chunk / args.video_key / video_name
		output_video = args.output_dir / chunk / args.video_key / video_name

		if not input_video.exists():
			print(f"[Skip] Missing video: {input_video}")
			continue

		render_episode(input_video, output_video, starts)
		print(f"[OK] {input_video} -> {output_video}")

		count += 1
		if args.max_episodes is not None and count >= args.max_episodes:
			break

	print(f"Done. visualized episodes: {count}")


if __name__ == "__main__":
	main()

