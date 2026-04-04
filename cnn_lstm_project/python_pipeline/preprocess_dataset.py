from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SHOW_PROGRESS = sys.stderr.isatty()

from python_pipeline.common import (
    RAW_ROOT,
    SELECTED_CLASSES,
    cache_root,
    ensure_dir,
    select_rows,
    set_seed,
    write_json,
    write_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess UCF101 videos into fixed frame sequences.")
    parser.add_argument("--train-limit-per-class", type=int, default=40)
    parser.add_argument("--test-limit-per-class", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sample_indices(total_frames: int, sequence_length: int) -> list[int]:
    if total_frames <= 0:
        raise ValueError("Video has no readable frames.")
    if sequence_length == 1:
        return [0]
    return [
        round(index * (total_frames - 1) / (sequence_length - 1))
        for index in range(sequence_length)
    ]


def load_all_frames(video_path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(rgb)
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"Could not read frames from {video_path}")
    return frames


def preprocess_video(
    video_path: Path,
    output_path: Path,
    image_size: int,
    sequence_length: int,
    force: bool,
) -> tuple[int, int]:
    if output_path.exists() and not force:
        with np.load(output_path) as cached:
            frames = cached["frames"]
        return int(frames.shape[0]), int(frames.shape[1])

    all_frames = load_all_frames(video_path)
    indices = sample_indices(len(all_frames), sequence_length)
    sampled_frames = []
    for index in indices:
        resized = cv2.resize(
            all_frames[index],
            (image_size, image_size),
            interpolation=cv2.INTER_AREA,
        )
        sampled_frames.append(resized.astype(np.uint8))

    frames_array = np.stack(sampled_frames, axis=0)
    ensure_dir(output_path.parent)
    np.savez_compressed(output_path, frames=frames_array)
    return int(frames_array.shape[0]), int(frames_array.shape[1])


def build_manifest(
    split: str,
    rows: list[dict[str, str]],
    image_size: int,
    sequence_length: int,
    force: bool,
) -> list[dict]:
    cache_dir = cache_root(image_size, sequence_length)
    split_cache_dir = cache_dir / split
    manifest_rows: list[dict] = []

    for row in tqdm(rows, desc=f"Preprocessing {split}", unit="video", disable=not SHOW_PROGRESS):
        label = row["tag"]
        video_name = row["video_name"]
        video_stem = Path(video_name).stem
        video_path = RAW_ROOT / split / video_name
        output_path = split_cache_dir / label / f"{video_stem}.npz"

        frames_count, frame_size = preprocess_video(
            video_path=video_path,
            output_path=output_path,
            image_size=image_size,
            sequence_length=sequence_length,
            force=force,
        )

        manifest_rows.append(
            {
                "split": split,
                "label": label,
                "video_name": video_name,
                "cache_path": str(output_path),
                "frames_count": frames_count,
                "frame_size": frame_size,
            }
        )

    return manifest_rows


def main() -> None:
    args = parse_args()
    set_seed()

    train_rows = select_rows("train", SELECTED_CLASSES, args.train_limit_per_class)
    test_rows = select_rows("test", SELECTED_CLASSES, args.test_limit_per_class)
    cache_dir = cache_root(args.image_size, args.sequence_length)
    ensure_dir(cache_dir)

    train_manifest = build_manifest(
        split="train",
        rows=train_rows,
        image_size=args.image_size,
        sequence_length=args.sequence_length,
        force=args.force,
    )
    test_manifest = build_manifest(
        split="test",
        rows=test_rows,
        image_size=args.image_size,
        sequence_length=args.sequence_length,
        force=args.force,
    )

    write_manifest(cache_dir / "train_manifest.json", train_manifest)
    write_manifest(cache_dir / "test_manifest.json", test_manifest)
    write_json(
        cache_dir / "preprocess_config.json",
        {
            "classes": SELECTED_CLASSES,
            "train_limit_per_class": args.train_limit_per_class,
            "test_limit_per_class": args.test_limit_per_class,
            "image_size": args.image_size,
            "sequence_length": args.sequence_length,
            "train_videos": len(train_manifest),
            "test_videos": len(test_manifest),
        },
    )

    print(f"Preprocessed {len(train_manifest)} train videos and {len(test_manifest)} test videos.")
    print(f"Cached sequences are stored in: {cache_dir}")


if __name__ == "__main__":
    main()
