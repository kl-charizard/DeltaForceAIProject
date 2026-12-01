"""Extract training frames from gameplay videos.

    python video.py
    python video.py --interval 0.5 --crop center_square --size 640

Handles Chinese/non-ASCII video filenames (cv2.VideoCapture cannot open them on
Windows) and writes ASCII-only frame names, because ultralytics reads training
images with cv2.imread and silently skips non-ASCII paths.
"""

from __future__ import annotations

import argparse
import sys

from dfa import paths
from dfa.dataset import extract_frames, list_videos
from dfa.settings import AppSettings


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frames from videos")
    parser.add_argument("--video-dir", default=str(paths.VIDEO_DIR))
    parser.add_argument("--out", default=str(paths.FRAMES_DIR))
    parser.add_argument("--interval", type=float, default=None, help="seconds between saved frames")
    parser.add_argument("--crop", choices=["full", "center_square"], default=None)
    parser.add_argument("--size", type=int, default=None, help="crop size for center_square")
    parser.add_argument("--max-per-video", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    settings = AppSettings.load()
    video_dir = paths.resolve(args.video_dir)
    videos = list_videos(video_dir)
    if not videos:
        print(f"No videos in {video_dir}")
        print("Drop .mp4/.mkv/.avi files there and run again.")
        return 1

    print(f"Found {len(videos)} video(s) in {video_dir}")
    report = extract_frames(
        video_dir,
        paths.resolve(args.out),
        interval_seconds=args.interval or settings.dataset.frame_interval,
        crop_mode=args.crop or settings.dataset.crop_mode,
        crop_size=args.size or settings.dataset.crop_size,
        max_frames_per_video=args.max_per_video or settings.dataset.max_frames_per_video,
        progress=lambda done, total, name: print(f"  [{done}/{total}] {name}"),
    )
    print(report.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
