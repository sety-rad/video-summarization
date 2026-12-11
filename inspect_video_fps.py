import cv2
from pathlib import Path

video_dir = Path("data/raw/videos/video")

video_ids = [
    "AwmHb44_ouw",
    "98MoyGZKHXc",
    "J0nA4VgnoCo",
    "gzDbaEs1Rlg",
    "XzYM3PfTM4w",
]

for video_id in video_ids:
    path = video_dir / f"{video_id}.mp4"

    cap = cv2.VideoCapture(str(path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = frame_count / fps if fps > 0 else 0

    print(f"\nVideo: {video_id}")
    print(f"FPS: {fps:.2f}")
    print(f"Frames: {frame_count}")
    print(f"Duration: {duration:.2f} seconds")

    cap.release()