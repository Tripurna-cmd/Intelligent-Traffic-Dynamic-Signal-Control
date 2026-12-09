
import cv2
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = (
    PROJECT_ROOT / "datasets" / "songdo_traffic" / "videos"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "songdo_frames"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

videos = sorted(VIDEO_DIR.glob("*.mp4"))

print("=" * 60)
print("SONGDO TRAFFIC DATASET VERIFICATION")
print("=" * 60)

if not videos:
    print("ERROR: No video files found.")
    raise SystemExit(1)

print(f"\nTotal videos found: {len(videos)}")

successful = 0

for index, video_path in enumerate(videos, start=1):

    print("\n" + "-" * 60)
    print(f"VIDEO {index}: {video_path.name}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("ERROR: Unable to open video.")
        cap.release()
        continue

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = frames / fps if fps > 0 else 0
    size_mb = video_path.stat().st_size / 1024**2

    print(f"Resolution   : {width} x {height}")
    print(f"FPS          : {fps:.2f}")
    print(f"Total Frames : {frames}")
    print(f"Duration     : {duration:.2f} seconds")
    print(f"File Size    : {size_mb:.2f} MiB")

    # Extract a frame from the middle of the video
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames // 2)

    ret, frame = cap.read()

    if ret:

        output_path = OUTPUT_DIR / (
            video_path.stem + ".jpg"
        )

        saved = cv2.imwrite(str(output_path), frame)

        if saved:
            print("Frame Status : SUCCESS")
            print(f"Saved Frame  : {output_path}")
            successful += 1
        else:
            print("ERROR: Could not save frame.")

    else:
        print("ERROR: Could not read video frame.")

    cap.release()

print("\n" + "=" * 60)
print("DATASET VERIFICATION COMPLETED")
print(f"Successful videos: {successful}/{len(videos)}")
print(f"Extracted frames: {OUTPUT_DIR}")
print("=" * 60)
