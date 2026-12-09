
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = ROOT / "videos" / "north.avi"

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    print("ERROR: Cannot open video")
    exit(1)

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 10

delay = max(1, int(1000 / fps))
frame_count = 0

print("=" * 50)
print("TRAFFIC VIDEO INPUT TEST")
print("=" * 50)
print("Video:", VIDEO_PATH.name)
print("FPS:", fps)
print("Press Q to close the video window.")

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Video completed.")
            break

        frame_count += 1

        frame = cv2.resize(frame, (960, 540))

        cv2.rectangle(
            frame, (10, 10), (390, 85),
            (0, 0, 0), -1
        )

        cv2.putText(
            frame,
            "NORTH CAMERA | ACTIVE",
            (20, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"Frame: {frame_count}",
            (20, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.imshow("Intelligent Traffic Control", frame)

        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Total frames processed:", frame_count)
print("Video input test completed.")
