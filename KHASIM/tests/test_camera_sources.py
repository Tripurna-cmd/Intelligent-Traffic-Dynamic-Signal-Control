
import cv2
from pathlib import Path
from config.settings import VIDEO_SOURCES

print("=" * 60)
print("FOUR CAMERA VIDEO SOURCE TEST")
print("=" * 60)

passed = 0

for direction, source in VIDEO_SOURCES.items():

    path = Path(source)

    print(f"\nCamera: {direction}")
    print(f"File: {path.name}")

    if not path.exists():
        print("ERROR: File does not exist.")
        continue

    if path.stat().st_size == 0:
        print("ERROR: File is empty.")
        continue

    cap = cv2.VideoCapture(str(path))

    readable, frame = cap.read()

    print("File size:", path.stat().st_size, "bytes")
    print("Readable:", readable)
    print("FPS:", cap.get(cv2.CAP_PROP_FPS))
    print("Total frames:", int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    ))

    if readable:
        height, width = frame.shape[:2]
        print(f"Resolution: {width} x {height}")
        print("Status: PASSED")
        passed += 1
    else:
        print("Status: FAILED")

    cap.release()

print("\n" + "=" * 60)
print(f"CAMERAS PASSED: {passed}/4")

if passed == 4:
    print("ALL FOUR CAMERAS ARE READY")
else:
    print("CHECK FAILED CAMERA SOURCES")

print("=" * 60)
