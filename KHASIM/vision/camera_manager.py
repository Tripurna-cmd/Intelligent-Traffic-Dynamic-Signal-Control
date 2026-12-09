
import cv2

from config.settings import (
    VIDEO_SOURCES,
    FRAME_WIDTH,
    FRAME_HEIGHT
)


class CameraManager:

    def __init__(self):

        self.cameras = {}
        self.fps = {}
        self.frame_counts = {}

    def initialize(self):

        print("=" * 55)
        print("INITIALIZING TRAFFIC CAMERAS")
        print("=" * 55)

        for direction, source in VIDEO_SOURCES.items():

            cap = cv2.VideoCapture(str(source))

            if not cap.isOpened():

                print(
                    f"[ERROR] {direction}: Cannot open video"
                )

                cap.release()
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)

            self.cameras[direction] = cap

            self.fps[direction] = (
                fps if fps > 0 else 10.0
            )

            self.frame_counts[direction] = 0

            print(
                f"[OK] {direction} Camera | "
                f"FPS: {self.fps[direction]}"
            )

        print(
            f"Total active cameras: {len(self.cameras)}"
        )

        return len(self.cameras)

    def read_frames(self):

        frames = {}

        for direction, cap in self.cameras.items():

            success, frame = cap.read()

            if not success:

                frames[direction] = None
                continue

            self.frame_counts[direction] += 1

            frame = cv2.resize(
                frame,
                (FRAME_WIDTH, FRAME_HEIGHT)
            )

            frames[direction] = frame

        return frames

    def get_timestamp(self, direction):

        return max(
            0,
            self.frame_counts[direction] - 1
        ) / self.fps[direction]

    def release(self):

        for cap in self.cameras.values():

            cap.release()

        self.cameras.clear()
        self.fps.clear()
        self.frame_counts.clear()

        print("All cameras released.")
