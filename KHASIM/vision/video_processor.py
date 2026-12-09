"""Video frame processing pipeline."""

import cv2


class VideoProcessor:

    def __init__(self, width=960, height=540):
        self.width = width
        self.height = height

    def preprocess(self, frame):

        if frame is None:
            return None

        frame = cv2.resize(
            frame,
            (self.width, self.height)
        )

        return frame

    def add_label(self, frame, label):

        cv2.rectangle(
            frame,
            (10, 10),
            (300, 50),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            label,
            (20, 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        return frame
