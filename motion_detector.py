"""
Lightweight motion detector using background subtraction.
Runs on every frame and gatekeeps the heavier YOLO detector.
"""

import cv2
import config


class MotionDetector:
    def __init__(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=config.BG_HISTORY,
            varThreshold=40,
            detectShadows=True,
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._frame_count = 0
        self._warmup_frames = 30

        # Persistence check: a single noisy frame (sensor noise, light
        # flicker) shouldn't count as "motion" on its own. Real motion
        # (a person walking) shows up across several consecutive frames,
        # so we require a short streak before reporting True.
        self._consecutive_motion_frames = 0
        self._required_consecutive_frames = getattr(
            config, "REQUIRED_CONSECUTIVE_MOTION_FRAMES", 3
        )

    def detect(self, frame):
        self._frame_count += 1

        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        fg_mask = self.bg_subtractor.apply(blurred)

        if self._frame_count <= self._warmup_frames:
            return False, []

        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        thresh = cv2.erode(thresh, self._kernel, iterations=1)
        thresh = cv2.dilate(thresh, self._kernel, iterations=2)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        motion_boxes = []
        for c in contours:
            if cv2.contourArea(c) < config.MIN_MOTION_AREA:
                continue
            x, y, w, h = cv2.boundingRect(c)
            motion_boxes.append((x, y, w, h))

        raw_motion_found = len(motion_boxes) > 0

        if raw_motion_found:
            self._consecutive_motion_frames += 1
        else:
            self._consecutive_motion_frames = 0

        confirmed = self._consecutive_motion_frames >= self._required_consecutive_frames
        return confirmed, (motion_boxes if confirmed else [])