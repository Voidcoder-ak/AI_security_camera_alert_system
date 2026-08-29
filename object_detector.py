"""
Object detector wrapper around YOLOv8n (Ultralytics).
YOLOv8n is the smallest YOLOv8 variant and is the most practical
choice for real-time-ish inference on a CPU-only laptop.
"""

from ultralytics import YOLO
import config


class ObjectDetector:
    def __init__(self):
        print("[INFO] Loading YOLO model (first run will auto-download weights)...")
        self.model = YOLO(config.YOLO_MODEL)
        # Force CPU explicitly so it doesn't try to grab a GPU that isn't there.
        self.device = "cpu"

    def detect(self, frame):
        """
        Runs YOLO on a frame and returns a list of detections:
        [{"label": str, "confidence": float, "box": (x1, y1, x2, y2)}, ...]
        Only returns detections matching config.CLASSES_OF_INTEREST
        (or all detections if that list is None).
        """
        results = self.model.predict(
            source=frame,
            device=self.device,
            conf=config.CONFIDENCE_THRESHOLD,
            verbose=False,
        )

        detections = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = self.model.names[cls_id]
                conf = float(box.conf[0])

                if config.CLASSES_OF_INTEREST and label not in config.CLASSES_OF_INTEREST:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append({
                    "label": label,
                    "confidence": conf,
                    "box": (x1, y1, x2, y2),
                })

        return detections
