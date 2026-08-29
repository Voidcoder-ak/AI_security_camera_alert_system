from ultralytics import YOLO
import config


class ObjectDetector:
    def __init__(self):
        print("[INFO] Loading YOLO model (first run will auto-download weights)...")
        self.model = YOLO(config.YOLO_MODEL)
        self.device = "cpu"

    def detect(self, frame):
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
