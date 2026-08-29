import cv2
import time
import threading
from collections import deque
import config
from motion_detector import MotionDetector
from object_detector import ObjectDetector
from face_recognizer import FaceRecognizer
from alert_manager import AlertManager

def resize_frame(frame, width):
    h, w = frame.shape[:2]
    scale = width / w
    return cv2.resize(frame, (width, int(h * scale)))

def draw_overlays(frame, motion_boxes, detections, capturing, seconds_left):
    for (x, y, w, h) in motion_boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 1)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = f"{det['label']} {det['confidence']:.2f}"
        color = (0, 255, 0)

        face_status = det.get("face_status")
        if face_status == "known":
            label += f" - {det.get('face_name')}"
        elif face_status == "unknown":
            label += " - UNKNOWN"
            color = (0, 0, 255)  # red border for an unrecognized face

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    if capturing:
        cv2.putText(frame, "CAPTURING...", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    elif seconds_left > 0:
        cv2.putText(frame, f"Cooldown: {seconds_left:.0f}s", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    return frame

def main():
    cap = cv2.VideoCapture(config.CAMERA_SOURCE)
    if not cap.isOpened():
        print("[ERROR] Could not open camera source:", config.CAMERA_SOURCE)
        return

    motion_detector = MotionDetector()
    object_detector = ObjectDetector()
    face_recognizer = FaceRecognizer()
    alert_manager = AlertManager()

    frame_buffer = deque()
    pending_capture = None

    motion_frame_counter = 0
    prev_time = time.time()

    print("[INFO] System running. Press 'q' in the video window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to read frame from camera. Retrying...")
                time.sleep(0.5)
                continue

            frame = resize_frame(frame, config.FRAME_WIDTH)
            now = time.time()

            frame_buffer.append((now, frame.copy()))
            while frame_buffer and now - frame_buffer[0][0] > config.PRE_TRIGGER_SECONDS:
                frame_buffer.popleft()

            motion_found, motion_boxes = motion_detector.detect(frame)

            detections = []
            if motion_found:
                motion_frame_counter += 1
                if motion_frame_counter % config.DETECT_EVERY_N_MOTION_FRAMES == 0:
                    detections = object_detector.detect(frame)

                    for det in detections:
                        if det["label"] == "person":
                            status, name = face_recognizer.identify(frame, det["box"])
                            det["face_status"] = status  # "known" / "unknown" / None
                            det["face_name"] = name

                    if detections and pending_capture is None:
                        if alert_manager.start_capture():
                            pending_capture = {
                                "trigger_time": now,
                                "pre_frames": list(frame_buffer),
                                "post_frames": [],
                                "detections": detections,
                            }
            else:
                motion_frame_counter = 0

            if pending_capture is not None:
                pending_capture["post_frames"].append((now, frame.copy()))
                if now - pending_capture["trigger_time"] >= config.POST_TRIGGER_SECONDS:
                    threading.Thread(
                        target=alert_manager.finalize_capture,
                        args=(
                            pending_capture["trigger_time"],
                            pending_capture["pre_frames"],
                            pending_capture["post_frames"],
                            pending_capture["detections"],
                        ),
                        daemon=True,
                    ).start()
                    pending_capture = None

            if config.SHOW_WINDOW:
                display_frame = draw_overlays(
                    frame.copy(), motion_boxes, detections,
                    capturing=pending_capture is not None,
                    seconds_left=alert_manager.seconds_until_ready(),
                )

                fps = 1 / (now - prev_time) if now != prev_time else 0
                prev_time = now
                cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.imshow("Security Camera Alert System", display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()