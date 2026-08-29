"""
Lightweight known-vs-unknown face recognition using OpenCV's built-in
LBPH recognizer (part of opencv-contrib-python — no dlib/face_recognition
install or compilation needed).

Setup:
  1. Create a folder per known person under KNOWN_FACES_DIR, e.g.:
       known_faces/akshat/1.jpg
       known_faces/akshat/2.jpg
       known_faces/mom/1.jpg
     (2-5 clear, front-facing photos per person work well; more = better)
  2. Set FACE_RECOGNITION_ENABLED = True in config.py.
  3. On startup, the recognizer trains itself from these images (takes
     under a second for a handful of photos).
"""

import os
import cv2
import numpy as np
import config


class FaceRecognizer:
    def __init__(self):
        self.enabled = getattr(config, "FACE_RECOGNITION_ENABLED", False)
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._recognizer = cv2.face.LBPHFaceRecognizer_create()
        self._label_map = {}  # int id -> person name
        self._trained = False

        if self.enabled:
            self._train()

    def _train(self):
        known_dir = getattr(config, "KNOWN_FACES_DIR", "known_faces")
        if not os.path.isdir(known_dir):
            print(f"[WARN] Face recognition enabled but '{known_dir}/' not found. Disabling.")
            self.enabled = False
            return

        faces, labels = [], []
        next_id = 0

        for person_name in sorted(os.listdir(known_dir)):
            person_dir = os.path.join(known_dir, person_name)
            if not os.path.isdir(person_dir):
                continue

            person_id = next_id
            next_id += 1
            self._label_map[person_id] = person_name

            for filename in os.listdir(person_dir):
                path = os.path.join(person_dir, filename)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                detected = self._face_cascade.detectMultiScale(img, 1.1, 5)
                if len(detected) == 0:
                    face_roi = cv2.resize(img, (200, 200))  # fallback: use whole image
                else:
                    x, y, w, h = detected[0]
                    face_roi = cv2.resize(img[y:y + h, x:x + w], (200, 200))

                faces.append(face_roi)
                labels.append(person_id)

        if not faces:
            print(f"[WARN] No usable images found in '{known_dir}/'. Disabling face recognition.")
            self.enabled = False
            return

        self._recognizer.train(faces, np.array(labels))
        self._trained = True
        print(f"[INFO] Face recognizer trained on {len(faces)} photo(s) "
              f"across {len(self._label_map)} known people: {list(self._label_map.values())}")

    def identify(self, frame, person_box):
        """
        Given the full frame and a person's YOLO box (x1, y1, x2, y2),
        crop to that region, look for a face, and return one of:
          ("known", "<name>")   - matched a known person
          ("unknown", None)     - a face was found but didn't match anyone
          (None, None)          - no face could be found in the box at all
        """
        if not self.enabled or not self._trained:
            return None, None

        x1, y1, x2, y2 = person_box
        x1, y1 = max(x1, 0), max(y1, 0)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None, None

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        detected = self._face_cascade.detectMultiScale(gray, 1.1, 5)
        if len(detected) == 0:
            return None, None

        fx, fy, fw, fh = detected[0]
        face_roi = cv2.resize(gray[fy:fy + fh, fx:fx + fw], (200, 200))

        label_id, distance = self._recognizer.predict(face_roi)
        threshold = getattr(config, "FACE_MATCH_THRESHOLD", 70)

        if distance <= threshold:
            return "known", self._label_map.get(label_id, "unknown")
        return "unknown", None