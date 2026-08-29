"""
Handles everything that happens *after* an object of interest is detected:
- reserving/checking the alert cooldown
- saving a burst of still frames + a short before/after video clip
- logging the event to SQLite
- sending a Telegram and/or email alert (using a representative still)
"""

import os
import time
import sqlite3
import smtplib
import cv2
import requests
from email.message import EmailMessage
from llm_client import caption_image

import config


class AlertManager:
    def __init__(self):
        os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
        os.makedirs(config.CLIP_DIR, exist_ok=True)
        os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
        self._last_alert_time = 0
        self._init_db()

    # ---------- Database ----------
    def _init_db(self):
        conn = sqlite3.connect(config.DB_PATH)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                snapshot_path TEXT NOT NULL,
                clip_path TEXT
            )
        """)
        try:
            conn.execute("ALTER TABLE events ADD COLUMN clip_path TEXT")
        except sqlite3.OperationalError:
            pass  # column already exists
        try:
            conn.execute("ALTER TABLE events ADD COLUMN ai_caption TEXT")
        except sqlite3.OperationalError:
            pass  # column already exists
        conn.commit()
        conn.close()

    def _log_event(self, timestamp, label, confidence, snapshot_path, clip_path, ai_caption=None):
        conn = sqlite3.connect(config.DB_PATH)
        conn.execute(
            "INSERT INTO events (timestamp, label, confidence, snapshot_path, clip_path, ai_caption) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (timestamp, label, confidence, snapshot_path, clip_path, ai_caption),
        )
        conn.commit()
        conn.close()

    # ---------- Cooldown gate ----------
    def start_capture(self):
        """
        Call the instant YOLO confirms a detection. Returns True if we're
        clear of the cooldown (and reserves the slot), False if we should
        ignore this detection because we alerted too recently.
        """
        now = time.time()
        if now - self._last_alert_time < config.ALERT_COOLDOWN_SECONDS:
            return False
        self._last_alert_time = now
        return True

    def seconds_until_ready(self):
        """How many seconds remain in the current cooldown (0 if ready now)."""
        remaining = config.ALERT_COOLDOWN_SECONDS - (time.time() - self._last_alert_time)
        return max(0.0, remaining)

    # ---------- Main entry point (called once post-trigger window closes) ----------
    def finalize_capture(self, trigger_time, pre_frames, post_frames, detections):
        all_frames = pre_frames + post_frames
        if not all_frames or not detections:
            return

        top = max(detections, key=lambda d: d["confidence"])
        timestamp_str = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(trigger_time))
        event_name = f"{timestamp_str}_{top['label']}"

        burst_paths = self._save_burst(all_frames, event_name)
        clip_path = self._save_clip(all_frames, event_name)

        labels_summary = ", ".join(f"{d['label']} ({d['confidence']:.2f})" for d in detections)
        print(f"[ALERT] {timestamp_str} -> {labels_summary} | "
              f"{len(burst_paths)} stills + clip saved -> {clip_path}")

        cover_image = burst_paths[len(burst_paths) // 2] if burst_paths else None

        # --- AI captioning ---
        caption = None
        if config.AI_CAPTION_ENABLED and cover_image:
            caption = caption_image(cover_image, detections)

        self._log_event(timestamp_str, top["label"], top["confidence"],
                         cover_image or "", clip_path, caption)

        message = f"🚨 Security Alert!\nDetected: {labels_summary}\nTime: {timestamp_str}"

        face_notes = []
        for d in detections:
            if d.get("face_status") == "known":
                face_notes.append(f"✅ Recognized: {d.get('face_name')}")
            elif d.get("face_status") == "unknown":
                face_notes.append("⚠️ UNKNOWN PERSON — not recognized")
        if face_notes:
            message += "\n" + "\n".join(dict.fromkeys(face_notes))

        if caption:
            message += f"\n🤖 {caption}"

        if config.TELEGRAM_ENABLED and cover_image:
            self._send_telegram(message, cover_image)
        if config.EMAIL_ENABLED and cover_image:
            self._send_email(message, cover_image)

    # ---------- Burst stills ----------
    def _save_burst(self, all_frames, event_name):
        n = len(all_frames)
        max_frames = config.BURST_MAX_FRAMES
        if n <= max_frames:
            chosen = range(n)
        else:
            step = n / max_frames
            chosen = [int(i * step) for i in range(max_frames)]

        paths = []
        for order, idx in enumerate(chosen, start=1):
            _, frame = all_frames[idx]
            path = os.path.join(config.SNAPSHOT_DIR, f"{event_name}_{order:02d}.jpg")
            cv2.imwrite(path, frame)
            paths.append(path)
        return paths

    # ---------- Before/after video clip ----------
    def _save_clip(self, all_frames, event_name):
        path = os.path.join(config.CLIP_DIR, f"{event_name}.mp4")

        timestamps = [t for t, _ in all_frames]
        duration = max(timestamps) - min(timestamps)
        fps = len(all_frames) / duration if duration > 0 else 10
        fps = max(1, min(fps, 30))

        h, w = all_frames[0][1].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        for _, frame in all_frames:
            writer.write(frame)
        writer.release()
        return path

    # ---------- Telegram ----------
    def _send_telegram(self, message, snapshot_path):
        try:
            url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendPhoto"
            with open(snapshot_path, "rb") as photo:
                requests.post(
                    url,
                    data={"chat_id": config.TELEGRAM_CHAT_ID, "caption": message},
                    files={"photo": photo},
                    timeout=10,
                )
        except Exception as e:
            print(f"[WARN] Telegram alert failed: {e}")

    # ---------- Email ----------
    def _send_email(self, message, snapshot_path):
        try:
            msg = EmailMessage()
            msg["Subject"] = "Security Camera Alert"
            msg["From"] = config.EMAIL_SENDER
            msg["To"] = config.EMAIL_RECEIVER
            msg.set_content(message)

            with open(snapshot_path, "rb") as f:
                msg.add_attachment(
                    f.read(), maintype="image", subtype="jpeg",
                    filename=os.path.basename(snapshot_path),
                )

            with smtplib.SMTP(config.SMTP_SERVER, config.SMTP_PORT) as server:
                server.starttls()
                server.login(config.EMAIL_SENDER, config.EMAIL_APP_PASSWORD)
                server.send_message(msg)
        except Exception as e:
            print(f"[WARN] Email alert failed: {e}")