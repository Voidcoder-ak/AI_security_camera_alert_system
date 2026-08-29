"""
Central configuration for the Security Camera Alert System.
Edit values here instead of digging through the code.
"""

# ---------- Camera settings ----------
CAMERA_SOURCE = 0
FRAME_WIDTH = 640

# ---------- Motion detection settings ----------
MIN_MOTION_AREA = 3000
BG_HISTORY = 500
REQUIRED_CONSECUTIVE_MOTION_FRAMES = 3  # frames of motion in a row before it "counts" (kills flicker)

# ---------- Object detection settings ----------
DETECT_EVERY_N_MOTION_FRAMES = 30
YOLO_MODEL = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.45
CLASSES_OF_INTEREST = ["person", "car", "dog", "cat", "motorcycle", "truck", "bicycle"]

# ---------- Alert settings ----------
# ---------- Alert settings ----------
ALERT_COOLDOWN_SECONDS = 5

TELEGRAM_ENABLED = True
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

EMAIL_ENABLED = False
EMAIL_SENDER = os.environ.get("EMAIL_SENDER", "")
EMAIL_APP_PASSWORD = os.environ.get("EMAIL_APP_PASSWORD", "")
EMAIL_RECEIVER = os.environ.get("EMAIL_RECEIVER", "")
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587


# ---------- Display ----------
SHOW_WINDOW = True

# ---------- Burst / clip capture settings ----------
PRE_TRIGGER_SECONDS = 1.0    # seconds of footage kept from BEFORE the trigger
POST_TRIGGER_SECONDS = 1.0   # seconds of footage collected AFTER the trigger
BURST_MAX_FRAMES = 6         # number of still frames saved per event (evenly spaced)

# ---------- Face recognition (known vs unknown) ----------
FACE_RECOGNITION_ENABLED = True   # flip to True once you've added photos to known_faces/
KNOWN_FACES_DIR = "known_faces"
FACE_MATCH_THRESHOLD = 70          # LBPH distance; LOWER = stricter match (typical range 40-100)

# ---------- Storage ----------
SNAPSHOT_DIR = "snapshots"
CLIP_DIR = "clips"
DB_PATH = "logs/events.db"


TELEGRAM_ENABLED = True
TELEGRAM_BOT_TOKEN = "8284512158:AAEUJnRUivKQgO2cjGevDvSDyVgzwBbinGA"
TELEGRAM_CHAT_ID = "8269974694"

# ---------- AI features (Gemini API) ----------
AI_FEATURES_ENABLED = True          # master switch for both AI features below
AI_MODEL = "gemini-3.5-flash"       # fast + cheap, good enough for captions/summaries
AI_CAPTION_ENABLED = True           # caption each alert snapshot
AI_DAILY_REPORT_ENABLED = True      # used by daily_report.py