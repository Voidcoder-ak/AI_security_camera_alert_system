# Security Camera Alert System

I built this mostly to understand how a real time detection pipeline actually works end to end, not just "run YOLO on an image" but the whole loop: watch a feed, decide when something's worth looking at, confirm what it is, then actually do something useful about it without spamming yourself with false alarms every five minutes.

Runs on a normal laptop webcam, no GPU needed. Pings me on Telegram when it sees a person (or car, dog, whatever) it doesn't recognize, and now writes the alert in plain English instead of just a label and a confidence score.

## What it actually does

1. Watches the camera feed continuously.
2. Runs cheap motion detection (background subtraction) on literally every frame. This is basically free computationally so there's no reason not to.
3. Only when it sees motion does it bother running YOLOv8n, and even then only every few frames. Running YOLO on every single frame on a CPU would tank the FPS for basically nothing, since most frames have nothing happening in them anyway.
4. If it confirms a person or car etc, it grabs a burst of photos plus a short before and after video clip (not just one snapshot, my first version did that and every single image came out motion blurred), logs it to a database, and fires off a Telegram alert.
5. If it's a person, it also checks their face against a small set of known people I've set up. Known face = green box with their name. Anyone else = red box, "UNKNOWN," and an extra warning line in the alert message.
6. The cover snapshot from each event gets sent to Gemini, which writes back a one line description of what's actually in the frame ("person in a dark hoodie standing at the gate") and that gets tacked onto the Telegram alert alongside the raw detection.
7. There's also a separate script that pulls a day's worth of events out of the database and asks Gemini to write a short plain English summary of the day, "quiet day, one delivery around 2pm" instead of me scrolling through a table of timestamps.

## Why it's built this way

A few things here are the way they are because of stuff I actually ran into, not just because it seemed like a good idea on paper.

**Two stage detection instead of running YOLO on everything.** Motion detection is nearly free, YOLO is not, especially on CPU. So the motion detector is basically a bouncer, it only lets YOLO wake up when something's actually moving in frame. This is the difference between "runs fine on a laptop" and "melts your CPU for no reason."

**Burst + clip instead of one snapshot.** My first version saved exactly one frame the instant YOLO confirmed something. Half the time that frame was blurry because whoever it was mid stride. Now it keeps a rolling ~1 second buffer of frames from before anything even triggers, and keeps recording for another second after, so I actually get a usable before/after picture instead of gambling on a single frame.

**Motion has to persist, not just show up once.** Early on the yellow motion boxes were flickering constantly, turned out to be sensor noise and lighting flicker, not actual movement. Fixed by requiring motion to hold for several frames in a row before it counts as real. One noisy frame gets ignored now.

**Face recognition uses OpenCV's built in LBPH recognizer, not face_recognition/dlib.** I looked at dlib first since it's the more accurate option people usually recommend, but it needs cmake and a genuinely slow C++ compile just to install, and I didn't want that as a dependency. LBPH ships with opencv-contrib-python, trains in under a second on a handful of photos, and needs zero extra setup. It's less accurate than the embedding based approaches (pose angle and lighting throw it off more) but for a project like this it's a completely reasonable tradeoff, and honestly it's something I can explain line by line if someone asks, which matters more to me here than squeezing out extra accuracy.

**AI captioning and the daily report run on their own thread, not inline in the capture loop.** First version called Gemini directly inside `finalize_capture`, which meant the whole camera feed froze for a second or two every single time something triggered, since it was just sitting there waiting on a network call. Now that whole function gets handed off to a background thread the moment the pre/post frame buffers are ready, so the main loop keeps reading frames at full speed while the AI call, DB write, and Telegram send happen on the side.

**Gemini over building this myself, and over Claude for this specific use case.** I didn't want to train or fine tune anything just to get a one line caption out of an image, that's solving a problem that's already solved. Went with Gemini specifically because the free tier is generous enough to not worry about cost on a personal project, and the client is genuinely just an HTTP call, no extra SDK needed since `requests` was already a dependency here.

## Project structure

Pretty standard layout, one file per concern:

- `main.py` - runs the whole loop: camera read, motion check, YOLO, face check, capture handoff
- `config.py` - every tunable setting lives here (secrets are pulled from environment variables, not hardcoded)
- `motion_detector.py` - background subtraction + the persistence fix
- `object_detector.py` - YOLOv8n wrapper
- `face_recognizer.py` - known vs unknown face check (LBPH)
- `alert_manager.py` - cooldown, saving bursts/clips, DB logging, AI captioning handoff, sending alerts
- `llm_client.py` - thin wrapper around the Gemini API, shared by the captioning and daily report features
- `daily_report.py` - standalone script, summarizes a day's events into plain English and sends it over Telegram
- `test_alert_manager.py` - a few unit tests for the cooldown/burst logic
- `requirements.txt`
- `known_faces/` - one subfolder per known person, a few photos each (gitignored, these are real photos of people)
- `snapshots/` - burst stills, auto created, gitignored
- `clips/` - before/after mp4 clips, auto created, gitignored
- `logs/events.db` - SQLite log of every event, auto created, gitignored

## Getting it running

**1. Set up a virtual environment.** Ubuntu (and most modern Linux distros at this point) won't let you pip install straight into system Python anymore, so:

```bash
python3 -m venv venv
source venv/bin/activate
```

**2. Install dependencies.**

```bash
pip install -r requirements.txt
```

Heads up on something that bit me for a while: opencv-python and opencv-contrib-python cannot both be installed at the same time, they fight over the same cv2 namespace and things break in confusing ways. If you ever hit weird cv2 errors, run `pip list | grep opencv` and make sure only one of them shows up. This project uses opencv-contrib-python specifically because it's the one that ships with the face recognition module, plain opencv-python doesn't have it.

Also, ultralytics wants numpy<2.0 but newer opencv-contrib-python versions want numpy>=2. I got stuck in a dependency loop over this for way longer than I'd like to admit. The fix was pinning opencv-contrib-python==4.10.0.84 specifically, that version plays nice with numpy<2.0. That's what's already in requirements.txt.

First run auto downloads the YOLOv8n weights (~6MB), nothing you need to do manually there.

**3. (Optional) Add known faces.**

```bash
mkdir -p known_faces/yourname
```

Drop 2-5 clear photos of yourself in there, then in config.py set `FACE_RECOGNITION_ENABLED = True`. If you skip this whole step the system still works fine, it just won't try to recognize anyone and every person shows up as a plain green box.

**4. (Optional) Set up Telegram alerts.**

- Message [@BotFather](https://t.me/BotFather), send `/newbot`, copy the token it gives you back.
- Message your new bot once first (it needs you to speak to it before it can speak to you), then open `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` in a browser, your chat ID is the number under message.chat.id.
- Set these as environment variables rather than editing config.py directly, tokens shouldn't live in a file that gets committed:

```bash
export TELEGRAM_BOT_TOKEN="your_token_here"
export TELEGRAM_CHAT_ID="your_chat_id_here"
```

Add those two lines to `~/.bashrc` if you want them to persist across terminal sessions, then `source ~/.bashrc`. In config.py: `TELEGRAM_ENABLED = True`.

**5. (Optional) Set up AI captioning + daily reports.**

- Grab a free API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

```bash
export GOOGLE_API_KEY="your_key_here"
```

Same deal, add it to `~/.bashrc` so it's not a one time thing. In config.py, `AI_FEATURES_ENABLED` and `AI_CAPTION_ENABLED` are on by default. If you skip this step entirely the system still works exactly as before, captioning just fails silently with a warning in the terminal and the rest of the alert still goes out.

**6. Run it.**

```bash
python main.py
```

Press `q` in the video window to quit.

**7. (Optional) Run the daily summary.**

```bash
python daily_report.py
```

Or hand it a specific date: `python daily_report.py 2026-08-27`. Set up a cron job if you want it to fire automatically every night, there's an example cron line in the file's docstring.

**8. (Optional) Run the tests.**

```bash
python -m pytest test_alert_manager.py -v
```

## What you'll see on screen

Yellow box means motion detected, only shows up once it's held steady for a few frames so it doesn't flicker on noise. Green box is a confirmed object, labeled with what YOLO thinks it is and how confident it is, and if it's a recognized face the name shows up too. Red box is a person YOLO detected but the face didn't match anyone in known_faces/. You'll also see "CAPTURING..." in red text while it's actively saving a burst and clip, "Cooldown: Xs" in orange while it's waiting before it can alert again, and an FPS counter up in the top left.

Expect somewhere around 5-15 FPS on a typical CPU only laptop, that's normal and totally fine for this, you're watching for intrusions here, not trying to hit smooth video game framerates. That number shouldn't dip when an alert fires now that the AI call runs on a background thread instead of blocking the main loop.

## Tuning it

Everything lives in config.py. The main ones worth knowing about:

- `FRAME_WIDTH` - lower it (480 is a good start) if FPS feels too low
- `MIN_MOTION_AREA` - raise it if small stuff like leaves or shadows keeps setting off false alerts
- `DETECT_EVERY_N_MOTION_FRAMES` - raise it to run YOLO less often, saves CPU but reacts a bit slower
- `CONFIDENCE_THRESHOLD` - raise it to cut down false positive detections
- `CLASSES_OF_INTEREST` - which object types are actually worth alerting on
- `ALERT_COOLDOWN_SECONDS` - minimum gap between alerts
- `REQUIRED_CONSECUTIVE_MOTION_FRAMES` - raise it if motion still flickers, lower it if real motion feels slow to register
- `PRE_TRIGGER_SECONDS` / `POST_TRIGGER_SECONDS` - how much footage goes into each burst/clip
- `BURST_MAX_FRAMES` - how many stills get saved per event
- `FACE_RECOGNITION_ENABLED` - turns known/unknown face checking on or off
- `FACE_MATCH_THRESHOLD` - lower is stricter matching, fewer false "known" matches but more false "unknown"s
- `AI_FEATURES_ENABLED` - master switch for both AI captioning and the daily report
- `AI_MODEL` - which Gemini model to call, defaults to `gemini-2.5-flash`
- `AI_CAPTION_ENABLED` - turns per-alert photo captioning on or off
- `AI_DAILY_REPORT_ENABLED` - turns the daily_report.py summary on or off

## The pipeline, if you want the full picture

Every frame that comes off the camera gets pushed into a rolling 1 second buffer right away, that's the pre-trigger footage taken care of before anything's even happened yet.

At the same time it runs through background subtraction, and if that flags motion, it has to keep flagging motion for several frames in a row before it actually counts, that's the persistence check killing the flicker I mentioned earlier. Once motion's confirmed, every Nth motion frame gets handed to YOLOv8n. If YOLO doesn't find anything relevant it just goes back to watching, no harm done.

If YOLO does find a person, car, whatever's in your classes of interest, and it's specifically a person, it checks the face against known_faces/. Then it hits the cooldown check, basically just "have we already alerted recently," and if that's clear it's good to fire.

At that point it takes the pre-trigger buffer, tacks on another second of post-trigger frames, and hands that whole chunk off to a background thread. That thread saves the burst of stills and the mp4 clip, sends the cover image to Gemini for a caption, logs everything to SQLite, and sends the Telegram alert, all without blocking the main loop, which just keeps reading frames the entire time like nothing happened.

Separately, whenever `daily_report.py` runs, it just queries SQLite for that day's rows, hands the whole event list to Gemini with a "summarize this for a homeowner" prompt, and pushes the result out over Telegram.

## Where I'd take this next

- A small web dashboard (Flask or Streamlit probably) to browse the live feed and past alerts instead of digging through folders manually
- Multiple camera support
- Zone masking, so it only alerts on motion inside a region I've drawn, like watching the doorway but ignoring the street
- Better face recognition, probably an embedding based model, if LBPH's accuracy ends up being a real limitation
- Letting the daily report answer follow up questions instead of just being a one way summary, basically a chat interface over the event log
- Running it on a Raspberry Pi or Jetson Nano instead of a laptop, honestly this is the direction I'm most interested in taking it