"""
Small shared wrapper around the Gemini API, used by both AI features:
- caption_image()   -> photo captioning for alerts
- summarize_text()  -> daily activity report

Setup:
    export GOOGLE_API_KEY="AIza..."     (get one free at aistudio.google.com/apikey)

No extra package needed - this uses plain HTTP via `requests`, which
you already have installed.

Both functions fail soft: if the API key is missing, the network is
down, or anything else goes wrong, they print a warning and return
None instead of raising, so a broken AI call never crashes the main
detection loop.
"""

import base64
import os

import requests

import config

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _call_gemini(parts):
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("[WARN] GOOGLE_API_KEY not set, skipping AI call.")
        return None
    try:
        url = GEMINI_URL.format(model=config.AI_MODEL)
        response = requests.post(
            url,
            params={"key": api_key},
            json={"contents": [{"parts": parts}]},
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        print(f"[WARN] Gemini API call failed: {e}")
        return None


def caption_image(image_path, detections=None):
    """
    Sends a snapshot to Gemini and returns a short natural-language
    description of what's in it. Returns None on failure.
    """
    if not config.AI_FEATURES_ENABLED:
        return None

    with open(image_path, "rb") as f:
        image_data = base64.standard_b64encode(f.read()).decode("utf-8")

    context = ""
    if detections:
        labels = ", ".join(d["label"] for d in detections)
        context = f" The detector flagged: {labels}."

    prompt_text = (
        "This is a still from a home security camera."
        + context +
        " In one short sentence, describe what's visible (people, clothing, "
        "objects, what they appear to be doing). Be factual and concise, "
        "no speculation about intent."
    )

    parts = [
        {"text": prompt_text},
        {"inline_data": {"mime_type": "image/jpeg", "data": image_data}},
    ]
    return _call_gemini(parts)


def summarize_text(prompt):
    """
    Generic text-in/text-out helper, used by daily_report.py. Returns
    None on failure.
    """
    if not config.AI_FEATURES_ENABLED:
        return None
    return _call_gemini([{"text": prompt}])