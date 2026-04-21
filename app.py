# app.py - Nishabd server (OpenCV fallback + TTS with translation)
import os
import uuid
from flask import Flask, render_template, request, redirect, url_for, jsonify, send_from_directory
import cv2
import numpy as np
from gtts import gTTS
from datetime import datetime

# Use deep-translator (works with Python 3.14+)
from deep_translator import GoogleTranslator

# ----- Configuration -----
UPLOAD_FOLDER = "uploads"
AUDIO_FOLDER = "static/audio"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# If AUDIO_FOLDER exists as a file, remove it and create folder
if os.path.exists(AUDIO_FOLDER) and not os.path.isdir(AUDIO_FOLDER):
    os.remove(AUDIO_FOLDER)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['AUDIO_FOLDER'] = AUDIO_FOLDER

# ----- Phrase map (gesture -> full sentence) -----
PHRASE_MAP = {
    # Original signs
    "Thumbs Up": "Thank you very much.",
    "Open Palm": "Please stop.",
    "Fist": "I need help.",
    "Victory": "Yes, I agree.",
    "Pointing": "Please look here.",
    "I Love You": "I love you.",
    "Greeting (Wave)": "Hello! How can I help you?",
    "Thank You": "Thank you.",
    "Applause": "Great job! Well done.",
    
    # Common words / phrases
    "Peace": "Peace be with you.",
    "Call Me": "Please call me back.",
    "Ok": "Okay, that sounds good.",
    "Stop": "Stop right there.",
    "Good": "That is good.",
    "Bad": "That is bad.",
    "Yes": "Yes.",
    "No": "No.",
    "Wait": "Please wait a moment.",
    "Drink": "I want something to drink.",
    "Eat": "I am hungry, let's eat.",
    "Tired": "I am tired.",
    "Happy": "I am happy.",
    "Sad": "I am sad.",
    "Sorry": "I am sorry.",
    "Help": "Can you help me?",
    "Please": "Please.",
    "Water": "I need water.",
    "Bathroom": "Where is the bathroom?",
    "Family": "My family.",
    "Friend": "My friend.",
    "Home": "Let's go home.",
    "Work": "I am at work.",
    "Learn": "I want to learn.",
    "Beautiful": "That is beautiful.",

    # Alphabet
    "A": "Letter A",
    "B": "Letter B",
    "C": "Letter C",
    "D": "Letter D",
    "E": "Letter E",
    "F": "Letter F",
    "G": "Letter G",
    "H": "Letter H",
    "I": "Letter I",
    "J": "Letter J",
    "K": "Letter K",
    "L": "Letter L",
    "M": "Letter M",
    "N": "Letter N",
    "O": "Letter O",
    "P": "Letter P",
    "Q": "Letter Q",
    "R": "Letter R",
    "S": "Letter S",
    "T": "Letter T",
    "U": "Letter U",
    "V": "Letter V",
    "W": "Letter W",
    "X": "Letter X",
    "Y": "Letter Y",
    "Z": "Letter Z",

    # Numbers
    "One": "Number one.",
    "Two": "Number two.",
    "Three": "Number three.",
    "Four": "Number four.",
    "Five": "Number five.",
    "Six": "Number six.",
    "Seven": "Number seven.",
    "Eight": "Number eight.",
    "Nine": "Number nine.",
    "Ten": "Number ten.",

    # System Statuses
    "Hand Detected": "Hello.",
    "Detecting...": "Detecting",
    "No hand detected": ""
}

# ----- Helper: translation -----
def translate_text(text: str, dest_lang: str) -> str:
    """
    Translate text into dest_lang (two-letter code like 'gu', 'hi', 'en').
    If translation fails, return original text.
    """
    try:
        # deep-translator expects target code like 'gu', 'hi', 'en'
        return GoogleTranslator(source='auto', target=dest_lang).translate(text)
    except Exception as e:
        # If translation fails, return original text and print for debugging
        print("Translation error:", e)
        return text

# ----- Helper: create TTS audio (gTTS) -----
def make_speech_file(text: str, lang: str = 'en') -> str:
    """
    Use gTTS to create an mp3 file in AUDIO_FOLDER and return the filename (relative).
    lang should be short code like 'en','hi','gu'.
    """
    if not text:
        text = "No gesture detected"
    # generate unique filename
    filename = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}.mp3"
    outpath = os.path.join(app.config['AUDIO_FOLDER'], filename)
    try:
        tts = gTTS(text=text, lang=lang)
        tts.save(outpath)
        return filename
    except Exception as e:
        print("gTTS error:", e)
        # fallback: create a tiny silent file or return None
        return None

# ----- OpenCV-based gesture classifier (heuristic) -----
def classify_gesture_from_bgr_image(bgr_image):
    """
    Heuristic OpenCV classifier (fallback).
    Returns labels used in PHRASE_MAP.
    """
    try:
        img = cv2.flip(bgr_image, 1)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # skin mask
        lower_skin = np.array([0, 15, 60], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)

        # cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(mask, kernel, iterations=3)
        mask = cv2.GaussianBlur(mask, (7, 7), 0)

        # contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return "No hand detected"

        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < 3000:
            return "No hand detected"

        x, y, w, h = cv2.boundingRect(cnt)
        if y < img.shape[0] // 5:
            return "No hand detected"

        hull = cv2.convexHull(cnt)
        hull_area = max(1.0, cv2.contourArea(hull))
        solidity = float(area) / hull_area
        aspect_ratio = h / float(w + 1e-6)

        # heuristics
        if solidity < 0.68 and aspect_ratio < 1.5:
            gesture = "Open Palm"
        elif solidity > 0.87 and aspect_ratio < 1.3:
            gesture = "Fist"
        elif aspect_ratio > 1.5 and solidity > 0.7:
            gesture = "Thumbs Up"
        else:
            gesture = "Hand Detected"

        # smoothing: require 2 consecutive detections
        if not hasattr(classify_gesture_from_bgr_image, "last_gesture"):
            classify_gesture_from_bgr_image.last_gesture = gesture
            classify_gesture_from_bgr_image.frame_count = 0

        if gesture == classify_gesture_from_bgr_image.last_gesture:
            classify_gesture_from_bgr_image.frame_count += 1
        else:
            classify_gesture_from_bgr_image.frame_count = 0
            classify_gesture_from_bgr_image.last_gesture = gesture

        if classify_gesture_from_bgr_image.frame_count < 2:
            return "Detecting..."

        return gesture

    except Exception as e:
        print("Classifier exception:", e)
        return "No hand detected"

# ----- Flask routes -----
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', result=None, audio_file=None)

@app.route('/detect', methods=['POST'])
def detect():
    """
    Upload a static image (field 'photo'), classify gesture and produce mp3.
    Shows result on index.html with audio file.
    """
    if 'photo' not in request.files:
        return redirect(url_for('index'))
    f = request.files['photo']
    if f.filename == '':
        return redirect(url_for('index'))

    uid = uuid.uuid4().hex[:8]
    safe_name = f"{uid}_{f.filename}"
    img_path = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
    f.save(img_path)

    # robust read
    try:
        image_bytes = np.fromfile(img_path, dtype=np.uint8)
        bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    except Exception:
        bgr = None

    if bgr is None:
        try:
            bgr = cv2.imread(img_path)
        except Exception:
            bgr = None

    if bgr is None:
        gesture = "Could not read image"
        sentence = gesture
        audio_file = make_speech_file(sentence, 'en')
        audio_url = url_for('static', filename=f"audio/{audio_file}") if audio_file else None
        return render_template('index.html', result=sentence, audio_file=audio_url)

    gesture = classify_gesture_from_bgr_image(bgr)
    sentence = PHRASE_MAP.get(gesture, gesture)
    audio_filename = make_speech_file(sentence, 'en')  # default audio language English for uploads
    audio_url = url_for('static', filename=f"audio/{audio_filename}") if audio_filename else None
    return render_template('index.html', result=sentence, audio_file=audio_url)

@app.route('/predict_frame', methods=['POST'])
def predict_frame():
    """
    Live client can POST an image frame (field 'frame'); returns JSON with gesture and sentence.
    """
    if 'frame' not in request.files:
        return jsonify({"error": "no frame"}), 400
    f = request.files['frame']
    file_bytes = np.frombuffer(f.read(), np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify({"error": "cannot decode"}), 400
    gesture = classify_gesture_from_bgr_image(bgr)
    sentence = PHRASE_MAP.get(gesture, gesture)
    return jsonify({"gesture": gesture, "sentence": sentence})

@app.route('/speak', methods=['POST'])
def speak():
    """
    Endpoint to translate (if needed) and generate MP3 via gTTS.
    Expects JSON: { "text": "...", "lang": "gu-IN" or "hi-IN" or "en-IN" }
    Returns: { "url": "/static/audio/xxxxx.mp3" }
    """
    data = request.json or {}
    text = data.get('text', '')
    lang_full = data.get('lang', 'en')
    # normalize language: use first two letters for gTTS and translator (e.g. 'hi-IN' -> 'hi')
    lang_code = lang_full.split('-')[0].lower()

    # translate text first if language not English (so TTS will speak in the selected language words)
    text_for_tts = text
    if lang_code != 'en' and text_for_tts:
        try:
            translated = translate_text(text_for_tts, lang_code)
            text_for_tts = translated
        except Exception as e:
            print("Translate error (fallback):", e)

    # create audio
    filename = make_speech_file(text_for_tts, lang_code)
    if not filename:
        return jsonify({"error": "tts_failed"}), 500
    return jsonify({"url": url_for('static', filename=f"audio/{filename}")})

@app.route('/phrase_map', methods=['GET'])
def phrase_map():
    return jsonify(PHRASE_MAP)

# optional: serve uploaded files (if needed)
@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/live')
def live():
    return render_template('live.html')

# ----- run server -----
if __name__ == "__main__":
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(AUDIO_FOLDER, exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=True)
# ----- Run Flask app + show QR code for mobile -----
if __name__ == "__main__":
    import time
    from pyngrok import ngrok
    import qrcode
    import io

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(AUDIO_FOLDER, exist_ok=True)

    print("🚀 Starting Flask server...")
    # Start Flask in background (separate thread)
    from threading import Thread
    def run_flask():
        app.run(host='0.0.0.0', port=5000, debug=False)
    Thread(target=run_flask, daemon=True).start()

    # Wait a few seconds for Flask to launch
    time.sleep(5)

    print("🌐 Connecting to ngrok tunnel...")
    public_url = ngrok.connect(5000)
    url = public_url.public_url

    print(f"\n✅ Nishabd App is LIVE!")
    print(f"🔗 Open on your mobile: {url}\n")

    # Generate and show QR Code
    print("📱 Scan this QR code with your mobile camera:")
    qr = qrcode.make(url)
    qr_img = io.BytesIO()
    qr.save(qr_img, format='PNG')
    qr.show()

    print("Press Ctrl+C to stop the server.\n")

    # Keep the app running
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("🛑 Stopping server...")
        ngrok.kill()
