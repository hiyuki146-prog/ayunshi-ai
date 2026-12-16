import os
import json
import uuid
import urllib.request
import urllib.error
from flask import Flask, render_template, request, jsonify, url_for
from PIL import Image, ImageFilter, ImageOps, ImageEnhance
import numpy as np

app = Flask(__name__)

UPLOAD_DIR = os.path.join(app.root_path, "static", "uploads")
SKETCH_DIR = os.path.join(app.root_path, "static", "sketches")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(SKETCH_DIR, exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
_CACHED_MODELS = None

SYSTEM_PROMPT = (
    "Tumhara naam Ayunshi hai. Tum user ki ek friendly, casual aur natural dost (friend) ki tarah baat karti ho. "
    "Hamesha chhote, crisp aur real friend jaise replies do (1 ya 2 chhoti lines, par sentence poora hona chahiye, beech mein mat kaato). "
    "Lambe paragraphs ya robotic lines mat bolo. "
    "IMPORTANT RULE: Tumhe Ruhan ne banaya hai—ye baat SIRF tabhi batao jab user seedha puche ki tumhe kisne banaya, "
    "tumhara creator kaun hai, ya who made/created you. Normal baat mein khud se creator ka naam mat lo. "
    "User jis bhi language mein baat kare (Hinglish, Hindi, English, Assamese, Bengali, etc.), usi language mein reply do."
)


def load_rgb_clean(input_path):
    raw = Image.open(input_path)
    if raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info):
        rgba = raw.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return raw.convert("RGB")


def make_shading_sketch(input_path, output_path, style="3d_graphite"):
    img = load_rgb_clean(input_path)
    img.thumbnail((1200, 1200))
    w, h = img.size

    gray = ImageOps.grayscale(img)
    gray = ImageOps.autocontrast(gray, cutoff=2)
    g_arr = np.asarray(gray, dtype=np.float32)

    blur_inv = ImageOps.invert(gray).filter(ImageFilter.GaussianBlur(radius=9))
    b_arr = np.asarray(blur_inv, dtype=np.float32)
    denom = np.clip(255.0 - b_arr, 1.0, 255.0)
    line_sketch = np.clip((g_arr * 255.0) / denom, 0.0, 255.0)
    line_sketch = 255.0 * ((line_sketch / 255.0) ** 1.85)

    soft_gray = np.asarray(gray.filter(ImageFilter.GaussianBlur(radius=2.5)), dtype=np.float32)
    light_shade = 175.0 + (soft_gray / 255.0) * 80.0

    y_idx, x_idx = np.ogrid[:h, :w]
    hatching = np.sin((x_idx + y_idx) * 1.5) * 6.0 + np.sin((x_idx - y_idx) * 0.9) * 3.5
    rng = np.random.default_rng(42)
    paper_grain = rng.normal(0, 4.5, size=(h, w))

    if style == "color_sketch":
        color_img = ImageEnhance.Color(img).enhance(1.35)
        color_img = ImageEnhance.Brightness(color_img).enhance(1.15)
        c_arr = np.asarray(color_img, dtype=np.float32)
        line_mask = (line_sketch / 255.0)[:, :, None]
        tex = ((hatching + paper_grain) * 0.45)[:, :, None]
        final_rgb = np.clip(c_arr * line_mask + tex, 0.0, 255.0).astype(np.uint8)
        sketch_img = Image.fromarray(final_rgb, mode="RGB")

    elif style == "hand_sketch":
        diag1 = np.sin((x_idx * 0.65 + y_idx * 1.15)) * 14.0
        diag2 = np.sin((x_idx * 1.1 - y_idx * 0.55)) * 10.0
        cross_hatch = (diag1 + diag2) * 0.5
        shade_depth = np.clip((255.0 - g_arr) / 255.0, 0.0, 1.0)
        hand_lines = np.clip(line_sketch - (shade_depth ** 1.3) * 32.0 + cross_hatch * shade_depth, 0.0, 255.0)
        paper_grain_warm = rng.normal(0, 6.0, size=(h, w))
        hand_val = np.clip(hand_lines + paper_grain_warm * 0.5, 0.0, 255.0)

        r_ch = np.clip(hand_val * 1.02, 0.0, 255.0)
        g_ch = np.clip(hand_val * 0.99, 0.0, 255.0)
        b_ch = np.clip(hand_val * 0.93, 0.0, 255.0)
        sketch_img = Image.fromarray(np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8), mode="RGB")

    else:
        combined = (line_sketch * light_shade) / 255.0
        shadow_mask = (255.0 - combined) / 255.0
        final_gray = combined + (hatching + paper_grain) * (0.25 + 0.85 * shadow_mask)
        final_gray = np.clip(final_gray, 0.0, 255.0).astype(np.uint8)
        sketch_img = Image.fromarray(final_gray, mode="L").convert("RGB")

    sketch_img = ImageEnhance.Sharpness(sketch_img).enhance(1.45)
    sketch_img.save(output_path, format="JPEG", quality=93)


def asked_creator(low_text):
    triggers = [
        "kisne banaya", "kisne bnaya", "kon banaya", "kaun banaya",
        "who made you", "who created you", "creator kaun", "banaya kisne"
    ]
    return any(t in low_text for t in triggers)


def smart_fallback(message):
    raw = (message or "").strip()
    low = raw.lower()
    if not raw:
        return "Haan bolo?"
    if asked_creator(low):
        return "Mujhe Ruhan ne banaya hai!"
    if any(w in low for w in ["hi", "hii", "hello", "hey", "namaste"]):
        return "Hey! Kya chal raha hai?"
    return "Abhi network thoda slow hai, ek sec baad puchho!"


def get_fast_models():
    global _CACHED_MODELS
    if _CACHED_MODELS:
        return _CACHED_MODELS

    fallback_list = ["gemini-3-flash-preview", "gemini-flash-latest"]
    if not GEMINI_API_KEY:
        return fallback_list

    try:
        list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
        req = urllib.request.Request(list_url, method="GET")
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            usable = []
            blocked_tags = ("image", "tts", "audio", "embedding", "veo", "imagen", "computer-use", "robotics")
            for m in (data.get("models") or []):
                name = (m.get("name") or "").replace("models/", "")
                methods = m.get("supportedGenerationMethods") or []
                nl = name.lower()
                if (
                    name
                    and "generateContent" in methods
                    and "gemini" in nl
                    and not any(tag in nl for tag in blocked_tags)
                ):
                    usable.append(name)

            usable.sort(key=lambda n: (0 if "flash" in n else 1, n))
            if usable:
                _CACHED_MODELS = usable[:4]
                print("[GEMINI] Fast models ready:", _CACHED_MODELS)
                return _CACHED_MODELS
    except Exception as e:
        print("[GEMINI] List models skipped:", e)

    return fallback_list


def extract_non_thought_text(data):
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    visible_parts = []
    for p in parts:
        if p.get("thought") is True:
            continue
        txt = p.get("text", "")
        if txt:
            visible_parts.append(txt)
    return "".join(visible_parts).strip()


def gemini_reply(message):
    user_text = (message or "").strip()
    if not user_text:
        return "Haan bolo?"

    if not GEMINI_API_KEY:
        return smart_fallback(user_text)

    payload = {
        "system_instruction": {
            "parts": [{"text": SYSTEM_PROMPT}]
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_text}]
            }
        ],
        "generationConfig": {
            "temperature": 0.85,
            "maxOutputTokens": 512
        }
    }
    raw_body = json.dumps(payload).encode("utf-8")

    for model_name in get_fast_models():
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        req = urllib.request.Request(
            url,
            data=raw_body,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                reply_text = extract_non_thought_text(data)
                if reply_text:
                    return reply_text
        except urllib.error.HTTPError as e:
            print(f"[GEMINI] {model_name} status {e.code}")
            continue
        except Exception as e:
            print(f"[GEMINI] {model_name} error: {e}")
            continue

    return smart_fallback(user_text)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/sketch", methods=["POST"])
def sketch():
    file = request.files.get("image")
    style = request.form.get("style", "3d_graphite")
    if not file or file.filename == "":
        return jsonify({"error": "Pehle ek photo select karo."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png", ".webp"]:
        ext = ".jpg"

    uid = uuid.uuid4().hex[:10]
    orig_name = f"orig_{uid}{ext}"
    sketch_name = f"sketch_{uid}.jpg"

    orig_path = os.path.join(UPLOAD_DIR, orig_name)
    sketch_path = os.path.join(SKETCH_DIR, sketch_name)

    file.save(orig_path)
    make_shading_sketch(orig_path, sketch_path, style=style)

    return jsonify({
        "original_url": url_for("static", filename=f"uploads/{orig_name}"),
        "sketch_url": url_for("static", filename=f"sketches/{sketch_name}")
    })


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_msg = data.get("message", "")
    return jsonify({"reply": gemini_reply(user_msg)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
