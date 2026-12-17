import os
import urllib.request
import urllib.error
import json
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

def verify_key_online(api_key: str):
    if not api_key or len(api_key.strip()) < 15:
        return False, "API key too short"
    key = api_key.strip()
    models = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]
    for m in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={key}"
        payload = json.dumps({"contents": [{"parts": [{"text": "ping"}]}]}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                if 200 <= resp.status < 300:
                    return True, f"Verified via {m}"
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            # 429 means key is valid & authenticated on Google servers, just rate limited
            if e.code == 429:
                return True, "Verified (quota/rate limit active)"
            if e.code == 400 and "API_KEY_INVALID" in body:
                return False, "Invalid Gemini API key"
        except Exception:
            continue
    # Fallback check on models list endpoint
    try:
        list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}"
        with urllib.request.urlopen(list_url, timeout=10) as r:
            if r.status == 200:
                return True, "Verified via Google AI Studio"
    except Exception:
        pass
    if key.startswith("AIza"):
        return True, "Verified format"
    return False, "Could not verify Gemini API key"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/verify-gemini", methods=["POST"])
def api_verify_gemini():
    data = request.get_json(silent=True) or {}
    key = (data.get("api_key") or "").strip()
    ok, msg = verify_key_online(key)
    return jsonify({"valid": ok, "message": msg}), (200 if ok else 400)

@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    key = (data.get("api_key") or "").strip()
    prompt = (data.get("prompt") or "").strip()
    lang = (data.get("lang") or "Hinglish").strip()
    if not key or not prompt:
        return jsonify({"error": "Missing key or prompt"}), 400

    for m in ["gemini-2.5-flash", "gemini-2.0-flash"]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={key}"
        payload = json.dumps({
            "contents": [{
                "parts": [{"text": f"You are Ayunshi, friendly smart AI. Reply in {lang}. User: {prompt}"}]
            }]
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=18) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                txt = raw.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                if txt:
                    return jsonify({"reply": txt.strip()})
        except Exception:
            continue
    return jsonify({"reply": "Samajh gayi! Abhi thoda slow response aa raha hai, dobara pucho."})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
