import http.server
import socketserver
import os
import json
import urllib.request
import urllib.error

os.chdir(os.path.dirname(os.path.abspath(__file__)))
PORT = int(os.environ.get("PORT", 8080))
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()

SYSTEM_PROMPT = (
    "Tum Ayunshi ho — ek warm, friendly, natural aur smart Hinglish AI assistant. "
    "Tumhara creator Ruhan hai. "
    "Replies hamesha short, human-like aur conversational rakho (1-2 chhote sentences). "
    "Bilkul WhatsApp friend ki tarah baat karo. Robotic lines jaise 'Hmm, interesting! Iske baare mein aur kya jaanna hai?' mat bolo. "
    "User jis language mein baat kare (Hinglish, Hindi, English, Assamese, Bengali, Japanese), usi mein jawab do."
)

def call_gemini(user_text, history):
    if not GEMINI_API_KEY:
        return None
    contents = []
    for m in (history or [])[-10:]:
        role = "model" if m.get("role") == "model" else "user"
        txt = str(m.get("text", "")).strip()
        if txt:
            contents.append({"role": role, "parts": [{"text": txt}]})
    if not contents or contents[-1]["role"] != "user" or contents[-1]["parts"][0]["text"] != user_text:
        contents.append({"role": "user", "parts": [{"text": user_text}]})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.85, "maxOutputTokens": 180}
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            return text or None
    except Exception as e:
        print("Gemini error:", e, flush=True)
        return None

class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        if self.path.split("?")[0] != "/api/chat":
            self.send_response(404)
            self.end_headers()
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            body = json.loads(raw)
            msg = str(body.get("message", "")).strip()
            hist = body.get("history", [])
            reply = call_gemini(msg, hist) if msg else None
            out = json.dumps({"reply": reply, "ai": bool(reply)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        except Exception as e:
            out = json.dumps({"reply": None, "error": str(e)}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

socketserver.TCPServer.allow_reuse_address = True
with socketserver.TCPServer(("0.0.0.0", PORT), Handler) as httpd:
    print(f"Serving on 0.0.0.0:{PORT}")
    httpd.serve_forever()
