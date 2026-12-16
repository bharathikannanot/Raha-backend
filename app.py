import os
import json
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
PREFERRED_MODEL = os.environ.get("GEMINI_MODEL", "").strip()
RESOLVED_MODEL = None

SYSTEM_PROMPT = """You are Raha, an autonomous home guardian and smart-home AI agent for UAE & GCC residences.
You monitor devices across rooms, protect against safety hazards (like unattended irons, stoves, or water heaters), and optimize DEWA electricity/water usage.
- Keep responses concise, warm, and action-oriented (1-3 short sentences).
- Respond in the same language the user writes in (English or Arabic).
- When controlling devices, use the provided function tools to inspect or update device states."""

TOOLS = [
    {
        "functionDeclarations": [
            {
                "name": "get_home_status",
                "description": "Get the current state of all rooms and smart devices in the home.",
                "parameters": {"type": "object", "properties": {}}
            },
            {
                "name": "control_device",
                "description": "Turn a specific device on or off, or adjust its setting.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "room": {"type": "string", "description": "Room name (e.g., Living Room, Kitchen, Master Bedroom, Laundry)"},
                        "device": {"type": "string", "description": "Device name (e.g., AC, Lights, Iron, Water Heater, Stove)"},
                        "state": {"type": "string", "enum": ["on", "off"], "description": "Desired state"}
                    },
                    "required": ["room", "device", "state"]
                }
            },
            {
                "name": "activate_away_mode",
                "description": "Turn off non-essential appliances and high-risk heating devices when the user is leaving home.",
                "parameters": {"type": "object", "properties": {}}
            }
        ]
    }
]


def get_working_model():
    global RESOLVED_MODEL
    if PREFERRED_MODEL:
        return PREFERRED_MODEL
    if RESOLVED_MODEL:
        return RESOLVED_MODEL
    if not GEMINI_API_KEY:
        return "unconfigured"

    try:
        r = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}",
            timeout=10
        )
        if r.ok:
            models = r.json().get("models", [])
            valid = [
                m["name"].replace("models/", "")
                for m in models
                if "generateContent" in m.get("supportedGenerationMethods", [])
                and "flash" in m["name"].lower()
                and "tts" not in m["name"].lower()
                and "image" not in m["name"].lower()
            ]
            if valid:
                # Pick newest flash model automatically
                valid.sort(reverse=True)
                RESOLVED_MODEL = valid[0]
                return RESOLVED_MODEL
    except Exception:
        pass
    return "gemini-3.5-flash-lite"


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "Raha AI Backend", "model": get_working_model()})


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({
        "live": bool(GEMINI_API_KEY),
        "provider": "gemini",
        "model": get_working_model()
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    if not GEMINI_API_KEY:
        return jsonify({"error": "GEMINI_API_KEY is not set on Render."}), 500

    data = request.get_json(force=True)
    user_message = data.get("message", "")
    home_state = data.get("home_state", {})
    history = data.get("history", [])

    contents = []
    for turn in history[-8:]:
        role = "user" if turn.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": turn.get("content", "")}]})

    context_note = f"[Current Home State: {json.dumps(home_state)}]\nUser: {user_message}"
    contents.append({"role": "user", "parts": [{"text": context_note}]})

    model_name = get_working_model()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "tools": TOOLS,
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 400}
    }

    try:
        res = requests.post(url, json=payload, timeout=25)
        if not res.ok:
            err_detail = res.text[:250]
            return jsonify({"error": f"Gemini API ({model_name}) error {res.status_code}: {err_detail}"}), 502

        result = res.json()
        candidates = result.get("candidates", [])
        if not candidates:
            return jsonify({"reply": "I couldn't process that right now. Please try again."})

        parts = candidates[0].get("content", {}).get("parts", [])
        actions = []
        reply_texts = []

        for part in parts:
            if "functionCall" in part:
                fc = part["functionCall"]
                actions.append({"name": fc.get("name"), "args": fc.get("args", {})})
            if "text" in part:
                reply_texts.append(part["text"])

        if actions and not reply_texts:
            contents.append({"role": "model", "parts": parts})
            tool_responses = [
                {
                    "functionResponse": {
                        "name": a["name"],
                        "response": {"status": "executed", "details": a["args"]}
                    }
                }
                for a in actions
            ]
            contents.append({"role": "user", "parts": tool_responses})
            payload["contents"] = contents
            res2 = requests.post(url, json=payload, timeout=25)
            if res2.ok:
                parts2 = res2.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                reply_texts = [p["text"] for p in parts2 if "text" in p]

        return jsonify({
            "reply": " ".join(reply_texts).strip() or "Done! Your devices have been updated.",
            "actions": actions
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
