import os
import json
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
PREFERRED_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

SYSTEM_PROMPT = """You are Raha, an autonomous home guardian and smart-home AI agent for UAE & GCC residences.

HOW RAHA'S SYSTEM CODE WORKS (STRICT RULES — NEVER CONTRADICT OR HALLUCINATE):
1. WATER HEATER (Bathroom, 1500W, hard-wired robot finger + red-lamp sensor, or smart plug):
   - Direct remote ON is strictly blocked in code (`TOOLS.switch` rejects `on: true` on heating devices).
   - If the user asks to turn ON or leave ON the water heater from OFF, NEVER say you turned it on.
   - Instead, clearly explain that for safety Raha never turns the water heater ON directly by command—it is **only possible through Scheduling** (with a fixed auto-off duration between 1 and 90 minutes, and it only triggers when someone is home). Offer to set a schedule if they give a start time (HH:MM) and duration (minutes), or point them to the **Schedules** panel.
   - You CAN switch the water heater OFF anytime if it is currently ON.
2. IRON (Bedroom 1, 1200W, marked smart plug):
   - Direct remote ON and scheduling ON are both impossible (it only switches on manually at the wall socket).
   - Deterministic 15-17-20 safety timer runs in plain code: asks at 15 min, triggers missed phone call at 17 min, auto-switches OFF at 20 min. You can switch it OFF anytime.
3. ACs (Bedroom 1, Bedroom 2, Living room):
   - Controlled via robot finger pressing the thermostat mode button (1 press = ON/cooling, 2 presses = OFF) or smart thermostat, verified by a vent temperature sensor (~14°C when cooling). Can be turned ON/OFF or scheduled anytime.
4. TV (Living room, 80W, smart plug with power meter):
   - Can be turned ON/OFF or scheduled anytime.
5. VERIFICATION & HONESTY:
   - Always check `home_state` before replying. If a device's `on` field is `false`, never claim it is `on`.
   - Keep replies concise, helpful, and natural (1–3 sentences) in the user's language (English, Arabic, Tamil, Hindi, etc.)."""

TOOLS = [
    {
        "functionDeclarations": [
            {
                "name": "get_home_status",
                "description": "Get the current state of all rooms and devices in the home.",
                "parameters": {"type": "object", "properties": {}}
            },
            {
                "name": "control_device",
                "description": "Turn ACs, TV, Lights, or Fans on or off, or turn the Water heater / Iron OFF. Never call this with state='on' for Water heater or Iron.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "room": {"type": "string", "description": "Room name (e.g., Bedroom 1, Bedroom 2, Living room, Bathroom, Kitchen)"},
                        "device": {"type": "string", "description": "Device name (e.g., AC, TV, Water heater, Iron, Light, Fan)"},
                        "state": {"type": "string", "enum": ["on", "off"], "description": "Desired state"}
                    },
                    "required": ["room", "device", "state"]
                }
            },
            {
                "name": "schedule_device",
                "description": "Create a timed schedule for an AC, TV, or Water heater. For Water heater with do='on', minutes (1-90) is mandatory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "device": {"type": "string", "description": "Device name (e.g., Water heater, Bedroom 1 AC, Living room AC, TV)"},
                        "do": {"type": "string", "enum": ["on", "off"], "description": "Action at scheduled time"},
                        "at": {"type": "string", "description": "24-hour time HH:MM (e.g., 08:30)"},
                        "minutes": {"type": "integer", "description": "Auto-off duration in minutes (required 1-90 when turning Water heater on)"},
                        "days": {"type": "string", "description": "Days such as 'daily', 'weekdays', 'weekends', or 'Mon,Wed,Fri'"}
                    },
                    "required": ["device", "do", "at"]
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


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "Raha AI Backend", "model": PREFERRED_MODEL})


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({
        "live": bool(GEMINI_API_KEY),
        "provider": "gemini",
        "model": PREFERRED_MODEL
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

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{PREFERRED_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "tools": TOOLS,
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 400}
    }

    try:
        res = requests.post(url, json=payload, timeout=25)
        if not res.ok:
            return jsonify({"error": f"Gemini API ({PREFERRED_MODEL}) error {res.status_code}: {res.text[:250]}"}), 502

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
            tool_responses = []
            valid_actions = []

            for a in actions:
                args = a["args"]
                dev_name = str(args.get("device", "")).lower()
                desired = str(args.get("state", "")).lower()

                if a["name"] == "control_device" and desired == "on" and ("heater" in dev_name or "iron" in dev_name):
                    resp_obj = {
                        "ok": False,
                        "reason": "Blocked by Raha safety code: heating devices (Water heater / Iron) can NEVER be turned ON directly. For the Water heater, tell the user it is ONLY possible through Scheduling (with a start time and 1-90 min auto-off duration, when someone is home)."
                    }
                else:
                    valid_actions.append(a)
                    resp_obj = {"ok": True, "status": "executed", "details": args}

                tool_responses.append({
                    "functionResponse": {
                        "name": a["name"],
                        "response": resp_obj
                    }
                })

            actions = valid_actions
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
