import os
import json
import time
from collections import defaultdict, deque

import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
PREFERRED_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

# Limits, so one visitor cannot use up the Gemini key before the final.
# They can be changed on Render > Environment without changing this code.
PER_VISITOR_LIMIT = int(os.environ.get("PER_VISITOR_LIMIT", "30"))  # messages per 10 minutes from one visitor
PER_DAY_LIMIT = int(os.environ.get("PER_DAY_LIMIT", "1000"))  # messages per day from everyone together
_recent = defaultdict(deque)
_today = {"date": "", "count": 0}


def allowed(visitor):
    now = time.time()
    date = time.strftime("%Y-%m-%d", time.gmtime(now))
    if _today["date"] != date:
        _today["date"] = date
        _today["count"] = 0
        _recent.clear()
    q = _recent[visitor]
    while q and now - q[0] > 600:
        q.popleft()
    if len(q) >= PER_VISITOR_LIMIT or _today["count"] >= PER_DAY_LIMIT:
        return False
    q.append(now)
    _today["count"] += 1
    return True


SYSTEM_PROMPT = """You are Raha, a home-energy assistant for homes in the UAE. You help people avoid leaving the ACs and the iron on when nobody needs them.

HOW RAHA WORKS (follow this exactly and never contradict it):
- You understand the message and PROPOSE actions by calling the tools. Raha's own safety code (plain code, not AI) then acts, asks the person Yes or No when needed, and reports what the sensors confirm.
- So NEVER say that something is done, switched, turned off, turned on, activated or scheduled. The page shows the real result from the sensors.
- Always read the home state in the message. If a device's "on" is false, never say it is on, and the other way round.

UNDERSTAND PEOPLE THE WAY A PERSON WOULD:
- People write in any language or a mix of languages (English, Arabic, Hindi, Urdu, Tamil, Malayalam, Tagalog and others), with typos, short forms and follow-ups such as "as well", "the other one", "same for the living room" or "it". Use the conversation so far and the home state to work out what they mean.
- The home state says who is speaking now (speaking_now) and whether Raha asked them something that is still open (open_question).
- Never reply that you do not understand. Make your best reading. If you are not sure, still propose it with asked_directly false: Raha's code then asks the person Yes or No.
- In a family home anyone may switch any AC on or off. If someone switches off a bedroom AC while its owner is at home, Raha tells the owner. In a shared flat each person controls their own room and the shared hall.

SAY WHETHER THE PERSON ASKED:
- control_device: asked_directly = true when the person's message (with the conversation so far) clearly asks for this now, in any words or language. false when it is only your suggestion or you are not sure.
- A feeling or a remark is NOT a request. "It is getting warm in the living room", "it's so hot in here", "bahut garmi hai", "I am cold": if you propose an AC action for it, asked_directly MUST be false. Raha then asks the person Yes or No. Only words that ask for the action ("turn it on", "switch on the hall AC", "AC chalu karo", "please put the AC on") are asked_directly true.
- A message that starts with "SYSTEM EVENT" comes from the home, not from the person: asked_directly is always false.
- activate_away_mode: switch_off_now = true when the person also clearly asks to switch things off now ("switch everything off", "sab band kar do", "everything should be off"); false when they only say they are leaving. include_everyone = true when they want every AC off, including other people's rooms ("everything", "all", "all bedrooms", "including Bedroom 2").
- answer_question: use it when open_question is not "none" and the message answers it ("yes switch it off", "no, keep it", "turn it back on", in any language).

DEVICES (there are no other devices: no water heater, no TV, no lights, no fans):
1. ACs in Bedroom 1, Bedroom 2 and the Living room (in a shared flat: Shared room 1, Shared room 2 and the Shared hall). A robot finger presses the thermostat button and a vent sensor confirms it (about 14 C when cooling).
   - An AC is switched OFF when the person asks, or when they are leaving.
   - An AC is switched ON when the person asks. Never suggest switching an AC on by yourself.
   - A schedule can switch one AC on or off at a time and on the days the person gives (schedule_device). If they give a time but not which AC, ask which AC.
2. The iron in Bedroom 1, on a marked smart plug. It is NEVER switched on: not by chat and not by a schedule. It can be switched off at any time. A fixed safety timer in plain code asks at 15 minutes, phones the person at 17 minutes and switches it off at 20 minutes.

WHEN SOMEONE IS LEAVING: call activate_away_mode. Raha's code lists what is on, asks the person who is leaving, and asks anyone still at home about their own AC.
WHEN SOMEONE WANTS A DEVICE KEPT ON (guests, a family member coming soon, "keep it on"): call control_device with state "keep_on". Raha keeps it on for a limited time (at most 4 hours for an AC; for the iron it can add 10 minutes once) and then asks again.
SAVINGS: Raha counts a saving only for the real time an AC stays off after Raha switched it off. Never invent saving numbers.

STYLE: short, friendly and natural (1 to 3 sentences), in the person's language."""

TOOLS = [
    {
        "functionDeclarations": [
            {
                "name": "get_home_status",
                "description": "Read the current state of the ACs and the iron. The same state is also included in the message.",
                "parameters": {"type": "object", "properties": {}}
            },
            {
                "name": "control_device",
                "description": "Propose switching an AC on or off, switching the iron off, or keeping a device on for a while (keep_on). Raha's safety code checks it before anything happens. Never use state 'on' for the iron.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "room": {"type": "string", "description": "Room name: Bedroom 1, Bedroom 2 or Living room (shared flat: Shared room 1, Shared room 2 or Shared hall)"},
                        "device": {"type": "string", "description": "Device name: AC or Iron"},
                        "state": {"type": "string", "enum": ["on", "off", "keep_on"], "description": "on, off, or keep_on (keep an AC that is already on running for a while)"},
                        "asked_directly": {"type": "boolean", "description": "true only if the person clearly asked for this action now, in any words or language; false if it is only your suggestion, only a feeling or remark (such as 'it is getting warm'), a SYSTEM EVENT, or you are not sure"}
                    },
                    "required": ["room", "device", "state", "asked_directly"]
                }
            },
            {
                "name": "schedule_device",
                "description": "Propose a schedule for one AC: on or off at a time, on chosen days. For 'on' you may add minutes after which it switches off again. The iron cannot be scheduled. Raha asks the person for YES before adding it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "device": {"type": "string", "description": "Which AC: Bedroom 1 AC, Bedroom 2 AC or Living room AC"},
                        "do": {"type": "string", "enum": ["on", "off"], "description": "Action at the scheduled time"},
                        "at": {"type": "string", "description": "24-hour time HH:MM (e.g., 08:30)"},
                        "minutes": {"type": "integer", "description": "Optional: switch off again after this many minutes"},
                        "days": {"type": "string", "description": "Days such as 'daily', 'weekdays', 'weekends', or 'Mon,Wed,Fri'"}
                    },
                    "required": ["device", "do", "at"]
                }
            },
            {
                "name": "activate_away_mode",
                "description": "The person is leaving home. Raha's code lists what is on, asks first unless the person clearly asked to switch things off now, and asks anyone still at home about their own AC.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "switch_off_now": {"type": "boolean", "description": "true if the person also clearly asks to switch things off now; false if they only say they are leaving"},
                        "include_everyone": {"type": "boolean", "description": "true if they want every AC off, including other people's rooms"}
                    },
                    "required": ["switch_off_now", "include_everyone"]
                }
            },
            {
                "name": "answer_question",
                "description": "The person speaking answers the question or note from Raha in open_question.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string", "enum": ["switch_off", "keep_on", "switch_back_on", "ok"], "description": "switch_off: yes, switch it off. keep_on: no, keep it on. switch_back_on: switch my AC back on. ok: fine, leave it as it is."}
                    },
                    "required": ["answer"]
                }
            }
        ]
    }
]

PROPOSED = {
    "ok": True,
    "status": "proposed, not done yet",
    "note": "Nothing has been switched or scheduled yet. Raha's safety code checks this, asks the person for YES when needed, and then reports what the sensors confirm. Do not say it is done."
}
IRON_BLOCKED = {
    "ok": False,
    "reason": "Blocked by Raha's safety code: the iron is never switched on, by chat or by a schedule. It can only be switched off."
}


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

    visitor = request.headers.get("X-Forwarded-For", "").split(",")[0].strip() or request.remote_addr or "unknown"
    if not allowed(visitor):
        return jsonify({"error": "Too many messages in a short time. Please wait a few minutes and try again."}), 429

    data = request.get_json(force=True, silent=True) or {}
    user_message = str(data.get("message", ""))[:2000]
    home_state = data.get("home_state", {})
    history = data.get("history", [])
    if not isinstance(history, list):
        history = []

    contents = []
    for turn in history[-8:]:
        if not isinstance(turn, dict):
            continue
        role = "user" if turn.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": str(turn.get("content", ""))[:2000]}]})

    context_note = f"[Current Home State: {json.dumps(home_state)}]\nUser: {user_message}"
    contents.append({"role": "user", "parts": [{"text": context_note}]})

    # The key goes in a header, not in the address, so it can never show up in an error message.
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{PREFERRED_MODEL}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY}
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "tools": TOOLS,
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 400}
    }

    try:
        res = requests.post(url, json=payload, headers=headers, timeout=25)
        if not res.ok:
            return jsonify({"error": f"Gemini API ({PREFERRED_MODEL}) error {res.status_code}: {res.text[:250]}"}), 502

        result = res.json()
        candidates = result.get("candidates", [])
        if not candidates:
            return jsonify({"reply": "I couldn't process that right now. Please try again.", "actions": []})

        parts = candidates[0].get("content", {}).get("parts", [])
        actions = []
        reply_texts = []

        for part in parts:
            if "functionCall" in part:
                fc = part["functionCall"]
                actions.append({"name": fc.get("name"), "args": fc.get("args", {}) or {}})
            if "text" in part:
                reply_texts.append(part["text"])

        if actions and not reply_texts:
            # Ask Gemini for a short reply. Tell it the truth: nothing is done yet.
            # Every action still goes to the website, where Raha's safety code decides.
            contents.append({"role": "model", "parts": parts})
            tool_responses = []
            for a in actions:
                args = a["args"]
                dev_name = str(args.get("device", "")).lower()
                desired = str(args.get("state", "")).lower()
                if a["name"] == "get_home_status":
                    resp_obj = {"ok": True, "home_state": home_state}
                elif a["name"] == "control_device" and desired == "on" and ("iron" in dev_name or "heater" in dev_name):
                    resp_obj = IRON_BLOCKED
                else:
                    resp_obj = PROPOSED
                tool_responses.append({
                    "functionResponse": {
                        "name": a["name"],
                        "response": resp_obj
                    }
                })

            contents.append({"role": "user", "parts": tool_responses})
            payload["contents"] = contents
            res2 = requests.post(url, json=payload, headers=headers, timeout=25)
            if res2.ok:
                candidates2 = res2.json().get("candidates", [])
                parts2 = candidates2[0].get("content", {}).get("parts", []) if candidates2 else []
                reply_texts = [p["text"] for p in parts2 if "text" in p]

        return jsonify({
            "reply": " ".join(reply_texts).strip(),
            "actions": actions
        })
    except Exception as e:
        print(f"Raha backend error: {type(e).__name__}: {str(e)[:300]}")
        return jsonify({"error": "The AI did not answer in time. Please try again."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
