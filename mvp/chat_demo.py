"""MVP step 3: chat demo. ReSpeaker -> Silero VAD (0.8 s pause) -> Whisper -> OpenAI -> Piper.

Same microphone, VAD and Piper code as echo_demo.py; OpenAI answers instead of echoing.
--text-input: type instead of speaking (no microphone, no Whisper) to test the LLM part quickly.

Run (laptop):  export OPENAI_API_KEY=...   then
  ~/mvp_venv/bin/python chat_demo.py --text-input
  ~/mvp_venv/bin/python chat_demo.py --model base.en
Jetson: same environment variables as echo_demo.py, plus --model large-v3-turbo --device cuda --compute-type float16
Stop: Ctrl+C, or say/type "stop chat".
"""

import argparse
import csv
import json
import os
import time
import urllib.request
import subprocess
from pathlib import Path
import random
import threading
import queue                       # always-on mic: audio chunks wait here until we listen
import collections
import struct
import usb.core                    # pyusb: read the ReSpeaker's own sound direction over USB
import http.server                 # built-in small web server: shows the live status page (no install)
import wave                        # save the sentence audio for the lip check
import re
from datetime import datetime
from difflib import SequenceMatcher
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vision"))
from memory_store import MemoryStore, recap_prompt, parse_recap   # G3: memory of saved people (K ids) only
from avatar import avatar_svg             # profile picture without a photo: coloured first letter
import echo_demo                     # same microphone, VAD and Piper code as echo_demo.py
from echo_demo import LOG_DIR, SAMPLE_RATE, record_sentence, speak, start_mic, start_piper, stop_mic

OPENAI_URL = os.environ.get("OPENAI_URL", "https://api.openai.com/v1/chat/completions")   # CHANGE 8 Dec: Ollama = http://localhost:11434/v1/chat/completions
LLM_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")   # fast, non-reasoning chat model
HISTORY_TURNS = 5                                            # user + robot pairs sent as context
GAZE_PYTHON = os.environ.get("GAZE_PYTHON", os.path.expanduser("~/step1_vision_venv/bin/python"))
# which vision script; multi-person = ../vision/people_gaze.py (set GAZE_SCRIPT=...)
GAZE_SCRIPT = os.environ.get("GAZE_SCRIPT", str(Path(__file__).resolve().parent / "gaze_trigger.py"))
LANG =os.environ.get("ROBOT_LANG", "en")                     # en now; de later (robot_de.json + system_prompt_de.txt), reads robot_en.json into CFG and the numbers into NUM.
CONFIG_DIR = Path(__file__).resolve().parent / "config"
CFG = json.loads((CONFIG_DIR / f"robot_{LANG}.json").read_text())
NUM = {k: v["value"] for k, v in CFG["numbers"].items()}       # tuning numbers (their sources are in the JSON)


def load_prompt(name):
    """Prompt file -> one text for the LLM; lines starting with # are notes and are left out."""
    lines = (CONFIG_DIR / f"{name}_{LANG}.txt").read_text().splitlines()
    return " ".join(l.strip() for l in lines if l.strip() and not l.lstrip().startswith("#"))

SYSTEM_PROMPT = load_prompt("system_prompt")          # replaces the whole SYSTEM_PROMPT = ( ... ) block
REPEAT_TEXT = CFG["repeat_text"]
ENGLISH_ONLY = CFG["english_only"]
STOP_PHRASES = tuple(CFG["stop_phrases"])
FILLERS = CFG["fillers"]
GREETINGS = CFG["greetings"]                          # replaces the GREETINGS = [ ... ] block
KNOWN_GREETINGS = CFG["known_greetings"]              # replaces the KNOWN_GREETINGS = [ ... ] block
VISITOR_LINE = CFG["visitor_line"]
SURE_SCORE = NUM["sure_score"]
COOLDOWN_S = NUM["cooldown_s"]
last_end = {"id": None, "track": None, "t": -1e9}   # who ended the last conversation, and when (cool-down)


def remember_end():
    """Conversation ended: remember the partner, so the same person is not greeted again at once."""
    last_end.update(id=(partner_info.get("info") or {}).get("id"), track=partner_info.get("track"), t=time.perf_counter())
UNSURE_LOW = NUM["unsure_low"]
YES_WORDS = tuple(CFG["yes_words"])
NO_WORDS = tuple(CFG["no_words"])
FACE_GONE_S = NUM["face_gone_s"]
NOT_ENGAGED_S = NUM["not_engaged_s"]
STILL_THERE = CFG["still_there"]
GOODBYE = CFG["goodbye"]
LIP_MIN_PCT = NUM["lip_min_pct"]                      # lips "speaking" in >= this % of frames = the partner talks

def ask_llm(history):
    """Send the conversation to OpenAI and return the robot's answer."""
    body = json.dumps({
        "model": LLM_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT + person_note["text"]
                      + ("\n" + style()["llm"] if style().get("llm") else "")}] + history[-2 * HISTORY_TURNS:],
                          }).encode()
    request = urllib.request.Request(OPENAI_URL, data=body, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
    })
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def is_stop(text):
    words = text.lower().strip(" .!?")
    return any(p in words or SequenceMatcher(None, p, words).ratio() > 0.8 for p in STOP_PHRASES)

# ENGAGEMENT: gaze_trigger.py runs the whole time. This thread reads its lines in the background
# and remembers WHEN we last saw a face and WHEN the person last looked at the robot.
# The chat loop later uses these times to decide: stay with the partner, or unlock.
last_face = 0.0                    # time of the last LOOK or AWAY (a face was there)
last_look = 0.0                    # time of the last LOOK (the face looked at the robot)
last_talk = 0.0                    # time of the last speech in the chat (person or robot)
look_run = 0                       # how many LOOK frames in a row (1-2 = noise, 3 = real look)
doa_log = collections.deque(maxlen=600)   # (time, ReSpeaker angle) for the last 60 s, 10 per second
face_log = collections.deque(maxlen=600)  # (time, face angle in the camera) for the last 60 s, from gaze_trigger.py

look_log = collections.deque(maxlen=600)  # (time, True = LOOK / False = AWAY or NOFACE), for "looking while speaking"
faces_in_view = {"n": 0}            # how many faces people_gaze sees now (from its "IDS" line)
DOA_CENTRE_DEG = 182.8             # calibrated 11 Nov 2026: camera angle = (182.8 - ReSpeaker angle) * 0.77
DOA_SCALE = 0.77
MIC_FILE = Path(__file__).resolve().parent / "mic_offset.json"   # written by --calibrate-mic
if MIC_FILE.exists():
    DOA_CENTRE_DEG = json.load(open(MIC_FILE))["centre_deg"]       # mic moved + calibrated: use the new centre
MATCH_TOL_DEG = 15.0               # voice within 15 deg of the face = from that face (step2_voice_face_match.py)

WEB_PORT = 8080                                   # open http://localhost:8080 (later: Pepper tablet shows the same page)
WEB_DIR = Path(__file__).parent / "web"           # index.html (the page) + camera.jpg (latest camera image)
status = {"state": "WAITING", "looking": False, "face_ago": None,      # everything the page shows, updated by main()
          "step2": None, "voice_deg": None, "face_deg": None,
          "turns": [], "times": {}, "not_engaged": 0}

controls = {"typed": None, "mute": False}        # set by the buttons on the web page
MODE_TEXT = {"talk": "I want to talk with you.",            # tap on a card = the partner said this sentence
             "play": "Let's play a game.",
             "story": "Please tell me a story."}
class WebHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        # /status -> status as JSON, /camera.jpg -> latest image, anything else -> the page
        try:
            if self.path == "/status":
                now = time.perf_counter()
                status["face_ago"] = round(now - last_face, 1) if last_face else None   # seconds since a face was seen
                status["rating_open"] = status.get("rating") == "asked" and time.time() - status.get("rating_t", 0) < 120
                status["look_ago"] = round(now - last_look, 1) if last_look else None   # seconds since a look
                status["consent"], status["renew"] = partner_info.get("consent"), partner_info.get("renew")
                p = status.get("person") or {}
                status["avatar"] = avatar_svg(p.get("name") if p.get("mode") == "known" else None, 56)
                body, kind = json.dumps(status).encode(), "application/json"
            elif self.path.startswith("/camera.jpg"):
                body, kind = (WEB_DIR / "camera.jpg").read_bytes(), "image/jpeg"
            
            elif self.path.startswith("/design_img/"):          # photos of the visitor page
                name = Path(self.path).name                     # file name only, no other folders
                body = (WEB_DIR / "design_img" / name).read_bytes()
                kind = "image/png" if name.endswith(".png") else "image/jpeg"

            elif self.path.startswith("/visitor"):
                body, kind = (WEB_DIR / "visitor.html").read_bytes(), "text/html"   # new style-A visitor page
            elif self.path.startswith("/dev"):
                body, kind = (WEB_DIR / "dev.html").read_bytes(), "text/html"
            elif self.path.startswith("/old"):
                body, kind = (WEB_DIR / "index.html").read_bytes(), "text/html"   # old page, kept for comparison
            else:
                body, kind = (WEB_DIR / "visitor.html").read_bytes(), "text/html"  # new visitor page = default
        except FileNotFoundError:
            self.send_error(404)                  # e.g. no camera image yet
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        # buttons on the page send {"cmd": "...", "value": ...} to /cmd
        global NOT_ENGAGED_S
        n = int(self.headers.get("Content-Length", 0))
        msg = json.loads(self.rfile.read(n) or b"{}")
        cmd, value = msg.get("cmd"), msg.get("value")
        if cmd == "type":
            controls["typed"] = str(value).strip() or None       # typed sentence, used instead of speech
        elif cmd == "mute":
            controls["mute"] = not controls["mute"]              # robot answers only on screen
        elif cmd == "not_engaged":
            NOT_ENGAGED_S = float(value)                         # partner_gone() uses the new value
        elif cmd == "note":
            with open(LOG_DIR / "test_notes.csv", "a", newline="") as f:   # pass/fail notes while testing
                csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), value])
        elif cmd == "answer" and value in ("yes", "no"):          # Yes / No button (consent, renewal)
            controls["typed"] = value
        elif cmd == "name_ok":                                  # "Correct" = yes to "did I get your name right?"
            controls["typed"] = "yes"
        elif cmd == "name_set" and partner_info.get("consent") in ("name", "confirm"):
            name = re.sub(r"[^A-Za-zÀ-ÿ' -]", "", str(value)).strip().title()[:40]   # typed spelling, letters only
            if name:
                partner_info.update(name=name, consent="confirm")
                status["name_check"] = name
                controls["typed"] = "yes"                       # typing the right spelling = confirming it
        elif cmd == "forget":                                   # Forget-me button
            controls["typed"] = "forget me"
        elif cmd == "mode" and value in MODE_TEXT:              # tap on Talk / Play / Story card
            status["mode"] = value                              # page shows the mode screen
            controls["typed"] = MODE_TEXT[value]                # like typing: no lip check, the one at the tablet is the partner
            print(f"     tablet tap: mode = {value}", flush=True)
        elif cmd == "home":                                     # Home button clears the mode:so back to the 3 cards
            status["mode"] = None
            print("     tablet tap: home", flush=True)
        elif cmd == "agent":                                    # winning agent from the marketplace (ros_bridge)
            status["agent"] = str(value)[:40]
            print(f"     marketplace: winning agent = {status['agent']}", flush=True)
        elif cmd == "market" and isinstance(value, list):       # MARKET VIEW: last 4 scenes + bids + winner (ros_bridge)
            status["market"] = value[:4]                        # shown on /dev only
        elif cmd == "rating" and value == "done":               # visitor submitted / skipped / closed the rating
            status["rating"] = "done"                           # -> no 120 s wait, next greeting can come
            last_end["t"] = time.perf_counter()                 # cool-down counts from the end of the rating
            print("     rating done -> waiting for the next person", flush=True)
        status["mute"], status["not_engaged_s"] = controls["mute"], NOT_ENGAGED_S
        self.send_response(204)                                  # 204 = ok, nothing to send back
        self.end_headers()


    def log_message(self, *args):
        pass                                      # don't print every request in the terminal


def start_web():
    # runs the web server in the background, next to the chat
    server = http.server.ThreadingHTTPServer(("0.0.0.0", WEB_PORT), WebHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Web page: http://localhost:{WEB_PORT}", flush=True)

look_trigger = threading.Event()   # switched on when gaze_trigger.py prints TRIGGER (looked for 1 s)

trigger_track = {"id": None}       # the track that looked (people_gaze: "TRIGGER <track>")
who = {}                           # track -> Person ID from people_gaze's "PID ..." lines
saved_names = {}                   # K id -> name, from people_gaze's "SAVED K1:Anna ..." line
person_note = {"text": ""}         # extra system-prompt text for the current partner (name + memory)
partner_info = {"track": None, "info": None, "mode": "visitor", "consent": None, "tries": 0, "name": None}
# mode: known / ask:<K id> / visitor;  consent: None (not asked) -> asked -> name -> confirm -> done, or declined
enroll_reply = {"kid": None, "done": threading.Event()}   # people_gaze answers "ENROLLED <track> <K id>"
declined_ids = set()               # visitors (P ids) who said no: not asked again while their P lasts
forget_reply = {"kid": None, "done": threading.Event()}
live_info = {}                     # track -> {"blink": bool, "head": bool} from people_gaze's "LIVE ..." lines
liveness_on = {"v": False}         # True only with --gaze + people_gaze (text tests: everyone counts as live)
lip_ok = {"n": 0}                  # lip-confirmed sentences of the current partner (fallback for people who don't blink visibly)


def is_live(track):
    """Real person? blink seen (and face on a head), or already 2 lip-confirmed sentences."""
    if not liveness_on["v"]:
        return True
    i = live_info.get(track, {})
    return (i.get("blink") and i.get("head")) or lip_ok["n"] >= 2
renew_reply = {"date": None, "done": threading.Event()}    # people_gaze answers "RENEWED <track> <date>"
memory_threads = []                # running memory writers: the program waits for them before it ends   # people_gaze answers "FORGOTTEN <track> <K id>"
memory = MemoryStore()

def read_gaze_lines(gaze):
    global last_face, last_look, look_run
    for line in gaze.stdout:
        parts, now = line.split(), time.perf_counter()
        word = parts[0] if parts else ""                         # LOOK / AWAY / NOFACE / TRIGGER
        if word == "IDS":
            faces_in_view["n"] = len(parts) - 1      # one "ID:LOOK/AWAY" per face in view
        if word == "UNLOCKED":
            last_face = 0.0                    # people_gaze: partner's body gone 5 s -> chat_demo ends the chat now
        if word in ("LIPS", "RELOCK"):
            print("     vision:", line.strip(), flush=True)   # debug: lip decision per face ID / ID change
        if word == "RELOCK" and len(parts) == 3 and partner_info["track"] == int(parts[1]):
            partner_info["track"] = int(parts[2])                       # same person, tracker gave a new ID
        if word in ("LOOK", "AWAY"):
            last_face = now
            if len(parts) > 1:
                face_log.append((now, float(parts[1])))       # where the face is (deg), e.g. "LOOK -1.3"

        if word in ("LOOK", "AWAY", "NOFACE"):
            look_log.append((now, word == "LOOK"))             # every frame: looking at the robot or not

            look_run = look_run + 1 if word == "LOOK" else 0   # count LOOKs in a row, reset on anything else
        if look_run >= 3:              # 3 LOOKs in a row = real look (Cheng et al. 2026, p.4: smooth window 3)
            last_look = now

        if word == "TRIGGER":
            trigger_track["id"] = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
            look_trigger.set()
        if word == "PID" and len(parts) >= 8:               # PID <track> <K1/P1> <name|-> <score> <expiry|-> <best K|-> <best score>
            who[int(parts[1])] = {"id": parts[2], "name": None if parts[3] == "-" else parts[3].replace("_", " "),
                                  "score": float(parts[4]), "expires": None if parts[5] == "-" else parts[5],
                                  "best": (None if parts[6] == "-" else parts[6], float(parts[7]))}
        if word == "SAVED":                                  # SAVED K1:Anna K2:Ben
            saved_names.clear()
            saved_names.update(dict(p.split(":", 1) for p in parts[1:] if ":" in p))
            saved_names.update({k: v.replace("_", " ") for k, v in saved_names.items()})
            gone = memory.cleanup(list(saved_names))         # C8: memory of people no longer saved (expired / forgotten)
            if gone:
                print(f"     memory deleted for {gone} (no longer saved)", flush=True)
        if word == "ENROLLED" and len(parts) >= 3:          # answer to ENROLL: the new K id ("-" = failed)
            enroll_reply["kid"] = None if parts[2] == "-" else parts[2]
            enroll_reply["done"].set()
        
        if word == "LIVE" and len(parts) >= 4:              # LIVE <track> blink=yes|no head=yes|no
            live_info[int(parts[1])] = {"blink": parts[2] == "blink=yes", "head": parts[3] == "head=yes"}
        if word == "FORGOTTEN" and len(parts) >= 3:         # answer to FORGET: which K id was deleted ("-" = none)
            forget_reply["kid"] = None if parts[2] == "-" else parts[2]
            forget_reply["done"].set()
        
        if word == "RENEWED" and len(parts) >= 3:           # answer to RENEW: the new expiry date ("-" = failed)
            renew_reply["date"] = None if parts[2] == "-" else parts[2]
            renew_reply["done"].set()
        if word == "LIPS" and "PARTNER" in parts:           # "LIPS 3:92 5:0 -> PARTNER 3": the confirmed partner's track
            new = int(parts[-1])
            if partner_info["track"] is not None and new != partner_info["track"]:
                partner_info["switched"] = new                # another person answered, not the greeted one
            partner_info["track"] = new
        if word == "LIPSCORE":                                   # gaze_trigger's answer to ask_lips()
            lip_reply["pct"] = None if parts[1] == "none" else int(parts[1])
            lip_reply["done"].set()


def read_doa():
    """Background thread: ReSpeaker direction (DOAANGLE) every 0.1 s, same USB call as step2_voice_face_match.py."""
    dev = usb.core.find(idVendor=0x2886, idProduct=0x0018)        # ReSpeaker Mic Array v2.0
    if dev is None:
        print("ReSpeaker not found on USB: no direction check", flush=True)
        return
    while True:
        raw = dev.ctrl_transfer(0xC0, 0, 0x80 | 0 | 0x40, 21, 8, 100000)   # group 21, offset 0 = DOAANGLE
        try:
            raw = dev.ctrl_transfer(0xC0, 0, 0x80 | 0 | 0x40, 21, 8, 100000)   # group 21, offset 0 = DOAANGLE
        except usb.core.USBError:
            time.sleep(0.5)                     # one failed USB read (cable hiccup): skip it, keep the thread alive
            continue

        doa_log.append((time.perf_counter(), struct.unpack("ii", bytes(raw))[0]))
        time.sleep(0.1)

def look_pct(t_start, t_end):        # how much did the person look at the robot while speaking?"

    # returns % of gaze frames during the sentence where the person looked at the robot (None = no frames)
    frames = [looking for t, looking in look_log if t_start <= t <= t_end]
    return round(100 * sum(frames) / len(frames)) if frames else None


def hint_line(look, lips):    # hint_line: "turn the numbers into one text line for the LLM".
    # measured facts for the LLM, added after the user's words (more facts later: people count, VLM, ...),It collects the facts we have: look % and lips %.
    facts = []
    if look is not None:
        facts.append(f"looked at you {look} % of the time while speaking")
    if lips is not None:
        facts.append(f"lips moving {lips} %")
    return f" [camera: {' | '.join(facts)}]" if facts else ""


def voice_from_partner(t_start, t_end):
    """Step 2 for one sentence: did most of the sound direction come from the partner's face?
    Returns (True / False / None = no data, voice deg, face deg). Majority over the whole sentence,
    because the direction needs about 1 s to settle (home dataset, 11 Nov 2026)."""
    doas = [d for t, d in doa_log if t_start <= t <= t_end]
    faces = [a for t, a in face_log if t_start <= t <= t_end]
    if not doas or not faces:
        return None, None, None
    voice = [((DOA_CENTRE_DEG - d + 180) % 360 - 180) * DOA_SCALE for d in doas]
    face = sorted(faces)[len(faces) // 2]                       # median face position
    close = sum(abs(v - face) <= MATCH_TOL_DEG for v in voice)
    return close >= len(voice) / 2, round(sorted(voice)[len(voice) // 2], 1), round(face, 1)

LIP_WAV = LOG_DIR / "lip_last.wav" # sentence audio for gaze_trigger's lip check
LIP_MAX_S = 6.0                     # FIX C: lip check uses at most the last 6 s of a sentence (long ones gave "no data")
lip_reply = {"pct": None, "done": threading.Event()}   # filled by read_gaze_lines when gaze_trigger answers LIPSCORE

def calibrate_mic(mic, vad):
    """Mic moved? Sit in the middle, look at the camera, say 3 sentences -> new centre in mic_offset.json."""
    global DOA_CENTRE_DEG
    print("\nMIC CALIBRATION: sit in the middle, look at the camera, say 3 sentences (one at a time) ...", flush=True)
    centres = []
    while len(centres) < 3:
        audio, speech_end = record_sentence(mic, vad)
        if audio is None:
            return                                                   # mic stopped
        if len(audio) == 0:
            continue
        t0 = speech_end - len(audio) / SAMPLE_RATE
        doas = sorted(d for t, d in doa_log if t0 <= t <= speech_end)
        faces = sorted(a for t, a in face_log if t0 <= t <= speech_end)
        if len(doas) < 5 or not faces:
            print("     no direction or face data - look at the camera and say it again", flush=True)
            continue
        d, face = doas[len(doas) // 2], faces[len(faces) // 2]
        centres.append((d + face / DOA_SCALE) % 360)                 # voice angle = face angle at this centre
        print(f"     sentence {len(centres)}: mic {d} deg, face {face:.1f} deg -> centre {centres[-1]:.1f}", flush=True)
    centres.sort()
    spread = centres[-1] - centres[0]
    DOA_CENTRE_DEG = centres[1]                                      # middle of the 3
    json.dump({"centre_deg": round(DOA_CENTRE_DEG, 1), "spread_deg": round(spread, 1),
               "date": time.strftime("%Y-%m-%d %H:%M")}, open(MIC_FILE, "w"))
    print(f"MIC CALIBRATION done: centre {DOA_CENTRE_DEG:.1f} deg (was 182.8), spread {spread:.1f} deg -> {MIC_FILE.name}", flush=True)
    if spread > 20:
        print("     WARNING: the 3 sentences disagree by > 20 deg (echo in the room?) - the direction check will be weak", flush=True)

def ask_lips(gaze, audio, t_start, t_end):
    # save the sentence audio and ask gaze_trigger: "were the partner's lips speaking between t_start and t_end?"
    if t_end - t_start > LIP_MAX_S:                       # FIX C: long sentence -> only its last 6 s
        t_start = t_end - LIP_MAX_S
        audio = audio[-int(LIP_MAX_S * SAMPLE_RATE):]
    with wave.open(str(LIP_WAV), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE)
        w.writeframes((audio.clip(-1, 1) * 32767).astype("<i2").tobytes())
    lip_reply["done"].clear()
    gaze.stdin.write(f"LIP {t_start:.3f} {t_end:.3f} {LIP_WAV}\n")
    gaze.stdin.flush()


def lip_result(timeout=5.0):
    # wait for gaze_trigger's answer (it works while Whisper works, so it is usually ready already)
    return lip_reply["pct"] if lip_reply["done"].wait(timeout) else None



def start_gaze(device):
    """Start gaze_trigger.py ONCE. It keeps the camera on for the whole demo (also during the chat),
    and the background thread reads its LOOK / AWAY / NOFACE / TRIGGER lines."""
    cmd = [GAZE_PYTHON, "-u", GAZE_SCRIPT] + (["--device", device] if "gaze_trigger" in GAZE_SCRIPT else ["0", "--device", device])
    if "people_gaze" in GAZE_SCRIPT and os.environ.get("GAZE_CAM"):
        cmd += ["--cam", os.environ["GAZE_CAM"]]      # e.g. GAZE_CAM=1280x720
    # vision runs in its own venv: empty PYTHONPATH so the Jetson's ROS/system packages (old numpy, sympy) are not loaded;
    # YOLO_AUTOINSTALL=False: Ultralytics may not install packages by itself. chat_demo itself keeps the normal PYTHONPATH.
    env = {**os.environ, "PYTHONPATH": "", "YOLO_AUTOINSTALL": "False"}
    gaze_err = open(LOG_DIR / "gaze_stderr.log", "w")            # vision errors / crashes land here (was thrown away)
    gaze = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=gaze_err, text=True, env=env)
    threading.Thread(target=read_gaze_lines, args=(gaze,), daemon=True).start()   # daemon: stops when the demo stops
    return gaze


def wait_for_look():
    """Wait until someone has looked at the camera for 1 s (gaze_trigger.py printed TRIGGER)."""
    print("Waiting: look at the camera for 1 s ...", flush=True)
    look_trigger.clear()   # forget old TRIGGERs (e.g. from looking during the last chat)
    look_trigger.wait()    # sleep here until read_gaze_lines switches it on


def person_for_greeting(wait_s=1.5):
    """Person ID of the person who looked (waits a moment: the first PID line can come after TRIGGER)."""
    t_end = time.perf_counter() + wait_s
    while time.perf_counter() < t_end:
        info = who.get(trigger_track["id"])
        if info:
            return info
        time.sleep(0.1)
    return None


def test_person(text):
    """--test-person 'K1,Anna,0.82' or 'P1,,0,K1,0.33' -> same dict as a PID line (test without camera)."""
    f = text.split(",")[:6]
    f += ["", "", "0", "", "-1", ""][len(f):]                     # fill missing fields with defaults
    f = [x if x or i not in (2, 4) else ("0" if i == 2 else "-1") for i, x in enumerate(f)]   # empty number -> default
    return {"id": f[0], "name": f[1] or None, "score": float(f[2]), "expires": f[5] or None,
            "best": (f[3] or None, float(f[4]))}


def greeting_for(info):
    """Person ID -> (greeting, mode). known: name at once / ask:<K id>: 'Are you X?' / visitor: old greeting."""
    if info and info["name"] and info["score"] >= SURE_SCORE:
        return random.choice(KNOWN_GREETINGS).format(name=info["name"]), "known"
    cand = None
    if info and info["name"]:                                     # saved person, score just above the line
        cand = (info["id"], info["name"])
    elif info and info["best"][0] and UNSURE_LOW <= info["best"][1] < SURE_SCORE:   # visitor who looks like a saved person
        cand = (info["best"][0], saved_names.get(info["best"][0]))
    if cand and cand[1]:
        return CFG["are_you"].format(name=cand[1]), "ask:" + cand[0]
    return random.choice(GREETINGS) + " " + VISITOR_LINE, "visitor"
def set_person_note(kid, name):
    """Known partner: tell the LLM the name + memory. Visitor: nothing."""
    partner_info["kid"] = kid if name else None
    if not kid or not name:
        person_note["text"] = ""
        return
    mem = memory.prompt_text(kid, name)
    person_note["text"] = f"\nThe person in front of you is {name}." + (("\n" + mem) if mem else "")


def is_yes(text):
    t = " " + re.sub(r"[^a-z' ]", " ", text.lower()) + " "
    if any(f" {w} " in t for w in NO_WORDS):
        return False
    return any(f" {w} " in t for w in YES_WORDS)

def is_no(text):
    t = " " + re.sub(r"[^a-z' ]", " ", text.lower()) + " "
    return any(f" {w} " in t for w in NO_WORDS)

def waiting_for_answer():
    """True while the robot waits for a short answer: consent yes/no, name, spelling, renew, 'Are you X?'."""
    pi = partner_info
    return (pi.get("consent") in ("asked", "name", "confirm") or pi.get("renew") == "asked"
            or str(pi.get("mode") or "").startswith("ask:"))

MODE_WORDS = {"play": ("play", "game", "games", "quiz"),        # partner's words -> mode (same idea as YES_WORDS)
              "story": ("story", "stories", "fairy tale"),
              "talk": ("talk", "chat", "question", "questions")}

def mode_from_text(text):
    """'let's play' -> 'play' ... None if no mode word, two different modes, or a long sentence (normal chat)."""
    t = " " + re.sub(r"[^a-z' ]", " ", text.lower()) + " "
    if len(t.split()) > 8:
        return None
    found = [m for m, words in MODE_WORDS.items() if any(f" {w} " in t for w in words)]
    return found[0] if len(found) == 1 else None

#quiz;same game for everyone; only the style changes.
def quiz_line(key):
    """The winning agent's own words for this quiz step (default if it has none)."""
    return style().get(key) or CFG["agent_styles"]["default"][key]

def quiz_show(i, score):
    """Put question i on the page and return it as a spoken sentence."""
    q = CFG["quiz"][i]
    status["quiz"] = {"i": i, "score": score, "total": len(CFG["quiz"]), "q": q["q"], "options": q["options"]}
    return q["q"] + " " + ", ".join(q["options"][:-1]) + ", or " + q["options"][-1] + "?"

def quiz_step(text):
    """One step of the quiz: same steps for everyone, only the words change with the agent."""
    quiz = status.get("quiz")
    if quiz is None or mode_from_text(text) == "play":            # "let's play" = new quiz
        return quiz_line("quiz_start") + " " + quiz_show(0, 0)
    i, score = quiz["i"], quiz["score"]
    q = CFG["quiz"][i]
    heard = set(re.findall(r"[a-z0-9]+", text.lower()))
    picked = [k for k, words in enumerate(q["words"]) if heard & set(words)]
    if len(picked) != 1:                                          # no answer or two answers: ask again
        return CFG["quiz_again"] + " " + quiz_show(i, score)
    if picked[0] == q["right"]:
        score += 1
        said = quiz_line("quiz_right")
    else:
        said = quiz_line("quiz_wrong").format(answer=q["options"][q["right"]])
    if i + 1 < len(CFG["quiz"]):
        return said + " " + quiz_show(i + 1, score)
    status.update(quiz=None, mode=None)                           # finished: back to the 3 cards
    return said + " " + quiz_line("quiz_end").format(score=score, total=len(CFG["quiz"])) + " " + CFG["quiz_next"]
    
def valid_answer(text):
    """Short-answer check for sound that came in with low lips: only a real answer counts."""
    if status.get("mode") is None and not waiting_for_answer():
        return mode_from_text(text) is not None
    if partner_info.get("consent") == "name":
        return extract_name(text) is not None
    return is_yes(text) or is_no(text) or (partner_info.get("consent") == "confirm" and extract_name(text) is not None)
NAME_RE = re.compile(r"(?:my name is|my name's|i am|i'm|call me|it's|it is|this is)\s+([a-z][a-z' -]{0,30})", re.I)


def extract_name(text):
    """'My name is Anna.' / 'Anna' -> 'Anna'; None if it does not look like a name."""
    t = text.strip().strip(".!?")
    m = NAME_RE.search(t)
    words = [w for w in re.split(r"[\s,]+", m.group(1) if m else t) if w]
    if not words or len(words) > 3:
        return None
    name = " ".join(words[:2]).title()
    return None if name.lower() in YES_WORDS + NO_WORDS else name


def send_enroll(gaze, track, name):
    """ENROLL in people_gaze -> new K id (None if it failed). Without camera (text test): pretend K1."""
    if gaze is None or track is None:
        print(f"     (test, no camera) would send: ENROLL {track} {name}", flush=True)
        return "K1"
    enroll_reply["done"].clear()
    gaze.stdin.write(f"ENROLL {track} {name}\n")
    gaze.stdin.flush()
    return enroll_reply["kid"] if enroll_reply["done"].wait(3.0) else None


def say_reply(text, user_text, wav_path):
    """Print + web page + speak one robot sentence (user_text None = robot starts by itself)."""
    global last_talk
    print(f"robot: {text}\n", flush=True)
    status["turns"] = (status["turns"] + ([["you", user_text]] if user_text else []) + [["robot", text]])[-10:]
    status["state"] = "SPEAKING"
    robot_says(text, wav_path)
    last_talk = time.perf_counter()


def consent_step(user_text, gaze):
    """One step of the consent dialogue -> what the robot says next. Saves only after 2 clear yeses."""
    st = partner_info
    if st["consent"] == "asked":                                   # answer to "May I remember you?"
        if is_yes(user_text):
            st.update(consent="name", tries=0)
            return CFG["name_ask"]
        if is_no(user_text) or st["tries"] >= 1:                   # no, or unclear twice -> no
            st["consent"] = "declined"
            declined_ids.add((st["info"] or {}).get("id"))
            return CFG["consent_no"]
        st["tries"] += 1
        return CFG["yes_or_no"]
    if st["consent"] == "name":                                    # answer to "What's your name?"
        name = extract_name(user_text)
        if not name:
            st["tries"] += 1
            if st["tries"] > 2:
                st["consent"] = "declined"
                return CFG["name_fail"]
            return CFG["name_again"]
        st.update(name=name, consent="confirm")
        status["name_check"] = name                                # web page shows the spelling (part D)
        return CFG["name_confirm"].format(name=name)
    if st["consent"] == "confirm":                                 # answer to "Anna, did I get that right?"
        if is_yes(user_text):
            kid = send_enroll(gaze, st["track"], st["name"])
            if not kid:
                st["consent"] = "declined"
                return CFG["save_failed"]
            st.update(consent="done", mode="known")
            saved_names[kid] = st["name"]
            set_person_note(kid, st["name"])
            status["person"] = {"id": kid, "name": st["name"], "mode": "known"}
            status["name_check"] = None
            return CFG["name_saved"].format(name=st["name"])
        st.update(consent="name")
        st["tries"] += 1
        return CFG["name_again"]
    return None

def is_forget(text):
    t = text.lower().strip(" .!?")
    return any(p in t or SequenceMatcher(None, p, t).ratio() >= 0.8 for p in CFG["forget_phrases"])


def send_forget(gaze, track, kid):
    """FORGET in people_gaze -> deleted K id (None if nothing was deleted). Without camera: pretend."""
    if gaze is None:
        print(f"     (test, no camera) would send: FORGET {track} {kid}", flush=True)
        return kid
    forget_reply["done"].clear()
    gaze.stdin.write(f"FORGET {track if track is not None else -1} {kid}\n")
    gaze.stdin.flush()
    return forget_reply["kid"] if forget_reply["done"].wait(3.0) else None


def llm_recap(prompt):
    """Separate LLM call for the memory note (only the recap instruction, not the robot persona)."""
    body = json.dumps({"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}]}).encode()
    request = urllib.request.Request(OPENAI_URL, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def save_memory(history, no_llm):
    """C7: end of a conversation with a SAVED person -> summary + facts into memory/<K id>/ (background)."""
    kid = partner_info.get("kid")
    name = saved_names.get(kid)
    users = [m["content"] for m in history if m["role"] == "user"]
    if not kid or not name or not users:
        return

    def work():
        try:
            if no_llm:                                               # test without OpenAI: a simple note
                summary, facts = f"(test) {name} said: {users[-1][:100]}", {}
            else:
                summary, facts = parse_recap(llm_recap(recap_prompt(name, history)))
            print(f"     memory saved for {kid}: {memory.add(kid, summary, facts)}", flush=True)
        except Exception as e:                                       # never crash the demo because of memory
            print(f"     memory not saved for {kid}: {e}", flush=True)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    memory_threads.append(th)

def days_left(date_text):
    """'2026-12-27' -> days from today (None if no date)."""
    if not date_text:
        return None
    return (datetime.fromisoformat(date_text).date() - datetime.now().date()).days


def send_renew(gaze, track):
    """RENEW in people_gaze -> new expiry date (None if it failed). Without camera: pretend +30 days."""
    if gaze is None or track is None:
        new = (datetime.now().date() + __import__("datetime").timedelta(days=30)).isoformat()
        print(f"     (test, no camera) would send: RENEW {track} -> {new}", flush=True)
        return new
    renew_reply["done"].clear()
    gaze.stdin.write(f"RENEW {track}\n")
    gaze.stdin.flush()
    return renew_reply["date"] if renew_reply["done"].wait(3.0) else None


def partner_gone():
    """Asked by record_sentence about every 0.1 s while nobody speaks.
    Returns WHY to stop listening ("left" / "not engaged"), or None = keep waiting."""
    now = time.perf_counter()
    if now - last_face > FACE_GONE_S:
        return "left"                          # no face for 5 s
    if now - max(last_look, last_talk) > NOT_ENGAGED_S:
        return "not engaged"                   # no look and no speech for 30 s
    return None

def make_wav(text, wav_path):
    # Piper only writes the wav file (no playback): used once at start for the filler sounds
    echo_demo._piper.stdin.write(json.dumps({"text": text, "wav": str(wav_path)}) + "\n")
    echo_demo._piper.stdin.flush()
    echo_demo._piper.stdout.readline()          # "done"

class AlwaysOnMic:
    """Mic started ONCE (like the camera). A thread reads it all the time.
    flush() drops what was heard while the robot spoke; record_sentence() then reads new chunks as before."""

    def __init__(self):
        self.proc = start_mic()
        self.q = queue.Queue()
        self.n_bytes = echo_demo.CHUNK_SAMPLES * echo_demo.CHANNELS * 2     # one 96 ms chunk, all 6 channels
        self.stdout = self                       # record_sentence -> read_chunk(mic) -> mic.stdout.read(n)
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while True:
            raw = self.proc.stdout.read(self.n_bytes)
            self.q.put(raw)
            if len(raw) < self.n_bytes:          # mic stopped
                return

    def flush(self):
        """Forget everything heard so far (robot's own voice, filler, thinking time)."""
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                return

    def read(self, n):
        return self.q.get()

    def stop(self):
        stop_mic(self.proc)
def style():
    """Style card of the agent that won the marketplace auction (default before a winner / unknown agent)."""
    cards = CFG.get("agent_styles", {})
    return cards.get(status.get("agent") or "default", cards.get("default", {"llm": "", "speed": 1.0}))

def robot_says(text, wav_path):
    # speak, unless muted on the web page (then the answer is only shown on screen)
    if controls["mute"]:
        return 0.0, time.perf_counter()
    return speak(text, wav_path, style().get("speed"))      # voice speed from the winning agent's style card
def main():
    global last_talk, NOT_ENGAGED_S        # main changes these shared values

    parser = argparse.ArgumentParser()
    parser.add_argument("--text-input", action="store_true", help="type instead of speaking")
    parser.add_argument("--model", default="base.en")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--lang-model", default=None, help="e.g. tiny: only detects the language, --model base.en writes the text")

    parser.add_argument("--gaze", action="store_true", help="start each conversation by looking at the camera")
    parser.add_argument("--calibrate-mic", action="store_true", help="mic moved: say 3 sentences from the middle, saves mic_offset.json")
    parser.add_argument("--gaze-device", default="cpu", help="cpu (laptop) or 0 (Jetson GPU); L2CS wants 0, not cuda")
    parser.add_argument("--not-engaged-s", type=float, default=NOT_ENGAGED_S,
                        help="no look and no speech this long -> 'So...', same again -> unlock")
    parser.add_argument("--no-llm", action="store_true", help="test without the LLM: robot says 'I heard: ...'")
    parser.add_argument("--test-person", default="", help="test greeting without camera: 'K1,Anna,0.82' or 'P1,,0,K1,0.33'")


    args = parser.parse_args()
    NOT_ENGAGED_S = args.not_engaged_s     # use the value from the command line (partner_gone() reads it)
    status["not_engaged_s"] = NOT_ENGAGED_S                # shown in the page's "Not engaged" box

    if not args.text_input:
        from faster_whisper import WhisperModel
        from faster_whisper.vad import get_vad_model
        print(f"Loading {args.model} on {args.device} ({args.compute_type}) ...", flush=True)
        model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
        lang_model = WhisperModel(args.lang_model, device=args.device, compute_type=args.compute_type) if args.lang_model else None

        vad = get_vad_model()

    LOG_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    source = "text" if args.text_input else args.model.replace("/", "_")
    log_path = LOG_DIR / f"chat_{source}_{args.device}_{stamp}.csv"
    wav_path = LOG_DIR / "piper_last.wav"
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["turn", "user_text", "robot_text", "whisper_s", "llm_s", "piper_synthesis_s",
                  "speech_end_to_speaker_start_s", "stt", "llm_model"])
    start_piper()
    filler_wavs = [LOG_DIR / f"filler_{i}.wav" for i in range(len(FILLERS))]
    for text, path in zip(FILLERS, filler_wavs):   # made once now, so playing a filler later costs no time
        make_wav(text, path)

    print(f"Ready (LLM: {'off, --no-llm' if args.no_llm else LLM_MODEL}). Say or type 'stop chat' to end. Log: {log_path}\n")
    gaze = start_gaze(args.gaze_device) if args.gaze else None   # camera on, only with --gaze
    liveness_on["v"] = bool(args.gaze) and "people_gaze" in GAZE_SCRIPT
    if args.gaze:
        threading.Thread(target=read_doa, daemon=True).start()   # sound direction, only with --gaze
    start_web()                                                  # live status page
    mic = None if args.text_input else AlwaysOnMic()             # mic on for the whole demo (like the camera)
    if args.gaze and args.calibrate_mic and mic is not None:
        calibrate_mic(mic, vad)                                      # then the demo starts as normal
    history, turn, waiting = [], 0, args.gaze or bool(args.test_person)
    if args.test_person:
        saved_names.update({"K1": "Anna"})                 # test: one saved person
    asked = False                          # did we already ask STILL_THERE in this silence?
    told_english = False                   # said "only English" to this person already?

    try:
        while True:
            if waiting:
                status["state"] = "WAITING"
                if args.gaze:
                    wait_for_look()
                info = person_for_greeting() if args.gaze else test_person(args.test_person)
                if status.get("rating") == "asked" and time.time() - status.get("rating_t", 0) < 120:
                    print("     rating still open -> no new greeting yet", flush=True)
                    continue                                          # still WAITING: the visitor is rating
                if args.gaze and time.perf_counter() - last_end["t"] < COOLDOWN_S and (
                      trigger_track["id"] == last_end["track"] or (info and info["id"] == last_end["id"])):
                  print(f"     same person again within {COOLDOWN_S:.0f} s -> no new greeting", flush=True)
                  continue
                greeting, mode = greeting_for(info)      # known: by name / ask: "Are you X?" / visitor: random greeting
                partner_info.update(track=trigger_track["id"], info=info, mode=mode)
                no_again = mode == "visitor" and info is not None and info["id"] in declined_ids
                partner_info.update(consent="done" if mode == "known" else ("declined" if no_again else None),
                                    tries=0, name=None)
                lip_ok["n"] = 0
                if mode == "known" and not is_live(trigger_track["id"]):
                    mode = "unverified"                     # name yes (greeting), memory no until blink / 2 lip sentences
                    partner_info["pending"] = (info["id"], info["name"])
                set_person_note(info["id"], info["name"]) if mode == "known" else set_person_note(None, None)
                if mode == "unverified":
                    person_note["text"] = f"\nThe person in front of you is {info['name']}."   # name only, no memory yet
                partner_info["mode"] = mode
                status["person"] ={"id": info["id"] if info else None, "name": info["name"] if info else None, "mode": mode}
                print(f"     person: {info} -> {mode}", flush=True)
                print(f"robot: {greeting}\n", flush=True)
                status.update(step2=None, voice_deg=None, face_deg=None, lips=None, turns=[], times={}, agent=None, rating=None, rating_t=None, mode=None)   # new partner: clear the page
                told_english = False                       # new person: may need the English hint once

                status["state"] = "SPEAKING"
                robot_says(greeting, wav_path)
                partner_info["renew"] = None
                left = days_left((info or {}).get("expires")) if mode == "known" else None
                if left is not None and 0 <= left <= NUM["renew_window_days"]:
                    partner_info["renew"] = "asked"
                    say_reply(CFG["renew_ask"].format(date=info["expires"]), None, wav_path)
                last_talk = time.perf_counter()   # robot just spoke
                waiting = False
            look = lips = None                             # camera facts for this sentence (typed text: none)

            if controls["typed"]:                          # a sentence typed on the web page
                user_text, controls["typed"] = controls["typed"], None
                speech_end, whisper_s = time.perf_counter(), 0.0

            elif args.text_input:
                user_text = input("you: ").strip()
                speech_end, whisper_s = time.perf_counter(), 0.0
            else:
                status["state"] = "LISTENING" # green light: speak now
                mic.flush()                       # drop what the mic heard while the robot spoke
                audio, speech_end = record_sentence(mic, vad, give_up=lambda: controls["typed"] or (partner_gone() if args.gaze else None))   # stop listening if typed or partner gone
                audio_end = time.perf_counter()   # when the recording really ended (lip check needs exact times)

                status["state"] = "THINKING"
                if audio is None:
                    print("Microphone stopped (is the ReSpeaker connected?)")
                    break
                if len(audio) == 0:            # partner_gone() stopped the listening
                    if controls["typed"]:
                        continue                  # typed on the page: handled at the top of the loop

                    reason = partner_gone()
                    if reason == "not engaged" and not asked:
                        again = CFG["mode_again"] if status.get("mode") is None else STILL_THERE
                        print(f"robot: {again}\n", flush=True)
                        status["state"] = "SPEAKING"
                        robot_says(again, wav_path)
                        last_talk, asked = time.perf_counter(), True   # give them 30 s more
                        continue
                    print(f"robot: {GOODBYE}   [partner unlocked: {reason}]\n", flush=True)
                    status["state"] = "SPEAKING"
                    robot_says(GOODBYE, wav_path)
                    remember_end()                                         # cool-down: no new greeting of this person at once
                    if gaze:
                        gaze.stdin.write("UNLOCK\n"); gaze.stdin.flush()   # people_gaze frees the partner's ID
                    save_memory(list(history), args.no_llm)               # C7: memory for a saved partner (background)
                    history, waiting, asked = [], True, False              # back to waiting for a look (always)
                    continue
                if args.gaze:                     # lips FIRST, Whisper only for the partner (sequential, 16 Nov)
                    ask_lips(gaze, audio, audio_end - len(audio) / SAMPLE_RATE, speech_end + 0.1)
                    speech_start = speech_end - len(audio) / SAMPLE_RATE    # roughly when this sentence started
                    ok, v, f = voice_from_partner(speech_start, speech_end)
                    look = look_pct(speech_start, speech_end)
                    print(f"     Looking at robot: {look if look is not None else 'no data'} % of the sentence", flush=True)

                    status.update(step2=ok, voice_deg=v, face_deg=f)      # for the web page
                    t_lip = time.perf_counter()
                    lips = lip_result()                   # wait for the lip check (Whisper not started yet)
                    status["lips"] = lips
                    print(f"     Lips: {lips if lips is not None else 'no data'} % speaking  "
                          f"(sentence {len(audio) / SAMPLE_RATE:.1f} s, lip wait {time.perf_counter() - t_lip:.2f} s)", flush=True)

                    partner = (lips >= LIP_MIN_PCT) if lips is not None else (ok is not False)
                    # rule B (6 Dec short-word test: 10/20 -> 16/20): waiting for a short answer, one person
                    # in view, voice from the partner's direction -> Whisper anyway, but only a real answer counts
                    answer_only = (not partner and (waiting_for_answer() or status.get("mode") is None)
                                   and faces_in_view["n"] <= 1 and ok is True)
                    if answer_only:
                        print("     -> lips low, but answer wait + voice direction match: Whisper (answers only)", flush=True)
                    if not partner and not answer_only:
                        print("     -> ignored (lips not moving enough), no Whisper\n", flush=True)
                        status["turns"] = (status["turns"] + [["ignored", "(not transcribed)"]])[-10:]   # page shows it grey
                        continue                          # no answer, and it does not count as the partner talking

                t = time.perf_counter()
                if lang_model:                        # option A: tiny only detects the language, base.en writes the text
                    lang, lang_p, all_p = lang_model.detect_language(audio)
                segments, info = model.transcribe(audio, language="en" if lang_model else None, beam_size=5,
                                               condition_on_previous_text=False, vad_filter=False,
                                               temperature=0.0,
                                               hotwords=CFG["hotwords"], initial_prompt=CFG["whisper_prompt"])
                if not lang_model:                    # multilingual model detects the language itself
                    lang, lang_p, all_p = info.language, info.language_probability, info.all_language_probs
                # English's own probability (accented English: top guess may be wrong).
                # English-only models (base.en, small.en) give no list (all_p = None): then use the detected language itself
                en_p = dict(all_p).get("en", 0.0) if all_p else (lang_p if lang == "en" else 0.0)
                print(f"     Language: {lang} {lang_p:.2f} | en {en_p:.2f}", flush=True)
                if en_p < 0.15:                       # not English (0.15 from our tests)
                    print(f"     -> not English ({lang}, en {en_p:.2f}), ignored\n", flush=True)
                    if not told_english and lang_p >= 0.5:      # clearly another language: say once what to do
                        status["state"] = "SPEAKING"
                        robot_says(ENGLISH_ONLY, wav_path)
                        told_english = True
                    continue
                if lang != "en" and not lang_model:  # accented English: top guess was another language -> write it in English
                    print(f"     (top guess {lang}, en {en_p:.2f}: transcribed again as English)", flush=True)
                    segments, info = model.transcribe(audio, language="en", beam_size=5,
                                                      condition_on_previous_text=False, vad_filter=False,
                                                      temperature=0.0,
                                                      hotwords=CFG["hotwords"], initial_prompt=CFG["whisper_prompt"])

                segments = [s for s in segments if s.compression_ratio < 2.4]   # drop repeated hallucinations ("All right. All right. ...")
                
                segments = [s for s in segments if s.avg_logprob > -1.0]        # drop low-confidence text (other language, mumbling)
                
                segments = [s for s in segments if s.no_speech_prob < 0.5]      # drop noise: Whisper itself says "no speech" (speech <= 0.15, tap/cough 0.54-0.72 in our test)
                # noise can make Whisper "say" the hotwords themselves -> drop text made only of hotwords
                HOT = set(CFG["hotwords"].lower().split())          # same words as the hotwords (incl. "forget")
                if segments and set(re.sub(r"[^a-z ]", " ", " ".join(s.text for s in segments).lower()).split()) <= HOT:
                    segments = []
                user_text = " ".join(s.text.strip() for s in segments).strip()
                whisper_s = time.perf_counter() - t
          
                status["times"] = {"whisper": round(whisper_s, 2)}   # show Whisper time for every sentence, also ignored ones

                print(f"you: {user_text or '(nothing)'}")
                if args.gaze and answer_only and user_text and not valid_answer(user_text):
                    print("     -> not a valid answer (lips were low): ignored, ask again\n", flush=True)
                    again = CFG["name_again"] if partner_info.get("consent") == "name" else CFG["yes_or_no"]
                    status["state"] = "SPEAKING"
                    robot_says(again, wav_path)
                    continue
            if not user_text:
            
                continue
            asked, last_talk = False, time.perf_counter()   # the person spoke -> engaged again
            switched = partner_info.pop("switched", None)
            if switched is not None:                              # step 3: greeted person != locked person
                info = who.get(switched)
                greeting, pmode = greeting_for(info)
                if pmode == "known" and not is_live(switched):
                    pmode = "unverified"
                    partner_info["pending"] = (info["id"], info["name"])
                partner_info.update(info=info, mode=pmode, tries=0, name=None,
                                    consent="done" if pmode in ("known", "unverified") else None)
                set_person_note(info["id"], info["name"]) if pmode == "known" else set_person_note(None, None)
                status["person"] = {"id": info["id"] if info else None, "name": info["name"] if info else None, "mode": pmode}
                status["mode"] = None
                print(f"     other person answered (track {switched}): {info} -> {pmode}", flush=True)
                if mode_from_text(user_text) is None:             # no mode word -> intro + mode question first
                    say_reply(greeting, user_text, wav_path)
                    continue
            new_mode = mode_from_text(user_text)                  # "let's play" -> play (same as tapping the card)
            if new_mode and new_mode != status.get("mode"):
                status["mode"] = new_mode
                print(f"     voice: mode = {new_mode}", flush=True)
            elif status.get("mode") is None and not waiting_for_answer():
                status["mode"] = "talk"                           # first real sentence without a mode word = Talk (default)
                print("     voice: no mode word -> mode = talk (default)", flush=True)
            late_hello = None                              # Person ID came after the greeting: catch up now
            if partner_info["info"] is None and partner_info["track"] is not None and who.get(partner_info["track"]):
                late = who[partner_info["track"]]
                partner_info["info"] = late
                if partner_info["mode"] == "visitor" and late["name"] and late["score"] >= SURE_SCORE:
                    partner_info.update(mode="unverified", pending=(late["id"], late["name"]), consent="done")
                    person_note["text"] = f"\nThe person in front of you is {late['name']}."   # name only, memory locked
                    status["person"] = {"id": late["id"], "name": late["name"], "mode": "unverified"}
                    late_hello = random.choice(CFG["known_late"]).format(name=late["name"])
                    print(f"     late Person ID -> {late['id']} {late['name']} (unverified)", flush=True)

            
            if partner_info["mode"].startswith("ask:"):    # answer to "Are you <name>?"
                kid = partner_info["mode"][4:]
                name = saved_names.get(kid) or (partner_info["info"] or {}).get("name")
                if is_yes(user_text):
                    partner_info["mode"] = "known"
                    partner_info["consent"] = "done"
                    set_person_note(kid, name)
                    reply = CFG["are_you_yes"].format(name=name) + " " + CFG["known_modes"]
                else:
                    partner_info["mode"] = "visitor"
                    set_person_note(None, None)
                    reply = CFG["are_you_no"] + " " + VISITOR_LINE
                status["person"]["mode"] = partner_info["mode"]
                print(f"robot: {reply}   [are-you answer: {partner_info['mode']}]\n", flush=True)
                status["turns"] = (status["turns"] + [["you", user_text], ["robot", reply]])[-10:]
                status["state"] = "SPEAKING"
                robot_says(reply, wav_path)
                last_talk = time.perf_counter()
                continue
            
            if is_stop(user_text):
                print("Stop phrase heard. Bye.")
                status.update(rating="asked", rating_t=time.time())    # same end as "goodbye": rating pop-up
                remember_end()                                    # cool-down: no new greeting of this person at once
                if gaze:
                    gaze.stdin.write("UNLOCK\n"); gaze.stdin.flush()       # people_gaze frees the partner's ID
                save_memory(list(history), args.no_llm)           # C7: memory for a saved partner (background)
                if not args.gaze:
                    break
                history, waiting = [], True       # new person, new conversation
                continue
            
            if is_forget(user_text):                                     # C6: "forget me" at any time
                if partner_info["mode"] == "unverified":                 # saved, not checked yet: this sentence passed the lips too
                    lip_ok["n"] += 1
                    if is_live(partner_info["track"]):                   # now checked -> the saved K id may be deleted
                        partner_info["kid"] = partner_info["pending"][0]
                kid = partner_info.get("kid")
                if kid:
                    send_forget(gaze, partner_info["track"], kid)
                    memory.forget(kid)
                    saved_names.pop(kid, None)
                    set_person_note(None, None)
                    partner_info.update(mode="visitor", consent="declined")
                    status["person"] = {"id": None, "name": None, "mode": "visitor"}
                    reply = CFG["forgotten"]
                elif partner_info["mode"] == "unverified":               # still not checked: a photo must not delete anything
                    reply = CFG["forget_check"]
                elif partner_info["consent"] in ("asked", "name", "confirm"):
                    partner_info["consent"] = "declined"
                    reply = CFG["consent_stopped"]
                else:
                    reply = CFG["nothing_to_forget"]
                print(f"     forget me -> {kid or 'nothing saved'}", flush=True)
                say_reply(reply, user_text, wav_path)
                continue
            
            if partner_info.get("renew") == "asked":                 # C3: answer to "another 30 days?"
                partner_info["renew"] = "done"
                old = (partner_info["info"] or {}).get("expires")
                new = send_renew(gaze, partner_info["track"]) if is_yes(user_text) else None
                say_reply(CFG["renew_yes"].format(date=new) if new else CFG["renew_no"].format(date=old),
                          user_text, wav_path)
                continue
            
            lip_ok["n"] += 1                                         # this sentence passed the lip check
            if partner_info["mode"] == "unverified" and is_live(partner_info["track"]):
                kid, name = partner_info["pending"]
                partner_info.update(mode="known", consent="done")
                set_person_note(kid, name)
                status["person"] = {"id": kid, "name": name, "mode": "known"}
                print(f"     liveness ok -> known {kid} {name}", flush=True)
            if partner_info["consent"] in ("asked", "name", "confirm"):   # consent dialogue running: no LLM
                say_reply(consent_step(user_text, gaze), user_text, wav_path)
                continue  
            if status.get("mode") == "play" and not re.search(r"\b(bye|goodbye)\b", user_text.lower()):
                say_reply(quiz_step(user_text), user_text, wav_path)
                continue
            turn += 1
            t = time.perf_counter()
            filler = None if controls["mute"] else subprocess.Popen(
                ["aplay", "-q", "-D", echo_demo.PLAYBACK_DEVICE, str(random.choice(filler_wavs))])   # "Hmm." plays while the LLM works (no waiting)

            hint = hint_line(look, lips)
            print(f"     to LLM: {user_text}{hint}", flush=True)
            if args.no_llm:                       # test mode: no OpenAI, robot repeats what Whisper heard
                bye = any(w in user_text.lower() for w in ("bye", "goodbye"))
                known = saved_names.get(partner_info.get("kid")) if partner_info["mode"] == "known" else None
                answer = (CFG["goodbye_named"].format(name=known) if bye and known
                          else (GOODBYE if bye else "I heard: " + user_text)) + (" [END]" if bye else "")
            else:
                answer = ask_llm(history + [{"role": "user", "content": user_text + hint}])
            llm_s = time.perf_counter() - t
            if "[IGNORE]" in answer:              # partner talks to someone else -> robot stays quiet
                if filler:
                    filler.wait()
                print("     -> [IGNORE] not for the robot, stays quiet\n", flush=True)
                status["turns"] = (status["turns"] + [["ignored", user_text]])[-10:]
                continue

            if "[REPEAT]" in answer:
                answer = CFG["repeat_heard"].format(text=user_text) if user_text else REPEAT_TEXT   # say what was heard
            else:
                history += [{"role": "user", "content": user_text},
                            {"role": "assistant", "content": answer}]
            end_chat = "[END]" in answer          # person said goodbye
            answer = answer.replace("[END]", "").strip()
            if late_hello:
                answer = late_hello + " " + answer         # "Oh, it's you, Nila!" once, in front of the normal answer

            print(f"robot: {answer}")
            status["turns"] = (status["turns"] + [["you", user_text], ["robot", answer]])[-10:]   # last 5 turns

            status["state"] = "SPEAKING"
            if filler:
                filler.wait()                     # let "Hmm." finish before the answer starts

            synth_s, playback_start = robot_says(answer, wav_path)
            last_talk = time.perf_counter()   # robot finished speaking
            told_english = False              # understood again: next misunderstanding may get the hint again

            end_to_speaker = playback_start - speech_end
            print(f"     whisper {whisper_s:.2f} s | llm {llm_s:.2f} s | piper {synth_s:.2f} s | "
                  f"speech end -> robot speaks {end_to_speaker:.2f} s\n", flush=True)
            status["times"] = {"whisper": round(whisper_s, 2), "llm": round(llm_s, 2),
                        "piper": round(synth_s, 2), "total": round(end_to_speaker, 2)}

            log.writerow([turn, user_text, answer, f"{whisper_s:.3f}", f"{llm_s:.3f}", f"{synth_s:.3f}",
                          f"{end_to_speaker:.3f}", source, LLM_MODEL])
            log_file.flush()
            if partner_info["info"] is None and partner_info["track"] is not None:
                partner_info["info"] = who.get(partner_info["track"])     # Person ID came after the greeting
            if (partner_info["mode"] == "visitor" and partner_info["consent"] is None and not end_chat
                    and partner_info["info"] is not None and is_live(partner_info["track"])):   # real person only
                partner_info.update(consent="asked", tries=0)              # ask once per conversation
                say_reply(CFG["consent_ask"], None, wav_path)
            if end_chat:                          # goodbye said -> unlock, wait for the next look
                status.update(rating="asked", rating_t=time.time())    # step D-light: show "Rate this conversation"
                print("     [partner unlocked: goodbye]\n", flush=True)
                remember_end()                                    # cool-down: no new greeting of this person at once
                if gaze:
                    gaze.stdin.write("UNLOCK\n"); gaze.stdin.flush()       # people_gaze frees the partner's ID
                save_memory(list(history), args.no_llm)           # C7: memory for a saved partner (background)
                if not args.gaze:
                    break
                history, waiting, asked = [], True, False

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        for th in memory_threads:          # let a memory note that is still being written finish (max 10 s each)
            th.join(timeout=10)
        log_file.close()
        if mic:
            mic.stop()         # mic off when the demo ends
        if gaze:
            gaze.terminate()   # camera off when the demo ends


if __name__ == "__main__":
    main()
