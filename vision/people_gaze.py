# people_gaze.py - T4: tracker ID per person + gaze per person + lip crops per person
# Three loops, so the slow gaze model does not slow the tracker:
#   main loop   (~8/s): camera -> YOLO-pose + tracker (body IDs) -> RetinaFace (face boxes) -> face <-> body link
#   gaze thread (~2/s): L2CS on the newest face of every ID -> LOOK / AWAY per ID
#   crop thread (25/s): lip crop of every ID (Light-ASD needs 25 pictures per second)
# Run: ~/step1_vision_venv/bin/python people_gaze.py [video|0] [--tracker tracktrack.yaml] [--save out.mp4]
import sys, json, math, time, argparse, threading, collections, cv2, numpy as np, torch, shutil
from pathlib import Path
from ultralytics import YOLO
from l2cs import Pipeline, select_device
import wave, python_speech_features                 # audio features for Light-ASD (same as gaze_trigger.py)
import sys, json, math, time, argparse, threading, collections, csv, cv2, numpy as np, torch
LIP_MIN_PCT = 50          # lips "speaking" in >= half of the frames = this person talks (chat_demo rule)
LOOK_RECENT_S = 2.0       # candidate = looked at the robot in the last 2 s
MAX_CANDIDATES = 4        # architecture: all lookers are candidates, max 4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "mvp"))
sys.path.insert(0, str(ROOT / "speech_to_speech" / "vision_prototype"))
from gaze_trigger import face_crop, load_asd      # same 112x112 lip crop + Light-ASD model as the one-person version
from step1d_l2cs_gaze import LatestFrameCamera, camera_angle_deg   # webcam: newest frame only; face angle in the picture
PARTNER_GONE_S = 5.0      # architecture: partner's face gone 5 s -> UNLOCK
FACE_KEEP, FACE_EVERY_S = 15, 0.3                  # step E: last 15 face crops per person, one every 0.3 s (RAM only)
AGEMOOD_DIR = Path("/dev/shm/partner_faces")       # RAM disk: the partner's crops for age_mood_worker.py, deleted after
face_keep = collections.defaultdict(lambda: collections.deque(maxlen=FACE_KEEP))
face_keep_t = {}

WEB_IMAGE = ROOT / "mvp" / "web" / "camera.jpg"   # chat_demo's web page shows this file
last_web = 0.0

WEIGHTS = ROOT / "gaze" / "L2CS-Net" / "models" / "L2CSNet_gaze360.pkl"
OFFSET = json.loads((ROOT / "mvp" / "gaze_offset.json").read_text())   # from gaze_trigger.py --calibrate
GAZE_LIMIT_DEG = 15.0          # same limit as gaze_trigger.py
FACE_TOP = 0.4                 # the face must sit in the top 40 % of the body box
FACE_TOP_CUT = 0.65            # body cut off at the bottom of the picture: top 65 % (face_link_diag 30 Nov: face at 0.59 was rejected)
# feature log: one row per visible person per sentence (gaze, lips, timing, decision) -> data to train a model later
FEATURE_LOG = ROOT / "vision" / "tracker_logs" / f"features_{time.strftime('%Y%m%d_%H%M%S')}.csv"
feat_file = open(FEATURE_LOG, "w", newline="")
feat = csv.writer(feat_file)
feat.writerow(["time", "sentence", "sentence_s", "locked_partner", "id", "gaze", "look_age_s",
               "lips_pct", "candidates", "decision"])

ap = argparse.ArgumentParser()
ap.add_argument("source", nargs="?", default="0")
ap.add_argument("--tracker", default="tracktrack.yaml")
ap.add_argument("--save", default="", help="write the drawn video here (for checking + PPT)")
ap.add_argument("--device", default="cpu", help="cpu (laptop) or 0 (Jetson GPU); L2CS wants 0, not cuda")
ap.add_argument("--cam", default="640x480", help="camera size, e.g. 1280x720 (bigger faces for Person ID + lips, slower)")
ap.add_argument("--yolo", default="", help="YOLO model: empty = yolo26n-pose.pt, or e.g. ~/yolo26n-pose_openvino_model")
ap.add_argument("--no-retina", action="store_true", help="timing test only: skip RetinaFace (no faces, no gaze)")
args = ap.parse_args()

YOLO_PATH = Path(args.yolo).expanduser() if args.yolo else next(p for p in [ROOT / "yolo26n-pose.pt", Path.home() / "yolo26n-pose.pt"] if p.exists())
yolo = YOLO(str(YOLO_PATH), task="pose")
print(f"YOLO model: {YOLO_PATH}", file=sys.stderr, flush=True)
gaze = Pipeline(weights=WEIGHTS, arch="ResNet50", device=select_device(args.device, batch_size=1))
lock = threading.Lock()
from person_id import PersonID          # G1/G2: who is it? K = saved person with a name, P = visitor
from people_store import PeopleStore
person = PersonID("2026may", PeopleStore())
person_lock = threading.Lock()          # the main loop and the stdin thread both use `person`
shown = {}                              # track -> last printed (ID, name): print a PID line only when it changes
print("SAVED " + " ".join(f"{k}:{v['name'].replace(' ', '_')}" for k, v in sorted(person.store.people.items())),
      flush=True)                       # chat_demo: names for "Are you ...?" + whose memory to keep
state = {"frame": None, "faces": {}, "gaze": {}, "look_t": {}, "decision": ("", 0.0), "stop": False,
         "partner": None, "partner_seen": 0.0, "look_run": {}}
crops = collections.defaultdict(lambda: collections.deque(maxlen=250))   # {id: (time, crop)}, last 10 s

# CHANGE 8 Dec: blink check switched OFF (user: not needed); liveness = the 2 lip sentences only.
# To switch it back on, remove the # in front of the 6 lines below and delete "mesh = None".
# try:
#     import mediapipe as mp                     # liveness: eyelid points for the blink check (laptop: step1_vision_venv)
#     mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)
# except ImportError:                            # Jetson vision_venv has no mediapipe -> no blink check, 2 lip sentences decide
#     mesh = None
#     print("liveness: mediapipe missing -> blink check off (2 lip sentences)", file=sys.stderr, flush=True)
mesh = None                                    # blink check off
EYE_L = (362, 385, 387, 263, 373, 380)     # Face Mesh points: corner, 2 top, corner, 2 bottom
EYE_R = (33, 160, 158, 133, 153, 144)
EAR_CLOSED, EAR_OPEN = 0.18, 0.25          # eye openness: below = closed, above = open again (starting values, tune)
alive = collections.defaultdict(lambda: {"blink": False, "closed": False, "head": False, "sent": ""})

RELOCK_IOU = 0.5          # new body box overlaps the partner's last box >= 50 % -> same person
RELOCK_WINDOW_S = 1.0     # only right after the partner's ID vanished (someone arriving later = no relock)
first_seen = {}           # track id -> time the tracker first gave it

def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def relock_id(last_box, bodies, old, lost_t, partner_pid, ids_p):
    """Partner's ID gone: a NEW ID at the same place within 1 s = same person. New ID or None."""
    if last_box is None or time.perf_counter() - lost_t > RELOCK_WINDOW_S:
        return None
    best, best_tid = 0.0, None
    for tid, b in bodies.items():
        if tid == old or first_seen.get(tid, 0.0) < lost_t - 0.5:
            continue                                   # ID existed before -> someone else, not the partner's new ID
        pid = ids_p.get(tid, (None, 0))[0]
        if partner_pid and pid and pid != partner_pid:
            continue                                   # Person ID says: a different person
        iou = box_iou(last_box, b)
        if iou > best:
            best, best_tid = iou, tid
    return best_tid if best >= RELOCK_IOU else None

def ear(lm, idx, w, h):
    """Eye openness = eye height / eye width (small = closed)."""
    p = [(lm[i].x * w, lm[i].y * h) for i in idx]
    return (math.dist(p[1], p[5]) + math.dist(p[2], p[4])) / (2 * math.dist(p[0], p[3]) + 1e-6)

def link(faces, bodies, frame_h=None):
    # faces: [face box], bodies: {id: body box} -> {id: face box}
    out = {}
    for x1, y1, x2, y2 in faces:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        best = None
        for pid, (bx1, by1, bx2, by2) in bodies.items():
            cut = frame_h is not None and by2 >= 0.97 * frame_h       # body cut off at the picture's bottom (sitting close)
            top = FACE_TOP_CUT if cut else FACE_TOP                   # then the face sits lower in the visible box
            if bx1 <= cx <= bx2 and by1 <= cy <= by1 + top * (by2 - by1):
                area = (bx2 - bx1) * (by2 - by1)
                if best is None or area < best[1]:      # smallest body that holds the face = best match
                    best = (pid, area)
        if best and best[0] not in out:
            out[best[0]] = [x1, y1, x2, y2]
    return out


def gaze_loop():
    # slow model in its own thread: newest face of every ID -> LOOK / AWAY
    while not state["stop"]:
        with lock:
            frame, faces = state["frame"], dict(state["faces"])
        if frame is None or not faces:
            time.sleep(0.05)
            continue
        ids = list(faces)
        imgs = []
        for pid in ids:
            x1, y1, x2, y2 = [max(int(v), 0) for v in faces[pid]]
            imgs.append(cv2.resize(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB), (224, 224)))
        with torch.no_grad():
            pitch, yaw = gaze.predict_gaze(np.stack(imgs))
        words = {}
        for k, pid in enumerate(ids):                   # L2CS swaps the names (as in gaze_trigger.py)
            y, p = math.degrees(float(pitch[k])), math.degrees(float(yaw[k]))
            look = abs(y - OFFSET["yaw_deg"]) < GAZE_LIMIT_DEG and abs(p - OFFSET["pitch_deg"]) < GAZE_LIMIT_DEG
            words[pid] = "LOOK" if look else "AWAY"
        now = time.perf_counter()
        with lock:                                      # one lock block (a Lock cannot be taken twice)
            state["gaze"] = words
            for pid, w in words.items():
                if w == "LOOK":
                    state["look_t"][pid] = now          # candidate = looked at the robot recently
            partner = state["partner"]
            runs = state["look_run"]
            for pid in ids:
                runs[pid] = runs.get(pid, 0) + 1 if words[pid] == "LOOK" else 0
            trig = [pid for pid in ids if runs[pid] >= 3 and alive[pid]["head"]] if partner is None else []
            for pid in trig:
                runs[pid] = 0
        # lines for chat_demo, same words as gaze_trigger.py: about the partner (locked) or, if none, the first looker
        focus = partner if partner is not None else next((pid for pid in ids if words[pid] == "LOOK"), None)
        if focus in words:
            fx = (faces[focus][0] + faces[focus][2]) / 2
            print(f"{words[focus]} {camera_angle_deg(frame.shape[1], fx):.1f}", flush=True)   # e.g. "LOOK -1.3"
        else:
            print("NOFACE", flush=True)
        print("IDS " + " ".join(f"{pid}:{words[pid]}" for pid in ids), flush=True)          # extra line (chat_demo ignores it)
        # TRIGGER: someone looked 3 gaze updates in a row (~1 s at 2/s) and nobody is locked yet
        for pid in trig:
            print(f"TRIGGER {pid}", flush=True)


def crop_loop():
    # 25 times per second: one lip crop per ID from the newest frame (for the lip check later)
    while not state["stop"]:
        with lock:
            faces = dict(state["faces"])
            # live: the camera's newest frame (30/s) like gaze_trigger, not the slower tracker frame (frozen mouth = "not speaking")
            frame = cam.frame if live else state["frame"]
        if frame is not None:
            now = time.perf_counter()
            for pid, box in faces.items():
                crops[pid].append((now, face_crop(frame, box)))
                
                # the check starts as soon as someone looks, so by the trigger (~1–1.5 s later) the blink is often already seen.
                if now - state["look_t"].get(pid, -99.0) > LOOK_RECENT_S and pid != state["partner"]:
                    continue                                 # blink check only for people looking at the robot
                x1, y1, x2, y2 = [max(int(v), 0) for v in box]
                face = frame[y1:y2, x1:x2]
                if face.size and mesh is not None:
                    res = mesh.process(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
                    if res.multi_face_landmarks:
                        lm = res.multi_face_landmarks[0].landmark
                        e = (ear(lm, EYE_L, face.shape[1], face.shape[0]) + ear(lm, EYE_R, face.shape[1], face.shape[0])) / 2
                        a = alive[pid]
                        if e < EAR_CLOSED:
                            a["closed"] = True
                        elif e > EAR_OPEN and a["closed"]:   # closed -> open again = one blink
                            a["closed"], a["blink"] = False, True
                a = alive[pid]
                line = f"LIVE {pid} blink={'yes' if a['blink'] else 'no'} head={'yes' if a['head'] else 'no'}"
                if line != a["sent"]:
                    a["sent"] = line
                    print(line, flush=True)
        time.sleep(0.04)


def lips(asd, snap, t0, t1, wav_path, short = False):
    # same as gaze_trigger.lip_score, but for one ID's crops: % of frames Light-ASD scores "speaking" (None = too few crops)
    model, head = asd
    times = np.array([t for t, _ in snap])
    real = int(np.sum((times >= t0) & (times <= t1)))
    print(f"lip crops {real} in {t1 - t0:.1f} s = {real / max(t1 - t0, 0.01):.0f}/s", file=sys.stderr, flush=True)
    want = np.arange(t0, t1, 1 / 25)                         # Light-ASD expects 25 face pictures per second
    if len(snap) < 25 or len(want) < 10 or times[0] > t0 + 0.5:
        return None
    idx = np.clip(np.searchsorted(times, want), 0, len(snap) - 1)
    faces = np.array([snap[i][1] for i in idx])
    with wave.open(str(wav_path)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    mfcc = python_speech_features.mfcc(audio, 16000, numcep=13, winlen=0.025, winstep=0.010)
    n = min(len(faces), len(mfcc) // 4)
    dev = next(model.parameters()).device             # where the model is (cpu or cuda)
    a = torch.FloatTensor(mfcc[: n * 4]).unsqueeze(0).to(dev)
    v = torch.FloatTensor(faces[:n]).unsqueeze(0).to(dev)
   
    with torch.no_grad():
        out = model.forward_audio_visual_backend(model.forward_audio_frontend(a), model.forward_visual_frontend(v))
        scores = np.array(head.forward(out, labels=None))
    smooth = np.convolve(scores, np.ones(5) / 5, mode="same")
    speak = smooth > 0
    if short and len(speak) >= 12:                     # locked partner: best 0.5 s (12 frames at 25/s) -> single words
        return round(100 * float(np.convolve(speak, np.ones(12) / 12, mode="valid").max()))
    return round(100 * float(np.mean(speak)))
def save_partner_faces(pid):
    shutil.rmtree(AGEMOOD_DIR, ignore_errors=True)
    AGEMOOD_DIR.mkdir(parents=True)
    crops_now = list(face_keep[pid])
    for i, img in enumerate(crops_now):
        cv2.imwrite(str(AGEMOOD_DIR / f"{i:02d}.jpg"), img)
    print(f"step E: {len(crops_now)} face crops of {pid} saved for age/mood", file=sys.stderr, flush=True)

def lip_requests():
    # the audio side writes "LIP <start> <end> <wav>" per sentence; we answer the lips of every candidate + the decision
    dev = torch.device("cuda:0" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    model, head = load_asd()
    asd = (model.to(dev), head.to(dev))              # Light-ASD on the same device as gaze (GPU on the Jetson)
    print("ready", flush=True)
    for line in sys.stdin:
        if line.strip() == "UNLOCK":                 # chat_demo's unlock rules (look away + silent, bye) -> free the lock
            with lock:
                state["partner"] = None
                state["partner_box"], state["partner_pid"] = None, None   # FIX 2: next chat starts clean
            print("UNLOCKED", flush=True)
            continue
        cmd = line.split(maxsplit=2)                 # ENROLL <track> <name> | FORGET <track> | RENEW <track>
        if cmd and cmd[0] in ("ENROLL", "FORGET", "RENEW") and len(cmd) >= 2 and cmd[1].isdigit():
            tid = int(cmd[1])
            with person_lock:
                kid = person.tracks.get(tid, {}).get("pid")
                if cmd[0] == "ENROLL" and len(cmd) == 3:          # only after the spoken / clicked yes
                    new = person.enroll(tid, cmd[2].strip())
                    print(f"ENROLLED {tid} {new or '-'}", flush=True)
                elif cmd[0] == "FORGET":                          # "forget me": by track, else by the K id chat_demo sends
                    ok = person.forget(tid)
                    if not ok and len(cmd) == 3 and person.name(cmd[2].strip()):
                        kid = cmd[2].strip()
                        ok = person.store.forget(kid)
                        person.people.pop(kid, None)
                    print(f"FORGOTTEN {tid} {kid if ok else '-'}", flush=True)
                elif cmd[0] == "RENEW":                           # yes to "another 30 days?"
                    date = person.store.renew(kid) if person.name(kid) else None
                    print(f"RENEWED {tid} {date or '-'}", flush=True)
                shown.pop(tid, None)                              # the new PID line is printed next frame
            continue
        parts = line.split()
        if len(parts) != 4 or parts[0] != "LIP":
            continue
        t0, t1, wav = float(parts[1]), float(parts[2]), parts[3]
        now = time.perf_counter()
        with lock:
            look_t = dict(state["look_t"])
            snaps = {pid: list(crops[pid]) for pid in state["faces"]}
        partner = state["partner"]
        if partner is not None:                      # LOCKED: only the partner's lips count
            cands = [partner] if partner in snaps else []
        else:                                        # CONFIRM: all recent lookers are candidates
            cands = [pid for pid in snaps if now - look_t.get(pid, -99.0) <= LOOK_RECENT_S][:MAX_CANDIDATES]
        pct = {pid: lips(asd, snaps[pid], t0, t1, wav, short=partner is not None) for pid in cands}
        talking = [pid for pid, p in pct.items() if p is not None and p >= LIP_MIN_PCT]
        if len(talking) == 1:
            decision = f"PARTNER {talking[0]}"
            with lock:
                state["partner"], state["partner_seen"] = talking[0], now      # lock this ID
            if partner is None:                                                # new lock only, not every sentence
                save_partner_faces(talking[0])                                 # step E: crops for age/mood
        elif talking:
            decision = "UNSURE"                      # two people talking: no partner (do not guess)
        else:
            decision = "NONE"
        print("LIPS " + " ".join(f"{pid}:{p}" for pid, p in pct.items()) + f" -> {decision}", flush=True)
        score = pct.get(talking[0]) if len(talking) == 1 else 0
        print(f"LIPSCORE {score}", flush=True)       # the answer chat_demo already understands (>= 50 = partner talks)
        with lock:
            state["decision"] = (decision, now)
        # one row per visible person (also the ones who were not candidates)
        with lock:
            words = dict(state["gaze"])
        lip_requests.n = getattr(lip_requests, "n", 0) + 1          # sentence counter
        for pid in snaps:
            feat.writerow([round(now, 3), lip_requests.n, round(t1 - t0, 2), partner, pid, words.get(pid, "NOFACE"),
                           round(now - look_t[pid], 2) if pid in look_t else "", pct.get(pid, ""), len(cands), decision])
        feat_file.flush()

live = args.source.isdigit()
cam_w, cam_h = (int(v) for v in args.cam.split("x"))
cam = LatestFrameCamera(int(args.source), cam_w, cam_h) if live else cv2.VideoCapture(args.source)
threading.Thread(target=gaze_loop, daemon=True).start()
threading.Thread(target=crop_loop, daemon=True).start()
threading.Thread(target=lip_requests, daemon=True).start()
times = {"yolo": [], "pid": [], "retina": []}
frame_no, t_report = 0, time.perf_counter()
out = None
while True:
    ok, frame = cam.read()
    if not ok:
        break
    t = time.perf_counter()
    t0 = time.perf_counter()
    r = yolo.track(frame, persist=True, tracker=args.tracker, classes=[0], verbose=False)[0]
    t1 = time.perf_counter()
    bodies = {} if r.boxes.id is None else dict(zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist()))
    for tid in bodies:
        first_seen.setdefault(tid, time.perf_counter())
    with person_lock:
        ids_p = person.update(frame, bodies)              # {track: (K1/P1 or None, score)}
        pid_lines = {}
        for tid, (p, s) in ids_p.items():
            if p:
                kb, kbs = person.best_saved(tid)          # best saved candidate, also below the line ("Are you ...?")
                name = (person.name(p) or "-").replace(" ", "_")
                pid_lines[tid] = (p, name, f"PID {tid} {p} {name} {s:.2f} {person.store.expires(p) or '-'} "
                                           f"{kb or '-'} {kbs:.2f}")
    for tid, (p, name, line) in pid_lines.items():
        if shown.get(tid) != (p, name):                   # only when the ID or the name changes
            shown[tid] = (p, name)
            print(line, flush=True)
    t2 = time.perf_counter()
    found = None if args.no_retina else gaze.detector(frame)   # RetinaFace only (fast); gaze runs in its thread
    t3 = time.perf_counter()
    frame_no += 1
    if frame_no > 20:                                     # skip warm-up frames
        times["yolo"].append((t1 - t0) * 1000)
        times["pid"].append((t2 - t1) * 1000)
        times["retina"].append((t3 - t2) * 1000)
    if time.perf_counter() - t_report > 10 and times["yolo"]:
        print(f"frames {len(times['yolo'])} | " + " | ".join(f"{k} median {np.median(v):.1f} max {max(v):.1f} ms" for k, v in times.items()),
              file=sys.stderr, flush=True)
        times = {k: [] for k in times}
        t_report = time.perf_counter()
    faces = link([b for b, _, s in found if s > 0.5], bodies, frame.shape[0]) if found is not None else {}
    if r.keypoints is not None and r.boxes.id is not None:
        for tid, kp in zip(r.boxes.id.int().tolist(), r.keypoints.xy.tolist()):
            fb = faces.get(tid)
            nx, ny = kp[0]                                   # nose keypoint of this body
            alive[tid]["head"] = bool(fb) and nx > 0 and fb[0] <= nx <= fb[2] and fb[1] <= ny <= fb[3]
    
    body_ids = set(r.boxes.id.int().tolist()) if r.boxes.id is not None else set()
    
    with lock:
        p = state["partner"]
        if p is not None and (p in faces or p in body_ids):
            state["partner_seen"] = time.perf_counter()
             
            if p in bodies:
                state["partner_box"] = bodies[p]                      # where the partner is now (for an ID switch)
            pp = ids_p.get(p, (None, 0))[0]
            if pp:
                state["partner_pid"] = pp                             # who the partner is (K1/P1), for the relock check
            if p not in faces and time.perf_counter() - state.get("away_sent", 0.0) > 0.5:
                state["away_sent"] = time.perf_counter()
                print("AWAY", flush=True)                 # body there, face turned -> still here, not looking
        elif p is not None:
            new = relock_id(state.get("partner_box"), bodies, p, state["partner_seen"],
                            state.get("partner_pid"), ids_p)          # FIX 1: person ID (K1/P1) + this frame's Person ID results
            if new is not None:                                       # tracker gave the partner a new ID, same place
                print(f"relock: partner {p} -> {new} (same place)", file=sys.stderr, flush=True)
                state["partner"], state["partner_seen"] = new, time.perf_counter()
                print(f"RELOCK {p} {new}", flush=True)                # chat_demo moves its partner track too
            elif time.perf_counter() - state["partner_seen"] > PARTNER_GONE_S:
                print(f"unlock: partner {p} gone 5 s, bodies now {list(bodies)}", file=sys.stderr, flush=True)
                state["partner"] = None
                state["partner_box"], state["partner_pid"] = None, None   # next partner starts clean
                print("UNLOCKED", flush=True)             # partner's body gone 5 s (architecture step 5)            
    with lock:
        state["frame"], state["faces"] = frame, faces
        words = dict(state["gaze"])
        look_t_now, partner_now = dict(state["look_t"]), state["partner"]
    now_f = time.perf_counter()
    for pid, (x1, y1, x2, y2) in faces.items():
        if now_f - look_t_now.get(pid, -99.0) > LOOK_RECENT_S and pid != partner_now:
            continue                                     # option 1: crops only for lookers (candidates) + partner
        if now_f - face_keep_t.get(pid, 0.0) >= FACE_EVERY_S:
            m = int(0.4 * (x2 - x1))
            crop = frame[max(int(y1) - m, 0):int(y2) + m, max(int(x1) - m, 0):int(x2) + m]
            if crop.size:
                face_keep[pid].append(crop.copy())
                face_keep_t[pid] = now_f
    ms = (time.perf_counter() - t) * 1000

    view = frame.copy()
    for pid, box in bodies.items():
        word = words.get(pid, "...") if pid in faces else "NOFACE"
        col = {"LOOK": (0, 200, 0), "AWAY": (0, 140, 255)}.get(word, (150, 150, 150))
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(view, (x1, y1), (x2, y2), col, 3)
        if pid == state["partner"]:
            cv2.rectangle(view, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (255, 255, 255), 3)
            cv2.putText(view, "PARTNER", (x1 + 5, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        who = ids_p.get(pid, (None, 0))[0]
        label = f"{who or '?'} {person.name(who) or ''}".strip()
        cv2.putText(view, f"ID{pid} {label} {word} crops {len(crops[pid])}", (x1 + 5, max(y1 + 25, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        if pid in faces:
            fx1, fy1, fx2, fy2 = map(int, faces[pid])
            cv2.rectangle(view, (fx1, fy1), (fx2, fy2), col, 1)
    cv2.putText(view, f"tracker loop {ms:.0f} ms", (10, view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    decision, when = state["decision"]
    if decision and time.perf_counter() - when < 3:
        cv2.putText(view, decision, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    if args.save:
        if out is None:
            out = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 10, (view.shape[1], view.shape[0]))
        out.write(view)
    
        # ~3 pictures per second for chat_demo's web page (write to a temp file, then swap: no half-written image)
    if time.perf_counter() - last_web > 0.3:
        tmp = WEB_IMAGE.with_suffix(".tmp.jpg")
        cv2.imwrite(str(tmp), cv2.resize(view, (480, 360)))
        tmp.replace(WEB_IMAGE)
        last_web = time.perf_counter()
    cv2.imshow("people gaze", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

state["stop"] = True
if out is not None:
    out.release()
cv2.destroyAllWindows()