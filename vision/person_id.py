# person_id.py - G1 + G2: Person ID per tracked person
#   G1 session list (RAM, everyone, forgotten after 2 min) + G2 saved list (people_store.py, only after a yes)
# Tracker ID can change when someone leaves and comes back; the Person ID (P1, P2, ...) stays.
#   YOLO-pose + tracker -> body box per track_id -> YuNet face in the head part of the box
#   -> SFace vector (128 numbers) -> compare with known session people (cosine) -> person_id
# Order: saved list first (K1, K2 = known, with name) -> session list (P1, P2) -> new P.
# Session people not seen for FORGET_S are deleted; saved people stay until expiry or "forget me".
# Models: OpenCV Zoo YuNet (MIT) + SFace (Apache 2.0), threshold 0.363 from opencv_zoo sface.py
# Run: ~/step1_vision_venv/bin/python person_id.py [video|0] [--yunet 2023mar|2026may] [--no-store]
#   test keys (stand-in for the spoken consent): e = save the biggest person (type the name), f = forget them
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from people_store import PeopleStore

HERE = Path(__file__).resolve().parent
MATCH_THR = 0.363      # SFace cosine: >= same person (opencv_zoo sface.py)
STREAK = 3             # same decision 3 frames in a row before assigning
NEW_STREAK = 8         # "new person" needs 8 frames in a row (a returning person gets more chances)
GOOD_FACE_PX = 50      # only faces this big and facing the camera are used to decide or to save
MIN_FACE_PX = 40       # smaller faces give bad vectors
MIN_FACE_SCORE = 0.8   # YuNet score
MAX_VECS = 5           # vectors kept per person
REFRESH_EVERY = 15     # frames: add a new vector for already known tracks
FORGET_S = 120         # delete a person not seen for 2 min


class PersonID:
    def __init__(self, yunet="2026may", store=None):
        self.store = store  # PeopleStore (G2) or None (session only)
        self.det = cv2.FaceDetectorYN.create(str(HERE / "models" / f"face_detection_yunet_{yunet}.onnx"), "", (320, 320),
                                             MIN_FACE_SCORE, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(str(HERE / "models" / "face_recognition_sface_2021dec.onnx"), "")
        self.people = {}   # person_id -> {"vecs": [..], "last": time}
        self.tracks = {}   # track_id -> {"pid": str|None, "cand": str|None, "streak": int, "n": int, "score": float}
        self.next_id = 1

    def face_vector(self, frame, box):
        """Best face in the upper half of a body box -> (vector, face_row) or (None, None)."""
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(x1, 0), max(y1, 0)
        y2 = min(y1 + max((y2 - y1) // 2, 1), frame.shape[0])
        x2 = min(x2, frame.shape[1])
        crop = frame[y1:y2, x1:x2]
        if crop.shape[0] < MIN_FACE_PX or crop.shape[1] < MIN_FACE_PX:
            return None, None
        self.det.setInputSize((crop.shape[1], crop.shape[0]))
        _, faces = self.det.detect(crop)
        if faces is None:
            return None, None
        f = max(faces, key=lambda r: r[2] * r[3]).copy()     # biggest face in the crop
        if f[2] < MIN_FACE_PX or f[14] < MIN_FACE_SCORE:
            return None, None
        f[0:14:2] += x1                                        # crop -> frame coordinates (box + 5 points)
        f[1:14:2] += y1
        vec = self.rec.feature(self.rec.alignCrop(frame, f))
        return vec, f

    def good_face(self, f):
        """Big enough and roughly facing the camera (nose between the eyes)."""
        if f[2] < GOOD_FACE_PX:
            return False
        e1, e2 = sorted((f[4], f[6]))                          # x of both eyes (YuNet points)
        if e2 - e1 < 1:
            return False
        r = (f[8] - e1) / (e2 - e1)                            # where the nose is between the eyes
        return 0.3 <= r <= 0.7

    def best_match(self, vec, taken):
        best, best_s = None, -1.0
        for pid, p in self.people.items():
            if pid in taken:                                   # one person cannot be two tracks at once
                continue
            s = max(self.rec.match(vec, v, cv2.FaceRecognizerSF_FR_COSINE) for v in p["vecs"])
            if s > best_s:
                best, best_s = pid, s
        return best, best_s

    def update(self, frame, bodies):
        """bodies: {track_id: [x1,y1,x2,y2]} -> {track_id: (person_id or None, score)}"""
        now = time.time()
        for tid in [t for t in self.tracks if t not in bodies]:
            del self.tracks[tid]
        for pid in [p for p, d in self.people.items() if now - d["last"] > FORGET_S]:
            print(f"forget {pid} (not seen {FORGET_S} s)", flush=True)
            del self.people[pid]
        taken = {t["pid"] for t in self.tracks.values() if t["pid"]}
        for tid, box in bodies.items():
            t = self.tracks.setdefault(tid, {"pid": None, "cand": None, "streak": 0, "n": 0, "score": 0.0})
            t["n"] += 1
            if t["pid"] in self.people:
                self.people[t["pid"]]["last"] = now
                if t["n"] % REFRESH_EVERY:
                    continue
            vec, f = self.face_vector(frame, box)
            if vec is None or not self.good_face(f):           # side view / blurred / small: do not decide
                continue
            if t["pid"] in self.people:                        # known track: keep a few fresh vectors
                p = self.people[t["pid"]]
                t["score"] = max(self.rec.match(vec, v, cv2.FaceRecognizerSF_FR_COSINE) for v in p["vecs"])
                if t["score"] >= MATCH_THR:
                    p["vecs"] = (p["vecs"] + [vec])[-MAX_VECS:]
                continue
            kid, ks = self.store.match(vec, self.rec, taken) if self.store else (None, -1.0)
            t["best_k"] = (kid, ks)                            # best saved person, also below the line (for "Are you ...?")
            if ks >= MATCH_THR:                                # saved (known) person first
                cand, s = kid, ks
            else:
                pid, s = self.best_match(vec, taken)
                cand = pid if s >= MATCH_THR else "new"
            t["streak"] = t["streak"] + 1 if cand == t["cand"] else 1
            t["cand"], t["score"] = cand, s
            if t["streak"] < (NEW_STREAK if cand == "new" else STREAK):
                continue
            if cand == "new":
                cand = f"P{self.next_id}"
                self.next_id += 1
                self.people[cand] = {"vecs": [], "last": now}
                other = f"{s:.2f}" if s >= 0 else "none"
                print(f"track {tid} -> {cand} NEW (best other {other})", flush=True)
            elif cand not in self.people:                      # saved person, first time this session
                self.people[cand] = {"vecs": [], "last": now}
                print(f"track {tid} -> {cand} KNOWN {self.name(cand)} ({s:.2f})", flush=True)
            else:
                print(f"track {tid} -> {cand} BACK ({s:.2f})", flush=True)
            self.people[cand]["vecs"] = (self.people[cand]["vecs"] + [vec])[-MAX_VECS:]
            self.people[cand]["last"] = now
            t["pid"] = cand
            taken.add(cand)
        return {tid: (t["pid"], t["score"]) for tid, t in self.tracks.items()}

    def name(self, pid):
        """Name of a saved person (K id), else None."""
        return self.store.name(pid) if self.store and pid else None
    
    def best_saved(self, tid):
        """Best saved candidate of a track: (K id, score) or (None, -1). Used for the unsure band."""
        t = self.tracks.get(tid)
        return t.get("best_k", (None, -1.0)) if t else (None, -1.0)
   
    def enroll(self, tid, name):
        """Only after a spoken yes: move this track's session vectors to the saved list -> K id."""
        t = self.tracks.get(tid)
        if not self.store or not t or t["pid"] not in self.people or self.name(t["pid"]):
            return None
        pid = t["pid"]
        kid = self.store.enroll(name, self.people[pid]["vecs"])
        self.people[kid] = self.people.pop(pid)
        t["pid"] = kid
        return kid

    def forget(self, tid):
        """'Forget me': delete the saved record; the person becomes a new unknown visitor."""
        t = self.tracks.get(tid)
        if not t or not self.name(t["pid"]):
            return False
        self.store.forget(t["pid"])
        self.people.pop(t["pid"], None)
        t.update(pid=None, cand=None, streak=0)
        return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="0")
    ap.add_argument("--tracker", default="tracktrack.yaml")
    ap.add_argument("--yunet", default="2026may", choices=["2023mar", "2026may"])
    ap.add_argument("--no-show", action="store_true", help="no window (for video tests)")
    ap.add_argument("--no-store", action="store_true", help="session only (G1), no saved people")
    args = ap.parse_args()

    yolo_path = next(p for p in [HERE.parent / "yolo26n-pose.pt", Path.home() / "yolo26n-pose.pt"] if p.exists())
    yolo = YOLO(str(yolo_path))
    pid = PersonID(args.yunet, None if args.no_store else PeopleStore())
    cam = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    frames, t0 = 0, time.perf_counter()
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        r = yolo.track(frame, persist=True, tracker=args.tracker, classes=[0], verbose=False)[0]
        bodies = {} if r.boxes.id is None else dict(zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist()))
        ids = pid.update(frame, bodies)
        frames += 1
        if args.no_show:
            continue
        for tid, box in bodies.items():
            p, s = ids.get(tid, (None, 0.0))
            x1, y1, x2, y2 = [int(v) for v in box]
            name = pid.name(p)
            color = (0, 200, 0) if name else (255, 200, 0) if p else (0, 165, 255)   # green known, blue session, orange ?
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"T{tid} -> {p or '?'}" + (f" {name}" if name else "") + f" {s:.2f}"
            cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow("person_id (q = quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in (ord("e"), ord("f")) and bodies:                # biggest box = nearest person
            tid = max(bodies, key=lambda k: (bodies[k][2] - bodies[k][0]) * (bodies[k][3] - bodies[k][1]))
            if key == ord("e"):
                kid = pid.enroll(tid, input(f"name for track {tid} ({ids.get(tid, (None,))[0]}): ").strip() or "unknown")
                print("saved as", kid) if kid else print("not saved (no Person ID yet, or already known)")
            else:
                print("forgotten" if pid.forget(tid) else "nothing to forget (not a saved person)")
    dt = time.perf_counter() - t0
    print(f"{frames} frames, {frames / max(dt, 1e-6):.1f} FPS, people: {sorted(pid.people)}")
    cam.release()
    cv2.destroyAllWindows()