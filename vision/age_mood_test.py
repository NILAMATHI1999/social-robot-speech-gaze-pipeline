# age_mood_test.py - step E test: one face -> age (InsightFace buffalo_l) + mood (EmotiEffLib, ex-HSEmotion)
# Run: ~/age_mood_venv/bin/python age_mood_test.py
# Keys: n neutral, h happy, s sad, u surprised, a angry  -> logs what you SHOWED + what was measured; q quit
import time, csv, datetime, cv2, numpy as np
from pathlib import Path
from insightface.app import FaceAnalysis
from emotiefflib.facial_analysis import EmotiEffLibRecognizer

LOG = Path(__file__).parent / "age_mood_logs" / f"age_mood_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"
SHOWN = {"n": "Neutral", "h": "Happiness", "s": "Sadness", "u": "Surprise", "a": "Anger"}
app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "genderage"])
app.prepare(ctx_id=-1, det_size=(640, 640))                    # -1 = CPU
fer = EmotiEffLibRecognizer(engine="onnx", model_name="enet_b0_8_va_mtl")
LOG.parent.mkdir(exist_ok=True)
log = csv.writer(open(LOG, "w", newline=""))
log.writerow(["time", "shown", "age", "sex", "mood", "mood_prob", "face_px", "ms_age", "ms_mood"])

def measure(frame):
    t0 = time.perf_counter()
    faces = app.get(frame)
    t1 = time.perf_counter()
    if not faces:
        return None
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))   # biggest face = closest person
    x1, y1, x2, y2 = f.bbox.astype(int)
    m = int(0.1 * (x2 - x1))                                                          # 10 % margin around the face
    crop = frame[max(y1 - m, 0):y2 + m, max(x1 - m, 0):x2 + m]
    labels, scores = fer.predict_emotions(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), logits=False)
    t2 = time.perf_counter()
    p = np.asarray(scores).ravel()
    return {"age": int(f.age), "sex": f.sex, "mood": labels[0], "mood_prob": float(p.max()),
            "face_px": int(x2 - x1), "box": (x1, y1, x2, y2),
            "ms_age": (t1 - t0) * 1000, "ms_mood": (t2 - t1) * 1000}
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
while True:
    ok, frame = cam.read()
    if not ok:
        break
    r = measure(frame)
    view = frame.copy()
    if r:
        x1, y1, x2, y2 = r["box"]
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(view, f"age {r['age']} {r['sex']} | {r['mood']} {r['mood_prob']:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(view, f"age {r['ms_age']:.0f} ms | mood {r['ms_mood']:.0f} ms | face {r['face_px']} px", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("age + mood test", view)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if r and chr(k) in SHOWN:
        log.writerow([f"{time.time():.1f}", SHOWN[chr(k)], r["age"], r["sex"], r["mood"], f"{r['mood_prob']:.2f}",
                      r["face_px"], f"{r['ms_age']:.0f}", f"{r['ms_mood']:.0f}"])
        print(f"logged: showed {SHOWN[chr(k)]} -> {r['mood']} {r['mood_prob']:.2f}, age {r['age']}", flush=True)
print(f"log: {LOG}")