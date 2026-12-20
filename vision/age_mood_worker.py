# age_mood_worker.py - step E: partner face crops -> age + mood on the professor's 1-5 scales (JSON on stdout)
# Run by partner_scene_bridge.py: ~/age_mood_venv/bin/python age_mood_worker.py
import sys, json, time, shutil, statistics, cv2
from pathlib import Path
from insightface.app import FaceAnalysis
from emotiefflib.facial_analysis import EmotiEffLibRecognizer

DIR = Path("/dev/shm/partner_faces")
MOOD_MAP = {"Happiness": 5.0, "Surprise": 4.0, "Neutral": 3.0, "Anger": 2.0, "Sadness": 1.0}   # live_scene_publisher.cpp 47-51

def age_scale(age):                                  # live_scene_publisher.cpp 93-96
    age = min(max(age, 1.0), 100.0)
    return round(1.0 + (age - 1.0) / 99.0 * 4.0, 2)

t0 = time.perf_counter()
app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "genderage"])
app.prepare(ctx_id=-1, det_size=(320, 320))
fer = EmotiEffLibRecognizer(engine="onnx", model_name="enet_b0_8_va_mtl")
t1 = time.perf_counter()

ages, moods, labels = [], [], []
for path in sorted(DIR.glob("*.jpg")):
    img = cv2.imread(str(path))
    faces = app.get(img)
    if not faces:
        continue
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    x1, y1, x2, y2 = [max(int(v), 0) for v in f.bbox]
    lab, _ = fer.predict_emotions(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB), logits=False)
    ages.append(float(f.age)); labels.append(lab[0]); moods.append(MOOD_MAP.get(lab[0], 3.0))
shutil.rmtree(DIR, ignore_errors=True)              # privacy: crops deleted right after measuring

if not ages:
    print(json.dumps({"n": 0}))
    sys.exit(0)
age = statistics.median(ages)
print(json.dumps({"n": len(ages), "age": age, "age_score": age_scale(age),
                  "mood": statistics.mode(labels), "mood_score": statistics.median(moods),
                  "ms_load": round((t1 - t0) * 1000), "ms_measure": round((time.perf_counter() - t1) * 1000)}))