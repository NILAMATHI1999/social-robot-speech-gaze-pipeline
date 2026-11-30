# people_store.py - G2: saved people (long-term memory), only after a spoken yes
# File: vision/people.json (in .gitignore, never on GitHub / cloud). Biometric personal data:
#   name + up to 5 face vectors (SFace, 128 numbers each) + consent date + expiry date. No photos.
# Expired records are deleted when the file is loaded; "forget me" deletes one record at once.
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
KEEP_DAYS = 30          # expiry of a saved person (consent asked again after that)


class PeopleStore:
    def __init__(self, path=HERE / "people.json", days=KEEP_DAYS):
        self.path, self.days = Path(path), days
        self.people = {}    # K1 -> {"name", "vecs": [np.array], "consent", "expires"}
        self.load() # Calls load() straight away, so the saved people are known from the start.

    def load(self): # read the file and delete expired people
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
        except (json.JSONDecodeError, OSError) as e:            # damaged file: do not crash the robot
            bad = self.path.with_name("people_broken.json")      # still matches .gitignore (people*.json)
            self.path.replace(bad)
            print(f"people file damaged ({type(e).__name__}) -> moved to {bad.name}, starting empty", flush=True)
            return
        today = datetime.now().date().isoformat()
        for kid, p in data.get("people", {}).items():
            if p["expires"] < today:
                print(f"expired: {kid} {p['name']} (consent {p['consent']}) -> deleted", flush=True)
                continue
            p["vecs"] = [np.array(v, dtype=np.float32).reshape(1, -1) for v in p["vecs"]]
            self.people[kid] = p
        self.save()                                     # writes the file again without the expired ones

    def save(self):
        data = {"version": 1, "people": {
            kid: {**p, "vecs": [np.round(v.ravel(), 5).tolist() for v in p["vecs"]]}
            for kid, p in self.people.items()}}
        tmp = self.path.with_suffix(".tmp")  #Write to a temporary file (people.tmp) first.
        tmp.write_text(json.dumps(data))
        os.chmod(tmp, 0o600)                             # only your user account can read the file (privacy).
        tmp.replace(self.path)                           #swaps the temp file in, in one step. If the program crashes mid-write, the old file stays complete and never ends up half-written.

    def match(self, vec, rec, taken=()):
        """Best saved person for this face vector -> (K id, score); (None, -1) if nobody."""
        best, best_s = None, -1.0
        for kid, p in self.people.items():
            if kid in taken:
                continue
            s = max(rec.match(vec, v, cv2.FaceRecognizerSF_FR_COSINE) for v in p["vecs"])
            if s > best_s:
                best, best_s = kid, s
        return best, best_s

    def enroll(self, name, vecs):
        """Called only after a spoken yes. Returns the new K id."""
        n = 1
        while f"K{n}" in self.people:
            n += 1
        kid, now = f"K{n}", datetime.now()
        self.people[kid] = {"name": name, "vecs": list(vecs)[-5:], "consent": now.date().isoformat(),
                            "expires": (now + timedelta(days=self.days)).date().isoformat()}
        self.save()
        print(f"saved {kid} {name} (until {self.people[kid]['expires']})", flush=True)
        return kid

    def forget(self, kid):
        """'Forget me': delete the record and write the file at once."""
        p = self.people.pop(kid, None)
        if p is None:
            return False
        self.save()
        print(f"forgot {kid} {p['name']}", flush=True)
        return True

    def name(self, kid):
        p = self.people.get(kid)
        return p["name"] if p else None
    
    def expires(self, kid):
        """Expiry date of a saved person ('YYYY-MM-DD'), or None."""
        p = self.people.get(kid)
        return p["expires"] if p else None

    def renew(self, kid):
        """Only after a spoken yes: keep this person for another KEEP_DAYS from today. Returns the new date."""
        p = self.people.get(kid)
        if p is None:
            return None
        p["expires"] = (datetime.now() + timedelta(days=self.days)).date().isoformat()
        p["consent"] = datetime.now().date().isoformat()          # renewal = new consent date
        self.save()
        print(f"renewed {kid} {p['name']} (until {p['expires']})", flush=True)
        return p["expires"]