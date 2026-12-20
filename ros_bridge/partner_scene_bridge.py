"""Bridge: our robot (chat_demo /status) -> professor's Social Marketplace (ROS 2).

When a partner is locked (first sentence that passed the lip check), send SceneParameters for THIS partner only,
and print the winning agent (from /current_feedback_agent).
Run (his nodes already running, chat_demo running):
  source /opt/ros/jazzy/setup.bash && source ~/sm_ws/install/setup.bash
  python3 ~/projects/social-robot-speech-gaze-pipeline/ros_bridge/partner_scene_bridge.py
"""
import json
import urllib.request
import subprocess
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String
from social_marketplace_interfaces.msg import SceneParameters, AgentParameters   # MARKET VIEW: + AgentParameters (bids)
from pathlib import Path
import time                                     # MARKET VIEW: time of each scene

STATUS_URL = "http://localhost:8080/status"   # chat_demo's web status (no change to chat_demo needed)
CMD_URL = "http://localhost:8080/cmd"         # chat_demo's command endpoint (same one the page's buttons use)
NEUTRAL = 3.0                                  # age / mood: not measured yet -> middle of his 1-5 scale
AGE_MOOD = [str(Path.home() / "age_mood_venv/bin/python"),
            str(Path(__file__).resolve().parent.parent / "vision" / "age_mood_worker.py")]   # step E

class PartnerSceneBridge(Node):
    def __init__(self):
        super().__init__("partner_scene_bridge")
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)        # same QoS as his scene node
        self.pub = self.create_publisher(SceneParameters, "scene_parameters", latched)
        self.create_subscription(String, "/current_feedback_agent", self.on_winner, latched)
        self.scene_id = 0
        self.sent = False                     # one scene per conversation
        self.create_subscription(AgentParameters, "bid_offers", self.on_bid, 20)   # MARKET VIEW: every agent's bid
        self.history, self.current, self.raw = [], None, {}   # MARKET VIEW: last 4 scenes for the /dev page
        self.create_timer(0.5, self.check_status)

    def check_status(self):
        try:
            with urllib.request.urlopen(STATUS_URL, timeout=1) as r:
                s = json.load(r)
        except Exception:
            return                            # chat_demo not running (yet)
        if s.get("state") == "WAITING":
            self.sent = False                 # conversation over -> the next partner gets a new scene
            return
        partner_spoke = any(t[0] == "you" for t in s.get("turns", []))   # a sentence passed the lip check
        if partner_spoke and not self.sent:
            p = s.get("person") or {}
            known = p.get("mode") in ("known", "unverified")             # saved person (our Person ID)
            self.send_scene(5.0 if known else 1.0, p)
            self.sent = True
    
    def measure_age_mood(self):
        self.raw = {}                         # MARKET VIEW: raw age (years) + mood label of this partner
        try:
            out = subprocess.run(AGE_MOOD, capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
            r = json.loads(out[-1])
        except Exception as e:
            self.get_logger().warn(f"age/mood not measured ({e}) -> {NEUTRAL}")
            return NEUTRAL, NEUTRAL
        if not r.get("n"):
            self.get_logger().warn(f"age/mood: no face crops -> {NEUTRAL}")
            return NEUTRAL, NEUTRAL
        self.get_logger().info(f"age/mood: {r['n']} crops, age {r['age']:.0f} -> {r['age_score']}, "
                               f"mood {r['mood']} -> {r['mood_score']} ({r['ms_load']} + {r['ms_measure']} ms)")
        self.raw = {"age_years": round(r["age"]), "mood": r["mood"], "crops": r["n"]}   # MARKET VIEW
        return r["age_score"], r["mood_score"]

    def send_scene(self, level, person):
        self.scene_id += 1
        msg = SceneParameters()
        msg.scene_id = self.scene_id
        msg.parameter_names = ["age", "professional_level", "emotional_state"]
        age_s, mood_s = self.measure_age_mood()
        msg.parameter_values = [age_s, level, mood_s]
        self.pub.publish(msg)
        self.get_logger().info(f"scene {self.scene_id} sent for partner {person.get('id')} ({person.get('mode')}): "
                               f"age {age_s}, level {level}, mood {mood_s}")
        # MARKET VIEW: start a new entry (newest first, keep 4) and show it on /dev
        self.current = {"time": time.strftime("%H:%M:%S"), "scene_id": self.scene_id,
                        "partner": f"{person.get('name') or person.get('id') or '?'} ({person.get('mode') or '-'})",
                        "raw": self.raw or {"note": "not measured -> 3.0"},
                        "scene": dict(zip(msg.parameter_names, msg.parameter_values)), "bids": [], "winner": None}
        self.history = ([self.current] + self.history)[:4]
        self.push_market()

    def on_bid(self, msg):
        # MARKET VIEW: same score as his bidding platform = Manhattan distance to the scene (smallest wins)
        if not self.current:
            return
        bid = dict(zip(msg.parameter_names, msg.parameter_values))
        dist = sum(abs(v - bid.get(k, 0.0)) for k, v in self.current["scene"].items())
        self.current["bids"] = [b for b in self.current["bids"] if b["agent"] != msg.agent_name] + [
            {"agent": msg.agent_name, "values": {k: round(bid.get(k, 0.0), 2) for k in self.current["scene"]},
             "distance": round(dist, 2)}]
        self.current["bids"].sort(key=lambda b: b["distance"])
        self.push_market()

    def push_market(self):
        # MARKET VIEW: send the last 4 entries to chat_demo (/dev page reads them from /status)
        body = json.dumps({"cmd": "market", "value": self.history}).encode()
        try:
            urllib.request.urlopen(urllib.request.Request(CMD_URL, data=body,
                                   headers={"Content-Type": "application/json"}), timeout=1)
        except Exception as e:
            self.get_logger().warn(f"could not send market view to chat_demo: {e}")
    def on_winner(self, msg):
        w = json.loads(msg.data)
        self.get_logger().info(f"winning agent: {w.get('agent_name')} (id {w.get('agent_id')})")
        if not self.sent:
            return                            # old winner kept from before (latched): not for this conversation
        if self.current:                      # MARKET VIEW: mark the winner of this scene
            self.current["winner"] = w.get("agent_name")
            self.push_market()
        body = json.dumps({"cmd": "agent", "value": w.get("agent_name")}).encode()
        req = urllib.request.Request(CMD_URL, data=body, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=1)
        except Exception as e:
            self.get_logger().warn(f"could not tell chat_demo the winner: {e}")

def main():
    rclpy.init()
    rclpy.spin(PartnerSceneBridge())


if __name__ == "__main__":
    main()