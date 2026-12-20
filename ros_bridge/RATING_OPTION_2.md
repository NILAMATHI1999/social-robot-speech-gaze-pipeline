# Rating option 2: one tap (1-5), kept for later

Status (4 Dec 2026): **not in use**. For now the robot uses the professor's own rating page (2 questions:
age group + user level, port 5000), opened by the "Rate this conversation" button after "bye" (step D-light).
Use this option only if the professor prefers one simple question for visitors (MEETING_PLAN question 13).

## Idea
The visitor answers one question after "bye": **"How was talking to me?" 1-5**. The robot already knows this
person's scene values (age, familiarity, mood), so the tap only decides the direction of learning:

| Tap | Targets sent to the feedback server | Effect on the winning agent |
|---|---|---|
| 4-5 | this person's own values (e.g. age 3, level 1, mood 3) | moves 10 % towards people like this one |
| 3 | 0, 0, 0 (his server reads 0 as "skip") | no change, the round ends |
| 1-2 | the opposite values, 6 - value (e.g. 3, 5, 3) | moves away; another agent gets the next chance |

The bidding (Manhattan distance) and the learning rule (value + rate x (target - value)) stay unchanged;
only the input of the feedback server is translated. Same message format as his rating page.

## Visitor screen (mvp/web/index.html)
CSS:
```css
  #rate  { display: none; margin: 0 32px 20px; padding: 22px 30px; border-radius: 28px; background: #fff4e0; }
  #rateq { font-size: 28px; font-weight: 600; margin-bottom: 14px; }
  .rbtn  { font-size: 34px; font-weight: 700; width: 96px; padding: 16px 0; border: 0; border-radius: 22px; color: #fff;
           margin-right: 14px; cursor: pointer; background: #4a6cf7; }
  #rateinfo { font-size: 19px; color: #4b5568; margin-top: 12px; }
```
HTML (above `<div id="foot">`):
```html
<div id="rate">
  <div id="rateq">How was talking to me?</div>
  <div>
    <button class="rbtn" onclick="send('rating', 1)">1</button>
    <button class="rbtn" onclick="send('rating', 2)">2</button>
    <button class="rbtn" onclick="send('rating', 3)">3</button>
    <button class="rbtn" onclick="send('rating', 4)">4</button>
    <button class="rbtn" onclick="send('rating', 5)">5</button>
  </div>
  <div id="rateinfo">1 = not good &middot; 5 = very good</div>
</div>
```
In `update()`: `el("rate").style.display = s.rating_open ? "block" : "none";`

## chat_demo.py
- at "bye": `status.update(rating="asked", rating_t=time.time())`
- in do_GET: `status["rating_open"] = status.get("rating") == "asked" and time.time() - status.get("rating_t", 0) < 20`
- in do_POST:
```python
        elif cmd == "rating" and status.get("rating") == "asked" and time.time() - status.get("rating_t", 0) < 20:
            status["rating"] = max(1, min(5, int(value)))          # the visitor's 1-5 tap
            print(f"     rating from the visitor: {status['rating']}", flush=True)
```
- at the greeting: `rating=None` in the `status.update(...)` line

## Bridge (ros_bridge/partner_scene_bridge.py)
- `from std_msgs.msg import String, Empty`
- in `__init__`:
```python
        self.fb_pub = self.create_publisher(String, "/user_feedback", 10)          # his rating page sends here too
        self.done_pub = self.create_publisher(Empty, "/feedback_complete", 10)
        self.last = None                      # this conversation: scene values + winning agent
        self.rated = False                    # rating already sent for this conversation
```
- in `check_status`, ABOVE the WAITING check:
```python
        r = s.get("rating")                  # 1-5 tap after "bye"
        if isinstance(r, int) and self.last and self.last.get("agent") and not self.rated:
            self.send_feedback(r)
            self.rated = True
```
- in `send_scene`, below `self.pub.publish(msg)`:
```python
        self.last = {"values": list(msg.parameter_values), "agent": None, "agent_id": None}
        self.rated = False
```
- in `on_winner`, above the `body = ...` line:
```python
        if self.last:
            self.last.update(agent=w.get("agent_name"), agent_id=w.get("agent_id"))
```
- new method:
```python
    def send_feedback(self, rating):
        names = ["age", "professional_level", "emotional_state"]
        vals = self.last["values"]
        if rating >= 4:
            targets = vals                    # liked it: agent moves towards people like this one
        elif rating <= 2:
            targets = [6.0 - v for v in vals] # did not like it: agent moves away (opposite values)
        else:
            targets = [0.0, 0.0, 0.0]         # 3: his server treats 0 as "skip" -> no change, round ends
        out = {"scene": [{"param": n, "value": v} for n, v in zip(names, vals)],
               "feedback": [{"param": n, "target": t} for n, t in zip(names, targets)],
               "agent_name": self.last["agent"], "agent_id": self.last["agent_id"]}
        self.fb_pub.publish(String(data=json.dumps(out)))
        self.done_pub.publish(Empty())
        self.get_logger().info(f"rating {rating} -> {self.last['agent']}: targets {targets}")
```
Tested 4 Dec 2026: compiles and imports with ROS 2 Jazzy + the marketplace workspace; not run live yet.
