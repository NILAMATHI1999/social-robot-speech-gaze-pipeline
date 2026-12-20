# Partner Selection for a Social Robot in Multi-Person Conversations

Master's thesis prototype (FAU Erlangen-Nürnberg, FAPS). A social robot often stands in front of several people.
This pipeline decides **who the robot is talking to** and passes **only that person's speech** to speech recognition,
so other voices in the room are ignored. It also recognises people it has met before (only with their consent) and
checks that a real person, not a photo, is in front of it. It runs live on a laptop CPU and on an NVIDIA Jetson Orin NX.

## How it works

```
camera ──> person detection + tracking (YOLO26n-pose + TrackTrack) ──> one ID per person
       ──> face per ID ──> gaze per ID (RetinaFace + L2CS-Net): is this person looking at the robot?
       ──> lip crops per ID ──> active speaker detection (Light-ASD): are this person's lips speaking this audio?
       ──> Person ID per ID (YuNet + SFace face numbers): saved person (K) or visitor (P)?
       ──> liveness: face on a real head (pose keypoints) + blink (MediaPipe Face Mesh)

microphone array (ReSpeaker, 4 mics) ──> Silero VAD (+ Smart Turn: finished or thinking pause?)
       ──> sentence ──> lip check for each candidate ──> exactly one speaker = partner, two = unsure = no partner
       ──> faster-whisper (speech-to-text, with a short command prompt) ──> commands (yes / no / forget me / stop)
       ──> LLM (answer, or ignore if not meant for the robot) ──> Piper (voice)
```

Conversation flow: **IDLE** (waits for 3 looks in a row with a face on a head) → **GREET** (saved person by name,
visitor with a random hello) → **CONFIRM** (whose lips move?) → **LOCKED** (only the partner's speech is processed; a
visitor is asked once for consent) → **UNLOCK** (partner says bye, leaves for 5 s, or looks away and stays silent).
"Forget me" works at any time. The memory of a saved person opens only after the liveness check (a blink, or two
sentences with moving lips), so a photo can get a hello but never the memory.

Two web screens (Pepper tablet size 1280×800): a **visitor screen** (`/`: state bar, avatar letter, subtitles, Yes /
No and name buttons, Forget me) and a **developer screen** (`/dev`: camera, lip score, times, and a decision flow
where every block turns green or red, so you can see where the robot decided).

## Main results (laptop CPU, live and recorded tests)

| Block | Result |
|---|---|
| Lip check (active speaker detection) | partner talking 88–100 % "speaking"; a loud second voice while the partner's mouth is closed 0 % |
| Gaze | 9 / 9 test steps (looking, looking away, face covered, leaving, returning) |
| Tracker comparison | own two-person videos: TrackTrack fewest ID errors at 30 / 20 / 15 / 10 / 5 FPS; MOT17 (TrackEval): TrackTrack 3–4× fewer ID switches than ByteTrack and BoT-SORT, stable down to 10 FPS |
| Person ID | 1,000 strangers from LFW: 0 wrongly accepted (threshold 0.363); live sitting test 36 / 36; recognised on return with scores 0.75–0.95 |
| Full single-person run | look → greeting → consent → name → saved → leave → greeted by name on return → "forget me" deletes face numbers and memory |
| Speech-to-text | 1.6 s from end of speech to text (incl. 0.8 s end pause); hallucinations on noise removed by confidence filters; names fixed with hotwords |
| Short commands | own 20 clips: command prompt 19 / 20 right vs 17 / 20 with hotwords only ("forget me" fixed); on the 110-clip room test set no worse on clean speech, better in noise, no text on silence |
| Vision-language model | SmolVLM2-500M yes/no questions (phone at ear, waving, pointing, holding), checked on new recordings |

Speech recognition models (Whisper sizes, distil-Whisper, Parakeet, Granite, Qwen) were also benchmarked for word error
rate and latency on CPU and on the Jetson GPU (`stt_benchmark/`).

## Folders

| Folder | Contents |
|---|---|
| `mvp/` | the live demo: `chat_demo.py` (full robot), `echo_demo.py` (speech in, same speech out), `gaze_trigger.py` (one-person gaze + lips), `smart_turn.py` (end-of-turn model), `piper_worker.py` (voice) |
| `mvp/config/` | `robot_en.json` (all robot texts and numbers, with their sources) and `system_prompt_en.txt` (LLM role and rules) |
| `mvp/web/` | `index.html` (visitor screen) and `dev.html` (developer screen with the decision flow) |
| `vision/` | `people_gaze.py` (tracker ID + gaze + lips + Person ID + liveness per person, partner lock), `person_id.py` (face numbers, saved vs visitor), `people_store.py` (saved people with consent and expiry), `memory_store.py` (short memory notes per saved person), `avatar.py`, `tracker_switch.py` (compare 6 trackers), `mot17_track.py` (MOT17 benchmark) |
| `vlm/` | small vision-language model tests |
| `stt_benchmark/` | speech-to-text benchmark scripts and results |
| `speech_to_speech/` | earlier prototypes (gaze, voice direction vs. face direction) |
| `venv_requirements/` | exact package versions of every environment |

How to run each block: see [`DEMO_COMMANDS.txt`](DEMO_COMMANDS.txt). Environments: see [`VENVS.md`](VENVS.md).

## Models to download

Model files are not in the repository (size). Put them at these paths:

| Model | Used for | Get it from | Put it at |
|---|---|---|---|
| YOLO26n-pose | people + body keypoints | Ultralytics (`yolo26n-pose.pt`) | repository root or `~/yolo26n-pose.pt` |
| L2CS-Net (Gaze360 weights) | gaze | [L2CS-Net](https://github.com/Ahmednull/L2CS-Net) | `gaze/L2CS-Net/models/L2CSNet_gaze360.pkl` |
| Light-ASD (TalkSet weights) | lip check | [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) | `third_party/Light-ASD/` (weights in `weight/finetuning_TalkSet.model`) or `~/projects/third_party/Light-ASD/` |
| YuNet face detector + SFace | Person ID | [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (`face_detection_yunet`, `face_recognition_sface`) | `vision/models/face_detection_yunet_2026may.onnx`, `vision/models/face_recognition_sface_2021dec.onnx` |
| Smart Turn v3.2 | end of turn | Hugging Face `pipecat-ai/smart-turn-v3` | `mvp/models/smart-turn-v3.2-cpu.onnx` |
| faster-whisper, Silero VAD, SmolVLM2 | speech-to-text, voice detection, VLM | downloaded automatically on first use | — |
| Piper voice | robot voice | included in `mvp/piper_voices/` | — |

## Models and tools

YOLO26n-pose (Ultralytics), TrackTrack / ByteTrack / BoT-SORT, RetinaFace, L2CS-Net, Light-ASD, YuNet + SFace
(OpenCV), MediaPipe Face Mesh, Silero VAD, Smart Turn v3.2, faster-whisper, SmolVLM2, Piper TTS, OpenAI API
(gpt-4o-mini), ONNX Runtime, OpenVINO, PyTorch, OpenCV, TrackEval, NVIDIA Jetson Orin NX.

## Not in this repository

Model weights, virtual environments, API keys and all recordings (videos, voices and conversation logs of test
participants) are intentionally excluded for privacy. API keys are read from environment variables.
Saved people (`vision/people.json`: face numbers, names, consent dates) and memory notes (`memory/`) stay only on the
machine that runs the robot: face numbers are biometric personal data, so they are never uploaded. Saved records
expire after 30 days unless renewed, and "forget me" deletes them at once.
