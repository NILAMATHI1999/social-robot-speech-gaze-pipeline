# mot17_track.py - our tracker (YOLO26n-pose + tracker) on MOT17 train at 30/15/10/5 FPS, results for TrackEval
# Run: ~/step1_vision_venv/bin/python mot17_track.py --trackers bytetrack tracktrack botsort [--steps 1 2 3 6]
import argparse, configparser, math, time
from pathlib import Path

import cv2
from ultralytics import YOLO

MOT = Path.home() / "projects" / "datasets" / "mot17" / "MOT17" / "train"
OUT = Path.home() / "projects" / "datasets" / "mot17" / "eval"
ROOT = Path(__file__).resolve().parent.parent
YOLO_PATH = next(p for p in [ROOT / "yolo26n-pose.pt", Path.home() / "yolo26n-pose.pt"] if p.exists())


def seqs():
    return sorted(p for p in MOT.iterdir() if p.name.endswith("-FRCNN"))      # same images in DPM / SDP


def prepare_gt(step):
    """True labels: keep every step-th frame, renumber 1..N (TrackEval needs consecutive frames)."""
    gt_root = OUT / f"step{step}" / "gt" / "MOT17-train"
    names = []
    for s in seqs():
        info = configparser.ConfigParser()
        info.read(s / "seqinfo.ini")
        n, fr = int(info["Sequence"]["seqLength"]), int(info["Sequence"]["frameRate"])
        dst = gt_root / s.name
        (dst / "gt").mkdir(parents=True, exist_ok=True)
        rows = []
        for line in (s / "gt" / "gt.txt").read_text().splitlines():
            p = line.split(",")
            f = int(p[0])
            if (f - 1) % step == 0:
                p[0] = str((f - 1) // step + 1)
                rows.append(",".join(p))
        (dst / "gt" / "gt.txt").write_text("\n".join(rows) + "\n")
        info["Sequence"]["seqLength"] = str(math.ceil(n / step))
        info["Sequence"]["frameRate"] = f"{fr / step:g}"
        with open(dst / "seqinfo.ini", "w") as fh:
            info.write(fh)
        names.append(s.name)
    seqmap = OUT / f"step{step}" / "gt" / "seqmaps" / "MOT17-train.txt"
    seqmap.parent.mkdir(parents=True, exist_ok=True)
    seqmap.write_text("name\n" + "\n".join(names) + "\n")


def run_tracker(tracker, step, imgsz):
    """Our tracker on every video (fresh tracker per video) -> MOT result files + frames per second."""
    out_dir = OUT / f"step{step}" / "trackers" / "MOT17-train" / f"{tracker}" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml = f"{tracker}.yaml" if not (Path(__file__).parent / f"{tracker}.yaml").exists() \
        else str(Path(__file__).parent / f"{tracker}.yaml")
    frames_done, t0 = 0, time.perf_counter()
    for s in seqs():
        yolo = YOLO(str(YOLO_PATH))                                    # fresh model = fresh tracker per video
        imgs = sorted((s / "img1").glob("*.jpg"))[::step]
        rows = []
        for i, img_path in enumerate(imgs, 1):
            r = yolo.track(cv2.imread(str(img_path)), persist=True, tracker=yaml, classes=[0],
                           imgsz=imgsz, verbose=False)[0]
            if r.boxes.id is not None:
                for (x1, y1, x2, y2), tid, conf in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                                       r.boxes.conf.tolist()):
                    rows.append(f"{i},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{conf:.3f},-1,-1,-1")
        (out_dir / f"{s.name}.txt").write_text("\n".join(rows) + "\n")
        frames_done += len(imgs)
        print(f"  {tracker} step {step} {s.name}: {len(imgs)} frames", flush=True)
    fps = frames_done / (time.perf_counter() - t0)
    print(f"{tracker} step {step}: {frames_done} frames, {fps:.1f} FPS on this computer", flush=True)
    return fps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trackers", nargs="+", default=["bytetrack", "tracktrack", "botsort"])
    ap.add_argument("--steps", nargs="+", type=int, default=[1, 2, 3, 6])     # 30 / 15 / 10 / 5 FPS
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    speed = OUT / "speed.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    if not speed.exists():
        speed.write_text("tracker,step,imgsz,fps\n")
    for step in args.steps:
        prepare_gt(step)
        for trk in args.trackers:
            fps = run_tracker(trk, step, args.imgsz)
            with open(speed, "a") as fh:
                fh.write(f"{trk},{step},{args.imgsz},{fps:.2f}\n")