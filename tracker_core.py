"""Shared detection, tracking and line-crossing counting logic.

Used by both person_tracking.py (command line) and app.py (Streamlit dashboard).
"""
from datetime import datetime, timedelta
from pathlib import Path
import importlib.util
import tempfile
import time

import cv2
import pandas as pd
import yaml
from ultralytics import YOLO

# COCO class IDs that YOLO models detect out of the box
CLASS_IDS = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
CLASS_NAMES = {v: k for k, v in CLASS_IDS.items()}

# Kinyarwanda labels for the dashboard
LABELS_RW = {"person": "Abantu", "bicycle": "Amagare", "car": "Imodoka",
             "motorcycle": "Moto", "bus": "Bisi", "truck": "Amakamyo"}

# Box colours (BGR)
COLORS = {"person": (0, 200, 255), "bicycle": (255, 200, 0), "car": (0, 255, 0),
          "motorcycle": (255, 0, 255), "bus": (0, 128, 255), "truck": (255, 80, 80)}

VEHICLES = ["bicycle", "car", "motorcycle", "bus", "truck"]

# ---------------------------------------------------------------------------
# Tracker profiles (fewer ID switches)
# ---------------------------------------------------------------------------
# "stable"    ByteTrack tuned to keep IDs: remembers lost objects for longer,
#             matches more leniently, and keeps tracks alive with
#             low-confidence detections. Recommended default.
# "botsort"   BoT-SORT with camera-motion compensation and appearance (ReID)
#             matching: best when the camera shakes or people are hidden for
#             a while. Slower.
# "bytetrack" Ultralytics' default ByteTrack settings (the earlier behaviour).
TRACKERS = ["stable", "botsort", "bytetrack"]
TRACKER_LABELS_RW = {
    "stable": "Stable (ByteTrack inoze) - byasabwe",
    "botsort": "BoT-SORT + ReID (camera inyeganyega, iratinda)",
    "bytetrack": "ByteTrack isanzwe (nk'iya mbere)",
}
LOW_DETECTION_CONF = 0.1   # weak detections only extend existing tracks


def tracker_config(profile, conf):
    """Return (tracker_yaml, detection_conf) for a tracker profile.

    The installed Ultralytics defaults are read and only the tuned values are
    changed, so the file always matches the installed Ultralytics version.
    `conf` stays the confidence needed to start a new track; detections down
    to LOW_DETECTION_CONF are passed to the tracker so that a person whose
    score drops for a few frames keeps the same ID.
    """
    if profile not in TRACKERS:
        raise ValueError(f"Unknown tracker '{profile}'. Choose one of {TRACKERS}.")
    if profile == "bytetrack":
        return "bytetrack.yaml", conf

    base = "botsort" if profile == "botsort" else "bytetrack"
    package_dir = Path(importlib.util.find_spec("ultralytics").submodule_search_locations[0])
    cfg = yaml.safe_load((package_dir / "cfg" / "trackers" / f"{base}.yaml").read_text())

    cfg.update({
        "track_high_thresh": conf,                       # confident matches first
        "track_low_thresh": LOW_DETECTION_CONF,          # then rescue weak detections
        "new_track_thresh": round(min(conf + 0.1, 0.9), 2),  # start new IDs more carefully
        "track_buffer": 90,                              # remember lost tracks ~3 s at 30 fps
        "match_thresh": 0.9,                             # more lenient association
    })
    if base == "botsort":
        cfg["gmc_method"] = "sparseOptFlow"              # compensate camera movement
        if "with_reid" in cfg:
            cfg["with_reid"] = True                      # appearance matching
        if "model" in cfg:
            cfg["model"] = "auto"                        # reuse YOLO features (no extra download)

    out = Path(tempfile.gettempdir()) / "rwanda_ai_trackers" / f"{profile}_{conf:.2f}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(out), min(conf, LOW_DETECTION_CONF)


class LineCounter:
    """Counts tracked objects that cross a horizontal or vertical line.

    Horizontal line: moving down = IN, moving up = OUT.
    Vertical line:   moving right = IN, moving left = OUT.
    Each tracking ID is counted at most once per direction.
    An ID only counts as a new object ("seen") after min_frames frames, so
    short-lived IDs from flickering detections do not inflate the total.
    """

    def __init__(self, width, height, class_names, position=0.5,
                 orientation="horizontal", min_frames=5):
        self.horizontal = orientation == "horizontal"
        self.width, self.height = width, height
        self.line = int((height if self.horizontal else width) * position)
        self.last = {}
        self.ins = {c: set() for c in class_names}
        self.outs = {c: set() for c in class_names}
        self.seen = {c: set() for c in class_names}
        self.min_frames = max(1, min_frames)
        self.hits = {}

    def update(self, cls_name, tid, cx, cy):
        coord = cy if self.horizontal else cx
        prev = self.last.get(tid)
        if prev is not None:
            if prev < self.line <= coord:
                self.ins[cls_name].add(tid)
            elif prev > self.line >= coord:
                self.outs[cls_name].add(tid)
        self.last[tid] = coord
        self.hits[tid] = self.hits.get(tid, 0) + 1
        if self.hits[tid] >= self.min_frames:
            self.seen[cls_name].add(tid)

    def draw_line(self, frame):
        if self.horizontal:
            cv2.line(frame, (0, self.line), (self.width, self.line), (255, 255, 0), 2)
        else:
            cv2.line(frame, (self.line, 0), (self.line, self.height), (255, 255, 0), 2)


STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")


def is_stream(source):
    """True for a network camera URL (phone, IP camera, CCTV)."""
    return isinstance(source, str) and source.lower().startswith(STREAM_PREFIXES)


def is_live(source):
    """True for a webcam or a network camera, False for a video file."""
    return isinstance(source, int) or is_stream(source)


def source_name(source):
    """Short name used for output files."""
    if isinstance(source, int):
        return f"camera{source}"
    if is_stream(source):
        return "stream"
    return Path(source).stem


def open_source(source):
    """Open a video file (path), a webcam (integer index) or a camera URL."""
    if isinstance(source, int):
        # On Windows, DirectShow is often more reliable than MSMF
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    elif is_stream(source):
        cap = cv2.VideoCapture(source)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {path.resolve()}")
        cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")
    return cap


def draw_panel(frame, class_names, counter, in_frame):
    """Draw a semi-transparent panel with the counts for each class."""
    line_h = 26
    h = 12 + line_h * len(class_names)
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (430, 8 + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    for i, c in enumerate(class_names):
        text = (f"{c}: IN {len(counter.ins[c])}  OUT {len(counter.outs[c])}"
                f"  now {in_frame[c]}  total {len(counter.seen[c])}")
        cv2.putText(frame, text, (16, 8 + line_h * (i + 1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[c], 2)


def track_video(source, output_video, class_names=("person",),
                model_name="yolov8n.pt", conf=0.35, line_position=0.5,
                orientation="horizontal", imgsz=640, device="cpu",
                tracker="stable", min_frames=5, start_time=None,
                autosave_csv=None, autosave_seconds=60, on_frame=None):
    """Detect, track and count objects in a video.

    on_frame(frame_no, total_frames, annotated_frame) is called after every
    frame; if it returns False, processing stops early.

    tracker: one of TRACKERS ("stable", "botsort", "bytetrack").
    min_frames: frames an ID must be seen before it counts in "unique".
    start_time: clock time of the first frame, used for the "timestamp"
        column and time-based reports. Default: now for live cameras,
        midnight today for video files (so times are relative to the video).
    autosave_csv: if given, the results so far are written to this CSV every
        autosave_seconds (protects long live recordings).

    Returns (summary, dataframe).
    """
    class_names = [c for c in class_names if c in CLASS_IDS]
    if not class_names:
        raise ValueError("Choose at least one class to count.")
    tracker_yaml, detection_conf = tracker_config(tracker, conf)

    model = YOLO(model_name)   # new model per video -> tracking IDs restart
    cap = open_source(source)

    live = is_live(source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:   # cameras often report 0 or nonsense
        fps = 25
    start = time.monotonic()
    if start_time is None:
        start_time = (datetime.now().replace(microsecond=0) if live else
                      datetime.now().replace(hour=0, minute=0, second=0, microsecond=0))
    last_save = start
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_video = Path(output_video)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    counter = LineCounter(width, height, class_names, line_position, orientation,
                          min_frames)
    max_in_frame = {c: 0 for c in class_names}
    records = []
    frame_no = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1

            results = model.track(frame, persist=True,
                                  classes=[CLASS_IDS[c] for c in class_names],
                                  tracker=tracker_yaml, conf=detection_conf,
                                  imgsz=imgsz, device=device, verbose=False)
            boxes = results[0].boxes
            in_frame = {c: 0 for c in class_names}

            if boxes is not None and len(boxes) > 0:
                cls_list = boxes.cls.int().tolist()
                ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(cls_list)
                scores = boxes.conf.tolist()
                for (x1, y1, x2, y2), cls_id, tid, score in zip(
                        boxes.xyxy.int().tolist(), cls_list, ids, scores):
                    name = CLASS_NAMES.get(cls_id)
                    if name not in in_frame:
                        continue
                    if tid is None and score < conf:
                        continue   # weak detection that no track claimed
                    in_frame[name] += 1
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    if tid is not None:
                        counter.update(name, tid, cx, cy)

                    color = COLORS[name]
                    label = f"{name} {tid}" if tid is not None else name
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(y1 - 8, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

            counter.draw_line(frame)
            draw_panel(frame, class_names, counter, in_frame)
            writer.write(frame)

            # Live cameras: real elapsed time. Video files: time in the video.
            seconds = time.monotonic() - start if live else frame_no / fps
            stamp = start_time + timedelta(seconds=seconds)
            row = {"frame": frame_no, "time_sec": round(seconds, 2),
                   "timestamp": stamp.isoformat(sep=" ", timespec="seconds")}
            for c in class_names:
                max_in_frame[c] = max(max_in_frame[c], in_frame[c])
                row[f"{c}_in_frame"] = in_frame[c]
                row[f"{c}_in"] = len(counter.ins[c])
                row[f"{c}_out"] = len(counter.outs[c])
            records.append(row)

            if autosave_csv and time.monotonic() - last_save >= autosave_seconds:
                try:
                    pd.DataFrame(records).to_csv(autosave_csv, index=False)
                except PermissionError:
                    pass   # file open in Excel; try again next time
                last_save = time.monotonic()

            if on_frame is not None and on_frame(frame_no, total, frame) is False:
                break
    except KeyboardInterrupt:
        pass   # Ctrl+C stops a live camera but keeps the results so far
    finally:
        cap.release()
        writer.release()

    elapsed = time.monotonic() - start
    summary = {
        "frames": frame_no,
        "fps": fps,
        "live": live,
        "seconds": round(elapsed if live else frame_no / fps, 1),
        "tracker": tracker,
        "start_time": start_time,
        "classes": {c: {"in": len(counter.ins[c]), "out": len(counter.outs[c]),
                        "unique": len(counter.seen[c]),
                        "max_in_frame": max_in_frame[c]}
                    for c in class_names},
    }
    return summary, pd.DataFrame(records)


def save_csv(df, csv_path):
    """Save results; if the file is open in Excel, save to a timestamped copy."""
    csv_path = Path(csv_path)
    try:
        df.to_csv(csv_path, index=False)
        return csv_path
    except PermissionError:
        from datetime import datetime
        backup = csv_path.with_name(f"{csv_path.stem}_{datetime.now():%H%M%S}.csv")
        df.to_csv(backup, index=False)
        return backup


def normalise_legacy_csv(df):
    """Convert CSVs from the earlier person-only version to the new column names."""
    if "people_in_frame" in df.columns:
        df = df.rename(columns={"people_in_frame": "person_in_frame",
                                "in_count": "person_in", "out_count": "person_out"})
    return df


def classes_in_csv(df):
    return [c for c in CLASS_IDS if f"{c}_in_frame" in df.columns]
