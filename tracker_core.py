"""Shared detection, tracking and line-crossing counting logic.

Used by both person_tracking.py (command line) and app.py (Streamlit dashboard).
"""
from pathlib import Path
import time

import cv2
import pandas as pd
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


class LineCounter:
    """Counts tracked objects that cross a horizontal or vertical line.

    Horizontal line: moving down = IN, moving up = OUT.
    Vertical line:   moving right = IN, moving left = OUT.
    Each tracking ID is counted at most once per direction.
    """

    def __init__(self, width, height, class_names, position=0.5,
                 orientation="horizontal"):
        self.horizontal = orientation == "horizontal"
        self.width, self.height = width, height
        self.line = int((height if self.horizontal else width) * position)
        self.last = {}
        self.ins = {c: set() for c in class_names}
        self.outs = {c: set() for c in class_names}
        self.seen = {c: set() for c in class_names}

    def update(self, cls_name, tid, cx, cy):
        coord = cy if self.horizontal else cx
        prev = self.last.get(tid)
        if prev is not None:
            if prev < self.line <= coord:
                self.ins[cls_name].add(tid)
            elif prev > self.line >= coord:
                self.outs[cls_name].add(tid)
        self.last[tid] = coord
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
                on_frame=None):
    """Detect, track and count objects in a video.

    on_frame(frame_no, total_frames, annotated_frame) is called after every
    frame; if it returns False, processing stops early.

    Returns (summary, dataframe).
    """
    class_names = [c for c in class_names if c in CLASS_IDS]
    if not class_names:
        raise ValueError("Choose at least one class to count.")

    model = YOLO(model_name)   # new model per video -> tracking IDs restart
    cap = open_source(source)

    live = is_live(source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:   # cameras often report 0 or nonsense
        fps = 25
    start = time.monotonic()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_video = Path(output_video)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    counter = LineCounter(width, height, class_names, line_position, orientation)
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
                                  tracker="bytetrack.yaml", conf=conf,
                                  imgsz=imgsz, device=device, verbose=False)
            boxes = results[0].boxes
            in_frame = {c: 0 for c in class_names}

            if boxes is not None and len(boxes) > 0:
                cls_list = boxes.cls.int().tolist()
                ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(cls_list)
                for (x1, y1, x2, y2), cls_id, tid in zip(boxes.xyxy.int().tolist(),
                                                         cls_list, ids):
                    name = CLASS_NAMES.get(cls_id)
                    if name not in in_frame:
                        continue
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
            row = {"frame": frame_no, "time_sec": round(seconds, 2)}
            for c in class_names:
                max_in_frame[c] = max(max_in_frame[c], in_frame[c])
                row[f"{c}_in_frame"] = in_frame[c]
                row[f"{c}_in"] = len(counter.ins[c])
                row[f"{c}_out"] = len(counter.outs[c])
            records.append(row)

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
