from pathlib import Path
import sys

import cv2
import pandas as pd
from ultralytics import YOLO

# ================== SETTINGS ==================
# Video source from the command line:
#   python person_tracking.py dataset/videos/people.mp4
#   python person_tracking.py 0          (webcam)
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "dataset/videos/traffic.mp4"
if SOURCE.isdigit():
    SOURCE = int(SOURCE)

MODEL = "yolov8n.pt"        # downloaded automatically the first time
CONF = 0.35                 # minimum detection confidence
LINE_POSITION = 0.5         # counting line (0.0 = top, 1.0 = bottom)
SHOW_WINDOW = True          # show a preview window while processing

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
name = "camera" if isinstance(SOURCE, int) else Path(SOURCE).stem
OUTPUT_VIDEO = OUTPUT_DIR / f"{name}_tracked.mp4"
OUTPUT_CSV = OUTPUT_DIR / f"{name}_counts.csv"
# ==============================================


def open_source(source):
    """Open a video file or a webcam."""
    if isinstance(source, int):
        # On Windows, DirectShow is often more reliable than MSMF
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {path.resolve()}")
        cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")
    return cap


def main():
    print("RWANDA AI PEOPLE TRACKING STARTED!")
    model = YOLO(MODEL)
    cap = open_source(SOURCE)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(str(OUTPUT_VIDEO),
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    line_y = int(height * LINE_POSITION)
    last_y = {}            # previous centre y of each tracking ID
    counted_in = set()
    counted_out = set()
    unique_ids = set()
    records = []
    frame_no = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            if frame_no == 0:
                print("No frames could be read. Check the video or camera.")
            break
        frame_no += 1

        results = model.track(frame, persist=True, classes=[0],
                              tracker="bytetrack.yaml", conf=CONF,
                              device="cpu", verbose=False)
        boxes = results[0].boxes

        if boxes is not None and boxes.id is not None:
            for (x1, y1, x2, y2), tid in zip(boxes.xyxy.int().tolist(),
                                             boxes.id.int().tolist()):
                unique_ids.add(tid)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # Line-crossing check
                if tid in last_y:
                    prev = last_y[tid]
                    if prev < line_y <= cy and tid not in counted_in:
                        counted_in.add(tid)          # moving down -> IN
                    elif prev > line_y >= cy and tid not in counted_out:
                        counted_out.add(tid)         # moving up -> OUT
                last_y[tid] = cy

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
                cv2.putText(frame, f"ID {tid}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        in_count, out_count = len(counted_in), len(counted_out)
        in_frame = len(boxes) if boxes is not None else 0

        cv2.line(frame, (0, line_y), (width, line_y), (255, 255, 0), 2)
        cv2.putText(frame, f"IN: {in_count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"OUT: {out_count}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, f"In frame: {in_frame}", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        writer.write(frame)
        records.append({"frame": frame_no,
                        "time_sec": round(frame_no / fps, 2),
                        "people_in_frame": in_frame,
                        "in_count": in_count,
                        "out_count": out_count})

        if frame_no % 50 == 0:
            print(f"Processed {frame_no}/{total if total > 0 else '?'} frames")

        if SHOW_WINDOW:
            display = frame
            if width > 1280:
                scale = 1280 / width
                display = cv2.resize(frame, None, fx=scale, fy=scale)
            cv2.imshow("RWANDA AI PEOPLE TRACKING", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Stopped by user (q).")
                break

    cap.release()
    writer.release()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()

    try:
        pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)
    except PermissionError:
        from datetime import datetime
        backup = OUTPUT_CSV.with_name(
            f"{OUTPUT_CSV.stem}_{datetime.now():%H%M%S}.csv")
        pd.DataFrame(records).to_csv(backup, index=False)
        print(f"WARNING: {OUTPUT_CSV} is open (Excel?). Results saved to {backup}")

    print("\nTRACKING COMPLETED!")
    print("Frames processed:", frame_no)
    print("IN:", len(counted_in), "| OUT:", len(counted_out))
    print("Unique tracking IDs:", len(unique_ids))
    print("Output video:", OUTPUT_VIDEO)
    print("Output CSV:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
