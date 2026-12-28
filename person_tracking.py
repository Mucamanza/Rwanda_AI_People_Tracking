"""Command-line people and vehicle tracking and counting.

Examples:
    python person_tracking.py dataset/videos/people.mp4
    python person_tracking.py dataset/videos/traffic.mp4 --classes person car motorcycle
    python person_tracking.py dataset/videos/traffic.mp4 --classes all --vertical
    python person_tracking.py 0                      (laptop webcam)
    python person_tracking.py 0 --duration 60        (webcam, stop after 60 s)
    python person_tracking.py http://192.168.1.5:8080/video   (phone camera)
    python person_tracking.py rtsp://user:pass@192.168.1.20:554/stream1   (CCTV)
"""
import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2

from reports import parse_start_time, period_report, print_report, report_path
from tracker_core import (CLASS_IDS, TRACKERS, is_live, save_csv, source_name,
                          track_video)

OUTPUT_DIR = Path("outputs")


def parse_args():
    p = argparse.ArgumentParser(description="Rwanda AI People & Vehicle Tracking")
    p.add_argument("source", nargs="?", default="dataset/videos/traffic.mp4",
                   help="video path, webcam number (0, 1...) or camera URL (http://, rtsp://)")
    p.add_argument("--classes", nargs="+", default=["person"],
                   choices=list(CLASS_IDS) + ["all"],
                   help="what to count (default: person). 'all' = people and all vehicles")
    p.add_argument("--model", default="yolov8n.pt", help="YOLO model (default: yolov8n.pt)")
    p.add_argument("--conf", type=float, default=0.35, help="detection confidence (default: 0.35)")
    p.add_argument("--line", type=float, default=0.5,
                   help="counting line position, 0.0-1.0 (default: 0.5 = middle)")
    p.add_argument("--vertical", action="store_true",
                   help="use a vertical line (count left/right movement)")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size (default: 640)")
    p.add_argument("--tracker", default="stable", choices=TRACKERS,
                   help="stable (default, fewer ID switches), botsort (shaky camera, "
                        "people hidden for a while; slower) or bytetrack (original settings)")
    p.add_argument("--min-frames", type=int, default=5,
                   help="frames an ID must be seen before it counts as a new object (default: 5)")
    p.add_argument("--duration", type=float, default=None,
                   help="stop after this many seconds (useful for live cameras)")
    p.add_argument("--report-interval", type=int, default=60,
                   help="minutes per period in the time report (default: 60 = hourly)")
    p.add_argument("--start-time", default=None,
                   help='clock time of the first frame of a video file, e.g. "2026-12-28 08:00" '
                        "(live cameras use the current time)")
    p.add_argument("--no-window", action="store_true", help="do not show the preview window")
    return p.parse_args()


def main():
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    classes = list(CLASS_IDS) if "all" in args.classes else args.classes

    name = source_name(source)
    if is_live(source):
        # Live recordings get a timestamp so earlier ones are not overwritten
        name = f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
    output_video = OUTPUT_DIR / f"{name}_tracked.mp4"
    output_csv = OUTPUT_DIR / f"{name}_counts.csv"
    show = not args.no_window
    try:
        start_time = None if is_live(source) else parse_start_time(args.start_time)
    except ValueError as err:
        print("ERROR:", err)
        return

    print("RWANDA AI TRACKING STARTED!")
    print("Counting:", ", ".join(classes), "| Tracker:", args.tracker)
    if is_live(source):
        print("Live camera: press q in the video window (or Ctrl+C here) to stop.")
    start = time.monotonic()

    def on_frame(frame_no, total, frame):
        if args.duration and time.monotonic() - start >= args.duration:
            print(f"Reached --duration {args.duration:g} s.")
            return False
        if frame_no % 50 == 0:
            print(f"Processed {frame_no}/{total if total > 0 else '?'} frames")
        if show:
            display = frame
            if frame.shape[1] > 1280:
                scale = 1280 / frame.shape[1]
                display = cv2.resize(frame, None, fx=scale, fy=scale)
            cv2.imshow("RWANDA AI TRACKING", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Stopped by user (q).")
                return False
        return True

    try:
        summary, df = track_video(
            source, output_video, class_names=classes, model_name=args.model,
            conf=args.conf, line_position=args.line,
            orientation="vertical" if args.vertical else "horizontal",
            imgsz=args.imgsz, tracker=args.tracker, min_frames=args.min_frames,
            start_time=start_time,
            autosave_csv=output_csv if is_live(source) else None,
            on_frame=on_frame)
    except (FileNotFoundError, RuntimeError) as err:
        print("ERROR:", err)
        if isinstance(source, int):
            print("Close other apps that use the camera (Zoom, WhatsApp, Camera), "
                  "or try another number such as 1.")
        elif is_live(source):
            print("Check the URL, and that the camera and this computer are on the same Wi-Fi.")
        return

    if show:
        cv2.destroyAllWindows()

    if summary["frames"] == 0:
        print("No frames could be read. Check the video or camera.")
        return

    saved_csv = save_csv(df, output_csv)
    if saved_csv != output_csv:
        print(f"WARNING: {output_csv} is open (Excel?). Results saved to {saved_csv}")

    print("\nTRACKING COMPLETED!")
    print("Frames processed:", summary["frames"], f"({summary['seconds']} s)")
    print(f"\n{'Class':<12}{'IN':>6}{'OUT':>6}{'Unique':>8}{'Max now':>9}")
    for c, s in summary["classes"].items():
        print(f"{c:<12}{s['in']:>6}{s['out']:>6}{s['unique']:>8}{s['max_in_frame']:>9}")
    report, report_classes = period_report(df, args.report_interval)
    report_csv = report_path(output_csv, args.report_interval)
    report_csv = save_csv(report, report_csv)
    print_report(report, report_classes, args.report_interval)

    print("\nOutput video:", output_video)
    print("Output CSV:", saved_csv)
    print("Time report:", report_csv)


if __name__ == "__main__":
    main()
