"""Command-line people and vehicle tracking and counting.

Examples:
    python person_tracking.py dataset/videos/people.mp4
    python person_tracking.py dataset/videos/traffic.mp4 --classes person car motorcycle
    python person_tracking.py dataset/videos/traffic.mp4 --classes all --vertical
    python person_tracking.py 0                      (webcam)
"""
import argparse
from pathlib import Path

import cv2

from tracker_core import CLASS_IDS, save_csv, track_video

OUTPUT_DIR = Path("outputs")


def parse_args():
    p = argparse.ArgumentParser(description="Rwanda AI People & Vehicle Tracking")
    p.add_argument("source", nargs="?", default="dataset/videos/traffic.mp4",
                   help="video path, or a webcam number such as 0")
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
    p.add_argument("--no-window", action="store_true", help="do not show the preview window")
    return p.parse_args()


def main():
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    classes = list(CLASS_IDS) if "all" in args.classes else args.classes

    name = "camera" if isinstance(source, int) else Path(source).stem
    output_video = OUTPUT_DIR / f"{name}_tracked.mp4"
    output_csv = OUTPUT_DIR / f"{name}_counts.csv"
    show = not args.no_window

    print("RWANDA AI TRACKING STARTED!")
    print("Counting:", ", ".join(classes))

    def on_frame(frame_no, total, frame):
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

    summary, df = track_video(
        source, output_video, class_names=classes, model_name=args.model,
        conf=args.conf, line_position=args.line,
        orientation="vertical" if args.vertical else "horizontal",
        imgsz=args.imgsz, on_frame=on_frame)

    if show:
        cv2.destroyAllWindows()

    if summary["frames"] == 0:
        print("No frames could be read. Check the video or camera.")
        return

    saved_csv = save_csv(df, output_csv)
    if saved_csv != output_csv:
        print(f"WARNING: {output_csv} is open (Excel?). Results saved to {saved_csv}")

    print("\nTRACKING COMPLETED!")
    print("Frames processed:", summary["frames"])
    print(f"\n{'Class':<12}{'IN':>6}{'OUT':>6}{'Unique':>8}{'Max now':>9}")
    for c, s in summary["classes"].items():
        print(f"{c:<12}{s['in']:>6}{s['out']:>6}{s['unique']:>8}{s['max_in_frame']:>9}")
    print("\nOutput video:", output_video)
    print("Output CSV:", saved_csv)


if __name__ == "__main__":
    main()
