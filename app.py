from pathlib import Path
import subprocess

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# ================== INZIRA (PATHS) ==================
VIDEO_DIR = Path("dataset/videos")
OUTPUT_DIR = Path("outputs")
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]

st.set_page_config(page_title="Rwanda AI People Tracking",
                   page_icon="🚶", layout="wide")


# ================== IMIKORERE (FUNCTIONS) ==================
def to_browser_mp4(src: Path):
    """Hindura video ibe H.264 kugira ngo browser ibashe kuyerekana."""
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    dst = src.with_name(f"{src.stem}_web.mp4")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(dst)]
    result = subprocess.run(cmd, capture_output=True)
    return dst if result.returncode == 0 and dst.exists() else None


def process_video(video_path: Path, model_name: str, conf: float,
                  line_position: float, imgsz: int, preview_every: int):
    """Kurikirana abantu muri video, ubare IN/OUT, ubike video na CSV."""
    model = YOLO(model_name)   # model nshya kuri buri video -> ID zitangira bushya

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        st.error(f"Ntibishobotse gufungura video: {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_video = OUTPUT_DIR / f"{video_path.stem}_tracked.mp4"
    out_csv = OUTPUT_DIR / f"{video_path.stem}_counts.csv"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    line_y = int(height * line_position)
    last_y, counted_in, counted_out, unique_ids = {}, set(), set(), set()
    records = []
    frame_no = 0

    progress = st.progress(0.0, text="Gutangira...")
    preview = st.empty()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1

        results = model.track(frame, persist=True, classes=[0],
                              tracker="bytetrack.yaml", conf=conf,
                              imgsz=imgsz, device="cpu", verbose=False)
        boxes = results[0].boxes

        if boxes is not None and boxes.id is not None:
            for (x1, y1, x2, y2), tid in zip(boxes.xyxy.int().tolist(),
                                             boxes.id.int().tolist()):
                unique_ids.add(tid)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if tid in last_y:
                    prev = last_y[tid]
                    if prev < line_y <= cy:
                        counted_in.add(tid)       # amanutse -> IN
                    elif prev > line_y >= cy:
                        counted_out.add(tid)      # azamutse -> OUT
                last_y[tid] = cy

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
                cv2.putText(frame, f"ID {tid}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        in_frame = len(boxes) if boxes is not None else 0
        cv2.line(frame, (0, line_y), (width, line_y), (255, 255, 0), 2)
        cv2.putText(frame, f"IN: {len(counted_in)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"OUT: {len(counted_out)}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, f"In frame: {in_frame}", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        writer.write(frame)

        records.append({"frame": frame_no,
                        "time_sec": round(frame_no / fps, 2),
                        "people_in_frame": in_frame,
                        "in_count": len(counted_in),
                        "out_count": len(counted_out)})

        if frame_no % preview_every == 0:
            preview.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                          caption=f"Frame {frame_no}", width="stretch")
        if total > 0:
            progress.progress(min(frame_no / total, 1.0),
                              text=f"Frame {frame_no}/{total}")

    cap.release()
    writer.release()
    progress.progress(1.0, text="Byarangiye!")
    preview.empty()

    df = pd.DataFrame(records)
    try:
        df.to_csv(out_csv, index=False)
    except PermissionError:
        st.warning(f"{out_csv} ifunguye muri Excel, ntiyasimbujwe.")

    with st.spinner("Gutegura video kugira ngo yerekanwe muri browser..."):
        web_video = to_browser_mp4(out_video)

    return {"video": out_video, "web_video": web_video, "csv": out_csv,
            "df": df, "in": len(counted_in), "out": len(counted_out),
            "unique": len(unique_ids), "frames": frame_no}


# ================== URUPAPURO (PAGE) ==================
st.title("🚶 Rwanda AI People Tracking")
st.caption("Kubona, gukurikirana no kubara abantu muri video hakoreshejwe YOLO")

# ----- Sidebar: video n'igenamiterere -----
with st.sidebar:
    st.header("1. Hitamo video")
    mode = st.radio("Inkomoko", ["Video iri muri dataset/videos", "Shyiramo video nshya"])

    video_path = None
    if mode == "Shyiramo video nshya":
        uploaded = st.file_uploader("Hitamo video", type=VIDEO_TYPES)
        if uploaded is not None:
            video_path = VIDEO_DIR / uploaded.name
            video_path.write_bytes(uploaded.getbuffer())
            st.success(f"Yabitswe: {video_path}")
    else:
        videos = sorted(p for p in VIDEO_DIR.iterdir()
                        if p.suffix.lower().lstrip(".") in VIDEO_TYPES)
        if videos:
            chosen = st.selectbox("Video", [v.name for v in videos])
            video_path = VIDEO_DIR / chosen
        else:
            st.warning("Nta video iri muri dataset/videos.")

    st.header("2. Igenamiterere")
    model_name = st.selectbox("Model", ["yolov8n.pt", "yolo11n.pt", "yolov8s.pt"],
                              help="'n' irihuta; 's' ibona neza ariko iratinda.")
    conf = st.slider("Confidence", 0.10, 0.90, 0.35, 0.05,
                     help="Hejuru = amakosa make, ariko abantu bamwe bashobora kubura.")
    line_position = st.slider("Aho umurongo wa IN/OUT uri", 0.1, 0.9, 0.5, 0.05,
                              help="0.1 = hejuru, 0.9 = hasi")
    imgsz = st.select_slider("Ingano y'ishusho (imgsz)", [320, 480, 640], value=640,
                             help="Nto = byihuta; nini = bibona neza.")
    preview_every = st.slider("Erekana frame imwe kuri buri", 1, 30, 5)

    run = st.button("▶️ Tangira Tracking", type="primary",
                    width="stretch", disabled=video_path is None)

# ----- Kwerekana video yatoranyijwe -----
if video_path is not None and "result" not in st.session_state:
    st.subheader(f"Video yatoranyijwe: {video_path.name}")
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        st.video(str(video_path))

# ----- Gukora tracking -----
if run and video_path is not None:
    st.session_state.pop("result", None)
    st.subheader(f"Birakorwa: {video_path.name}")
    result = process_video(video_path, model_name, conf,
                           line_position, imgsz, preview_every)
    if result:
        st.session_state["result"] = result

# ----- Ibisubizo -----
result = st.session_state.get("result")
if result:
    st.divider()
    st.subheader("📊 Ibisubizo")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("IN", result["in"])
    c2.metric("OUT", result["out"])
    c3.metric("Abantu batandukanye (IDs)", result["unique"])
    c4.metric("Benshi icyarimwe", int(result["df"]["people_in_frame"].max()))
    c5.metric("Frames", result["frames"])

    left, right = st.columns(2)
    with left:
        st.markdown("**Abantu bari mu ishusho uko ibihe bigenda**")
        st.line_chart(result["df"], x="time_sec", y="people_in_frame")
    with right:
        st.markdown("**IN / OUT uko ibihe bigenda**")
        st.line_chart(result["df"], x="time_sec", y=["in_count", "out_count"],
                      color=["#2ecc71", "#e74c3c"])

    st.markdown("**🎥 Video yakozwe**")
    if result["web_video"]:
        st.video(str(result["web_video"]))
    else:
        st.info("Browser ntishobora kwerekana iyi video. Shyiramo `imageio-ffmpeg` "
                "kugira ngo igaragare hano, cyangwa uyikuremo uyirebe muri VLC.")

    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Kuramo video", result["video"].read_bytes(),
                       file_name=result["video"].name, mime="video/mp4",
                       width="stretch")
    d2.download_button("⬇️ Kuramo CSV", result["df"].to_csv(index=False),
                       file_name=result["csv"].name, mime="text/csv",
                       width="stretch")

    with st.expander("Reba imbonerahamwe (table) yose"):
        st.dataframe(result["df"], width="stretch")

# ----- Ibisubizo bya kera -----
old_csvs = sorted(OUTPUT_DIR.glob("*_counts.csv"))
if old_csvs:
    with st.expander("📁 Ibisubizo byabanje (outputs/)"):
        pick = st.selectbox("Hitamo CSV", [p.name for p in old_csvs])
        old = pd.read_csv(OUTPUT_DIR / pick)
        if not old.empty:
            st.line_chart(old, x="time_sec", y="people_in_frame")
            st.write(f"IN: **{int(old['in_count'].iloc[-1])}** | "
                     f"OUT: **{int(old['out_count'].iloc[-1])}**")
