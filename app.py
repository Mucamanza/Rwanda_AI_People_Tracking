from pathlib import Path
import subprocess
import urllib.request

import cv2
import pandas as pd
import streamlit as st

from tracker_core import (CLASS_IDS, LABELS_RW, classes_in_csv,
                          normalise_legacy_csv, save_csv, track_video)

# ================== INZIRA (PATHS) ==================
VIDEO_DIR = Path("dataset/videos")
OUTPUT_DIR = Path("outputs")
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]

# Free sample videos (Intel IoT DevKit) for when dataset/videos is empty,
# e.g. on Streamlit Community Cloud
SAMPLE_VIDEOS = {
    "people.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4",
    "traffic.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4",
}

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


def download_samples():
    """Kuramo video z'icyitegererezo muri dataset/videos."""
    for name, url in SAMPLE_VIDEOS.items():
        target = VIDEO_DIR / name
        if not target.exists():
            tmp = target.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=60) as response:
                tmp.write_bytes(response.read())
            tmp.rename(target)


def rw(name):
    return LABELS_RW.get(name, name)


def chart_frame(df, classes, suffixes):
    """Tegura imbonerahamwe y'igishushanyo ifite amazina y'Ikinyarwanda."""
    cols = {}
    for c in classes:
        for suffix, label in suffixes:
            col = f"{c}_{suffix}"
            if col in df.columns:
                cols[col] = f"{rw(c)}{label}"
    return df.set_index("time_sec")[list(cols)].rename(columns=cols)


def run_tracking(video_path, classes, model_name, conf, line_position,
                 orientation, imgsz, preview_every):
    out_video = OUTPUT_DIR / f"{video_path.stem}_tracked.mp4"
    out_csv = OUTPUT_DIR / f"{video_path.stem}_counts.csv"

    progress = st.progress(0.0, text="Gutangira...")
    preview = st.empty()

    def on_frame(frame_no, total, frame):
        if frame_no % preview_every == 0:
            preview.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                          caption=f"Frame {frame_no}", width="stretch")
        if total > 0:
            progress.progress(min(frame_no / total, 1.0),
                              text=f"Frame {frame_no}/{total}")
        return True

    try:
        summary, df = track_video(video_path, out_video, class_names=classes,
                                  model_name=model_name, conf=conf,
                                  line_position=line_position,
                                  orientation=orientation, imgsz=imgsz,
                                  on_frame=on_frame)
    except (FileNotFoundError, RuntimeError, ValueError) as err:
        st.error(str(err))
        return None

    progress.progress(1.0, text="Byarangiye!")
    preview.empty()
    if summary["frames"] == 0:
        st.error("Nta frame n'imwe yasomwe muri iyi video.")
        return None

    saved_csv = save_csv(df, out_csv)
    if saved_csv != out_csv:
        st.warning(f"{out_csv} ifunguye muri Excel. Ibisubizo byabitswe muri {saved_csv}.")

    with st.spinner("Gutegura video kugira ngo yerekanwe muri browser..."):
        web_video = to_browser_mp4(out_video)

    return {"summary": summary, "df": df, "classes": classes,
            "video": out_video, "web_video": web_video, "csv": saved_csv}


# ================== URUPAPURO (PAGE) ==================
st.title("🚶 Rwanda AI People & Vehicle Tracking")
st.caption("Kubona, gukurikirana no kubara abantu, imodoka na moto muri video hakoreshejwe YOLO")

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
            if st.button("⬇️ Kuramo video z'icyitegererezo", width="stretch"):
                with st.spinner("Birakururwa..."):
                    try:
                        download_samples()
                    except OSError as err:
                        st.error(f"Ntibyakunze: {err}")
                    else:
                        st.rerun()

    st.header("2. Ibyo kubara")
    classes = st.multiselect("Hitamo", list(CLASS_IDS),
                             default=["person", "car", "motorcycle"],
                             format_func=rw)

    st.header("3. Igenamiterere")
    model_name = st.selectbox("Model", ["yolov8n.pt", "yolo11n.pt", "yolov8s.pt"],
                              help="'n' irihuta; 's' ibona neza ariko iratinda.")
    conf = st.slider("Confidence", 0.10, 0.90, 0.35, 0.05,
                     help="Hejuru = amakosa make, ariko bimwe bishobora kubura.")
    orientation_label = st.radio(
        "Umurongo wa IN/OUT",
        ["Utambitse (—): hasi = IN, hejuru = OUT",
         "Uhagaze (|): iburyo = IN, ibumoso = OUT"])
    orientation = "horizontal" if orientation_label.startswith("Utambitse") else "vertical"
    line_position = st.slider("Aho umurongo uri", 0.1, 0.9, 0.5, 0.05,
                              help="Utambitse: 0.1 = hejuru. Uhagaze: 0.1 = ibumoso.")
    imgsz = st.select_slider("Ingano y'ishusho (imgsz)", [320, 480, 640], value=640,
                             help="Nto = byihuta; nini = bibona ibintu bito neza.")
    preview_every = st.slider("Erekana frame imwe kuri buri", 1, 30, 5)

    run = st.button("▶️ Tangira Tracking", type="primary", width="stretch",
                    disabled=video_path is None or not classes)

# ----- Kwerekana video yatoranyijwe -----
if video_path is not None and "result" not in st.session_state:
    st.subheader(f"Video yatoranyijwe: {video_path.name}")
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        st.video(str(video_path))

# ----- Gukora tracking -----
if run and video_path is not None and classes:
    st.session_state.pop("result", None)
    st.subheader(f"Birakorwa: {video_path.name}")
    result = run_tracking(video_path, classes, model_name, conf, line_position,
                          orientation, imgsz, preview_every)
    if result:
        st.session_state["result"] = result

# ----- Ibisubizo -----
result = st.session_state.get("result")
if result:
    summary, df, done_classes = result["summary"], result["df"], result["classes"]
    st.divider()
    st.subheader("📊 Ibisubizo")

    cols = st.columns(len(done_classes))
    for col, c in zip(cols, done_classes):
        s = summary["classes"][c]
        col.metric(rw(c), s["unique"], help="Umubare w'ibitandukanye byabonetse (IDs)")
        col.caption(f"IN **{s['in']}** · OUT **{s['out']}** · benshi icyarimwe **{s['max_in_frame']}**")

    table = pd.DataFrame([{"Icyiciro": rw(c), "IN": s["in"], "OUT": s["out"],
                           "Byabonetse (IDs)": s["unique"],
                           "Benshi icyarimwe": s["max_in_frame"]}
                          for c, s in summary["classes"].items()])
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"Frames: {summary['frames']} (≈ {summary['frames'] / summary['fps']:.0f} amasegonda)")

    left, right = st.columns(2)
    with left:
        st.markdown("**Ibiri mu ishusho uko ibihe bigenda**")
        st.line_chart(chart_frame(df, done_classes, [("in_frame", "")]))
    with right:
        st.markdown("**IN / OUT uko ibihe bigenda**")
        st.line_chart(chart_frame(df, done_classes, [("in", " IN"), ("out", " OUT")]))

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
    d2.download_button("⬇️ Kuramo CSV", df.to_csv(index=False),
                       file_name=Path(result["csv"]).name, mime="text/csv",
                       width="stretch")

    with st.expander("Reba imbonerahamwe (table) yose"):
        st.dataframe(df, width="stretch")

# ----- Ibisubizo bya kera -----
old_csvs = sorted(OUTPUT_DIR.glob("*_counts*.csv"))
if old_csvs:
    with st.expander("📁 Ibisubizo byabanje (outputs/)"):
        pick = st.selectbox("Hitamo CSV", [p.name for p in old_csvs])
        old = normalise_legacy_csv(pd.read_csv(OUTPUT_DIR / pick))
        old_classes = classes_in_csv(old)
        if not old.empty and old_classes:
            st.line_chart(chart_frame(old, old_classes, [("in_frame", "")]))
            last = old.iloc[-1]
            st.write(" | ".join(f"{rw(c)}: IN **{int(last[f'{c}_in'])}**, "
                                f"OUT **{int(last[f'{c}_out'])}**" for c in old_classes))
