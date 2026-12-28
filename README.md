# Rwanda AI People Tracking

A computer vision project that detects, tracks and counts people and vehicles (cars, motorcycles, bicycles, buses and trucks) in video using **YOLO** object detection and **ByteTrack** multi-object tracking. It runs on an ordinary laptop CPU and includes both a command-line tool and an interactive **Streamlit** dashboard.

The goal is to show how AI can support people-flow and traffic analysis in Rwandan settings such as markets, bus stations, roads with moto-taxis, school entrances, shops and public buildings.

---

## Features

- **Detection of people and vehicles** with pretrained YOLO models (`yolov8n`, `yolo11n`, `yolov8s`): person, bicycle, car, motorcycle, bus and truck
- **Multi-object tracking** that gives each object a persistent ID across frames
- **Line-crossing counter** per class, with a **horizontal** line (down = IN, up = OUT) or a **vertical** line (right = IN, left = OUT)
- **Annotated output video** with colour-coded boxes, IDs, the counting line and a live count panel for each class
- **CSV reports** with per-frame statistics for further analysis in Excel or pandas
- **Time reports** (hourly, or every 1, 5, 15 or 30 minutes) with IN, OUT, NET and the busiest period
- **Streamlit dashboard** to choose or upload a video, adjust settings, watch progress, view charts and download results
- Works with **video files**, a **laptop webcam**, a **phone camera** or an **IP/CCTV camera** (live)

---

## Tech stack

| Tool | Purpose |
|---|---|
| [Ultralytics YOLO](https://docs.ultralytics.com/) | Person detection and tracking (ByteTrack) |
| [OpenCV](https://opencv.org/) | Reading, annotating and writing video |
| [Streamlit](https://streamlit.io/) | Web dashboard |
| [pandas](https://pandas.pydata.org/) | Tabular results and CSV export |
| [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | Converts output video to H.264 so browsers can play it |
| [argparse](https://docs.python.org/3/library/argparse.html) | Command-line options |

Python **3.10+** is recommended (developed with Python 3.11).

---

## Project structure

```
Rwanda_AI_People_Tracking/
│
├── dataset/
│   └── videos/              # Input videos (e.g. people.mp4, traffic.mp4)
├── outputs/                 # Generated videos and CSV reports
├── tracker_core.py          # Shared detection, tracking and counting logic
├── reports.py               # Hourly / per-interval reports from a counts CSV
├── person_tracking.py       # Command-line tool
├── app.py                   # Streamlit dashboard
├── requirements.txt         # Python dependencies (CPU-only PyTorch)
├── packages.txt             # System packages for Streamlit Community Cloud
├── .streamlit/config.toml   # Streamlit settings (upload size, theme)
└── README.md
```

---

## Installation

### 1. Clone or download the project

```bash
git clone <your-repository-url>
cd Rwanda_AI_People_Tracking
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```bash
python -m venv .venv
.venv\Scripts\activate
```

If PowerShell blocks the activation script, run this once and try again:

```bash
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The YOLO model weights (for example `yolov8n.pt`, about 6 MB) are downloaded automatically the first time they are used.

### 4. Add a video

Place one or more videos in `dataset/videos/`. To try the project with free sample videos (people walking, and a car park with a car, a bicycle and pedestrians):

**Windows (PowerShell):**

```bash
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4" -OutFile "dataset\videos\people.mp4"
```

```bash
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4" -OutFile "dataset\videos\traffic.mp4"
```

**macOS / Linux:**

```bash
curl -L -o dataset/videos/traffic.mp4 https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4
curl -L -o dataset/videos/people.mp4 https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4
```

---

## Usage

### Option A: Streamlit dashboard (recommended)

```bash
streamlit run app.py
```

Your browser opens at <http://localhost:8501>. Then:

1. Choose a video from `dataset/videos/` or upload a new one in the sidebar.
2. Choose what to count: **Abantu** (people), **Imodoka** (cars), **Moto** (motorcycles), **Amagare** (bicycles), **Bisi** (buses), **Amakamyo** (trucks).
3. Adjust the settings (model, confidence, line direction and position, image size).
4. Click **▶️ Tangira Tracking** (Start Tracking).
5. Review the metrics per class, the charts and the annotated video, and download the video or CSV.

Press `Ctrl+C` in the terminal to stop the dashboard.

### Option B: Command line

```bash
python person_tracking.py dataset/videos/people.mp4
```

Count people, cars and motorcycles:

```bash
python person_tracking.py dataset/videos/traffic.mp4 --classes person car motorcycle
```

Other examples:

```bash
python person_tracking.py dataset/videos/traffic.mp4 --classes all             # people + all vehicles
python person_tracking.py dataset/videos/traffic.mp4 --classes car --vertical  # vertical counting line
python person_tracking.py dataset/videos/traffic.mp4 --line 0.7 --conf 0.4     # line lower, stricter detections
python person_tracking.py --help                                               # all options
```

| Option | Default | Meaning |
|---|---|---|
| `--classes` | `person` | One or more of `person bicycle car motorcycle bus truck`, or `all` |
| `--vertical` | off | Use a vertical line (count left/right movement) |
| `--line` | `0.5` | Line position from `0.0` to `1.0` |
| `--model` | `yolov8n.pt` | YOLO model |
| `--conf` | `0.35` | Detection confidence |
| `--imgsz` | `640` | Inference image size |
| `--tracker` | `stable` | `stable`, `botsort` or `bytetrack` (see *Reducing ID switches*) |
| `--min-frames` | `5` | Frames an ID must be seen before it counts as a new object |
| `--report-interval` | `60` | Minutes per period in the time report |
| `--start-time` | none | Clock time of the first frame of a video file, e.g. `"2026-12-28 08:00"` |
| `--duration` | none | Stop after this many seconds (live cameras) |
| `--no-window` | off | Do not show the preview window |

A preview window opens while the video is processed. Press `q` to stop early.

Example output:

```
TRACKING COMPLETED!
Frames processed: 647

Class           IN   OUT  Unique  Max now
person           ...
car              ...
motorcycle       ...

Output video: outputs\traffic_tracked.mp4
Output CSV: outputs\traffic_counts.csv
```

---

## Hourly reports

Every run also writes a time report next to the counts CSV, for example `outputs/Kigali_report_60min.csv`. For each period it gives, per class:

| Column | Meaning |
|---|---|
| `period_start`, `period_end` | The period, e.g. `2026-12-28 08:00` to `2026-12-28 09:00` |
| `frames` | Frames processed in that period |
| `<class>_in`, `<class>_out` | Crossings IN and OUT **during that period** (not cumulative) |
| `<class>_net` | IN − OUT, the change in the number of people inside |
| `<class>_max_in_frame`, `<class>_avg_in_frame` | Highest and average number in the frame |

The terminal also shows the busiest period for each class.

- **Live cameras** use the real clock time, and the counts CSV is saved every minute while recording, so a long recording is not lost if the computer stops.
- **Video files** start at 00:00 unless you give the time the video was recorded with `--start-time`.

```bash
python person_tracking.py http://192.168.1.5:8080/video --classes person --vertical            # hourly report
python person_tracking.py dataset/videos/Kigali.mp4 --classes person car motorcycle --start-time "2026-12-28 08:00" --report-interval 1
```

To make a report from an existing counts CSV, with any interval:

```bash
python reports.py outputs/Kigali_counts.csv                    # hourly
python reports.py outputs/Kigali_counts.csv --interval 15      # every 15 minutes
python reports.py outputs/Kigali_counts.csv --interval 1 --start-time "2026-12-28 08:00"
```

In the dashboard, the **🕐 Raporo y'igihe** section shows the report as a table and a bar chart, with a download button. For video files, set the recording time under **🕐 Video yafashwe ryari?** in the sidebar. Reports also work for earlier CSV files under **📁 Ibisubizo byabanje**.

---

## Reducing ID switches

A tracker can give the same person a new ID when they are hidden for a moment, when the detection score drops for a few frames, or when the camera moves. IN/OUT counts are only slightly affected, but the number of unique IDs grows. The project offers three tracker profiles:

| Profile | What it does | When to use it |
|---|---|---|
| `stable` (default) | ByteTrack tuned to keep IDs: lost tracks are remembered for 90 frames instead of 30, matching is more lenient, weak detections (down to 0.1) keep existing tracks alive, and a new ID needs a confidence 0.1 higher than the confidence setting | Most videos and fixed cameras |
| `botsort` | BoT-SORT with the same tuning, plus camera-motion compensation and appearance (ReID) matching using YOLO's own features | Handheld or shaky phone cameras, crowded scenes, people hidden behind others. Slower |
| `bytetrack` | Ultralytics' default ByteTrack settings | Comparing with earlier results |

The tuned settings are built from the tracker files of the installed Ultralytics version, so they stay compatible after updates.

In addition, an ID only counts towards the *unique* total after it has been seen in `--min-frames` frames (default 5), so IDs that appear for one or two frames because of flickering detections are ignored.

```bash
python person_tracking.py dataset/videos/Kigali.mp4 --classes person car motorcycle --tracker botsort
python person_tracking.py http://192.168.1.5:8080/video --classes person --vertical --tracker stable --min-frames 10
```

In the dashboard, choose the profile under **4. Tracker (ID zihamye)**.

Other tips: keep the camera fixed, make sure the scene is well lit, use a larger model (`yolov8s.pt`) for small or distant objects, and report **IN**, **OUT** and **IN − OUT** rather than the number of unique IDs.

---

## Live cameras

The source can be a live camera instead of a video file. Live recordings are saved with a timestamp, for example `outputs/camera0_20261222_143005_tracked.mp4`, so earlier recordings are not overwritten.

| Camera | Source to use |
|---|---|
| Laptop webcam | `0` (or `1`, `2` for other USB cameras) |
| Android phone with the **IP Webcam** app | `http://<phone-ip>:8080/video` |
| Phone with **DroidCam** (Windows client installed) | appears as a webcam: `1` or `2` |
| IP / CCTV camera | its RTSP URL, e.g. `rtsp://user:password@192.168.1.20:554/stream1` (see the camera's manual) |

**Command line:**

```bash
python person_tracking.py 0 --classes person --duration 60
python person_tracking.py http://192.168.1.5:8080/video --classes person car motorcycle --vertical
```

Press `q` in the video window, or `Ctrl+C` in the terminal, to stop. The results up to that moment are saved.

**Dashboard:** choose **📷 Camera (live)** in the sidebar, pick the webcam number or paste the camera URL, set how many seconds to record, and click **▶️ Tangira Tracking**.

Notes:

- The phone or IP camera and the computer must be on the **same Wi-Fi network**. Open the URL in a browser first to check that it works.
- Live cameras only work when the dashboard runs on your own computer (`streamlit run app.py`). The online Streamlit Cloud app cannot reach your webcam or your local network.
- On a CPU the processing speed (often 5 to 15 frames per second) is lower than the camera speed, so the saved video may play faster than real time. Use `--imgsz 480` or `320` for smoother live tracking.

---

## Deploy online (Streamlit Community Cloud)

The dashboard can run as a free public web app:

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Choose this repository, branch `main`, and main file `app.py`.
4. Optionally choose an app URL, and under **Advanced settings** select Python **3.11**.
5. Click **Deploy**. The first build installs PyTorch and YOLO and takes several minutes.

`packages.txt` installs the system libraries OpenCV needs, and `requirements.txt` installs the CPU-only build of PyTorch, which is much smaller than the default GPU build. Videos are not stored in the repository: on the web app, upload a video or click **⬇️ Kuramo video z'icyitegererezo** to download the sample videos.

The free tier has limited CPU and memory, so use short videos (under a minute) and the `n` models. Uploaded videos are stored only temporarily on the server, but anyone with the link can use the app, so do not upload footage you are not allowed to share.

---

## How it works

1. **Detection:** each frame is passed to a YOLO model that is restricted to the selected COCO classes:

   | Class | COCO ID | Dashboard label |
   |---|---|---|
   | person | 0 | Abantu |
   | bicycle | 1 | Amagare |
   | car | 2 | Imodoka |
   | motorcycle | 3 | Moto |
   | bus | 5 | Bisi |
   | truck | 7 | Amakamyo |

2. **Tracking:** ByteTrack links detections between frames and assigns each object a tracking ID.
3. **Counting:** a line is drawn across the frame (by default in the middle). For every tracked object, the centre of its bounding box is compared with its previous position:
   - **horizontal line:** crossing **downward** is **IN**, crossing **upward** is **OUT**
   - **vertical line:** crossing **to the right** is **IN**, crossing **to the left** is **OUT**

   Each ID is counted at most once per direction, and counts are kept separately for each class.
4. **Output:** every frame is annotated and written to a new video, and per-frame statistics are saved to a CSV file.

---

## Outputs

For an input video named `traffic.mp4`, the following files are created in `outputs/`:

| File | Description |
|---|---|
| `traffic_tracked.mp4` | Annotated video with boxes, IDs, counting line and counts |
| `traffic_tracked_web.mp4` | Browser-compatible (H.264) copy used by the dashboard |
| `traffic_counts.csv` | Per-frame statistics |

CSV columns (`<class>` is each counted class, e.g. `person`, `car`, `motorcycle`):

| Column | Meaning |
|---|---|
| `frame` | Frame number |
| `time_sec` | Time in the video (or since the start of a live recording), in seconds |
| `timestamp` | Clock time of the frame (`YYYY-MM-DD HH:MM:SS`) |
| `<class>_in_frame` | Number of objects of that class detected in the frame |
| `<class>_in` | Cumulative number that crossed IN |
| `<class>_out` | Cumulative number that crossed OUT |

The dashboard can still display CSV files from the earlier person-only version (`people_in_frame`, `in_count`, `out_count`).

### Sample result (`people.mp4`, people only)

| Metric | Value |
|---|---|
| IN | 0 |
| OUT | 7 |
| Unique tracking IDs | 7 |
| Most people at the same time | 3 |
| Frames processed | 596 (about 50 seconds) |

---

## Configuration

| Setting | Where | Default | Effect |
|---|---|---|---|
| Classes | dashboard / `--classes` | person, car, motorcycle (dashboard); person (CLI) | What to detect and count |
| Model | dashboard / `--model` | `yolov8n.pt` | `n` models are fastest; `s` models are more accurate but slower |
| Confidence | dashboard / `--conf` | `0.35` | Higher values give fewer false detections but may miss people |
| Line direction | dashboard / `--vertical` | horizontal | Horizontal counts up/down movement; vertical counts left/right movement |
| Line position | dashboard / `--line` | `0.5` | `0.1` = near the top (or left), `0.9` = near the bottom (or right) |
| Image size | dashboard / `--imgsz` | `640` | Smaller (`320`, `480`) is faster; larger detects small or distant people better |

---

## Limitations

- **Tracking IDs are estimates of unique objects.** The `stable` and `botsort` profiles reduce ID switches, but a person or vehicle that is hidden for a long time, or leaves and re-enters, can still receive a new ID.
- **Only straight lines across the whole frame** are supported (horizontal or vertical), not diagonal lines or zones.
- **Moto-taxis:** YOLO detects the motorcycle and the rider separately, so a moto with a rider usually counts as one `motorcycle` and one or two `person`.
- Small or distant vehicles may be missed by the `n` models; try `yolov8s.pt` or a larger image size.
- **CPU processing is slow** for long or high-resolution videos. A CUDA-capable GPU speeds it up considerably.
- Accuracy depends on camera angle, lighting, crowd density and video quality.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'ultralytics'` | The virtual environment is not active. Run `.venv\Scripts\activate` (Windows) and try again. |
| `FileNotFoundError: Video not found` | Check that the video is in `dataset/videos/` and that the file name matches (Windows may hide `.mp4`). |
| `can't grab frame` / `cap_msmf.cpp` warnings | The webcam is unavailable or in use by another app. Close other camera apps or use a video file. |
| `PermissionError` when saving the CSV | The CSV is open in Excel. Close Excel and run again. |
| Output video does not play in the dashboard | Install `imageio-ffmpeg` (`pip install imageio-ffmpeg`), or download the video and open it in VLC. |
| `'streamlit' is not recognized` | Activate the virtual environment, or run `python -m streamlit run app.py`. |

---

## Future work

- Custom-angle counting lines and polygon zones
- Fine-tune a model on Rwandan street footage (moto-taxis, minibuses)
- Continuous 24/7 monitoring that starts a new file every day
- Heatmaps of where people spend the most time
- Daily and hourly reports for site managers

---

## Ethics and privacy

This project processes video of people. When using real footage:

- Obtain the necessary permissions and follow Rwanda's **Law N° 058/2021 relating to the protection of personal data and privacy**.
- Inform people where cameras are used, and store recordings securely.
- Use the system for aggregate counting and planning, not for identifying individuals.

---

## Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLO and the tracking integration
- [ByteTrack](https://github.com/ifzhang/ByteTrack) multi-object tracking algorithm
- Sample videos from [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos) (see that repository for its license)

---

## Author

**MUCUNGUZI Jean Pierre**
University of Rwanda, Department of Applied Mathematics
Contact: mentormucamanza@gmail.com
