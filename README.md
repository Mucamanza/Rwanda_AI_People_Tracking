# Rwanda AI People Tracking

A computer vision project that detects, tracks and counts people in video using **YOLO** object detection and **ByteTrack** multi-object tracking. It runs on an ordinary laptop CPU and includes both a command-line tool and an interactive **Streamlit** dashboard.

The goal is to show how AI can support people-flow analysis in Rwandan settings such as markets, bus stations, school entrances, shops and public buildings.

---

## Features

- **Person detection** with pretrained YOLO models (`yolov8n`, `yolo11n`, `yolov8s`)
- **Multi-object tracking** that gives each person a persistent ID across frames
- **Line-crossing counter** that counts people moving **IN** (downward) and **OUT** (upward) across a virtual line
- **Annotated output video** with bounding boxes, IDs, the counting line and live counts
- **CSV reports** with per-frame statistics for further analysis in Excel or pandas
- **Streamlit dashboard** to choose or upload a video, adjust settings, watch progress, view charts and download results
- Works with **video files** or a **webcam**

---

## Tech stack

| Tool | Purpose |
|---|---|
| [Ultralytics YOLO](https://docs.ultralytics.com/) | Person detection and tracking (ByteTrack) |
| [OpenCV](https://opencv.org/) | Reading, annotating and writing video |
| [Streamlit](https://streamlit.io/) | Web dashboard |
| [pandas](https://pandas.pydata.org/) | Tabular results and CSV export |
| [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | Converts output video to H.264 so browsers can play it |

Python **3.10+** is recommended (developed with Python 3.11).

---

## Project structure

```
Rwanda_AI_People_Tracking/
│
├── dataset/
│   └── videos/              # Input videos (e.g. people.mp4, traffic.mp4)
├── outputs/                 # Generated videos and CSV reports
├── person_tracking.py       # Command-line tracking and counting script
├── app.py                   # Streamlit dashboard
├── requirements.txt         # Python dependencies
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

Place one or more videos in `dataset/videos/`. To try the project with free sample videos:

**Windows (PowerShell):**

```bash
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4" -OutFile "dataset\videos\people.mp4"
```

**macOS / Linux:**

```bash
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
2. Adjust the settings (model, confidence, line position, image size).
3. Click **▶️ Tangira Tracking** (Start Tracking).
4. Review the metrics, charts and annotated video, and download the video or CSV.

Press `Ctrl+C` in the terminal to stop the dashboard.

### Option B: Command line

```bash
python person_tracking.py dataset/videos/people.mp4
```

Other examples:

```bash
python person_tracking.py dataset/videos/traffic.mp4   # another video
python person_tracking.py 0                            # webcam
```

A preview window opens while the video is processed. Press `q` to stop early.

Example output:

```
TRACKING COMPLETED!
Frames processed: 596
IN: 0 | OUT: 7
Unique tracking IDs: 7
Output video: outputs\people_tracked.mp4
Output CSV: outputs\people_counts.csv
```

---

## How it works

1. **Detection:** each frame is passed to a YOLO model that is restricted to the COCO class `0` (person).
2. **Tracking:** ByteTrack links detections between frames and assigns each person a tracking ID.
3. **Counting:** a horizontal line is drawn across the frame (by default at 50% of its height). For every tracked person, the script compares the centre of the bounding box in the current frame with its previous position:
   - crossing the line **downward** counts as **IN**
   - crossing the line **upward** counts as **OUT**

   Each ID is counted at most once per direction.
4. **Output:** every frame is annotated and written to a new video, and per-frame statistics are saved to a CSV file.

---

## Outputs

For an input video named `people.mp4`, the following files are created in `outputs/`:

| File | Description |
|---|---|
| `people_tracked.mp4` | Annotated video with boxes, IDs, counting line and counts |
| `people_tracked_web.mp4` | Browser-compatible (H.264) copy used by the dashboard |
| `people_counts.csv` | Per-frame statistics |

CSV columns:

| Column | Meaning |
|---|---|
| `frame` | Frame number |
| `time_sec` | Time in the video, in seconds |
| `people_in_frame` | Number of people detected in that frame |
| `in_count` | Cumulative number of people who crossed IN |
| `out_count` | Cumulative number of people who crossed OUT |

### Sample result (`people.mp4`)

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
| Model | dashboard sidebar / `MODEL` in `person_tracking.py` | `yolov8n.pt` | `n` models are fastest; `s` models are more accurate but slower |
| Confidence | dashboard / `CONF` | `0.35` | Higher values give fewer false detections but may miss people |
| Line position | dashboard / `LINE_POSITION` | `0.5` | `0.1` = near the top, `0.9` = near the bottom |
| Image size | dashboard / `imgsz` | `640` | Smaller (`320`, `480`) is faster; larger detects small or distant people better |

---

## Limitations

- **Tracking IDs are estimates of unique people.** If a person is hidden for a while (occlusion) or leaves and re-enters, they may receive a new ID.
- **Only horizontal counting lines** are supported. People moving left to right will not be counted as IN or OUT.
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

- Count vehicles (cars, motorcycles, buses, trucks) in traffic videos
- Support vertical and custom-angle counting lines, or polygon zones
- Live dashboards from IP/CCTV cameras (RTSP streams)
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
