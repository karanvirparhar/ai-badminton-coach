# AI Badminton Coach

Upload a badminton video and get AI coaching feedback. The app analyzes your movement, finds key moments, and sends the data to an AI coach (Ollama or Gemini) for technique advice.

## How It Works

**Practice clip** (under 3 minutes): Analyzes your body position for each shot and finds the impact moment.

**Full match** (3+ minutes): Splits the video into rallies, compares early vs. late form, and gives a full coaching report — strengths, technique breakdown, form under pressure, biggest leak, and specific drills to fix it.

### Trim to the Real Match

Drag the handles to the first serve and past the last point. The analysis only runs on frames inside your window.

### Pick Your Player

Pick your portrait before analysis. The app tracks you through the whole match, even when sides switch. If players look identical, uncertain frames are flagged.

## Requirements

- Python 3.9+
- A badminton video with the player visible
- One AI backend:
  - **Ollama** (runs locally) — default model: `gemma4:31b`
  - **Gemini** (free API key from Google AI Studio)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-compile -r requirements.txt
```

### Required Model Files

Place these in a `models/` folder:

| Model | File | Download |
|-------|------|----------|
| YOLOv8-Pose (required) | `yolov8n-pose.pt` | [Ultralytics](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt) |
| TrackNetV3 (required for shuttle tracking) | `TrackNet_best.pt` | [TrackNetV3 releases](https://github.com/qaz812345/TrackNetV3) |

```bash
mkdir -p models
curl -L -o models/yolov8n-pose.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt
# Download TrackNet_best.pt manually and place in models/
```

### Ollama Model

```bash
ollama pull gemma4:31b
```

Use a smaller model if needed and change it in the app sidebar.

## Run the App

```bash
streamlit run app.py
```

1. **Browse files** — pick a video (analysis starts in background)
2. **Pick your player** — when the picker appears
3. **Click Analyze Video** — extracts movement/shuttle data
4. **Read the report** — streams as it's generated
5. **Chat with your coach** — right panel, ask anything

Switching AI models only changes the report and chat, not the video analysis.

## Chat with Your Coach

After data extraction, a chat panel opens on the right. Ask about:
- The feedback ("Why did you say my arm was bent?")
- The numbers ("What was the peak shuttle speed?")

Chat works before the full report is ready. The coach remembers the conversation for the current video + player.

## Project Structure

```
├── app.py                    # Web app (UI, flow)
├── video_cleanup.py          # Trim to match window
├── player_tracking.py        # Find and track the chosen player
├── pose_analysis.py          # MediaPipe body positions
├── biomechanics.py           # Elbow/torso angle math
├── match_analysis.py         # Rally segmentation, match report
├── shuttle_tracking.py       # TrackNet shuttle tracking
├── tracknet_model.py         # TrackNet network (MIT license)
├── coach.py                  # AI prompts and backends
├── requirements.txt          # Python dependencies
└── models/                   # Model files (downloaded separately)
```