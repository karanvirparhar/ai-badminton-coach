# AI Badminton Coach

Upload a badminton video and get AI coaching feedback. The app analyzes your movement, finds key moments, and sends the data to an AI coach (Ollama or Gemini) for technique advice.

## How It Works

**Practice clip** (under 3 minutes): Analyzes your body position for each shot and finds the impact moment.

**Full match** (3+ minutes): Splits the video into rallies, compares early vs. late form, and gives a full coaching report — strengths, technique breakdown, form under pressure, biggest leak, and specific drills to fix it.

### Trim to the Real Match

Recordings often start with warm-up and end with post-match footage. After selecting a video, the app shows a trim bar with frame previews at each boundary. Drag the handles to the first serve and past the last point, check the two pictures, then click **Analyze Video**. Or check "Analyze the full video instead" to skip trimming.

The analysis only processes frames inside your confirmed window — nothing is auto-trimmed.

### Pick Your Player

Before analysis starts, you'll see a portrait of each detected player. Pick yourself. The app tracks that player through the entire match, even when players switch ends between sets. If both players look identical, the app flags uncertain frames instead of guessing.

### Annotated Video

The **Generate annotated video** button creates a rally reel with dead time removed. Each player gets a persistent label (**Player** and **Opponent**) that follows them through court swaps. If shuttle tracking is enabled, the app also measures shuttle speed, contact height, and shot type.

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

1. **Browse files** to pick a video — analysis starts in background immediately
2. **Pick your player** when the picker appears
3. **Click Analyze Video** — extracts movement and shuttle data (no AI yet)
4. **Read the report** — streams word by word as it's generated
5. **Chat with your coach** (right panel) — ask about specific moments, numbers, or the feedback

Switching AI models (Ollama/Gemini) only changes the report and chat, not the video analysis.

## Chat with Your Coach

After data extraction, a chat panel opens on the right. You can:
- Ask about the feedback ("Why did you say my arm was bent?")
- Ask about a moment ("How do I improve the shot at 7 seconds?")
- Ask about numbers ("What was the peak shuttle speed?")

You can chat before the full report is generated. The coach remembers the conversation for the current video + player.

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