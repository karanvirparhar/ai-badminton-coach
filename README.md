# ApexBadminton - AI Badminton Coach 🏸

Upload a badminton video and get coaching tips from AI! The app looks at how you move, finds the key moments in your game, and asks an AI coach (Ollama or Gemini) for advice.

## How it works

The app has two modes, picked automatically from the video length:

- **Practice clip** (under 3 minutes): looks at your body position for each shot and finds the moment you hit the shuttle.
- **Full match** (3 minutes or longer): splits the video into rallies, compares your movement early vs. late in the match, and reports how tiredness changed your form.

### Trimming to the actual match

A recording often starts with warm-up (players hitting casually, people walking through, the camera still being set up) and ends with post-match footage (handshakes, players leaving). You pick where the match actually starts and ends, and the page asks for it immediately: right after the video is selected the app shows a handle pair over the recording's length with the frame at each boundary pictured underneath — you see what you are keeping, and the page is live at once (no scan to wait for).

Motion cannot honestly tell warm-up from a match (short bursts of practice look exactly like rally cadence), so nothing is auto-trimmed: the handles start on the full recording. Drag them to the first serve and past the last point, check the two pictures, and click **Analyze Video** — or check "Analyze the full video instead" to skip trimming. The boundaries you confirmed become the read's range: the rally scan decodes exactly that window in the background (trimming an extra minute cuts the read one-for-one), the player identification and the serve-moment check ride the same pass, and the picker appears the moment it finishes. Adjusting the boundaries re-reads the new range; the handles stay editable while the read runs.

Everything outside the confirmed window is skipped by every later step — pose, shuttle tracking, court-homography probes, annotation — while rally IDs and timestamps stay on the original video timeline.

The trim never re-encodes or copies your video — the analysis just works on frame ranges of the original file, and every rally and timestamp the coach mentions still refers to the video you watched.

### Picking your player

Before the analysis starts, the app shows you a portrait of each person it can see in your match footage. Pick the one that's you! The app then follows **that player only** — it remembers what their shirt looks like **and their body shape**, so it keeps tracking the right person even when the players **switch ends between sets**. If both players wear the same color, the app usually tells them apart by body shape; and if it truly can't tell (same kit *and* similar build), it will say so after the switch and ask you to double-check, instead of silently guessing. If your player is hidden or steps out of view for a while, the app waits for them instead of switching to someone else (the annotated video will say so). If it can't find anyone clearly, or you pick "Whole frame", the app just watches whoever is easiest to see in each frame, like before.

### The annotated video: both players, labeled

The **Generate annotated video** button produces a rally reel — the dead time between rallies (point breaks, walks to the bench) is cut out — where **each player wears a persistent label**: **Player A** in amber and **Player B** in blue, following them through rallies and through court-end swaps. Because the labels are decided by the same analysis pass that measures your metrics, the box on "your" player is the player those numbers belong to. When the two players look genuinely identical (same kit, similar build) a frame is labeled with a gray "?" instead of a confident guess, and if one player is hidden behind the net or out of frame for a while, their label simply pauses until they're detected again — the app never silently swaps who it thinks you are. A note appears under the video link whenever much of the match had to be labeled with "?" marks.

If you set up shuttle tracking (see below), the app also follows the shuttle through the air. That lets it tell the AI things like how fast the shuttle left your racket, how high you made contact, and whether you slowed down near the end of the match.

Here is how the code is organized:

```
app.py  ──►  video_cleanup (finds where the match starts/ends, skips warm-up)
    │
    ├──►  player_tracking (finds the players, follows yours, keeps A/B labels)
    │
    ├──►  match_analysis (finds rallies, tracks in court space, records A/B, builds match report)
    │              ├──►  biomechanics (angle math)
    │              └──►  shuttle_tracking ──► tracknet_model (finds the shuttle)
    ├──►  annotate_match_video (renders the labeled rally reel from the recorded A/B map)
    ├──►  pose_analysis (practice clips + practice annotation)
    └──►  coach (asks the AI for feedback, and chats about it)
```



## What you need

- Python 3.9 or newer
- A badminton video where the player is visible
- One of these AI options:
  - **Ollama** (runs on your computer) — the app starts with `gemma4:31b`
  - **Gemini** (needs a free API key from Google AI Studio)

## Set up the project

Open a terminal in the project folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-compile -r requirements.txt
```

## Start Ollama

If you want to use Ollama, make sure it's running, then download the default model:

```bash
ollama pull gemma4:31b
```

This is a large model, so the download may take a while. You can pick a smaller model and change the name in the app's sidebar.

## Run the app

```bash
streamlit run app.py
```

The app opens in your browser. Click **Browse files** to pick a video — the app immediately starts reading it in the background (finding the rallies, the match window, and the players), and the page stays usable while it works; the player picker appears as soon as the read finishes (about a minute for a 15–20 minute match, once per video). Then choose which player you want the coach to watch and click **Analyze Video** — this pulls the movement and shuttle data out of your rallies and needs no AI at all. The full coaching report then **starts writing itself immediately** (you'll see it appear word by word, no waiting behind a spinner), and you can also:

- **Chat with your coach** (right panel) — ask questions about your data, a moment in the video, or anything else.

Switching the coaching model (Ollama/Gemini) does **not** redo the video analysis — only the report and chat answers change.

**A note on speed:** getting the data out of your video takes real time (rallies must be found, poses measured frame by frame, shuttle followed — every frame of the video has to be decoded to find the rally boundaries, so even the first read of a long match costs about a minute). We tried several shortcuts — analyzing every other frame, scanning only every third frame for rally detection, smaller pose models — and measured that they change the numbers the coach relies on (which moment counts as your hit, whether your arm reads "bent"). So we kept the analysis dense and honest, and made the *waiting* disappear instead: the first read runs in the background the moment you pick a video (the page stays usable, with live progress), the report streams in while it's being written, and the coach chat is available the moment your data is ready.

## Chat with your coach

After the video data is extracted, a chat panel appears on the **right side** of the page. You can:

- Ask about your feedback ("why did you say my arm was bent?") — once you've generated the report
- Ask about a moment in the video ("how do I improve the shot at 7 seconds?" or "what happened in rally 3?") — the coach gets to see pictures from that moment before answering.
- Ask about the numbers ("what was the peak shuttle speed?")

You can chat **as soon as the video data is extracted, before generating the full report** — the coach answers from the data (and video frames) either way, and starts referencing your report once it exists.

The coach remembers the whole conversation for the video + player you analyzed. Loading a different video (or picking a different player) starts a fresh chat.

## Model files required

The app needs a few model files to run. These are not included in the repo (too large for git), so you'll need to download them once and place them in the correct folders.

### 1. YOLOv8-Pose (player detection) — REQUIRED

Required for player detection and pose estimation in all modes.

**File:** `yolov8n-pose.pt`  
**Source:** [Ultralytics releases](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt)  
**Location:** `models/yolov8n-pose.pt`

```bash
mkdir -p models
curl -L -o models/yolov8n-pose.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt
```

### 2. TrackNetV3 (shuttle tracking) — REQUIRED

Required for shuttle tracking (speeds, contact height, shot classification). The app needs this for full match analysis.

**File:** `TrackNet_best.pt`  
**Source:** [TrackNetV3 project](https://github.com/qaz812345/TrackNetV3) → "TrackNetV3_ckpts.zip" (checkpoints link in README)  
**Location:** `models/TrackNet_best.pt`

```bash
# After downloading and unzipping TrackNetV3_ckpts.zip:
mkdir -p models
mv TrackNet_best.pt models/
```

---

### Quick setup — download required files

```bash
mkdir -p models
cd models

# YOLOv8-Pose (required)
curl -L -o yolov8n-pose.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt

# TrackNet (required for shuttle tracking)
# Download manually from: https://github.com/qaz812345/TrackNetV3
# Unzip and move TrackNet_best.pt here
```

### File structure after setup

```
your-project/
├── models/
│   ├── yolov8n-pose.pt       # required
│   └── TrackNet_best.pt      # required for shuttle tracking
├── app.py
├── requirements.txt
└── ...
```

---

### 5. Ollama model (for coaching)

If using Ollama (local LLM), pull the default coaching model:

```bash
ollama pull gemma4:31b
```

You can use a smaller model and configure it in the app's sidebar.

The app requests a 32k-token Ollama context for coaching reports so match
telemetry and sampled frames fit; this can require additional system or GPU
memory.

## Project files

- `app.py` — the web app (buttons, sidebar, flow)
- `video_cleanup.py` — finds where the match starts and ends, so warm-up and post-match footage are skipped
- `player_tracking.py` — finds the players in a video and follows the one you pick
- `pose_analysis.py` — finds body positions with MediaPipe
- `biomechanics.py` — math for elbow and torso angles
- `match_analysis.py` — splits matches into rallies, builds the match report
- `shuttle_tracking.py` — follows the shuttle with TrackNet
- `tracknet_model.py` — the TrackNet network, from the TrackNetV3 project (MIT license)
- `coach.py` — writes the prompts and talks to the AI
- `requirements.txt` — the Python packages the app needs