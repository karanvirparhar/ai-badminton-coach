# ApexBadminton - AI Badminton Coach 🏸

Upload a badminton video and get coaching tips from AI! The app looks at how you move, finds the key moments in your game, and asks an AI coach (Ollama or Gemini) for advice.

## How it works

The app has two modes, picked automatically from the video length:

- **Practice clip** (under 3 minutes): looks at your body position for each shot and finds the moment you hit the shuttle.
- **Full match** (3 minutes or longer): splits the video into rallies, compares your movement early vs. late in the match, and reports how tiredness changed your form.

### Picking your player

Before the analysis starts, the app shows you a frame from your video with a box around each person it can see. Pick the one that's you! The app then follows **that player only** — it remembers what their shirt looks like **and their body shape**, so it keeps tracking the right person even when the players **switch ends between sets**. If both players wear the same color, the app usually tells them apart by body shape; and if it truly can't tell (same kit *and* similar build), it will say so after the switch and ask you to double-check, instead of silently guessing. If your player is hidden or steps out of view for a while, the app waits for them instead of switching to someone else (the annotated video will say so). If it can't find anyone clearly, or you pick "Whole frame", the app just watches whoever is easiest to see in each frame, like before.

If you set up shuttle tracking (see below), the app also follows the shuttle through the air. That lets it tell the AI things like how fast the shuttle left your racket, how high you made contact, and whether you slowed down near the end of the match.

Here is how the code is organized:

```
app.py  ──►  player_tracking (finds the players, follows the one you pick)
   │
   ├──►  pose_analysis (body pose)  ──►  biomechanics (angle math)
   │              ▲
   │              └── match_analysis (finds rallies, builds match report)
   │                                  │
   │                                  └── shuttle_tracking ──► tracknet_model (finds the shuttle)
   └──►  coach (asks the AI for feedback, and chats about it)
```

Curious about the details? `DESIGN.md` explains the full design.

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

The app opens in your browser. Click **Browse files** to pick a video, choose which player you want the coach to watch, then click **Analyze Video** — this pulls all the data out of your video (body poses, rallies, shuttle) and needs no AI at all. The full coaching report then **starts writing itself immediately** (you'll see it appear word by word, no waiting behind a spinner), and you can also:

- **Chat with your coach** (right panel) — ask questions about your data, a moment in the video, or anything else.

Switching the coaching model (Ollama/Gemini) does **not** redo the video analysis — only the report and chat answers change.

**A note on speed:** getting the data out of your video takes real time (rallies must be found, poses measured frame by frame, shuttle followed). We tried several shortcuts — analyzing every other frame, scanning only every third frame for rally detection, smaller pose models — and measured that they change the numbers the coach relies on (which moment counts as your hit, whether your arm reads "bent"). So we kept the analysis dense and honest, and made the *waiting* disappear instead: the report streams in while it's being written, and the coach chat is available the moment your data is ready.

## Chat with your coach

After the video data is extracted, a chat panel appears on the **right side** of the page. You can:

- Ask about your feedback ("why did you say my arm was bent?") — once you've generated the report
- Ask about a moment in the video ("how do I improve the shot at 7 seconds?" or "what happened in rally 3?") — the coach gets to see pictures from that moment before answering.
- Ask about the numbers ("what was the peak shuttle speed?")

You can chat **as soon as the video data is extracted, before generating the full report** — the coach answers from the data (and video frames) either way, and starts referencing your report once it exists.

The coach remembers the whole conversation for the video + player you analyzed. Loading a different video (or picking a different player) starts a fresh chat.

## Optional: shuttle tracking

Shuttle tracking uses a free research model called TrackNetV3. It is optional — the app works fine without it.

1. Install PyTorch:

```bash
python -m pip install --no-compile "torch>=2.0"
```

2. Download `TrackNetV3_ckpts.zip` from the [TrackNetV3 project](https://github.com/qaz812345/TrackNetV3) (the "checkpoints" link in its README). Unzip it and put `TrackNet_best.pt` into a folder called `models/`:

```
models/TrackNet_best.pt
```

That's it! When the app finds the model file, the sidebar will say shuttle tracking is on.

## Project files

- `app.py` — the web app (buttons, sidebar, flow)
- `player_tracking.py` — finds the players in a video and follows the one you pick
- `pose_analysis.py` — finds body positions with MediaPipe
- `biomechanics.py` — math for elbow and torso angles
- `match_analysis.py` — splits matches into rallies, builds the match report
- `shuttle_tracking.py` — follows the shuttle with TrackNet
- `tracknet_model.py` — the TrackNet network, from the TrackNetV3 project (MIT license)
- `coach.py` — writes the prompts and talks to the AI
- `DESIGN.md` — detailed design notes for developers
- `requirements.txt` — the Python packages the app needs