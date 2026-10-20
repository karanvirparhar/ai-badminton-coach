# AI Badminton Coach 🏸

Upload a badminton video and get coaching tips from AI! The app looks at how you move, finds the key moments in your game, and asks an AI coach (Ollama or Gemini) for advice.

## How it works

The app has two modes, picked automatically from the video length:

- **Practice clip** (under 3 minutes): looks at your body position for each shot and finds the moment you hit the shuttle.
- **Full match** (3 minutes or longer): splits the video into rallies, compares your movement early vs. late in the match, and reports how tiredness changed your form.

If you set up shuttle tracking (see below), the app also follows the shuttle through the air. That lets it tell the AI things like how fast the shuttle left your racket, how high you made contact, and whether you slowed down near the end of the match.

Here is how the code is organized:

```
app.py  ──►  pose_analysis (body pose)  ──►  biomechanics (angle math)
   │                ▲
   │                └── match_analysis (finds rallies, builds match report)
   │                                    │
   │                                    └── shuttle_tracking ──► tracknet_model (finds the shuttle)
   └──►  coach (asks the AI for feedback)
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

The app opens in your browser. Click **Browse files** to pick a video, then click **Analyze Video** and wait for your coaching report!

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
- `pose_analysis.py` — finds body positions with MediaPipe
- `biomechanics.py` — math for elbow and torso angles
- `match_analysis.py` — splits matches into rallies, builds the match report
- `shuttle_tracking.py` — follows the shuttle with TrackNet
- `tracknet_model.py` — the TrackNet network, from the TrackNetV3 project (MIT license)
- `coach.py` — writes the prompts and talks to the AI
- `DESIGN.md` — detailed design notes for developers
- `requirements.txt` — the Python packages the app needs