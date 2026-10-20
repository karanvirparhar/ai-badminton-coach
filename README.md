# AI Badminton Coach

This app analyzes either a practice/drill clip or a full badminton match and gives coaching feedback using the selected Gemini or Ollama model.

## What the app does

Practice mode runs shared pose and angle analysis directly over the uploaded clip and identifies its peak impact frame. Full-match mode first segments rallies, runs the same perception core over each rally, and aggregates the measurements into a match debrief. Each mode has a purpose-built coaching prompt.

When a video is selected, the app estimates its mode from duration: clips under three minutes are treated as practice/drills, and longer videos as matches. Full rally segmentation is deferred until **Analyze Video** is clicked so selecting a large match does not require scanning every frame first.

The match analysis reports technical trends in the available telemetry; it does not infer shuttle placement or tactics that the video pipeline does not measure.

## What you need

- Python 3.9 or newer
- A practice clip or full-match video where the player is visible
- One AI option:
  - **Ollama:** Install and run Ollama on your computer. The app starts with `gemma4:31b` selected.
  - **Gemini:** A Google AI Studio API key. You can change the Gemini model name in the app.

## Set up the project

Open a terminal in the project folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-compile -r requirements.txt
```

## Start Ollama

Make sure Ollama is running, then download the model used by default:

```bash
ollama pull gemma4:31b
```

This is a large model and may take a while to download. If you use another Ollama model, change the model name in the app's sidebar.

## Run the app

With the virtual environment active, start Streamlit:

```bash
streamlit run app.py
```

The app opens in your browser. Ollama is selected by default. To use Gemini instead, choose **Gemini** in the sidebar, enter your API key, and check the model name.

Choose **Browse files** to select a local video. The file is read directly from disk, so large match videos do not need to be uploaded through the browser. Use **Open original video** to play the source in your default player. Generate an annotated video on demand, then open it from the same player link.

## Video privacy

Pose tracking and any requested annotated video are created on your computer. In practice mode, selected frames are sent to your local Ollama server or the video is uploaded to Gemini. In full-match mode, only the generated match telemetry is sent to the selected coach model. Only use videos you have permission to analyze.

## Project files

- `app.py` — Streamlit UI and mode router
- `perception.py` — Shared `PerceptionCore` for MediaPipe pose extraction, angle math, and telemetry
- `match_analysis.py` — Rally segmentation and match telemetry aggregation
- `coach.py` — Practice/match prompts and Gemini/Ollama requests
- `requirements.txt` — Python packages used by the project
