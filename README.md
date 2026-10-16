# AI Badminton Coach

This app analyzes a badminton video and gives coaching feedback. It uses pose tracking to estimate body movement, then asks an AI model to explain the results and suggest a drill.

## What the app does

The app analyzes a badminton video to identify shot types and movement patterns, such as balance, preparation, and recovery. It measures selected body positions, shows the video moments behind its observations, and use the player's skill level to create a coaching report with strengths, areas to improve, and recommended drills.

Future additions may track the shuttle and court position or analyze tactics across a full rally.

## What you need

- Python 3.9 or newer
- A short video where the player is easy to see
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
streamlit run badminton_coach.py
```

The app opens in your browser. Ollama is selected by default. To use Gemini instead, choose **Gemini** in the sidebar, enter your API key, and check the model name.

## Video privacy

Pose tracking and the annotated video are created on your computer. With **Ollama**, selected video frames are sent to your local Ollama server. With **Gemini**, the video is uploaded to Google's Gemini service. Only use videos you have permission to analyze.

## Project files

- `badminton_coach.py` — Streamlit app and user interface
- `perception.py` — Pose tracking, measurements, and annotated-video creation
- `coach_consultation.py` — Gemini and Ollama requests and video-frame sampling
- `requirements.txt` — Python packages used by the project
