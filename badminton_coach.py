import tempfile
from pathlib import Path

import streamlit as st

from coach_consultation import CoachConsultation
from perception import PerceptionPipeline


st.set_page_config(page_title="AI Badminton Coach", page_icon="🏸", layout="wide")
st.title("🏸 Personal AI Badminton Coach")
st.write(
    "Upload a video of your badminton stroke (smash or clear). The app extracts "
    "pose telemetry locally and consults Gemini or a local Ollama model."
)

st.sidebar.header("Configuration")
backend = st.sidebar.radio("Coaching model", ["Ollama", "Gemini"])

api_key = ""
gemini_model = "gemini-3.8-flash"
ollama_base_url = "http://localhost:11434"
ollama_model = "gemma4:31b"

if backend == "Gemini":
  api_key = st.sidebar.text_input(
      "Gemini API key",
      type="password",
      help="Get your key from Google AI Studio",
  )
  gemini_model = st.sidebar.text_input("Gemini model", value=gemini_model)
  if not api_key:
    st.sidebar.warning("Enter a Gemini API key to use Gemini.")
else:
  ollama_base_url = st.sidebar.text_input(
      "Ollama URL", value=ollama_base_url
  ).rstrip("/")
  ollama_model = st.sidebar.text_input("Ollama model", value=ollama_model)
  st.sidebar.caption(
      "Ollama samples about 6 fps near estimated impact plus context frames. "
      "The local model must be running with its model pulled."
  )

uploaded_file = st.file_uploader(
    "Upload a badminton clip (.mp4, .mov)", type=["mp4", "mov", "avi"]
)

if uploaded_file is not None:
  suffix = Path(uploaded_file.name).suffix or ".mp4"
  with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as input_file:
    input_file.write(uploaded_file.getvalue())
    video_path = input_file.name

  input_column, analysis_column = st.columns(2)
  with input_column:
    st.subheader("📹 Input Clip")
    st.video(video_path)

  with analysis_column:
    st.subheader("🤖 AI Coaching Analysis")
    if st.button("Analyze Swing & Consult Coach", type="primary"):
      if backend == "Gemini" and not api_key:
        st.error("Please enter your Gemini API key in the sidebar first.")
      elif backend == "Gemini" and not gemini_model.strip():
        st.error("Enter a Gemini model name in the sidebar.")
      elif backend == "Ollama" and not ollama_model.strip():
        st.error("Enter an Ollama model name in the sidebar.")
      else:
        try:
          with st.spinner("Extracting pose telemetry (MediaPipe)..."):
            perception = PerceptionPipeline()
            result = perception.analyze(video_path)

          if result is None:
            st.error(
                "Could not detect body landmarks. Make sure your full body is "
                "visible in the clip."
            )
          else:
            telemetry, annotated_video_path = result
            st.success("Telemetry successfully generated!")
            with input_column:
              st.subheader("Pose-annotated video")
              st.video(annotated_video_path, format="video/mp4")
            with st.expander("View Extracted JSON Telemetry"):
              st.json(telemetry)

            with st.spinner(f"Consulting the {backend} badminton coach..."):
              consultation = CoachConsultation(
                  backend=backend,
                  model_name=(
                      gemini_model if backend == "Gemini" else ollama_model
                  ),
                  api_key=api_key or None,
                  base_url=ollama_base_url,
              )
              feedback = consultation.generate_feedback(video_path, telemetry)

            if not feedback:
              st.error("The selected model returned an empty response.")
            else:
              st.markdown("---")
              st.markdown(feedback)
        except Exception as error:
          st.error(f"Error during {backend} coaching analysis: {error}")