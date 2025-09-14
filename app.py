import streamlit as st
from openai import OpenAI
import tempfile
import re

# Initialize OpenAI client
client = OpenAI(api_key="paste your api key here ")

st.title("🧠 Early Cognitive Decline Detection (Prototype)")
st.write("Upload a speech sample to analyze for potential cognitive decline indicators.")

# Upload audio file
audio_file = st.file_uploader("Upload audio (mp3/wav)", type=["mp3", "wav"])

if audio_file:
    st.audio(audio_file)

    # Step 1: Save audio to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        tmp_file.write(audio_file.getbuffer())
        temp_audio_path = tmp_file.name

    # Step 2: Transcribe with Whisper
    with open(temp_audio_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f
        )

    st.subheader("📄 Transcribed Text")
    st.write(transcript.text)

    # Step 3: Analyze with ChatGPT
    prompt = f"""
    Analyze the following speech transcript for signs of early cognitive decline.

    Look for:
    - Repetition of words or phrases
    - Reduced vocabulary
    - Broken or incoherent sentences
    - Excessive pauses or fillers

    Provide:
    1. A **risk level**: Low, Medium, or High
    2. A **numerical risk score** between 0–100
    3. A **short explanation** (2–3 sentences)

    Transcript: {transcript.text}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    analysis = response.choices[0].message["content"]

    st.subheader("🧾 AI Analysis")
    st.write(analysis)

    # --- Extract risk score with regex (simple parsing) ---
    match = re.search(r"(\d{1,3})/100", analysis)
    if match:
        score = int(match.group(1))
        st.subheader("📊 Risk Score Visualization")

        # Show progress bar
        st.progress(score / 100)

        # Show numeric value as metric
        st.metric(label="Cognitive Decline Risk Score", value=f"{score}/100")
