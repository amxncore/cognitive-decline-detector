import streamlit as st
from openai import OpenAI

# Initialize OpenAI client
client = OpenAI(api_key="YOUR_OPENAI_API_KEY")

st.title("🧠 Early Cognitive Decline Detection (Prototype)")
st.write("Upload a speech sample to analyze for potential cognitive decline indicators.")

# Upload audio file
audio_file = st.file_uploader("Upload audio (mp3/wav)", type=["mp3", "wav"])

if audio_file:
    st.audio(audio_file)

    # Step 1: Save audio temporarily
    with open("temp_audio.wav", "wb") as f:
        f.write(audio_file.getbuffer())

    # Step 2: Transcribe with Whisper
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=open("temp_audio.wav", "rb")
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
    Provide a risk level (Low, Medium, High) with a short explanation.

    Transcript: {transcript.text}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    analysis = response.choices[0].message.content

    st.subheader("🧾 AI Analysis")
    st.write(analysis)
