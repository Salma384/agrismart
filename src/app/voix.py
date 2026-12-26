"""Transcription du micro, en local et gratuite (Whisper)."""

import streamlit as st


@st.cache_resource
def modele():
    from faster_whisper import WhisperModel

    return WhisperModel("base", device="cpu", compute_type="int8")


def transcrire(audio) -> str:
    segments, _ = modele().transcribe(audio, language="fr")
    return " ".join(s.text.strip() for s in segments)
