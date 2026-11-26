import os
import sys
import torch
import streamlit as st
from faster_whisper import WhisperModel


def _register_cuda_dll_paths():
    """Rejestruje katalogi DLL bibliotek NVIDIA (cuBLAS / cuDNN) w Windows dla CTranslate2."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    site_packages = [p for p in sys.path if "site-packages" in p]
    for sp in site_packages:
        for rel in (
            os.path.join("nvidia", "cublas", "bin"),
            os.path.join("nvidia", "cudnn", "bin"),
            os.path.join("torch", "lib"),
        ):
            dll_dir = os.path.join(sp, rel)
            if os.path.isdir(dll_dir):
                try:
                    os.add_dll_directory(dll_dir)
                except OSError:
                    pass


@st.cache_resource
def load_whisper_model():
    """Ładuje model Whisper na GPU (CUDA FP16) z bezpiecznym fallbackiem na CPU (INT8)."""
    if torch.cuda.is_available():
        _register_cuda_dll_paths()
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[Whisper] Ładowanie modelu 'medium' na GPU: {gpu_name} (CUDA, float16)")
        return WhisperModel(
            "medium",
            device="cuda",
            compute_type="float16",
            num_workers=1
        )

    print("[Whisper] CUDA niedostępne — fallback na CPU (int8)")
    return WhisperModel(
        "medium", 
        device="cpu", 
        compute_type="int8", 
        cpu_threads=8,
        num_workers=2
    )

def transcribe_full_audio(audio_path, model, custom_vocabulary=""):
    initial_prompt = custom_vocabulary.strip() if custom_vocabulary and custom_vocabulary.strip() else None

    segments, _ = model.transcribe(
        audio_path,
        language="pl",
        beam_size=1,
        temperature=0.0,
        best_of=1,
        vad_filter=True,
        initial_prompt=initial_prompt
    )

    transcript_segments = []
    for s in segments:
        text = s.text.strip()
        if text:
            try:
                start = float(s.start)
            except (TypeError, ValueError):
                start = 0.0
            try:
                end = float(s.end)
            except (TypeError, ValueError):
                end = 0.0

            transcript_segments.append({
                "start": start,
                "end": end,
                "text": text
            })

    return transcript_segments

def transcribe_chunk(audio_chunk_path, model, custom_vocabulary=""):
    """Zachowane dla kompatybilności wstecznej."""
    segments = transcribe_full_audio(audio_chunk_path, model, custom_vocabulary)
    return " ".join([s["text"] for s in segments])
