import sys
from unittest.mock import MagicMock, patch, mock_open
import matplotlib.figure
import numpy as np
import pytest

class DummyTensor:
    pass

mock_torch = MagicMock()
mock_torch.Tensor = DummyTensor 

sys.modules['torch'] = mock_torch
sys.modules['torch.nn'] = MagicMock()
sys.modules['torch.nn.functional'] = MagicMock()
sys.modules['torch.types'] = MagicMock()
sys.modules['torch.fft'] = MagicMock()

sys.modules['torchvision'] = MagicMock()


sys.modules['pyannote'] = MagicMock()
sys.modules['pyannote.audio'] = MagicMock()
sys.modules['faster_whisper'] = MagicMock()

from export_utils import (
    generate_txt_report,
    generate_pdf_report,
    clean_txt_summary,
    format_pdf_line,
    _get_labels,
    _register_polish_font,
)
from summarization import generate_summary
from visualization import plot_diarization_waveform, plot_speaker_share_pie_chart, get_speaker_colors
from diarization import diarize_audio, load_diarization_model, format_time
from audio_processing import prepare_dual_audio, fast_normalize, fast_compress_dynamic_range, bandpass_filter
from transcription import transcribe_full_audio, transcribe_chunk, load_whisper_model
from synchronization import build_synchronized_transcript, format_time as sync_format_time

# --- DANE TESTOWE (FIXTURES) ---

@pytest.fixture
def sample_transcript():
    return [
        {"start_str": "00:00", "end_str": "00:05", "speaker": "SPEAKER_00", "text": "Cześć, zaczynamy."},
        {"start_str": "00:05", "end_str": "00:10", "speaker": "SPEAKER_01", "text": "Jasne, przejdźmy do konkretów."}
    ]

@pytest.fixture
def sample_diarization():
    return [
        {"start": 0.0, "end": 5.0, "start_str": "00:00", "end_str": "00:05", "speaker": "SPEAKER_00"}
    ]

# --- 1. TESTY EKSPORTU ---

def test_txt_report_full(sample_transcript):
    result = generate_txt_report(
        transcript=sample_transcript, 
        summary="Notatka", 
        export_mode="Pełny raport (Podsumowanie + Transkrypcja)", 
        include_timestamps=True, 
        speaker_names={"SPEAKER_00": "Jan"}
    )
    assert "Notatka" in result
    assert "Jan: Cześć" in result
    assert "--- PODSUMOWANIE SPOTKANIA ---" in result

def test_txt_report_english_and_removes_markdown_asterisks(sample_transcript):
    summary_with_bold = "- **Zadanie 1:** Wykonać projekt.\n* **Całe zdanie w gwiazdkach.**"
    result = generate_txt_report(
        transcript=sample_transcript, 
        summary=summary_with_bold, 
        export_mode="Pełny raport (Podsumowanie + Transkrypcja)", 
        include_timestamps=True, 
        speaker_names={"SPEAKER_00": "John"},
        language="Angielski"
    )
    assert "MEETING REPORT (AI AUDIO)" in result
    assert "--- MEETING SUMMARY ---" in result
    assert "--- MEETING TRANSCRIPT ---" in result
    assert "**" not in result
    assert "- Zadanie 1: Wykonać projekt." in result
    assert "* Całe zdanie w gwiazdkach." in result

def test_clean_txt_summary_and_pdf_line():
    raw = "* **Jan Kowalski:** Przedstawił raport.\n- **Ustalono nowy termin.**"
    cleaned = clean_txt_summary(raw)
    assert "**" not in cleaned
    assert "* Jan Kowalski: Przedstawił raport." in cleaned
    assert "- Ustalono nowy termin." in cleaned
    
    line1 = format_pdf_line("* **Jan Kowalski:** Przedstawił raport.")
    assert "**" not in line1
    assert "<b>Jan Kowalski:</b>" in line1
    
    line2 = format_pdf_line("- **Ustalono nowy termin.**")
    assert "**" not in line2
    assert "Ustalono nowy termin." in line2

@patch('export_utils.SimpleDocTemplate')
def test_pdf_report_generation(mock_doc_template, sample_transcript):
    with patch('export_utils.io.BytesIO') as mock_bytes_io:
        mock_bytes_instance = MagicMock()
        mock_bytes_instance.getvalue.return_value = b"%PDF-1.4 mock bytes"
        mock_bytes_io.return_value = mock_bytes_instance
        
        result = generate_pdf_report(
            transcript=sample_transcript, 
            summary="Raport testowy", 
            export_mode="Pełny raport (Podsumowanie + Transkrypcja)", 
            include_timestamps=True, 
            speaker_names={},
            language="Polski"
        )
        assert result == b"%PDF-1.4 mock bytes"

@patch('export_utils.SimpleDocTemplate')
def test_pdf_report_generation_english(mock_doc_template, sample_transcript):
    with patch('export_utils.io.BytesIO') as mock_bytes_io:
        mock_bytes_instance = MagicMock()
        mock_bytes_instance.getvalue.return_value = b"%PDF-1.4 mock bytes"
        mock_bytes_io.return_value = mock_bytes_instance
        
        result = generate_pdf_report(
            transcript=sample_transcript, 
            summary="* **Task 1:** Complete project.\n- **All done.**", 
            export_mode="Pełny raport (Podsumowanie + Transkrypcja)", 
            include_timestamps=True, 
            speaker_names={},
            language="Angielski"
        )
        assert result == b"%PDF-1.4 mock bytes"

# --- 2. TESTY NOWEJ TRANSKRYPCJI (FASTER WHISPER) ---

def test_transcribe_full_audio_handles_faster_whisper():
    mock_model = MagicMock()
    mock_segment = MagicMock()
    mock_segment.start = 0.0
    mock_segment.end = 2.5
    mock_segment.text = " Test transkrypcji."
    
    mock_model.transcribe.return_value = ([mock_segment], None)
    
    result = transcribe_full_audio("dummy.wav", mock_model, custom_vocabulary="Słownik")
    
    assert len(result) == 1
    assert result[0] == {"start": 0.0, "end": 2.5, "text": "Test transkrypcji."}
    mock_model.transcribe.assert_called_once_with(
        "dummy.wav",
        language="pl",
        beam_size=1,
        temperature=0.0,
        best_of=1,
        vad_filter=True,
        word_timestamps=True,
        initial_prompt="Słownik"
    )

def test_transcribe_chunk_backward_compatibility():
    mock_model = MagicMock()
    mock_segment = MagicMock()
    mock_segment.start = 0.0
    mock_segment.end = 1.0
    mock_segment.text = " Test transkrypcji."
    
    mock_model.transcribe.return_value = ([mock_segment], None)
    
    result = transcribe_chunk("dummy_chunk.wav", mock_model, custom_vocabulary="Słownik")
    assert result == "Test transkrypcji."

# --- 3. TESTY LLM ---

@patch('summarization.Groq') 
def test_generate_summary_api_call(mock_groq_class, sample_transcript):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = "Sukces."
    mock_groq_class.return_value = mock_client
    
    result = generate_summary(sample_transcript, "Biznesowy", "", "Polski")
    assert result == "Sukces."

@patch('summarization.Groq') 
def test_generate_summary_english_and_long_audio(mock_groq_class):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = "Success in English."
    mock_groq_class.return_value = mock_client
    
    long_script = [
        {"start_str": "00:00", "end_str": "00:10", "speaker": "SPEAKER_00", "text": "Detailed discussion " * 30}
        for _ in range(20)
    ]
    result = generate_summary(long_script, "Biznesowy", "Focus on ROI", "Angielski")
    assert result == "Success in English."
    call_args = mock_client.chat.completions.create.call_args[1]
    system_content = call_args["messages"][0]["content"]
    assert "EXTENSIVE & HIGHLY DETAILED SUMMARY REQUIRED" in system_content
    assert "SPECIAL USER INSTRUCTIONS" in system_content

# --- 4. TESTY WIZUALIZACJI ---

@patch('visualization.sf.read', return_value=(np.zeros((100, 2)), 16000))
def test_plot_waveform_returns_figure(mock_sf_read, sample_diarization):
    fig = plot_diarization_waveform("dummy.wav", sample_diarization)
    assert isinstance(fig, matplotlib.figure.Figure)

def test_plot_pie_chart_returns_figure(sample_diarization):
    fig = plot_speaker_share_pie_chart(sample_diarization)
    assert isinstance(fig, matplotlib.figure.Figure)

# --- 5. TESTY DIARYZACJI ---

@patch('diarization.sf.read', return_value=(np.random.uniform(-0.5, 0.5, 16000 * 70).astype(np.float32), 16000))
def test_diarize_audio_logic(mock_sf_read):
    mock_pipeline = MagicMock()
    class MockSegment:
        def __init__(self, start, end):
            self.start = start
            self.end = end
    
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = [
        (MockSegment(0.0, 65.5), None, "SPEAKER_00")
    ]
    
    result = diarize_audio("dummy.wav", mock_pipeline, num_speakers=1)
    
    assert len(result) == 1
    assert result[0]["end_str"] == "01:05"

# --- 6. TESTY PRZETWARZANIA AUDIO ---

@patch('audio_processing.compress_dynamic_range') 
@patch('audio_processing.nr.reduce_noise', return_value=np.zeros(100))
@patch('audio_processing.sf.write')
@patch('builtins.open', new_callable=mock_open)
@patch('audio_processing.AudioSegment')
def test_prepare_dual_audio_valid_file(mock_audio_segment, mock_file, mock_sf_write, mock_nr, mock_compress):
    mock_audio_instance = MagicMock()
    mock_audio_segment.from_file.return_value = mock_audio_instance
    mock_compress.return_value = mock_audio_instance
    
    mock_uploaded_file = MagicMock()
    mock_uploaded_file.name = "test.mp3"
    mock_uploaded_file.getbuffer.return_value = b"bytes"
    
    diar_path, trans_path = prepare_dual_audio(mock_uploaded_file)
    assert mock_audio_segment.from_file.called
    assert mock_sf_write.called

# --- 7. TESTY SYNCHRONIZACJI (LATE FUSION) ---

def test_build_synchronized_transcript(sample_diarization):
    mock_whisper = MagicMock()
    mock_segment = MagicMock()
    mock_segment.start = 0.5
    mock_segment.end = 4.0
    mock_segment.text = " Cześć, zaczynamy."
    mock_whisper.transcribe.return_value = ([mock_segment], None)

    result = build_synchronized_transcript("dummy.wav", sample_diarization, mock_whisper, "")
    
    assert len(result) == 1
    assert result[0]["speaker"] == "SPEAKER_00"
    assert "Cześć" in result[0]["text"]
    assert result[0]["start_str"] == "00:00"
    assert result[0]["end_str"] == "00:04"

def test_build_synchronized_transcript_merges_same_speaker():
    diarization_data = [
        {"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"}
    ]
    mock_whisper = MagicMock()
    seg1 = MagicMock()
    seg1.start = 0.0
    seg1.end = 3.0
    seg1.text = " Pierwsze zdanie."
    
    seg2 = MagicMock()
    seg2.start = 3.5
    seg2.end = 7.0
    seg2.text = " Drugie zdanie."
    
    mock_whisper.transcribe.return_value = ([seg1, seg2], None)
    
    result = build_synchronized_transcript("dummy.wav", diarization_data, mock_whisper, "")
    
    assert len(result) == 1
    assert result[0]["speaker"] == "SPEAKER_00"
    assert result[0]["text"] == "Pierwsze zdanie. Drugie zdanie."
    assert result[0]["start_str"] == "00:00"
    assert result[0]["end_str"] == "00:07"

def test_build_synchronized_transcript_multiple_speakers():
    diarization_data = [
        {"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"},
        {"start": 5.1, "end": 10.0, "speaker": "SPEAKER_01"}
    ]
    mock_whisper = MagicMock()
    seg1 = MagicMock()
    seg1.start = 0.0
    seg1.end = 4.5
    seg1.text = " Dzień dobry wszystkim."
    
    seg2 = MagicMock()
    seg2.start = 5.5
    seg2.end = 8.0
    seg2.text = " Witam serdecznie."
    
    mock_whisper.transcribe.return_value = ([seg1, seg2], None)
    
    result = build_synchronized_transcript("dummy.wav", diarization_data, mock_whisper, "")
    
    assert len(result) == 2
    assert result[0]["speaker"] == "SPEAKER_00"
    assert result[0]["text"] == "Dzień dobry wszystkim."
    assert result[1]["speaker"] == "SPEAKER_01"
    assert result[1]["text"] == "Witam serdecznie."

# --- 8. TESTY DSP I PRZETWARZANIA AUDIO (EDGE CASES) ---

def test_fast_normalize_empty_and_zeros():
    empty_res = fast_normalize(np.array([]))
    assert len(empty_res) == 0
    zeros_res = fast_normalize(np.zeros(5))
    assert np.all(zeros_res == 0)
    norm = fast_normalize(np.array([-2.0, 1.0, 0.5]))
    np.testing.assert_allclose(norm, [-1.0, 0.5, 0.25])

def test_fast_compress_dynamic_range():
    arr = np.array([-1.0, 0.0, 1.0])
    comp = fast_compress_dynamic_range(arr, ratio=2.0)
    assert np.max(np.abs(comp)) <= 1.0
    assert comp[1] == 0.0

def test_bandpass_filter():
    fs = 16000
    t = np.linspace(0, 0.05, int(fs * 0.05), endpoint=False)
    sig = np.sin(2 * np.pi * 500 * t)
    filtered = bandpass_filter(sig, lowcut=80.0, highcut=7500.0, fs=fs)
    assert len(filtered) == len(sig)

# --- 9. ROZSZERZONE TESTY DIARYZACJI ---

def test_format_time_diarization():
    assert format_time(0) == "00:00"
    assert format_time(65) == "01:05"
    assert format_time(3665) == "61:05"

def test_load_diarization_model_missing_token():
    with patch.dict('os.environ', {}, clear=True), patch('streamlit.error') as mock_err:
        res = load_diarization_model.__wrapped__()
        assert res is None
        assert mock_err.called

def test_load_diarization_model_success():
    with patch.dict('os.environ', {'HF_TOKEN': 'mock_token'}), patch('diarization.Pipeline.from_pretrained') as mock_factory:
        mock_pipe = MagicMock()
        mock_pipe.parameters.return_value = {
            'clustering': {'threshold': 0.5, 'min_cluster_size': 10},
            'segmentation': {'min_duration_off': 0.5}
        }
        mock_factory.return_value = mock_pipe
        res = load_diarization_model.__wrapped__()
        assert res is not None
        assert mock_pipe.segmentation_step == 0.20
        assert mock_pipe.parameters.return_value['clustering']['threshold'] == 0.68
        assert mock_pipe.parameters.return_value['clustering']['min_cluster_size'] == 6

def test_diarize_audio_empty_result():
    mock_pipeline = MagicMock()
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = []
    with patch('diarization.sf.read', return_value=(np.zeros(16000, dtype=np.float32), 16000)):
        res = diarize_audio("dummy.wav", mock_pipeline)
        assert res == []

def test_diarize_audio_stereo_to_mono():
    mock_pipeline = MagicMock()
    class MockSeg:
        def __init__(self, s, e):
            self.start = s
            self.end = e
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = [
        (MockSeg(0.0, 1.0), None, "SPK")
    ]
    with patch('diarization.sf.read', return_value=(np.zeros((16000, 2), dtype=np.float32), 16000)):
        res = diarize_audio("dummy.wav", mock_pipeline)
        assert len(res) == 1
        assert res[0]["speaker"] == "SPEAKER_00"

def test_diarize_audio_gap_bridging_peak_closer_to_prev():
    sr = 16000
    audio = np.zeros(sr * 4, dtype=np.float32)
    audio[int(1.2 * sr):int(1.3 * sr)] = 0.2
    class MockSeg:
        def __init__(self, s, e):
            self.start = s
            self.end = e
    mock_pipeline = MagicMock()
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = [
        (MockSeg(0.0, 1.0), None, 'A'),
        (MockSeg(2.0, 3.0), None, 'B')
    ]
    with patch('diarization.sf.read', return_value=(audio, sr)):
        res = diarize_audio("dummy.wav", mock_pipeline)
        assert len(res) == 2
        assert res[0]["end"] > 1.2

def test_diarize_audio_gap_bridging_peak_closer_to_next():
    sr = 16000
    audio = np.zeros(sr * 4, dtype=np.float32)
    audio[int(1.7 * sr):int(1.8 * sr)] = 0.2
    class MockSeg:
        def __init__(self, s, e):
            self.start = s
            self.end = e
    mock_pipeline = MagicMock()
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = [
        (MockSeg(0.0, 1.0), None, 'A'),
        (MockSeg(2.0, 3.0), None, 'B')
    ]
    with patch('diarization.sf.read', return_value=(audio, sr)):
        res = diarize_audio("dummy.wav", mock_pipeline)
        assert len(res) == 2
        assert res[1]["start"] < 2.0

def test_diarize_audio_gap_low_energy_no_bridging():
    sr = 16000
    audio = np.zeros(sr * 4, dtype=np.float32)
    class MockSeg:
        def __init__(self, s, e):
            self.start = s
            self.end = e
    mock_pipeline = MagicMock()
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = [
        (MockSeg(0.0, 1.0), None, 'A'),
        (MockSeg(2.0, 3.0), None, 'B')
    ]
    with patch('diarization.sf.read', return_value=(audio, sr)):
        res = diarize_audio("dummy.wav", mock_pipeline)
        assert res[0]["end"] == 1.0
        assert res[1]["start"] == 2.0

# --- 10. ROZSZERZONE TESTY TRANSKRYPCJI ---

def test_load_whisper_model():
    with patch('transcription.WhisperModel') as mock_wm:
        res = load_whisper_model.__wrapped__()
        assert res == mock_wm.return_value
        mock_wm.assert_called_once_with(
            "medium",
            device="cpu",
            compute_type="int8",
            cpu_threads=8,
            num_workers=2
        )

def test_transcribe_full_audio_invalid_timestamps_fallback():
    mock_model = MagicMock()
    mock_seg = MagicMock()
    mock_seg.start = "invalid_start"
    mock_seg.end = None
    mock_seg.text = "Poprawny tekst."
    mock_model.transcribe.return_value = ([mock_seg], None)
    res = transcribe_full_audio("dummy.wav", mock_model)
    assert len(res) == 1
    assert res[0]["start"] == 0.0
    assert res[0]["end"] == 0.0

def test_transcribe_full_audio_skips_empty_text():
    mock_model = MagicMock()
    s1 = MagicMock(); s1.start, s1.end, s1.text = 0.0, 1.0, "   "
    s2 = MagicMock(); s2.start, s2.end, s2.text = 1.0, 2.0, ""
    s3 = MagicMock(); s3.start, s3.end, s3.text = 2.0, 3.0, "Wypowiedź"
    mock_model.transcribe.return_value = ([s1, s2, s3], None)
    res = transcribe_full_audio("dummy.wav", mock_model)
    assert len(res) == 1
    assert res[0]["text"] == "Wypowiedź"

# --- 11. ROZSZERZONE TESTY SYNCHRONIZACJI (LATE FUSION) ---

def test_build_synchronized_transcript_empty_whisper():
    mock_whisper = MagicMock()
    mock_whisper.transcribe.return_value = ([], None)
    res = build_synchronized_transcript("dummy.wav", [{"start": 0, "end": 1, "speaker": "A"}], mock_whisper)
    assert res == []

def test_build_synchronized_transcript_empty_diarization_fallback():
    mock_whisper = MagicMock()
    s = MagicMock(); s.start, s.end, s.text = 0.0, 2.0, "Tekst bez klastrów."
    mock_whisper.transcribe.return_value = ([s], None)
    res = build_synchronized_transcript("dummy.wav", [], mock_whisper)
    assert len(res) == 1
    assert res[0]["speaker"] == "SPEAKER_00"

def test_build_synchronized_transcript_no_direct_overlap_fallback_nearest():
    diarization = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]
    mock_whisper = MagicMock()
    s = MagicMock(); s.start, s.end, s.text = 5.0, 7.0, "Tekst w pauzie."
    mock_whisper.transcribe.return_value = ([s], None)
    res = build_synchronized_transcript("dummy.wav", diarization, mock_whisper)
    assert len(res) == 1
    assert res[0]["speaker"] == "SPEAKER_00"

def test_build_synchronized_transcript_gap_exceeds_max_gap():
    diarization = [{"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"}]
    mock_whisper = MagicMock()
    s1 = MagicMock(); s1.start, s1.end, s1.text = 0.0, 1.0, "Część pierwsza."
    s2 = MagicMock(); s2.start, s2.end, s2.text = 5.0, 6.0, "Część druga."
    mock_whisper.transcribe.return_value = ([s1, s2], None)
    res = build_synchronized_transcript("dummy.wav", diarization, mock_whisper, max_gap=2.0)
    assert len(res) == 2

# --- 12. ROZSZERZONE TESTY LLM I PODSUMOWAŃ ---

def test_generate_summary_missing_api_key():
    with patch.dict('os.environ', {}, clear=True), patch('summarization.st.error') as mock_err:
        res = generate_summary([{"start_str": "00:00", "end_str": "00:05", "speaker": "A", "text": "Tekst"}])
        assert res is None
        assert mock_err.called

@patch('summarization.Groq')
def test_generate_summary_empty_api_result(mock_groq_class):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = "   "
    mock_groq_class.return_value = mock_client
    with patch.dict('os.environ', {'GROQ_API_KEY': 'mock_key'}), patch('summarization.st.error') as mock_err:
        res = generate_summary([{"start_str": "00:00", "end_str": "00:05", "speaker": "A", "text": "Tekst"}])
        assert res is None
        assert mock_err.called

@patch('summarization.Groq')
def test_generate_summary_api_exception(mock_groq_class):
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = RuntimeError("Błąd połączenia")
    mock_groq_class.return_value = mock_client
    with patch.dict('os.environ', {'GROQ_API_KEY': 'mock_key'}), patch('summarization.st.error') as mock_err:
        res = generate_summary([{"start_str": "00:00", "end_str": "00:05", "speaker": "A", "text": "Tekst"}])
        assert res is None
        assert mock_err.called

@patch('summarization.Groq')
def test_generate_summary_styles_and_instructions_polish(mock_groq_class):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = "Sukces"
    mock_groq_class.return_value = mock_client
    with patch.dict('os.environ', {'GROQ_API_KEY': 'mock_key'}):
        script = [{"start_str": "00:00", "end_str": "00:05", "speaker": "A", "text": "Krótka notatka."}]
        generate_summary(script, summary_style="Naukowy / Akademicki", language="Polski")
        prompt1 = mock_client.chat.completions.create.call_args[1]["messages"][0]["content"]
        assert "problem badawczy" in prompt1.lower()

        generate_summary(script, summary_style="Luźna notatka (Casual)", language="Polski")
        prompt2 = mock_client.chat.completions.create.call_args[1]["messages"][0]["content"]
        assert "o czym dokładnie rozmawiano" in prompt2.lower()

        generate_summary(script, custom_instructions="Priorytet: Budżet", language="Polski")
        prompt3 = mock_client.chat.completions.create.call_args[1]["messages"][0]["content"]
        assert "Priorytet: Budżet" in prompt3

@patch('summarization.Groq')
def test_generate_summary_styles_english(mock_groq_class):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = "Success"
    mock_groq_class.return_value = mock_client
    with patch.dict('os.environ', {'GROQ_API_KEY': 'mock_key'}):
        script = [{"start_str": "00:00", "end_str": "00:05", "speaker": "A", "text": "Short note."}]
        generate_summary(script, summary_style="Naukowy / Akademicki", language="Angielski")
        prompt1 = mock_client.chat.completions.create.call_args[1]["messages"][0]["content"]
        assert "Research Problem" in prompt1

        generate_summary(script, summary_style="Luźna notatka (Casual)", language="Angielski")
        prompt2 = mock_client.chat.completions.create.call_args[1]["messages"][0]["content"]
        assert "What Was Discussed" in prompt2

# --- 13. ROZSZERZONE TESTY EKSPORTU I WIZUALIZACJI ---

def test_get_labels():
    assert _get_labels("Polski")["txt_title"] == "RAPORT ZE SPOTKANIA (AI AUDIO)"
    assert _get_labels("Angielski")["txt_title"] == "MEETING REPORT (AI AUDIO)"
    assert _get_labels("en")["txt_title"] == "MEETING REPORT (AI AUDIO)"
    assert _get_labels(None)["txt_title"] == "RAPORT ZE SPOTKANIA (AI AUDIO)"

def test_generate_txt_report_modes(sample_transcript):
    res_sum = generate_txt_report(sample_transcript, "Notatka", export_mode="Tylko podsumowanie")
    assert "Notatka" in res_sum
    assert "--- TRANSKRYPCJA ROZMOWY ---" not in res_sum

    res_trans = generate_txt_report(sample_transcript, "Notatka", export_mode="Tylko transkrypcja")
    assert "--- PODSUMOWANIE SPOTKANIA ---" not in res_trans
    assert "SPEAKER_00: Cześć, zaczynamy." in res_trans

    res_notime = generate_txt_report(sample_transcript, "Notatka", include_timestamps=False)
    assert "[00:00 - 00:05]" not in res_notime

def test_clean_txt_summary_comprehensive():
    assert clean_txt_summary("") == ""
    assert clean_txt_summary("### Nagłówek") == "Nagłówek"
    assert clean_txt_summary("1. **Punkt 1**") == "1. Punkt 1"
    assert clean_txt_summary("- __Podkreślenie__") == "- Podkreślenie"

def test_format_pdf_line_comprehensive():
    assert format_pdf_line("") == ""
    assert format_pdf_line("   ") == ""
    assert format_pdf_line("# Nagłówek") == "<b>Nagłówek</b>"
    assert format_pdf_line("A & B < C > D") == "A &amp; B &lt; C &gt; D"
    assert format_pdf_line("**Ważne:** Treść") == "<b>Ważne:</b> Treść"

@patch('export_utils.SimpleDocTemplate')
def test_generate_pdf_report_modes(mock_doc, sample_transcript):
    with patch('export_utils.io.BytesIO') as mock_bio:
        mock_bio.return_value.getvalue.return_value = b"%PDF"
        res1 = generate_pdf_report(sample_transcript, "Notatka", export_mode="Tylko podsumowanie")
        assert res1 == b"%PDF"
        res2 = generate_pdf_report(sample_transcript, "Notatka", export_mode="Tylko transkrypcja")
        assert res2 == b"%PDF"
        res3 = generate_pdf_report(sample_transcript, "Notatka", include_timestamps=False)
        assert res3 == b"%PDF"

def test_get_speaker_colors_many_speakers():
    speakers = [{"speaker": f"SPK_{i}"} for i in range(10)]
    colors = get_speaker_colors(speakers)
    assert len(colors) == 10
    assert colors["SPK_0"] == colors["SPK_6"]

@patch('visualization.sf.read', return_value=(np.zeros((100, 2)), 16000))
def test_plot_diarization_waveform_stereo(mock_sf_read):
    fig = plot_diarization_waveform("dummy.wav", [{"start": 0, "end": 1, "speaker": "SPK"}])
    assert isinstance(fig, matplotlib.figure.Figure)

# --- 14. DODATKOWE TESTY DSP I AUDIO PROCESSING ---

def test_fast_compress_dynamic_range_zeros():
    zeros = np.zeros(10, dtype=np.float32)
    res = fast_compress_dynamic_range(zeros, ratio=2.0)
    assert np.all(res == 0.0)

def test_fast_compress_dynamic_range_boosts_quiet_signal():
    arr = np.array([0.1, 1.0], dtype=np.float32)
    comp = fast_compress_dynamic_range(arr, ratio=2.0)
    assert comp[0] / comp[1] > arr[0] / arr[1]

def test_bandpass_filter_attenuates_low_frequency_rumble():
    fs = 16000
    t = np.linspace(0, 0.5, int(fs * 0.5), endpoint=False)
    low_rumble = np.sin(2 * np.pi * 20 * t)
    speech_band = np.sin(2 * np.pi * 1000 * t)
    filtered_low = bandpass_filter(low_rumble, lowcut=80.0, highcut=7500.0, fs=fs)
    filtered_speech = bandpass_filter(speech_band, lowcut=80.0, highcut=7500.0, fs=fs)
    assert np.sqrt(np.mean(filtered_low ** 2)) < 0.1 * np.sqrt(np.mean(low_rumble ** 2))
    assert np.sqrt(np.mean(filtered_speech ** 2)) > 0.85 * np.sqrt(np.mean(speech_band ** 2))

@patch('audio_processing.nr.reduce_noise', side_effect=lambda y, sr, prop_decrease, stationary, n_jobs: y)
@patch('audio_processing.sf.write')
@patch('builtins.open', new_callable=mock_open)
@patch('audio_processing.AudioSegment')
def test_prepare_dual_audio_dual_track_parameters(mock_audio_segment, mock_file, mock_sf_write, mock_nr):
    mock_seg = MagicMock()
    mock_seg.set_channels.return_value = mock_seg
    mock_seg.set_frame_rate.return_value = mock_seg
    mock_seg.get_array_of_samples.return_value = [1000, -1000] * 100
    mock_audio_segment.from_file.return_value = mock_seg

    mock_uploaded = MagicMock()
    mock_uploaded.name = "spotkanie.wav"
    mock_uploaded.getbuffer.return_value = b"RIFF"

    diar_path, trans_path = prepare_dual_audio(mock_uploaded)
    assert diar_path.endswith("for_diarization.wav")
    assert trans_path.endswith("for_transcription.wav")
    assert mock_sf_write.call_count == 2
    assert mock_nr.call_count == 2
    assert mock_nr.call_args_list[0].kwargs["prop_decrease"] == 0.6
    assert mock_nr.call_args_list[1].kwargs["prop_decrease"] == 0.8

# --- 15. DODATKOWE TESTY DIARYZACJI ---

def test_diarize_audio_merges_same_speaker_small_gap():
    class MockSeg:
        def __init__(self, s, e):
            self.start = s
            self.end = e
    mock_pipeline = MagicMock()
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = [
        (MockSeg(0.0, 2.0), None, "A"),
        (MockSeg(3.2, 5.0), None, "A"),
    ]
    with patch('diarization.sf.read', return_value=(np.zeros(16000 * 6, dtype=np.float32), 16000)):
        res = diarize_audio("dummy.wav", mock_pipeline)
        assert len(res) == 1
        assert res[0]["start"] == 0.0
        assert res[0]["end"] == 5.0

def test_diarize_audio_does_not_merge_large_gap():
    class MockSeg:
        def __init__(self, s, e):
            self.start = s
            self.end = e
    mock_pipeline = MagicMock()
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = [
        (MockSeg(0.0, 2.0), None, "A"),
        (MockSeg(4.5, 6.0), None, "A"),
    ]
    with patch('diarization.sf.read', return_value=(np.zeros(16000 * 7, dtype=np.float32), 16000)):
        res = diarize_audio("dummy.wav", mock_pipeline)
        assert len(res) == 2

def test_diarize_audio_remaps_speakers_chronologically():
    class MockSeg:
        def __init__(self, s, e):
            self.start = s
            self.end = e
    mock_pipeline = MagicMock()
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = [
        (MockSeg(0.0, 2.0), None, "SPK_Z"),
        (MockSeg(2.5, 4.0), None, "SPK_A"),
        (MockSeg(4.5, 6.0), None, "SPK_Z"),
        (MockSeg(6.5, 8.0), None, "SPK_M"),
    ]
    with patch('diarization.sf.read', return_value=(np.zeros(16000 * 9, dtype=np.float32), 16000)):
        res = diarize_audio("dummy.wav", mock_pipeline)
        assert [r["speaker"] for r in res] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_02"]

def test_diarize_audio_auto_speakers_passes_min_and_max():
    mock_pipeline = MagicMock()
    mock_pipeline.return_value.speaker_diarization.itertracks.return_value = []
    with patch('diarization.sf.read', return_value=(np.zeros(16000, dtype=np.float32), 16000)):
        diarize_audio("dummy.wav", mock_pipeline, num_speakers=None, min_speakers=2, max_speakers=6)
        call_kwargs = mock_pipeline.call_args.kwargs
        assert call_kwargs["min_speakers"] == 2
        assert call_kwargs["max_speakers"] == 6

def test_load_diarization_model_handles_tuning_exceptions():
    with patch.dict('os.environ', {'HF_TOKEN': 'mock_token'}), patch('diarization.Pipeline.from_pretrained') as mock_factory:
        mock_pipe = MagicMock()
        mock_pipe.parameters.side_effect = RuntimeError("Nieobsługiwane parametry")
        mock_factory.return_value = mock_pipe
        res = load_diarization_model.__wrapped__()
        assert res is mock_pipe

# --- 16. DODATKOWE TESTY TRANSKRYPCJI ---

def test_transcribe_full_audio_whitespace_vocabulary_passes_none():
    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([], None)
    transcribe_full_audio("dummy.wav", mock_model, custom_vocabulary="   ")
    assert mock_model.transcribe.call_args.kwargs["initial_prompt"] is None

def test_transcribe_full_audio_preserves_multiple_segments_order():
    mock_model = MagicMock()
    s1 = MagicMock(); s1.start, s1.end, s1.text = 0.0, 1.5, " Pierwszy."
    s2 = MagicMock(); s2.start, s2.end, s2.text = 1.6, 3.2, " Drugi."
    s3 = MagicMock(); s3.start, s3.end, s3.text = 3.5, 5.0, " Trzeci."
    mock_model.transcribe.return_value = ([s1, s2, s3], None)
    res = transcribe_full_audio("dummy.wav", mock_model)
    assert [r["text"] for r in res] == ["Pierwszy.", "Drugi.", "Trzeci."]
    assert res[2]["end"] == 5.0

def test_transcribe_chunk_empty_returns_empty_string():
    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([], None)
    assert transcribe_chunk("empty.wav", mock_model) == ""

# --- 17. DODATKOWE TESTY SYNCHRONIZACJI (LATE FUSION) ---

def test_sync_format_time():
    assert sync_format_time(0) == "00:00"
    assert sync_format_time(59) == "00:59"
    assert sync_format_time(60) == "01:00"
    assert sync_format_time(125.9) == "02:05"

def test_build_synchronized_transcript_selects_maximum_overlap():
    diarization = [
        {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
        {"start": 3.0, "end": 7.0, "speaker": "SPEAKER_01"},
    ]
    mock_whisper = MagicMock()
    seg = MagicMock(); seg.start, seg.end, seg.text = 2.0, 6.0, " Wypowiedź dominująca."
    mock_whisper.transcribe.return_value = ([seg], None)
    res = build_synchronized_transcript("dummy.wav", diarization, mock_whisper)
    assert len(res) == 1
    assert res[0]["speaker"] == "SPEAKER_01"

def test_build_synchronized_transcript_all_whitespace_text():
    mock_whisper = MagicMock()
    s1 = MagicMock(); s1.start, s1.end, s1.text = 0.0, 1.0, "   "
    mock_whisper.transcribe.return_value = ([s1], None)
    res = build_synchronized_transcript("dummy.wav", [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}], mock_whisper)
    assert res == []

def test_build_synchronized_transcript_fallback_picks_closer_speaker():
    diarization = [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
        {"start": 8.0, "end": 10.0, "speaker": "SPEAKER_01"},
    ]
    mock_whisper = MagicMock()
    seg = MagicMock(); seg.start, seg.end, seg.text = 6.5, 7.5, " Krótkie wtrącenie."
    mock_whisper.transcribe.return_value = ([seg], None)
    res = build_synchronized_transcript("dummy.wav", diarization, mock_whisper)
    assert len(res) == 1
    assert res[0]["speaker"] == "SPEAKER_01"

# --- 18. DODATKOWE TESTY LLM ---

@patch('summarization.Groq')
def test_generate_summary_unknown_style_fallback_pl_and_en(mock_groq_class):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = "OK"
    mock_groq_class.return_value = mock_client
    script = [{"start_str": "00:00", "end_str": "00:05", "speaker": "SPEAKER_00", "text": "Test."}]
    with patch.dict('os.environ', {'GROQ_API_KEY': 'mock_key'}):
        assert generate_summary(script, summary_style="InnyStyl", language="Polski") == "OK"
        pl_prompt = mock_client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        assert "profesjonalnym asystentem" in pl_prompt.lower()

        assert generate_summary(script, summary_style="OtherStyle", language="Angielski") == "OK"
        en_prompt = mock_client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        assert "professional assistant" in en_prompt.lower()

@patch('summarization.Groq')
def test_generate_summary_verifies_model_and_hyperparameters(mock_groq_class, sample_transcript):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = "Raport"
    mock_groq_class.return_value = mock_client
    with patch.dict('os.environ', {'GROQ_API_KEY': 'mock_key'}):
        generate_summary(sample_transcript, "Biznesowy", "", "Polski")
        kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "openai/gpt-oss-20b"
        assert kwargs["temperature"] == 0.4
        assert kwargs["max_tokens"] == 4096
        assert "[00:00 - 00:05] SPEAKER_00: Cześć, zaczynamy." in kwargs["messages"][1]["content"]

@patch('summarization.Groq')
def test_generate_summary_none_api_result(mock_groq_class, sample_transcript):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = None
    mock_groq_class.return_value = mock_client
    with patch.dict('os.environ', {'GROQ_API_KEY': 'mock_key'}), patch('summarization.st.error') as mock_err:
        res = generate_summary(sample_transcript)
        assert res is None
        assert mock_err.called

# --- 19. DODATKOWE TESTY EKSPORTU I WIZUALIZACJI ---

def test_register_polish_font_fallback_when_missing():
    with patch('export_utils.os.path.exists', return_value=False):
        assert _register_polish_font() == ("Helvetica", "Helvetica-Bold")

def test_register_polish_font_registers_arial_when_present():
    with patch('export_utils.os.path.exists', return_value=True), \
         patch('export_utils.pdfmetrics.registerFont') as mock_reg, \
         patch('export_utils.TTFont') as mock_ttf:
        assert _register_polish_font() == ("ArialPL", "ArialPL-Bold")
        assert mock_reg.call_count == 2
        assert mock_ttf.call_count == 2

def test_generate_txt_report_missing_summary_and_transcript():
    res_pl = generate_txt_report(transcript=None, summary=None, language="Polski")
    assert "(Brak wygenerowanego podsumowania)" in res_pl
    assert "(Brak transkrypcji)" in res_pl

    res_en = generate_txt_report(transcript=None, summary=None, language="Angielski")
    assert "(No summary generated)" in res_en
    assert "(No transcript available)" in res_en

@patch('export_utils.SimpleDocTemplate')
def test_generate_pdf_report_escapes_xml_and_ignores_blank_speaker_names(mock_doc):
    transcript = [
        {"start_str": "00:00", "end_str": "00:03", "speaker": "SPEAKER_00", "text": "A & B < C > D"}
    ]
    with patch('export_utils.io.BytesIO') as mock_bio, patch('export_utils.Paragraph') as mock_para:
        mock_bio.return_value.getvalue.return_value = b"%PDF"
        res = generate_pdf_report(
            transcript=transcript,
            summary=None,
            export_mode="Pełny raport (Podsumowanie + Transkrypcja)",
            speaker_names={"SPEAKER_00": "   "},
            language="Polski"
        )
        assert res == b"%PDF"
        rendered_texts = [call.args[0] for call in mock_para.call_args_list]
        assert any("SPEAKER_00:" in t and "A &amp; B &lt; C &gt; D" in t for t in rendered_texts)

def test_plot_speaker_share_pie_chart_aggregates_speaker_durations():
    diarization = [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
        {"start": 2.0, "end": 7.0, "speaker": "SPEAKER_01"},
        {"start": 7.0, "end": 10.0, "speaker": "SPEAKER_00"},
    ]
    fig = plot_speaker_share_pie_chart(diarization)
    ax = fig.axes[0]
    pct_texts = [t.get_text() for t in ax.texts if "%" in t.get_text()]
    assert pct_texts == ["50.0%", "50.0%"]

# --- 20. TESTY WORD TIMESTAMPS I MOWY RÓWNOLEGŁEJ ---

def test_transcribe_full_audio_extracts_word_timestamps():
    mock_model = MagicMock()
    w1 = MagicMock(); w1.start, w1.end, w1.word = 0.0, 0.5, " Cześć,"
    w2 = MagicMock(); w2.start, w2.end, w2.word = 0.6, 1.1, " zaczynamy."
    w_empty = MagicMock(); w_empty.start, w_empty.end, w_empty.word = 1.1, 1.2, "  "
    w_bad = MagicMock(); w_bad.start, w_bad.end, w_bad.word = "bad", None, " OK"
    seg = MagicMock()
    seg.words = [w1, w2, w_empty, w_bad]
    mock_model.transcribe.return_value = ([seg], None)

    res = transcribe_full_audio("dummy.wav", mock_model)
    assert len(res) == 3
    assert res[0] == {"start": 0.0, "end": 0.5, "text": "Cześć,"}
    assert res[1] == {"start": 0.6, "end": 1.1, "text": "zaczynamy."}
    assert res[2] == {"start": 0.0, "end": 0.0, "text": "OK"}

def test_build_synchronized_transcript_word_level_catches_short_interjection():
    diarization = [
        {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
        {"start": 3.0, "end": 4.2, "speaker": "SPEAKER_01"},
        {"start": 4.2, "end": 7.0, "speaker": "SPEAKER_00"},
    ]
    mock_whisper = MagicMock()
    w1 = MagicMock(); w1.start, w1.end, w1.word = 0.5, 1.5, " Zrobimy"
    w2 = MagicMock(); w2.start, w2.end, w2.word = 1.6, 2.8, " to jutro?"
    w3 = MagicMock(); w3.start, w3.end, w3.word = 3.1, 3.5, " Tak,"
    w4 = MagicMock(); w4.start, w4.end, w4.word = 3.6, 4.1, " jasne."
    w5 = MagicMock(); w5.start, w5.end, w5.word = 4.5, 6.0, " Świetnie."
    seg = MagicMock()
    seg.words = [w1, w2, w3, w4, w5]
    mock_whisper.transcribe.return_value = ([seg], None)

    res = build_synchronized_transcript("dummy.wav", diarization, mock_whisper)
    assert len(res) == 3
    assert res[0]["speaker"] == "SPEAKER_00"
    assert res[0]["text"] == "Zrobimy to jutro?"
    assert res[1]["speaker"] == "SPEAKER_01"
    assert res[1]["text"] == "Tak, jasne."
    assert res[2]["speaker"] == "SPEAKER_00"
    assert res[2]["text"] == "Świetnie."

def test_build_synchronized_transcript_marks_parallel_speech():
    diarization = [
        {"start": 0.0, "end": 6.0, "speaker": "SPEAKER_00"},
        {"start": 2.0, "end": 4.5, "speaker": "SPEAKER_01"},
    ]
    mock_whisper = MagicMock()
    s1 = MagicMock(); s1.start, s1.end, s1.text, s1.words = 0.0, 1.8, " Spokojny początek.", None
    s2 = MagicMock(); s2.start, s2.end, s2.text, s2.words = 2.2, 4.0, " Mówimy razem.", None
    s3 = MagicMock(); s3.start, s3.end, s3.text, s3.words = 4.8, 5.8, " Czysta końcówka.", None
    mock_whisper.transcribe.return_value = ([s1, s2, s3], None)

    res = build_synchronized_transcript("dummy.wav", diarization, mock_whisper)
    assert len(res) == 3
    assert "[mowa równoległa]" not in res[0]["text"]
    assert res[1]["text"].startswith("[mowa równoległa]")
    assert "[mowa równoległa]" not in res[2]["text"]

def test_build_synchronized_transcript_no_false_parallel_on_sequential_speakers():
    diarization = [
        {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
        {"start": 3.0, "end": 6.0, "speaker": "SPEAKER_01"},
    ]
    mock_whisper = MagicMock()
    s1 = MagicMock(); s1.start, s1.end, s1.text, s1.words = 2.0, 5.0, " Sekwencyjna zmiana.", None
    mock_whisper.transcribe.return_value = ([s1], None)

    res = build_synchronized_transcript("dummy.wav", diarization, mock_whisper)
    assert len(res) == 1
    assert res[0]["speaker"] == "SPEAKER_01"
    assert "[mowa równoległa]" not in res[0]["text"]
