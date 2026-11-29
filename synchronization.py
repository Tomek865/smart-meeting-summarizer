from transcription import transcribe_full_audio

def format_time(seconds):
    """Pomocnicza funkcja do formatowania czasu w sekundach na MM:SS."""
    m, s = divmod(seconds, 60)
    return f"{int(m):02d}:{int(s):02d}"

def _has_parallel_speech(w_start, w_end, active_diar_segments):
    """
    Sprawdza, czy w przedziale [w_start, w_end] co najmniej dwóch różnych mówców
    mówiło jednocześnie (potrójne przecięcie czasowe >= próg minimalny).
    """
    if len(active_diar_segments) < 2:
        return False

    min_parallel = max(0.08, min(0.15, 0.5 * max(0.0, w_end - w_start)))
    for i in range(len(active_diar_segments)):
        d1 = active_diar_segments[i]
        for j in range(i + 1, len(active_diar_segments)):
            d2 = active_diar_segments[j]
            if d1["speaker"] == d2["speaker"]:
                continue
            triple_overlap = min(w_end, d1["end"], d2["end"]) - max(w_start, d1["start"], d2["start"])
            if triple_overlap >= min_parallel:
                return True
    return False

def build_synchronized_transcript(trans_path, diarization_results, whisper_model, custom_vocabulary="", max_gap=2.0):
    """
    Ciągła synchronizacja audio (Late Fusion) na poziomie słów/segmentów:
    1. Krok A: Jedno wywołanie modelu Whisper dla całego pliku trans_path (word_timestamps=True).
    2. Krok B: Algorytm Time Intersection - przypisuje mówcę o największym łącznym overlapie
       oraz wykrywa mowę równoległą (nakładanie się przedziałów >= 2 mówców).
    3. Krok C: Łączenie sąsiadujących wypowiedzi tego samego mówcy i oznaczanie [mowa równoległa].
    Zwraca listę gotową dla UI: [{"start_str": "MM:SS", "end_str": "MM:SS", "speaker": str, "text": str}].
    """
    whisper_segments = transcribe_full_audio(trans_path, whisper_model, custom_vocabulary=custom_vocabulary)

    if not whisper_segments:
        return []

    assigned_segments = []
    for w_seg in whisper_segments:
        w_start = w_seg["start"]
        w_end = w_seg["end"]
        w_text = w_seg["text"].strip()

        if not w_text:
            continue

        speaker_overlaps = {}
        active_diar_segments = []

        for d_seg in diarization_results:
            overlap = max(0.0, min(w_end, d_seg["end"]) - max(w_start, d_seg["start"]))
            if overlap > 0.0:
                spk = d_seg["speaker"]
                speaker_overlaps[spk] = speaker_overlaps.get(spk, 0.0) + overlap
                active_diar_segments.append(d_seg)

        if speaker_overlaps:
            best_speaker = max(speaker_overlaps, key=speaker_overlaps.get)
            is_parallel = _has_parallel_speech(w_start, w_end, active_diar_segments)
        else:
            is_parallel = False
            if diarization_results:
                closest_seg = min(
                    diarization_results,
                    key=lambda d: max(0.0, d["start"] - w_end, w_start - d["end"])
                )
                best_speaker = closest_seg["speaker"]
            else:
                best_speaker = "SPEAKER_00"

        assigned_segments.append({
            "start": w_start,
            "end": w_end,
            "speaker": best_speaker,
            "text": w_text,
            "is_parallel": is_parallel
        })

    if not assigned_segments:
        return []

    merged_blocks = []
    for seg in assigned_segments:
        if not merged_blocks:
            merged_blocks.append(dict(seg))
            continue

        prev = merged_blocks[-1]
        gap = seg["start"] - prev["end"]

        if (
            seg["speaker"] == prev["speaker"]
            and seg["is_parallel"] == prev["is_parallel"]
            and gap <= max_gap
        ):
            prev["end"] = max(prev["end"], seg["end"])
            if seg["text"][0] in ".,!?;:":
                prev["text"] = f"{prev['text']}{seg['text']}"
            else:
                prev["text"] = f"{prev['text']} {seg['text']}".strip()
        else:
            merged_blocks.append(dict(seg))

    ui_transcript = []
    for block in merged_blocks:
        final_text = f"[mowa równoległa] {block['text']}" if block["is_parallel"] else block["text"]
        ui_transcript.append({
            "start_str": format_time(block["start"]),
            "end_str": format_time(block["end"]),
            "speaker": block["speaker"],
            "text": final_text
        })

    return ui_transcript
