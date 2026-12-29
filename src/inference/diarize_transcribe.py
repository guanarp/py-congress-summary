from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .speaker_namer import SpeakerTurn

DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_DIARIZE_MODEL = "pyannote/speaker-diarization-community-1"


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def merge_consecutive_turns(
    segments: List[Dict[str, Any]],
    *,
    default_speaker: str = "SPEAKER_UNKNOWN",
) -> List[SpeakerTurn]:
    """Merge adjacent WhisperX segments that belong to the same speaker."""
    turns: List[SpeakerTurn] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        speaker = seg.get("speaker") or default_speaker
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))

        if turns and turns[-1].speaker_id == speaker:
            turns[-1].text = f"{turns[-1].text} {text}".strip()
            turns[-1].end = end
        else:
            turns.append(SpeakerTurn(speaker_id=speaker, start=start, end=end, text=text))
    return turns


def transcribe_and_diarize(
    audio_path: str | Path,
    *,
    language: str = "es",
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    diarize_model: str = DEFAULT_DIARIZE_MODEL,
    hf_token: Optional[str] = None,
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
    batch_size: int = 8,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> Tuple[List[SpeakerTurn], float]:
    """
    Transcribe, word-align, and diarize an audio file using WhisperX + pyannote.

    Stages unload models immediately after use so the pipeline fits comfortably
    on a single 16 GB GPU (e.g. NVIDIA T4 on GCP).
    """
    import torch
    import whisperx

    path = Path(audio_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)

    token = hf_token or os.getenv("HF_TOKEN")
    if not token:
        raise ValueError(
            "HF_TOKEN is required to download pyannote/speaker-diarization-community-1 "
            "(free after accepting the model terms on Hugging Face)."
        )

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    target_compute = compute_type or ("float16" if target_device.startswith("cuda") else "int8")

    t0 = time.perf_counter()

    # 1. Transcribe with faster-whisper via WhisperX
    audio = whisperx.load_audio(str(path))
    asr_model = whisperx.load_model(
        whisper_model,
        device=target_device,
        compute_type=target_compute,
        language=language,
    )
    result = asr_model.transcribe(audio, batch_size=batch_size, language=language)
    del asr_model
    _clear_cuda()

    # 2. Align word-level timestamps
    align_model, metadata = whisperx.load_align_model(
        language_code=language,
        device=target_device,
    )
    result = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio,
        target_device,
        return_char_alignments=False,
    )
    del align_model, metadata
    _clear_cuda()

    # 3. Speaker diarization with pyannote (free & open-source community-1)
    from whisperx.diarize import DiarizationPipeline

    diarize_pipeline = DiarizationPipeline(
        model_name=diarize_model,
        use_auth_token=token,
        device=target_device,
    )
    diarize_kwargs: Dict[str, Any] = {}
    if min_speakers is not None:
        diarize_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        diarize_kwargs["max_speakers"] = max_speakers

    diarize_segments = diarize_pipeline(audio, **diarize_kwargs)
    del diarize_pipeline
    _clear_cuda()

    # 4. Assign speakers to words and merge consecutive turns
    result = whisperx.assign_word_speakers(diarize_segments, result)
    turns = merge_consecutive_turns(result.get("segments", []))

    elapsed_s = time.perf_counter() - t0
    return turns, elapsed_s
