from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.inference.diarize_transcribe import (
    DEFAULT_DIARIZE_MODEL,
    DEFAULT_WHISPER_MODEL,
    transcribe_and_diarize,
)
from src.inference.llm_utils import create_llm_backend
from src.inference.speaker_namer import (
    DEFAULT_MIN_SPEAKER_DURATION_S,
    DEFAULT_UNKNOWN_SPEAKER,
    SpeakerNamer,
    SpeakerTurn,
)
from src.inference.speaker_roster import load_roster, match_speaker_map
from src.inference.summarizer import summarise_structured
from src.models.download_video import record_video


def run_pipeline(
    audio_path: str | Path,
    *,
    llm_backend: str = "llamacpp",
    llm_model: str | Path,
    language: str = "es",
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    diarize_model: str = DEFAULT_DIARIZE_MODEL,
    batch_size: int = 8,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    n_ctx: int = 4096,
    load_in_4bit: bool = True,
    min_speaker_duration_s: float = DEFAULT_MIN_SPEAKER_DURATION_S,
    roster_path: Optional[str | Path] = None,
    min_summary_chars: int = 400,
    max_summary_tokens: int = 512,
    skip_summary: bool = False,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run the full diarization -> speaker naming -> structured summarization pipeline.

    When *output_path* is provided, intermediate checkpoints (diarized turns and
    speaker mapping) are persisted alongside it so long runs never lose GPU work.
    """
    t_start = time.perf_counter()
    out_file = Path(output_path).expanduser().resolve() if output_path else None
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        turns_checkpoint = out_file.with_name(f"{out_file.stem}.turns.json")
    else:
        turns_checkpoint = None

    # 1. Transcribe, align, and diarize (unloads GPU memory after finishing)
    if turns_checkpoint and turns_checkpoint.exists():
        raw_turns = json.loads(turns_checkpoint.read_text(encoding="utf-8"))
        turns = [SpeakerTurn(**item) for item in raw_turns]
        diarize_s = 0.0
    else:
        turns, diarize_s = transcribe_and_diarize(
            audio_path,
            language=language,
            whisper_model=whisper_model,
            diarize_model=diarize_model,
            batch_size=batch_size,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        if turns_checkpoint:
            turns_checkpoint.write_text(
                json.dumps([t.to_dict() for t in turns], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    # 2. Load LLM once for speaker naming + per-turn summarization
    backend_kwargs: Dict[str, Any] = {}
    if llm_backend.lower() in ("llamacpp", "llama_cpp", "gguf"):
        backend_kwargs["n_ctx"] = n_ctx
    elif llm_backend.lower() in ("transformers", "hf", "huggingface"):
        backend_kwargs["load_in_4bit"] = load_in_4bit

    backend = create_llm_backend(llm_backend, llm_model, **backend_kwargs)
    try:
        t_name = time.perf_counter()
        namer = SpeakerNamer(backend)
        speaker_map = namer.identify_speakers(
            turns,
            min_speaker_duration_s=min_speaker_duration_s,
        )
        roster_report: Optional[Dict[str, Any]] = None
        if roster_path:
            roster = load_roster(roster_path)
            roster_report = match_speaker_map(speaker_map, roster)
            speaker_map = roster_report["speaker_map"]
        labeled: List[SpeakerTurn] = namer.label_turns(turns, speaker_map=speaker_map)
        naming_s = time.perf_counter() - t_name

        # 3. Structured per-turn summarization
        t_sum = time.perf_counter()
        output_turns: List[Dict[str, Any]] = []
        summarized_count = 0
        for turn in labeled:
            item = turn.to_dict()
            should_summarize = (
                not skip_summary
                and turn.speaker_id != DEFAULT_UNKNOWN_SPEAKER
                and len(turn.text.strip()) >= min_summary_chars
            )
            if should_summarize:
                try:
                    data, dur_ms = summarise_structured(
                        backend,
                        turn.text,
                        speaker=turn.speaker_name,
                        max_tokens=max_summary_tokens,
                    )
                    item["summary"] = str(data.get("summary", "")).strip()
                    item["key_points"] = list(data.get("key_points", []))
                    item["quotes"] = list(data.get("quotes", []))
                    item["summary_ms"] = round(dur_ms, 1)
                    summarized_count += 1
                except Exception as exc:
                    item["summary_error"] = f"{type(exc).__name__}: {exc}"
            output_turns.append(item)
            if out_file:
                out_file.write_text(
                    json.dumps(
                        {"speaker_map": speaker_map, "turns": output_turns},
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
        summary_s = time.perf_counter() - t_sum
    finally:
        backend.unload()

    total_s = time.perf_counter() - t_start
    result: Dict[str, Any] = {
        "metadata": {
            "audio": str(Path(audio_path).expanduser().resolve()),
            "language": language,
            "whisper_model": whisper_model,
            "diarize_model": diarize_model,
            "llm_backend": llm_backend,
            "llm_model": str(llm_model),
            "turn_count": len(output_turns),
            "speaker_count": len(
                [sid for sid in speaker_map if sid != DEFAULT_UNKNOWN_SPEAKER]
            ),
            "summarized_turns": summarized_count,
            "timings_s": {
                "diarize_transcribe": round(diarize_s, 2),
                "speaker_naming": round(naming_s, 2),
                "summarization": round(summary_s, 2),
                "total": round(total_s, 2),
            },
        },
        "speaker_map": speaker_map,
        "turns": output_turns,
    }
    if roster_report is not None:
        result["roster_report"] = {
            "counts": roster_report["counts"],
            "details": roster_report["details"],
        }
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end parliamentary audio pipeline: diarize -> name speakers -> summarize."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="Path to a local audio/video file.")
    src.add_argument("--url", help="YouTube URL to record via yt-dlp + ffmpeg.")

    parser.add_argument("--duration", type=int, default=None, help="Optional duration (s) when using --url.")
    parser.add_argument("--audio-out", default="./data/samples/session.mp3", help="Destination when using --url.")
    parser.add_argument("--backend", choices=["llamacpp", "transformers"], default="llamacpp")
    parser.add_argument("--model", required=True, help="Path to .gguf (llamacpp) or HF repo ID (transformers).")
    parser.add_argument("--language", default="es")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--diarize-model", default=DEFAULT_DIARIZE_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--min-speaker-duration", type=float, default=DEFAULT_MIN_SPEAKER_DURATION_S)
    parser.add_argument("--roster", default=None, help="Optional official legislator roster JSON.")
    parser.add_argument("--min-summary-chars", type=int, default=400)
    parser.add_argument("--max-summary-tokens", type=int, default=512)
    parser.add_argument("--skip-summary", action="store_true")
    parser.add_argument("--out", default="./data/outputs/session_summary.json", help="Output JSON path.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    audio_path = args.input
    if args.url:
        audio_path = args.audio_out
        Path(audio_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        record_video(args.url, audio_path, duration_sec=args.duration)

    result = run_pipeline(
        audio_path,
        llm_backend=args.backend,
        llm_model=args.model,
        language=args.language,
        whisper_model=args.whisper_model,
        diarize_model=args.diarize_model,
        batch_size=args.batch_size,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        n_ctx=args.n_ctx,
        load_in_4bit=not args.no_4bit,
        min_speaker_duration_s=args.min_speaker_duration,
        roster_path=args.roster,
        min_summary_chars=args.min_summary_chars,
        max_summary_tokens=args.max_summary_tokens,
        skip_summary=args.skip_summary,
        output_path=args.out,
    )

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = result["metadata"]
    t = meta["timings_s"]
    print(f"\nPipeline finished in {t['total']:.1f}s -> {out_path}")
    print(
        f"  Diarize/ASR: {t['diarize_transcribe']:.1f}s | "
        f"Naming: {t['speaker_naming']:.1f}s | "
        f"Summary: {t['summarization']:.1f}s"
    )
    print(
        f"  Turns: {meta['turn_count']} | "
        f"Speakers: {meta['speaker_count']} | "
        f"Summarized: {meta['summarized_turns']}"
    )
    print("\nSpeaker map:")
    print(json.dumps(result["speaker_map"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
