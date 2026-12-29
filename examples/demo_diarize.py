from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.inference.diarize_transcribe import (
    DEFAULT_DIARIZE_MODEL,
    DEFAULT_WHISPER_MODEL,
    transcribe_and_diarize,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe and diarize an audio/video file with WhisperX + pyannote."
    )
    parser.add_argument("audio", help="Path to audio or video file")
    parser.add_argument("--language", default="es", help="Language code (default: es)")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--diarize-model", default=DEFAULT_DIARIZE_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--out", default=None, help="Optional output JSON path")
    args = parser.parse_args()

    turns, elapsed_s = transcribe_and_diarize(
        args.audio,
        language=args.language,
        whisper_model=args.whisper_model,
        diarize_model=args.diarize_model,
        batch_size=args.batch_size,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )

    print(f"\nDiarized {len(turns)} speaker turns in {elapsed_s:.1f}s:")
    print("-" * 60)
    for t in turns:
        print(f"[{t.speaker_id} | {t.start:.1f}s-{t.end:.1f}s]: {t.text}")

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps([t.to_dict() for t in turns], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
