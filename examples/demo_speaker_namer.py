from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.inference.llm_utils import create_llm_backend
from src.inference.speaker_namer import SpeakerNamer, SpeakerTurn


SAMPLE_TURNS = [
    SpeakerTurn(
        speaker_id="SPEAKER_00",
        start=0.0,
        end=12.4,
        text=(
            "Gracias. Bienvenidos sean todos a este lanzamiento del libro 'Paraguayas en el poder'. "
            "Seguidamente quiero convocar a la doctora Estela González de Rojas, prologuista, "
            "a quien recibimos con un fuerte aplauso."
        ),
    ),
    SpeakerTurn(
        speaker_id="SPEAKER_01",
        start=13.0,
        end=24.1,
        text=(
            "Muy buenos días a todos. Es un honor estar aquí y poder compartir unas palabras "
            "sobre esta obra tan importante. Las mujeres en Paraguay han demostrado una capacidad "
            "increíble para liderar y transformar."
        ),
    ),
    SpeakerTurn(
        speaker_id="SPEAKER_00",
        start=24.8,
        end=31.0,
        text=(
            "Ahora, vamos a escuchar a Nilsa Maíz de Sotomayor, autora del libro, "
            "quien nos compartirá su visión."
        ),
    ),
    SpeakerTurn(
        speaker_id="SPEAKER_02",
        start=31.5,
        end=40.2,
        text=(
            "Gracias, muchas gracias. Para mí, este libro representa un sueño hecho realidad. "
            "Es una forma de inmortalizar las historias de mujeres que cambiaron nuestro país."
        ),
    ),
]


def _load_turns(path: str | None) -> list[SpeakerTurn]:
    if not path:
        return SAMPLE_TURNS
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [SpeakerTurn(**item) for item in raw]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve anonymous SPEAKER_XX IDs to real names using structured JSON output."
    )
    parser.add_argument(
        "--backend",
        choices=["llamacpp", "transformers"],
        required=True,
        help="LLM runtime backend ('llamacpp' for GGUF, 'transformers' for Hugging Face).",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to a .gguf file (llamacpp) or HF repo ID (transformers).",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Optional JSON file produced by demo_diarize.py. Uses built-in sample if omitted.",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization when using --backend transformers.",
    )
    args = parser.parse_args()

    kwargs = {}
    if args.backend == "transformers":
        kwargs["load_in_4bit"] = not args.no_4bit

    backend = create_llm_backend(args.backend, args.model, **kwargs)
    namer = SpeakerNamer(backend)

    turns = _load_turns(args.input)
    speaker_map = namer.identify_speakers(turns)
    labeled = namer.label_turns(turns, speaker_map=speaker_map)
    backend.unload()

    print("\nResolved speaker mapping:")
    print(json.dumps(speaker_map, ensure_ascii=False, indent=2))
    print("\nLabeled turns:")
    print("-" * 60)
    for t in labeled:
        print(f"[{t.speaker_name} ({t.speaker_id}) | {t.start:.1f}s-{t.end:.1f}s]: {t.text}")


if __name__ == "__main__":
    main()
