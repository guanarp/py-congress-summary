from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

from .llm_utils import LLMBackend


@dataclass
class SpeakerTurn:
    """A single contiguous utterance attributed to a diarized speaker ID."""

    speaker_id: str
    start: float
    end: float
    text: str
    speaker_name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_speaker_map_schema(speaker_ids: List[str]) -> Dict[str, Any]:
    """Build a JSON Schema restricting output keys to the known speaker IDs."""
    return {
        "type": "object",
        "properties": {
            "speakers": {
                "type": "object",
                "properties": {
                    sid: {
                        "type": "string",
                        "description": f"Nombre completo/título inferido para {sid}, o el mismo ID si no se menciona.",
                    }
                    for sid in speaker_ids
                },
                "required": speaker_ids,
                "additionalProperties": False,
            }
        },
        "required": ["speakers"],
        "additionalProperties": False,
    }


def _format_transcript_for_naming(turns: List[SpeakerTurn], max_chars: int = 12000) -> str:
    """Format turns into a compact script suitable for speaker-name resolution."""
    lines: List[str] = []
    total = 0
    for turn in turns:
        line = f"[{turn.speaker_id} | {turn.start:.1f}s-{turn.end:.1f}s]: {turn.text.strip()}"
        if total + len(line) > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


class SpeakerNamer:
    """Maps anonymous diarization IDs (SPEAKER_00, ...) to real names via structured LLM output."""

    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend

    def identify_speakers(
        self,
        turns: List[SpeakerTurn],
        *,
        max_chars: int = 12000,
        max_tokens: int = 512,
    ) -> Dict[str, str]:
        """Infer a {speaker_id: display_name} mapping from diarized turns."""
        unique_ids = sorted({t.speaker_id for t in turns if t.speaker_id})
        if not unique_ids:
            return {}

        transcript_text = _format_transcript_for_naming(turns, max_chars=max_chars)
        schema = build_speaker_map_schema(unique_ids)

        messages = [
            {
                "role": "system",
                "content": (
                    "Eres un asistente especializado en transcripciones parlamentarias e institucionales en español. "
                    "Tu tarea es identificar el nombre o cargo de cada hablante anónimo (SPEAKER_XX).\n"
                    "Regla clave: si un hablante presenta o cede la palabra a una persona "
                    "(ej. 'invito a...', 'escucharemos a...', 'tiene la palabra...'), "
                    "el SIGUIENTE hablante distinto es esa persona. "
                    "Si un hablante da la bienvenida, presenta a otros y cede la palabra, "
                    "es el 'Moderador' o 'Presidente de sesión'. "
                    "Solo devuelve el mismo ID (ej. 'SPEAKER_03') si realmente no hay ninguna pista.\n\n"
                    "Ejemplo:\n"
                    "[SPEAKER_00 | 0s-5s]: Ahora cedemos la palabra al senador Juan Pérez.\n"
                    "[SPEAKER_01 | 6s-15s]: Muchas gracias, señor presidente.\n"
                    "Respuesta: {\"speakers\": {\"SPEAKER_00\": \"Presidente de sesión\", \"SPEAKER_01\": \"Senador Juan Pérez\"}}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Hablantes detectados: {', '.join(unique_ids)}\n\n"
                    f"Transcripción:\n{transcript_text}\n\n"
                    "Devuelve el objeto JSON con la clave 'speakers' mapeando cada SPEAKER_XX a su nombre o cargo."
                ),
            },
        ]

        result = self.backend.chat_json(messages, schema=schema, max_tokens=max_tokens, temperature=0.1)
        speakers_map = result.get("speakers", {})

        # Ensure every speaker_id has a valid fallback string
        return {
            sid: str(speakers_map.get(sid) or sid).strip() or sid
            for sid in unique_ids
        }

    def label_turns(
        self,
        turns: List[SpeakerTurn],
        *,
        speaker_map: Optional[Dict[str, str]] = None,
    ) -> List[SpeakerTurn]:
        """Return turns with `speaker_name` populated."""
        resolved = speaker_map if speaker_map is not None else self.identify_speakers(turns)
        for turn in turns:
            turn.speaker_name = resolved.get(turn.speaker_id, turn.speaker_id)
        return turns
