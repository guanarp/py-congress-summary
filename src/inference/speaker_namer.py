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


def _format_turn_line(turn: SpeakerTurn) -> str:
    return f"[{turn.speaker_id} | {turn.start:.1f}s-{turn.end:.1f}s]: {turn.text.strip()}"


def chunk_speaker_turns(
    turns: List[SpeakerTurn],
    *,
    max_chars: int = 12000,
    overlap_turns: int = 2,
) -> List[List[SpeakerTurn]]:
    """Split SpeakerTurn items into overlapping chunks without breaking turns.

    Preserves `speaker_id`, `start`, and `end` on every turn and carries the last
    `overlap_turns` into the next chunk so speaker introductions at boundaries
    are not lost.
    """
    if not turns:
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if overlap_turns < 0:
        raise ValueError("overlap_turns must be >= 0")

    chunks: List[List[SpeakerTurn]] = []
    current: List[SpeakerTurn] = []
    current_len = 0

    for turn in turns:
        line_len = len(_format_turn_line(turn)) + 1
        if current and current_len + line_len > max_chars:
            chunks.append(current)
            # Carry trailing turns as overlap, capped so they fit under max_chars
            overlap: List[SpeakerTurn] = []
            overlap_len = 0
            if overlap_turns > 0:
                for prev in reversed(current[-overlap_turns:]):
                    prev_len = len(_format_turn_line(prev)) + 1
                    if overlap_len + prev_len + line_len > max_chars:
                        break
                    overlap.insert(0, prev)
                    overlap_len += prev_len
            current = overlap
            current_len = overlap_len

        current.append(turn)
        current_len += line_len

    if current:
        chunks.append(current)

    return chunks


def _truncate_head_tail(text: str, max_len: int) -> str:
    """Keep the opening and closing of an oversized turn so greetings and handoffs survive."""
    marker = " [...] "
    if len(text) <= max_len:
        return text
    if max_len <= len(marker) + 2:
        return text[:max_len]
    budget = max_len - len(marker)
    head_len = int(budget * 0.6)
    tail_len = budget - head_len
    return f"{text[:head_len].rstrip()}{marker}{text[-tail_len:].lstrip()}"


def _format_transcript_for_naming(turns: List[SpeakerTurn], max_chars: int = 12000) -> str:
    """Format turns into a compact script suitable for speaker-name resolution."""
    lines: List[str] = []
    total = 0
    for turn in turns:
        line = _format_turn_line(turn)
        if not lines and len(line) > max_chars:
            prefix = f"[{turn.speaker_id} | {turn.start:.1f}s-{turn.end:.1f}s]: "
            text_budget = max(0, max_chars - len(prefix))
            line = prefix + _truncate_head_tail(turn.text.strip(), text_budget)
        elif lines and total + len(line) > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


class SpeakerNamer:
    """Maps anonymous diarization IDs (SPEAKER_00, ...) to real names via structured LLM output."""

    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend

    def _identify_chunk(
        self,
        chunk_turns: List[SpeakerTurn],
        *,
        max_chars: int,
        max_tokens: int,
    ) -> Dict[str, str]:
        chunk_ids = sorted({t.speaker_id for t in chunk_turns if t.speaker_id})
        if not chunk_ids:
            return {}

        transcript_text = _format_transcript_for_naming(chunk_turns, max_chars=max_chars)
        schema = build_speaker_map_schema(chunk_ids)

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
                    f"Hablantes detectados: {', '.join(chunk_ids)}\n\n"
                    f"Transcripción:\n{transcript_text}\n\n"
                    "Devuelve el objeto JSON con la clave 'speakers' mapeando cada SPEAKER_XX a su nombre o cargo."
                ),
            },
        ]

        result = self.backend.chat_json(messages, schema=schema, max_tokens=max_tokens, temperature=0.1)
        speakers_map = result.get("speakers", {})

        return {
            sid: str(speakers_map.get(sid) or sid).strip() or sid
            for sid in chunk_ids
        }

    def identify_speakers(
        self,
        turns: List[SpeakerTurn],
        *,
        max_chars: int = 12000,
        overlap_turns: int = 2,
        max_tokens: int = 512,
    ) -> Dict[str, str]:
        """Infer a {speaker_id: display_name} mapping across all turns using overlapping chunks."""
        unique_ids = sorted({t.speaker_id for t in turns if t.speaker_id})
        if not unique_ids:
            return {}

        resolved: Dict[str, str] = {sid: sid for sid in unique_ids}
        chunks = chunk_speaker_turns(turns, max_chars=max_chars, overlap_turns=overlap_turns)

        for chunk in chunks:
            chunk_map = self._identify_chunk(chunk, max_chars=max_chars, max_tokens=max_tokens)
            for sid, name in chunk_map.items():
                if resolved.get(sid) == sid and name and name != sid:
                    resolved[sid] = name

        return resolved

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
