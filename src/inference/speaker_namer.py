from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

from .llm_utils import LLMBackend

DEFAULT_UNKNOWN_SPEAKER = "SPEAKER_UNKNOWN"
DEFAULT_MIN_SPEAKER_DURATION_S = 1.5

_SECRETARY_CUE_RE = re.compile(
    r"(por\s+secretar[ií]a|se\s+har[aá]\s+lectura|lectura\s+a\s+la\s+resoluci[oó]n|"
    r"lectura\s+del\s+orden|damos\s+lectura)",
    re.IGNORECASE,
)
_SIGNATURE_CUE_RE = re.compile(
    r"firma\s+.{3,80}(?:presidente|presidenta|senador|diputad)",
    re.IGNORECASE,
)
_HANDOFF_CUE_RE = re.compile(
    r"(tiene\s+(?:usted\s+)?la\s+p[a-z]{4,7}|concedo\s+la\s+palabra|"
    r"cedemos\s+la\s+palabra|otorg(?:a|o|amos)|su\s+turno|adelante|"
    r"invito\s+a|escucharemos\s+a|convocar\s+a)",
    re.IGNORECASE,
)
_ROLE_TITLE_RE = re.compile(
    r"\b(diputad[oa]|senador(?:a)?|ministr[oa]|doctor(?:a)?|licenciad[oa]|"
    r"ingenier[oa]|abogad[oa]|presidente|presidenta|secretar[ií]a|embajador(?:a)?)\b",
    re.IGNORECASE,
)
_GENERIC_LABEL_RE = re.compile(
    r"^(?:(?:honorable\s+)?(?:diputad[oa]|senador(?:a)?)(?:\s+nacional)?|orador(?:a)?|hablante|ciudadan[oa]|invitad[oa])$",
    re.IGNORECASE,
)


def _is_generic_label(label: str, speaker_id: str) -> bool:
    cleaned = (label or "").strip()
    if not cleaned or cleaned == speaker_id:
        return True
    return bool(_GENERIC_LABEL_RE.match(cleaned))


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


@dataclass
class HandoffHint:
    """Deterministic evidence extracted around a speaker change."""

    target_speaker: str
    cue_type: str
    evidence: str
    reply_opening: str


def extract_handoff_hints(
    turns: List[SpeakerTurn],
    *,
    prev_tail_chars: int = 220,
    reply_head_chars: int = 160,
    exclude_unknown: bool = True,
) -> List[HandoffHint]:
    """Extract handoff/role cues from adjacent speaker transitions.

    Uses both explicit phrasing cues and structural title/role signals so it
    tolerates phrasing variants and minor ASR typos (e.g. 'tiene la pakabra').
    """
    hints: List[HandoffHint] = []
    for i in range(1, len(turns)):
        prev_turn = turns[i - 1]
        cur_turn = turns[i]
        if prev_turn.speaker_id == cur_turn.speaker_id:
            continue
        if exclude_unknown and cur_turn.speaker_id == DEFAULT_UNKNOWN_SPEAKER:
            continue

        prev_tail = prev_turn.text.strip()[-prev_tail_chars:]
        cur_head = cur_turn.text.strip()[:reply_head_chars]

        cue_type: Optional[str] = None
        if _SECRETARY_CUE_RE.search(prev_tail):
            cue_type = "lectura_secretaria"
        elif _SIGNATURE_CUE_RE.search(prev_tail):
            cue_type = "firma_autoridad"
        elif _HANDOFF_CUE_RE.search(prev_tail) or _ROLE_TITLE_RE.search(prev_tail):
            cue_type = "cede_palabra"

        if cue_type is not None:
            hints.append(
                HandoffHint(
                    target_speaker=cur_turn.speaker_id,
                    cue_type=cue_type,
                    evidence=prev_tail,
                    reply_opening=cur_head,
                )
            )
    return hints


def _speaker_durations(turns: List[SpeakerTurn]) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    for turn in turns:
        if not turn.speaker_id:
            continue
        dur = max(0.0, float(turn.end) - float(turn.start))
        totals[turn.speaker_id] = totals.get(turn.speaker_id, 0.0) + dur
    return totals


def _format_hints_block(hints: List[HandoffHint], allowed_ids: List[str]) -> str:
    allowed = set(allowed_ids)
    lines = [
        f"- {h.target_speaker} [{h.cue_type}]: previo=\"{h.evidence}\" -> \"{h.reply_opening}\""
        for h in hints
        if h.target_speaker in allowed
    ]
    if not lines:
        return ""
    return "PISTAS DETECTADAS (evidencia de cambio de turno):\n" + "\n".join(lines) + "\n\n"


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
        allowed_ids: Optional[List[str]] = None,
        hints: Optional[List[HandoffHint]] = None,
        max_chars: int,
        max_tokens: int,
    ) -> Dict[str, str]:
        if allowed_ids is not None:
            allowed_set = set(allowed_ids)
            chunk_ids = sorted({t.speaker_id for t in chunk_turns if t.speaker_id in allowed_set})
        else:
            chunk_ids = sorted({t.speaker_id for t in chunk_turns if t.speaker_id})
        if not chunk_ids:
            return {}

        transcript_text = _format_transcript_for_naming(chunk_turns, max_chars=max_chars)
        hints_block = _format_hints_block(hints or [], chunk_ids)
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
                    "Si un hablante pide 'por secretaría se hará lectura...', el siguiente hablante que lee "
                    "una resolución, acta u orden del día es 'Secretaría' (NO la persona mencionada en el documento). "
                    "Si un documento leído termina con 'firma <Nombre>, presidente', ese <Nombre> corresponde "
                    "al Presidente de sesión, nunca al lector de Secretaría. "
                    "Usa el bloque PISTAS DETECTADAS cuando esté presente, pero verifica siempre con la transcripción. "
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
                    f"{hints_block}"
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

    def _refine_generic_speakers(
        self,
        turns: List[SpeakerTurn],
        resolved: Dict[str, str],
        eligible_ids: List[str],
        *,
        exclude_unknown: bool = True,
        max_tokens: int = 64,
    ) -> Dict[str, str]:
        """Targeted second pass for IDs that stayed generic despite having handoff cues."""
        unresolved = [
            sid for sid in eligible_ids if _is_generic_label(resolved.get(sid, sid), sid)
        ]
        if not unresolved:
            return resolved

        hints_by_speaker: Dict[str, List[HandoffHint]] = {}
        for hint in extract_handoff_hints(turns, exclude_unknown=exclude_unknown):
            hints_by_speaker.setdefault(hint.target_speaker, []).append(hint)

        single_schema: Dict[str, Any] = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        }

        for sid in unresolved:
            speaker_hints = hints_by_speaker.get(sid)
            if not speaker_hints:
                continue
            evidence_lines = [
                f"- [{h.cue_type}] previo=\"{h.evidence}\" -> inicio=\"{h.reply_opening}\""
                for h in speaker_hints[:3]
            ]
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente de transcripciones parlamentarias en español. "
                        "Identifica el nombre completo y cargo del hablante ACTUAL usando la presentación "
                        "del turno previo. Si se anuncia lectura por secretaría, responde 'Secretaría'. "
                        "Si el hablante saluda/cede la palabra como autoridad de la mesa, responde 'Presidente de sesión'. "
                        f"Solo devuelve '{sid}' si no hay ningún nombre ni pista clara."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Hablante a identificar: {sid}\n\n"
                        "Pistas directas:\n" + "\n".join(evidence_lines)
                    ),
                },
            ]
            try:
                res = self.backend.chat_json(
                    messages,
                    schema=single_schema,
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
                candidate = str(res.get("name") or "").strip()
                if (
                    candidate
                    and sid not in candidate
                    and len(candidate) <= 60
                    and not _is_generic_label(candidate, sid)
                ):
                    resolved[sid] = candidate
            except Exception:
                continue

        return resolved

    def identify_speakers(
        self,
        turns: List[SpeakerTurn],
        *,
        max_chars: int = 12000,
        overlap_turns: int = 2,
        max_tokens: int = 512,
        min_speaker_duration_s: float = DEFAULT_MIN_SPEAKER_DURATION_S,
        exclude_unknown: bool = True,
        use_handoff_hints: bool = True,
        refine_generic: bool = True,
    ) -> Dict[str, str]:
        """Infer a {speaker_id: display_name} mapping across all turns using overlapping chunks."""
        unique_ids = sorted({t.speaker_id for t in turns if t.speaker_id})
        if not unique_ids:
            return {}

        durations = _speaker_durations(turns)
        eligible_ids = [
            sid
            for sid in unique_ids
            if not (exclude_unknown and sid == DEFAULT_UNKNOWN_SPEAKER)
            and durations.get(sid, 0.0) >= min_speaker_duration_s
        ]

        resolved: Dict[str, str] = {sid: sid for sid in unique_ids}
        if not eligible_ids:
            return resolved

        chunks = chunk_speaker_turns(turns, max_chars=max_chars, overlap_turns=overlap_turns)

        for chunk in chunks:
            hints = (
                extract_handoff_hints(chunk, exclude_unknown=exclude_unknown)
                if use_handoff_hints
                else None
            )
            chunk_map = self._identify_chunk(
                chunk,
                allowed_ids=eligible_ids,
                hints=hints,
                max_chars=max_chars,
                max_tokens=max_tokens,
            )
            for sid, name in chunk_map.items():
                if resolved.get(sid) == sid and name and name != sid:
                    resolved[sid] = name

        if refine_generic:
            resolved = self._refine_generic_speakers(
                turns,
                resolved,
                eligible_ids,
                exclude_unknown=exclude_unknown,
            )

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
