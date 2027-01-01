from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from .llm_utils import LLMBackend, generate_response

DEFAULT_SUMMARIZER_MAX_CHARS = 12000

SUMMARY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "Resumen gramaticalmente correcto, coherente y de máximo 3 frases en español.",
        },
        "key_points": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Lista breve (1 a 4 items) con los puntos o propuestas principales.",
        },
        "quotes": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 2,
            "description": (
                "De 0 a 2 citas textuales LITERALES en formato de oraciones completas y autocontenidas "
                "(que se entiendan solas sin leer el resto del discurso, copiadas exactamente del texto "
                "original sin recortar ni inventar) con posturas claras o frases de impacto."
            ),
        },
    },
    "required": ["summary", "key_points", "quotes"],
    "additionalProperties": False,
}


def _normalize_for_quote_match(text: str) -> str:
    """Normalize case, whitespace, and punctuation for deterministic quote verification."""
    cleaned = re.sub(r"[^\w\sáéíóúüñÁÉÍÓÚÜÑ]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _expand_to_sentence(quote: str, source_text: str) -> str:
    """Expand a verified quote fragment to its enclosing complete sentence in *source_text*."""
    idx = source_text.lower().find(quote.lower())
    if idx == -1:
        return quote

    # Walk left to the previous sentence terminator (. ! ? or newline)
    left = idx
    while left > 0 and source_text[left - 1] not in ".!?\n":
        left -= 1

    # Walk right to the next sentence terminator (. ! ? or newline)
    right = idx + len(quote)
    while right < len(source_text) and source_text[right] not in ".!?\n":
        right += 1
    if right < len(source_text) and source_text[right] in ".!?":
        right += 1

    return source_text[left:right].strip()


def _filter_verbatim_quotes(quotes: Any, source_text: str) -> List[str]:
    """Keep only quotes that actually appear in *source_text* (anti-hallucination guard)."""
    if not isinstance(quotes, list) or not source_text:
        return []
    norm_source = _normalize_for_quote_match(source_text)
    verified: List[str] = []
    seen = set()
    for raw in quotes:
        quote = str(raw).strip().strip('"\'«»“”')
        if len(quote) < 12:
            continue
        norm_quote = _normalize_for_quote_match(quote)
        if not norm_quote or norm_quote in seen:
            continue
        if norm_quote in norm_source:
            expanded = _expand_to_sentence(quote, source_text)
            norm_expanded = _normalize_for_quote_match(expanded)
            if norm_expanded not in seen:
                verified.append(expanded)
                seen.add(norm_expanded)
            seen.add(norm_quote)
    return verified


def _split_long_text(text: str, max_chars: int) -> List[str]:
    """Split text into chunks of at most `max_chars` without cutting words when possible."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    remaining = cleaned
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        # Prefer sentence boundary, then whitespace
        split_at = max(window.rfind(". "), window.rfind("\n"))
        if split_at > max_chars // 3:
            split_at += 1
        else:
            ws = window.rfind(" ")
            split_at = ws if ws > 0 else max_chars
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)
    return chunks


def _summarise_single(
    backend: LLMBackend,
    text: str,
    *,
    speaker: Optional[str] = None,
    max_tokens: int = 512,
    is_reduce: bool = False,
) -> Dict[str, Any]:
    speaker_hint = f"El orador es: {speaker}.\n" if speaker else ""
    instruction = (
        "Combina los siguientes resúmenes parciales en un único resumen final de máximo 3 frases "
        "(mencionando al orador si se conoce), consolida los puntos clave principales y conserva "
        "hasta 2 citas textuales literales si fueron incluidas."
        if is_reduce
        else "Devuelve un resumen de máximo 3 frases (mencionando al orador si se conoce), "
        "los puntos clave principales y de 0 a 2 citas textuales LITERALES en oraciones completas "
        "y autocontenidas que se entiendan solas sin contexto previo (no recortes frases ni inventes)."
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Eres un asistente especializado en resumir sesiones parlamentarias e institucionales. "
                "Responde EXCLUSIVAMENTE en español y devuelve un objeto JSON válido que cumpla el esquema."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{speaker_hint}"
                f"Texto original:\n{text}\n\n"
                f"{instruction}"
            ),
        },
    ]
    try:
        return backend.chat_json(messages, schema=SUMMARY_SCHEMA, max_tokens=max_tokens, temperature=0.2)
    except ValueError:
        # Retry once with a larger token budget in case structured JSON was truncated.
        retry_tokens = max(max_tokens * 2, 768)
        return backend.chat_json(messages, schema=SUMMARY_SCHEMA, max_tokens=retry_tokens, temperature=0.2)


def summarise_structured(
    backend: LLMBackend,
    text: str,
    *,
    speaker: Optional[str] = None,
    max_tokens: int = 512,
    max_chars: int = DEFAULT_SUMMARIZER_MAX_CHARS,
) -> Tuple[Dict[str, Any], float]:
    """Summarise *text* using a modular LLMBackend and return *(structured_dict, elapsed_ms)*.

    If *text* exceeds *max_chars*, uses map-reduce: summarizes sub-chunks first and
    then combines the partial summaries into a single structured result.
    """
    start = time.perf_counter()
    chunks = _split_long_text(text, max_chars=max_chars)
    if not chunks:
        data = {"summary": "", "key_points": [], "quotes": []}
    elif len(chunks) == 1:
        data = _summarise_single(backend, chunks[0], speaker=speaker, max_tokens=max_tokens)
    else:
        partials: List[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            partial = _summarise_single(backend, chunk, speaker=speaker, max_tokens=max_tokens)
            points = "; ".join(str(p) for p in partial.get("key_points", []) if p)
            summary_part = str(partial.get("summary", "")).strip()
            quotes_part = " | ".join(
                f'"{q}"' for q in _filter_verbatim_quotes(partial.get("quotes", []), chunk)
            )
            block = f"Parte {idx}: {summary_part}"
            if points:
                block += f" | Puntos: {points}"
            if quotes_part:
                block += f" | Citas literales: {quotes_part}"
            partials.append(block)
        combined = "\n".join(partials)
        data = _summarise_single(
            backend,
            combined,
            speaker=speaker,
            max_tokens=max_tokens,
            is_reduce=True,
        )
    data = dict(data)
    data["quotes"] = _filter_verbatim_quotes(data.get("quotes", []), text)
    dur_ms = (time.perf_counter() - start) * 1000
    return data, dur_ms


def summarise(
    llm: Any,
    text: str,
    *,
    speaker: Optional[str] = None,
    max_tokens: int = 256,
    max_chars: int = DEFAULT_SUMMARIZER_MAX_CHARS,
) -> Tuple[str, float]:
    """Summarise *text* and return *(summary, elapsed_ms)*.

    Accepts either the new modular `LLMBackend` or a raw legacy `llama_cpp.Llama` instance.
    """
    if isinstance(llm, LLMBackend):
        data, dur_ms = summarise_structured(
            llm,
            text,
            speaker=speaker,
            max_tokens=max_tokens,
            max_chars=max_chars,
        )
        return str(data.get("summary", "")).strip(), dur_ms

    prompt = (
        "[INST] <<SYS>>Responde **EXCLUSIVAMENTE** en español. "
        "No utilices ningún otro idioma.<</SYS>>\n\n"
        f"Texto original:\n{text}\n\n"
        "Devuelve un resumen gramaticalmente correcto, coherente y de máximo 3 frases, "
        "mencionando al inicio quién es el autor.[/INST]"
    )

    start = time.perf_counter()
    summary = generate_response(llm, prompt, max_tokens)
    dur_ms = (time.perf_counter() - start) * 1000
    return summary, dur_ms
