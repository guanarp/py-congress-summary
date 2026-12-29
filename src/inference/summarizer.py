from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

from .llm_utils import LLMBackend, generate_response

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
    },
    "required": ["summary", "key_points"],
    "additionalProperties": False,
}


def summarise_structured(
    backend: LLMBackend,
    text: str,
    *,
    speaker: Optional[str] = None,
    max_tokens: int = 512,
) -> Tuple[Dict[str, Any], float]:
    """Summarise *text* using a modular LLMBackend and return *(structured_dict, elapsed_ms)*."""
    speaker_hint = f"El orador es: {speaker}.\n" if speaker else ""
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
                "Devuelve un resumen de máximo 3 frases (mencionando al orador si se conoce) "
                "y los puntos clave principales."
            ),
        },
    ]

    start = time.perf_counter()
    data = backend.chat_json(messages, schema=SUMMARY_SCHEMA, max_tokens=max_tokens, temperature=0.2)
    dur_ms = (time.perf_counter() - start) * 1000
    return data, dur_ms


def summarise(
    llm: Any,
    text: str,
    *,
    speaker: Optional[str] = None,
    max_tokens: int = 256,
) -> Tuple[str, float]:
    """Summarise *text* and return *(summary, elapsed_ms)*.

    Accepts either the new modular `LLMBackend` or a raw legacy `llama_cpp.Llama` instance.
    """
    if isinstance(llm, LLMBackend):
        data, dur_ms = summarise_structured(llm, text, speaker=speaker, max_tokens=max_tokens)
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
