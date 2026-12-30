from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.inference.llm_utils import LLMBackend
from src.inference.summarizer import SUMMARY_SCHEMA, summarise, summarise_structured


def test_summarise_structured_contract_and_timing() -> None:
    expected = {
        "summary": "Juan Pérez propuso aumentar el presupuesto educativo.",
        "key_points": ["Aumento del presupuesto educativo"],
        "quotes": [],
    }
    mock_backend = MagicMock(spec=LLMBackend)
    mock_backend.chat_json.return_value = expected

    text = "Propongo aumentar el presupuesto destinado a educación."
    speaker = "Juan Pérez"

    with patch("src.inference.summarizer.time.perf_counter", side_effect=[10.0, 10.125]):
        data, elapsed_ms = summarise_structured(
            mock_backend,
            text,
            speaker=speaker,
            max_tokens=128,
        )

    assert data == expected
    assert elapsed_ms == 125.0

    args, kwargs = mock_backend.chat_json.call_args
    messages = args[0]
    joined = " ".join(m["content"] for m in messages)
    assert text in joined
    assert speaker in joined
    assert kwargs["schema"] == SUMMARY_SCHEMA
    assert kwargs["max_tokens"] == 128


def test_summarise_delegates_to_summarise_structured_for_llm_backend() -> None:
    mock_backend = MagicMock(spec=LLMBackend)
    mock_backend.chat_json.return_value = {
        "summary": "  Resumen limpio.  ",
        "key_points": ["Punto 1"],
    }

    with patch("src.inference.summarizer.time.perf_counter", side_effect=[1.0, 1.25]):
        summary, elapsed_ms = summarise(mock_backend, "texto", speaker="Ana", max_tokens=64)

    assert summary == "Resumen limpio."
    assert elapsed_ms == 250.0
    mock_backend.chat_json.assert_called_once()


def test_summarise_returns_empty_string_when_summary_missing() -> None:
    mock_backend = MagicMock(spec=LLMBackend)
    mock_backend.chat_json.return_value = {"key_points": ["Solo puntos"]}

    summary, _ = summarise(mock_backend, "texto")
    assert summary == ""


def test_summarise_legacy_backend_uses_generate_response_with_inst_prompt() -> None:
    legacy_llm = object()
    with (
        patch("src.inference.summarizer.generate_response", return_value="Resumen legacy") as mock_gen,
        patch("src.inference.summarizer.time.perf_counter", side_effect=[2.0, 2.5]),
    ):
        summary, elapsed_ms = summarise(legacy_llm, "Texto original", max_tokens=96)

    assert summary == "Resumen legacy"
    assert elapsed_ms == 500.0
    mock_gen.assert_called_once()
    _, prompt, max_tokens = mock_gen.call_args.args
    assert "[INST]" in prompt
    assert "Texto original" in prompt
    assert max_tokens == 96
