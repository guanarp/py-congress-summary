from __future__ import annotations

import copy
import json
from unittest.mock import MagicMock, patch

import pytest

from src.inference.llm_utils import (
    LlamaCppBackend,
    TransformersBackend,
    _extract_json_object,
    create_llm_backend,
)


# ---------------------------------------------------------------------------
# _extract_json_object
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"name": "Juan"}', {"name": "Juan"}),
        ('```json\n{"name": "Juan"}\n```', {"name": "Juan"}),
        ('```\n{"name": "Juan"}\n```', {"name": "Juan"}),
        ('Resultado: {"name": "Juan"}.', {"name": "Juan"}),
        ('{"speaker": {"name": "Juan"}}', {"speaker": {"name": "Juan"}}),
        ("{}", {}),
    ],
)
def test_extract_json_object_valid(raw: str, expected: dict) -> None:
    assert _extract_json_object(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        '{"name": }',
        "No pude identificar al orador",
        "[]",
        "",
        "   ",
    ],
)
def test_extract_json_object_invalid(raw: str) -> None:
    with pytest.raises((ValueError, json.JSONDecodeError)):
        _extract_json_object(raw)


# ---------------------------------------------------------------------------
# create_llm_backend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("backend_type", "expected_cls"),
    [
        ("llamacpp", LlamaCppBackend),
        ("llama_cpp", LlamaCppBackend),
        ("gguf", LlamaCppBackend),
        ("GGUF", LlamaCppBackend),
        ("transformers", TransformersBackend),
        ("hf", TransformersBackend),
        ("huggingface", TransformersBackend),
        ("HF", TransformersBackend),
    ],
)
def test_create_llm_backend_dispatch(backend_type: str, expected_cls: type) -> None:
    with patch.object(expected_cls, "__init__", return_value=None) as mock_init:
        backend = create_llm_backend(backend_type, "dummy-model", n_ctx=2048)
        assert isinstance(backend, expected_cls)
        mock_init.assert_called_once()
        _, kwargs = mock_init.call_args
        assert kwargs.get("n_ctx") == 2048


def test_create_llm_backend_invalid() -> None:
    with pytest.raises(ValueError):
        create_llm_backend("invalid_backend", "dummy-model")


# ---------------------------------------------------------------------------
# chat_json
# ---------------------------------------------------------------------------


def _make_llamacpp_backend(reply: str) -> LlamaCppBackend:
    backend = object.__new__(LlamaCppBackend)
    backend.llm = MagicMock()
    backend.llm.create_chat_completion.return_value = {
        "choices": [{"message": {"content": reply}}]
    }
    return backend


def _make_transformers_backend(reply: str) -> TransformersBackend:
    backend = object.__new__(TransformersBackend)
    backend._generate = MagicMock(return_value=reply)  # type: ignore[method-assign]
    return backend


def test_llamacpp_chat_json_with_schema() -> None:
    payload = {"answer": "Proyecto aprobado"}
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    backend = _make_llamacpp_backend(json.dumps(payload))

    result = backend.chat_json([{"role": "user", "content": "¿Aprobado?"}], schema=schema)
    assert result == payload
    _, kwargs = backend.llm.create_chat_completion.call_args
    assert kwargs["response_format"] == {"type": "json_object", "schema": schema}


def test_llamacpp_chat_json_without_schema() -> None:
    payload = {"answer": "Proyecto aprobado"}
    backend = _make_llamacpp_backend(json.dumps(payload))

    result = backend.chat_json([{"role": "user", "content": "¿Aprobado?"}])
    assert result == payload
    _, kwargs = backend.llm.create_chat_completion.call_args
    assert kwargs["response_format"] == {"type": "json_object"}


def test_llamacpp_chat_json_invalid_raises() -> None:
    backend = _make_llamacpp_backend("no es json")
    with pytest.raises(ValueError):
        backend.chat_json([{"role": "user", "content": "hola"}])


def test_transformers_chat_json_appends_schema_to_system_without_mutating() -> None:
    payload = {"answer": "Proyecto aprobado"}
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    messages = [
        {"role": "system", "content": "Eres un asistente."},
        {"role": "user", "content": "¿Aprobado?"},
    ]
    original = copy.deepcopy(messages)
    backend = _make_transformers_backend(json.dumps(payload))

    result = backend.chat_json(messages, schema=schema)
    assert result == payload
    assert messages == original

    passed_messages = backend._generate.call_args.args[0]
    assert passed_messages[0]["role"] == "system"
    assert json.dumps(schema, ensure_ascii=False) in passed_messages[0]["content"]


def test_transformers_chat_json_creates_system_message_when_missing() -> None:
    payload = {"answer": "Proyecto aprobado"}
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    messages = [{"role": "user", "content": "¿Aprobado?"}]
    original = copy.deepcopy(messages)
    backend = _make_transformers_backend(json.dumps(payload))

    result = backend.chat_json(messages, schema=schema)
    assert result == payload
    assert messages == original

    passed_messages = backend._generate.call_args.args[0]
    assert len(passed_messages) == 2
    assert passed_messages[0]["role"] == "system"
    assert json.dumps(schema, ensure_ascii=False) in passed_messages[0]["content"]


def test_transformers_chat_json_without_schema_requests_json() -> None:
    payload = {"answer": "Proyecto aprobado"}
    backend = _make_transformers_backend(json.dumps(payload))

    result = backend.chat_json([{"role": "user", "content": "¿Aprobado?"}])
    assert result == payload
    passed_messages = backend._generate.call_args.args[0]
    assert passed_messages[0]["role"] == "system"
    assert "JSON" in passed_messages[0]["content"]


def test_transformers_chat_json_invalid_raises() -> None:
    backend = _make_transformers_backend("respuesta inválida")
    with pytest.raises(ValueError):
        backend.chat_json([{"role": "user", "content": "hola"}])
