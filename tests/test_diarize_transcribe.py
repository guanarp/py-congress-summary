from __future__ import annotations

from src.inference.diarize_transcribe import merge_consecutive_turns


def test_merge_consecutive_turns_basic() -> None:
    segments = [
        {"speaker": "A", "start": 0, "end": 2, "text": "Buenos días."},
        {"speaker": "A", "start": 2, "end": 4, "text": "Iniciamos la sesión."},
        {"speaker": "B", "start": 4, "end": 6, "text": "Gracias, presidente."},
        {"speaker": "A", "start": 6, "end": 8, "text": "Adelante."},
    ]
    turns = merge_consecutive_turns(segments)
    assert [(t.speaker_id, t.start, t.end, t.text) for t in turns] == [
        ("A", 0.0, 4.0, "Buenos días. Iniciamos la sesión."),
        ("B", 4.0, 6.0, "Gracias, presidente."),
        ("A", 6.0, 8.0, "Adelante."),
    ]


def test_merge_consecutive_turns_missing_speaker_uses_default() -> None:
    segments = [
        {"start": 0, "end": 1, "text": "Hola"},
        {"start": 1, "end": 2, "text": "todos"},
    ]
    turns = merge_consecutive_turns(segments)
    assert len(turns) == 1
    assert turns[0].speaker_id == "SPEAKER_UNKNOWN"
    assert turns[0].start == 0.0
    assert turns[0].end == 2.0
    assert turns[0].text == "Hola todos"


def test_merge_consecutive_turns_ignores_empty_and_whitespace() -> None:
    segments = [
        {"speaker": "A", "start": 0, "end": 1, "text": "Primero."},
        {"speaker": "B", "start": 1, "end": 2, "text": "   "},
        {"speaker": "C", "start": 2, "end": 3, "text": ""},
        {"speaker": "A", "start": 3, "end": 4, "text": "Segundo."},
    ]
    turns = merge_consecutive_turns(segments)
    assert [(t.speaker_id, t.start, t.end, t.text) for t in turns] == [
        ("A", 0.0, 4.0, "Primero. Segundo."),
    ]


def test_merge_consecutive_turns_empty_list() -> None:
    assert merge_consecutive_turns([]) == []
