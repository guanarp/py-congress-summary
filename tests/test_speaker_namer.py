from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.inference.llm_utils import LLMBackend
from src.inference.speaker_namer import (
    SpeakerNamer,
    SpeakerTurn,
    build_speaker_map_schema,
    chunk_speaker_turns,
)


# ---------------------------------------------------------------------------
# build_speaker_map_schema
# ---------------------------------------------------------------------------


def test_build_speaker_map_schema_structure() -> None:
    ids = ["SPEAKER_00", "SPEAKER_01"]
    schema = build_speaker_map_schema(ids)

    assert schema["type"] == "object"
    assert schema["required"] == ["speakers"]
    assert schema["additionalProperties"] is False

    speakers = schema["properties"]["speakers"]
    assert speakers["required"] == ids
    assert speakers["additionalProperties"] is False
    for sid in ids:
        assert speakers["properties"][sid]["type"] == "string"


# ---------------------------------------------------------------------------
# chunk_speaker_turns
# ---------------------------------------------------------------------------


def _make_four_turns() -> list[SpeakerTurn]:
    # Format: "[A | 0.0s-1.0s]: 0123456789" -> 27 chars + 1 newline = 28 chars
    return [
        SpeakerTurn("A", 0.0, 1.0, "0123456789"),
        SpeakerTurn("B", 1.0, 2.0, "0123456789"),
        SpeakerTurn("C", 2.0, 3.0, "0123456789"),
        SpeakerTurn("D", 3.0, 4.0, "0123456789"),
    ]


@pytest.mark.parametrize(
    ("max_chars", "overlap_turns", "expected_ids"),
    [
        (60, 0, [["A", "B"], ["C", "D"]]),
        (60, 1, [["A", "B"], ["B", "C"], ["C", "D"]]),
        (60, 2, [["A", "B"], ["B", "C"], ["C", "D"]]),
        (200, 1, [["A", "B", "C", "D"]]),
    ],
)
def test_chunk_speaker_turns_overlap_and_grouping(
    max_chars: int,
    overlap_turns: int,
    expected_ids: list[list[str]],
) -> None:
    chunks = chunk_speaker_turns(
        _make_four_turns(),
        max_chars=max_chars,
        overlap_turns=overlap_turns,
    )
    assert [[t.speaker_id for t in chunk] for chunk in chunks] == expected_ids


def test_chunk_speaker_turns_empty() -> None:
    assert chunk_speaker_turns([]) == []


@pytest.mark.parametrize(
    ("max_chars", "overlap_turns"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
    ],
)
def test_chunk_speaker_turns_invalid_params(max_chars: int, overlap_turns: int) -> None:
    with pytest.raises(ValueError):
        chunk_speaker_turns(_make_four_turns(), max_chars=max_chars, overlap_turns=overlap_turns)


def test_chunk_speaker_turns_overlap_exceeding_budget() -> None:
    # Two turns of ~38 chars each with max_chars=60, overlap_turns=1
    turns = [
        SpeakerTurn("A", 0.0, 1.0, "x" * 20),
        SpeakerTurn("B", 1.0, 2.0, "y" * 20),
    ]
    chunks = chunk_speaker_turns(turns, max_chars=60, overlap_turns=1)
    assert [[t.speaker_id for t in chunk] for chunk in chunks] == [["A"], ["B"]]


# ---------------------------------------------------------------------------
# identify_speakers
# ---------------------------------------------------------------------------


def test_identify_speakers_merges_chunks_without_overwriting() -> None:
    mock_backend = MagicMock(spec=LLMBackend)
    mock_backend.chat_json.side_effect = [
        {
            "speakers": {
                "SPEAKER_00": "Juan Pérez",
                "SPEAKER_01": "SPEAKER_01",
            }
        },
        {
            "speakers": {
                "SPEAKER_00": "Carlos López",
                "SPEAKER_01": "María González",
                "SPEAKER_02": "",
            }
        },
    ]

    turns = [
        SpeakerTurn("SPEAKER_00", 0.0, 2.0, "a" * 30),
        SpeakerTurn("SPEAKER_01", 2.0, 4.0, "b" * 30),
        SpeakerTurn("SPEAKER_00", 4.0, 6.0, "d" * 30),
        SpeakerTurn("SPEAKER_01", 6.0, 8.0, "e" * 30),
        SpeakerTurn("SPEAKER_02", 8.0, 10.0, "c" * 30),
    ]

    namer = SpeakerNamer(mock_backend)
    resolved = namer.identify_speakers(turns, max_chars=175, overlap_turns=0)

    assert resolved == {
        "SPEAKER_00": "Juan Pérez",
        "SPEAKER_01": "María González",
        "SPEAKER_02": "SPEAKER_02",
    }


# ---------------------------------------------------------------------------
# label_turns
# ---------------------------------------------------------------------------


def test_label_turns_mutates_in_place_without_calling_llm() -> None:
    mock_backend = MagicMock(spec=LLMBackend)
    namer = SpeakerNamer(mock_backend)

    t0 = SpeakerTurn("SPEAKER_00", 0.0, 1.0, "Texto 0")
    t1 = SpeakerTurn("SPEAKER_01", 1.0, 2.0, "Texto 1")
    t2 = SpeakerTurn("SPEAKER_00", 2.0, 3.0, "Texto 2")
    turns = [t0, t1, t2]

    result = namer.label_turns(turns, speaker_map={"SPEAKER_00": "Juan Pérez"})

    assert result is turns
    assert [t.speaker_name for t in turns] == ["Juan Pérez", "SPEAKER_01", "Juan Pérez"]
    assert [(t.start, t.end, t.text) for t in turns] == [
        (0.0, 1.0, "Texto 0"),
        (1.0, 2.0, "Texto 1"),
        (2.0, 3.0, "Texto 2"),
    ]
    mock_backend.chat_json.assert_not_called()


def test_label_turns_with_empty_explicit_map_does_not_call_llm() -> None:
    mock_backend = MagicMock(spec=LLMBackend)
    namer = SpeakerNamer(mock_backend)
    turns = [SpeakerTurn("SPEAKER_00", 0.0, 1.0, "Texto")]

    namer.label_turns(turns, speaker_map={})

    assert turns[0].speaker_name == "SPEAKER_00"
    mock_backend.chat_json.assert_not_called()
