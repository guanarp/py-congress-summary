from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_MIN_SIMILARITY = 0.80

_TITLE_PREFIX_RE = re.compile(
    r"^\s*(?:honorable\s+)?(?:diputad[oa]|senador(?:a)?|ministr[oa]|doctor(?:a)?|"
    r"licenciad[oa]|ingenier[oa]|abogad[oa]|embajador(?:a)?|nacional)\b[\s.,]*",
    re.IGNORECASE,
)


@dataclass
class RosterEntry:
    """Official legislator/authority record for post-LLM name normalization."""

    name: str
    title: Optional[str] = None
    aliases: List[str] = field(default_factory=list)

    @property
    def display_name(self) -> str:
        if self.title and not self.name.lower().startswith(self.title.lower()):
            return f"{self.title} {self.name}"
        return self.name


def _normalize_text(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text.lower())
    no_accents = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", no_accents)
    return re.sub(r"\s+", " ", cleaned).strip()


def _strip_titles(text: str) -> str:
    stripped = text.strip()
    while True:
        updated = _TITLE_PREFIX_RE.sub("", stripped)
        if updated == stripped:
            return stripped.strip()
        stripped = updated


def load_roster(path: str | Path) -> List[RosterEntry]:
    """Load a roster JSON file.

    Accepts either a list of strings (e.g. ``["Rubén Rubín", "Carlos Pereira"]``)
    or a list of objects (e.g. ``{"name": "Rubén Rubín", "title": "Diputado", "aliases": [...]}``).
    """
    raw = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Roster JSON must be a list of strings or objects.")

    entries: List[RosterEntry] = []
    for item in raw:
        if isinstance(item, str):
            name = item.strip()
            if name:
                entries.append(RosterEntry(name=name))
        elif isinstance(item, dict):
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            title = str(item["title"]).strip() if item.get("title") else None
            aliases = [str(a).strip() for a in item.get("aliases", []) if str(a).strip()]
            entries.append(RosterEntry(name=name, title=title, aliases=aliases))
    return entries


def normalize_speaker_name(
    raw_name: str,
    roster: List[RosterEntry],
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> str:
    """Match *raw_name* against *roster* using accent-insensitive fuzzy similarity.

    Returns the official ``display_name`` on a strong match, otherwise returns *raw_name* unchanged.
    """
    if not raw_name or not roster:
        return raw_name

    norm_query = _normalize_text(_strip_titles(raw_name))
    if not norm_query:
        return raw_name

    best_entry: Optional[RosterEntry] = None
    best_score = 0.0

    for entry in roster:
        candidates = [entry.name, *entry.aliases]
        for cand in candidates:
            norm_cand = _normalize_text(_strip_titles(cand))
            if not norm_cand:
                continue
            score = SequenceMatcher(None, norm_query, norm_cand).ratio()
            if score > best_score:
                best_score = score
                best_entry = entry

    if best_entry is not None and best_score >= min_similarity:
        return best_entry.display_name
    return raw_name


def normalize_speaker_map(
    speaker_map: Dict[str, str],
    roster: List[RosterEntry],
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> Dict[str, str]:
    """Normalize every resolved speaker name in *speaker_map* against *roster*."""
    return {
        sid: (
            name
            if not name or name == sid
            else normalize_speaker_name(name, roster, min_similarity=min_similarity)
        )
        for sid, name in speaker_map.items()
    }
