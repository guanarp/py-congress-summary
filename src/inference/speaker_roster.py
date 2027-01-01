from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_MIN_SIMILARITY = 0.80
DEFAULT_PROBABLE_SIMILARITY = 0.55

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
    gender: Optional[str] = None
    aliases: List[str] = field(default_factory=list)

    @property
    def has_verified_gender(self) -> bool:
        return (self.gender or "").upper() in ("M", "F")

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
            gender = str(item["gender"]).strip().upper() if item.get("gender") else None
            aliases = [str(a).strip() for a in item.get("aliases", []) if str(a).strip()]
            entries.append(RosterEntry(name=name, title=title, gender=gender, aliases=aliases))
    return entries


def _token_match_score(norm_query: str, norm_cand: str) -> float:
    """Fuzzy token-subset similarity (handles short spoken names vs. full legal names)."""
    q_tokens = norm_query.split()
    c_tokens = norm_cand.split()
    if not q_tokens or not c_tokens:
        return 0.0
    full_ratio = SequenceMatcher(None, norm_query, norm_cand).ratio()
    if len(q_tokens) < 2:
        return full_ratio

    # Match each query token against a distinct candidate token (without replacement)
    # so repeated spoken tokens like "Rubén Rubén" match "Rubén Rubín" instead of
    # reusing a single "Rubén" token twice.
    remaining = list(c_tokens)
    per_token: List[float] = []
    for qt in q_tokens:
        if not remaining:
            per_token.append(0.0)
            continue
        best_idx = max(
            range(len(remaining)),
            key=lambda idx: SequenceMatcher(None, qt, remaining[idx]).ratio(),
        )
        per_token.append(SequenceMatcher(None, qt, remaining.pop(best_idx)).ratio())
    # Penalize weakly matching tokens heavily so unrelated names do not match.
    if min(per_token) < 0.70:
        return full_ratio
    token_score = sum(per_token) / len(per_token)
    return max(full_ratio, token_score)


def _format_display_name(entry: RosterEntry, *, include_title: Optional[bool] = None) -> str:
    """Return official name with title ONLY when gender/title is verified in the roster."""
    use_title = entry.has_verified_gender if include_title is None else include_title
    if use_title:
        return entry.display_name
    return entry.name


def _best_roster_match(
    raw_name: str,
    roster: List[RosterEntry],
) -> tuple[Optional[RosterEntry], float]:
    norm_query = _normalize_text(_strip_titles(raw_name))
    if not norm_query:
        return None, 0.0

    best_entry: Optional[RosterEntry] = None
    best_score = 0.0

    for entry in roster:
        for cand in [entry.name, *entry.aliases]:
            norm_cand = _normalize_text(_strip_titles(cand))
            if not norm_cand:
                continue
            score = _token_match_score(norm_query, norm_cand)
            if score > best_score:
                best_score = score
                best_entry = entry

    return best_entry, best_score


def normalize_speaker_name(
    raw_name: str,
    roster: List[RosterEntry],
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    include_title: Optional[bool] = None,
) -> str:
    """Match *raw_name* against *roster* using accent-insensitive fuzzy similarity.

    Uses ``entry.title`` automatically only when ``entry.gender`` is verified
    (``"M"`` or ``"F"``); otherwise returns the neutral official name.
    """
    if not raw_name or not roster:
        return raw_name

    best_entry, best_score = _best_roster_match(raw_name, roster)
    if best_entry is not None and best_score >= min_similarity:
        return _format_display_name(best_entry, include_title=include_title)
    return raw_name


def match_speaker_map(
    speaker_map: Dict[str, str],
    roster: List[RosterEntry],
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    probable_similarity: float = DEFAULT_PROBABLE_SIMILARITY,
    include_title: Optional[bool] = None,
) -> Dict[str, Any]:
    """Match *speaker_map* against *roster* and return a JSON-serializable report.

    Statuses per speaker ID:
      - ``"matched"``: score >= *min_similarity* (auto-replaced with official name)
      - ``"probable"``: *probable_similarity* <= score < *min_similarity* (kept as-is, candidate flagged)
      - ``"unmatched"``: score < *probable_similarity* or empty/generic
      - ``"unknown"``: ``SPEAKER_UNKNOWN`` (not matched)
    """
    resolved_map: Dict[str, str] = {}
    details: Dict[str, Dict[str, Any]] = {}
    counts = {"total": len(speaker_map), "matched": 0, "probable": 0, "unmatched": 0, "unknown": 0}

    for sid, raw_name in speaker_map.items():
        if not raw_name or raw_name == sid:
            resolved_map[sid] = raw_name
            status = "unknown" if sid == "SPEAKER_UNKNOWN" else "unmatched"
            counts[status] += 1
            details[sid] = {
                "raw": raw_name,
                "resolved": raw_name,
                "status": status,
                "score": 0.0,
                "candidate": None,
            }
            continue

        best_entry, best_score = _best_roster_match(raw_name, roster)
        candidate = (
            _format_display_name(best_entry, include_title=include_title)
            if best_entry is not None
            else None
        )
        rounded = round(best_score, 3)

        if best_entry is not None and best_score >= min_similarity:
            resolved = candidate or raw_name
            status = "matched"
        elif best_entry is not None and best_score >= probable_similarity:
            resolved = raw_name
            status = "probable"
        else:
            resolved = raw_name
            status = "unmatched"

        resolved_map[sid] = resolved
        counts[status] += 1
        details[sid] = {
            "raw": raw_name,
            "resolved": resolved,
            "status": status,
            "score": rounded,
            "candidate": candidate,
        }

    return {
        "speaker_map": resolved_map,
        "counts": counts,
        "details": details,
    }


def normalize_speaker_map(
    speaker_map: Dict[str, str],
    roster: List[RosterEntry],
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    include_title: Optional[bool] = None,
) -> Dict[str, str]:
    """Normalize every resolved speaker name in *speaker_map* against *roster*."""
    return match_speaker_map(
        speaker_map,
        roster,
        min_similarity=min_similarity,
        include_title=include_title,
    )["speaker_map"]
