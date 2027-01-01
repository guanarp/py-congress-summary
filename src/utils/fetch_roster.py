from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_API_URL = "https://datos.congreso.gov.py/opendata/api/data/parlamentario"
DEFAULT_OUTPUT = Path("rosters/diputados_py.json")


def fetch_json(url: str, *, timeout: int = 30) -> Any:
    """Fetch JSON data from the Congreso Nacional Open Data API."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (py-congress-summary)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_records(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("data", "items", "results", "parlamentarios", "records"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
    return []


def _format_name(record: Dict[str, Any]) -> str:
    nombre = str(record.get("nombre") or record.get("nombres") or "").strip()
    apellido = str(record.get("apellido") or record.get("apellidos") or "").strip()
    if nombre and apellido:
        return f"{nombre} {apellido}"
    for key in ("nombreCompleto", "nombre_completo", "denominacion", "name"):
        if record.get(key):
            return str(record[key]).strip()
    return (nombre or apellido).strip()


def build_roster_from_api(
    *,
    api_url: str = DEFAULT_API_URL,
    chamber: str = "diputados",
    limit: int = 500,
    output_path: str | Path = DEFAULT_OUTPUT,
    timeout: int = 30,
) -> Path:
    """Fetch official legislator roster from Congreso Nacional Open Data API."""
    sep = "&" if "?" in api_url else "?"
    url = f"{api_url}{sep}offset=0&limit={limit}"
    payload = fetch_json(url, timeout=timeout)
    records = _extract_records(payload)

    target = chamber.lower()
    default_title = "Senador" if "senad" in target else "Diputado"
    seen = set()
    entries: List[Dict[str, Any]] = []

    for rec in records:
        blob = json.dumps(rec, ensure_ascii=False).lower()
        if target in ("diputados", "diputado") and "diputad" not in blob:
            continue
        if target in ("senadores", "senador") and "senad" not in blob:
            continue

        # Prefer active/current legislators when the API exposes an active flag
        activo = rec.get("activo")
        if isinstance(activo, bool) and not activo:
            continue

        name = _format_name(rec)
        if not name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)

        entry: Dict[str, Any] = {"name": name, "title": default_title}
        partido = rec.get("partido") or rec.get("siglaPartido") or rec.get("bancada")
        if isinstance(partido, str) and partido.strip():
            entry["party"] = partido.strip()
        entries.append(entry)

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducibly fetch official legislator rosters from datos.congreso.gov.py."
    )
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--chamber", choices=["diputados", "senadores"], default="diputados")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--timeout", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_path = build_roster_from_api(
        api_url=args.api_url,
        chamber=args.chamber,
        limit=args.limit,
        output_path=args.out,
        timeout=args.timeout,
    )
    data = json.loads(out_path.read_text(encoding="utf-8"))
    print(f"Saved {len(data)} entries to {out_path}")
    for item in data[:10]:
        print(f"  - {item['name']}")


if __name__ == "__main__":
    main()
