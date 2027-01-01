# TODO

Ideas para después de validar el pipeline sobre sesiones completas reales:

- **Timestamps exactos por cita (`quotes`):** usar la alineación a nivel de palabra de WhisperX para enlazar cada quote al segundo exacto del video (ej. `?t=205`).
- **Exportación de salida:** generar un resumen en Markdown/HTML (y snippets cortos listos para X/Twitter) a partir del JSON final.
- **Empaquetado y docs:** agregar `requirements.txt` / `pyproject.toml` y actualizar `README.md` cuando el flujo esté validado.
- **Banco de voces (opcional):** embeddings de hablantes (`pyannote`) construidos por **promedio ponderado multi-sesión** (no tomar una sola muestra como ground truth; acumular solo turnos con pista explícita + match en el padrón oficial).
- **Falsos merges de diarización (`pyannote`):** detectar/resolver casos donde dos personas distintas comparten el mismo `speaker_id` en sesiones largas (ej. un/a diputado/a mezclado con `Secretaría` en la corrida de 8.5 h).
- **Errores de Whisper en cifras habladas:** investigar una solución robusta para números deformados por ASR (ej. `"1.783.562.000 millones"` en vez de `"1.783.562 millones"` / `1,78 billones`).
- **Padrón de Senadores:** sumar `rosters/senadores_py.json` (y mantener actualizados ambos padrones ante suplencias).
- **Monitorización del padrón:** consumir `roster_report.counts` (`matched`, `probable`, `unmatched`, `unknown`) para monitorear la calidad del nombrado entre sesiones cuando todo esté funcional.
