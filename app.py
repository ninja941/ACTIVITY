from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request
from dotenv import load_dotenv

from parser_engine import build_final_schema, extract_pages_from_pdf, parse_document

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
AUTO_SAVE_DIR = Path(os.environ.get("JSON_AUTO_SAVE_DIR", str(Path.home() / "Downloads"))).expanduser()
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.post("/api/extract")
def extract() -> Any:
    uploaded = request.files.get("file")
    manual_steps_raw = (request.form.get("manual_steps") or "").strip()
    mode = (request.form.get("mode") or "auto").strip().lower()
    use_ai = (request.form.get("use_ai") or "1").strip().lower() not in {"0", "false", "off", "no"}
    if mode not in {"auto", "recipe", "catalog", "generic", "assembly"}:
        mode = "auto"

    manual_steps = _parse_manual_steps(manual_steps_raw)
    if manual_steps:
        detected_type = mode if mode != "auto" else "generic"
        filename = _resolve_manual_filename(uploaded)
        final_schema = build_final_schema(
            filename=filename,
            doc_id=None,
            domain=detected_type,
            steps=manual_steps,
        )
        steps_payload = [
            {
                "order": idx,
                "page": 1,
                "text": text,
                "confidence": 1.0,
                "type": "procedure_step",
            }
            for idx, text in enumerate(manual_steps, start=1)
        ]
        payload: Dict[str, Any] = {
            "document": {
                "filename": filename,
                "title": Path(filename).stem,
                "detected_type": detected_type,
                "mode_requested": mode,
                "page_count": 1,
            },
                "extraction": {
                    "method": "manual_input",
                    "ai": {
                        "provider": "openai",
                        "enabled": False,
                        "used": False,
                        "method": None,
                    },
                },
            "summary": {
                "step_count": len(steps_payload),
                "block_count": len(steps_payload),
                "average_step_confidence": 1.0 if steps_payload else 0.0,
            },
            "sections": [],
            "steps": steps_payload,
            "blocks": [
                {
                    "id": idx,
                    "page": 1,
                    "type": "procedure_step",
                    "label": "procedure",
                    "text": step["text"],
                    "confidence": 1.0,
                }
                for idx, step in enumerate(steps_payload, start=1)
            ],
            "warnings": [],
            "final_schema": final_schema,
        }
        payload["saved_json_path"] = str(_auto_save_json(final_schema, filename))
        return jsonify(payload)

    if uploaded is None:
        return jsonify({"error": "Provide a PDF or paste manual steps."}), 400

    filename = uploaded.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported in this version."}), 400

    pdf_bytes = uploaded.read()
    if not pdf_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    try:
        page_texts, extraction_info = extract_pages_from_pdf(pdf_bytes, prefer_ocr=(mode == "assembly"))
        result: Dict[str, Any] = parse_document(
            page_texts,
            filename,
            mode=mode,
            extraction_info=extraction_info,
            api_key=None,
            use_ai=use_ai,
            pdf_bytes=pdf_bytes,
            doc_id=None,
        )
        result["saved_json_path"] = str(_auto_save_json(result.get("final_schema", {}), filename))
        return jsonify(result)
    except Exception as exc:  # pragma: no cover - runtime protection for malformed PDFs
        return jsonify({"error": f"Failed to parse PDF: {exc}"}), 500


@app.get("/api/health")
def health() -> Any:
    return jsonify({"ok": True})


def _parse_manual_steps(raw_text: str) -> List[str]:
    text = raw_text.replace("\r", "\n").strip()
    if not text:
        return []

    lines = [line.strip() for line in text.split("\n") if line.strip()]

    if len(lines) == 1:
        parts = re.split(r"\s+(?=(?:step\s*\d+[:.)-]?|\d{1,3}[.)-])\s*)", lines[0], flags=re.IGNORECASE)
        parts = [part.strip() for part in parts if part.strip()]
        if len(parts) > 1:
            lines = parts

    parsed: List[str] = []
    for line in lines:
        cleaned = re.sub(r"^\s*(?:step\s*\d+[:.)-]?|\d{1,3}[.)-]|[-*•]+)\s*", "", line, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" -")
        if cleaned:
            parsed.append(cleaned)

    return parsed


def _resolve_manual_filename(uploaded: Any) -> str:
    if uploaded and getattr(uploaded, "filename", ""):
        filename = str(uploaded.filename).strip()
        if filename:
            return filename

    return "manual_input.txt"


def _auto_save_json(final_schema: Dict[str, Any], source_filename: str) -> Path:
    stem = Path(source_filename or "document").stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "document"
    candidate_dirs = [AUTO_SAVE_DIR, BASE_DIR / "saved_json"]

    for directory in candidate_dirs:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            out_path = directory / f"extracted_{safe_stem}.json"
            suffix = 1
            while out_path.exists():
                out_path = directory / f"extracted_{safe_stem}_{suffix}.json"
                suffix += 1
            out_path.write_text(json.dumps(final_schema, indent=2, ensure_ascii=False), encoding="utf-8")
            return out_path
        except OSError:
            continue

    raise OSError("Unable to save JSON output file.")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
