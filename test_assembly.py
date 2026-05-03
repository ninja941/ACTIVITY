from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

from parser_engine import extract_pages_from_pdf, parse_document

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
load_dotenv(BASE_DIR / ".env")


def main() -> None:
    pdfs = sorted(INPUT_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit("No PDF found in input/. Add one and rerun.")

    pdf_path = pdfs[0]
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY before running this test.")

    pdf_bytes = pdf_path.read_bytes()
    page_texts, extraction_info = extract_pages_from_pdf(pdf_bytes, prefer_ocr=True)
    result = parse_document(
        page_texts=page_texts,
        filename=pdf_path.name,
        mode="assembly",
        extraction_info=extraction_info,
        api_key=api_key,
        use_ai=True,
        pdf_bytes=pdf_bytes,
    )

    print(json.dumps(result["final_schema"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
