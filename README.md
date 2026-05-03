# PDF Procedure Extractor

Upload a PDF and extract ordered procedural text (steps/items), even when the document does not explicitly use headings like `Steps` or `Instructions`.

## Features
- PDF upload web UI
- Structure-first parsing (ordered markers, bullet patterns, action lines, sequence cues)
- Auto document-type inference (`recipe`, `catalog`, `generic`)
- Optional Gemini AI cleanup (with local heuristic fallback)
- Structured JSON output with confidence scores
- Download extracted JSON from the browser
- Optional OCR fallback if `tesseract` is installed

## Run
```bash
cd /Users/niranjan/Desktop/AP
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# required by pdf2image
brew install poppler
# optional for Gemini AI cleanup:
# export GOOGLE_API_KEY="your_key_here"
python3 app.py
```

Open `http://127.0.0.1:5000`.

## API
`POST /api/extract` (multipart form):
- `file`: PDF
- `mode`: `auto` | `recipe` | `catalog` | `assembly` | `generic`
- `api_key`: optional Gemini key override for this request
- `use_ai`: `1` or `0` (default `1`)

Returns JSON including:
- `document`
- `summary`
- `sections`
- `steps`
- `blocks`
- `warnings`

## Notes
- This MVP focuses on text-based PDFs.
- If OCR is unavailable, scanned/image-only PDFs may return sparse results.

## Assembly Test (Vision)
Place a PDF in `input/`, then run:

```bash
cd /Users/niranjan/Desktop/AP
export GOOGLE_API_KEY="your_key_here"
python3 test_assembly.py
```

This prints the wrapped final schema JSON:

```json
{
  "<filename>.pdf": [
    {
      "doc_id": "<filename without extension>",
      "domain": "assembly",
      "steps": ["..."]
    }
  ]
}
```
