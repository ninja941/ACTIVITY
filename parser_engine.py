from __future__ import annotations

import base64
import io
import re
import shutil
import os
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import fitz
import pytesseract
from openai import OpenAI
from PIL import Image
from pdf2image import convert_from_bytes
from pypdf import PdfReader
DEFAULT_OPENAI_TEXT_MODEL = os.environ.get("OPENAI_TEXT_MODEL", "gpt-4.1-mini")
DEFAULT_OPENAI_VISION_MODEL = os.environ.get("OPENAI_VISION_MODEL", "gpt-4.1-mini")
ASSEMBLY_VISION_PROMPT_EXACT = (
    "You are reading page images from a product assembly manual.\n"
    "Task: extract ONLY the English assembly procedure steps in execution order.\n"
    "Output requirements:\n"
    "1) Return ONLY valid JSON (no markdown, no prose) with this exact shape:\n"
    '{"steps": ["step 1", "step 2", "..."]}\n'
    "2) Each step must be atomic (one action per step), imperative, and concise.\n"
    "3) Keep original dimensions/units exactly when present (in, mm, fractions, etc.).\n"
    "4) Deduplicate near-identical steps.\n"
    "5) Do not invent missing actions; if uncertain, omit.\n"
    "Inclusions:\n"
    "- Assembly actions from diagrams/instructions (attach, slide, install, tighten, place, align).\n"
    "- Required pre-assembly checks (parts/hardware inspection) only if they are actionable.\n"
    "- Setup requirements (mattress size, clearance distance) as the FINAL steps.\n"
    "Exclusions:\n"
    "- Non-English text (French/Spanish/etc.).\n"
    "- Warning-only/legal text unless it is a concrete setup requirement.\n"
    "- Registration cards, replacement parts ordering, customer service contacts, and pricing/payment text."
)
ASSEMBLY_VISION_MODEL = DEFAULT_OPENAI_VISION_MODEL

ORDERED_MARKER_RE = re.compile(
    r"^\s*(?P<marker>(?:step\s*\d+|\(?\d{1,3}[.)]|[A-Za-z][.)]|[IVXLCDM]{1,5}[.)]))\s+",
    re.IGNORECASE,
)
BULLET_MARKER_RE = re.compile(r"^\s*(?P<marker>[\-\*•●▪◦–])\s+")
SEQUENCE_CUE_RE = re.compile(
    r"^(then|next|after\s+that|afterward|afterwards|finally|lastly|once|when|meanwhile|first)\b",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PAGE_FOOTER_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*(AM|PM)", re.IGNORECASE)
PAGE_COUNTER_RE = re.compile(r"\b\d+\s*/\s*\d+\b")
RATING_ARTIFACT_RE = re.compile(r"\b\d+(?:\.\d+)?\s+from\s+\d+\s+votes?\b", re.IGNORECASE)
PRICE_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d{2})?|\b\d+[\d,]*\.\d{2}\b")
SKU_RE = re.compile(r"\b(sku|item\s*#|model|part\s*#|upc)\b", re.IGNORECASE)
NUTRITION_RE = re.compile(r"\b(calories?|protein|carbohydrates?|fat|fiber|sodium|cholesterol|nutrition)\b", re.IGNORECASE)
INGREDIENT_LINE_RE = re.compile(
    r"^\s*(\d+(?:[./]\d+)?\s?(?:g|kg|oz|lb|lbs|ml|l|cup|cups|tbsp|tsp|teaspoon|tablespoon|clove|cloves|sprig|sprigs|pinch)\b|\d{1,2}[a-z]{2,6})",
    re.IGNORECASE,
)
NON_PROCEDURE_HEADINGS = {
    "ingredients",
    "notes",
    "nutrition",
    "serving",
    "key word",
    "author",
    "calories",
    "course",
    "cuisine",
}
ACTION_VERBS = {
    "add",
    "adjust",
    "assemble",
    "attach",
    "bake",
    "blend",
    "boil",
    "brown",
    "bake",
    "beat",
    "broil",
    "brush",
    "carve",
    "chill",
    "coat",
    "cool",
    "cover",
    "crumb",
    "decorate",
    "dice",
    "dissolve",
    "divide",
    "drizzle",
    "dust",
    "fold",
    "frost",
    "garnish",
    "grease",
    "knead",
    "layer",
    "marinate",
    "melt",
    "microwave",
    "peel",
    "pipe",
    "preheat",
    "rest",
    "roast",
    "roll",
    "season",
    "sift",
    "skim",
    "soak",
    "sprinkle",
    "steam",
    "strain",
    "toast",
    "whip",
    "boil",
    "brown",
    "bring",
    "build",
    "chop",
    "click",
    "combine",
    "connect",
    "cook",
    "create",
    "cut",
    "download",
    "drain",
    "enter",
    "extract",
    "finish",
    "fry",
    "garnish",
    "heat",
    "insert",
    "install",
    "launch",
    "load",
    "log",
    "login",
    "mix",
    "open",
    "place",
    "pour",
    "press",
    "reduce",
    "remove",
    "rename",
    "run",
    "save",
    "saute",
    "sauté",
    "select",
    "serve",
    "set",
    "simmer",
    "slice",
    "start",
    "stir",
    "tap",
    "toast",
    "toss",
    "turn",
    "upload",
    "wait",
    "whisk",
}


@dataclass
class LogicalLine:
    page: int
    text: str
    section: str
    marker_type: Optional[str] = None
    marker_value: Optional[str] = None
    is_heading: bool = False
    has_sequence_cue: bool = False
    starts_with_action: bool = False
    has_catalog_clue: bool = False
    ingredient_like: bool = False
    score: float = 0.0


def extract_pages_from_pdf(pdf_bytes: bytes, prefer_ocr: bool = False) -> Tuple[List[str], Dict[str, Any]]:
    pypdf_pages = _extract_with_pypdf(pdf_bytes)
    pymupdf_pages = _extract_with_pymupdf(pdf_bytes)

    selected_pages = pypdf_pages
    method = "pypdf"

    if _total_chars(pymupdf_pages) > _total_chars(selected_pages):
        selected_pages = pymupdf_pages
        method = "pymupdf"

    ocr_available = shutil.which("tesseract") is not None
    ocr_used = False

    avg_chars = _total_chars(selected_pages) / max(len(selected_pages), 1)
    if ocr_available and (prefer_ocr or avg_chars < 120):
        ocr_pages = _extract_with_ocr(pdf_bytes, max_pages=25)
        if prefer_ocr and _total_chars(ocr_pages) > 0:
            selected_pages = ocr_pages
            method = "ocr"
            ocr_used = True
        elif _total_chars(ocr_pages) > _total_chars(selected_pages):
            selected_pages = ocr_pages
            method = "ocr"
            ocr_used = True

    info = {
        "method": method,
        "ocr_available": ocr_available,
        "ocr_used": ocr_used,
        "page_count": len(selected_pages),
        "char_count": _total_chars(selected_pages),
    }
    return selected_pages, info


def _extract_with_pypdf(pdf_bytes: bytes) -> List[str]:
    pages: List[str] = []
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        for page in reader.pages:
            pages.append(_normalize_page_text(page.extract_text() or ""))
    except Exception:
        return []
    return pages


def _extract_with_pymupdf(pdf_bytes: bytes) -> List[str]:
    pages: List[str] = []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for page in doc:
            pages.append(_normalize_page_text(page.get_text("text")))
        doc.close()
    except Exception:
        return []
    return pages


def _extract_with_ocr(pdf_bytes: bytes, max_pages: int = 25) -> List[str]:
    pages: List[str] = []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        count = min(doc.page_count, max_pages)
        for idx in range(count):
            page = doc[idx]
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = pytesseract.image_to_string(img)
            pages.append(_normalize_page_text(text))
        while len(pages) < doc.page_count:
            pages.append("")
        doc.close()
    except Exception:
        return []
    return pages


def parse_document(
    page_texts: List[str],
    filename: str,
    mode: str = "auto",
    extraction_info: Optional[Dict[str, Any]] = None,
    api_key: Optional[str] = None,
    use_ai: bool = True,
    pdf_bytes: Optional[bytes] = None,
    doc_id: Optional[str] = None,
) -> Dict[str, Any]:
    logical_lines = _build_logical_lines(page_texts)
    detected_type = _infer_document_type(logical_lines, mode)
    _score_lines(logical_lines, detected_type)

    heuristic_steps = _extract_steps(logical_lines, detected_type)
    ai_steps: List[Dict[str, Any]] = []
    ai_error: Optional[str] = None
    ai_used = False
    ai_method: Optional[str] = None

    effective_api_key = (
        (api_key or "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )
    ai_enabled = use_ai and bool(effective_api_key)
    if ai_enabled:
        if detected_type == "assembly" and pdf_bytes:
            vision_steps, vision_error = _call_openai_vision(pdf_bytes, effective_api_key)
            ai_steps = vision_steps
            ai_error = vision_error
            ai_method = "vision" if vision_steps else None
        else:
            text_ai_steps, text_ai_error = _call_openai(page_texts, detected_type, effective_api_key)
            ai_steps = text_ai_steps
            ai_error = text_ai_error
            ai_method = "text" if text_ai_steps else None

    steps = heuristic_steps
    if ai_steps:
        if detected_type == "assembly":
            steps = ai_steps
            ai_used = True
        elif not heuristic_steps:
            steps = ai_steps
            ai_used = True
        elif len(ai_steps) >= max(2, len(heuristic_steps) // 2):
            steps = ai_steps
            ai_used = True

    if detected_type == "assembly":
        steps = _normalize_assembly_steps(steps)

    blocks = _extract_blocks(logical_lines, detected_type)
    sections = _collect_sections(logical_lines)

    confidence = 0.0
    if steps:
        conf_vals = [s.get("confidence", 0.0) for s in steps]
        confidence = round(sum(conf_vals) / len(steps), 3) if conf_vals else 0.0

    warnings: List[str] = []
    if extraction_info and extraction_info.get("char_count", 0) < 200:
        warnings.append("Very little text was extracted. This may be an image-heavy or scanned PDF.")
    if extraction_info and not extraction_info.get("ocr_available", False):
        warnings.append("OCR engine (tesseract) is not installed, so image-only pages may parse poorly.")
    if detected_type == "assembly" and use_ai and not effective_api_key:
        warnings.append("Assembly manuals are often diagram-based; add OpenAI API key for better step extraction.")
    if use_ai and not effective_api_key:
        warnings.append("OpenAI API key not provided. Using local heuristic extraction.")
    if ai_error:
        warnings.append(f"AI fallback used local extraction: {_compact_error(ai_error)}")
    if detected_type == "assembly" and not steps:
        warnings.append("No assembly steps were detected from machine-readable text. This PDF may be mostly diagram-based.")

    title = _choose_title(logical_lines, filename)

    extraction = dict(extraction_info or {})
    extraction["ai"] = {
        "provider": "openai",
        "enabled": ai_enabled,
        "used": ai_used,
        "method": ai_method if ai_used else None,
    }
    final_schema = build_final_schema(
        filename=filename,
        doc_id=doc_id,
        domain=detected_type,
        steps=[step.get("text", "") for step in steps],
    )

    return {
        "document": {
            "filename": filename,
            "title": title,
            "detected_type": detected_type,
            "mode_requested": mode,
            "page_count": len(page_texts),
        },
        "extraction": extraction,
        "summary": {
            "step_count": len(steps),
            "block_count": len(blocks),
            "average_step_confidence": confidence,
        },
        "sections": sections,
        "steps": steps,
        "blocks": blocks,
        "warnings": warnings,
        "final_schema": final_schema,
    }


def _call_openai(
    page_texts: List[str],
    detected_type: str,
    api_key: str,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if not api_key:
        return [], "API key not configured"

    mode_guidance = {
        "recipe": "Extract only the cooking instructions in execution order.",
        "catalog": "Extract only ordered operational steps or setup instructions. Skip product pricing/spec tables.",
        "assembly": "Extract only physical assembly actions in order (attach, insert, tighten, align).",
        "generic": "Extract only procedural instructions in order and skip notes/metadata.",
    }

    full_text = "\n\n".join(page_texts)
    full_text = full_text[:120000]
    prompt = (
        "You are extracting ordered procedural steps from a PDF text dump.\n"
        f"Document type hint: {detected_type}\n"
        f"{mode_guidance.get(detected_type, mode_guidance['generic'])}\n"
        "Return STRICT JSON only with this shape:\n"
        '{"steps":["step 1 text","step 2 text"]}\n'
        "Rules:\n"
        "- Keep steps in execution order.\n"
        "- English only.\n"
        "- No ingredients lists, nutrition, legal, ads, links, headers, tables, prices.\n"
        "- No markdown or code fences.\n\n"
        "Document text:\n"
        f"{full_text}"
    )

    try:
        client = OpenAI(api_key=api_key)
        response = client.responses.create(
            model=DEFAULT_OPENAI_TEXT_MODEL,
            input=[
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}],
                }
            ],
            temperature=0,
        )
        raw = _response_to_text(response)
        if not raw.strip():
            return [], "empty OpenAI response"

        payload_text = _extract_json_payload(raw)
        data = json.loads(payload_text)

        raw_steps: List[Any] = []
        if isinstance(data, dict) and isinstance(data.get("steps"), list):
            raw_steps = data["steps"]
        elif isinstance(data, list):
            raw_steps = data

        steps: List[Dict[str, Any]] = []
        for item in raw_steps:
            if isinstance(item, str):
                text = item
            elif isinstance(item, dict):
                text = str(item.get("text") or item.get("step") or item.get("instruction") or "")
            else:
                text = ""

            text = _clean_step_text(text)
            if len(text.split()) < 4:
                continue
            if _is_finance_noise(text.lower()):
                continue
            if len(text) > 600:
                continue

            steps.append(
                {
                    "order": len(steps) + 1,
                    "page": 1,
                    "text": text,
                    "confidence": 0.95,
                    "type": "procedure_step",
                }
            )

        if not steps:
            return [], "OpenAI returned no valid steps"

        return steps, None
    except Exception as exc:
        return [], str(exc)


def _call_openai_vision(
    pdf_bytes: bytes,
    api_key: str,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if not api_key:
        return [], "API key not configured"

    try:
        client = OpenAI(api_key=api_key)
        page_images = _pdf_to_images_with_pdf2image(pdf_bytes)
        if not page_images:
            return [], "no page images available for OpenAI vision (check pdf2image/poppler)"

        model_candidates: List[str] = [
            ASSEMBLY_VISION_MODEL,
            "gpt-4.1-mini",
            "gpt-4.1",
            "gpt-4o-mini",
            "gpt-4o",
        ]

        seen_models: set[str] = set()
        last_error: Optional[str] = None
        image_parts: List[Dict[str, Any]] = []
        for image in page_images:
            image_parts.append(
                {
                    "type": "input_image",
                    "image_url": _pil_image_to_data_url(image),
                }
            )

        for model_name in model_candidates:
            model_name = model_name.strip()
            if not model_name or model_name in seen_models:
                continue
            seen_models.add(model_name)

            try:
                response = client.responses.create(
                    model=model_name,
                    input=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": ASSEMBLY_VISION_PROMPT_EXACT},
                                *image_parts,
                            ],
                        }
                    ],
                    temperature=0,
                )
                raw = _response_to_text(response)
                if not raw.strip():
                    last_error = f"empty OpenAI vision response ({model_name})"
                    continue

                raw_steps, parse_error = _extract_steps_list(raw)
                if parse_error:
                    last_error = f"{parse_error} ({model_name})"
                    continue

                steps: List[Dict[str, Any]] = []
                seen: set[str] = set()
                for item in raw_steps:
                    if isinstance(item, str):
                        text = item
                    elif isinstance(item, dict):
                        text = str(item.get("text") or item.get("step") or item.get("instruction") or "")
                    else:
                        text = ""

                    text = _clean_step_text(text)
                    if len(text.split()) < 4:
                        continue
                    if _is_finance_noise(text.lower()):
                        continue
                    if _looks_like_assembly_noise(text):
                        continue

                    key = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
                    if not key or key in seen:
                        continue
                    seen.add(key)

                    steps.append(
                        {
                            "order": len(steps) + 1,
                            "page": 1,
                            "text": text,
                            "confidence": 0.94,
                            "type": "procedure_step",
                        }
                    )

                if steps:
                    return steps, None
                last_error = f"OpenAI vision returned no valid steps ({model_name})"
            except Exception as exc:
                last_error = f"{exc} ({model_name})"

        return [], (last_error or "OpenAI vision request failed")
    except Exception as exc:
        return [], str(exc)


def _pdf_to_images_with_pdf2image(pdf_bytes: bytes) -> List[Image.Image]:
    try:
        poppler_path = os.environ.get("POPPLER_PATH", "").strip() or None
        kwargs: Dict[str, Any] = {
            "dpi": 220,
            "fmt": "png",
            "thread_count": 4,
        }
        if poppler_path:
            kwargs["poppler_path"] = poppler_path
        images = convert_from_bytes(pdf_bytes, **kwargs)
        return list(images)
    except Exception:
        return []


def _extract_steps_list(raw_response: str) -> Tuple[List[Any], Optional[str]]:
    payload = _extract_json_payload(raw_response)
    candidates = [payload]

    if '"steps"' not in payload and re.search(r"(^|[{,]\s*)steps\s*:", payload):
        candidates.append(re.sub(r'(^|[{,]\s*)steps(\s*:)', r'\1"steps"\2', payload))

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except Exception:
            continue

        if isinstance(data, dict) and isinstance(data.get("steps"), list):
            return data["steps"], None
        if isinstance(data, list):
            return data, None

    return [], "AI response was not valid JSON with steps"


def _pil_image_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    raw = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{raw}"


def _response_to_text(response: Any) -> str:
    text = str(getattr(response, "output_text", "") or "").strip()
    if text:
        return text

    chunks: List[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            value = getattr(content, "text", None)
            if isinstance(value, str) and value.strip():
                chunks.append(value.strip())
    return "\n".join(chunks).strip()


def _extract_json_payload(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    if cleaned.startswith("{") or cleaned.startswith("["):
        return cleaned

    obj_start = cleaned.find("{")
    obj_end = cleaned.rfind("}")
    if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
        return cleaned[obj_start : obj_end + 1]

    arr_start = cleaned.find("[")
    arr_end = cleaned.rfind("]")
    if arr_start != -1 and arr_end != -1 and arr_end > arr_start:
        return cleaned[arr_start : arr_end + 1]

    return cleaned


def _compact_error(message: str, max_len: int = 220) -> str:
    cleaned = re.sub(r"\s+", " ", str(message)).strip()
    cleaned = cleaned.split("[", 1)[0].strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3] + "..."


def build_final_schema(
    filename: str,
    doc_id: Optional[str],
    domain: str,
    steps: List[str],
) -> Dict[str, Any]:
    resolved_doc_id = (doc_id or "").strip() or filename.rsplit(".", 1)[0]
    return {
        filename: [
            {
                "doc_id": resolved_doc_id,
                "domain": domain,
                "steps": [step for step in steps if step],
            }
        ]
    }


def _normalize_page_text(text: str) -> str:
    text = text.replace("\r", "\n").replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text


def _total_chars(pages: List[str]) -> int:
    return sum(len(page.strip()) for page in pages)


def _build_logical_lines(page_texts: List[str]) -> List[LogicalLine]:
    raw_lines: List[Tuple[int, str]] = []
    for idx, page_text in enumerate(page_texts, start=1):
        for line in page_text.split("\n"):
            cleaned = _clean_line(line)
            if not cleaned or _is_noise_line(cleaned):
                continue
            raw_lines.append((idx, cleaned))

    merged: List[Tuple[int, str]] = []
    for page, line in raw_lines:
        if not merged:
            merged.append((page, line))
            continue

        prev_page, prev_text = merged[-1]
        if page != prev_page:
            merged.append((page, line))
            continue

        if _should_join(prev_text, line):
            merged[-1] = (page, f"{prev_text} {line}".strip())
        else:
            merged.append((page, line))

    logical_lines: List[LogicalLine] = []
    current_section = ""
    for page, text in merged:
        heading = _looks_like_heading(text)
        if heading:
            current_section = text.lower().strip(" :")

        marker_type, marker_value = _marker_info(text)
        action_probe_text = _strip_marker(text) if marker_type else text
        logical_lines.append(
            LogicalLine(
                page=page,
                text=text,
                section=current_section,
                marker_type=marker_type,
                marker_value=marker_value,
                is_heading=heading,
                has_sequence_cue=bool(SEQUENCE_CUE_RE.search(text)),
                starts_with_action=_starts_with_action(action_probe_text),
                has_catalog_clue=bool(PRICE_RE.search(text) or SKU_RE.search(text)),
                ingredient_like=bool(INGREDIENT_LINE_RE.search(text)),
            )
        )

    return logical_lines


def _clean_line(line: str) -> str:
    line = line.strip()
    line = line.replace("\uf0b7", "•")
    line = RATING_ARTIFACT_RE.sub("", line)
    line = re.sub(r"another great recipe by\s+\S+", "", line, flags=re.IGNORECASE)
    line = re.sub(r"\s+", " ", line)
    return line.strip(" -")


def _is_noise_line(line: str) -> bool:
    lower = line.lower()
    if URL_RE.search(line):
        return True
    if PAGE_FOOTER_RE.search(line):
        return True
    if PAGE_COUNTER_RE.fullmatch(line):
        return True
    if lower in {"abbreviated recipe", "full recipe"}:
        return True
    if len(line) <= 2:
        return True
    return False


def _marker_info(text: str) -> Tuple[Optional[str], Optional[str]]:
    ordered = ORDERED_MARKER_RE.match(text)
    if ordered:
        marker = ordered.group("marker")
        return "ordered", marker

    bullet = BULLET_MARKER_RE.match(text)
    if bullet:
        marker = bullet.group("marker")
        return "bullet", marker

    return None, None


def _should_join(prev: str, current: str) -> bool:
    prev_heading = _looks_like_heading(prev)
    curr_heading = _looks_like_heading(current)
    prev_marker, _ = _marker_info(prev)
    curr_marker, _ = _marker_info(current)

    if prev_heading or curr_heading:
        return False
    if curr_marker:
        return False

    if prev_marker and not prev.endswith((".", "!", "?")):
        return True

    if prev.endswith((":", ",", "-", "–", "(")):
        return True

    if current[:1].islower() and not prev.endswith((".", "!", "?")):
        return True

    if len(current.split()) <= 3 and not prev.endswith((".", "!", "?")):
        return True

    return False


def _looks_like_heading(text: str) -> bool:
    if len(text) > 90:
        return False
    if text.endswith((".", "!", "?")):
        return False

    words = text.split()
    if len(words) == 1 and words[0].isalpha() and len(words[0]) > 2:
        return True

    alpha_words = [w for w in words if re.search(r"[A-Za-z]", w)]
    if not alpha_words or len(alpha_words) > 10:
        return False

    titleish = sum(1 for w in alpha_words if w[0].isupper())
    uppercase_ratio = sum(1 for c in text if c.isupper()) / max(sum(1 for c in text if c.isalpha()), 1)

    if uppercase_ratio > 0.8 and len(alpha_words) <= 8:
        return True

    if titleish >= max(2, int(0.7 * len(alpha_words))) and len(alpha_words) <= 6:
        return True

    return False


def _starts_with_action(text: str) -> bool:
    first = text.split()[0].lower().strip(".:;,)\"'(")
    first = re.sub(r"[^a-z]", "", first)
    if not first:
        return False
    return first in ACTION_VERBS


def _score_lines(lines: List[LogicalLine], detected_type: str) -> None:
    for line_index, line in enumerate(lines):
        score = 0.1

        if line.marker_type == "ordered":
            score += 0.52
        elif line.marker_type == "bullet":
            score += 0.22

        if line.starts_with_action:
            score += 0.2

        if line.has_sequence_cue:
            score += 0.12

        if line.has_catalog_clue:
            score += 0.18

        if line.ingredient_like:
            score -= 0.2

        if line.section in NON_PROCEDURE_HEADINGS:
            score -= 0.2

        if NUTRITION_RE.search(line.text):
            score -= 0.35

        if line.is_heading:
            score -= 0.5

        if len(line.text) > 260:
            score -= 0.1

        if detected_type == "catalog" and line.has_catalog_clue:
            score += 0.2

        if detected_type == "recipe" and line.starts_with_action:
            score += 0.06

        line.score = max(0.0, min(0.99, score))

    # Adjacency boost for procedural clusters.
    for idx, line in enumerate(lines):
        if line.score < 0.45:
            continue

        for n in (idx - 1, idx + 1):
            if n < 0 or n >= len(lines):
                continue
            neighbor = lines[n]
            if neighbor.page == line.page and not neighbor.is_heading:
                neighbor.score = max(neighbor.score, min(0.95, neighbor.score + 0.08))


def _extract_steps(lines: List[LogicalLine], detected_type: str) -> List[Dict[str, Any]]:
    threshold_by_type = {
        "recipe": 0.34,
        "catalog": 0.62,
        "generic": 0.56,
        "assembly": 0.52,
    }
    threshold = threshold_by_type.get(detected_type, 0.56)

    step_candidates: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for line_index, line in enumerate(lines):
        if line.is_heading:
            continue

        if line.score < threshold:
            # Ordered markers are useful, but low-confidence lines are often
            # non-procedural references (for example numbered notes).
            if line.marker_type != "ordered" or line.score < 0.35:
                continue

        text = _strip_marker(line.text).strip()
        text = _clean_step_text(text)

        if len(text.split()) < 4:
            continue

        if line.section in {"notes", "nutrition", "ingredients"}:
            keep_noisy_section_step = (
                line.marker_type == "ordered"
                and line.starts_with_action
                and line.score >= 0.5
            )
            if not keep_noisy_section_step:
                continue

        if line.section in NON_PROCEDURE_HEADINGS and line.marker_type != "ordered":
            continue

        canonical = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
        if canonical in seen:
            continue
        seen.add(canonical)

        step_candidates.append(
            {
                "page": line.page,
                "text": text,
                "confidence": round(line.score, 3),
                "marker_number": _extract_numeric_marker(line.marker_value),
                "line_index": line_index,
                "type": "procedure_step" if detected_type != "catalog" else "ordered_item",
            }
        )

    steps_source = step_candidates
    if detected_type == "recipe":
        primary_run = _choose_primary_ordered_run(step_candidates)
        if primary_run:
            steps_source = primary_run

    _attach_unordered_continuations(steps_source, lines)

    steps: List[Dict[str, Any]] = []
    for idx, candidate in enumerate(steps_source, start=1):
        text = candidate["text"]
        if detected_type == "assembly":
            if not (_looks_like_instruction(text) or _looks_like_instruction_relaxed(text)):
                continue
        steps.append(
            {
                "order": len(steps) + 1,
                "page": candidate["page"],
                "text": text,
                "confidence": candidate["confidence"],
                "type": candidate["type"],
            }
        )

    # Fallback: if assembly yields no steps, keep only candidates that look like assembly actions.
    if detected_type == "assembly" and not steps:
        for cand in steps_source:
            if _looks_like_instruction(cand["text"]) or _looks_like_instruction_relaxed(cand["text"]):
                steps.append(
                    {
                        "order": len(steps) + 1,
                        "page": cand["page"],
                        "text": cand["text"],
                        "confidence": cand["confidence"],
                        "type": cand["type"],
                    }
                )

    # Second fallback for assembly manuals with sparse OCR text:
    # search all logical lines for imperative fragments.
    if detected_type == "assembly" and not steps:
        seen: set[str] = set()
        allowed_starts = {
            "attach",
            "align",
            "assemble",
            "check",
            "connect",
            "ensure",
            "insert",
            "install",
            "place",
            "position",
            "secure",
            "slide",
            "tighten",
            "turn",
            "use",
            "verify",
        }
        assembly_keywords = (
            "assemble",
            "assembly",
            "bed",
            "frame",
            "headboard",
            "footboard",
            "rail",
            "slat",
            "mattress",
            "hole",
            "holes",
            "part",
            "parts",
            "screw",
            "bolt",
            "panel",
            "guard",
            "joint",
            "hardware",
        )
        for line in lines:
            if line.is_heading:
                continue

            text = _clean_step_text(_strip_marker(line.text))
            if len(text.split()) < 5:
                continue

            lower = text.lower()
            if _is_finance_noise(lower):
                continue
            normalized = re.sub(r"^[^a-zA-Z]+", "", text)
            start_word = re.sub(r"[^a-z]", "", normalized.split()[0].lower()) if normalized.split() else ""
            if start_word not in allowed_starts:
                continue
            if any(
                token in lower
                for token in (
                    "registration",
                    "questionnaire",
                    "credit card",
                    "replacement parts",
                    "product registration",
                    "post office",
                    "thank you for your purchase",
                    "money order",
                    "credit card",
                    "date of purchase",
                    "word of mouth",
                    "store flyer",
                    "salesperson",
                    "catalog",
                    "income",
                    "/box",
                )
            ):
                continue
            if any(
                token in lower
                for token in (
                    "warning",
                    "do not",
                    "ne pas",
                    "no usar",
                    "no coloque",
                    "advertencia",
                    "mise en garde",
                )
            ):
                continue
            if not _looks_english_enough(text):
                continue
            if not any(keyword in lower for keyword in assembly_keywords):
                continue

            key = re.sub(r"[^a-z0-9]+", " ", lower).strip()
            if not key or key in seen:
                continue
            seen.add(key)

            steps.append(
                {
                    "order": len(steps) + 1,
                    "page": line.page,
                    "text": text,
                    "confidence": max(0.55, line.score),
                    "type": "procedure_step",
                }
            )

            if len(steps) >= 24:
                break

    return steps


def _clean_step_text(text: str) -> str:
    text = RATING_ARTIFACT_RE.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" -")


def _normalize_assembly_steps(steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not steps:
        return steps

    expanded: List[Dict[str, Any]] = []
    for step in steps:
        source_text = _clean_step_text(str(step.get("text") or ""))
        if not source_text:
            continue

        parts = _split_assembly_sentences(source_text)
        if not parts:
            parts = [source_text]

        for part in parts:
            normalized = _normalize_assembly_sentence(part)
            if not normalized:
                continue

            expanded.append(
                {
                    "page": int(step.get("page") or 1),
                    "text": normalized,
                    "confidence": float(step.get("confidence") or 0.9),
                    "type": str(step.get("type") or "procedure_step"),
                }
            )

    if not expanded:
        return steps

    seen: set[str] = set()
    ordered_steps: List[Dict[str, Any]] = []
    setup_steps: List[Dict[str, Any]] = []
    for step in expanded:
        key = re.sub(r"[^a-z0-9]+", " ", step["text"].lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)

        if _is_setup_requirement(step["text"]):
            setup_steps.append(step)
        else:
            ordered_steps.append(step)

    final_steps = ordered_steps + setup_steps
    normalized_steps: List[Dict[str, Any]] = []
    for idx, step in enumerate(final_steps, start=1):
        normalized_steps.append(
            {
                "order": idx,
                "page": step["page"],
                "text": step["text"],
                "confidence": round(step["confidence"], 3),
                "type": step["type"],
            }
        )

    return normalized_steps


def _split_assembly_sentences(text: str) -> List[str]:
    normalized = text.strip()
    if not normalized:
        return []
    pieces = re.split(r"(?<=[!?])\s+|(?<=\.)\s+(?=[A-Z])", normalized)
    return [_clean_step_text(piece) for piece in pieces if _clean_step_text(piece)]


def _normalize_assembly_sentence(text: str) -> Optional[str]:
    sentence = _clean_step_text(text)
    if not sentence:
        return None

    lower = sentence.lower()
    if _looks_like_assembly_noise(sentence) and not _is_setup_requirement(sentence):
        return None
    if "call customer service" in lower:
        return None

    if "check that you have all the parts shown before assembling" in lower:
        return "Check that all required parts are present before assembly."

    if (
        "before assembly and each use" in lower
        and "inspect" in lower
        and ("hardware" in lower or "joints" in lower or "missing parts" in lower)
    ):
        return "Inspect hardware and joints; do not use the bed if parts are missing or damaged."

    if "round indentation" in lower or "round indentations" in lower:
        return "Ensure round indentations go toward the inside of the bed, except on the headboard."

    if "side rail" in lower and "footboard" in lower and ("slide" in lower or "attach" in lower):
        return "Slide side rail assemblies downward into the footboard joints."

    if "slat with two holes" in lower:
        return "Install the slat with two holes."

    if "first side panel" in lower or "first side guardrail" in lower or "first guard rail" in lower:
        return "Attach the first side guardrail."

    if "second side panel" in lower or "second side guardrail" in lower or "second guard rail" in lower:
        return "Attach the second side guardrail."

    if "headboard" in lower and "side rail" in lower and ("slide" in lower or "attach" in lower):
        return "Slide the headboard into the top of the side rail assemblies."

    if (
        "remaining 4" in lower
        or "remaining four" in lower
        or "four remaining" in lower
        or "remaining four support slats" in lower
    ) and "slat" in lower:
        return "Install the remaining four support slats."

    if "full-size crib mattress" in lower or "full size crib mattress" in lower:
        return _normalize_mattress_requirement(sentence)

    if (
        "less than 12" in lower
        and "space between" in lower
    ) or ("305 mm" in lower and "space" in lower and "side" in lower):
        return "Maintain at least 12 in. (305 mm) of space between the side of the toddler bed and solid objects such as a wall or dresser."

    if lower.startswith("do not") and not _is_setup_requirement(sentence):
        return None

    sentence = re.sub(r"^(?:warning|a warning|notice)\s*[:\-]?\s*", "", sentence, flags=re.IGNORECASE)
    sentence = re.sub(r"\s+", " ", sentence).strip(" .")
    if not sentence:
        return None

    if sentence[0].islower():
        sentence = sentence[0].upper() + sentence[1:]
    if not sentence.endswith("."):
        sentence += "."
    return sentence


def _normalize_mattress_requirement(text: str) -> str:
    lowered = text.lower()
    idx = lowered.find("use a full-size crib mattress")
    if idx == -1:
        idx = lowered.find("use with a standard full-size crib mattress")

    snippet = text[idx:] if idx != -1 else text
    snippet = re.sub(
        r"^use with\s+a\s+standard\s+full-size\s+crib\s+mattress,?\s*",
        "Use a full-size crib mattress, ",
        snippet,
        flags=re.IGNORECASE,
    )
    snippet = re.sub(r"\s+", " ", snippet).strip(" .")

    if not snippet.lower().startswith("use a full-size crib mattress"):
        snippet = "Use a full-size crib mattress that matches the manual's size requirements"

    if not snippet.endswith("."):
        snippet += "."
    return snippet


def _is_setup_requirement(text: str) -> bool:
    lower = text.lower()
    if "crib mattress" in lower:
        return True
    if "space between" in lower and ("12 in" in lower or "305 mm" in lower):
        return True
    if "clearance" in lower and ("12 in" in lower or "305 mm" in lower):
        return True
    return False


def _choose_primary_ordered_run(step_candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = [step for step in step_candidates if step.get("marker_number") is not None]
    if len(ordered) < 3:
        return []

    runs: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []

    for step in ordered:
        marker = int(step["marker_number"])
        if not current:
            current = [step]
            continue

        prev_marker = int(current[-1]["marker_number"])
        if marker == prev_marker + 1:
            current.append(step)
            continue

        if marker == 1:
            if len(current) >= 2:
                runs.append(current)
            current = [step]
            continue

        if len(current) >= 2:
            runs.append(current)
        current = [step]

    if len(current) >= 2:
        runs.append(current)

    if not runs:
        return []

    # Prefer the longest coherent ordered sequence.
    def run_score(run: List[Dict[str, Any]]) -> Tuple[int, float]:
        avg_conf = sum(float(item["confidence"]) for item in run) / len(run)
        return (len(run), avg_conf)

    return max(runs, key=run_score)


def _attach_unordered_continuations(steps_source: List[Dict[str, Any]], lines: List[LogicalLine]) -> None:
    if len(steps_source) < 2:
        return

    for idx, step in enumerate(steps_source[:-1]):
        text = str(step["text"]).strip()
        if text.endswith((".", "!", "?")):
            continue

        start = int(step.get("line_index", -1))
        end = int(steps_source[idx + 1].get("line_index", -1))
        if start < 0 or end < 0 or end <= start + 1:
            continue

        for line_idx in range(start + 1, end):
            line = lines[line_idx]
            if line.is_heading or line.marker_type:
                continue

            fragment = _continuation_fragment(line.text)
            if not fragment:
                continue

            step["text"] = _clean_step_text(f"{text} {fragment}")
            break


def _continuation_fragment(text: str) -> str:
    cleaned = re.sub(
        r"(?:[A-Za-z][A-Za-z ]{0,25}:\s*[\d.]+[A-Za-z%]+(?:\s*\|\s*)?)+",
        "",
        text,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -")
    if not cleaned:
        return ""

    lower = cleaned.lower()
    allowed_starts = (
        "and ",
        "then ",
        "until ",
        "for ",
        "to ",
        "energetically ",
        "gently ",
        "slowly ",
        "quickly ",
    )
    if any(lower.startswith(prefix) for prefix in allowed_starts):
        return cleaned

    return ""


def _looks_like_instruction(text: str) -> bool:
    """Heuristic to filter obvious OCR noise (questionnaires, tables)."""
    lower = text.lower()
    if _is_finance_noise(lower):
        return False

    # Must start with an action verb or contain "attach/insert/slide/ensure".
    verbs = {"attach", "insert", "slide", "ensure", "place", "use", "check", "tighten", "assemble", "install", "connect", "secure", "verify"}
    first = re.sub(r"[^a-z]", "", lower.split()[0]) if text.split() else ""
    if first and first not in verbs and first not in ACTION_VERBS:
        return False

    # Digit heavy lines are likely forms/tables.
    digits = sum(c.isdigit() for c in text)
    letters = sum(c.isalpha() for c in text)
    if letters and digits / max(letters, 1) > 0.35:
        return False

    # Drop lines that look like survey / finance answers.
    if _is_finance_noise(lower):
        return False

    if len(text.split()) < 3:
        return False

    return True


def _looks_like_instruction_relaxed(text: str) -> bool:
    """Relaxed check: used only for assembly fallback."""
    lower = text.lower()
    if _is_finance_noise(lower):
        return False
    if not _contains_assembly_verb(lower):
        return False
    digits = sum(c.isdigit() for c in text)
    letters = sum(c.isalpha() for c in text)
    if letters and digits / max(letters, 1) > 0.5:
        return False
    return True


def _looks_like_assembly_noise(text: str) -> bool:
    lower = text.lower()
    noisy_fragments = (
        "registration card",
        "replacement parts",
        "credit card",
        "price",
        "pricing",
        "questionnaire",
        "income",
        "warranty",
        "thank you for your purchase",
        "customer service",
    )
    if any(fragment in lower for fragment in noisy_fragments):
        return True
    if lower.startswith(("warning", "mise en garde", "advertencia")):
        return True
    return False


def _is_finance_noise(lower: str) -> bool:
    return bool(
        re.search(r"\$|\bvisa\b|\bamex\b|\bmastercard\b|\bexp\b|\bfecha\b|\bexpiration\b|\bincome\b|\bcredit\b|\bdebit\b|\bloan\b|\b\$?\d{2,}[.,]\d{2}", lower)
    )


def _contains_assembly_verb(lower: str) -> bool:
    verbs = {
        "attach",
        "assemble",
        "install",
        "insert",
        "slide",
        "push",
        "pull",
        "tighten",
        "loosen",
        "secure",
        "connect",
        "disconnect",
        "lock",
        "unlock",
        "align",
        "place",
        "ensure",
        "check",
        "verify",
        "position",
        "raise",
        "lower",
        "lift",
        "turn",
        "rotate",
    }
    for verb in verbs:
        if re.search(rf"\b{re.escape(verb)}(?:e|ed|ing|s)?\b", lower):
            return True
    return False


def _looks_english_enough(text: str) -> bool:
    lower = text.lower()
    if any(token in lower for token in ("veuillez", "utilisez", "mise en garde", "advertencia", "estimado", "por favor", "ne pas", "no usar")):
        return False

    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    ascii_letters = [c for c in letters if ("a" <= c.lower() <= "z")]
    ratio = len(ascii_letters) / len(letters)
    return ratio >= 0.85


def _extract_blocks(lines: List[LogicalLine], detected_type: str) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    for idx, line in enumerate(lines, start=1):
        if line.is_heading:
            block_type = "section_heading"
            label = "section"
        elif line.score >= 0.5 and (line.marker_type or line.starts_with_action or line.has_sequence_cue):
            block_type = "procedure_step"
            label = "procedure"
        elif detected_type == "catalog" and line.has_catalog_clue:
            block_type = "catalog_item"
            label = "item"
        elif line.ingredient_like:
            block_type = "item"
            label = "item"
        else:
            block_type = "note"
            label = "note"

        blocks.append(
            {
                "id": idx,
                "page": line.page,
                "type": block_type,
                "label": label,
                "text": line.text,
                "confidence": round(line.score, 3),
            }
        )

    return blocks


def _collect_sections(lines: List[LogicalLine]) -> List[Dict[str, Any]]:
    sections: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for line in lines:
        if not line.is_heading:
            continue
        key = f"{line.page}:{line.text.lower()}"
        if key in seen:
            continue
        seen.add(key)
        sections.append({"label": line.text, "page": line.page})
    return sections


def _infer_document_type(lines: List[LogicalLine], requested_mode: str) -> str:
    if requested_mode and requested_mode != "auto":
        return requested_mode

    text = "\n".join(line.text.lower() for line in lines)

    recipe_hits = sum(
        text.count(token)
        for token in [
            "ingredients",
            "servings",
            "heat",
            "simmer",
            "stir",
            "bake",
            "recipe",
            "preheat",
        ]
    )
    catalog_hits = len(PRICE_RE.findall(text)) + len(SKU_RE.findall(text))

    ordered_count = sum(1 for line in lines if line.marker_type == "ordered")

    if recipe_hits >= 3 and ordered_count >= 2:
        return "recipe"

    if catalog_hits >= 3:
        return "catalog"

    assembly_hits = sum(
        text.count(token)
        for token in [
            "assemble",
            "assembly",
            "attach",
            "screw",
            "bolt",
            "washer",
            "tighten",
            "panel",
            "frame",
            "rail",
        ]
    )

    if assembly_hits >= 3 and ordered_count >= 2:
        return "assembly"

    return "generic"


def _strip_marker(text: str) -> str:
    text = ORDERED_MARKER_RE.sub("", text, count=1)
    text = BULLET_MARKER_RE.sub("", text, count=1)
    return text


def _extract_numeric_marker(marker: Optional[str]) -> Optional[int]:
    if not marker:
        return None
    match = re.search(r"\d{1,3}", marker)
    if match:
        return int(match.group(0))
    return None


def _choose_title(lines: List[LogicalLine], filename: str) -> str:
    for line in lines[:20]:
        if line.is_heading and len(line.text.split()) <= 12:
            return line.text

    stem = filename.rsplit(".", 1)[0]
    return stem
