"""
Fetch FDA decision summary documents for 510(k) and De Novo submissions.

URL patterns (no HTML scraping needed):
  510(k):   https://www.accessdata.fda.gov/cdrh_docs/pdf{YY}/{K-number}.pdf
  De Novo:  https://www.accessdata.fda.gov/cdrh_docs/reviews/{DEN-number}.pdf
            (falls back to https://www.accessdata.fda.gov/cdrh_docs/pdf{YY}/{DEN-number}.pdf)

Year digits are extracted from the submission number itself:
  K252379 → YY=25,  DEN200042 → YY=20
"""

import io
import re
from pathlib import Path
from typing import Optional

import requests

_TIMEOUT = 30
_REVIEW_MAX_CHARS = 16_000  # passed to LLM; full text is always saved to disk


def _year_digits(submission_number: str) -> str:
    """Extract the 2-digit year from a submission number (K252379 → '25')."""
    m = re.search(r"[A-Za-z]+(\d{2})", submission_number)
    return m.group(1) if m else "00"


def _pdf_urls(submission_number: str) -> list[str]:
    """Return candidate PDF URLs in preference order."""
    sub = submission_number.upper().strip()
    yy = _year_digits(sub)
    if sub.startswith("DEN"):
        return [
            f"https://www.accessdata.fda.gov/cdrh_docs/reviews/{sub}.pdf",
            f"https://www.accessdata.fda.gov/cdrh_docs/pdf{yy}/{sub}.pdf",
        ]
    else:  # 510(k)
        return [
            f"https://www.accessdata.fda.gov/cdrh_docs/pdf{yy}/{sub}.pdf",
        ]


def _text_quality(text: str) -> float:
    """Return fraction of printable ASCII chars (0-1); higher is better."""
    if not text:
        return 0.0
    printable = sum(1 for c in text if 0x20 <= ord(c) <= 0x7E or c in "\n\r\t")
    return printable / len(text)


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF bytes.

    Strategy:
    1. Try pdfminer (fast, handles most PDFs well).
    2. If the result has too many (cid:XX) glyph placeholders — indicating a
       custom font encoding that pdfminer cannot resolve — fall back to
       page-by-page OCR via PyMuPDF rendering + pytesseract.  This is slower
       but correctly handles PDFs whose embedded fonts lack a ToUnicode map.
    """
    from pdfminer.high_level import extract_text
    try:
        text = extract_text(io.BytesIO(pdf_bytes)) or ""
    except Exception:
        text = ""

    # Check for garbled text: too many (cid:XX) codes or low printable ratio.
    cid_count = len(re.findall(r"\(cid:\d+\)", text))
    cid_ratio = cid_count / max(len(text.split()), 1)
    if cid_ratio < 0.05 and _text_quality(text) >= 0.70:
        return text  # pdfminer output is clean enough

    # Fall back to OCR using PyMuPDF + pytesseract.
    try:
        import fitz  # PyMuPDF
        import pytesseract
        from PIL import Image

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = []
        for page in doc:
            # Try PyMuPDF native text first for this page.
            page_text = page.get_text()
            # Control chars \x01 and \x0f appear when the PDF uses a custom
            # shift encoding (spaces → \x0f, other chars → low control bytes).
            # Treat any page containing these as garbled regardless of
            # printable-char ratio.
            has_encoding_artifacts = "\x01" in page_text or "\x0f" in page_text
            if (not has_encoding_artifacts
                    and _text_quality(page_text) >= 0.70
                    and len(page_text.strip()) > 50):
                pages.append(page_text)
            else:
                # Render at 200 DPI and OCR.
                mat = fitz.Matrix(200 / 72, 200 / 72)
                pix = page.get_pixmap(matrix=mat)
                import io as _io
                img = Image.open(_io.BytesIO(pix.tobytes("png")))
                pages.append(pytesseract.image_to_string(img))
        doc.close()
        return "\n".join(pages)
    except Exception:
        return text  # return whatever pdfminer gave us


def fetch_decision_summary(
    submission_number: str,
    save_dir: Optional[Path] = None,
) -> Optional[str]:
    """
    Download the FDA decision summary PDF for a submission.

    If save_dir is provided, the full PDF is saved to
    save_dir/{submission_number}.pdf and the full extracted text is returned.
    Otherwise only the first _REVIEW_MAX_CHARS of extracted text are returned.

    Returns None if the document cannot be retrieved.
    """
    for url in _pdf_urls(submission_number):
        try:
            resp = requests.get(url, timeout=_TIMEOUT)
            if resp.status_code != 200 or b"%PDF" not in resp.content[:8]:
                continue

            # Save PDF to disk if a directory was provided
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                pdf_path = save_dir / f"{submission_number.upper()}.pdf"
                pdf_path.write_bytes(resp.content)

            text = _extract_pdf_text(resp.content).strip()
            if text:
                return text if save_dir else text[:_REVIEW_MAX_CHARS]
        except Exception:
            continue
    return None
