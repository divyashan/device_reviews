"""
Download open-access papers to disk.

Strategy per paper:
  1. Direct URL  — if the paper has a url field pointing to a PDF
  2. PMC OA API  — full-text XML/PDF if the paper is in PubMed Central
  3. Unpaywall   — PDF link from the best open-access location
  4. Abstract fallback — always write a .txt with metadata + abstract

Returns the local path of the downloaded file (or the fallback .txt).
"""

import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import requests

import config
from models import Paper

_REQUEST_TIMEOUT = 20


def _safe_get(url: str, stream: bool = False, timeout: int = _REQUEST_TIMEOUT) -> Optional[requests.Response]:
    """GET with error handling; returns None on failure."""
    try:
        resp = requests.get(url, stream=stream, timeout=timeout)
        resp.raise_for_status()
        return resp
    except Exception:
        return None


def _write_bytes(path: Path, data: bytes) -> Path:
    """Atomic write: write to .tmp then rename."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.rename(path)
    return path


def _write_text(path: Path, text: str) -> Path:
    """Atomic write for text files."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.rename(path)
    return path


def _pmid_to_pmcid(pmid: str) -> Optional[str]:
    """Convert a PubMed ID to a PMC ID using the elink API. Returns e.g. '1234567'."""
    url = (
        f"{config.PUBMED_BASE_URL}/elink.fcgi"
        f"?dbfrom=pubmed&db=pmc&id={pmid}&retmode=json"
    )
    if config.NCBI_API_KEY:
        url += f"&api_key={config.NCBI_API_KEY}"
    resp = _safe_get(url)
    if resp is None:
        return None
    try:
        data = resp.json()
        ids = (
            data.get("linksets", [{}])[0]
            .get("linksetdbs", [{}])[0]
            .get("links", [])
        )
        return str(ids[0]) if ids else None
    except Exception:
        return None


def _try_pmc(paper: Paper, dest_dir: Path) -> Optional[Path]:
    """
    Attempt to download full-text XML via the PMC Open Access API.
    Converts PMID → PMCID first, then queries the OA service.
    Returns local path if successful, None otherwise.
    """
    if not paper.pmid:
        return None

    pmcid = _pmid_to_pmcid(paper.pmid)
    if not pmcid:
        return None

    time.sleep(0.3)
    resp = _safe_get(f"{config.PMC_OA_URL}?id=PMC{pmcid}")
    if resp is None:
        return None

    try:
        root = ET.fromstring(resp.content)
    except ET.ParseError:
        return None

    pdf_url: Optional[str] = None
    xml_url: Optional[str] = None

    for link in root.findall(".//link"):
        fmt = link.get("format", "")
        href = link.get("href", "")
        if not href:
            continue
        if fmt == "pdf" and pdf_url is None:
            pdf_url = href
        elif fmt in ("xml", "tgz") and xml_url is None:
            xml_url = href

    url = pdf_url or xml_url
    if url is None:
        return None

    time.sleep(0.5)
    content_resp = _safe_get(url, stream=True)
    if content_resp is None:
        return None

    ext = ".pdf" if pdf_url else ".xml"
    out_path = dest_dir / f"{paper.safe_id()}{ext}"
    _write_bytes(out_path, content_resp.content)
    return out_path


def _try_europepmc(paper: Paper, dest_dir: Path) -> Optional[Path]:
    """
    Attempt to download full-text XML via Europe PMC (broader OA coverage than NCBI).
    Returns local path if successful, None otherwise.
    """
    if not paper.pmid:
        return None

    # Look up the PMCID via Europe PMC search
    search_url = (
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/search"
        f"?query=ext_id:{paper.pmid}&src=med&format=json&resultType=core"
    )
    resp = _safe_get(search_url)
    if resp is None:
        return None
    try:
        results = resp.json().get("resultList", {}).get("result", [])
        pmcid = next(
            (r.get("pmcid") for r in results if r.get("pmcid")), None
        )
    except Exception:
        return None

    if not pmcid:
        return None

    time.sleep(0.3)
    xml_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    xml_resp = _safe_get(xml_url)
    if xml_resp is None or len(xml_resp.content) < 500:
        return None

    out_path = dest_dir / f"{paper.safe_id()}.xml"
    _write_bytes(out_path, xml_resp.content)
    return out_path


def _try_unpaywall(paper: Paper, dest_dir: Path) -> Optional[Path]:
    """
    Attempt to download via Unpaywall (requires DOI and UNPAYWALL_EMAIL).
    Returns local path if successful, None otherwise.
    """
    if not paper.doi or not config.UNPAYWALL_EMAIL:
        return None

    resp = _safe_get(f"{config.UNPAYWALL_BASE_URL}/{paper.doi}?email={config.UNPAYWALL_EMAIL}")
    if resp is None:
        return None

    try:
        data = resp.json()
    except Exception:
        return None

    # best_oa_location may have url_for_pdf
    best = data.get("best_oa_location") or {}
    pdf_url = best.get("url_for_pdf")
    if not pdf_url:
        # Fall back to scanning all OA locations
        for loc in data.get("oa_locations", []):
            if loc.get("url_for_pdf"):
                pdf_url = loc["url_for_pdf"]
                break

    if not pdf_url:
        return None

    time.sleep(0.5)
    content_resp = _safe_get(pdf_url, stream=True)
    if content_resp is None:
        return None

    out_path = dest_dir / f"{paper.safe_id()}.pdf"
    _write_bytes(out_path, content_resp.content)
    return out_path


def _try_direct_url(paper: Paper, dest_dir: Path) -> Optional[Path]:
    """
    Attempt to download directly from paper.url if it looks like a PDF link.
    Returns local path if successful, None otherwise.
    """
    if not paper.url:
        return None
    # Only attempt if the URL likely serves a PDF
    url_lower = paper.url.lower()
    if not (url_lower.endswith(".pdf") or "/pdf" in url_lower or "pdf" in url_lower):
        return None
    resp = _safe_get(paper.url, stream=True)
    if resp is None:
        return None
    content_type = resp.headers.get("Content-Type", "")
    if "pdf" not in content_type and not url_lower.endswith(".pdf"):
        return None
    out_path = dest_dir / f"{paper.safe_id()}.pdf"
    _write_bytes(out_path, resp.content)
    return out_path


def _fetch_abstract_from_pubmed(pmid: str) -> Optional[str]:
    """Fetch the abstract text for a PMID via PubMed efetch."""
    url = f"{config.PUBMED_BASE_URL}/efetch.fcgi"
    params: dict = {"db": "pubmed", "id": pmid, "rettype": "abstract", "retmode": "xml"}
    if config.NCBI_API_KEY:
        params["api_key"] = config.NCBI_API_KEY
    resp = _safe_get(url + "?" + "&".join(f"{k}={v}" for k, v in params.items()))
    if resp is None:
        return None
    try:
        root = ET.fromstring(resp.content)
        texts = [el.text or "" for el in root.findall(".//AbstractText")]
        combined = " ".join(t.strip() for t in texts if t.strip())
        return combined or None
    except ET.ParseError:
        return None


def _write_abstract_fallback(paper: Paper, dest_dir: Path) -> Path:
    """Write a .txt file with metadata + abstract as a peer-review input fallback.
    If the paper has a PMID but no abstract, fetches it from PubMed first.
    """
    abstract = paper.abstract
    if not abstract and paper.pmid:
        abstract = _fetch_abstract_from_pubmed(paper.pmid)
        if abstract:
            paper.abstract = abstract  # cache for use by reviewer

    lines = [
        f"Title: {paper.title}",
        f"Authors: {', '.join(paper.authors)}",
        f"Journal: {paper.journal or 'Unknown'}",
        f"Year: {paper.year or 'Unknown'}",
        f"PMID: {paper.pmid or 'N/A'}",
        f"DOI: {paper.doi or 'N/A'}",
        f"URL: {paper.url or 'N/A'}",
        "",
        "Abstract:",
        abstract or "(No abstract available)",
    ]
    out_path = dest_dir / f"{paper.safe_id()}.txt"
    _write_text(out_path, "\n".join(lines))
    return out_path


def download_paper(paper: Paper, dest_dir: Path) -> Path:
    """
    Try to download the full text of a paper to dest_dir.

    Tries direct URL → PMC → Unpaywall → abstract fallback (always succeeds).
    Updates paper.full_text_path and returns the local path.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)

    local_path = _try_direct_url(paper, dest_dir)
    if local_path is None:
        local_path = _try_pmc(paper, dest_dir)
    if local_path is None:
        local_path = _try_europepmc(paper, dest_dir)
    if local_path is None:
        local_path = _try_unpaywall(paper, dest_dir)
    if local_path is None:
        local_path = _write_abstract_fallback(paper, dest_dir)

    paper.full_text_path = str(local_path)
    return local_path
