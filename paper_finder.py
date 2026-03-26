"""
Find peer-reviewed publications for a device using OpenAI web search.

Uses gpt-4o-search-preview, which searches the web in real time and returns
grounded citations. The model is asked to return structured JSON; URL annotations
from the response are merged in to ensure every paper has a link.
"""

import json
import re
import time
import xml.etree.ElementTree as ET

import openai
import requests

import config
from models import Device, Paper

_SEARCH_DELAY = 1.5  # seconds between calls

_SYSTEM_PROMPT = (
    "You are a medical literature research assistant. "
    "When asked about a medical device, you search for and return only real, "
    "verifiable peer-reviewed publications. Never fabricate citations."
)

_PURPOSE_PROMPT = (
    "In one sentence, what does the medical device '{device_name}' "
    "made by '{company_name}' do clinically? Specialty: {panel}. "
    "If unknown, make your best guess from the name."
)

_SEARCH_PROMPT = """\
Find peer-reviewed journal articles about '{short_terms}' made by '{company_name}'. \
{purpose} \
Include papers where the device appears in title, abstract, methods, or \
acknowledgements. Return up to {max_results} real, verifiable articles.

For each article return a JSON object with:
  "title", "authors" (list of last names), "journal", "year" (int), \
"abstract" (2-3 sentences), "pmid" (string or null), "doi" (string or null), \
"url" (PubMed or publisher link)

Return a JSON array only — no prose, no markdown fences. \
If no qualifying papers exist, return [].
"""


def _extract_json_array(text: str) -> list:
    """Extract the first JSON array from a (possibly noisy) string."""
    clean = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`").strip()
    start = clean.find("[")
    end = clean.rfind("]") + 1
    if start == -1 or end == 0:
        return []
    return json.loads(clean[start:end])


def _merge_url_annotations(papers: list[Paper], annotations: list) -> None:
    """
    Where a paper's URL is missing or None, try to fill it from the
    model's url_citation annotations by matching on title keywords.
    """
    for ann in annotations:
        if getattr(ann, "type", None) != "url_citation":
            continue
        citation = ann.url_citation
        ann_url = getattr(citation, "url", None)
        ann_title = getattr(citation, "title", "") or ""
        if not ann_url:
            continue
        # Match to a paper whose title overlaps with the annotation title
        for paper in papers:
            if paper.url:
                continue
            overlap = _title_overlap(paper.title, ann_title)
            if overlap >= 0.4:
                paper.url = ann_url
                break


def _name_variants(device_name: str, company: str) -> list[str]:
    """
    Generate a ranked list of search terms from the device name and company name.
    Includes camelCase prefix splits so e.g. "BioTraceIO Vision (V1.7)"
    produces ["BioTraceIO Vision", "BioTraceIO", "BioTrace", "Techsomed"].
    """
    # Strip version suffixes like (V1.7), v2.0, version strings in parens
    clean = re.sub(r'\s*\([Vv][\d.]+\)', '', device_name).strip()
    clean = re.sub(r'\s+[Vv][\d.]+$', '', clean).strip()

    seen: dict[str, int] = {}  # term -> priority (lower = more specific)

    def add(term: str, priority: int) -> None:
        t = term.strip()
        if len(t) > 3 and t not in seen:
            seen[t] = priority

    add(clean, 0)
    add(device_name.strip(), 1)

    tokens = clean.split()
    if tokens:
        first = tokens[0]
        add(first, 2)
        # Split camelCase: "BioTraceIO" -> ["Bio", "Trace", "IO"]
        parts = re.findall(r'[A-Z][a-z]+|[A-Z]+(?=[A-Z][a-z]|$)|[a-z]+', first)
        # Build progressive prefixes: "BioTrace", "Bio"
        for i in range(len(parts) - 1, 0, -1):
            add("".join(parts[:i]), 3 + (len(parts) - i))

    # Company short name: first word that isn't a generic suffix
    _SKIP = {"medical", "technologies", "technology", "health", "healthcare",
              "solutions", "systems", "inc", "llc", "ltd", "corp", "gmbh", "bv"}
    if company:
        for word in company.split():
            w = word.strip(".,")
            if w.lower() not in _SKIP and len(w) > 3:
                add(w, 10)
                break

    return [t for t, _ in sorted(seen.items(), key=lambda x: x[1])]


def _title_overlap(a: str, b: str) -> float:
    ta = set(re.findall(r"\w+", a.lower())) - {"the", "a", "an", "of", "in", "and", "for"}
    tb = set(re.findall(r"\w+", b.lower())) - {"the", "a", "an", "of", "in", "and", "for"}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _call_search(
    client: openai.OpenAI,
    prompt: str,
) -> tuple[list[dict], list]:
    """Single web-search call; returns (raw items list, annotations list)."""
    response = client.chat.completions.create(
        model="gpt-4o-search-preview",
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        web_search_options={},
    )
    time.sleep(_SEARCH_DELAY)
    message = response.choices[0].message
    raw = (message.content or "").strip()
    try:
        items = _extract_json_array(raw)
    except (json.JSONDecodeError, ValueError):
        items = []
    annotations = getattr(message, "annotations", None) or []
    return items, annotations


def _items_to_papers(items: list[dict]) -> list[Paper]:
    papers = []
    for item in items:
        if not isinstance(item, dict) or not item.get("title"):
            continue
        authors = item.get("authors") or []
        if isinstance(authors, str):
            authors = [a.strip() for a in authors.split(",")]
        year = item.get("year")
        try:
            year = int(year) if year else None
        except (ValueError, TypeError):
            year = None
        papers.append(Paper(
            title=item["title"],
            source="openai_search",
            pmid=item.get("pmid") or None,
            authors=authors,
            journal=item.get("journal") or None,
            year=year,
            abstract=item.get("abstract") or None,
            doi=item.get("doi") or None,
            url=item.get("url") or None,
        ))
    return papers


def _dedupe(papers: list[Paper]) -> list[Paper]:
    """Remove duplicates by PMID, DOI, or normalised title (first match wins)."""
    seen_pmid: set[str] = set()
    seen_doi: set[str] = set()
    seen_title: set[str] = set()
    out = []
    for p in papers:
        key = re.sub(r"\W+", " ", p.title.lower()).strip()
        if p.pmid and p.pmid in seen_pmid:
            continue
        if p.doi and p.doi in seen_doi:
            continue
        if key in seen_title:
            continue
        if p.pmid:
            seen_pmid.add(p.pmid)
        if p.doi:
            seen_doi.add(p.doi)
        seen_title.add(key)
        out.append(p)
    return out


def _pubmed_search(variants: list[str], max_results: int) -> list[Paper]:
    """
    Direct PubMed E-utilities search. Tries each name variant in order and
    returns the first batch of results found.
    """
    base = config.PUBMED_BASE_URL
    headers = {"Accept": "application/json"}
    params_base: dict = {"db": "pubmed", "retmode": "json", "retmax": str(max_results)}
    if config.NCBI_API_KEY:
        params_base["api_key"] = config.NCBI_API_KEY

    pmids: list[str] = []
    for term in variants:
        params = {**params_base, "term": f'"{term}"'}
        try:
            r = requests.get(f"{base}/esearch.fcgi", params=params, timeout=10, headers=headers)
            r.raise_for_status()
            pmids = r.json().get("esearchresult", {}).get("idlist", [])
        except Exception:
            pmids = []
        if pmids:
            break
        time.sleep(0.3)

    if not pmids:
        return []

    # Fetch summaries for the found PMIDs
    try:
        r = requests.get(
            f"{base}/esummary.fcgi",
            params={**params_base, "id": ",".join(pmids)},
            timeout=15,
            headers=headers,
        )
        r.raise_for_status()
        data = r.json().get("result", {})
    except Exception:
        return []

    papers = []
    for pmid in pmids:
        rec = data.get(pmid)
        if not rec or not isinstance(rec, dict):
            continue
        authors = [a.get("name", "") for a in rec.get("authors", [])]
        doi = next(
            (
                a.get("value", "")
                for a in rec.get("articleids", [])
                if a.get("idtype") == "doi"
            ),
            None,
        )
        papers.append(Paper(
            title=rec.get("title", "").rstrip("."),
            source="pubmed",
            pmid=pmid,
            authors=authors,
            journal=rec.get("fulljournalname") or rec.get("source"),
            year=int(rec["pubdate"][:4]) if rec.get("pubdate", "")[:4].isdigit() else None,
            doi=doi or None,
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        ))
    return papers


_COMPANY_PUBS_PROMPT = """\
Find the publications or clinical evidence page on the company website for \
"{company}" (maker of the medical device "{device_name}"). \
List all peer-reviewed journal articles linked or cited on that page.

Return a JSON array. Each item:
  "title", "authors" (list of last names), "journal", "year" (int), \
"abstract" (2-3 sentences or null), "pmid" (string or null), \
"doi" (string or null), "url" (direct article link)

Return ONLY the JSON array — no prose, no fences. Return [] if none found.
"""


def _company_website_search(device: Device, client: openai.OpenAI, max_results: int) -> list[Paper]:
    """
    Ask GPT-search to find papers listed on the company's publications page.
    Surfaces papers that companies advertise as evidence for their product.
    """
    prompt = _COMPANY_PUBS_PROMPT.format(
        company=device.company or "unknown",
        device_name=device.device_name,
    )
    items, annotations = _call_search(client, prompt)
    papers = _items_to_papers(items)
    for p in papers:
        p.source = "company_website"
    _merge_url_annotations(papers, annotations)
    return papers[:max_results]


_NEWS_DOMAINS = {
    "businesswire.com", "prnewswire.com", "globenewswire.com",
    "medicaldesignandoutsourcing.com", "medscape.com", "healio.com",
    "fiercebiotech.com", "medcitynews.com", "healthimaging.com",
    "auntminnie.com", "mobihealthnews.com", "beckershospitalreview.com",
    "bloomberg.com", "reuters.com", "wsj.com", "forbes.com",
}


def _is_news_url(url: str) -> bool:
    try:
        from urllib.parse import urlparse
        domain = urlparse(url).netloc.lstrip("www.")
        return any(domain == d or domain.endswith("." + d) for d in _NEWS_DOMAINS)
    except Exception:
        return False


def _pubmed_lookup_by_title(title: str, max_results: int = 1) -> str | None:
    """Return a PMID if a PubMed record closely matching this title exists."""
    base = config.PUBMED_BASE_URL
    params: dict = {
        "db": "pubmed", "retmode": "json", "retmax": str(max_results),
        "term": title,
    }
    if config.NCBI_API_KEY:
        params["api_key"] = config.NCBI_API_KEY
    try:
        r = requests.get(f"{base}/esearch.fcgi", params=params, timeout=10)
        r.raise_for_status()
        ids = r.json().get("esearchresult", {}).get("idlist", [])
        return ids[0] if ids else None
    except Exception:
        return None


def _verify_peer_reviewed(papers: list[Paper]) -> list[Paper]:
    """
    Drop items that are clearly not peer-reviewed journal articles:
    - URL is from a known news/press-release domain AND the paper has no PMID or DOI
    - No PMID, no DOI, AND PubMed title lookup returns nothing

    Papers that already have a PMID or DOI pass through without an extra API call.
    """
    verified = []
    for p in papers:
        # Already has a PMID — confirmed in PubMed
        if p.pmid:
            verified.append(p)
            continue
        # Has a DOI — likely peer-reviewed even if not in PubMed (e.g. preprint)
        if p.doi:
            verified.append(p)
            continue
        # URL from a known news site — skip immediately
        if p.url and _is_news_url(p.url):
            continue
        # Last resort: try to find by title in PubMed
        pmid = _pubmed_lookup_by_title(p.title)
        if pmid:
            p.pmid = pmid
            p.url = p.url or f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            verified.append(p)
        # else: drop — can't verify as peer-reviewed
    return verified


_RELEVANCE_PROMPT = (
    "Device: '{device_name}' by '{company}'. What it does: {purpose}. "
    "Medical specialty: {panel}.\n\n"
    "Below are paper titles retrieved by a search. Return a JSON array of the "
    "0-based indices of papers that are plausibly relevant — i.e. they are in the "
    "same clinical domain OR could plausibly use this device or technology. "
    "Be INCLUSIVE: keep a paper if there is any reasonable chance it relates to "
    "this device. Only exclude papers whose topic is CLEARLY in a completely "
    "different field (e.g. ocean chemistry when the device is a cardiac scanner).\n"
    "Return ONLY a JSON array of integers, e.g. [0, 2, 3].\n"
    "Titles:\n{titles}"
)


def _filter_relevant(
    papers: list[Paper], device: Device, purpose: str, client: openai.OpenAI
) -> list[Paper]:
    """Drop papers clearly unrelated to the device via a fast GPT-4o-mini call."""
    if not papers:
        return papers
    titles = "\n".join(f"{i}. {p.title}" for i, p in enumerate(papers))
    prompt = _RELEVANCE_PROMPT.format(
        device_name=device.device_name,
        company=device.company or "unknown",
        purpose=purpose,
        panel=device.panel or "unknown",
        titles=titles,
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )
        raw = (resp.choices[0].message.content or "").strip()
        keep_indices = set(_extract_json_array(raw))
        return [p for i, p in enumerate(papers) if i in keep_indices]
    except Exception:
        return papers  # on any failure, return unfiltered


_ALIAS_PROMPT = (
    "List any alternative company names, product brands, or subsidiary names "
    "that '{company}' (maker of '{device_name}', medical specialty: {panel}) "
    "uses in peer-reviewed publications. Return ONLY a JSON array of strings. "
    "Example: [\"Iterative Health\", \"IH\"] — or [] if none known."
)


def _get_company_aliases(device: Device, client: openai.OpenAI) -> list[str]:
    """Ask GPT (no search) for alternate names the company uses in the literature."""
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": _ALIAS_PROMPT.format(
            company=device.company or "unknown",
            device_name=device.device_name,
            panel=device.panel or "unknown",
        )}],
    )
    raw = (resp.choices[0].message.content or "").strip()
    try:
        aliases = _extract_json_array(raw)
        return [a for a in aliases if isinstance(a, str) and a]
    except Exception:
        return []


def _infer_device_purpose(device: Device, client: openai.OpenAI) -> str:
    """One non-search GPT call to get a one-sentence clinical description."""
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": _PURPOSE_PROMPT.format(
            device_name=device.device_name,
            company_name=device.company or "unknown",
            panel=device.panel or "unknown",
        )}],
    )
    return (resp.choices[0].message.content or "").strip()


def find_papers(
    device: Device,
    client: openai.OpenAI,
    max_results: int = config.MAX_PAPERS_PER_DEVICE,
) -> list[Paper]:
    """
    Three-strategy search (results are merged and deduplicated):

    1. LLM web search — GPT-4o infers clinical purpose, then gpt-4o-search-preview
       searches with that context so shortened brand names are matched correctly.
    2. PubMed fallback — direct E-utilities query on name variants; reliable for
       well-indexed devices even when the LLM search is non-deterministic.
    3. Company website — GPT-search finds papers the manufacturer advertises on
       their publications/evidence page; surfaces papers not indexed under the
       device name but cited by the company as supporting evidence.
    """
    variants = _name_variants(device.device_name, device.company or "")
    short_terms = " or ".join(f"'{t}'" for t in variants[:3])

    # Fetch company aliases and device purpose in parallel (both non-search)
    purpose = _infer_device_purpose(device, client)
    aliases = _get_company_aliases(device, client)
    time.sleep(0.5)

    # Add full alias phrases (not individual words) so PubMed quoted-phrase
    # search doesn't match single generic words like "Iterative".
    alias_variants = list(variants)
    for alias in aliases:
        alias = alias.strip()
        if alias and alias not in alias_variants:
            alias_variants.append(alias)

    # --- Strategy 1: LLM web search ---
    search_prompt = _SEARCH_PROMPT.format(
        short_terms=" or ".join(f"'{t}'" for t in alias_variants[:4]),
        company_name=device.company or "unknown",
        purpose=purpose,
        max_results=max_results,
    )
    items, annotations = _call_search(client, search_prompt)
    llm_papers = _items_to_papers(items)
    _merge_url_annotations(llm_papers, annotations)

    # --- Strategy 2: PubMed direct search (all variants including aliases) ---
    pubmed_papers = _pubmed_search(alias_variants, max_results)

    # --- Strategy 3: Company website publications page ---
    company_papers = _company_website_search(device, client, max_results)

    candidates = _verify_peer_reviewed(_dedupe(llm_papers + pubmed_papers + company_papers))
    all_papers = _filter_relevant(candidates, device, purpose, client)
    return all_papers[:max_results]
