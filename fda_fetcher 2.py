"""
Fetch FDA de novo approvals for AI diagnostic medical devices via openFDA API.
"""

import time
import requests
from models import DeNovoDevice
import config


def _build_search_query(terms: list[str]) -> str:
    """Build an openFDA search query ORing the given terms across device_name and indications_for_use."""
    parts = []
    for term in terms:
        escaped = term.replace(" ", "+")
        parts.append(f'device_name:"{escaped}"')
        parts.append(f'indications_for_use:"{escaped}"')
    return "+OR+".join(parts)


def _is_diagnostic(device: dict) -> bool:
    """Return True if the device's indications_for_use suggests diagnostic intent."""
    text = (device.get("indications_for_use") or "").lower()
    return any(term in text for term in config.DIAGNOSTIC_TERMS)


def _parse_device(raw: dict) -> DeNovoDevice:
    return DeNovoDevice(
        de_novo_number=raw.get("de_novo_number", ""),
        device_name=raw.get("device_name", ""),
        applicant=raw.get("applicant", ""),
        decision_date=raw.get("decision_date", ""),
        indications_for_use=raw.get("indications_for_use", ""),
        product_code=raw.get("product_code", ""),
        decision_summary_url=raw.get("decision_summary_url"),
        regulation_number=raw.get("regulation_number"),
    )


def fetch_ai_denovo_devices(
    search_terms: list[str] | None = None,
    limit: int = 100,
    api_key: str | None = None,
    diagnostic_filter: bool = True,
) -> list[DeNovoDevice]:
    """
    Query openFDA de novo endpoint for AI diagnostic devices.

    Args:
        search_terms: AI-related keywords to search (defaults to config.AI_SEARCH_TERMS).
        limit: Max total results to return (after filtering).
        api_key: openFDA API key (falls back to config.OPENFDA_API_KEY).
        diagnostic_filter: If True, only return devices with diagnostic indications.

    Returns:
        List of DeNovoDevice objects, deduplicated by de_novo_number.
    """
    terms = search_terms or config.AI_SEARCH_TERMS
    key = api_key or config.OPENFDA_API_KEY
    query = _build_search_query(terms)

    seen: set[str] = set()
    devices: list[DeNovoDevice] = []

    # Paginate: openFDA max per request is 1000; we collect up to limit*3 raw results
    # to have enough after diagnostic filtering.
    page_size = min(100, limit * 3)
    skip = 0

    while len(devices) < limit:
        params: dict = {
            "search": query,
            "limit": page_size,
            "skip": skip,
        }
        if key:
            params["api_key"] = key

        try:
            resp = requests.get(config.OPENFDA_BASE_URL, params=params, timeout=15)
        except requests.RequestException as e:
            print(f"[fda_fetcher] Request error: {e}")
            break

        if resp.status_code == 404:
            # No results for this query
            break
        if resp.status_code != 200:
            print(f"[fda_fetcher] HTTP {resp.status_code}: {resp.text[:200]}")
            break

        data = resp.json()
        results = data.get("results", [])
        if not results:
            break

        for raw in results:
            dn = raw.get("de_novo_number", "")
            if dn in seen:
                continue
            seen.add(dn)
            if diagnostic_filter and not _is_diagnostic(raw):
                continue
            devices.append(_parse_device(raw))
            if len(devices) >= limit:
                break

        # If we got fewer results than page_size, there are no more pages
        if len(results) < page_size:
            break

        skip += page_size
        time.sleep(0.25)  # be polite to the API

    return devices


if __name__ == "__main__":
    devices = fetch_ai_denovo_devices(limit=10)
    print(f"Found {len(devices)} AI diagnostic de novo devices\n")
    for d in devices:
        print(f"  {d.de_novo_number} | {d.decision_date} | {d.device_name}")
        print(f"    Applicant: {d.applicant}")
        print(f"    Product code: {d.product_code}")
        print(f"    Indications: {d.indications_for_use[:120]}...")
        print()
