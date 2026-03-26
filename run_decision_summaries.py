"""
Download FDA decision summary PDFs and extract study characteristics
for all 2024-2025 devices. No paper search or peer review.

Usage:
  python run_decision_summaries.py                  # all 2024+2025
  python run_decision_summaries.py --year 2025      # 2025 only
  python run_decision_summaries.py --limit 50       # first 50 (for testing)
  python run_decision_summaries.py --rerun K252482  # force-rerun one device

Saves:
  output/decision_summaries/{K-number}.pdf
  output/reviews/{K-number}/decision_summary.md
  output/decision_summary_results.csv              (one row per device)
  output/cache/decision_summary_progress.json      (resumable)
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import openai

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from csv_loader import load_devices
from fda_fetcher import _extract_pdf_text, fetch_decision_summary
from decision_reviewer import extract_decision_summary_characteristics

CSV_PATH = "ai-ml-enabled-devices-csv.csv"
OUTPUT_DIR = Path("output")
DECISIONS_DIR = OUTPUT_DIR / "decision_summaries"
REVIEWS_DIR = OUTPUT_DIR / "reviews"
CACHE_PATH = OUTPUT_DIR / "cache" / "decision_summary_progress.json"
RESULTS_CSV = OUTPUT_DIR / "decision_summary_results.csv"

RESULTS_HEADER = [
    "submission_number", "device_name", "company", "panel",
    "decision_date", "pdf_found",
    "n_patients", "n_samples", "patients_vs_samples",
    "multi_site", "baseline_comparison", "demographics_disclosed",
    "confidence_intervals", "womens_health",
]


def _load_cache(path: Path) -> set[str]:
    if path.exists():
        try:
            return set(json.loads(path.read_text())["processed"])
        except Exception:
            pass
    return set()


def _save_cache(path: Path, processed: set[str]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"processed": sorted(processed)}, indent=2))
    tmp.rename(path)


def _append_row(path: Path, row: dict) -> None:
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULTS_HEADER)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def filter_by_year(devices, years: set[int]):
    out = []
    for d in devices:
        try:
            year = int(d.decision_date.split("/")[-1])
            if year in years:
                out.append(d)
        except Exception:
            pass
    return out


def run(years: set[int], limit=None, rerun: str | None = None):
    if not config.OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY not set.")
        sys.exit(1)

    client = openai.OpenAI(api_key=config.OPENAI_API_KEY)

    for d in (DECISIONS_DIR, REVIEWS_DIR, CACHE_PATH.parent):
        d.mkdir(parents=True, exist_ok=True)

    cache = _load_cache(CACHE_PATH)

    devices = load_devices(CSV_PATH)
    devices = filter_by_year(devices, years)
    print(f"Devices in {sorted(years)}: {len(devices)}")

    if rerun:
        rerun = rerun.upper()
        devices = [d for d in devices if d.submission_number == rerun]
        cache.discard(rerun)
        print(f"Force-rerun: {rerun}")

    if limit:
        devices = devices[:limit]
        print(f"Limited to {limit} devices.")

    pdf_found = 0
    pdf_missing = 0
    errors = 0

    for idx, device in enumerate(devices, 1):
        sn = device.submission_number
        print(f"[{idx}/{len(devices)}] {sn} — {device.device_name[:55]}", end="", flush=True)

        if sn in cache:
            print(" (cached, skipping)")
            continue

        # Step 1: get PDF text (use saved PDF if already downloaded)
        pdf_path = DECISIONS_DIR / f"{sn}.pdf"
        if pdf_path.exists():
            pdf_bytes = pdf_path.read_bytes()
            text = _extract_pdf_text(pdf_bytes).strip()
        else:
            text = fetch_decision_summary(sn, save_dir=DECISIONS_DIR)

        if not text:
            print(" — PDF not found")
            pdf_missing += 1
            _append_row(RESULTS_CSV, {
                "submission_number": sn,
                "device_name": device.device_name,
                "company": device.company,
                "panel": device.panel,
                "decision_date": device.decision_date,
                "pdf_found": "No",
                **{k: "" for k in RESULTS_HEADER[6:]},
            })
            cache.add(sn)
            _save_cache(CACHE_PATH, cache)
            continue

        pdf_found += 1
        print(f" — {len(text):,} chars", end="", flush=True)

        # Step 2: extract characteristics
        try:
            review = extract_decision_summary_characteristics(
                decision_summary=text,
                device_name=device.device_name,
                submission_number=sn,
                client=client,
                reviews_dir=REVIEWS_DIR,
            )
            print(f" — patients: {review.n_patients[:40]}")
            _append_row(RESULTS_CSV, {
                "submission_number": sn,
                "device_name": device.device_name,
                "company": device.company,
                "panel": device.panel,
                "decision_date": device.decision_date,
                "pdf_found": "Yes",
                "n_patients": review.n_patients,
                "n_samples": review.n_samples,
                "patients_vs_samples": review.patients_vs_samples,
                "multi_site": review.multi_site,
                "baseline_comparison": review.baseline_comparison,
                "demographics_disclosed": review.demographics_disclosed,
                "confidence_intervals": review.confidence_intervals,
                "womens_health": review.womens_health,
            })
        except Exception as exc:
            print(f" — ERROR: {exc}")
            errors += 1

        cache.add(sn)
        _save_cache(CACHE_PATH, cache)
        time.sleep(0.5)  # light rate-limit buffer

    print(f"\nDone. PDF found: {pdf_found}, missing: {pdf_missing}, errors: {errors}")
    print(f"Results CSV: {RESULTS_CSV}")


def main():
    parser = argparse.ArgumentParser(description="Decision summary extraction for 2024-2025 devices")
    parser.add_argument("--year", type=int, choices=[2024, 2025], help="Restrict to one year (default: both)")
    parser.add_argument("--limit", type=int, help="Max devices to process (for testing)")
    parser.add_argument("--rerun", metavar="K-NUMBER", help="Force rerun a single device by submission number")
    args = parser.parse_args()

    years = {args.year} if args.year else {2024, 2025}
    run(years=years, limit=args.limit, rerun=args.rerun)


if __name__ == "__main__":
    main()
