"""
Main pipeline: load devices from CSV → find papers → download OA full text
               → generate peer reviews → write JSON reports + summary CSV.

Usage examples:
  python pipeline.py                          # process first 50 devices
  python pipeline.py --limit 10              # process 10 devices
  python pipeline.py --offset 50 --limit 50  # process devices 51-100 (resumable)
  python pipeline.py --device "IDx-DR"       # single device by name substring
  python pipeline.py --no-download           # skip PDF/XML downloads
  python pipeline.py --no-review             # skip Claude peer review
  python pipeline.py --csv path/to/file.csv  # custom CSV path
"""

import argparse
import csv
import dataclasses
import json
import sys
import time
from pathlib import Path

import openai

import config
from csv_loader import load_devices
from fda_fetcher import fetch_decision_summary
from models import Device, DeviceReport, PeerReview
from paper_downloader import download_paper
from paper_finder import find_papers
from decision_reviewer import extract_decision_summary_characteristics
from peer_reviewer import generate_peer_review


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_dict(obj) -> object:
    """Recursively convert dataclasses to plain dicts for JSON serialisation."""
    if dataclasses.is_dataclass(obj):
        return {k: _to_dict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, list):
        return [_to_dict(i) for i in obj]
    return obj


def _load_cache(cache_path: Path) -> set[str]:
    """Return set of already-processed submission numbers."""
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            return set(data.get("processed", []))
        except Exception:
            pass
    return set()


def _save_cache(cache_path: Path, processed: set[str]) -> None:
    """Atomically update the cache file."""
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"processed": sorted(processed)}, indent=2), encoding="utf-8")
    tmp.rename(cache_path)


def _append_summary_row(summary_path: Path, device: Device, report: DeviceReport) -> None:
    """Append one row to the summary CSV (creates headers if new file)."""
    is_new = not summary_path.exists()
    with open(summary_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow([
                "submission_number", "device_name", "company", "panel",
                "decision_date", "papers_found", "summary",
                "decision_n_patients", "decision_multi_site",
            ])
        dr = report.decision_review
        writer.writerow([
            device.submission_number,
            device.device_name,
            device.company,
            device.panel,
            device.decision_date,
            len(report.papers),
            report.summary,
            dr.n_patients if dr else "",
            dr.multi_site if dr else "",
        ])


def _print_summary(reports: list[DeviceReport]) -> None:
    print()
    print(f"{'Submission':<14} {'Device':<45} {'Papers':<7} {'Reviews'}")
    print("-" * 100)
    for r in reports:
        reviewed = f"{len(r.reviews)} reviewed" if r.reviews else "—"
        name = r.device.device_name[:43]
        print(f"{r.device.submission_number:<14} {name:<45} {len(r.papers):<7} {reviewed}")
    print()


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    csv_path: str = "ai-ml-enabled-devices-csv.csv",
    limit: int = config.DEFAULT_LIMIT,
    offset: int = 0,
    device_filter: str | None = None,
    output_dir: str = "output",
    do_download: bool = True,
    do_review: bool = True,
    do_decision_review: bool = True,
) -> list[DeviceReport]:
    # Validate API key early — needed for both paper search and review
    if not config.OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY is not set. Add it to your .env file or environment.")
        sys.exit(1)

    client = openai.OpenAI(api_key=config.OPENAI_API_KEY)

    # Set up output directories
    out = Path(output_dir)
    papers_dir = out / "papers"
    reviews_dir = out / "reviews"
    reports_dir = out / "reports"
    decisions_dir = out / "decision_summaries"
    cache_path = out / "cache" / "progress.json"
    summary_path = out / "summary.csv"

    for d in (papers_dir, reviews_dir, reports_dir, decisions_dir, cache_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    cache = _load_cache(cache_path)

    # Load devices
    print(f"Loading devices from {csv_path} (offset={offset}, limit={limit})…")
    devices = load_devices(csv_path, limit=limit, offset=offset)
    print(f"  Loaded {len(devices)} device(s).")

    if device_filter:
        f = device_filter.lower()
        devices = [
            d for d in devices
            if f in d.device_name.lower() or f in d.submission_number.lower()
        ]
        print(f"  After filter '{device_filter}': {len(devices)} device(s).")

    if not devices:
        print("No devices to process.")
        return []

    reports: list[DeviceReport] = []

    for idx, device in enumerate(devices, 1):
        print(f"\n[{idx}/{len(devices)}] {device.submission_number} — {device.device_name}")

        if device.submission_number in cache:
            print("  Skipping (already processed).")
            continue

        report = DeviceReport(device=device)

        # Step 0: fetch FDA decision summary (saves full PDF to decisions_dir)
        decision_summary = fetch_decision_summary(device.submission_number, save_dir=decisions_dir)
        report.decision_summary = decision_summary
        if decision_summary:
            print(f"  FDA decision summary: {len(decision_summary)} chars (PDF saved)")
        else:
            print("  FDA decision summary: not found")

        # Step 0b: extract study characteristics from FDA decision summary
        if do_decision_review and decision_summary:
            try:
                report.decision_review = extract_decision_summary_characteristics(
                    decision_summary=decision_summary,
                    device_name=device.device_name,
                    submission_number=device.submission_number,
                    client=client,
                    reviews_dir=reviews_dir,
                )
                print(f"  Decision summary characteristics extracted → reviews/{device.submission_number}/decision_summary.md")
            except Exception as exc:
                print(f"  Decision summary extraction failed: {exc}")

        # Step 1: find papers
        print("  Searching for papers…")
        papers = find_papers(device, client)
        report.papers = papers
        print(f"  Found {len(papers)} paper(s).")

        # Step 2: download
        if do_download and papers:
            dev_papers_dir = papers_dir / device.submission_number
            for paper in papers:
                try:
                    local = download_paper(paper, dev_papers_dir)
                    ext = Path(local).suffix
                    label = "full text" if ext != ".txt" else "abstract only"
                    print(f"    Downloaded [{ext}] ({label}): {paper.title[:55]}")
                except Exception as exc:
                    print(f"    Download failed for '{paper.title[:50]}': {exc}")

        # Step 3: peer review
        if do_review and papers:
            for paper in papers:
                print(f"  Reviewing: {paper.title[:65]}…")
                try:
                    review = generate_peer_review(
                        paper=paper,
                        device_name=device.device_name,
                        submission_number=device.submission_number,
                        decision_summary=report.decision_summary,
                        client=client,
                        reviews_dir=reviews_dir,
                    )
                    report.reviews.append(review)
                    dep = "⚠" if review.dependent_observations.lower().startswith("yes") else "ok"
                    sel = "⚠" if review.outcome_selection.lower().startswith("yes") else "ok"
                    print(f"    Dependent obs: {dep}  |  Outcome selection: {sel}")
                except Exception as exc:
                    print(f"    Review failed: {exc}")
                time.sleep(0.2)

        # Build summary text
        if report.reviews:
            report.summary = f"{len(papers)} paper(s) reviewed."
        elif papers:
            report.summary = f"{len(papers)} paper(s) found; peer review not run."
        else:
            report.summary = "No papers found."

        # Write JSON report
        report_path = reports_dir / f"{device.submission_number}.json"
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(_to_dict(report), fh, indent=2, default=str)

        # Append to summary CSV
        _append_summary_row(summary_path, device, report)

        # Only cache devices where papers were found; devices with 0 papers
        # are retried on the next run in case literature appears later.
        if papers:
            cache.add(device.submission_number)
            _save_cache(cache_path, cache)

        print(f"  Report: {report_path}")
        reports.append(report)

    _print_summary(reports)
    print(f"Summary CSV: {summary_path}")
    return reports


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FDA AI/ML device evidence pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--csv", default="ai-ml-enabled-devices-csv.csv", help="Path to devices CSV")
    parser.add_argument("--limit", type=int, default=config.DEFAULT_LIMIT, help="Max devices to process")
    parser.add_argument("--offset", type=int, default=0, help="Row offset (for batching)")
    parser.add_argument("--device", default=None, help="Filter by device name or submission number substring")
    parser.add_argument("--output-dir", default="output", help="Root output directory")
    parser.add_argument("--no-download", action="store_true", help="Skip paper downloads")
    parser.add_argument("--no-review", action="store_true", help="Skip paper peer review")
    parser.add_argument("--no-decision-review", action="store_true", help="Skip FDA decision summary extraction")
    args = parser.parse_args()

    run_pipeline(
        csv_path=args.csv,
        limit=args.limit,
        offset=args.offset,
        device_filter=args.device,
        output_dir=args.output_dir,
        do_download=not args.no_download,
        do_review=not args.no_review,
        do_decision_review=not args.no_decision_review,
    )


if __name__ == "__main__":
    main()
