"""
Extract study characteristics from an FDA decision summary PDF.

Unlike peer_reviewer.py (which reviews published papers), this module
extracts structured fields from the FDA's own decision document — the
pivotal study data the FDA evaluated when clearing the device.
"""

import json
import re
import time
from pathlib import Path

import openai

import config
from models import DecisionSummaryReview

_CHUNK_SIZE = 24_000   # chars per chunk sent to the model (~6 000 tokens)
_CHUNK_OVERLAP = 2_000  # overlap between chunks to avoid missing text at boundaries
_API_DELAY = 1.0


_SYSTEM_PROMPT = """\
You are a clinical research analyst extracting factual study characteristics \
from FDA medical device decision summary documents. Extract only what is \
explicitly stated — do not infer or assume. If a field is not mentioned, \
say "Not reported".\
"""

_PROMPT_TEMPLATE = """\
Extract the following study characteristics from the FDA decision summary below. \
Return a JSON object with exactly these keys:

- n_patients           : The number of human patients (people) whose data were \
used in ANY performance study described in this document — including studies \
labeled "Non-Clinical Performance Data", "Analytical Performance", or similar, \
as long as human-derived data (patient images, scans, specimens) were used. \
IMPORTANT: Report ALL cohorts separately, including training data when it comes \
from human patients (e.g. "Training: 32,292; Test: 806"). \
Do not report only the test/validation cohort. \
If the document only reports scan/image counts without mentioning distinct \
patients, report the scan counts with a note \
(e.g. "126 CBCT scans (patients not specified)"). \
If no human data at all, say "Not reported".

- n_samples            : The number of samples, images, scans, clips, specimens, \
or observations analyzed — if this differs from the number of patients. For \
example, if 134 patients provided 26,362 ultrasound clips, \
n_samples = "26,362 clips"; if 32,292 patients each contributed ~4 mammogram \
images, n_samples = "~129,168 images". \
If samples = patients (one observation per patient), \
say "Same as patients". If not reported, say "Not reported".

- patients_vs_samples  : Were multiple samples (images, lesions, scans, \
time-points, specimens) from the same patient treated as statistically \
independent units in the analysis? Answer one of: \
"Yes — pseudoreplication risk (multiple observations per patient treated as independent)", \
"No — dependence correctly handled (e.g. mixed models, per-patient aggregation, \
clustered standard errors)", or \
"N/A — one observation per patient". \
Quote or describe the specific passage that reveals this.

- multi_site           : Is the study multi-site? Answer "Yes" or "No", then \
specify the number of sites and their names/countries if stated. If single-site, \
name the institution if given.

- baseline_comparison  : What comparator or baseline was used? Examples: \
radiologist reads, standard of care, prior software version, reader consensus, \
predicate device, no comparator. Quote the description if available.

- demographics_disclosed : Which patient demographic variables are reported? \
Specify which of the following are disclosed (age, sex/gender, race/ethnicity, \
comorbidities) and which are missing. Format: \
"Disclosed: [list] / Not reported: [list]".

- confidence_intervals : Are confidence intervals (CIs) reported for the primary \
performance metrics? Answer "Yes" or "No", then name the metrics that have CIs \
and any that do not.

- womens_health        : Does this device or study relate to women's health, \
pregnancy, gynecology, breast health, obstetrics, or conditions that predominantly \
or disproportionately affect women? Answer "Yes" or "No" with a one-sentence \
rationale.

Return ONLY valid JSON, no markdown fences, no preamble.

--- FDA DECISION SUMMARY ---
{decision_summary}
"""


def _chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks of _CHUNK_SIZE chars."""
    if len(text) <= _CHUNK_SIZE:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + _CHUNK_SIZE])
        start += _CHUNK_SIZE - _CHUNK_OVERLAP
    return chunks


def _merge_results(results: list[dict]) -> dict:
    """Merge extracted fields across chunks.

    Rules (in priority order):
    1. If existing is empty or "Not reported", replace with any informative value.
    2. If both existing and new are informative, keep the LONGER one — later
       chunks often see more context (overlap) and produce more complete answers.
    """
    merged = {}
    for data in results:
        for key, val in data.items():
            val_str = str(val).strip() if val is not None else ""
            existing = merged.get(key, "")
            existing_informative = existing and not existing.lower().startswith("not reported")
            new_informative = val_str and not val_str.lower().startswith("not reported")

            if not existing:
                merged[key] = val_str
            elif not existing_informative and new_informative:
                merged[key] = val_str
            elif existing_informative and new_informative and len(val_str) > len(existing):
                merged[key] = val_str
    return merged


def _extract_json(raw: str) -> dict:
    clean = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()
    start = clean.find("{")
    end = clean.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError("No JSON object found in response")
    return json.loads(clean[start:end])


def _format_markdown(device_name: str, submission_number: str, review: DecisionSummaryReview) -> str:
    lines = [
        f"# FDA Decision Summary: Study Characteristics",
        "",
        f"**Device:** {device_name} ({submission_number})  ",
        "",
        "---",
        "",
        "## Study Characteristics",
        "",
        "| Characteristic | Value |",
        "|---|---|",
        f"| Patients (N) | {review.n_patients} |",
        f"| Samples (N) | {review.n_samples} |",
        f"| Patients vs. Samples | {review.patients_vs_samples} |",
        f"| Multi-site | {review.multi_site} |",
        f"| Baseline Comparison | {review.baseline_comparison} |",
        f"| Demographics Disclosed | {review.demographics_disclosed} |",
        f"| Confidence Intervals | {review.confidence_intervals} |",
        f"| Women's Health | {review.womens_health} |",
    ]
    return "\n".join(lines)


def extract_decision_summary_characteristics(
    decision_summary: str,
    device_name: str,
    submission_number: str,
    client: openai.OpenAI,
    reviews_dir: Path,
) -> DecisionSummaryReview:
    """
    Extract structured study characteristics from an FDA decision summary.

    Writes a Markdown file at reviews_dir/{submission_number}/decision_summary.md
    and returns a DecisionSummaryReview dataclass.

    Long documents are split into overlapping chunks; results are merged by
    preferring informative values over "Not reported" across chunks.
    """
    def _str(val) -> str:
        if isinstance(val, list):
            return "\n".join(f"- {item}" if not str(item).startswith("-") else str(item) for item in val)
        return str(val) if val is not None else ""

    chunks = _chunk_text(decision_summary)
    chunk_results = []
    all_raws = []

    for chunk in chunks:
        prompt = _PROMPT_TEMPLATE.format(decision_summary=chunk)
        response = client.chat.completions.create(
            model=config.OPENAI_MODEL,
            max_tokens=2000,
            temperature=0,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        time.sleep(_API_DELAY)
        raw = response.choices[0].message.content.strip()
        all_raws.append(raw)
        try:
            chunk_results.append(_extract_json(raw))
        except (ValueError, json.JSONDecodeError):
            pass  # skip unparseable chunks; others will fill in

    combined_raw = "\n---\n".join(all_raws)

    if not chunk_results:
        _pe = "(parse error)"
        review = DecisionSummaryReview(
            n_patients=_pe,
            n_samples=_pe,
            patients_vs_samples=_pe,
            multi_site=_pe,
            baseline_comparison=_pe,
            demographics_disclosed=_pe,
            confidence_intervals=_pe,
            womens_health=_pe,
            raw_response=combined_raw,
        )
    else:
        data = _merge_results(chunk_results)
        review = DecisionSummaryReview(
            n_patients=_str(data.get("n_patients", "Not reported")),
            n_samples=_str(data.get("n_samples", "Not reported")),
            patients_vs_samples=_str(data.get("patients_vs_samples", "Not reported")),
            multi_site=_str(data.get("multi_site", "Not reported")),
            baseline_comparison=_str(data.get("baseline_comparison", "Not reported")),
            demographics_disclosed=_str(data.get("demographics_disclosed", "Not reported")),
            confidence_intervals=_str(data.get("confidence_intervals", "Not reported")),
            womens_health=_str(data.get("womens_health", "Not reported")),
            raw_response=combined_raw,
        )

    # Write markdown file
    out_dir = reviews_dir / submission_number
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "decision_summary.md"
    md_path.write_text(
        _format_markdown(device_name, submission_number, review),
        encoding="utf-8",
    )

    return review
