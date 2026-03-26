"""
Generate a structured peer review for a paper using Claude.

The review focuses on deployment-critical flaws and is saved as a Markdown file.
"""

import json
import re
import time
from pathlib import Path

import openai

import config
from models import Paper, PeerReview

_MAX_FULL_TEXT_CHARS = 24_000  # ~6 000 tokens; leave room for prompt
_REVIEW_DELAY = 1.0  # seconds between API calls

# Approximate impact factors (2023/2024 JCR). Keys are lowercase substrings that
# uniquely identify the journal; matched case-insensitively against paper.journal.
_JOURNAL_IF: dict[str, tuple[str, float]] = {
    # General / high-impact
    "new england journal": ("New England Journal of Medicine", 176.1),
    "nejm": ("New England Journal of Medicine", 176.1),
    "lancet digital": ("The Lancet Digital Health", 36.6),
    "lancet oncology": ("The Lancet Oncology", 51.1),
    "lancet neurology": ("The Lancet Neurology", 48.0),
    "the lancet": ("The Lancet", 168.9),
    "jama network open": ("JAMA Network Open", 13.8),
    "jama dermatol": ("JAMA Dermatology", 19.7),
    "jama ophthalmol": ("JAMA Ophthalmology", 8.1),
    "jama cardiol": ("JAMA Cardiology", 24.0),
    "jama": ("JAMA", 157.0),
    "bmj open": ("BMJ Open", 2.9),
    "bmj": ("BMJ", 105.7),
    "nature medicine": ("Nature Medicine", 82.9),
    "nature communications": ("Nature Communications", 14.7),
    "nature biomedical": ("Nature Biomedical Engineering", 28.1),
    "npj digital medicine": ("npj Digital Medicine", 12.4),
    "npj precision oncology": ("npj Precision Oncology", 7.6),
    "cell": ("Cell", 66.9),
    "science translational": ("Science Translational Medicine", 17.1),
    # Radiology / imaging
    "radiology: artificial": ("Radiology: Artificial Intelligence", 8.1),
    "radiology": ("Radiology", 12.1),
    "european radiology": ("European Radiology", 4.7),
    "investigative radiology": ("Investigative Radiology", 5.2),
    "american journal of roentgenology": ("American Journal of Roentgenology", 4.0),
    "ajr": ("American Journal of Roentgenology", 4.0),
    "journal of the american college of radiology": ("Journal of the American College of Radiology", 4.0),
    "jacr": ("Journal of the American College of Radiology", 4.0),
    "academic radiology": ("Academic Radiology", 3.8),
    "neuroradiology": ("Neuroradiology", 2.4),
    "journal of neuroradiology": ("Journal of Neuroradiology", 2.8),
    "ajnr": ("AJNR: American Journal of Neuroradiology", 3.4),
    "journal of digital imaging": ("Journal of Digital Imaging", 2.6),
    "ultrasonics": ("Ultrasonics", 4.2),
    "ultrasound in medicine": ("Ultrasound in Medicine and Biology", 2.9),
    "journal of ultrasound": ("Journal of Ultrasound in Medicine", 2.1),
    # Medical image analysis / AI
    "medical image analysis": ("Medical Image Analysis", 10.7),
    "computerized medical imaging": ("Computerized Medical Imaging and Graphics", 5.7),
    "computers in biology": ("Computers in Biology and Medicine", 7.0),
    "artificial intelligence in medicine": ("Artificial Intelligence in Medicine", 7.0),
    "ieee transactions on medical imaging": ("IEEE Transactions on Medical Imaging", 10.6),
    "ieee journal of biomedical": ("IEEE Journal of Biomedical and Health Informatics", 7.7),
    "pattern recognition": ("Pattern Recognition", 8.0),
    "medical physics": ("Medical Physics", 4.1),
    "physics in medicine": ("Physics in Medicine and Biology", 3.5),
    "magnetic resonance in medicine": ("Magnetic Resonance in Medicine", 3.8),
    "nmr in biomedicine": ("NMR in Biomedicine", 3.2),
    "journal of magnetic resonance imaging": ("Journal of Magnetic Resonance Imaging", 4.1),
    # Informatics / digital health
    "journal of the american medical informatics": ("Journal of the American Medical Informatics Association", 6.3),
    "jamia": ("Journal of the American Medical Informatics Association", 6.3),
    "journal of medical internet research": ("Journal of Medical Internet Research", 5.4),
    "jmir": ("Journal of Medical Internet Research", 5.4),
    "npj digital": ("npj Digital Medicine", 12.4),
    # Cardiology
    "european heart journal": ("European Heart Journal", 39.3),
    "journal of the american college of cardiology": ("Journal of the American College of Cardiology", 24.0),
    "jacc imaging": ("JACC: Cardiovascular Imaging", 14.4),
    "jacc": ("Journal of the American College of Cardiology", 24.0),
    "circulation": ("Circulation", 35.5),
    "heart rhythm": ("Heart Rhythm", 5.9),
    # Pulmonology / chest
    "chest": ("Chest", 9.6),
    "american journal of respiratory": ("American Journal of Respiratory and Critical Care Medicine", 24.7),
    "thorax": ("Thorax", 9.9),
    # Neurology / neuroscience
    "brain": ("Brain", 14.5),
    "neurology": ("Neurology", 11.0),
    "stroke": ("Stroke", 10.0),
    "journal of neurology": ("Journal of Neurology", 7.7),
    "neuroimage": ("NeuroImage", 7.4),
    "human brain mapping": ("Human Brain Mapping", 5.7),
    # Ophthalmology
    "ophthalmology": ("Ophthalmology", 14.7),
    "british journal of ophthalmology": ("British Journal of Ophthalmology", 5.1),
    "investigative ophthalmology": ("Investigative Ophthalmology & Visual Science", 5.0),
    # Oncology
    "journal of clinical oncology": ("Journal of Clinical Oncology", 50.7),
    "annals of oncology": ("Annals of Oncology", 51.8),
    "cancer research": ("Cancer Research", 11.2),
    "cancer": ("Cancer", 6.9),
    "radiotherapy and oncology": ("Radiotherapy and Oncology", 6.9),
    "international journal of radiation oncology": ("International Journal of Radiation Oncology Biology Physics", 7.0),
    # Gastroenterology / endoscopy
    "gastroenterology": ("Gastroenterology", 29.4),
    "gut": ("Gut", 24.5),
    "endoscopy": ("Endoscopy", 10.9),
    # Pathology
    "modern pathology": ("Modern Pathology", 7.9),
    "journal of pathology": ("Journal of Pathology", 6.1),
    # General open-access
    "scientific reports": ("Scientific Reports", 3.8),
    "plos one": ("PLOS ONE", 3.7),
    "frontiers in medicine": ("Frontiers in Medicine", 3.1),
    "frontiers in oncology": ("Frontiers in Oncology", 4.7),
    "diagnostics": ("Diagnostics", 3.0),
    "annals of internal medicine": ("Annals of Internal Medicine", 19.6),
}


def _lookup_impact_factor(journal: str | None) -> str | None:
    """Return 'Journal Name (IF: X.X)' if the journal is in our table, else None.

    Matches the longest key first so 'neuroradiology' beats 'radiology'.
    """
    if not journal:
        return None
    j_lower = journal.lower()
    best_key = max(
        (key for key in _JOURNAL_IF if key in j_lower),
        key=len,
        default=None,
    )
    if best_key:
        canonical, if_val = _JOURNAL_IF[best_key]
        return f"{canonical} (IF: {if_val})"
    return None

_SYSTEM_PROMPT = """\
You are a senior clinical research methodologist and biostatistician reviewing \
peer-reviewed papers about AI/ML-enabled medical devices. Your goal is to assess \
whether the evidence supports safe clinical deployment.

Be specific and evidence-based — quote numbers, comparators, and statistics from the \
paper. Do not raise generic concerns; only flag issues actually present in this paper.\
"""

_USER_PROMPT_TEMPLATE = """\
Review the paper below and return a JSON object with exactly these keys:

- clinical_context              : What clinical decision does this tool address? What is \
the proposed workflow integration (e.g. triage aid, reporting assistant, standalone \
diagnosis)? 1-2 sentences.

- n_patients                    : Exact number of patients or subjects enrolled. Report \
the number precisely as stated in the paper. If multiple cohorts, list each (e.g. \
"Training: 500, Validation: 100, Test: 80").

- demographics_disclosed        : Are patient demographics reported? Specify which are \
disclosed (age, sex/gender, race/ethnicity, comorbidities) and which are missing. \
Answer in the form "Yes — [list what is disclosed] / No — [list what is missing]".

- experimental_setup            : Study design (prospective/retrospective), patient \
population, and time period. Do NOT repeat the patient count (covered above).

- metrics                       : List every performance metric reported (e.g. AUC, \
sensitivity, specificity, Dice coefficient, Kappa, ICC). Include the actual values \
and confidence intervals where reported.

- baseline_comparison           : What comparators were used (e.g. radiologist reads, \
standard of care, prior software version, reader consensus)? How were baselines \
selected? If no comparison was made, say so explicitly.

- journal_impact_factor         : Name of the journal and its most recent approximate \
impact factor based on your knowledge. Format: "Journal Name (IF: X.X)". If the \
impact factor is unknown, write "Journal Name (IF: Unknown)".

- multi_site                    : Is this a multi-site study? Answer Yes or No, then \
specify the number of sites and countries/institutions involved. If single-site, \
name the institution if stated.

- womens_health                 : Does this study relate to women's health, pregnancy, \
gynecology, breast health, or conditions that predominantly or disproportionately \
affect women? Answer Yes or No with a one-sentence rationale.

- confidence_intervals_reported : Are confidence intervals (CIs) reported for the main \
performance metrics? Answer Yes or No, then specify which metrics have CIs and which \
do not.

- dependent_observations        : Are multiple observations from the same patient \
(e.g. multiple lesions, both eyes, multiple time points, multiple scans) treated as \
statistically independent in the analysis? Answer Yes (independence assumed — \
potential pseudoreplication), No (dependence correctly handled), or N/A (one \
observation per patient). Quote the specific analysis or wording that reveals this.

- outcome_selection             : Is there evidence that results are reported \
selectively on the outcome — e.g. the model was evaluated only on cases where it \
produced output, cases with confirmed pathology were enriched, a favourable \
subgroup was highlighted post-hoc, or metrics were chosen after seeing results? \
Answer Yes or No with a specific quote or description of the relevant passage. \
If no such evidence exists, say "No — no evidence of outcome selection found."

Return ONLY valid JSON, no markdown fences, no preamble.

--- FDA DECISION SUMMARY ---
{decision_summary}

--- PAPER ---
{paper_content}
"""


def _build_paper_content(paper: Paper) -> tuple[str, bool]:
    """Build the text block fed to the model for this paper.

    Returns (content, is_full_text) where is_full_text is False when
    falling back to abstract-only.
    """
    if paper.full_text_path:
        path = Path(paper.full_text_path)
        # Skip abstract-only .txt fallback files
        if path.suffix != ".txt":
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
                if len(raw) > 500:
                    return raw[:_MAX_FULL_TEXT_CHARS], True
            except OSError:
                pass

    # Fall back to structured metadata + abstract
    parts = [
        "NOTE: Full text unavailable — review is based on abstract only.",
        "",
        f"Title: {paper.title}",
        f"Authors: {', '.join(paper.authors)}",
        f"Journal: {paper.journal or 'Unknown'}",
        f"Year: {paper.year or 'Unknown'}",
        f"PMID: {paper.pmid or 'N/A'}",
        f"DOI: {paper.doi or 'N/A'}",
        "",
        "Abstract:",
        paper.abstract or "(No abstract available)",
    ]
    return "\n".join(parts), False


def _extract_json(raw: str) -> dict:
    """Extract the first JSON object from a Claude response."""
    # Strip markdown fences if present
    clean = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()
    # Find first { ... }
    start = clean.find("{")
    end = clean.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError("No JSON object found in response")
    return json.loads(clean[start:end])


def _format_markdown(device_name: str, submission_number: str, paper: Paper, review: PeerReview, is_full_text: bool = False) -> str:
    text_source = "full text" if is_full_text else "abstract only"
    lines = [
        f"# Peer Review: {paper.title}",
        "",
        f"**Device:** {device_name} ({submission_number})  ",
        f"**Journal:** {review.journal_impact_factor or paper.journal or 'Unknown'}  ",
        f"**Year:** {paper.year or 'Unknown'}  ",
        f"**Authors:** {', '.join(paper.authors) or 'Unknown'}  ",
        f"**PMID:** {paper.pmid or 'N/A'}  ",
        f"**DOI:** {paper.doi or 'N/A'}  ",
        f"**URL:** {paper.url or 'N/A'}  ",
        f"**Source:** {text_source}  ",
        "",
        "---",
        "",
        "## Study Characteristics",
        "",
        "| Characteristic | Value |",
        "|---|---|",
        f"| Patients (N) | {review.n_patients} |",
        f"| Demographics Disclosed | {review.demographics_disclosed} |",
        f"| Multi-site | {review.multi_site} |",
        f"| Women's Health | {review.womens_health} |",
        f"| Confidence Intervals | {review.confidence_intervals_reported} |",
        "",
        "---",
        "",
        "## Clinical Context",
        "",
        review.clinical_context,
        "",
        "## Experimental Set-up",
        "",
        review.experimental_setup,
        "",
        "## Metrics",
        "",
        review.metrics,
        "",
        "---",
        "",
        "## Statistical Concerns",
        "",
        "### Dependent Observations",
        "",
        review.dependent_observations,
        "",
        "### Outcome Selection",
        "",
        review.outcome_selection,
    ]
    return "\n".join(lines)


def generate_peer_review(
    paper: Paper,
    device_name: str,
    submission_number: str,
    client: openai.OpenAI,
    reviews_dir: Path,
    decision_summary: str | None = None,
) -> PeerReview:
    """
    Call OpenAI to generate a peer review and write the result as a Markdown file.

    Args:
        paper: Paper to review.
        device_name: Name of the FDA-cleared device.
        submission_number: FDA submission number (used for output path).
        client: OpenAI client instance.
        reviews_dir: Base directory for review output; file saved at
                     reviews_dir/{submission_number}/{safe_id}.md

    Returns:
        PeerReview dataclass.
    """
    paper_content, is_full_text = _build_paper_content(paper)
    fda_text = decision_summary or "(FDA decision summary not available)"
    prompt = _USER_PROMPT_TEMPLATE.format(
        paper_content=paper_content,
        decision_summary=fda_text,
    )

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        max_tokens=3000,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    time.sleep(_REVIEW_DELAY)

    raw = response.choices[0].message.content.strip()

    try:
        data = _extract_json(raw)
    except (ValueError, json.JSONDecodeError):
        # Return a minimal review indicating parse failure
        _pe = "(parse error)"
        review = PeerReview(
            paper=paper,
            clinical_context=_pe,
            n_patients=_pe,
            demographics_disclosed=_pe,
            experimental_setup=_pe,
            metrics=_pe,
            journal_impact_factor=_pe,
            multi_site=_pe,
            womens_health=_pe,
            confidence_intervals_reported=_pe,
            dependent_observations=_pe,
            outcome_selection=_pe,
            raw_response=raw,
        )
    else:
        def _str(val) -> str:
            """Coerce a value to string; join lists with newlines."""
            if isinstance(val, list):
                return "\n".join(f"- {item}" if not str(item).startswith("-") else str(item) for item in val)
            return str(val) if val is not None else ""

        review = PeerReview(
            paper=paper,
            clinical_context=_str(data.get("clinical_context", "")),
            n_patients=_str(data.get("n_patients", "")),
            demographics_disclosed=_str(data.get("demographics_disclosed", "")),
            experimental_setup=_str(data.get("experimental_setup", "")),
            metrics=_str(data.get("metrics", "")),
            journal_impact_factor=_lookup_impact_factor(paper.journal) or _str(data.get("journal_impact_factor", "")),
            multi_site=_str(data.get("multi_site", "")),
            womens_health=_str(data.get("womens_health", "")),
            confidence_intervals_reported=_str(data.get("confidence_intervals_reported", "")),
            dependent_observations=_str(data.get("dependent_observations", "")),
            outcome_selection=_str(data.get("outcome_selection", "")),
            raw_response=raw,
        )

    # Write markdown file
    out_dir = reviews_dir / submission_number
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{paper.safe_id()}.md"
    md_path.write_text(
        _format_markdown(device_name, submission_number, paper, review, is_full_text),
        encoding="utf-8",
    )

    return review
