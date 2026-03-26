from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Device:
    submission_number: str
    device_name: str
    company: str
    decision_date: str
    panel: str
    product_code: str


@dataclass
class Paper:
    title: str
    source: str  # "openai_search"
    pmid: Optional[str] = None
    authors: list[str] = field(default_factory=list)
    journal: Optional[str] = None
    year: Optional[int] = None
    abstract: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None   # direct link to the paper
    full_text_path: Optional[str] = None  # local path if downloaded
    citation_count: Optional[int] = None

    def safe_id(self) -> str:
        """Return a filesystem-safe identifier for this paper."""
        if self.pmid:
            return f"pmid_{self.pmid}"
        if self.doi:
            return "doi_" + self.doi.replace("/", "_").replace(".", "_")
        safe = "".join(c if c.isalnum() else "_" for c in self.title[:60])
        return safe


@dataclass
class PeerReview:
    paper: Paper
    clinical_context: str               # clinical decision the tool addresses; proposed use
    n_patients: str                     # exact number of patients/subjects enrolled
    demographics_disclosed: str         # age, sex, race/ethnicity — what is and isn't reported
    experimental_setup: str             # study design, setting, time period
    metrics: str                        # metrics reported and their values
    journal_impact_factor: str          # journal name and approximate impact factor
    multi_site: str                     # multi-site? how many sites, which countries
    womens_health: str                  # whether study relates to women's health
    confidence_intervals_reported: str  # whether CIs are reported for main metrics
    dependent_observations: str         # are multiple obs per patient treated as independent?
    outcome_selection: str              # evidence of selection on the outcome in reporting
    raw_response: str = ""


@dataclass
class DecisionSummaryReview:
    n_patients: str                  # number of patients (people) enrolled
    n_samples: str                   # number of samples/images/observations if different
    patients_vs_samples: str         # were multiple samples per patient treated as independent?
    multi_site: str                  # single vs. multi-site; site count and names
    baseline_comparison: str         # comparator used (reader study, standard of care, none, etc.)
    demographics_disclosed: str      # age, sex, race/ethnicity, comorbidities — what is/isn't reported
    confidence_intervals: str        # whether CIs are reported for primary performance metrics
    womens_health: str               # relates to women's health? Yes/No + rationale
    raw_response: str = ""


@dataclass
class DeviceReport:
    device: Device
    papers: list[Paper] = field(default_factory=list)
    reviews: list[PeerReview] = field(default_factory=list)
    summary: str = ""
    decision_summary: Optional[str] = None  # text from FDA decision summary PDF
    decision_review: Optional[DecisionSummaryReview] = None  # characteristics extracted from FDA summary
