import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_API_KEY = "FILL IN API KEY"
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")
UNPAYWALL_EMAIL = os.getenv("UNPAYWALL_EMAIL", "")

OPENAI_MODEL = "gpt-4o"
MAX_PAPERS_PER_DEVICE = 5
DEFAULT_LIMIT = 50

PUBMED_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
SEMANTIC_SCHOLAR_BASE_URL = "https://api.semanticscholar.org/graph/v1"
PMC_OA_URL = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
UNPAYWALL_BASE_URL = "https://api.unpaywall.org/v2"

# CSV column names
CSV_SUBMISSION_NUMBER = "Submission Number"
CSV_DEVICE_NAME = "Device"
CSV_COMPANY = "Company"
CSV_DECISION_DATE = "Date of Final Decision"
CSV_PANEL = "Panel (Lead)"
CSV_PRODUCT_CODE = "Primary Product Code"
