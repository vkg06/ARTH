"""All settings in one place. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
VECTOR_DB_PATH = Path(os.getenv("VECTOR_DB_PATH", ROOT / "vector_store"))
STATIC_DIR = ROOT / "frontend" / "dist"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

# "fastembed" = semantic + keyword (hybrid). "none" = keyword only (very low memory).
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "fastembed")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))
# A question is "off topic" when both signals fall below these values.
MIN_DENSE_SIMILARITY = float(os.getenv("MIN_DENSE_SIMILARITY", "0.60"))
MIN_KEYWORD_COVERAGE = float(os.getenv("MIN_KEYWORD_COVERAGE", "0.30"))

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))

CATEGORIES = {
    "sample_1.pdf": "Fixed Deposits & Wealth",
    "sample_2.pdf": "Payments & UPI",
    "sample_3.pdf": "Credit Cards",
    "sample_4.pdf": "Savings Accounts",
    "sample_5.pdf": "Personal Loans",
    "sample_6.pdf": "KYC & Security",
}
