"""Central settings. Secrets come only from environment variables (never commit them)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
INDEX_DIR = DATA / "index"
PAGES = DATA / "pages.jsonl"
QUERY_LOG = DATA / "query_log.sqlite"

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "180"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))
TOP_K = int(os.getenv("TOP_K", "6"))
# Below this cosine similarity for the best chunk, the question is flagged "low confidence".
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.35"))
