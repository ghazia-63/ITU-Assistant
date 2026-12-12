"""Central settings. Secrets come only from environment variables (never commit them)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
INDEX_DIR = DATA / "index"
PAGES = DATA / "pages.jsonl"
QUERY_LOG = DATA / "query_log.sqlite"

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Answer generation runs fully offline: no API key or paid service.
#   "local"      : small open instruct model on the CPU via Hugging Face transformers (default)
#   "extractive" : no language model, picks the best-matching sentences from the sources (instant)
GENERATOR = os.getenv("GENERATOR", "local")
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))
# Each source chunk is trimmed to this many words in the prompt, to keep CPU generation fast.
PROMPT_CHUNK_WORDS = int(os.getenv("PROMPT_CHUNK_WORDS", "200"))
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "180"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))
TOP_K = int(os.getenv("TOP_K", "6"))
# Below this cosine similarity for the best chunk, the question is flagged "low confidence".
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.35"))
# Extractive mode declines when no source sentence reaches this cosine similarity to the question.
EXTRACTIVE_MIN_SIM = float(os.getenv("EXTRACTIVE_MIN_SIM", "0.5"))
