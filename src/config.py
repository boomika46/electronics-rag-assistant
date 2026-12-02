from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

BOOKS_DIR = Path(os.getenv("BOOKS_DIR", ROOT / "data" / "books"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", ROOT / "storage"))
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
FAISS_PATH = INDEX_DIR / "vectors.faiss"
BM25_PATH = INDEX_DIR / "bm25.pkl"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TOP_CANDIDATES = 15
FINAL_CONTEXTS = 5
