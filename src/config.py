"""Load API key and config from environment."""
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Project paths
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
INDEX_DIR = PROJECT_ROOT / "index"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not set. Copy .env.example to .env and add your key from https://aistudio.google.com/apikey"
    )

# Model names (free tier)
# Chat model: fast, cheap, good enough for RAG
GEMINI_CHAT_MODEL = "gemini-2.0-flash"
# Embedding model: current recommended general-purpose embedding
# (previously we used text-embedding-004, which is no longer available
# for embedContent in your region/API version)
GEMINI_EMBED_MODEL = "gemini-embedding-001"

# RAG settings
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
TOP_K_RAG = 5

# PageIndex-style settings
PAGES_PER_NODE = 8
MAX_NODES_FOR_TREE_SEARCH = 10
