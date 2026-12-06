import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Disable ChromaDB telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"
try:
    import posthog
    posthog.capture = lambda *args, **kwargs: None
except Exception:
    pass
try:
    import chromadb.telemetry.product.posthog as chroma_posthog
    chroma_posthog.Posthog.capture = lambda *args, **kwargs: None
except Exception:
    pass

logger = logging.getLogger(__name__)

# Base directory - project root
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# ==============================================
# API KEYS & MODELS CONFIGURATION
# ==============================================
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file!")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file!")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")

# ==============================================
# DATABASE CONFIGURATION
# ==============================================
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./Data/chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "sid_codebase")

CHROMA_DB_PATH = str(BASE_DIR / CHROMA_DB_PATH)

# ==============================================
# STORAGE & LOG CONFIGURATION
# ==============================================
DATA_DIR = str(BASE_DIR / "Data")
LOG_DIR = str(BASE_DIR / os.getenv("LOG_DIR", "./Data/logs"))
MANIFEST_PATH = str(BASE_DIR / "Data" / "sid_manifest.json")

# ==============================================
# PARSING & RETRIEVAL CONFIGURATION
# ==============================================
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", 1500))
MIN_CHUNK_CHARS = int(os.getenv("MIN_CHUNK_CHARS", 50))
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", 5))

# ==============================================
# SERVER CONFIGURATION
# ==============================================
BACKEND_HOST = os.getenv("BACKEND_HOST", "0.0.0.0")
BACKEND_PORT = int(os.getenv("PORT", os.getenv("BACKEND_PORT", 8000)))

# ==============================================
# DIRECTORY VERIFICATION
# ==============================================
def ensure_directories():
    """Create necessary directories if they don't exist"""
    for d in [DATA_DIR, LOG_DIR, CHROMA_DB_PATH]:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info("Sid directories verified")


def log_config():
    """Log current Sid configuration"""
    logger.info("Sid Engine Configuration:")
    logger.info(f"Google API Key: {'Configured' if GOOGLE_API_KEY else 'Missing'}")
    logger.info(f"Groq API Key: {'Configured' if GROQ_API_KEY else 'Missing'}")
    logger.info(f"LLM Model: {LLM_MODEL}")
    logger.info(f"Embedding Model: {EMBEDDING_MODEL}")
    logger.info(f"ChromaDB Path: {CHROMA_DB_PATH}")
    logger.info(f"Collection Name: {COLLECTION_NAME}")
    logger.info(f"Top K Results: {TOP_K_RESULTS}")