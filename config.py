import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

PDF_PATH = BASE_DIR / "mirai_academic_and_hostel_handbook_50p.pdf"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "mirai_handbook"

EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 5
