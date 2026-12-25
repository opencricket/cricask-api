import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

class Settings:
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    DATABASE_URL: str = os.getenv("DATABASE_URL", "")
    SCHEMA_FILE_PATH: Path = BASE_DIR / "data" / "db_schema.md"
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    SQLITE_PATH = BASE_DIR / "data" / "cricket_data.db"
    DB_CUTOFF_DATE: str = os.getenv("DB_CUTOFF_DATE", "2026-12-21")
    SESSION_MAX_SIZE: int = int(os.getenv("SESSION_MAX_SIZE", "500"))
    SESSION_TTL_SECONDS: int = int(os.getenv("SESSION_TTL_SECONDS", "1800"))
    SESSION_MAX_TURNS: int = int(os.getenv("SESSION_MAX_TURNS", "6"))

settings = Settings()