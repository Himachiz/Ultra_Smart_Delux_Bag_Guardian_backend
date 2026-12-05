from pathlib import Path
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"


def _load_env_file(path: Path) -> None:
    """Load key=value pairs from backend/.env without overriding existing OS environment variables."""
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=path, override=False)
        return
    except ImportError:
        pass

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(ENV_FILE)

DATA_DIR = BASE_DIR / "data"
VECTORS_DIR = DATA_DIR / "vectors"
ENROLL_CLIPS_DIR = DATA_DIR / "enroll_clips"
SOUNDS_DIR = DATA_DIR / "sounds"
MODELS_DIR = BASE_DIR / "pretrained_models"
DB_PATH = DATA_DIR / "app.db"

# Security & CORS settings
API_KEY = os.getenv("API_KEY", "").strip()
_raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
ALLOWED_ORIGINS: list[str] = (
    ["*"]
    if _raw_origins in ("", "*")
    else [origin.strip() for origin in _raw_origins.split(",") if origin.strip()]
)
ENABLE_DOCS = os.getenv("ENABLE_DOCS", "true").strip().lower() in ("1", "true", "yes")

# Audio & Embedding constants (matching Phase 1 diagram)
TARGET_SAMPLE_RATE = 16000
EMBEDDING_DIM = 192  # ECAPA-TDNN output: 1x [192] float32 (~768 B)

# Enrollment settings (3-5 clips in diagram)
MIN_ENROLL_CLIPS = 3
MAX_ENROLL_CLIPS = 5
DEFAULT_TARGET_CLIPS = 3

# Verification settings
DEFAULT_SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.55"))

# Model identifiers
ECAPA_MODEL_SOURCE = os.getenv("ECAPA_MODEL_SOURCE", "speechbrain/spkrec-ecapa-voxceleb")
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")  # Multilingual (Thai + English)

# NETPIE 2020 REST API settings
NETPIE_API_BASE = os.getenv("NETPIE_API_BASE", "https://api.netpie.io/v2/device").rstrip("/")
NETPIE_CLIENT_ID = os.getenv("NETPIE_CLIENT_ID", "").strip()
NETPIE_TOKEN = os.getenv("NETPIE_TOKEN", "").strip()
NETPIE_DEVICE_NAME = os.getenv("NETPIE_DEVICE_NAME", "gateway01").strip() or "gateway01"
NETPIE_AUTO_POLL_SECONDS = float(os.getenv("NETPIE_AUTO_POLL_SECONDS", "5"))


def ensure_directories() -> None:
    for directory in (DATA_DIR, VECTORS_DIR, ENROLL_CLIPS_DIR, SOUNDS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
