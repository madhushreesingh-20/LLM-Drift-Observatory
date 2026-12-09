"""Settings come from environment variables or a local .env file. Secrets are never sent to the browser."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
DATA = BACKEND / "data"


def load_env(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"'))


load_env()

DEFAULT_DB = "data/database/llm_drift.db"   # relative to the project root


def database_path() -> Path:
    """SQLITE_PATH (absolute, or relative to the project root). The legacy DATABASE_URL=sqlite:///... also works."""
    raw = os.environ.get("SQLITE_PATH", "").strip()
    url = os.environ.get("DATABASE_URL", "").strip()
    if not raw and url.startswith("sqlite:///"):
        raw = url.split("sqlite:///", 1)[1]
    path = Path(raw or DEFAULT_DB)
    return path if path.is_absolute() else ROOT / path


def admin_token() -> str:
    """Only needed when the server listens beyond this computer. Local demonstrations never ask for it."""
    return os.environ.get("ADMIN_TOKEN", "")


def replay_pacing_s() -> float:
    """Pause between recorded responses during replay so progress is visible. Not a latency: latency shown is the
    value recorded in the archive. 0 disables pacing (tests)."""
    try:
        return max(0.0, min(2.0, float(os.environ.get("REPLAY_PACING_S", "0.25"))))
    except ValueError:
        return 0.25


def live_timeout_s() -> float:
    try:
        return max(5.0, min(120.0, float(os.environ.get("LIVE_TIMEOUT_S", "45"))))
    except ValueError:
        return 45.0
