import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def add_project_to_path() -> Path:
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return PROJECT_ROOT


def chdir_project_root() -> Path:
    os.chdir(PROJECT_ROOT)
    return PROJECT_ROOT


def _parse_env_line(line: str):
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None, None
    key, value = stripped.split("=", 1)
    key = key.strip()
    value = value.strip().strip("'").strip('"')
    return key, value


def load_dotenv(dotenv_path: Path | None = None, override: bool = False) -> Path:
    dotenv_path = dotenv_path or (PROJECT_ROOT / ".env")
    if not dotenv_path.exists():
        return dotenv_path
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        key, value = _parse_env_line(line)
        if key and (override or key not in os.environ):
            os.environ[key] = value
    return dotenv_path


def ensure_runtime_ready(chdir: bool = False) -> Path:
    load_dotenv()
    add_project_to_path()
    if chdir:
        chdir_project_root()
    return PROJECT_ROOT


def env_path(name: str, default: str | Path) -> Path:
    return Path(os.getenv(name, str(default)))


def data_root() -> Path:
    return env_path("JOPA_DATA_ROOT", PROJECT_ROOT / "data")


def weights_root() -> Path:
    return env_path("JOPA_WEIGHTS_ROOT", PROJECT_ROOT / "weights")


def external_root() -> Path:
    return env_path("JOPA_EXTERNAL_ROOT", PROJECT_ROOT / "external")


def dump_root() -> Path:
    return env_path("JOPA_DUMP_ROOT", PROJECT_ROOT / "dump")


def log_root() -> Path:
    return env_path("JOPA_LOG_ROOT", PROJECT_ROOT / "logs")
