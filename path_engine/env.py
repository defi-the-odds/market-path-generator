import os
from pathlib import Path


def load_dotenv() -> None:
    """Load the first .env file found from cwd upward into os.environ."""
    directory = Path.cwd()
    while True:
        env_path = directory / ".env"
        if env_path.is_file():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
            return
        if directory.parent == directory:
            return
        directory = directory.parent
