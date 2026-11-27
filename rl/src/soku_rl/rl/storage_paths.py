"""Choose a storage root for private game data and training outputs."""

import os
from pathlib import Path


def storage_root():
    configured = os.environ.get("SOKURL_STORAGE_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    legacy = Path("P:/SokuRL")
    if os.name == "nt" and legacy.is_dir():
        return legacy.resolve()
    return (Path(__file__).resolve().parents[4] / "rl" / "runs" / "storage").resolve()
