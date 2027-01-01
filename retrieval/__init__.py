import hashlib
from functools import lru_cache


@lru_cache(maxsize=2048)
def photo_digest(path, mtime_ns):
    """Cache the exact file digest until the catalogue photo changes."""
    with path.open("rb") as photo:
        return hashlib.file_digest(photo, "sha256").digest()
