"""Lossless, verified archival of closed injection work/log artifacts."""
import gzip
import hashlib
import os
from pathlib import Path


def digest_stream(source):
    h = hashlib.sha256()
    for block in iter(lambda: source.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def compress_losslessly(path, expected_sha256=None):
    """Remove raw bytes only after gzip readback matches the full raw SHA.

    Atomic publication, original retained on any compression/readback error.
    A pre-existing archive must match before it can replace a raw file.
    """
    path = Path(path)
    archive = path.with_name(path.name + ".gz")
    with path.open("rb") as source:
        original_sha = digest_stream(source)
    if expected_sha256 is not None and original_sha != expected_sha256:
        raise RuntimeError(f"Refusing to archive changed source: {path}")
    raw_bytes = path.stat().st_size
    temporary = archive.with_name(archive.name + f".tmp.{os.getpid()}")
    try:
        if not archive.exists():
            with path.open("rb") as source, gzip.open(temporary, "wb", compresslevel=1) as target:
                for block in iter(lambda: source.read(1 << 20), b""):
                    target.write(block)
            with gzip.open(temporary, "rb") as source:
                if digest_stream(source) != original_sha:
                    raise RuntimeError(f"Archive verification failed: {path}")
            temporary.replace(archive)
        else:
            with gzip.open(archive, "rb") as source:
                if digest_stream(source) != original_sha:
                    raise RuntimeError(f"Existing archive disagrees with source: {path}")
        with archive.open("rb") as source:
            archive_sha = digest_stream(source)
        info = dict(original_path=str(path), archive_path=str(archive),
            original_sha256=original_sha, archive_sha256=archive_sha,
            original_bytes=raw_bytes, archive_bytes=archive.stat().st_size,
            decompression_verified=True)
        path.unlink()
        return info
    finally:
        temporary.unlink(missing_ok=True)
