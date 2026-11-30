"""Bounded anonymous HTTPS downloads with provenance and checksum verification."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from .config import resolve_path, validate_config, validate_download_source

LOG = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_file(path: Path, source: dict) -> str:
    if path.stat().st_size != source["expected_bytes"]:
        raise ValueError(f"Size mismatch for {path.name}; expected {source['expected_bytes']} bytes")
    digest = sha256_file(path)
    if source.get("sha256") and digest != source["sha256"]:
        raise ValueError(f"SHA256 mismatch for {path.name}; existing data was not overwritten")
    return digest


def download_one(source: dict, destination: Path, *, timeout: float = 45, retries: int = 3) -> dict:
    """Do not overwrite a corrupt existing file. Temporary downloads are atomic."""
    validate_download_source(source)
    path = destination / source["filename"]
    sidecar = path.with_suffix(path.suffix + ".download.json")
    if path.exists():
        digest = _check_file(path, source)
        previous = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        if previous.get("sha256") and previous["sha256"] != digest:
            raise ValueError(f"Local provenance mismatch for {path.name}")
        LOG.info("Verified cached %s", path.name)
        return {
            **previous, "source_id": source["id"], "url": source["url"],
            "filename": path.name, "bytes": path.stat().st_size, "sha256": digest,
        }
    destination.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(retries):
        temporary = None
        try:
            request = Request(source["url"], headers={"User-Agent": "idea-to-heightmap-data/0.2"})
            with urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise ValueError(f"Unexpected HTTP status: {response.status}")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != source["expected_bytes"]:
                    raise ValueError(f"Remote size changed for {source['id']}; review the manifest")
                with tempfile.NamedTemporaryFile(dir=destination, prefix=path.name + ".", suffix=".part", delete=False) as handle:
                    temporary = Path(handle.name)
                    count = 0
                    while chunk := response.read(1024 * 1024):
                        count += len(chunk)
                        if count > source["expected_bytes"]:
                            raise ValueError("Download exceeded expected_bytes; refusing unbounded download")
                        handle.write(chunk)
                    handle.flush()
                    os.fsync(handle.fileno())
                digest = _check_file(temporary, source)
                record = {
                    "source_id": source["id"], "region": source["region"], "split": source["split"],
                    "url": source["url"], "filename": path.name, "bytes": count, "sha256": digest,
                    "etag": response.headers.get("ETag"), "last_modified": response.headers.get("Last-Modified"),
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            os.replace(temporary, path)
            temporary = None
            sidecar.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            LOG.info("Downloaded %s (%s bytes, SHA256 %s)", source["id"], count, digest)
            return record
        except (OSError, URLError, TimeoutError) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 4))
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()  # Only our incomplete temporary file, never user data.
    raise RuntimeError(f"Could not download {source['id']} after {retries} attempts") from last_error


def download_dataset(config: dict, root: Path) -> dict:
    validate_config(config)
    raw_dir = resolve_path(root, config["paths"]["raw"])
    records = [download_one(source, raw_dir) for source in config["sources"]]
    result = {
        "schema_version": 1, "dataset_id": config["dataset_id"],
        "product": config.get("product"), "sources": records,
        "total_bytes": sum(record["bytes"] for record in records),
    }
    (raw_dir / "downloads.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result
