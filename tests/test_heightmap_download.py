"""Integrity and bounded-I/O tests for the public DEM downloader (no network)."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from heightmap_data.config import validate_config
from heightmap_data.download import download_dataset, download_one


PAYLOAD = b"II*\x00DEM!"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


def source(**updates):
    result = {
        "id": "demo_tile",
        "filename": "demo.tif",
        "url": "https://public.example.org/demo.tif",
        "expected_bytes": len(PAYLOAD),
        "sha256": DIGEST,
        "region": "north",
        "split": "train",
        "crs": "EPSG:32633",
    }
    result.update(updates)
    return result


def config():
    return {
        "schema_version": 1,
        "dataset_id": "test_pilot",
        "patch_size": 32,
        "stride": 32,
        "resolution_m": 30,
        "max_download_mb": 1,
        "min_valid_fraction": 1.0,
        "min_land_fraction": 0.1,
        "max_land_fraction": 1.0,
        "min_relief_m": 10.0,
        "land_threshold_m": 1.0,
        "paths": {"raw": "data/raw", "processed": "data/processed", "reports": "reports"},
        "sources": [source()],
    }


class Response(io.BytesIO):
    """Only the response protocol the downloader needs; deliberately not a TIFF."""

    def __init__(self, body=PAYLOAD, declared_length=len(PAYLOAD), status=200):
        super().__init__(body)
        self.status = status
        self.headers = Message()
        if declared_length is not None:
            self.headers["Content-Length"] = str(declared_length)
        self.headers["ETag"] = '"opaque-etag-not-a-sha256"'
        self.headers["Last-Modified"] = "Mon, 30 Nov 2026 10:00:00 GMT"


class DownloadIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_valid_response_is_published_with_provenance_and_no_credentials(self):
        with patch("heightmap_data.download.urlopen", return_value=Response()) as open_mock:
            record = download_one(source(), self.root)
        target = self.root / "demo.tif"
        self.assertEqual(target.read_bytes(), PAYLOAD)
        self.assertEqual(record["sha256"], DIGEST)
        self.assertEqual(record["bytes"], len(PAYLOAD))
        self.assertEqual(record["etag"], '"opaque-etag-not-a-sha256"')
        self.assertEqual(record["region"], "north")
        self.assertEqual(record["split"], "train")
        self.assertIn("retrieved_at_utc", record)
        self.assertEqual(json.loads(target.with_suffix(".tif.download.json").read_text()), record)
        self.assertEqual(list(self.root.glob("*.part")), [])
        request = open_mock.call_args.args[0]
        headers = {key.lower(): value for key, value in request.header_items()}
        self.assertEqual(request.full_url, source()["url"])
        self.assertIn("user-agent", headers)
        self.assertNotIn("authorization", headers)
        self.assertNotIn("cookie", headers)
        self.assertFalse(any(key.startswith("x-amz-") for key in headers))

    def test_cached_file_validates_length_and_sha_without_network(self):
        (self.root / "demo.tif").write_bytes(PAYLOAD)
        with patch("heightmap_data.download.urlopen") as open_mock:
            record = download_one(source(), self.root)
        open_mock.assert_not_called()
        self.assertEqual(record["sha256"], DIGEST)
        self.assertEqual(record["bytes"], len(PAYLOAD))

    def test_corrupt_cached_file_is_neither_overwritten_nor_redownloaded(self):
        target = self.root / "demo.tif"
        for corrupt in (b"short", b"XXXXXXXX"):
            with self.subTest(corrupt=corrupt):
                target.write_bytes(corrupt)
                with patch("heightmap_data.download.urlopen") as open_mock:
                    with self.assertRaises(ValueError):
                        download_one(source(), self.root)
                open_mock.assert_not_called()
                self.assertEqual(target.read_bytes(), corrupt)

    def test_cache_checks_local_provenance_when_manifest_digest_is_unpinned(self):
        target = self.root / "demo.tif"
        target.write_bytes(PAYLOAD)
        target.with_suffix(".tif.download.json").write_text(json.dumps({"sha256": "0" * 64}))
        with patch("heightmap_data.download.urlopen") as open_mock:
            with self.assertRaisesRegex(ValueError, "provenance"):
                download_one(source(sha256=None), self.root)
        open_mock.assert_not_called()
        self.assertEqual(target.read_bytes(), PAYLOAD)

    def test_truncated_overlarge_and_wrong_digest_responses_are_never_committed(self):
        cases = [
            (b"short", len(PAYLOAD)),
            (PAYLOAD + b"extra", len(PAYLOAD)),
            (b"XXXXXXXX", len(PAYLOAD)),
            (PAYLOAD, len(PAYLOAD) + 1),
        ]
        for body, declared_length in cases:
            with self.subTest(body=body, declared_length=declared_length):
                with patch("heightmap_data.download.urlopen", return_value=Response(body, declared_length)):
                    with self.assertRaises(ValueError):
                        download_one(source(), self.root, retries=1)
                self.assertFalse((self.root / "demo.tif").exists())
                self.assertFalse((self.root / "demo.tif.download.json").exists())
                self.assertEqual(list(self.root.iterdir()), [])

    def test_response_without_content_length_still_has_a_strict_byte_cap(self):
        with patch("heightmap_data.download.urlopen", return_value=Response(PAYLOAD + b"extra", None)):
            with self.assertRaisesRegex(ValueError, "expected_bytes"):
                download_one(source(), self.root, retries=1)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_http_partial_content_is_not_mistaken_for_success(self):
        with patch("heightmap_data.download.urlopen", return_value=Response(status=206)):
            with self.assertRaisesRegex(ValueError, "HTTP status"):
                download_one(source(), self.root, retries=1)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_manifest_budget_is_checked_before_any_download(self):
        settings = config()
        settings["max_download_mb"] = len(PAYLOAD) / 1024**2 / 2
        with patch("heightmap_data.download.urlopen") as open_mock:
            with self.assertRaisesRegex(ValueError, "max_download_mb"):
                download_dataset(settings, self.root)
        open_mock.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])


class ConfigurationContractTests(unittest.TestCase):
    def test_minimal_config_is_valid(self):
        validate_config(config())

    def test_same_region_cannot_be_shared_by_train_and_validation(self):
        settings = config()
        settings["sources"].append(source(
            id="other_tile", filename="other.tif", url="https://public.example.org/other.tif", split="val"
        ))
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_config(settings)

    def test_source_cannot_be_duplicated_under_a_different_region(self):
        settings = config()
        settings["sources"].append(source(
            id="other_tile", filename="other.tif", region="south", split="test"
        ))
        with self.assertRaisesRegex(ValueError, "source URL"):
            validate_config(settings)

    def test_credentials_and_non_https_sources_are_rejected(self):
        for url in (
            "https://user:password@example.org/demo.tif",
            "https://user@example.org/demo.tif",
            "http://public.example.org/demo.tif",
            "file:///tmp/demo.tif",
        ):
            with self.subTest(url=url):
                settings = config()
                settings["sources"][0]["url"] = url
                with self.assertRaises(ValueError):
                    validate_config(settings)

    def test_path_traversal_and_windows_drive_filenames_are_rejected(self):
        for filename in ("../outside.tif", "..\\outside.tif", "..", "/tmp/outside.tif", "C:outside.tif"):
            with self.subTest(filename=filename):
                settings = config()
                settings["sources"][0]["filename"] = filename
                with self.assertRaises(ValueError):
                    validate_config(settings)

    def test_invalid_expected_size_and_malformed_sha_are_rejected(self):
        for name, value in (("expected_bytes", 0), ("expected_bytes", -1), ("sha256", "not-a-digest")):
            with self.subTest(name=name, value=value):
                settings = copy.deepcopy(config())
                settings["sources"][0][name] = value
                with self.assertRaises(ValueError):
                    validate_config(settings)


if __name__ == "__main__":
    unittest.main()
