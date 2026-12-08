#!/usr/bin/env python3
"""Isolated dataset preparation and download workflow for the gated-fusion experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests


DATASET_ID = "xhlulu/140k-real-and-fake-faces"
OFFICIAL_URL = "https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/xhlulu/140k-real-and-fake-faces"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / "adaptive_gated_fusion"
DOWNLOADS_ROOT = EXPERIMENT_ROOT / "downloads"
RAW_ROOT = EXPERIMENT_ROOT / "raw"
LOGS_ROOT = EXPERIMENT_ROOT / "logs"
METADATA_PATH = EXPERIMENT_ROOT / "dataset_metadata.json"
MIN_FREE_BYTES = 50 * 1024 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_credentials() -> tuple[str, str] | None:
    username = ""
    key = ""

    username_env = __import__("os").environ.get("KAGGLE_USERNAME")
    key_env = __import__("os").environ.get("KAGGLE_KEY")
    if username_env and key_env:
        username, key = username_env, key_env
    else:
        candidates = (
            Path.home() / ".kaggle" / "kaggle.json",
            Path(__import__("os").environ.get("KAGGLE_CONFIG_DIR", "")) / "kaggle.json"
            if __import__("os").environ.get("KAGGLE_CONFIG_DIR")
            else None,
        )
        for candidate in candidates:
            if candidate and candidate.is_file():
                try:
                    payload = json.loads(candidate.read_text())
                except (json.JSONDecodeError, OSError):
                    continue
                username = str(payload.get("username", "")).strip()
                key = str(payload.get("key", "")).strip()
                if username and key:
                    break

    if not username or not key:
        return None
    return username, key


def auth_status() -> dict:
    credentials = load_credentials()
    return {
        "authenticated": credentials is not None,
        "sources_checked": ["KAGGLE_USERNAME/KAGGLE_KEY", "~/.kaggle/kaggle.json", "KAGGLE_CONFIG_DIR/kaggle.json"],
    }


def available_bytes(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free


def unique_run_directory() -> tuple[Path, str]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{__import__('uuid').uuid4().hex[:8]}"
    return DOWNLOADS_ROOT / run_id, run_id


def safe_metadata_payload(status: str) -> dict:
    return {
        "dataset_id": DATASET_ID,
        "official_url": OFFICIAL_URL,
        "status": status,
        "prepared_at": utc_now(),
        "download_directory": str(DOWNLOADS_ROOT),
        "raw_directory": str(RAW_ROOT),
        "archive": None,
        "archive_size_bytes": None,
        "archive_sha256": None,
        "downloaded_at": None,
        "extracted_at": None,
        "extracted_structure": None,
        "auth_status": auth_status(),
        "minimum_free_bytes": MIN_FREE_BYTES,
        "available_free_bytes": available_bytes(EXPERIMENT_ROOT),
    }


def write_metadata(payload: dict) -> None:
    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(json.dumps(payload, indent=2) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare() -> int:
    for directory in (DOWNLOADS_ROOT, RAW_ROOT, LOGS_ROOT):
        directory.mkdir(parents=True, exist_ok=True)

    free_bytes = available_bytes(EXPERIMENT_ROOT)
    payload = safe_metadata_payload("prepared_not_downloaded")
    write_metadata(payload)

    print(json.dumps({
        "status": "prepared_not_downloaded",
        "dataset_id": DATASET_ID,
        "metadata": str(METADATA_PATH),
        "available_free_bytes": free_bytes,
        "minimum_free_bytes": MIN_FREE_BYTES,
        "authentication": "present" if payload["auth_status"]["authenticated"] else "missing",
        "download_started": False,
    }, indent=2))
    return 0


def reject_unsafe_member(member: str) -> bool:
    path = Path(member)
    return (
        path.is_absolute()
        or ".." in path.parts
        or "\x00" in member
    )


def verify_archive(path: Path) -> list[str]:
    if not path.is_file():
        raise RuntimeError("Archive file is missing")
    if not zipfile.is_zipfile(path):
        raise RuntimeError("Downloaded file is not a ZIP archive")

    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        if not members:
            raise RuntimeError("Downloaded archive contains no files")

        unsafe = [member for member in members if reject_unsafe_member(member)]
        if unsafe:
            raise RuntimeError("Archive contains unsafe paths")

        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"Archive CRC validation failed: {bad_member}")

        for member in members:
            target = path.parent / "extraction-check" / member
            resolved = target.resolve()
            if path.parent.resolve() not in resolved.parents:
                raise RuntimeError("Archive member resolves outside its run directory")

    return members


def structure_summary(root: Path) -> dict:
    directories = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_dir())
    files = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())
    image_extensions = {".jpg", ".jpeg", ".png", "bmp", ".webp"}
    image_count = sum(1 for name in files if Path(name).suffix.lower() in image_extensions)
    split_names = sorted({
        part.casefold()
        for name in directories
        for part in name.split("/")
        if part.casefold() in {"train", "valid", "validation", "test", "real", "fake"}
    })
    return {
        "top_level_entries": sorted(str(path.name) for path in root.iterdir()),
        "directory_count": len(directories),
        "file_count": len(files),
        "image_file_count": image_count,
        "observed_split_or_class_names": split_names,
        "sample_directories": directories[:100],
    }


def download(confirm: bool) -> int:
    if not confirm:
        raise RuntimeError("Use --confirm-download to start the explicit Kaggle download")

    credentials = load_credentials()
    if credentials is None:
        raise RuntimeError("Kaggle authentication is missing; no download was started")

    free_bytes = available_bytes(EXPERIMENT_ROOT)
    if free_bytes < MIN_FREE_BYTES:
        raise RuntimeError("Insufficient free disk space; no download was started")

    run_directory, run_id = unique_run_directory()
    run_directory.mkdir(parents=True, exist_ok=False)
    archive_path = run_directory / "140k-real-and-fake-faces.zip"

    username, key = credentials
    response = requests.get(
        DOWNLOAD_URL,
        auth=(username, key),
        stream=True,
        timeout=(30, 300),
        allow_redirects=True,
    )
    response.raise_for_status()

    content_type = response.headers.get("content-type", "")
    if "text/html" in content_type.lower():
        raise RuntimeError("Unexpected HTML response instead of an archive")

    with archive_path.open("xb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)

    members = verify_archive(archive_path)
    archive_sha256 = sha256_file(archive_path)

    payload = safe_metadata_payload("downloaded_not_extracted")
    payload.update({
        "run_id": run_id,
        "downloaded_at": utc_now(),
        "archive": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_sha256,
        "archive_member_count": len(members),
    })
    payload["auth_status"] = {"authenticated": True, "sources_checked": auth_status()["sources_checked"]}
    write_metadata(payload)

    print(json.dumps({
        "status": "downloaded_not_extracted",
        "run_id": run_id,
        "archive": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_sha256,
        "archive_member_count": len(members),
        "extracted": False,
    }, indent=2))
    return 0


def extract(run_directory: str | None) -> int:
    candidates = []
    if run_directory:
        candidates = [DOWNLOADS_ROOT / run_directory]
    else:
        candidates = sorted((path for path in DOWNLOADS_ROOT.iterdir() if path.is_dir()), reverse=True)

    if not candidates:
        raise RuntimeError("No download run directory is available")

    run_directory_path = candidates[0]
    archive_path = run_directory_path / "140k-real-and-fake-faces.zip"
    members = verify_archive(archive_path)

    run_raw_root = RAW_ROOT / run_directory_path.name
    if run_raw_root.exists():
        raise RuntimeError("The target raw run directory already exists")
    run_raw_root.mkdir(parents=True, exist_ok=False)

    for member in members:
        if reject_unsafe_member(member):
            raise RuntimeError("Unsafe archive member encountered")

    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(run_raw_root)

    summary = structure_summary(run_raw_root)
    payload = safe_metadata_payload("downloaded_and_extracted")
    payload.update({
        "run_id": run_directory_path.name,
        "downloaded_at": utc_now(),
        "extracted_at": utc_now(),
        "archive": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": sha256_file(archive_path),
        "extracted_directory": str(run_raw_root),
        "extracted_structure": summary,
    })
    write_metadata(payload)

    print(json.dumps({
        "status": "downloaded_and_extracted",
        "run_id": run_directory_path.name,
        "extracted_directory": str(run_raw_root),
        "extracted_structure": summary,
    }, indent=2))
    return 0


def verify(run_directory: str | None) -> int:
    candidates = [DOWNLOADS_ROOT / run_directory] if run_directory else sorted(
        (path for path in DOWNLOADS_ROOT.iterdir() if path.is_dir()), reverse=True
    )
    if not candidates:
        raise RuntimeError("No download run directory is available")

    run_directory_path = candidates[0]
    archive_path = run_directory_path / "140k-real-and-fake-faces.zip"
    members = verify_archive(archive_path)
    print(json.dumps({
        "status": "archive_verified",
        "archive": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": sha256_file(archive_path),
        "archive_member_count": len(members),
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and safely manage the isolated 140K dataset download")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("prepare", help="Create directories and metadata without starting a download")

    download_parser = subparsers.add_parser("download", help="Explicitly start the Kaggle archive download")
    download_parser.add_argument("--confirm-download", action="store_true")

    verify_parser = subparsers.add_parser("verify", help="Verify the newest or named archive")
    verify_parser.add_argument("--run-directory")

    extract_parser = subparsers.add_parser("extract", help="Safely extract the newest or named verified archive")
    extract_parser.add_argument("--run-directory")

    subparsers.add_parser("auth-status", help="Report whether authentication is configured without revealing secrets")
    subparsers.add_parser("structure", help="Summarize extracted structure in the newest raw run")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            return prepare()
        if args.command == "download":
            return download(args.confirm_download)
        if args.command == "verify":
            return verify(args.run_directory)
        if args.command == "extract":
            return extract(args.run_directory)
        if args.command == "auth-status":
            return print(json.dumps(auth_status(), indent=2)) or 0
        if args.command == "structure":
            raw_runs = sorted((path for path in RAW_ROOT.iterdir() if path.is_dir()), reverse=True)
            if not raw_runs:
                print(json.dumps({"status": "no_extracted_runs"}, indent=2))
                return 0
            print(json.dumps(structure_summary(raw_runs[0]), indent=2))
            return 0
        parser.print_help()
        return 2
    except (RuntimeError, requests.HTTPError, OSError, zipfile.BadZipFile) as error:
        print(json.dumps({"status": "error", "message": str(error)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
