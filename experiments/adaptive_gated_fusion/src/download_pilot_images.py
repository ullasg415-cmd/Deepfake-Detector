#!/usr/bin/env python3
"""Download and verify only the 2,000 pilot-manifest files for the gated-fusion experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from kaggle.api.kaggle_api_extended import KaggleApi


DATASET_ID = "xhlulu/140k-real-and-fake-faces"
PAGE_SIZE_DOWNLOAD = 1
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / "adaptive_gated_fusion"
MANIFEST_PATH = EXPERIMENT_ROOT / "manifests" / "pilot_manifest.json"
PROGRESS_PATH = EXPERIMENT_ROOT / "manifests" / "pilot_download_progress.json"
RAW_ROOT = EXPERIMENT_ROOT / "raw"
STAGING_ROOT = RAW_ROOT / ".staging"

CATEGORY_TARGETS = {
    "train/real": 600,
    "train/fake": 600,
    "valid/real": 200,
    "valid/fake": 200,
    "test/real": 200,
    "test/fake": 200,
}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_RETRIES = 5
BASE_BACKOFF_SECONDS = 2.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_sha256() -> str:
    return sha256_file(MANIFEST_PATH)


def normalize_filename(filename: str) -> str:
    return filename.replace("\\", "/")


def safe_manifest_record(record: object, index: int) -> dict:
    if not isinstance(record, dict):
        raise RuntimeError(f"Manifest entry {index} is not an object")

    filename = record.get("filename")
    split = record.get("split")
    class_name = record.get("class")
    label = record.get("label")
    category = record.get("category")

    if not isinstance(filename, str) or not filename.strip():
        raise RuntimeError(f"Manifest entry {index} has an empty filename")

    raw_filename = filename
    if "\x00" in raw_filename:
        raise RuntimeError(f"Manifest entry {index} contains a null byte")
    if raw_filename.startswith("/"):
        raise RuntimeError(f"Manifest entry {index} contains a Unix absolute path")
    if raw_filename.startswith("\\"):
        raise RuntimeError(f"Manifest entry {index} contains a Windows UNC or root-relative path")
    if len(raw_filename) >= 2 and raw_filename[1] == ":":
        raise RuntimeError(f"Manifest entry {index} contains a Windows drive path")
    if "\\" in raw_filename:
        if any(part == ".." for part in raw_filename.replace("\\", "/").split("/")):
            raise RuntimeError(f"Manifest entry {index} contains unsafe backslash traversal")

    normalized = normalize_filename(raw_filename)
    pure_parts = Path(normalized).parts
    if ".." in pure_parts:
        raise RuntimeError(f"Manifest entry {index} contains unsafe path traversal")

    if split not in {"train", "valid", "test"}:
        raise RuntimeError(f"Manifest entry {index} has invalid split: {split}")
    if class_name not in {"real", "fake"}:
        raise RuntimeError(f"Manifest entry {index} has invalid class: {class_name}")
    if category != f"{split}/{class_name}":
        raise RuntimeError(f"Manifest entry {index} category does not match split/class")
    if label != (1 if class_name == "fake" else 0):
        raise RuntimeError(f"Manifest entry {index} label does not match class")

    suffix = Path(normalized).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise RuntimeError(f"Manifest entry {index} has unsupported extension: {suffix or 'none'}")

    parts = [part.casefold() for part in pure_parts]
    if split not in parts or class_name not in parts:
        raise RuntimeError(f"Manifest entry {index} path does not contain split/class")

    return {
        "filename": normalized,
        "split": split,
        "class": class_name,
        "label": label,
        "category": category,
    }


def load_manifest() -> list[dict]:
    if not MANIFEST_PATH.is_file():
        raise RuntimeError(f"Pilot manifest is missing: {MANIFEST_PATH}")

    try:
        payload = json.loads(MANIFEST_PATH.read_text())
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Pilot manifest is not valid JSON: {error}")

    if payload.get("dataset_id") != DATASET_ID:
        raise RuntimeError("Pilot manifest belongs to a different dataset")
    if payload.get("seed") != SEED:
        raise RuntimeError("Pilot manifest does not use the expected seed 42")

    raw_records = payload.get("files")
    if not isinstance(raw_records, list):
        raise RuntimeError("Pilot manifest has no files list")

    records = [safe_manifest_record(record, index) for index, record in enumerate(raw_records)]
    if len(records) != 2000:
        raise RuntimeError(f"Expected exactly 2000 manifest entries, found {len(records)}")

    filenames = [record["filename"] for record in records]
    if len(filenames) != len(set(filenames)):
        raise RuntimeError("Pilot manifest contains duplicate filenames")

    category_counts = {category: 0 for category in CATEGORY_TARGETS}
    canonical_destinations: set[tuple[str, str, str]] = set()
    for record in records:
        category_counts[record["category"]] += 1
        destination_key = (record["split"], record["class"], Path(record["filename"]).name)
        if destination_key in canonical_destinations:
            raise RuntimeError(f"Two manifest entries map to duplicate canonical destination: {destination_key}")
        canonical_destinations.add(destination_key)

    if category_counts != CATEGORY_TARGETS:
        raise RuntimeError(f"Pilot manifest category counts differ: {category_counts}")

    return records


def authenticate_oauth_only() -> KaggleApi:
    """Authenticate using OAuth/access-token sources only; never legacy kaggle.json or anonymity."""
    api = KaggleApi()

    authenticated = False

    access_token_method = getattr(api, "_authenticate_with_access_token", None)
    if callable(access_token_method):
        try:
            authenticated = bool(access_token_method())
        except Exception:
            authenticated = False

    if not authenticated:
        oauth_method = getattr(api, "_authenticate_with_oauth_creds", None)
        if callable(oauth_method):
            try:
                authenticated = bool(oauth_method())
            except Exception:
                authenticated = False

    if not authenticated:
        raise RuntimeError(
            "Kaggle OAuth authentication is unavailable. Configure the existing Kaggle CLI OAuth/access-token credential and retry."
        )

    api._authenticated = True
    return api


def get_http_status(error: BaseException) -> int | None:
    for candidate in (
        getattr(error, "status_code", None),
        getattr(error, "status", None),
    ):
        normalized = normalize_http_status(candidate)
        if normalized is not None:
            return normalized

    for response_name in ("response", "_response"):
        response = getattr(error, response_name, None)
        if response is None:
            continue
        for candidate in (
            getattr(response, "status_code", None),
            getattr(response, "status", None),
        ):
            normalized = normalize_http_status(candidate)
            if normalized is not None:
                return normalized

    return None


def normalize_http_status(candidate: object) -> int | None:
    if isinstance(candidate, int):
        return candidate

    nested_value = getattr(candidate, "value", None)
    if isinstance(nested_value, int):
        return nested_value

    if isinstance(candidate, str):
        try:
            return int(candidate)
        except ValueError:
            return None

    return None


def get_error_headers(error: BaseException) -> dict:
    candidates = (
        getattr(error, "headers", None),
        getattr(error, "response", None),
        getattr(error, "_response", None),
    )

    for candidate in candidates:
        if candidate is None:
            continue
        headers = getattr(candidate, "headers", None)
        if headers is not None:
            return headers
        if hasattr(candidate, "get"):
            return candidate

    return {}


def retry_delay_seconds(error: BaseException, attempt: int) -> float:
    headers = get_error_headers(error)
    retry_after = headers.get("Retry-After") or headers.get("retry-after")

    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            try:
                from email.utils import parsedate_to_datetime

                retry_date = parsedate_to_datetime(str(retry_after))
                if retry_date.tzinfo is None:
                    from datetime import timezone

                    retry_date = retry_date.replace(tzinfo=timezone.utc)
                return max(0.0, (retry_date - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass

    return min(60.0, BASE_BACKOFF_SECONDS * (2 ** attempt))


def is_retryable_error(error: BaseException) -> bool:
    status = get_http_status(error)
    if status == 429:
        return True
    if status is not None and 500 <= status < 600:
        return True

    retryable_names = {
        "ConnectionError",
        "Timeout",
        "ReadTimeout",
        "ConnectTimeout",
        "ChunkedEncodingError",
        "ProtocolError",
        "TemporaryFailure",
        "HTTPError",
    }
    return error.__class__.__name__ in retryable_names


def get_sanitized_error(error: BaseException) -> str:
    status = get_http_status(error)
    if status is not None:
        return f"HTTP {status} {error.__class__.__name__}"
    return error.__class__.__name__


def load_progress() -> dict:
    manifest_hash = manifest_sha256()
    if not PROGRESS_PATH.exists():
        return {
            "dataset_id": DATASET_ID,
            "manifest_path": str(MANIFEST_PATH),
            "manifest_sha256": manifest_hash,
            "seed": SEED,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "completed_count": 0,
            "records": {},
        }

    try:
        progress = json.loads(PROGRESS_PATH.read_text())
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Download progress file is invalid JSON: {error}")

    if progress.get("manifest_sha256") != manifest_hash:
        raise RuntimeError("Download progress belongs to a different pilot manifest")

    if progress.get("dataset_id") != DATASET_ID:
        raise RuntimeError("Download progress belongs to a different dataset")

    if not isinstance(progress.get("records"), dict):
        raise RuntimeError("Download progress has an invalid records object")

    return progress


def save_progress(progress: dict) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    progress["updated_at"] = utc_now()
    completed_count = sum(
        1 for record in progress["records"].values()
        if record.get("status") == "completed"
    )
    progress["completed_count"] = completed_count

    temporary_path = PROGRESS_PATH.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(progress, indent=2) + "\n")
    temporary_path.replace(PROGRESS_PATH)


def canonical_destination(record: dict) -> Path:
    basename = Path(record["filename"]).name
    return RAW_ROOT / record["split"] / record["class"] / basename


def validate_image(path: Path) -> tuple[bool, str | None]:
    if not path.is_file():
        return False, "missing file"
    if path.stat().st_size <= 0:
        return False, "empty file"
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False, "unsupported extension"

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            if width <= 0 or height <= 0:
                return False, "invalid image dimensions"
            image_format = str(image.format or "")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        return False, f"Pillow validation failed: {error.__class__.__name__}"

    allowed_formats = {"JPEG", "PNG", "BMP", "WEBP"}
    if image_format not in allowed_formats:
        return False, f"unsupported image format: {image_format or 'unknown'}"

    return True, None


def rglob_image_candidates(staging_dir: Path) -> list[Path]:
    candidates: list[Path] = []
    if not staging_dir.exists():
        return candidates

    for path in staging_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.name.endswith(".kaggle-partial"):
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            candidates.append(path)

    return candidates


def materialize_staged_image(staging_dir: Path, record: dict) -> Path:
    expected_relative = normalize_filename(record["filename"])
    expected_basename = Path(expected_relative).name
    candidates = rglob_image_candidates(staging_dir)

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one staged image file, found {len(candidates)} in {staging_dir}"
        )

    candidate = candidates[0]
    if candidate.suffix.lower() == ".zip":
        raise RuntimeError("Unexpected ZIP archive; individual image download requires unzip=False")

    candidate_relative = candidate.relative_to(staging_dir).as_posix()
    if candidate.name != expected_basename:
        raise RuntimeError(
            f"Staged basename mismatch: expected {expected_basename}, found {candidate.name}"
        )

    if candidate_relative != expected_relative:
        raise RuntimeError(
            f"Staged relative-path mismatch: expected {expected_relative}, found {candidate_relative}"
        )

    return candidate


def atomic_place_verified_image(source: Path, destination: Path) -> str:
    valid, reason = validate_image(source)
    if not valid:
        raise RuntimeError(f"Downloaded image failed validation: {reason}")

    destination.parent.mkdir(parents=True, exist_ok=True)

    existing_valid = False
    if destination.exists():
        existing_valid, _ = validate_image(destination)

    if existing_valid:
        return sha256_file(destination)

    temporary_path = destination.with_name(f".{destination.stem}.tmp{destination.suffix}")
    if temporary_path.exists():
        temporary_path.unlink()

    shutil.copyfile(source, temporary_path)
    temporary_hash = sha256_file(temporary_path)
    final_valid, final_reason = validate_image(temporary_path)
    if not final_valid:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"Temporary image failed validation: {final_reason}")

    os.replace(temporary_path, destination)
    return temporary_hash


def get_http_status_and_headers(error: BaseException) -> tuple[int | None, dict]:
    return get_http_status(error), get_error_headers(error)


def retry_download(api: KaggleApi, record: dict, staging_dir: Path) -> tuple[bool, str | None]:
    for attempt in range(MAX_RETRIES):
        try:
            downloaded = api.dataset_download_file(
                DATASET_ID,
                file_name=record["filename"],
                path=str(staging_dir),
                force=False,
                quiet=True,
                licenses=[],
                unzip=False,
            )
            candidates = rglob_image_candidates(staging_dir)
            expected_relative = normalize_filename(record["filename"])
            expected_basename = Path(expected_relative).name
            if len(candidates) != 1:
                return False, f"download returned but staged image count was {len(candidates)}"
            candidate = candidates[0]
            if candidate.suffix.lower() == ".zip":
                return False, "unexpected ZIP archive returned by individual image download"
            if candidate.name != expected_basename:
                return False, (
                    f"staged basename mismatch: expected {expected_basename}, "
                    f"found {candidate.name}"
                )

            candidate_relative = candidate.relative_to(staging_dir).as_posix()
            if candidate_relative != expected_relative:
                return False, (
                    f"staged relative-path mismatch: expected {expected_relative}, "
                    f"found {candidate_relative}"
                )
            staged_valid, staged_reason = validate_image(candidates[0])
            if not staged_valid:
                return False, f"staged image failed validation: {staged_reason}"
            if not downloaded:
                return False, "download returned False without a completed SDK download"
            return True, None
        except Exception as error:
            status, headers = get_http_status_and_headers(error)
            retryable = is_retryable_error(error)

            if not retryable:
                return False, get_sanitized_error(error)

            if attempt == MAX_RETRIES - 1:
                return False, f"retry limit reached ({get_sanitized_error(error)})"

            retry_after = None
            if headers:
                retry_after = headers.get("Retry-After") or headers.get("retry-after")
            if retry_after is not None:
                try:
                    delay = max(0.0, float(retry_after))
                except (TypeError, ValueError):
                    delay = retry_delay_seconds(error, attempt)
            else:
                delay = retry_delay_seconds(error, attempt)

            print(
                f"Retrying {record['split']}/{record['class']}/{Path(record['filename']).name} "
                f"after {delay:.1f}s (HTTP {status if status is not None else 'network'})",
                file=sys.stderr,
            )
            time.sleep(delay)

    return False, "retry limit reached"


def load_or_create_progress(records: list[dict]) -> dict:
    progress = load_progress()
    for record in records:
        key = record["filename"]
        existing = progress["records"].get(key)
        if existing is None:
            progress["records"][key] = {
                "filename": record["filename"],
                "split": record["split"],
                "class": record["class"],
                "category": record["category"],
                "label": record["label"],
                "canonical_destination": str(canonical_destination(record)),
                "status": "pending",
                "attempts": 0,
                "size": None,
                "sha256": None,
                "last_error": None,
                "completed_at": None,
            }

    save_progress(progress)
    return progress


def update_progress_record(progress: dict, record: dict, updates: dict) -> None:
    key = record["filename"]
    progress["records"][key].update(updates)
    save_progress(progress)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safely download pilot-manifest images for adaptive gated fusion"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the selected manifest records without authentication or download",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N manifest records",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        metavar="N",
        help="1-based manifest record to start from",
    )
    parser.add_argument(
        "--confirm-download",
        action="store_true",
        help="Explicitly confirm that a real individual-image download may begin",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.limit is not None:
        if args.limit < 1:
            raise RuntimeError("--limit must be a positive integer")

    records = load_manifest()

    if args.start_index < 1:
        raise RuntimeError("--start-index must be at least 1")

    start_offset = args.start_index - 1

    if start_offset >= len(records):
        raise RuntimeError("--start-index exceeds manifest size")

    end_offset = (
        len(records)
        if args.limit is None
        else min(len(records), start_offset + args.limit)
    )

    selected_records = records[start_offset:end_offset]

    if args.dry_run:
        for index, record in enumerate(selected_records, start=1):
            print(
                f"[dry-run {index}/{len(selected_records)}] "
                f"{record['split']}/{record['class']} {record['filename']}"
            )
        print(f"dry_run_selected={len(selected_records)}")
        return 0

    if not args.confirm_download:
        raise RuntimeError(
            "No download started: pass --confirm-download explicitly"
        )

    api = authenticate_oauth_only()

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    STAGING_ROOT.mkdir(parents=True, exist_ok=True)

    progress = load_or_create_progress(selected_records)

    for index, record in enumerate(selected_records, start=1):
        destination = canonical_destination(record)

        existing_valid, existing_reason = validate_image(destination)
        if existing_valid:
            progress_record = progress["records"][record["filename"]]
            recorded_destination = progress_record.get("canonical_destination")
            recorded_sha256 = progress_record.get("sha256")
            recorded_status = progress_record.get("status")

            if (
                recorded_status != "completed"
                or recorded_destination != str(destination)
                or not isinstance(recorded_sha256, str)
                or not recorded_sha256
            ):
                update_progress_record(progress, record, {
                    "status": "manual_review",
                    "last_error": "Existing valid image has no trustworthy matching progress identity",
                })
                print(
                    f"[{index}/{len(selected_records)}] manual review required: existing valid image {destination.relative_to(RAW_ROOT)} "
                    "has no matching completed progress identity",
                    file=sys.stderr,
                )
                continue

            current_sha256 = sha256_file(destination)
            if current_sha256 != recorded_sha256:
                update_progress_record(progress, record, {
                    "status": "manual_review",
                    "size": destination.stat().st_size,
                    "last_error": "Existing valid image SHA-256 differs from progress",
                })
                print(
                    f"[{index}/{len(selected_records)}] manual review required: SHA-256 mismatch at {destination.relative_to(RAW_ROOT)}",
                    file=sys.stderr,
                )
                continue

            print(f"[{index}/{len(selected_records)}] existing verified: {destination.relative_to(RAW_ROOT)}")
            continue

        progress_record = progress["records"][record["filename"]]
        progress_record["attempts"] = int(progress_record.get("attempts", 0)) + 1
        save_progress(progress)

        staging_dir = (
            STAGING_ROOT
            / f"{start_offset + index:04d}"
            / record["split"]
            / record["class"]
        )
        staging_dir.mkdir(parents=True, exist_ok=True)

        success, error = retry_download(api, record, staging_dir)
        if not success:
            update_progress_record(progress, record, {
                "status": "failed",
                "last_error": error,
            })
            shutil.rmtree(staging_dir, ignore_errors=True)
            print(
                f"[{index}/{len(selected_records)}] failed: {record['filename']} ({error})",
                file=sys.stderr,
            )
            continue

        try:
            staged_image = materialize_staged_image(staging_dir, record)
            final_hash = atomic_place_verified_image(staged_image, destination)
        except (RuntimeError, OSError, UnidentifiedImageError) as error:
            update_progress_record(progress, record, {
                "status": "failed",
                "last_error": str(error),
            })
            shutil.rmtree(staging_dir, ignore_errors=True)
            print(
                f"[{index}/{len(selected_records)}] verification failed: {record['filename']}",
                file=sys.stderr,
            )
            continue

        update_progress_record(progress, record, {
            "status": "completed",
            "size": destination.stat().st_size,
            "sha256": final_hash,
            "last_error": None,
            "completed_at": utc_now(),
        })

        print(f"[{index}/{len(selected_records)}] downloaded: {destination.relative_to(RAW_ROOT)}")

        shutil.rmtree(staging_dir, ignore_errors=True)

    final_count = 0
    verification_errors: list[str] = []

    for record in selected_records:
        progress_record = progress["records"].get(record["filename"])
        destination = canonical_destination(record)

        if progress_record is None:
            verification_errors.append(f"missing progress record: {record['filename']}")
            continue

        if progress_record.get("status") != "completed":
            verification_errors.append(
                f"progress not completed ({progress_record.get('status')}): {record['filename']}"
            )
            continue

        expected_destination = progress_record.get("canonical_destination")
        if expected_destination != str(destination):
            verification_errors.append(
                f"canonical destination mismatch: {record['filename']}"
            )
            continue

        valid, reason = validate_image(destination)
        if not valid:
            verification_errors.append(
                f"Pillow validation failed: {record['filename']} ({reason})"
            )
            continue

        recorded_sha256 = progress_record.get("sha256")
        if not isinstance(recorded_sha256, str) or not recorded_sha256:
            verification_errors.append(
                f"missing progress SHA-256: {record['filename']}"
            )
            continue

        current_sha256 = sha256_file(destination)
        if current_sha256 != recorded_sha256:
            verification_errors.append(
                f"SHA-256 mismatch: {record['filename']}"
            )
            continue

        final_count += 1

    if verification_errors:
        for error in verification_errors:
            print(f"verification error: {error}", file=sys.stderr)
        raise RuntimeError(
            f"Selected-record verification failed: expected {len(selected_records)}, verified {final_count}"
        )

    print(f"verified_count={final_count}")
    print("status=complete")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error.__class__.__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
