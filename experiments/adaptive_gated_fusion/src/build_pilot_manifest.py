#!/usr/bin/env python3
"""Build an isolated 2,000-file pilot manifest from Kaggle dataset file listings."""

from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi


DATASET_ID = "xhlulu/140k-real-and-fake-faces"
PAGE_SIZE = 200
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / "adaptive_gated_fusion"
MANIFEST_PATH = EXPERIMENT_ROOT / "manifests" / "pilot_manifest.json"
PAGINATION_CHECKPOINT_PATH = EXPERIMENT_ROOT / "manifests" / "pilot_pagination_checkpoint.json"
PAGE_DELAY_SECONDS = 2.0
MAX_RETRIES = 8
BASE_BACKOFF_SECONDS = 2.0

CATEGORY_TARGETS = {
    "train/real": 600,
    "train/fake": 600,
    "valid/real": 200,
    "valid/fake": 200,
    "test/real": 200,
    "test/fake": 200,
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def authenticate() -> KaggleApi:
    api = KaggleApi()
    api.authenticate()
    if not getattr(api, "_authenticated", False):
        raise RuntimeError("Kaggle OAuth/API authentication is not active")
    return api


def normalize_slashes(filename: str) -> str:
    return filename.replace("\\", "/").strip("/")


def categorize(filename: str) -> str | None:
    normalized = normalize_slashes(filename)
    parts = normalized.lower().split("/")

    if len(parts) < 3:
        return None

    split_index = None
    split_name = None
    for index, part in enumerate(parts):
        if part in {"train", "valid", "validation", "test"}:
            split_index = index
            split_name = "valid" if part in {"valid", "validation"} else part
            break

    if split_index is None:
        return None

    remaining = parts[split_index + 1 :]
    if not remaining:
        return None

    class_name = remaining[0].casefold()
    if class_name not in {"real", "fake"}:
        for part in remaining:
            if "real" in part:
                class_name = "real"
                break
            if "fake" in part:
                class_name = "fake"
                break

    if class_name not in {"real", "fake"}:
        return None

    if split_name not in {"train", "valid", "test"}:
        return None

    suffix = Path(normalized).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        return None

    return f"{split_name}/{class_name}"


def load_pagination_checkpoint() -> dict:
    if not PAGINATION_CHECKPOINT_PATH.exists():
        return {
            "dataset_id": DATASET_ID,
            "page_size": PAGE_SIZE,
            "page_number": 0,
            "next_page_token": None,
            "seen_page_tokens": [],
            "filenames": [],
            "updated_at": None,
        }

    try:
        checkpoint = json.loads(PAGINATION_CHECKPOINT_PATH.read_text())
    except (json.JSONDecodeError, OSError) as error:
        raise RuntimeError(f"Cannot read pagination checkpoint: {error}")

    if checkpoint.get("dataset_id") != DATASET_ID:
        raise RuntimeError("Pagination checkpoint belongs to a different dataset")
    if checkpoint.get("page_size") != PAGE_SIZE:
        raise RuntimeError("Pagination checkpoint uses a different page size")

    filenames = checkpoint.get("filenames", [])
    if not isinstance(filenames, list) or not all(isinstance(name, str) for name in filenames):
        raise RuntimeError("Pagination checkpoint has an invalid filenames list")

    return checkpoint


def save_pagination_checkpoint(checkpoint: dict) -> None:
    PAGINATION_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary_path = PAGINATION_CHECKPOINT_PATH.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(checkpoint, indent=2) + "\n")
    temporary_path.replace(PAGINATION_CHECKPOINT_PATH)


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


def get_error_status(error: BaseException) -> int | None:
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


def retry_delay_seconds(error: BaseException, attempt: int) -> float:
    retry_after = getattr(error, "retry_after", None)
    if retry_after is None:
        headers = get_error_headers(error)
        retry_after = headers.get("Retry-After") or headers.get("retry-after")

    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            try:
                retry_date = parsedate_to_datetime(str(retry_after))
                if retry_date.tzinfo is None:
                    retry_date = retry_date.replace(tzinfo=timezone.utc)
                return max(0.0, (retry_date - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass

    return BASE_BACKOFF_SECONDS * (2 ** attempt)


def is_retryable_error(error: BaseException) -> bool:
    status_code = get_error_status(error)
    if status_code == 429:
        return True

    retryable_names = (
        "ConnectionError",
        "Timeout",
        "ReadTimeout",
        "ConnectTimeout",
        "TemporaryFailure",
        "HTTPError",
    )
    if error.__class__.__name__ in retryable_names:
        return True

    return status_code is not None and 500 <= status_code < 600


def temporary_response_error(response: object) -> bool:
    error_message = str(getattr(response, "error_message", "") or "").lower()
    retry_markers = (
        "429",
        "too many requests",
        "temporarily unavailable",
        "temporary failure",
        "try again",
        "rate limit",
        "service unavailable",
    )
    return any(marker in error_message for marker in retry_markers)


def request_dataset_page(api: KaggleApi, page_token: str | None) -> object:
    for attempt in range(MAX_RETRIES):
        try:
            response = api.dataset_list_files(
                DATASET_ID,
                page_token=page_token,
                page_size=PAGE_SIZE,
            )
        except Exception as error:
            if not is_retryable_error(error):
                raise
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(
                    f"Kaggle pagination failed after {MAX_RETRIES} retries: {error.__class__.__name__}: {error}"
                )
            delay = retry_delay_seconds(error, attempt)
            print(f"Temporary Kaggle request error; retrying in {delay:.1f}s")
            time.sleep(delay)
            continue

        if response is None:
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError("Kaggle returned no response from dataset_list_files")
            delay = retry_delay_seconds(RuntimeError("no response"), attempt)
            print(f"Temporary empty Kaggle response; retrying in {delay:.1f}s")
            time.sleep(delay)
            continue

        error_message = str(getattr(response, "error_message", "") or "")
        if error_message and temporary_response_error(response):
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(f"Kaggle dataset file listing failed: {error_message}")
            delay = retry_delay_seconds(RuntimeError(error_message), attempt)
            print(f"Temporary Kaggle response error; retrying in {delay:.1f}s")
            time.sleep(delay)
            continue

        if error_message:
            raise RuntimeError(f"Kaggle dataset file listing failed: {error_message}")

        return response

    raise RuntimeError("Kaggle pagination retry limit reached")


def print_category_progress(filenames: list[str]) -> None:
    categories = {category: 0 for category in CATEGORY_TARGETS}
    for filename in filenames:
        category = categorize(filename)
        if category in categories:
            categories[category] += 1

    for category in (
        "train/real",
        "train/fake",
        "valid/real",
        "valid/fake",
        "test/real",
        "test/fake",
    ):
        print(f"progress {category}: {categories[category]}/{CATEGORY_TARGETS[category]}")


def paginate_dataset_files(api: KaggleApi) -> list[str]:
    checkpoint = load_pagination_checkpoint()
    filenames = list(dict.fromkeys(checkpoint["filenames"]))
    page_token = checkpoint.get("next_page_token")
    page_number = int(checkpoint.get("page_number", 0))
    seen_tokens = set(checkpoint.get("seen_page_tokens", []))

    if page_token:
        if page_token in seen_tokens:
            raise RuntimeError("Checkpoint next_page_token was already marked as requested")

    print(f"page: {page_number + 1}")
    print_category_progress(filenames)

    while True:
        response = request_dataset_page(api, page_token)

        dataset_files = getattr(response, "dataset_files", []) or []
        page_filenames: list[str] = []
        for dataset_file in dataset_files:
            name = getattr(dataset_file, "name", None)
            if isinstance(name, str) and name:
                normalized_name = normalize_slashes(name)
                if normalized_name not in filenames:
                    filenames.append(normalized_name)
                    page_filenames.append(normalized_name)

        next_token = getattr(response, "next_page_token", "") or ""
        page_number += 1

        if page_token:
            seen_tokens.add(str(page_token))

        checkpoint = {
            "dataset_id": DATASET_ID,
            "page_size": PAGE_SIZE,
            "page_number": page_number,
            "next_page_token": next_token or None,
            "seen_page_tokens": sorted(seen_tokens),
            "filenames": filenames,
            "last_page_file_count": len(page_filenames),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        save_pagination_checkpoint(checkpoint)

        print(f"page: {page_number} (received {len(dataset_files)} files)")
        print_category_progress(filenames)

        if not next_token:
            break
        if next_token in seen_tokens:
            raise RuntimeError("Kaggle pagination returned a repeated page token")

        seen_tokens.add(next_token)
        page_token = next_token

        time.sleep(PAGE_DELAY_SECONDS)

    if len(filenames) == 0:
        raise RuntimeError("No dataset files were returned")

    return list(dict.fromkeys(filenames))


def build_category_lists(filenames: list[str]) -> dict[str, list[str]]:
    categories = {category: [] for category in CATEGORY_TARGETS}

    for filename in filenames:
        category = categorize(filename)
        if category in categories:
            categories[category].append(normalize_slashes(filename))

    insufficient = {
        category: (len(categories[category]), required)
        for category, required in CATEGORY_TARGETS.items()
        if len(categories[category]) < required
    }
    if insufficient:
        details = ", ".join(
            f"{category}: found={found}, required={required}"
            for category, (found, required) in insufficient.items()
        )
        raise RuntimeError(f"Insufficient files for pilot manifest. {details}")

    return categories


def select_pilot_files(categories: dict[str, list[str]]) -> list[dict]:
    rng = random.Random(SEED)
    records: list[dict] = []

    for category in (
        "train/real",
        "train/fake",
        "valid/real",
        "valid/fake",
        "test/real",
        "test/fake",
    ):
        target = CATEGORY_TARGETS[category]
        selected = rng.sample(categories[category], target)
        split, class_name = category.split("/")
        label = 1 if class_name == "fake" else 0

        for filename in selected:
            records.append({
                "filename": filename,
                "split": split,
                "class": class_name,
                "label": label,
                "category": category,
            })

    return records


def main() -> int:
    if MANIFEST_PATH.exists():
        raise RuntimeError(f"Pilot manifest already exists; refusing to overwrite: {MANIFEST_PATH}")

    api = authenticate()
    filenames = paginate_dataset_files(api)
    categories = build_category_lists(filenames)
    records = select_pilot_files(categories)

    payload = {
        "dataset_id": DATASET_ID,
        "page_size": PAGE_SIZE,
        "seed": SEED,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_selected": len(records),
        "category_targets": CATEGORY_TARGETS,
        "category_counts": {
            category: sum(1 for record in records if record["category"] == category)
            for category in CATEGORY_TARGETS
        },
        "files": records,
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2) + "\n")

    for category in (
        "train/real",
        "train/fake",
        "valid/real",
        "valid/fake",
        "test/real",
        "test/fake",
    ):
        print(f"{category}: {payload['category_counts'][category]}")
    print(f"total selected: {len(records)}")
    print(f"manifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
