from __future__ import annotations

import os
from pathlib import Path
import tomllib


###############################################################################
def _application_version() -> str:
    """Read the canonical source version or the packaged shell contract."""
    packaged = os.getenv("XREPORT_DESKTOP", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if packaged:
        version = os.getenv("XREPORT_RELEASE_VERSION", "").strip()
        if not version:
            raise RuntimeError(
                "Packaged XREPORT Inference requires XREPORT_RELEASE_VERSION before startup"
            )
        return version

    pyproject_path = Path(__file__).resolve().parents[2] / "server" / "pyproject.toml"
    try:
        with pyproject_path.open("rb") as pyproject_file:
            version = tomllib.load(pyproject_file)["project"]["version"]
    except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError) as exc:
        raise RuntimeError(
            f"Could not read the canonical XREPORT version from {pyproject_path}"
        ) from exc
    if not isinstance(version, str) or not version.strip():
        raise RuntimeError(f"Canonical XREPORT version is invalid: {pyproject_path}")
    return version.strip()


# [BACKEND ROUTES]
###############################################################################
FASTAPI_ROOT_ENDPOINT = "/"
FASTAPI_DOCS_ENDPOINT = "/docs"
FASTAPI_API_PREFIX = "/api"

# [FASTAPI METADATA]
###############################################################################
FASTAPI_TITLE = "XREPORT Inference"
FASTAPI_DESCRIPTION = "FastAPI backend"
FASTAPI_VERSION = _application_version()

# [TRAINING CONSTANTS]
###############################################################################
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif"}
INFERENCE_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}
INFERENCE_IMAGE_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/webp",
    "image/tiff",
}
MAX_TOTAL_IMAGE_BYTES = 64 * 1024 * 1024


# [DATABASE TABLES]
###############################################################################
DATASET_RECORDS_TABLE = "dataset_records"
# Bump when `sanitize_text` changes so cached token sequences are not reused.
TEXT_SANITIZER_VERSION = 1
TRAINING_SAMPLES_TABLE = "training_samples"
CHECKPOINT_EVALUATIONS_TABLE = "checkpoint_evaluations"

# [CHECKPOINTS]
###############################################################################
# Files every registered checkpoint directory must contain.
CHECKPOINT_ARTIFACT_FILES = (
    "saved_model.keras",
    "configuration/configuration.json",
    "configuration/metadata.json",
    "configuration/session_history.json",
)
