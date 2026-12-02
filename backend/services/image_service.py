"""Uploaded image validation, safe decoding, and storage for inspection history."""

from __future__ import annotations

import base64
import io
import uuid
from pathlib import Path
from typing import Tuple

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from ml.data.config import PROJECT_ROOT

UPLOADS_DIR: Path = PROJECT_ROOT / "backend" / "uploads"
MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/bmp",
    "image/webp",
    "image/tiff",
    "application/octet-stream",  # some clients send generic MIME with valid extension
}


async def validate_and_load_upload(file: UploadFile) -> Tuple[Image.Image, str, str]:
    """Validate format, size, and integrity of an uploaded image.

    Returns:
        (pil_rgb_image, original_filename, saved_relative_url)
    """
    filename = Path(file.filename or "upload.png").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Upload a valid image file.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_image = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}") from exc

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid.uuid4().hex}.png"
    stored_path = UPLOADS_DIR / stored_name

    # Save a web-friendly PNG reference for Inspection History
    preview = rgb_image.copy()
    preview.thumbnail((512, 512), Image.Resampling.LANCZOS)
    preview.save(stored_path, format="PNG")

    return rgb_image, filename, f"/uploads/{stored_name}"


def save_data_url_png(data_url: str, prefix: str = "vis") -> str:
    """Persist a base64 PNG data URL to backend/uploads and return its /uploads/... URL."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    header, b64 = data_url.split(",", 1) if "," in data_url else ("", data_url)
    del header
    raw = base64.b64decode(b64)
    name = f"{prefix}_{uuid.uuid4().hex}.png"
    (UPLOADS_DIR / name).write_bytes(raw)
    return f"/uploads/{name}"
