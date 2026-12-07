# File type detection. The content (magic bytes) decides; for plain text the file
# extension must also be a text-document extension, so JSON/CSV/code aren't chunked as prose.
import io
import os
import zipfile

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".rst", ".text"}
SUPPORTED = "text (.txt, .md), PDF, Word (.docx), images (PNG, JPEG, GIF, WebP)"
UPLOAD_EXTENSIONS = ["txt", "md", "markdown", "rst", "pdf", "docx", "png", "jpg", "jpeg", "gif", "webp"]


def image_format(data: bytes):
    """'png' / 'jpeg' / 'gif' / 'webp', or None if not a supported image."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def is_docx(data: bytes) -> bool:
    if not data.startswith(b"PK\x03\x04"):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return "word/document.xml" in z.namelist()
    except zipfile.BadZipFile:
        return False


def detect_type(data: bytes, filename: str | None = None) -> str:
    """'text', 'pdf', 'docx', 'image' or 'unknown'."""
    if not data:
        return "unknown"
    if data.startswith(b"%PDF-"):
        return "pdf"
    if image_format(data):
        return "image"
    if is_docx(data):
        return "docx"
    if b"\x00" in data:
        return "unknown"
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return "unknown"
    if filename and os.path.splitext(filename)[1].lower() not in TEXT_EXTENSIONS:
        return "unknown"  # e.g. .json, .csv, .py: valid text, but not a document
    return "text"


def unsupported_message(filename: str | None = None) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    what = f"'{ext}' files" if ext else "this file type"
    return f"{what} not supported (supported: {SUPPORTED})"


def _limits():
    from common import MAX_IMAGE_MEGAPIXELS, MAX_UNZIPPED_MB, MAX_UPLOAD_MB

    return MAX_UPLOAD_MB, MAX_IMAGE_MEGAPIXELS, MAX_UNZIPPED_MB


def check_file(data: bytes, filename: str | None = None):
    """Type and safety checks before a file is stored or processed.
    Returns (kind, None) if it's fine, or (kind, error message) if it must be rejected."""
    max_mb, max_mp, max_unzipped_mb = _limits()
    if not data:
        return "unknown", "file is empty"
    size_mb = len(data) / 1024 / 1024
    if size_mb > max_mb:
        return "unknown", f"file is {size_mb:.1f} MB, the limit is {max_mb:g} MB"
    kind = detect_type(data, filename)
    if kind == "unknown":
        return kind, unsupported_message(filename)
    if kind == "image":
        from PIL import Image

        try:
            with Image.open(io.BytesIO(data)) as img:  # reads only the header, not the pixels
                w, h = img.size
        except Exception:
            return kind, "image file is damaged or not a real image"
        if w * h > max_mp * 1_000_000:
            return kind, f"image is {w}x{h} pixels ({w * h / 1e6:.0f} MP), the limit is {max_mp:g} MP"
    if kind == "docx":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            unzipped = sum(i.file_size for i in z.infolist()) / 1024 / 1024
        if unzipped > max_unzipped_mb:
            return kind, f"Word file expands to {unzipped:.0f} MB, the limit is {max_unzipped_mb} MB"
    return kind, None
