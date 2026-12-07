# Re-chunk and re-embed already ingested files after a chunking change (needs worker.py running).
#   python reindex.py            -> text, PDF and Word files, no Gemini calls: PDF/Word files that need Gemini
#                                   (scanned pages to OCR, images to describe) are skipped and listed
#   python reindex.py --gemini   -> those too (1 Gemini call per 5 scanned pages or 5 images)
#   python reindex.py --images   -> also re-caption image files (one Gemini call per image)
# The old chunks stay searchable until the worker swaps in the new ones (one transaction per file).
import sys

from common import s3_client
from extract import gemini_work
from store import connect, requeue

use_gemini = "--gemini" in sys.argv or "--ocr" in sys.argv  # --ocr: older name
kinds = ("text", "pdf", "docx", "image") if "--images" in sys.argv else ("text", "pdf", "docx")
with connect() as conn:
    files = conn.execute(
        "SELECT file_id, filename, content_type, bucket, key FROM files "
        "WHERE status = 'done' AND content_type = ANY(%s) ORDER BY filename",
        (list(kinds),),
    ).fetchall()

queue, skipped, calls = [], [], 0
s3 = s3_client()
for file_id, filename, kind, bucket, key in files:
    if kind in ("pdf", "docx"):
        try:
            scanned, images = gemini_work(kind, s3.get_object(Bucket=bucket, Key=key)["Body"].read())
        except Exception as e:
            print(f"{filename}: can't check ({type(e).__name__}: {e}), skipped")
            continue
        if scanned or images:
            n = -(-scanned // 5) + -(-images // 5)  # Gemini calls (5 pages / 5 images per call)
            if not use_gemini:
                skipped.append(f"{filename} ({scanned} scanned pages, {images} images: {n} Gemini calls)")
                continue
            calls += n
    elif kind == "image":
        calls += 1
    queue.append((file_id, filename))

if skipped:
    print("skipped, these need Gemini calls (add --gemini to include them):")
    for line in skipped:
        print("  " + line)
if not queue:
    print("nothing to reindex")
for file_id, filename in queue:
    err = requeue(file_id)
    print(f"{filename}: {'queued' if not err else err}")
if queue:
    print(f"{len(queue)} file(s) queued ({calls} Gemini calls); the worker re-chunks them now "
          "(watch the Files list in the UI)")
