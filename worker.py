# Kafka worker: download from MinIO, detect type, chunk/caption, embed, store in pgvector.
# Every file's progress is tracked in files.status: queued -> processing -> done / failed.
import json
import signal
import time

from confluent_kafka import Consumer
from psycopg.types.json import Jsonb

from common import (
    DOC_IMAGES, MAX_CHUNKS_PER_FILE, KAFKA, OCR, TOPIC, Timer, caption_image, describe_images, embed, ocr_pdf,
    s3_client,
)
from detect import check_file
from extract import from_docx, from_pdf, from_text
from store import connect, get_file, set_status

s3 = s3_client()
consumer = Consumer(
    {
        "bootstrap.servers": KAFKA,
        "group.id": "workers",
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
        # if a worker crashes, Kafka gives its partition to another worker after 10s (default 45s)
        "session.timeout.ms": 10000,
    }
)
consumer.subscribe([TOPIC])
conn = connect()


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt  # docker stop sends SIGTERM: shut down cleanly like Ctrl+C


# leave the consumer group cleanly on `docker compose stop`, so the next worker
# gets the partition right away instead of after Kafka's ~45s session timeout
signal.signal(signal.SIGTERM, _on_sigterm)

embed(["warm up"])  # load the model before the first message
print("worker ready, waiting for uploads...")


def timed(fn, timer, name):
    """fn, adding its time to the timer's stage `name` (it runs inside "extract", once per Gemini call)."""
    def run(*args):
        t = time.perf_counter()
        try:
            return fn(*args)
        finally:
            timer.ms[name] = timer.ms.get(name, 0) + round((time.perf_counter() - t) * 1000)
    return run


def extract(file_bytes, filename, timer):
    """Return (file kind, pieces to embed). Raises ValueError with a readable message on bad input.
    file kind: text / pdf / docx / image. Each piece: {"content": str, "page": int | None}."""
    kind, error = check_file(file_bytes, filename)  # again here: objects can reach MinIO without upload.py
    if error:
        raise ValueError(error)
    # Gemini work inside "extract" (OCR of scanned pages, describing images in documents) is also
    # shown on its own as "ocr" / "images"
    describe = timed(describe_images, timer, "images") if DOC_IMAGES else None
    if kind == "text":
        with timer.stage("extract"):
            pieces = from_text(file_bytes)
    elif kind == "docx":
        with timer.stage("extract"):
            pieces = from_docx(file_bytes, describe=describe, pause=2)
    elif kind == "pdf":
        with timer.stage("extract"):
            pieces = from_pdf(file_bytes, ocr=timed(ocr_pdf, timer, "ocr") if OCR else None,
                              describe=describe, pause=2)
    elif kind == "image":
        with timer.stage("caption"):
            pieces = [{"content": caption_image(file_bytes).strip(), "page": None}]
    if len(pieces) > MAX_CHUNKS_PER_FILE:
        raise ValueError(f"file has {len(pieces)} chunks, the limit is {MAX_CHUNKS_PER_FILE}")
    return kind, pieces


def process(event):
    file_id = event["file_id"]
    f = get_file(conn, file_id)
    conn.commit()
    if f is None:
        print(f"{file_id}: no files row (deleted?), skipping")
        return
    name = f["filename"] or f["key"]
    if f["status"] == "done":
        print(f"{name}: already done, skipping")
        return

    set_status(conn, file_id, "processing")
    conn.commit()
    timer = Timer()
    try:
        with timer.stage("download"):
            try:
                file_bytes = s3.get_object(Bucket=f["bucket"], Key=f["key"])["Body"].read()
            except s3.exceptions.NoSuchKey:
                raise ValueError("file is missing from storage")
        kind, pieces = extract(file_bytes, f["filename"], timer)
        with timer.stage("embed"):
            vectors = embed([p["content"] for p in pieces])
        chunk_kind = "image" if kind == "image" else "text"  # pdf/docx chunks are text chunks

        # one transaction: mark done + replace chunks (so a retry never leaves duplicates)
        with timer.stage("store"):
            updated = conn.execute(
                "UPDATE files SET status = 'done', error = NULL, content_type = %s, updated_at = now() "
                "WHERE file_id = %s",
                (kind, file_id),
            )
            if updated.rowcount == 0:  # deleted while we were working on it
                conn.rollback()
                print(f"{name}: deleted during processing, dropping result")
                return
            conn.execute("DELETE FROM chunks WHERE file_id = %s", (file_id,))
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (file_id, kind, content, embedding, chunk_index, page, collection) "
                    "VALUES (%s, %s, %s, %s::vector, %s, %s, %s)",
                    [
                        (file_id, chunk_kind, p["content"], vec, i, p["page"], f["collection"])
                        for i, (p, vec) in enumerate(zip(pieces, vectors))
                    ],
                )
            conn.commit()
        timings = timer.done()
        conn.execute("UPDATE files SET timings = %s WHERE file_id = %s", (Jsonb(timings), file_id))
        conn.commit()
        print(f"{name}: {kind}, stored {len(pieces)} chunk(s) | {timer.summary()}")
        if kind == "image":
            print("   caption:", pieces[0]["content"])
            time.sleep(2)  # stay gentle on the free tier
        ocr_pages = sorted({p["page"] for p in pieces if p.get("ocr")})
        if ocr_pages:
            print(f"   OCR (Gemini) read {len(ocr_pages)} scanned page(s): {ocr_pages}")
        described = [p for p in pieces if p.get("image")]
        for p in described:
            print("   " + p["content"][:160])
        if ocr_pages or described:
            time.sleep(2)  # stay gentle on the free tier

    except Exception as e:
        conn.rollback()
        msg = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
        set_status(conn, file_id, "failed", msg[:300])
        conn.commit()
        print(f"{name}: FAILED - {msg[:300]}")


try:
    while True:
        msg = consumer.poll(1)
        if msg is None or msg.value() is None:
            continue
        if msg.error() is not None:
            print("error:", msg.error())
            continue

        try:
            process(json.loads(msg.value().decode("utf-8")))
        except Exception as e:
            # e.g. bad JSON or the DB is down; the file stays queued/processing
            # and shows up as "stuck" in the UI, where it can be retried
            print("could not handle message:", repr(e))
            try:
                conn.rollback()
            except Exception:
                conn = connect()  # connection is broken; open a new one
        consumer.commit(message=msg)

except KeyboardInterrupt:
    print("\nstopping...")
finally:
    consumer.close()
    conn.close()
