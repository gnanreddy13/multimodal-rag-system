# usage: python upload.py samples/cat.jpg samples/apache_kafka.txt ...
#        python upload.py --collection biology samples/photosynthesis.txt
import os
import sys
import uuid

from common import BUCKET, DEFAULT_COLLECTION, s3_client
from detect import check_file
from store import collection_name, connect, find_by_hash, publish, requeue, set_status, sha256

s3 = s3_client()


def ensure_bucket():
    try:
        s3.create_bucket(Bucket=BUCKET)
    except (s3.exceptions.BucketAlreadyOwnedByYou, s3.exceptions.BucketAlreadyExists):
        pass


def upload_bytes(data, filename, collection=DEFAULT_COLLECTION):
    """Store a file and queue it for the worker.

    Returns (file_id, result): result is 'queued', 'duplicate' (same content already
    ingested or in progress), 'requeued' (same content had failed before) or an error message.
    Files that are too big, empty or of an unsupported type are rejected here (file_id None),
    before anything is stored.
    """
    kind, error = check_file(data, filename)
    if error:
        return None, error
    try:
        collection = collection_name(collection)
    except ValueError as e:
        return None, str(e)
    content_hash = sha256(data)
    with connect() as conn:
        existing = find_by_hash(conn, content_hash, collection)
        if existing:
            if existing["status"] == "failed":
                err = requeue(existing["file_id"])
                return existing["file_id"], err or "requeued"
            return existing["file_id"], "duplicate"

        file_id = str(uuid.uuid4())
        s3.put_object(Bucket=BUCKET, Key=file_id, Body=data)
        inserted = conn.execute(
            "INSERT INTO files (file_id, bucket, key, content_type, filename, content_hash, status, collection) "
            "VALUES (%s, %s, %s, %s, %s, %s, 'queued', %s) "
            "ON CONFLICT (collection, content_hash) DO NOTHING RETURNING file_id",
            (file_id, BUCKET, file_id, kind, filename, content_hash, collection),
        ).fetchone()
        conn.commit()
        if inserted is None:  # the same content was uploaded at the same moment
            s3.delete_object(Bucket=BUCKET, Key=file_id)
            return find_by_hash(conn, content_hash, collection)["file_id"], "duplicate"

        err = publish(file_id, BUCKET, file_id, filename)
        if err:
            set_status(conn, file_id, "failed", err)
            conn.commit()
            return file_id, err
    return file_id, "queued"


if __name__ == "__main__":
    args = sys.argv[1:]
    collection = DEFAULT_COLLECTION
    if "--collection" in args:
        i = args.index("--collection")
        collection = args[i + 1]
        del args[i : i + 2]
    ensure_bucket()
    for path in args or ["samples/black.jpg"]:
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError as e:
            print(f"{path}: can't read ({e.strerror})")
            continue
        fid, result = upload_bytes(data, os.path.basename(path), collection)
        print(f"{os.path.basename(path)}: {result}" + (f" ({fid})" if fid else ""))
