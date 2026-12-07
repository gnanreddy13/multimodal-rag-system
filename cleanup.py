# Find and remove leftovers. Dry run by default:
#   python cleanup.py           -> show what would change
#   python cleanup.py --apply   -> do it
#
# - files rows without a status (old test uploads that never got processed) + their objects
# - chunks whose files row is gone
# - MinIO objects that no files row points to
# - fills in content_hash for older files that don't have one (needed for dedupe)
import sys

from common import BUCKET, s3_client
from store import connect, sha256

apply = "--apply" in sys.argv
s3 = s3_client()

with connect() as conn:
    old_rows = conn.execute(
        "SELECT file_id, key, COALESCE(filename, file_id) FROM files WHERE status IS NULL"
    ).fetchall()
    orphan_chunks = conn.execute(
        "SELECT count(*) FROM chunks c WHERE NOT EXISTS (SELECT 1 FROM files f WHERE f.file_id = c.file_id)"
    ).fetchone()[0]
    no_hash = conn.execute(
        "SELECT file_id, bucket, key, COALESCE(filename, file_id) FROM files "
        "WHERE content_hash IS NULL AND status IS NOT NULL"
    ).fetchall()
    kept_keys = {
        r[0] for r in conn.execute("SELECT key FROM files WHERE status IS NOT NULL").fetchall()
    }

objects = [o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET).get("Contents", [])]
orphan_objects = [k for k in objects if k not in kept_keys]

print(f"unprocessed old files rows: {len(old_rows)}")
for fid, key, name in old_rows:
    print("  -", name)
print(f"chunks without a file: {orphan_chunks}")
print(f"MinIO objects without a file row: {len(orphan_objects)}")
for k in orphan_objects:
    print("  -", k)
print(f"files missing a content hash: {len(no_hash)}")

if not apply:
    print("\ndry run, nothing changed. Run with --apply to clean up.")
    sys.exit()

with connect() as conn:
    conn.execute("DELETE FROM files WHERE status IS NULL")
    conn.execute(
        "DELETE FROM chunks c WHERE NOT EXISTS (SELECT 1 FROM files f WHERE f.file_id = c.file_id)"
    )
    for fid, bucket, key, name in no_hash:
        try:
            data = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        except s3.exceptions.NoSuchKey:
            print(f"  {name}: object missing, can't hash")
            continue
        h = sha256(data)
        clash = conn.execute(
            "SELECT filename FROM files WHERE content_hash = %s "
            "AND collection = (SELECT collection FROM files WHERE file_id = %s)",
            (h, fid),
        ).fetchone()
        if clash:
            print(f"  {name}: same content as {clash[0]}, left without hash (delete one of them)")
            continue
        conn.execute("UPDATE files SET content_hash = %s WHERE file_id = %s", (h, fid))
    conn.commit()

for k in orphan_objects:
    s3.delete_object(Bucket=BUCKET, Key=k)
print("\ncleanup done")
