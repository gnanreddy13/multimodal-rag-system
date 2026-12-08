# End-to-end test against the running system (Postgres, MinIO, Kafka and a worker must be up).
# Uses text files only, so it makes no Gemini calls. Cleans up everything it creates.
#   .venv/bin/python tests/integration_test.py
#   docker compose exec app python tests/integration_test.py   (in Docker)
import os
import sys
import time
import unittest
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from common import BUCKET, s3_client  # noqa: E402
from fixtures import make_docx, make_pdf  # noqa: E402
import query  # noqa: E402
from query import retrieve  # noqa: E402
from store import connect, delete_file, get_file  # noqa: E402
from upload import ensure_bucket, upload_bytes  # noqa: E402

WAIT_SECONDS = 30


def wait_for_status(file_id, statuses=("done", "failed")):
    deadline = time.time() + WAIT_SECONDS
    while time.time() < deadline:
        with connect() as conn:
            f = get_file(conn, file_id)
        if f and f["status"] in statuses:
            return f
        time.sleep(0.5)
    raise AssertionError(
        f"file not processed within {WAIT_SECONDS}s (status: {f and f['status']}). Is worker.py running?"
    )


class PipelineTest(unittest.TestCase):
    created = []

    @classmethod
    def setUpClass(cls):
        ensure_bucket()
        # a unique word so the search can only match this test's file, and fresh content every run
        cls.word = f"zq{uuid.uuid4().hex[:8]}"
        cls.text = (
            f"Integration test document. The {cls.word} lighthouse uses a rotating lens "
            f"and flashes green every ten seconds."
        ).encode()

    @classmethod
    def tearDownClass(cls):
        for fid in cls.created:
            delete_file(fid)

    def upload(self, data, name, collection="default"):
        fid, result = upload_bytes(data, name, collection)
        if fid and fid not in self.created:
            self.created.append(fid)
        return fid, result

    def test_1_text_file_is_processed_and_searchable(self):
        fid, result = self.upload(self.text, "it_lighthouse.txt")
        self.assertEqual(result, "queued")
        f = wait_for_status(fid)
        self.assertEqual(f["status"], "done", f["error"])
        with connect() as conn:
            n, timings = conn.execute(
                "SELECT (SELECT count(*) FROM chunks WHERE file_id = %s), timings FROM files WHERE file_id = %s",
                (fid, fid),
            ).fetchone()
        self.assertEqual(n, 1)
        self.assertTrue({"download", "extract", "embed", "store", "total"} <= set(timings), timings)
        top = retrieve(f"Which lighthouse flashes green? {self.word}", 1)[0]
        self.assertEqual(top["file_id"], fid)

    def test_2_same_content_is_a_duplicate(self):
        fid, result = self.upload(self.text, "it_lighthouse_copy.txt")
        self.assertEqual(result, "duplicate")
        with connect() as conn:
            n = conn.execute(
                "SELECT count(*) FROM files WHERE filename = 'it_lighthouse_copy.txt'"
            ).fetchone()[0]
        self.assertEqual(n, 0)

    def test_3_unsupported_file_is_rejected_at_upload(self):
        data = bytes([0x00, 0xFF, 0xFE, 0x80]) * 100 + uuid.uuid4().bytes
        fid, result = self.upload(data, "it_binary.bin")
        self.assertIsNone(fid)  # nothing stored: no files row, no MinIO object, no Kafka event
        self.assertIn("'.bin' files not supported", result)
        with connect() as conn:
            n = conn.execute("SELECT count(*) FROM files WHERE filename = 'it_binary.bin'").fetchone()[0]
        self.assertEqual(n, 0)

    def test_4_reupload_of_failed_content_retries_it(self):
        # looks like a PDF (passes the upload check) but can't be read, so the worker fails it
        data = b"%PDF-1.4\nnot really a pdf " + uuid.uuid4().hex.encode()
        fid, _ = self.upload(data, "it_retry.pdf")
        wait_for_status(fid)
        fid2, result = self.upload(data, "it_retry.pdf")
        self.assertEqual((fid2, result), (fid, "requeued"))
        self.assertEqual(wait_for_status(fid)["status"], "failed")

    def test_6_pdf_is_processed_with_page_numbers(self):
        tag = uuid.uuid4().hex[:8]
        pdf = make_pdf([f"Page one {tag} talks about red dwarfs.", f"Page two {tag} talks about the {self.word} quasar."])
        fid, result = self.upload(pdf, "it_pages.pdf")
        self.assertEqual(result, "queued")
        f = wait_for_status(fid)
        self.assertEqual(f["status"], "done", f["error"])
        with connect() as conn:
            pages = [r[0] for r in conn.execute("SELECT page FROM chunks WHERE file_id = %s ORDER BY chunk_index", (fid,))]
            kind = conn.execute("SELECT content_type FROM files WHERE file_id = %s", (fid,)).fetchone()[0]
        self.assertEqual((pages, kind), ([1, 2], "pdf"))
        top = retrieve(f"Which page mentions the {self.word} quasar?", 1)[0]
        self.assertEqual((top["file_id"], top["page"]), (fid, 2))

    def test_7_docx_is_processed(self):
        docx = make_docx([f"Word test {uuid.uuid4().hex[:8]}.", f"The {self.word} orchard grows pears."])
        fid, _ = self.upload(docx, "it_doc.docx")
        f = wait_for_status(fid)
        self.assertEqual(f["status"], "done", f["error"])
        top = retrieve(f"What does the {self.word} orchard grow?", 1)[0]
        self.assertEqual((top["file_id"], top["page"]), (fid, None))

    def test_8_text_with_wrong_extension_is_rejected(self):
        fid, result = self.upload(f'{{"id": "{uuid.uuid4().hex}"}}'.encode(), "it_data.json")
        self.assertIsNone(fid)
        self.assertIn("'.json' files not supported", result)

    def test_12_too_big_and_empty_files_are_rejected(self):
        from common import MAX_UPLOAD_MB

        big = b"word " * int(MAX_UPLOAD_MB * 1024 * 1024 / 5 + 10)
        self.assertEqual(self.upload(big, "it_big.txt"), (None, f"file is {len(big) / 1024 / 1024:.1f} MB, the limit is {MAX_UPLOAD_MB:g} MB"))
        self.assertEqual(self.upload(b"", "it_empty.txt"), (None, "file is empty"))

    def test_13_collections_are_searched_separately(self):
        word = "vellumquartz" + uuid.uuid4().hex[:6]
        data = f"The {word} is mined only in the {self.word} valley.".encode()
        fid_a, result = self.upload(data, "it_coll.txt", "it-test-a")
        self.assertEqual(result, "queued")
        # the same content in another collection is a separate file, not a duplicate
        fid_b, result = self.upload(data, "it_coll.txt", "it-test-b")
        self.assertEqual(result, "queued")
        self.assertNotEqual(fid_a, fid_b)
        self.assertEqual(self.upload(data, "it_coll.txt", "it-test-a"), (fid_a, "duplicate"))
        self.assertEqual(wait_for_status(fid_a)["status"], "done")
        self.assertEqual(wait_for_status(fid_b)["status"], "done")

        question = f"Where is {word} mined?"
        self.assertEqual({s["file_id"] for s in retrieve(question, 5, collection="it-test-a")}, {fid_a})
        self.assertEqual({s["file_id"] for s in retrieve(question, 5, collection="it-test-b")}, {fid_b})
        self.assertNotIn(fid_a, {s["file_id"] for s in retrieve(question, 5)})  # default collection
        self.assertEqual(retrieve(question, 5, collection="it-test-empty"), [])
        self.assertEqual(self.upload(data, "x.txt", "!!!")[0], None)  # invalid collection name

    def test_9_unrelated_question_is_answered_without_gemini(self):
        def no_gemini(*args, **kwargs):
            raise AssertionError("Gemini must not be called for an unrelated question")

        original, query.gemini = query.gemini, no_gemini
        try:
            text, sources, timings, problems = query.answer("How do I bake sourdough bread at home?")
        finally:
            query.gemini = original
        self.assertTrue(text.startswith(query.NOT_FOUND))
        self.assertEqual(sources, [])
        self.assertNotIn("gemini", timings)
        self.assertEqual(problems, [])

    def test_11_follow_up_question_uses_the_previous_question(self):
        word = "quillotrope" + uuid.uuid4().hex[:6]
        data = (f"The {word} is a rare mineral from Iceland. Its colour is a deep violet. "
                "It forms long thin crystals inside volcanic rock.").encode()
        fid, _ = self.upload(data, "it_followup.txt")
        self.assertEqual(wait_for_status(fid)["status"], "done")
        history = [{"role": "user", "content": f"What is the {word}?"},
                   {"role": "assistant", "content": "A rare mineral from Iceland [1]."}]
        prompt, sources, _, fixed = query.prepare("What colour is it?", history)
        self.assertIsNone(fixed)
        self.assertEqual(sources[0]["file_id"], fid)
        self.assertIn(f"User: What is the {word}?", prompt)

    def test_14_off_topic_question_after_a_relevant_one_is_still_refused(self):
        # the previous question is used to search follow-ups, but must not make an unrelated question "relevant"
        word = "velmorite" + uuid.uuid4().hex[:6]
        data = (f"The {word} is a rare mineral from Iceland. Its colour is a deep violet. "
                "It forms long thin crystals inside volcanic rock.").encode()
        fid, _ = self.upload(data, "it_offtopic_after.txt")
        self.assertEqual(wait_for_status(fid)["status"], "done")
        history = [{"role": "user", "content": f"What colour is the {word} mineral from Iceland?"},
                   {"role": "assistant", "content": "Deep violet [1]."}]
        prompt, sources, _, fixed = query.prepare("How do I bake sourdough bread at home?", history)
        self.assertEqual(fixed, query.NOT_FOUND)
        self.assertIsNone(prompt)

    def test_10_keyword_search_finds_an_exact_rare_word(self):
        # a made-up word the embedding model has never seen: only the keyword search can match it reliably
        word = "zorbanite" + uuid.uuid4().hex[:6]
        data = f"The {word} crystal glows violet when heated. It was found in a cave.".encode()
        fid, _ = self.upload(data, "it_keyword.txt")
        self.assertEqual(wait_for_status(fid)["status"], "done")
        result = query.search(f"What colour does {word} glow when heated?", 3, mode="hybrid")
        self.assertEqual(result["sources"][0]["file_id"], fid)
        self.assertTrue(result["keyword_match"] or query.is_relevant(result))

    def test_5_delete_removes_row_chunks_and_object(self):
        data = f"Delete test {uuid.uuid4().hex}. The quick brown fox.".encode()
        fid, _ = self.upload(data, "it_delete.txt")
        self.assertEqual(wait_for_status(fid)["status"], "done")
        with connect() as conn:
            key = get_file(conn, fid)["key"]
        delete_file(fid)
        with connect() as conn:
            self.assertIsNone(get_file(conn, fid))
            n = conn.execute("SELECT count(*) FROM chunks WHERE file_id = %s", (fid,)).fetchone()[0]
        self.assertEqual(n, 0)
        s3 = s3_client()
        with self.assertRaises(s3.exceptions.ClientError):
            s3.head_object(Bucket=BUCKET, Key=key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
