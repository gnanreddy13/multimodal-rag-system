# Early experiment scripts

These are the first step-by-step tests from building the pipeline. They are kept for reference;
the real code is in the project root. Run them from the project root, for example:

```bash
.venv/bin/python -m scripts.read_test
```

| Script | What it checks |
|---|---|
| `minio_test.py` | create the bucket, write and read back `test.txt` |
| `producer_test.py` | send one event to the `file-upload` topic |
| `consumer_test.py` | first worker: read events, insert into `files` |
| `db_test.py` | idempotent insert into `files` |
| `read_test.py` | read a sample file and run `detect_type` |
| `embed_test.py` | MiniLM embeddings + pgvector search on 3 toy sentences |
| `gemini_test.py` | Gemini key works for a text call and an image call (2 API calls) |
| `make_scanned_sample.py` | builds `samples/bicycle_history_scan.pdf` (image-only pages, for OCR) |
| `make_figure_samples.py` | builds `samples/library_report.pdf` (bar chart) and `samples/print_shop_process.docx` (diagram) |
| `make_architecture_diagram.py` | draws `docs/architecture.svg` (the PNG was exported from it with macOS AppKit) |

Notes:
- They use hardcoded `localhost` settings, not the config in `common.py`.
- `consumer_test.py` uses the same Kafka consumer group (`workers`) as `worker.py`. Don't run it while
  the real worker is running, or it will take uploads away from it.
- `embed_test.py` inserts rows with `file_id = 'toy'`, and `db_test.py` / `producer_test.py` create
  test records. Run `python cleanup.py --apply` afterwards to remove them.
