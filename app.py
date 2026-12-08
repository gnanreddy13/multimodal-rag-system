# streamlit run app.py   (worker.py must be running in another terminal)
import html
import time

import psycopg
import streamlit as st

from common import BUCKET, DB, DEFAULT_COLLECTION, embed, fmt_ms, gemini_stream, s3_client
from detect import UPLOAD_EXTENSIONS
from query import SYSTEM, check_citations, injection_warnings, location, prepare
from store import collection_name, connect, delete_file, list_collections, list_files, requeue
from upload import ensure_bucket, upload_bytes

st.set_page_config(page_title="Multimodal RAG", page_icon=":material/manage_search:", layout="centered")

# Layout polish that the theme options in .streamlit/config.toml can't express. Elements are
# targeted by the st-key-<key> class Streamlit adds to containers created with a key.
CSS = """
<style>
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
.block-container { padding-top: 3rem; padding-bottom: 7rem; }
[data-testid="stSidebarContent"] { padding-top: .25rem; }
[data-testid="stSidebarUserContent"] { padding-top: 1rem; }

/* small uppercase section labels */
.label { font-size: .7rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
         color: #71717a; margin: 1.1rem 0 .1rem 0; }
.muted { color: #71717a; font-size: .875rem; }

/* brand */
.brand { display: flex; align-items: center; gap: .65rem; margin-bottom: .25rem; }
.brand .mark { width: 2rem; height: 2rem; border-radius: .6rem; display: grid; place-items: center;
               background: linear-gradient(135deg, #6366f1, #8b5cf6); color: white; }
.brand .name { font-weight: 650; font-size: 1.02rem; line-height: 1.1; color: #18181b; }
.brand .tag { font-size: .78rem; color: #71717a; }

/* logo: a page with a magnifier, drawn from an inline SVG (st.html strips <svg> tags) */
.mark::before { content: ""; width: 55%; height: 55%; background: center / contain no-repeat
    url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0xNCAzSDZhMiAyIDAgMCAwLTIgMnYxNGEyIDIgMCAwIDAgMiAyaDUiLz48cGF0aCBkPSJNMTQgM3Y1aDUiLz48Y2lyY2xlIGN4PSIxNi41IiBjeT0iMTYuNSIgcj0iMyIvPjxwYXRoIGQ9Im0yMSAyMS0yLjEtMi4xIi8+PC9zdmc+"); }

/* empty state */
.hero { text-align: center; margin: 9vh 0 1.75rem 0; }
.hero .mark { width: 3rem; height: 3rem; border-radius: .9rem; display: inline-grid; place-items: center;
              background: linear-gradient(135deg, #6366f1, #8b5cf6); color: white; margin-bottom: 1rem;
              box-shadow: 0 8px 24px -8px rgba(79, 70, 229, .55); }
.hero h1 { font-size: 1.9rem; font-weight: 650; letter-spacing: -.02em; margin: 0; padding: 0; }
.hero p { color: #71717a; margin: .4rem 0 0 0; }

/* suggestion cards */
.st-key-suggestions button { justify-content: flex-start; text-align: left; min-height: 3.4rem;
    background: #fff; border-color: #e4e4e7; color: #3f3f46; transition: all .15s ease; }
.st-key-suggestions button:hover { border-color: #a5b4fc; background: #fafaff; color: #18181b;
    box-shadow: 0 2px 10px -4px rgba(79, 70, 229, .25); }
.st-key-suggestions button p { font-size: .9rem; text-align: left; }
.st-key-suggestions button > div, .st-key-suggestions button span[data-has-shortcut] {
    justify-content: flex-start; width: 100%; }

/* chat: user turns as soft bubbles, assistant turns flat */
[data-testid="stChatMessage"] { background: transparent; padding: .5rem 0; gap: .75rem; }
[class*="st-key-msg-user"] [data-testid="stChatMessage"] {
    background: #f4f4f5; border-radius: 1rem; padding: .55rem .9rem; }
[class*="st-key-msg-assistant"] [data-testid="stChatMessageAvatarCustom"] {
    background: linear-gradient(135deg, #6366f1, #8b5cf6); color: white; border: none; }
[class*="st-key-msg-user"] [data-testid="stChatMessageAvatarCustom"] { background: #e4e4e7; color: #3f3f46;
    border: none; }
[data-testid="stChatInput"] { border-radius: 1rem; box-shadow: 0 4px 24px -10px rgba(0, 0, 0, .18); }

/* source chips */
[class*="st-key-sources"] button { min-height: 0; padding: .2rem .7rem; border-radius: 999px;
    background: #f4f4f5; border-color: transparent; color: #3f3f46; }
[class*="st-key-sources"] button:hover { background: #eef2ff; color: #4338ca; border-color: #c7d2fe; }
[class*="st-key-sources"] button p { font-size: .8rem; }
[class*="st-key-thumbs"] img { border-radius: .6rem; border: 1px solid #e4e4e7; object-fit: cover;
    aspect-ratio: 4 / 3; }
.meta { color: #a1a1aa; font-size: .78rem; margin-top: .35rem; }
.warn { color: #b45309; font-size: .8rem; margin: .15rem 0; }

/* file list */
[class*="st-key-file-"] { gap: 0; }
[class*="st-key-file-"] p { margin: 0; }
.file { display: flex; align-items: center; gap: .5rem; min-width: 0; padding: .3rem 0; }
.file .ico { flex: none; width: 1.75rem; height: 1.75rem; border-radius: .45rem; display: grid;
             place-items: center; font-size: .62rem; font-weight: 700; letter-spacing: .02em; }
.file .txt { min-width: 0; }
.file .fname { font-size: .86rem; color: #18181b; white-space: nowrap; overflow: hidden;
               text-overflow: ellipsis; }
.file .fdetail { font-size: .74rem; color: #a1a1aa; }
.ico.text { background: #f4f4f5; color: #52525b; }
.ico.pdf { background: #fef2f2; color: #dc2626; }
.ico.docx { background: #eff6ff; color: #2563eb; }
.ico.image { background: #f0fdf4; color: #16a34a; }
.ico.busy { background: #eef2ff; color: #4f46e5; }
.ico.failed { background: #fef2f2; color: #dc2626; }
[class*="st-key-file-"] [data-testid="stPopover"] button { opacity: .45; }
[class*="st-key-file-"]:hover [data-testid="stPopover"] button { opacity: 1; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)  # st.html sanitizes and drops this <style> block

SUGGESTIONS = [  # for the sample files in the default collection
    (":material/image:", "Which picture shows an animal?"),
    (":material/eco:", "What does chlorophyll do?"),
    (":material/hub:", "How does Kafka store messages?"),
    (":material/public:", "How long ago did the Solar System form?"),
]
MAX_LISTED = 30  # files shown in the sidebar at once
KIND_LABEL = {"text": "TXT", "pdf": "PDF", "docx": "DOC", "image": "IMG"}
KIND_ICON = {"text": ":material/description:", "pdf": ":material/picture_as_pdf:",
             "docx": ":material/article:", "image": ":material/image:"}


@st.cache_resource
def warm_up():
    embed(["warm up"])  # load MiniLM once when the app starts, not on the first question


warm_up()


@st.cache_resource
def s3():
    return s3_client()


def db_rows(sql, params=()):
    with psycopg.connect(DB) as conn:
        return conn.execute(sql, params).fetchall()


@st.cache_data(show_spinner=False)
def image_bytes(key):
    try:
        return s3().get_object(Bucket=BUCKET, Key=key)["Body"].read()
    except Exception:
        return None  # file was deleted after this answer was given


def label(text):
    st.html(f'<div class="label">{html.escape(text)}</div>')


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


# ---------------- sidebar pieces ----------------
def file_list():
    """Files of the current collection with live status, retry for failed/stuck files, and delete."""
    with connect() as conn:
        files = list_files(conn, st.session_state.collection)
    if not files:
        st.html('<div class="muted">No files yet. Upload some above.</div>')
    shown = files
    if len(files) > MAX_LISTED:  # big collections (e.g. a benchmark): filter by name, show the first few
        needle = st.text_input("Filter files", placeholder=f"Filter {len(files)} files…",
                               label_visibility="collapsed", key="file_filter")
        problems = [f for f in files if f["status"] != "done"][:MAX_LISTED]  # what needs attention first
        matches = [f for f in files if f["status"] == "done" and needle.lower() in f["filename"].lower()]
        shown = problems + matches[: max(0, MAX_LISTED - len(problems))]
    for f in shown:
        name, fid, status = f["filename"], f["file_id"], f["status"]
        if status == "done":
            css, badge = f["kind"], KIND_LABEL.get(f["kind"], "TXT")
            detail = "captioned image" if f["kind"] == "image" else plural(f["chunks"], "chunk")
        elif status == "failed":
            css, badge, detail = "failed", "!", "failed"
        else:
            css, badge, detail = "busy", "···", "stuck" if f["stuck"] else status
        with st.container(key=f"file-{fid}"):
            c1, c2 = st.columns([8, 1], vertical_alignment="center", gap="small")
            c1.html(
                f'<div class="file"><div class="ico {css}">{badge}</div><div class="txt">'
                f'<div class="fname" title="{html.escape(name)}">{html.escape(name)}</div>'
                f'<div class="fdetail">{html.escape(detail)}</div></div></div>'
            )
            with c2.popover("", icon=":material/more_horiz:", type="tertiary", help=f"Options for {name}"):
                st.markdown(f"**{name}**")
                if st.button("Delete file and its chunks", key=f"del_{fid}", icon=":material/delete:",
                             type="primary", use_container_width=True):
                    delete_file(fid)
                    st.rerun()
            if status == "failed" or f["stuck"]:
                st.html(f'<div class="warn">{html.escape(f["error"] or "No progress for 5+ minutes. Is the worker running?")}</div>')
                if st.button("Retry", key=f"retry_{fid}", icon=":material/refresh:", use_container_width=True):
                    err = requeue(fid)
                    if err:
                        st.error(err)
                    else:
                        st.rerun()
    if len(shown) < len(files):
        st.html(f'<div class="muted" style="font-size:.78rem">Showing {len(shown)} of {len(files)} files</div>')
    return any(f["status"] in ("queued", "processing") for f in files)


def switch_collection(name):
    st.session_state.collection = name
    st.session_state.messages = []  # a chat belongs to one collection


# ---------------- answer pieces ----------------
def source_title(s):
    loc = f"p. {s['page']}" if s.get("page") else f"chunk {s['chunk']}"
    return f"{s['n']}  ·  {s['file']}  ·  {loc}" if s["kind"] != "image" else f"{s['n']}  ·  {s['file']}"


def source_body(s):
    st.markdown(f"**{s['file']}**")
    st.caption(f"{location(s)} · distance {s['dist']:.2f}" if s["kind"] != "image" else
               f"image caption · distance {s['dist']:.2f}")
    st.write(s["content"])


def show_sources(sources, problems, timings, msg_id):
    """Cited images as thumbnails, cited text as chips (click for the excerpt), the rest behind '+N'."""
    for p in problems or []:
        st.html(f'<div class="warn">⚠ {html.escape(p[0].upper() + p[1:])}</div>')
    cited = [s for s in sources if s.get("cited", True)]
    other = [s for s in sources if s not in cited]

    images = [s for s in cited if s["kind"] == "image" and s.get("key")]
    if images:
        with st.container(key=f"thumbs-{msg_id}"):
            for col, s in zip(st.columns(4), images):
                data = image_bytes(s["key"])
                if data:
                    col.image(data, use_container_width=True)
                else:
                    col.caption("(image deleted)")

    if cited or other:
        with st.container(horizontal=True, gap="small", key=f"sources-{msg_id}"):
            for s in cited:
                with st.popover(source_title(s), icon=KIND_ICON.get(s["kind"]), key=f"src-{msg_id}-{s['n']}"):
                    source_body(s)
            if other:
                with st.popover(f"+{len(other)} not cited", key=f"src-{msg_id}-more"):
                    for s in other:
                        source_body(s)
                        st.divider()

    if timings:
        breakdown = " · ".join(f"{k} {fmt_ms(v)}" for k, v in timings.items() if k != "total")
        if "gemini" in timings:
            meta = f'{plural(len(sources), "source")} · {fmt_ms(timings["total"])}'
            if "first words" in timings:
                meta += f' · first words in {fmt_ms(timings["first words"])}'
        else:
            meta = f'no Gemini call · {fmt_ms(timings["total"])}'
        st.html(f'<div class="meta" title="{html.escape(breakdown)}">{meta}</div>')


def stream_answer(prompt, timer):
    """Shows Gemini's answer word by word as it arrives. Returns the full text."""
    box, text = st.empty(), ""
    start = time.perf_counter()
    with timer.stage("gemini"):
        for piece in gemini_stream(prompt, system=SYSTEM):
            if not text:
                timer.ms["first words"] = round((time.perf_counter() - start) * 1000)
            text += piece
            box.markdown(text + " ▍")
    box.empty()
    return text


# ---------------- state ----------------
if "collection" not in st.session_state:
    st.session_state.collection = DEFAULT_COLLECTION
    st.session_state.new_collections = []
if "messages" not in st.session_state:
    st.session_state.messages = []

# the question is read before the sidebar is drawn, so "New chat" already shows while the first answer
# is being written (st.chat_input stays at the bottom of the page wherever it is called)
question = st.chat_input(f"Ask about {st.session_state.collection}…")
if not question:
    question = st.session_state.pop("pending", None)  # a suggestion card was clicked
question = question.strip() if question else None

# ---------------- sidebar ----------------
with st.sidebar:
    st.html(
        '<div class="brand"><div class="mark"></div>'
        '<div><div class="name">Multimodal RAG</div><div class="tag">Ask your documents and images</div></div></div>'
    )
    if st.session_state.messages or question:
        if st.button("New chat", icon=":material/edit_square:", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    label("Collection")
    with connect() as _conn:
        counts = dict(list_collections(_conn))
    names = list(counts) + [n for n in st.session_state.new_collections if n not in counts]
    c1, c2 = st.columns([6, 1], vertical_alignment="center", gap="small")
    choice = c1.selectbox(
        "Collection",
        names,
        index=names.index(st.session_state.collection),
        format_func=lambda n: f"{n}  ·  {plural(counts.get(n, 0), 'file')}",
        label_visibility="collapsed",
    )
    if choice != st.session_state.collection:
        switch_collection(choice)
        st.rerun()
    with c2.popover("", icon=":material/add:", type="tertiary", help="New collection"):
        new_name = st.text_input("New collection", placeholder="e.g. biology")
        st.caption("Each collection is searched on its own.")
        if st.button("Create", type="primary", use_container_width=True):
            try:
                name = collection_name(new_name)
            except ValueError as e:
                st.error(str(e))
            else:
                if name not in names:
                    st.session_state.new_collections.append(name)
                switch_collection(name)
                st.rerun()

    label("Upload")
    uploads = st.file_uploader(
        "Text, PDF, Word or image files",
        type=UPLOAD_EXTENSIONS,
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"uploader-{st.session_state.get('upload_round', 0)}",
    )
    if uploads and st.button(f"Add {plural(len(uploads), 'file')}", type="primary", icon=":material/upload:",
                             use_container_width=True):
        ensure_bucket()
        errors = []
        for f in uploads:
            _, result = upload_bytes(f.getvalue(), f.name, st.session_state.collection)
            if result == "queued":
                st.toast(f"{f.name} added", icon=":material/check_circle:")
            elif result == "duplicate":
                st.toast(f"{f.name} is already in this collection", icon=":material/info:")
            elif result == "requeued":
                st.toast(f"{f.name} failed before, retrying", icon=":material/refresh:")
            else:
                errors.append(f"{f.name}: {result}")
        st.session_state.upload_errors = errors
        st.session_state.upload_round = st.session_state.get("upload_round", 0) + 1  # clears the uploader
        st.rerun()
    for err in st.session_state.pop("upload_errors", []):
        st.error(err, icon=":material/error:")

    label("Files")
    with connect() as _conn:
        pending = any(f["status"] in ("queued", "processing") for f in list_files(_conn, st.session_state.collection))
    # refresh the list every 2s while the worker still has files to process
    st.fragment(run_every=2 if pending else None)(file_list)()

    st.html('<div style="height: .75rem"></div>')
    with st.expander("How it works", icon=":material/info:"):
        st.caption(
            "**Upload** → MinIO → Kafka → worker  \n"
            "Text, PDF, Word: extract (scanned PDF pages: Gemini OCR; charts and pictures: Gemini description) "
            "→ sentence chunks → MiniLM embedding  \n"
            "Images: Gemini caption (+ text in the image) → MiniLM embedding  \n"
            "**Question** → vector + keyword search (pgvector, Postgres full-text) → top 5 chunks  \n"
            "Nothing relevant: answered without Gemini. Otherwise Gemini writes a streamed answer "
            "with citations, which are checked. Follow-ups (\"what color is it?\") use the previous question."
        )

# ---------------- main ----------------

if not st.session_state.messages and not question:
    n_files = counts.get(st.session_state.collection, 0)
    subtitle = (
        f"Answers come from the {plural(n_files, 'file')} in <b>{html.escape(st.session_state.collection)}</b>, "
        "with sources." if n_files else
        f"<b>{html.escape(st.session_state.collection)}</b> is empty. Add files in the sidebar to get started."
    )
    st.html(
        '<div class="hero"><div class="mark"></div>'
        f'<h1>What would you like to know?</h1><p>{subtitle}</p></div>'
    )
    if st.session_state.collection == DEFAULT_COLLECTION and n_files:
        with st.container(key="suggestions"):
            cols = st.columns(2)
            for i, (icon, text) in enumerate(SUGGESTIONS):
                if cols[i % 2].button(text, icon=icon, key=f"suggest-{i}", use_container_width=True):
                    st.session_state.pending = text
                    st.rerun()

AVATAR = {"user": ":material/person:", "assistant": ":material/auto_awesome:"}


def message(role, i):
    """A chat message in a keyed container, so the CSS can style user and assistant turns differently."""
    with st.container(key=f"msg-{role}-{i}"):
        return st.chat_message(role, avatar=AVATAR[role])


for i, m in enumerate(st.session_state.messages):
    with message(m["role"], i):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources") or [], m.get("problems"), m.get("timings"), i)

if question:
    history = list(st.session_state.messages)  # earlier turns, for follow-up questions
    st.session_state.messages.append({"role": "user", "content": question})
    with message("user", len(history)):
        st.markdown(question)

    with message("assistant", len(history) + 1):
        sources, problems, timings = [], [], None
        try:
            with st.spinner("Searching your files…"):
                prompt, sources, timer, fixed = prepare(question, history, collection=st.session_state.collection)
            if fixed:
                text = fixed
            else:
                text = stream_answer(prompt, timer)
                text, cited, problems = check_citations(text, sources)
                problems += injection_warnings(sources)
                for s in sources:
                    s["cited"] = s["n"] in cited
            timings = timer.done()
        except Exception as e:
            text = f"Couldn't get an answer from Gemini: {e}"
        keys = dict(db_rows("SELECT file_id, key FROM files"))
        for s in sources:
            s["key"] = keys.get(s["file_id"])
        st.markdown(text)
        show_sources(sources, problems, timings, len(st.session_state.messages))
    st.session_state.messages.append(
        {"role": "assistant", "content": text, "sources": sources, "timings": timings, "problems": problems}
    )
