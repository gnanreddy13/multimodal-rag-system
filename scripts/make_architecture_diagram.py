# Draws docs/architecture.svg (the system architecture, for the README and slides).
#   .venv/bin/python -m scripts.make_architecture_diagram
import os
from xml.sax.saxutils import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 1600, 1050
INK, MUTED, LINE = "#18181b", "#52525b", "#a1a1aa"
OWN = ("#eef2ff", "#4f46e5")  # our code: fill, border
GEM = ("#fff7ed", "#ea580c")  # a Gemini call
STORE = ("#f4f4f5", "#71717a")  # storage and queue
FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"
out = []


def text(x, y, s, size=13, weight="normal", color=INK, anchor="middle"):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" '
               f'text-anchor="{anchor}">{escape(s)}</text>')


def lines(x, y, title, sub, size=13):
    text(x, y, title, 16, "bold")
    for i, s in enumerate(sub):
        text(x, y + 21 + i * 18, s, size, "normal", MUTED)


def box(x, y, w, h, title, sub=(), style=OWN):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{style[0]}" '
               f'stroke="{style[1]}" stroke-width="1.6"/>')
    top = y + h / 2 - (len(sub) * 18) / 2 + 5
    lines(x + w / 2, top, title, sub)
    return (x, y, w, h)


def cylinder(x, y, w, h, title, sub=()):
    ry = 12
    f, s = STORE
    out.append(f'<path d="M{x},{y + ry} v{h - 2 * ry} a{w / 2},{ry} 0 0,0 {w},0 v{-(h - 2 * ry)}" '
               f'fill="{f}" stroke="{s}" stroke-width="1.6"/>')
    out.append(f'<ellipse cx="{x + w / 2}" cy="{y + ry}" rx="{w / 2}" ry="{ry}" fill="{f}" stroke="{s}" '
               f'stroke-width="1.6"/>')
    top = y + h / 2 - (len(sub) * 18) / 2 + 10
    lines(x + w / 2, top, title, sub)
    return (x, y, w, h)


def head(tip, prev, color):
    """A filled arrowhead at tip, pointing away from prev (drawn as a shape, so every renderer shows it)."""
    (x, y), (px, py) = tip, prev
    dx, dy = x - px, y - py
    n = (dx * dx + dy * dy) ** 0.5 or 1
    ux, uy = dx / n, dy / n
    bx, by = x - ux * 11, y - uy * 11
    out.append(f'<path d="M{x},{y} L{bx - uy * 5.5},{by + ux * 5.5} L{bx + uy * 5.5},{by - ux * 5.5} z" fill="{color}"/>')


def arrow(points, label=None, at=None, color=LINE, both=False, tip=True):
    d = "M" + " L".join(f"{px},{py}" for px, py in points)
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
    if tip:
        head(points[-1], points[-2], color)
    if both:
        head(points[0], points[1], color)
    if label:
        lx, ly = at or ((points[0][0] + points[-1][0]) / 2, (points[0][1] + points[-1][1]) / 2 - 8)
        for i, s in enumerate(label.split("\n")):
            text(lx, ly + i * 15, s, 12, 400, MUTED)


def lane(y, h, label):
    out.append(f'<rect x="20" y="{y}" width="{W - 40}" height="{h}" rx="16" fill="none" stroke="#e4e4e7" '
               f'stroke-width="1.5"/>')
    text(40, y + 28, label, 15, "bold", "#4f46e5", "start")


out.append(f'<rect width="{W}" height="{H}" fill="white"/>')
text(40, 52, "Multimodal RAG system: architecture", 26, "bold", INK, "start")
text(40, 78, "Ask questions about text, PDF, Word and image files; answers cite file, page and chunk.",
     15, "normal", MUTED, "start")

# ---- ingestion lane
lane(100, 420, "1  Ingestion: once per uploaded file")
ui = box(40, 160, 200, 80, "Streamlit UI", ["upload a file"])
up = box(290, 150, 230, 100, "upload.py", ["type + size checks", "sha256 dedupe", "files row: queued"])
kf = box(570, 160, 210, 80, "Kafka", ["topic file-upload"], STORE)
wk = box(830, 150, 220, 100, "Worker", ["detect type (magic bytes)", "status: processing → done"])
mn = cylinder(570, 300, 210, 100, "MinIO", ["bucket uploads", "(the original file)"])
arrow([(240, 200), (288, 200)])
arrow([(520, 200), (568, 200)], "event")
arrow([(780, 200), (828, 200)])
arrow([(405, 250), (405, 350), (568, 350)], "store file", (470, 342))
arrow([(780, 350), (940, 350), (940, 252)], "download", (865, 342))

bx, bw, bh = 1120, 440, 64
branches = [
    ("Text, PDF, Word", ["extract text (PDF page by page) → sentence chunks"], OWN),
    ("Scanned PDF pages", ["Gemini OCR, 5 pages per call"], GEM),
    ("Pictures inside PDF / Word", ["Gemini description of charts and diagrams"], GEM),
    ("Image files", ["Gemini caption + any text in the image"], GEM),
]
for i, (t, s, st) in enumerate(branches):
    y = 135 + i * 78
    box(bx, y, bw, bh, t, s, st)
    arrow([(1050, 200), (1085, 200), (1085, y + bh / 2), (bx - 2, y + bh / 2)])
emb = box(830, 440, 220, 64, "MiniLM embeddings", ["all-MiniLM-L6-v2, 384 numbers"])
cx = bx + bw + 12  # collector line right of the four branches: every branch's text goes to MiniLM
for i in range(4):
    y = 135 + i * 78 + bh / 2
    arrow([(bx + bw, y), (cx, y)], tip=False)
arrow([(cx, 135 + bh / 2), (cx, 472), (1052, 472)], "text chunks", (1300, 465))

# ---- storage shared by both lanes
pg = cylinder(330, 535, 470, 125, "Postgres + pgvector",
              ["files: status, errors, timings, collection",
               "chunks: text, page, vector(384), full-text index"])
arrow([(830, 472), (565, 472), (565, 533)], "store chunks", (700, 464))

# ---- question lane
lane(690, 340, "2  Question: every time someone asks")
q = box(40, 760, 200, 80, "Streamlit UI", ["question (+ previous one)"])
qe = box(290, 760, 200, 80, "Embed question", ["MiniLM"])
hs = box(540, 745, 250, 110, "Hybrid search", ["pgvector: 20 nearest", "full-text: 20 best keyword hits",
                                                "weighted fusion → top 5"])
rc = box(840, 760, 190, 80, "Relevant?", ["close chunk or all keywords"])
gm = box(1080, 760, 200, 80, "Gemini answer", ["only from the 5 sources,", "streamed, with [n] citations"], GEM)
cc = box(1330, 760, 230, 80, "Citation check", ["drop invalid [n], flag weak ones"])
nf = box(840, 885, 190, 64, "“Not in your documents”", ["no Gemini call"], STORE)
arrow([(240, 800), (288, 800)])
arrow([(490, 800), (538, 800)])
arrow([(665, 743), (665, 662)], "search", (705, 708), both=True)
arrow([(790, 800), (838, 800)])
arrow([(1030, 800), (1078, 800)], "yes")
arrow([(1280, 800), (1328, 800)])
arrow([(935, 840), (935, 883)], "no", (955, 866))
arrow([(1445, 840), (1445, 1000), (140, 1000), (140, 842)], "answer + source chips (file, page, chunk) and timings",
      (800, 992))

# ---- legend
lx, ly = 1120, 545
text(lx, ly, "Legend", 14, "bold", INK, "start")
for i, (style, label) in enumerate([(OWN, "our Python code"), (GEM, "a Gemini call (Google, free tier)"),
                                    (STORE, "storage / queue (Docker services)")]):
    y = ly + 16 + i * 30
    out.append(f'<rect x="{lx}" y="{y}" width="28" height="18" rx="5" fill="{style[0]}" stroke="{style[1]}" '
               f'stroke-width="1.6"/>')
    text(lx + 40, y + 14, label, 13, "normal", MUTED, "start")
text(lx, ly + 120, "All services start with: docker compose up --build", 13, "normal", MUTED, "start")

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="{FONT}">' + "".join(out) + "</svg>")
path = os.path.join(ROOT, "docs", "architecture.svg")
with open(path, "w") as f:
    f.write(svg)
print("wrote", os.path.relpath(path, ROOT))
