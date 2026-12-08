# Turn a file's bytes into pieces to embed: [{"content": str, "page": int | None}, ...]
# Raises ValueError with a readable message when a file has no usable content.
import io
import re
import time
import xml.etree.ElementTree as ET
import zipfile

from common import (
    DOC_IMAGE_MIN_AREA, DOC_IMAGE_MIN_SIDE, IMAGES_PER_CALL, MAX_DOC_IMAGES, MAX_IMAGE_MEGAPIXELS, MAX_OCR_PAGES,
    MAX_PDF_PAGES, OCR_MIN_WORDS, OCR_PAGES_PER_CALL, MissingMarkers, chunk_text,
)

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R_EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
RELS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
GEMINI_IMAGE_SIDE = 1600  # bigger images are scaled down before they are sent


# ---------------- images inside documents ----------------

def worth_describing(width, height):
    """Big enough to be a figure (not an icon, logo or bullet), small enough to decode safely."""
    return (min(width, height) >= DOC_IMAGE_MIN_SIDE and width * height >= DOC_IMAGE_MIN_AREA
            and width * height <= MAX_IMAGE_MEGAPIXELS * 1_000_000)


def for_gemini(img, jpeg_bytes=None):
    """(bytes, mime type) for Gemini from a PIL image: JPEGs are sent as they are, the rest as PNG."""
    if jpeg_bytes and img.mode in ("RGB", "L") and max(img.size) <= GEMINI_IMAGE_SIDE:
        return jpeg_bytes, "image/jpeg"
    img = img.convert("RGBA" if "A" in img.getbands() or "transparency" in img.info else "RGB")
    img.thumbnail((GEMINI_IMAGE_SIDE, GEMINI_IMAGE_SIDE))
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue(), "image/png"


def pdf_image_objects(obj, depth=0, seen=None):
    """Image XObjects used on a PDF page (also inside form XObjects), without decoding them."""
    seen = set() if seen is None else seen
    try:
        xobjects = obj.get("/Resources", {}).get_object().get("/XObject", {}).get_object()
    except AttributeError:
        return
    for ref in xobjects.values():
        x = ref.get_object()
        key = id(x) if x.indirect_reference is None else (x.indirect_reference.idnum, x.indirect_reference.generation)
        if key in seen:
            continue
        seen.add(key)
        if x.get("/Subtype") == "/Image":
            yield x
        elif x.get("/Subtype") == "/Form" and depth < 3:
            yield from pdf_image_objects(x, depth + 1, seen)


def pdf_figures(page):
    """The image objects on a PDF page worth describing (size read from the PDF, nothing decoded)."""
    for x in pdf_image_objects(page):
        if not x.get("/ImageMask") and worth_describing(int(x.get("/Width", 0)), int(x.get("/Height", 0))):
            yield x


def pdf_page_images(page):
    """[(bytes, mime)] for the images on a PDF page worth describing; ones that can't be decoded are skipped."""
    from pypdf.generic._image_xobject import _xobj_to_image  # pypdf's own decoder (pinned pypdf version)

    images = []
    for x in pdf_figures(page):
        try:
            ext, data, img = _xobj_to_image(x)
            images.append(for_gemini(img, data if ext == ".jpg" else None))
        except Exception:
            continue
    return images


def docx_images(z):
    """[(bytes, mime)] for the images in a .docx (zip), in document order, worth describing."""
    from PIL import Image

    try:
        rels = ET.fromstring(z.read("word/_rels/document.xml.rels"))
    except KeyError:
        return []
    targets = {r.get("Id"): r.get("Target") for r in rels.iter(f"{RELS}Relationship")
               if r.get("TargetMode") != "External"}
    order = [e.get(R_EMBED) for e in ET.fromstring(z.read("word/document.xml")).iter() if e.get(R_EMBED)]
    images = []
    for rid in dict.fromkeys(order):  # each image once, in order of first use
        target = targets.get(rid)
        if not target:
            continue
        name = target.lstrip("/") if target.startswith("/") else f"word/{target}"
        try:
            data = z.read(name)
            img = Image.open(io.BytesIO(data))  # reads the header only
            if not worth_describing(*img.size):
                continue
            img.load()
            images.append(for_gemini(img, data if img.format == "JPEG" else None))
        except Exception:  # missing part, or a format Pillow can't open (EMF/WMF drawings)
            continue
    return images


def image_pieces(found, describe, pause=0):
    """Gemini descriptions as pieces. found: [(page or None, (bytes, mime))]. The same image twice (a logo on
    every page) is described once; only the first MAX_DOC_IMAGES are described."""
    import hashlib

    unique, seen = [], set()
    for page, (data, mime) in found:
        digest = hashlib.sha256(data).digest()
        if digest not in seen:
            seen.add(digest)
            unique.append((page, (data, mime)))
    if len(unique) > MAX_DOC_IMAGES:
        print(f"   {len(unique)} images, describing the first {MAX_DOC_IMAGES} (MAX_DOC_IMAGES)")
        unique = unique[:MAX_DOC_IMAGES]
    pieces = []
    for start in range(0, len(unique), IMAGES_PER_CALL):
        if start and pause:
            time.sleep(pause)
        batch = unique[start:start + IMAGES_PER_CALL]
        for n, ((page, _), text) in enumerate(zip(batch, describe([img for _, img in batch])), start + 1):
            text = " ".join(text.split())
            if text:
                where = f"on page {page}" if page else f"{n} in the document"
                # "Figure", not "Image": the word "image" in every chunk made keyword search match
                # "which image shows ..." questions to document figures instead of uploaded images
                pieces.append({"content": f"Figure {where}: {text}", "page": page, "image": True})
    return pieces


def merge_by_page(text_pieces_, extra):
    """Text pieces and image pieces in page order (images after the text of their page)."""
    if not extra:
        return text_pieces_
    key = lambda p: p["page"] or 0  # noqa: E731
    return sorted(text_pieces_ + extra, key=key)  # sorted() is stable: text stays before images per page


# a line that is only one of these headings starts the end matter (Wikipedia-style articles, papers)
END_MATTER = re.compile(
    r"\s*(see also|references|notes|footnotes|citations|bibliography|works cited|sources|general sources"
    r"|external links|further reading)\s*",
    re.IGNORECASE,
)


def strip_end_matter(pages):
    """Drop everything from the first end-matter heading on ("See also", "References", ...), across pages.
    The heading only counts after the first third of the words, so a table of contents or an early
    "Notes" section is kept. Lists of links and citations are noise for search (they match many questions)."""
    total = sum(len(p.split()) for p in pages)
    seen = 0
    for i, page in enumerate(pages):
        lines = page.splitlines()
        for j, line in enumerate(lines):
            if END_MATTER.fullmatch(line) and seen >= total / 3:
                return pages[:i] + ["\n".join(lines[:j])]
            seen += len(line.split())
    return pages


def text_pieces(text, page=None):
    return [{"content": c, "page": page} for c in chunk_text(text)]


def from_text(data):
    pieces = text_pieces(strip_end_matter([data.decode("utf-8")])[0])
    if not pieces:
        raise ValueError("no text found in file")
    return pieces


def has_images(page):
    try:
        return len(page.images) > 0
    except Exception:  # unusual image objects: let OCR have a look
        return True


def needs_ocr(text, page):
    """A page with (almost) no extractable text but an image on it: most likely a scan."""
    return len(text.split()) < OCR_MIN_WORDS and has_images(page)


OCR_MAX_BATCH_BYTES = 15_000_000  # Gemini takes inline requests up to ~20 MB


def ocr_batches(reader, indexes):
    """Small PDFs of up to OCR_PAGES_PER_CALL pages (a single page when they're big): [(page indexes, bytes)]."""
    from pypdf import PdfWriter

    def pdf_of(idxs):
        writer = PdfWriter()
        for i in idxs:
            writer.add_page(reader.pages[i])
        out = io.BytesIO()
        writer.write(out)
        return out.getvalue()

    for start in range(0, len(indexes), OCR_PAGES_PER_CALL):
        batch = indexes[start:start + OCR_PAGES_PER_CALL]
        data = pdf_of(batch)
        if len(data) > OCR_MAX_BATCH_BYTES and len(batch) > 1:
            yield from (([i], pdf_of([i])) for i in batch)
        else:
            yield batch, data


def ocr_pages(reader, scanned, ocr, pause=0):
    """{page index: text} for the scanned pages, read by ocr() a few pages per call."""
    if len(scanned) > MAX_OCR_PAGES:
        raise ValueError(f"PDF has {len(scanned)} scanned pages, the OCR limit is {MAX_OCR_PAGES}")
    texts = {}
    for n, (batch, pdf) in enumerate(ocr_batches(reader, scanned)):
        if n and pause:
            time.sleep(pause)
        try:
            texts.update(zip(batch, ocr(pdf, len(batch))))
        except MissingMarkers:
            if len(batch) == 1:
                raise
            # Gemini sometimes drops the page markers: read these pages one at a time instead
            for i in batch:
                if pause:
                    time.sleep(pause)
                texts[i] = ocr(next(ocr_batches(reader, [i]))[1], 1)[0]
    return texts


def from_pdf(data, ocr=None, describe=None, pause=0):
    """One set of chunks per page, so every chunk knows its page number (chunks never span pages).
    ocr: function(pdf bytes, page count) -> page texts, used for scanned pages (no text layer);
    None = OCR off, scanned pages are skipped. describe: function([(bytes, mime)]) -> descriptions, for
    images on the other pages (charts, photos); None = off. pause: seconds between Gemini calls (free tier)."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    scanned = []
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("PDF is password-protected")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"PDF has {len(reader.pages)} pages, the limit is {MAX_PDF_PAGES}")
        texts = [page.extract_text() or "" for page in reader.pages]
        scanned = [i for i, (text, page) in enumerate(zip(texts, reader.pages)) if needs_ocr(text, page)]
        if scanned and ocr:
            for i, text in ocr_pages(reader, scanned, ocr, pause).items():
                texts[i] = text
        pages = strip_end_matter(texts)
        pieces = []
        for number, text in enumerate(pages, start=1):
            # PDF lines are just where the text wrapped, so join them before splitting into sentences
            for piece in text_pieces(" ".join(text.split()), page=number):
                piece["ocr"] = ocr is not None and number - 1 in scanned
                pieces.append(piece)
        if describe:
            # images on scanned pages are the scans themselves; pages cut as end matter are skipped too
            found = [(i + 1, img) for i in range(len(pages)) if i not in scanned
                     for img in pdf_page_images(reader.pages[i])]
            pieces = merge_by_page(pieces, image_pieces(found, describe, pause))
    except PdfReadError as e:
        raise ValueError(f"could not read PDF ({e})")
    if not pieces:
        if scanned and not ocr:
            raise ValueError("no text found in PDF: it looks scanned and OCR is off (set OCR=on)")
        raise ValueError("no text found in PDF" + (" (OCR found no readable text either)" if scanned else ""))
    return pieces


def docx_text(data):
    """Paragraph text of a .docx (body paragraphs and table cells, in document order)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    paragraphs = []
    for p in root.iter(f"{W}p"):
        parts = []
        for node in p.iter():
            if node.tag == f"{W}t" and node.text:
                parts.append(node.text)
            elif node.tag in (f"{W}tab", f"{W}br"):
                parts.append(" ")
        line = "".join(parts).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def from_docx(data, describe=None, pause=0):
    """describe: function([(bytes, mime)]) -> descriptions, for the images in the document; None = off.
    Image pieces have no page (Word has no fixed pages) and come after the text."""
    try:
        pieces = text_pieces(strip_end_matter([docx_text(data)])[0])
        if describe:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                pieces += image_pieces([(None, img) for img in docx_images(z)], describe, pause)
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as e:
        raise ValueError(f"could not read Word file ({e})")
    if not pieces:
        raise ValueError("no text found in Word file")
    return pieces


def gemini_work(kind, data):
    """(scanned pages, images to describe) in a PDF or Word file, counted without calling Gemini or
    decoding images (used by reindex.py to avoid surprise Gemini calls)."""
    if kind == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        scanned, images = 0, set()
        for page in reader.pages:
            if needs_ocr(page.extract_text() or "", page):
                scanned += 1
                continue
            for x in pdf_figures(page):
                ref = x.indirect_reference
                images.add((ref.idnum, ref.generation) if ref else id(x))
        return scanned, min(len(images), MAX_DOC_IMAGES)
    if kind == "docx":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return 0, min(len(docx_images(z)), MAX_DOC_IMAGES)
    return 0, 0
