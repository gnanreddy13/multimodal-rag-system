# Small test files built in memory, so tests don't depend on the sample files.
import io
import zipfile


def _jpeg(img):
    out = io.BytesIO()
    img.convert("RGB").save(out, "JPEG", quality=90)
    return out.getvalue()


def make_pdf(pages, images=None):
    """A minimal valid PDF with one page per string (Helvetica text; "\n" starts a new line).
    images: {page index: [PIL images]}, drawn as JPEGs below the text."""
    images = images or {}
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", None, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for n, text in enumerate(pages):
        xobjects, draw = [], ""
        y = 80
        for k, img in enumerate(images.get(n, [])):
            data = _jpeg(img)
            w, h = img.size
            objs.append(
                f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB "
                f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(data)} >>\nstream\n".encode()
                + data + b"\nendstream"
            )
            xobjects.append(f"/Im{k} {len(objs)} 0 R")
            scale = min(468 / w, 300 / h)
            draw += f" q {w * scale:.1f} 0 0 {h * scale:.1f} 72 {y} cm /Im{k} Do Q"
            y += h * scale + 20
        lines = []
        for line in text.split("\n"):
            safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            lines.append(f"({safe}) Tj")
        stream = (f"BT /F1 12 Tf 15 TL 72 720 Td {' T* '.join(lines)} ET" + draw).encode("latin-1")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
        content_id = len(objs)
        xo = f" /XObject << {' '.join(xobjects)} >>" if xobjects else ""
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >>{xo} >> /Contents {content_id} 0 R >>".encode()
        )
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


DOCX_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)


def _docx_picture(n, rid, width, height):
    cx, cy = 5486400, int(5486400 * height / width)  # 6 inches wide, in EMU
    return (
        f'<w:p><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{n}" name="Picture {n}"/><a:graphic><a:graphicData '
        f'uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr>'
        f'<pic:cNvPr id="{n}" name="image{n}.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill>'
        f'<a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm>'
        f'<a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        f"</pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    )


def make_docx(paragraphs, table_cells=(), images=()):
    """A minimal .docx (opens in Word) with the given paragraphs, an optional one-row table and
    optional PIL images (as PNG pictures after the text)."""
    from xml.sax.saxutils import escape

    def para(t):
        return f"<w:p><w:r><w:t>{escape(t)}</w:t></w:r></w:p>"

    body = "".join(para(p) for p in paragraphs)
    if table_cells:
        body += "<w:tbl><w:tr>" + "".join(f"<w:tc>{para(c)}</w:tc>" for c in table_cells) + "</w:tr></w:tbl>"
    rels, media = [], []
    for n, img in enumerate(images, start=1):
        out = io.BytesIO()
        img.save(out, "PNG")
        media.append((f"word/media/image{n}.png", out.getvalue()))
        rels.append(f'<Relationship Id="rId{n}" '
                    f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                    f'Target="media/image{n}.png"/>')
        body += _docx_picture(n, f"rId{n}", *img.size)
    doc = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {DOCX_NS}><w:body>{body}</w:body></w:document>'
    pkg = "http://schemas.openxmlformats.org/package/2006"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   f'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="{pkg}/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Default Extension="png" ContentType="image/png"/>'
                   '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-'
                   'officedocument.wordprocessingml.document.main+xml"/></Types>')
        z.writestr("_rels/.rels",
                   f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{pkg}/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                   'relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr("word/document.xml", doc)
        z.writestr("word/_rels/document.xml.rels",
                   f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{pkg}/relationships">'
                   + "".join(rels) + "</Relationships>")
        for name, data in media:
            z.writestr(name, data)
    return out.getvalue()


def make_gif():
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(out, "GIF")
    return out.getvalue()


def make_webp():
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 0, 255)).save(out, "WEBP")
    return out.getvalue()


def make_scanned_pdf(pages, size=(850, 1100)):
    """A PDF whose pages are only pictures of text (no text layer), like a scanner makes.
    pages: list of strings, one per page ('' = a picture with no text)."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=26)
    images = []
    for text in pages:
        img = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(img)
        y = 80
        for line in text.split("\n"):
            draw.text((70, y), line, fill="black", font=font)
            y += 40
        images.append(img)
    out = io.BytesIO()
    images[0].save(out, "PDF", save_all=True, append_images=images[1:], resolution=100)
    return out.getvalue()
