# Makes two samples whose key facts are only in a picture, to test describing images inside documents:
#   samples/library_report.pdf  : 1 typed page + a bar chart (books borrowed per month)
#   samples/print_shop_process.docx : a short Word document + a process diagram (steps, paper, times)
# Both describe made-up example organisations; the text is written for this project.
#   .venv/bin/python -m scripts.make_figure_samples
import os
import sys
import textwrap

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from fixtures import make_docx, make_pdf  # noqa: E402

BOOKS = [("Jan", 320), ("Feb", 410), ("Mar", 560), ("Apr", 380), ("May", 290), ("Jun", 150)]
STEPS = [
    "Order received\n(email or website)",
    "File checked by a\ndesigner in 4 hours",
    "Printed on\n300 gsm card",
    "Trimmed, then\npacked in boxes",
    "Sent by courier\nin 2 working days",
]


def font(size):
    return ImageFont.load_default(size=size)


def bar_chart():
    img = Image.new("RGB", (1000, 640), "white")
    d = ImageDraw.Draw(img)
    d.text((500, 40), "Books borrowed per month, January-June 2025", fill="black", font=font(30), anchor="mm")
    left, bottom, top = 110, 560, 110
    d.line((left, top, left, bottom), fill="black", width=2)
    d.line((left, bottom, 960, bottom), fill="black", width=2)
    for v in range(0, 601, 100):
        y = bottom - (bottom - top) * v / 600
        d.line((left - 8, y, left, y), fill="black", width=2)
        d.text((left - 14, y), str(v), fill="black", font=font(20), anchor="rm")
    for i, (month, n) in enumerate(BOOKS):
        x = left + 40 + i * 140
        y = bottom - (bottom - top) * n / 600
        d.rectangle((x, y, x + 90, bottom), fill="#4f46e5")
        d.text((x + 45, y - 8), str(n), fill="black", font=font(22), anchor="mb")
        d.text((x + 45, bottom + 14), month, fill="black", font=font(22), anchor="mt")
    d.text((left, top - 22), "Books", fill="black", font=font(20), anchor="mm")
    return img


def process_diagram():
    img = Image.new("RGB", (1400, 420), "white")
    d = ImageDraw.Draw(img)
    d.text((700, 45), "How an order is handled", fill="black", font=font(32), anchor="mm")
    w, gap, top = 230, 52, 140
    for i, step in enumerate(STEPS):
        x = 30 + i * (w + gap)
        d.rounded_rectangle((x, top, x + w, top + 170), radius=18, outline="#4f46e5", width=4, fill="#eef2ff")
        d.text((x + w / 2, top + 30), str(i + 1), fill="#4f46e5", font=font(30), anchor="mm")
        d.multiline_text((x + w / 2, top + 105), step, fill="black", font=font(22), anchor="mm", align="center")
        if i < len(STEPS) - 1:
            ax = x + w + 6
            d.line((ax, top + 85, ax + gap - 14, top + 85), fill="black", width=4)
            d.polygon([(ax + gap - 12, top + 85), (ax + gap - 26, top + 76), (ax + gap - 26, top + 94)], fill="black")
    return img


def main():
    report = "\n".join(textwrap.wrap(
        "Greenfield School Library - Report for the first half of 2025 (example document). The library is open "
        "on school days from 8 am to 5 pm and has about 12,000 books, 20 reading desks and 6 computers for "
        "students. Two librarians run it, with help from student volunteers during lunch breaks. Students can "
        "borrow up to three books at a time for two weeks. The chart below shows how many books students "
        "borrowed in each month from January to June.", 85))
    pdf = make_pdf([report], images={0: [bar_chart()]})
    with open(os.path.join(ROOT, "samples", "library_report.pdf"), "wb") as f:
        f.write(pdf)

    docx = make_docx(
        [
            "Northgate Print Shop - Order handling (example document)",
            "Northgate Print Shop prints business cards, posters and flyers for local customers. Every order goes "
            "through the same five steps, from the moment it arrives until it reaches the customer. New staff "
            "should learn these steps in their first week; the diagram below shows them in order.",
            "Customers get an email with a tracking link when their order leaves the shop.",
        ],
        images=[process_diagram()],
    )
    with open(os.path.join(ROOT, "samples", "print_shop_process.docx"), "wb") as f:
        f.write(docx)
    print("wrote samples/library_report.pdf and samples/print_shop_process.docx")


if __name__ == "__main__":
    main()
