# Makes samples/bicycle_history_scan.pdf: a 2-page PDF that is only pictures of typed pages (no text layer),
# slightly tilted and grainy like a real scan, to test OCR. The text is written for this project.
#   .venv/bin/python -m scripts.make_scanned_sample
import os
import random
import textwrap

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "samples", "bicycle_history_scan.pdf")

PAGES = [
    (
        "A Short History of the Bicycle",
        [
            "The first two-wheeled riding machine was built by Karl Drais in Mannheim, Germany, in 1817. "
            "His running machine, later called the draisine, had no pedals: the rider sat on a wooden frame "
            "and pushed along the ground with both feet.",
            "In the 1860s French makers, among them Pierre Michaux, fixed pedals and cranks directly to the "
            "front wheel. These velocipedes were heavy and rode on iron tyres, which earned them the "
            "nickname boneshakers.",
            "To go faster with pedals on the front wheel, that wheel had to be larger. In the 1870s this led "
            "to the high-wheeler, known in Britain as the penny-farthing, whose front wheel could be about "
            "1.5 metres across. It was fast but dangerous, because a rider sat high up and could be thrown "
            "forward over the handlebars.",
        ],
    ),
    (
        "The Safety Bicycle",
        [
            "In 1885 John Kemp Starley of Coventry built the Rover safety bicycle. It had two wheels of "
            "similar size and a chain that drove the rear wheel, so the rider sat low and could reach the "
            "ground. This diamond-frame layout is still the basic shape of most bicycles today.",
            "In 1888 the Scottish inventor John Boyd Dunlop developed a practical pneumatic tyre, filled "
            "with air, which made riding far more comfortable than solid rubber.",
            "Together these inventions started the bicycle boom of the 1890s. Cheap, light bicycles gave "
            "millions of people, and many women in particular, a new freedom to travel on their own.",
        ],
    ),
]


def page_image(title, paragraphs, rng):
    img = Image.new("L", (1275, 1650), 250)  # A4-ish at 150 dpi, off-white paper
    draw = ImageDraw.Draw(img)
    title_font = ImageFont.load_default(size=44)
    font = ImageFont.load_default(size=30)
    y = 150
    draw.text((140, y), title, fill=25, font=title_font)
    y += 110
    for para in paragraphs:
        for line in textwrap.wrap(para, 62):
            draw.text((140, y), line, fill=30, font=font)
            y += 44
        y += 30
    # make it look scanned: grain, a slight blur and a small tilt
    noise = Image.effect_noise(img.size, 12)
    img = Image.blend(img, noise, 0.08).filter(ImageFilter.GaussianBlur(0.6))
    return img.rotate(rng.uniform(-1.2, 1.2), fillcolor=235, resample=Image.BICUBIC).convert("RGB")


def main():
    rng = random.Random(7)
    images = [page_image(t, p, rng) for t, p in PAGES]
    images[0].save(OUT, "PDF", save_all=True, append_images=images[1:], resolution=150)
    print(f"wrote {os.path.relpath(OUT, ROOT)} ({os.path.getsize(OUT) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
