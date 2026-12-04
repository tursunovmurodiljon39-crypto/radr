"""Generate synthetic car photos with Uzbek-style plates for quick testing."""
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT = Path(__file__).parent / "data" / "sample_images"
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]


def font(size):
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make(text_parts, body, name, seed):
    rnd = random.Random(seed)
    W, H = 1280, 800
    img = Image.new("RGB", (W, H), (150, 170, 190))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 520, W, H], fill=(70, 70, 75))                       # road
    d.rounded_rectangle([140, 230, 1140, 640], 60, fill=body)             # car body
    d.polygon([(300, 230), (400, 110), (880, 110), (980, 230)], fill=body)
    d.polygon([(330, 225), (415, 130), (860, 130), (950, 225)], fill=(60, 80, 100))  # glass
    for cx in (260, 1020):
        d.ellipse([cx - 70, 560, cx + 70, 700], fill=(20, 20, 20))
    for cx in (210, 1070):
        d.rounded_rectangle([cx - 40, 330, cx + 40, 380], 12, fill=(250, 245, 200))  # lights
    d.rounded_rectangle([200, 520, 1080, 600], 20, fill=(40, 40, 45))      # bumper
    # plate
    pw, ph = 460, 100
    px, py = (W - pw) // 2, 430
    d.rounded_rectangle([px, py, px + pw, py + ph], 6, fill=(250, 250, 250), outline=(0, 0, 0), width=3)
    d.rectangle([px + 4, py + 4, px + 56, py + ph - 4], fill=(30, 70, 160))
    d.text((px + 12, py + 36), "UZ", font=font(26), fill="white")
    size = 70
    while d.textlength(text_parts, font=font(size)) > pw - 80 and size > 20:
        size -= 2                                  # shrink until text fits the plate
    f = font(size)
    d.text((px + 66, py + ph // 2), text_parts, font=f, fill=(10, 10, 10), anchor="lm")
    arr = np.array(img).astype(np.int16)
    arr += np.random.default_rng(seed).normal(0, 6, arr.shape).astype(np.int16)  # noise
    out = Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(0.8))
    out.save(OUT / name, quality=92)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    samples = [("01 A 123 AA", (200, 30, 30)), ("01 777 ABC", (230, 230, 235)),
               ("30 B 456 CD", (30, 60, 120)), ("40 321 XYZ", (40, 40, 40)),
               ("10 K 907 MN", (190, 190, 60))]
    for i, (t, c) in enumerate(samples, 1):
        make(t, c, f"sample_{i}_{t.replace(' ', '')}.jpg", i)
    print("done", len(samples))
