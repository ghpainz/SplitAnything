"""Draw web/icon.ico (same picture as icon.svg). Needs Pillow; only for development."""
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024
im = Image.new("RGBA", (S, S))
d = ImageDraw.Draw(im)
grad = Image.new("RGBA", (S, S))
for y in range(S):
    t = y / S
    ImageDraw.Draw(grad).line([(0, y), (S, y)], tuple(int(a + (b - a) * t) for a, b in zip((43, 35, 87), (12, 10, 34))) + (255,))
mask = Image.new("L", (S, S))
ImageDraw.Draw(mask).rounded_rectangle((0, 0, S - 1, S - 1), 240, fill=255)
im.paste(grad, mask=mask)
for color, end in (("#ff4575", 12), ("#ffbd2e", 20), ("#38db75", 28), ("#29ccea", 36), ("#1a85ff", 44), ("#6b5cff", 52)):
    pts = []
    for i in range(400):
        t = i / 399
        x = (1 - t) ** 3 * 9 + 3 * (1 - t) ** 2 * t * 24 + 3 * (1 - t) * t * t * 32 + t ** 3 * 55
        y = ((1 - t) ** 3 + 3 * (1 - t) ** 2 * t) * 32 + (3 * (1 - t) * t * t + t ** 3) * end
        pts.append((x * 16, y * 16))
    for x, y in pts:
        d.ellipse((x - 33, y - 33, x + 33, y + 33), fill=color)
im.save(Path(__file__).parents[1] / "splitanything/web/icon.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
