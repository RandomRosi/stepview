"""Generates the StepDaddy app icon (isometric cube) as icon.png and icon.ico.

Run:  python assets/make_icon.py
"""
import math
from pathlib import Path
from PIL import Image, ImageDraw

SS = 1024  # supersampled canvas
OUT = Path(__file__).resolve().parent


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


def gradient_poly(img, poly, c0, c1, p0, p1):
    """Fill polygon with a linear gradient from point p0 (c0) to p1 (c1)."""
    w, h = img.size
    grad = Image.new("RGBA", (w, h))
    gd = ImageDraw.Draw(grad)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L2 = dx * dx + dy * dy
    # draw gradient as many thin bands perpendicular to the direction
    steps = 256
    L = math.sqrt(L2)
    nx, ny = dx / L, dy / L
    px, py = -ny, nx
    for i in range(steps):
        t0, t1 = i / steps, (i + 1) / steps
        a = (p0[0] + dx * t0, p0[1] + dy * t0)
        b = (p0[0] + dx * t1, p0[1] + dy * t1)
        big = 4000
        band = [
            (a[0] + px * big, a[1] + py * big),
            (b[0] + px * big, b[1] + py * big),
            (b[0] - px * big, b[1] - py * big),
            (a[0] - px * big, a[1] - py * big),
        ]
        gd.polygon(band, fill=lerp(c0, c1, (t0 + t1) / 2))
    # extend beyond ends
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    img.paste(grad, (0, 0), mask)


def make():
    img = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    cx, cy = SS / 2, SS / 2 + 10
    s = SS * 0.44  # cube "radius"
    c30 = math.cos(math.radians(30))
    top = (cx, cy - s)
    ul = (cx - s * c30, cy - s / 2)
    ur = (cx + s * c30, cy - s / 2)
    mid = (cx, cy)
    ll = (cx - s * c30, cy + s / 2)
    lr = (cx + s * c30, cy + s / 2)
    bot = (cx, cy + s)

    outline = (24, 30, 42, 255)
    ow = SS * 0.028  # outline width

    # silhouette with rounded corners (outline)
    hexagon = [top, ur, lr, bot, ll, ul]
    d.polygon(hexagon, fill=outline)
    for i in range(6):
        a, b = hexagon[i], hexagon[(i + 1) % 6]
        d.line([a, b], fill=outline, width=int(ow * 2))
        r = ow
        d.ellipse([a[0] - r, a[1] - r, a[0] + r, a[1] + r], fill=outline)

    # faces (slightly inset so the inner edges read as dark lines)
    def inset(poly, k):
        gx = sum(p[0] for p in poly) / len(poly)
        gy = sum(p[1] for p in poly) / len(poly)
        out = []
        for p in poly:
            vx, vy = p[0] - gx, p[1] - gy
            ln = math.hypot(vx, vy)
            out.append((p[0] - vx / ln * k, p[1] - vy / ln * k))
        return out

    k = ow * 0.75
    top_face = inset([top, ur, mid, ul], k)
    left_face = inset([ul, mid, bot, ll], k)
    right_face = inset([mid, ur, lr, bot], k)

    gradient_poly(img, top_face, (255, 196, 110, 255), (242, 128, 40, 255), top, mid)
    gradient_poly(img, left_face, (118, 160, 222, 255), (70, 112, 182, 255), ul, bot)
    gradient_poly(img, right_face, (66, 102, 166, 255), (38, 64, 116, 255), ur, bot)

    # soft highlight along the top-front edges
    hl = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hl)
    hw = int(SS * 0.014)
    e = inset([top, ur, mid, ul], k + hw * 1.2)
    hd.line([e[3], e[0], e[1]], fill=(255, 245, 225, 150), width=hw, joint="curve")
    img = Image.alpha_composite(img, hl)

    sizes = [256, 128, 64, 48, 32, 24, 16]
    big = img.resize((256, 256), Image.LANCZOS)
    big.save(OUT / "icon.png")
    big.save(OUT / "icon.ico", sizes=[(n, n) for n in sizes])
    # preview sheet
    sheet = Image.new("RGBA", (256 + 128 + 64 + 32 + 16 + 60, 256), (40, 42, 48, 255))
    x = 10
    for n in [256, 128, 64, 32, 16]:
        sheet.paste(img.resize((n, n), Image.LANCZOS), (x, (256 - n) // 2), img.resize((n, n), Image.LANCZOS))
        x += n + 10
    sheet.save(OUT / "icon_preview.png")


if __name__ == "__main__":
    make()
    print("wrote", OUT / "icon.ico")
