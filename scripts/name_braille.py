# name_braille.py  -  "Diego Ayala" drawn with braille dots, frame by frame
# numpy + Pillow only. Every frame: move the particles, splat them onto a
# grid of braille dots, colour them by heat.
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = sys.argv[1]                      # display font for the name
OUT = Path(sys.argv[2])                 # folder for the frames
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

W, ART_H, CODE_H = 800, 380, 0          # canvas: art only
BPM, FPS, BEATS = 125, 15, 10           # one loop = 10 beats
BEAT = 60 / BPM
LOOP = BEAT * BEATS
FRAMES = round(LOOP * FPS)

CW, CH = 7, 13                          # one braille cell in pixels
COLS, ROWS = W // CW, (ART_H - 40) // CH
DX, DY = COLS * 2, ROWS * 4             # the dot grid: 2 x 4 dots per cell
TAU = 2 * np.pi
rng = np.random.default_rng(4)

INK = np.array([[6, 4, 12], [44, 22, 92], [98, 56, 178], [158, 120, 232],
                [232, 40, 40], [255, 140, 30], [255, 222, 90]], float)
HEAT = np.array([0.0, 0.08, 0.15, 0.22, 0.55, 0.8, 1.0])


def smooth(x):
    # ease in and out, clipped to [0, 1]
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def name_mask():
    # render the name big on two lines, shrink it onto the dot grid
    font = ImageFont.truetype(FONT, 300)
    lines = ["DIEGO", "AYALA"]
    boxes = [font.getbbox(t) for t in lines]
    lw = max(b[2] - b[0] for b in boxes)
    lh = max(b[3] - b[1] for b in boxes)
    gap = int(lh * 0.35)
    im = Image.new("L", (lw + 40, 2 * lh + gap + 40))
    d = ImageDraw.Draw(im)
    for i, (t, b) in enumerate(zip(lines, boxes)):
        x = 20 + (lw - (b[2] - b[0])) // 2 - b[0]
        d.text((x, 20 + i * (lh + gap) - b[1]), t, font=font, fill=255)
    h = int(DY * 0.78)
    w = round(im.width * h / im.height)
    small = np.asarray(im.resize((w, h), Image.LANCZOS)) > 90
    ys, xs = np.nonzero(small)
    return xs + (DX - w) / 2, ys + (DY - h) / 2


TX, TY = name_mask()                    # where every particle wants to be
N = len(TX)
ZONE = np.zeros((DY, DX), bool)         # quiet area around the letters
ZONE[TY.astype(int), TX.astype(int)] = True
for _ in range(3):
    ZONE = ZONE | np.roll(ZONE, 1, 0) | np.roll(ZONE, -1, 0) | np.roll(ZONE, 1, 1) | np.roll(ZONE, -1, 1)
ang = rng.uniform(0, TAU, N)            # where it lives when the name is gone
rad = rng.uniform(0.55, 1.25, N) * DX * 0.5
SX = DX / 2 + np.cos(ang) * rad
SY = DY / 2 + np.sin(ang) * rad * 0.45
LAG = (TX / DX) * 0.12 + rng.uniform(0, 0.05, N)   # sweep left to right
SWIRL = rng.uniform(-1, 1, N)


def particles(t):
    # 0 -> 0.35 gather, hold until 0.72, then dissolve back out
    p = t / LOOP
    come = smooth((p - LAG) / 0.30)
    go = smooth((p - 0.72 - LAG * 0.6) / 0.22)
    k = come * (1 - go)
    twist = (1 - k) * SWIRL * 0.9      # loose particles curl as they travel
    x = SX + (TX - SX) * k
    y = SY + (TY - SY) * k
    cx, cy = x - DX / 2, y - DY / 2
    x = DX / 2 + cx * np.cos(twist) - cy * np.sin(twist)
    y = DY / 2 + cx * np.sin(twist) + cy * np.cos(twist)
    return x, y, k


def current(t):
    # background: wavy horizontal lines drifting sideways, like a slow signal
    gy, gx = np.mgrid[0:DY, 0:DX]
    ph = TAU * t / LOOP
    bend = 2.2 * np.sin(gx * 0.035 + ph) + 1.2 * np.sin(gx * 0.011 - gy * 0.04 - ph)
    line = np.abs(np.sin((gy + bend) * TAU / 7)) < 0.22
    glow = 0.5 + 0.5 * np.sin(gx * 0.02 - gy * 0.03 + 2 * ph)
    return line * (0.06 + 0.11 * glow)


def frame_heat(t):
    beat = (t / BEAT) % 1
    kick = 0.35 * np.exp(-beat * 6)              # every beat lands as a flash
    heat = current(t)
    x, y, k = particles(t)
    heat[ZONE] *= 1 - 0.95 * k.mean()     # lines step aside for the name
    ix, iy = np.round(x).astype(int), np.round(y).astype(int)
    ok = (ix >= 0) & (ix < DX) & (iy >= 0) & (iy < DY)
    top = (TY - TY.min()) / np.ptp(TY)              # yellow on top, red below
    hot = 0.5 + k * (0.42 - 0.3 * top) + kick * k
    np.maximum.at(heat, (iy[ok], ix[ok]), hot[ok])
    return heat, k.mean()


def colour(heat):
    out = np.zeros(heat.shape + (3,))
    for c in range(3):
        out[..., c] = np.interp(heat, HEAT, INK[:, c])
    return out


def braille(heat):
    # paint each dot as a 2x2 square inside its 7x13 cell
    img = np.zeros((ART_H, W, 3))
    img[:] = INK[0]
    rgb = colour(heat)
    on = heat > 0.05
    for dy in range(4):
        for dx in range(2):
            sub = on[dy::4, dx::2]
            col = rgb[dy::4, dx::2]
            for oy in range(2):
                for ox in range(2):
                    ys = 28 + dy * 3 + oy + np.arange(ROWS) * CH
                    xs = 3 + dx * 3 + ox + np.arange(COLS) * CW
                    blk = img[np.ix_(ys, xs)]
                    blk[sub] = col[sub]
                    img[np.ix_(ys, xs)] = blk
    return img


class Panel:
    def __init__(self):
        self.font = ImageFont.truetype(MONO, 11)
        self.hud = ImageFont.truetype(MONO, 12)

    def draw(self, im, t, f, k):
        d = ImageDraw.Draw(im)
        beat = int(t / BEAT)
        d.text((16, 8), f"{BPM} bpm   bar {beat // 4 + 1}   beat {beat % 4 + 1}",
               font=self.hud, fill=(158, 120, 232))
        d.text((W - 16, 8), "diego4yala", font=self.hud, fill=(255, 140, 30),
               anchor="ra")
        d.text((16, ART_H - 18), f"dots {N}   formed {k * 100:3.0f}%",
               font=self.hud, fill=(98, 56, 178))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = Panel()
    for f in range(FRAMES):
        t = f / FPS
        heat, k = frame_heat(t)
        art = braille(heat)
        im = Image.new("RGB", (W, ART_H + CODE_H), tuple(INK[0].astype(int)))
        im.paste(Image.fromarray(art.astype(np.uint8)), (0, 0))
        panel.draw(im, t, f, k)
        im.save(OUT / f"f{f:03d}.png")
    print(FRAMES, "frames,", N, "dots")


if __name__ == "__main__":
    main()
