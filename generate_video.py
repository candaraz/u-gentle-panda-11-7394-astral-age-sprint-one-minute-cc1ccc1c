#!/usr/bin/env python3
"""Astral Age Sprint — 60 s vertical 1080x1920 video, 8 distinct shots.

Original 80s New Age space-magic fantasy pilot: a hooded traveller crosses a
crystal ridge, wakes a sigil, and returns holding a newborn star.
Everything is drawn in code (PIL + numpy); audio is a synth pad generated
in code. No borrowed footage, art, music or characters.
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 1080, 1920
OUT = os.path.dirname(os.path.abspath(__file__))
FPS = 30
SHOT_S = 7.5

# ---------------------------------------------------------------- helpers

def gradient(w, h, top, mid, bottom):
    """Vertical 3-stop gradient, returns float RGB array (h, w, 3) 0..1."""
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    top = np.array(top, dtype=np.float32) / 255.0
    mid = np.array(mid, dtype=np.float32) / 255.0
    bot = np.array(bottom, dtype=np.float32) / 255.0
    a = np.where(t < 0.5, top + (mid - top) * (t / 0.5),
                 mid + (bot - mid) * ((t - 0.5) / 0.5))
    return np.repeat(a, w, axis=1)


def nebula(arr, rng, blobs, palette, scale=0.25):
    """Soft glowing clouds: draw gaussian blobs on a small layer, upscale."""
    sh, sw = int(arr.shape[0] * scale), int(arr.shape[1] * scale)
    layer = np.zeros((sh, sw, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    for _ in range(blobs):
        cx = rng.uniform(0, sw)
        cy = rng.uniform(0, sh)
        r = rng.uniform(sw * 0.08, sw * 0.35)
        col = np.array(palette[rng.integers(len(palette))],
                       dtype=np.float32) / 255.0
        amp = rng.uniform(0.10, 0.32)
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)
        layer += (np.exp(-d2) * amp)[:, :, None] * col[None, None, :]
    layer = np.clip(layer, 0, 0.45)
    img = Image.fromarray((np.clip(layer, 0, 1) * 255).astype(np.uint8), "RGB")
    img = img.resize((arr.shape[1], arr.shape[0]), Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(30))
    return np.clip(arr + np.asarray(img, dtype=np.float32) / 255.0 * 0.6, 0, 1)


def stars(img, rng, n, bright=12):
    """Star field on a PIL image, a few with cross sparkles."""
    d = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    for _ in range(n):
        x = rng.uniform(0, w)
        y = rng.uniform(0, h)
        r = rng.uniform(0.6, 2.2)
        b = int(rng.uniform(120, 255))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(b, b, 255, 255))
    for _ in range(bright):
        x = rng.uniform(0, w)
        y = rng.uniform(0, h * 0.85)
        r = rng.uniform(2.5, 4.5)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 255))
        L = r * 4
        d.line([x - L, y, x + L, y], fill=(255, 255, 255, 180), width=1)
        d.line([x, y - L, x, y + L], fill=(255, 255, 255, 180), width=1)
    return img


def to_pil(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8),
                           "RGB").convert("RGBA")


def glow_shape(size, draw_fn, blur=18, color=(140, 220, 255)):
    """A layer with a glowing shape: draw, blur, return RGBA layer."""
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    draw_fn(d)
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    return layer


def screen(base, layer):
    """Screen-blend an RGBA layer over an RGBA base."""
    b = np.asarray(base).astype(np.float32) / 255.0
    l = np.asarray(layer).astype(np.float32) / 255.0
    a = l[:, :, 3:4]
    rgb = 1 - (1 - b[:, :, :3]) * (1 - l[:, :, :3])
    out = b[:, :, :3] * (1 - a) + rgb * a
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8),
                           "RGB").convert("RGBA")


def traveller(d, cx, base_y, s, rim=(150, 220, 255), body=(8, 6, 20),
              orb=False, orb_color=(255, 210, 110)):
    """Hooded traveller silhouette. s = height in px. orb = glowing star held up."""
    # rim light: same silhouette shifted up-left, drawn first
    def shape(dx, dy, fill):
        # hood (pointed)
        d.ellipse([cx - 0.055 * s + dx, base_y - 0.98 * s + dy,
                   cx + 0.055 * s + dx, base_y - 0.87 * s + dy], fill=fill)
        d.polygon([(cx - 0.055 * s + dx, base_y - 0.92 * s + dy),
                   (cx + dx, base_y - 1.02 * s + dy),
                   (cx + 0.055 * s + dx, base_y - 0.92 * s + dy)], fill=fill)
        # cloak, flaring to a wavy hem
        d.polygon([(cx - 0.075 * s + dx, base_y - 0.90 * s + dy),
                   (cx + 0.075 * s + dx, base_y - 0.90 * s + dy),
                   (cx + 0.16 * s + dx, base_y - 0.02 * s + dy),
                   (cx + 0.10 * s + dx, base_y + dy),
                   (cx + 0.03 * s + dx, base_y - 0.04 * s + dy),
                   (cx - 0.04 * s + dx, base_y + dy),
                   (cx - 0.11 * s + dx, base_y - 0.03 * s + dy),
                   (cx - 0.16 * s + dx, base_y - 0.02 * s + dy)], fill=fill)
        # arm raised toward the sky (right side)
        d.polygon([(cx + 0.05 * s + dx, base_y - 0.86 * s + dy),
                   (cx + 0.13 * s + dx, base_y - 1.02 * s + dy),
                   (cx + 0.15 * s + dx, base_y - 0.99 * s + dy),
                   (cx + 0.08 * s + dx, base_y - 0.82 * s + dy)], fill=fill)
    shape(-4, -4, rim + (255,))
    shape(0, 0, body + (255,))
    if orb:
        ox, oy = cx + 0.15 * s, base_y - 1.05 * s
        d.ellipse([ox - 0.045 * s, oy - 0.045 * s,
                   ox + 0.045 * s, oy + 0.045 * s],
                  fill=orb_color + (255,))


def ridge(d, base_y, color, amp=1.0):
    """Jagged crystal ridge along the bottom of the frame."""
    pts = [(0, H)]
    x = 0
    rng = np.random.default_rng(7)
    while x < W:
        pts.append((x, base_y - rng.uniform(20, 160) * amp))
        x += rng.uniform(90, 220)
    pts.append((W, H))
    d.polygon(pts, fill=color + (255,))


# ---------------------------------------------------------------- shots

def shot1(rng):
    """OPENING GRAB: traveller on a ridge under a huge ringed planet."""
    arr = gradient(W, H, (10, 6, 40), (38, 16, 90), (90, 30, 110))
    arr = nebula(arr, rng, 14, [(150, 80, 220), (220, 110, 190),
                                (90, 140, 240)])
    img = stars(to_pil(arr), rng, 420)
    d = ImageDraw.Draw(img, "RGBA")
    # ringed planet, big and warm
    px, py, pr = W * 0.62, H * 0.26, 300
    glow = glow_shape((W, H), lambda g: g.ellipse(
        [px - pr, py - pr, px + pr, py + pr], fill=(255, 190, 110, 150)),
        blur=60)
    img = screen(img, glow)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(255, 205, 140, 255))
    d.ellipse([px - pr * 0.55, py - pr * 0.75, px + pr * 0.45, py - pr * 0.1],
              fill=(255, 225, 175, 255))
    for k in range(3):  # rings
        d.arc([px - pr * 1.7, py - pr * 0.45 + k * 26,
               px + pr * 1.7, py + pr * 0.45 + k * 26],
              start=195, end=345, fill=(255, 210, 150, 220), width=10 - k * 2)
    ridge(d, H * 0.86, (16, 10, 42))
    traveller(d, W * 0.5, H * 0.88, 560, rim=(255, 200, 120))
    return img.convert("RGB")


def shot2(rng):
    """A glowing sigil ring floats in deep space; the traveller reaches up."""
    arr = gradient(W, H, (6, 4, 32), (20, 10, 70), (60, 20, 100))
    arr = nebula(arr, rng, 10, [(90, 200, 255), (150, 90, 230)])
    img = stars(to_pil(arr), rng, 380)
    cx, cy, r = W * 0.5, H * 0.42, 330
    glow = glow_shape((W, H), lambda g: (
        g.ellipse([cx - r, cy - r, cx + r, cy + r],
                  outline=(90, 220, 255, 160), width=26),
        g.ellipse([cx - r * 0.72, cy - r * 0.72, cx + r * 0.72, cy + r * 0.72],
                  outline=(255, 200, 120, 160), width=14)), blur=26)
    img = screen(img, glow)
    d = ImageDraw.Draw(img, "RGBA")
    for rr, col, wd in [(r, (140, 230, 255), 10), (int(r * 0.72), (255, 215, 130), 6),
                        (int(r * 0.45), (200, 160, 255), 5)]:
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col + (255,),
                  width=wd)
    for k in range(12):  # radial rune ticks
        a = math.radians(k * 30)
        x0, y0 = cx + math.cos(a) * r * 0.78, cy + math.sin(a) * r * 0.78
        x1, y1 = cx + math.cos(a) * r * 0.98, cy + math.sin(a) * r * 0.98
        d.line([x0, y0, x1, y1], fill=(160, 235, 255, 255), width=7)
    d.ellipse([cx - 46, cy - 46, cx + 46, cy + 46], fill=(255, 240, 200, 255))
    ridge(d, H * 0.92, (12, 8, 36))
    traveller(d, W * 0.5, H * 0.93, 420, rim=(120, 220, 255))
    return img.convert("RGB")


def shot3(rng):
    """Crystal cluster: tall faceted crystals glowing teal and violet."""
    arr = gradient(W, H, (8, 10, 44), (30, 20, 96), (70, 26, 110))
    arr = nebula(arr, rng, 8, [(120, 90, 220), (80, 200, 220)])
    img = stars(to_pil(arr), rng, 300)
    d = ImageDraw.Draw(img, "RGBA")
    # glow wash behind the crystals
    glow = glow_shape((W, H), lambda g: g.ellipse(
        [W * 0.1, H * 0.45, W * 0.9, H * 0.95], fill=(90, 200, 230, 90)),
        blur=70)
    img = screen(img, glow)
    d = ImageDraw.Draw(img, "RGBA")
    crystals = [(0.18, 0.98, 150, 620, (90, 220, 235)),
                (0.38, 1.00, 190, 820, (150, 120, 245)),
                (0.60, 0.99, 170, 700, (110, 230, 210)),
                (0.80, 1.00, 200, 880, (200, 130, 250)),
                (0.30, 1.00, 110, 480, (170, 240, 255))]
    for fx, fy, wd, ht, col in crystals:
        x, y = W * fx, H * fy
        tip = (x, y - ht)
        d.polygon([(x - wd, y), tip, (x + wd, y)], fill=col + (255,))
        d.polygon([(x - wd, y), tip, (x, y)], fill=(255, 255, 255, 60))
        d.line([tip, (x, y)], fill=(255, 255, 255, 220), width=5)
    ridge(d, H * 0.97, (10, 8, 30))
    return img.convert("RGB")


def shot4(rng):
    """Chrome geometry: a great faceted polyhedron on a mirror platform."""
    arr = gradient(W, H, (14, 6, 44), (60, 16, 96), (110, 40, 110))
    arr = nebula(arr, rng, 12, [(230, 100, 180), (150, 90, 230),
                                (100, 160, 240)])
    img = stars(to_pil(arr), rng, 360)
    cx, cy, R = W * 0.5, H * 0.44, 360
    glow = glow_shape((W, H), lambda g: g.polygon(
        [(cx, cy - R), (cx + R * 0.9, cy - R * 0.3), (cx + R * 0.55, cy + R * 0.8),
         (cx - R * 0.55, cy + R * 0.8), (cx - R * 0.9, cy - R * 0.3)],
        fill=(255, 150, 220, 150)), blur=50)
    img = screen(img, glow)
    d = ImageDraw.Draw(img, "RGBA")
    # faceted chrome polyhedron (hexagon of triangles, alternating light/dark)
    verts = [(cx + R * math.cos(math.radians(90 + k * 60)),
              cy + R * math.sin(math.radians(90 + k * 60))) for k in range(6)]
    for k in range(6):
        col = (235, 235, 245) if k % 2 == 0 else (120, 110, 160)
        d.polygon([(cx, cy), verts[k], verts[(k + 1) % 6]], fill=col + (255,))
        d.line([(cx, cy), verts[k]], fill=(255, 255, 255, 160), width=3)
    d.polygon(verts, outline=(255, 255, 255, 255), width=6)
    # mirror platform + reflection
    d.polygon([(W * 0.08, H * 0.82), (W * 0.92, H * 0.82),
               (W * 0.98, H * 0.88), (W * 0.02, H * 0.88)],
              fill=(200, 190, 230, 90))
    d.polygon([(cx - 120, H * 0.82), (cx + 120, H * 0.82),
               (cx + 200, H * 0.88), (cx - 200, H * 0.88)],
              fill=(255, 150, 220, 70))
    ridge(d, H * 0.97, (12, 8, 34))
    return img.convert("RGB")

def shot5(rng):
    """Galaxy spiral portal: the traveller faces a swirling galaxy."""
    arr = gradient(W, H, (6, 4, 30), (24, 12, 74), (70, 24, 104))
    arr = nebula(arr, rng, 10, [(150, 90, 230), (90, 150, 240)])
    img = stars(to_pil(arr), rng, 500)
    cx, cy = W * 0.5, H * 0.40
    # spiral galaxy arms: log-spiral star points
    glow = glow_shape((W, H), lambda g: g.ellipse(
        [cx - 260, cy - 260, cx + 260, cy + 260], fill=(200, 160, 255, 150)),
        blur=60)
    img = screen(img, glow)
    d = ImageDraw.Draw(img, "RGBA")
    for arm in range(2):
        for t in np.linspace(0, 4.6 * math.pi, 900):
            r = 40 * math.exp(0.22 * t)
            if r > 430:
                break
            a = t + arm * math.pi
            x = cx + r * math.cos(a)
            y = cy + r * math.sin(a) * 0.62
            s = max(0.5, 3.2 - r / 180)
            b = int(255 * (1 - r / 520))
            d.ellipse([x - s, y - s, x + s, y + s], fill=(b, b, 255, 255))
    d.ellipse([cx - 90, cy - 55, cx + 90, cy + 55], fill=(255, 240, 210, 255))
    d.ellipse([cx - 40, cy - 25, cx + 40, cy + 25], fill=(255, 255, 255, 255))
    ridge(d, H * 0.90, (14, 9, 38))
    traveller(d, W * 0.5, H * 0.92, 460, rim=(190, 160, 255))
    return img.convert("RGB")


def shot6(rng):
    """Nebula close-up: soft pink, violet and teal clouds, a small bright orb."""
    arr = gradient(W, H, (16, 8, 48), (70, 30, 110), (120, 50, 110))
    arr = nebula(arr, rng, 12, [(240, 120, 190), (150, 90, 230),
                                (90, 210, 220), (255, 170, 130)])
    img = stars(to_pil(arr), rng, 260)
    d = ImageDraw.Draw(img, "RGBA")
    # small crescent orb
    ox, oy, orr = W * 0.68, H * 0.24, 110
    glow = glow_shape((W, H), lambda g: g.ellipse(
        [ox - orr, oy - orr, ox + orr, oy + orr], fill=(255, 220, 170, 150)),
        blur=50)
    img = screen(img, glow)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([ox - orr, oy - orr, ox + orr, oy + orr],
              fill=(255, 235, 200, 255))
    d.ellipse([ox - orr * 0.55, oy - orr * 0.8, ox + orr * 0.9, oy + orr * 0.5],
              fill=(255, 250, 230, 255))
    ridge(d, H * 0.96, (14, 9, 36))
    # two small glowing crystals anchor the empty ridge
    for fx, wd, ht, col in [(0.22, 70, 260, (140, 230, 245)),
                            (0.82, 90, 340, (210, 140, 250))]:
        x, y = W * fx, H * 0.96
        d.polygon([(x - wd, y), (x, y - ht), (x + wd, y)], fill=col + (255,))
        d.line([(x, y - ht), (x, y)], fill=(255, 255, 255, 200), width=4)
    return img.convert("RGB")


def shot7(rng):
    """Sigil activation: a huge glowing mandala; the traveller raises both arms."""
    arr = gradient(W, H, (8, 5, 36), (30, 14, 84), (80, 26, 106))
    arr = nebula(arr, rng, 10, [(160, 100, 240), (100, 180, 240)])
    img = stars(to_pil(arr), rng, 320)
    cx, cy, r = W * 0.5, H * 0.46, 400
    glow = glow_shape((W, H), lambda g: (
        g.ellipse([cx - r, cy - r, cx + r, cy + r],
                  outline=(255, 200, 120, 170), width=34),
        g.ellipse([cx - r * 0.7, cy - r * 0.7, cx + r * 0.7, cy + r * 0.7],
                  outline=(140, 230, 255, 170), width=20)), blur=30)
    img = screen(img, glow)
    d = ImageDraw.Draw(img, "RGBA")
    for rr, col, wd in [(r, (255, 215, 130), 12), (int(r * 0.7), (150, 235, 255), 8),
                        (int(r * 0.42), (230, 170, 255), 6)]:
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col + (255,),
                  width=wd)
    for k in range(16):  # rays
        a = math.radians(k * 22.5)
        x0, y0 = cx + math.cos(a) * r * 0.42, cy + math.sin(a) * r * 0.42
        x1, y1 = cx + math.cos(a) * r * 1.02, cy + math.sin(a) * r * 1.02
        d.line([x0, y0, x1, y1], fill=(255, 225, 160, 220), width=5)
    for k in range(8):  # rune dots on the middle ring
        a = math.radians(k * 45 + 22.5)
        x, y = cx + math.cos(a) * r * 0.7, cy + math.sin(a) * r * 0.7
        d.ellipse([x - 16, y - 16, x + 16, y + 16], fill=(255, 245, 210, 255))
    d.ellipse([cx - 60, cy - 60, cx + 60, cy + 60], fill=(255, 245, 215, 255))
    ridge(d, H * 0.93, (12, 8, 36))
    traveller(d, W * 0.5, H * 0.94, 480, rim=(255, 215, 130))
    return img.convert("RGB")


def shot8(rng):
    """RETURN: the same ridge, the same traveller — now holding a newborn star."""
    arr = gradient(W, H, (14, 8, 44), (52, 22, 96), (120, 60, 90))
    arr = nebula(arr, rng, 14, [(255, 170, 120), (170, 110, 230),
                                (110, 170, 240)])
    img = stars(to_pil(arr), rng, 420)
    d = ImageDraw.Draw(img, "RGBA")
    # smaller ringed planet, dawn horizon glow
    px, py, pr = W * 0.62, H * 0.22, 200
    glow = glow_shape((W, H), lambda g: g.ellipse(
        [px - pr, py - pr, px + pr, py + pr], fill=(255, 190, 110, 150)),
        blur=50)
    img = screen(img, glow)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(255, 205, 140, 255))
    d.arc([px - pr * 1.6, py - pr * 0.4, px + pr * 1.6, py + pr * 0.4],
          start=195, end=345, fill=(255, 210, 150, 220), width=8)
    # warm dawn band on the horizon
    dawn = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dawn)
    dd.rectangle([0, int(H * 0.78), W, int(H * 0.88)],
                 fill=(255, 150, 90, 45))
    dawn = dawn.filter(ImageFilter.GaussianBlur(40))
    img = screen(img, dawn)
    d = ImageDraw.Draw(img, "RGBA")
    ridge(d, H * 0.86, (18, 11, 44))
    traveller(d, W * 0.5, H * 0.88, 560, rim=(255, 205, 130), orb=True)
    # starburst around the held star
    ox, oy = W * 0.5 + 0.15 * 560, H * 0.88 - 1.05 * 560
    for k in range(8):
        a = math.radians(k * 45)
        x1, y1 = ox + math.cos(a) * 130, oy + math.sin(a) * 130
        d.line([ox, oy, x1, y1], fill=(255, 230, 160, 220), width=4)
    return img.convert("RGB")


SHOTS = [shot1, shot2, shot3, shot4, shot5, shot6, shot7, shot8]

# ---------------------------------------------------------------- audio

def make_audio(path, duration=60.0, sr=44100):
    """Slow synth pad: 4 chords x 15 s, detuned sines, sparkle arpeggio, drone."""
    rng = np.random.default_rng(11)
    t = np.arange(int(duration * sr), dtype=np.float32) / sr
    out = np.zeros_like(t)
    chords = [
        [110.0, 164.81, 196.0, 246.94, 261.63],   # A2 E3 G3 B3 C4 (Am9)
        [87.31, 130.81, 164.81, 220.0],           # F2 C3 E3 A3 (Fmaj7)
        [130.81, 196.0, 246.94, 329.63],          # C3 G3 B3 E4 (Cmaj7)
        [98.0, 146.83, 220.0, 246.94],            # G2 D3 A3 B3 (Gadd9)
    ]
    for ci, freqs in enumerate(chords):
        seg = np.zeros_like(t)
        for f in freqs:
            for det in (-1.003, 1.003):
                seg += 0.10 * np.sin(2 * np.pi * f * det * t)
                seg += 0.05 * np.sin(2 * np.pi * f * 2 * det * t)
        # slow attack / release envelope over the 15 s chord
        start, end = ci * 15.0, (ci + 1) * 15.0
        env = np.zeros_like(t)
        m = (t >= start) & (t < end)
        tt = (t[m] - start) / 15.0
        env[m] = np.minimum(tt / 0.15, 1.0) * np.minimum((1 - tt) / 0.15, 1.0)
        out += seg * env
    # sub drone
    out += 0.12 * np.sin(2 * np.pi * 55.0 * t)
    # sparkle arpeggio: pentatonic plucks
    penta = [440.0, 523.25, 587.33, 659.25, 783.99, 880.0]
    tt = 0.0
    while tt < duration - 1:
        f = penta[rng.integers(len(penta))]
        idx = int(tt * sr)
        n = int(1.2 * sr)
        env = np.exp(-np.arange(n, dtype=np.float32) / (sr * 0.35))
        seg = 0.12 * np.sin(2 * np.pi * f *
                            np.arange(n, dtype=np.float32) / sr) * env
        out[idx:idx + n] += seg
        tt += rng.uniform(0.7, 1.6)
    out = out / np.max(np.abs(out)) * 0.75
    stereo = np.stack([out, out], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------- assembly

def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    shots_dir = os.path.join(OUT, "shots")
    os.makedirs(shots_dir, exist_ok=True)
    for i, fn in enumerate(SHOTS):
        p = os.path.join(shots_dir, f"shot-{i}.png")
        if not os.path.exists(p):
            img = fn(np.random.default_rng(100 + i))
            img.save(p)
            a = np.asarray(img, dtype=np.float32) / 255.0
            sky = a[:H // 2].mean()
            print("shot", i, "saved, sky mean luminance %.3f" % sky, flush=True)
    # one zoompan segment per shot (slow push-in, 7.5 s each)
    segs = []
    for i in range(8):
        seg = os.path.join(shots_dir, f"seg-{i}.mp4")
        if not os.path.exists(seg):
            run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i",
                 os.path.join(shots_dir, f"shot-{i}.png"),
                 "-vf", "zoompan=z='1+0.0003*on':x='iw/2-(iw/zoom/2)':"
                        "y='ih/2-(ih/zoom/2)':d=225:s=1080x1920:fps=30",
                 "-frames:v", "225", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-preset", "medium", "-crf", "20", seg])
        segs.append(seg)
    concat = os.path.join(shots_dir, "concat.txt")
    with open(concat, "w") as f:
        for s in segs:
            f.write(f"file '{s}'\n")
    audio = os.path.join(shots_dir, "audio.wav")
    if not os.path.exists(audio):
        make_audio(audio)
    video = os.path.join(OUT, "video.mp4")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", concat, "-i", audio,
         "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt",
         "yuv420p", "-preset", "medium", "-crf", "20",
         "-c:a", "aac", "-b:a", "160k", "-shortest", video])
    print("video:", video, flush=True)


if __name__ == "__main__":
    main()
