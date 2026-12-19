"""Render the chronological pilot, the summer version or the earlier layout."""

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import cv2
import numpy as np

from sound import BEDROOM, CROWD_BLINK, FPS, FRAMES, MEGAN_BLINK, REPLY, SEND, TYPING, write_mix

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "output"
W, H = 540, 960
Y, X = np.mgrid[:H, :W].astype(np.float32)
Y /= H
X /= W


def image(name):
    data = cv2.imread(str(ROOT / name))
    if data is None:
        raise FileNotFoundError(name)
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def pixels(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def crop(a, x, y, width):
    scale = W / width
    matrix = np.float32([[scale, 0, W / 2 - x * scale], [0, scale, H / 2 - y * scale]])
    return cv2.warpAffine(a, matrix, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def glow(a, x, y, radius, color, power=1):
    d = ((X - x) ** 2 + ((Y - y) * H / W) ** 2) / radius**2
    light = np.exp(-d) + np.exp(-d * 0.08) * 0.22
    a += (light * power)[:, :, None] * np.float32(color)


def segment(a, points, color, thickness=1):
    cv2.polylines(a, [np.int32(np.array(points) * 16)], False, color, thickness, cv2.LINE_AA, shift=4)


def brush(a, points, width, color):
    """Cubic ink stroke tapered to a point at each end."""
    t = np.linspace(0, 1, 80)[:, None]
    line = np.hstack([(1-t)**3, 3*t*(1-t)**2, 3*t**2*(1-t), t**3]) @ points
    tangent = np.gradient(line, axis=0)
    normal = tangent[:, ::-1] * [-1, 1] / np.linalg.norm(tangent, axis=1, keepdims=True)
    edge = width * normal * np.sin(t * np.pi) ** 0.72
    contour = np.vstack((line + edge, (line - edge)[::-1]))
    cv2.fillPoly(a, [np.int32(contour * 16)], color, cv2.LINE_AA, shift=4)


def blink(a, eyes, phase, color):
    """Paint the lid over the iris. Keep the original brow and cheek shadows."""
    if not phase:
        return a
    a = a.copy()
    for x, y, w, h in eyes:
        u = np.linspace(-1, 1, 35)
        lid = y + h * ((phase * 1.28 - 1) * (1 - u**2) + 0.25 * phase)
        pts = list(zip(x + w * u, lid))
        cap = [(x + w * v, y - h * (1.26 - 0.92 * v**2)) for v in u[::-1]]
        mask = np.zeros(a.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.int32(pts + cap)], 255, cv2.LINE_AA)
        if phase == 1:
            cv2.ellipse(mask, (x, y), (w, h), 0, 0, 360, 255, -1, cv2.LINE_AA)
        fill = cv2.GaussianBlur(mask, (5, 5), 1)[:, :, None] / 255
        shade = np.clip((np.arange(len(a)) - y) / h, -1, 1)[:, None, None]
        a = pixels(a + fill * (color + shade * 12 - a))
        segment(a, pts, (15, 23, 38), 2)
        outer = -1 if x < a.shape[1] / 2 else 1
        for d in range(3):
            px, py = pts[(-1 - d * 2) if outer > 0 else d * 2]
            segment(a, [(px, py), (px + outer * 5, py - 2 + d)], (23, 26, 38))
    return a


def layout_frames():
    global MEGAN, STRANGER, BOAT, ROOM, PAPER
    MEGAN = image("layout/megan.png")
    STRANGER = image("layout/stranger.png")
    BOAT = image("references/boat.jpg")
    ROOM = image("layout/bedroom.png")
    PAPER = cv2.resize(cv2.cvtColor(BOAT[:185], cv2.COLOR_RGB2GRAY), (W, H)).astype(np.float32)
    PAPER -= cv2.GaussianBlur(PAPER, (0, 0), 3)
    for index in range(FRAMES):
        yield compose(index)


@lru_cache(maxsize=3)
def panel(phase):
    face = blink(STRANGER, [(71, 137, 17, 8), (138, 137, 17, 8)], phase, (111, 143, 162))
    # An old curved-glass display, with a thin enamel bezel and a red pilot lamp.
    v, u = np.mgrid[-1:1:190j, -1:1:240j].astype(np.float32)
    bend = 1 + 0.085 * (u**2 + v**2)
    tube = cv2.remap(face, 106 + 116 * u * bend, 130 + 106 * v * bend, cv2.INTER_LINEAR)
    lum = cv2.cvtColor(tube, cv2.COLOR_RGB2GRAY).astype(np.float32)
    light = (1 - 0.38 * (u**2 + v**2)) * (0.9 + 0.1 * np.sin(v * 260))
    screen = (lum * light)[:, :, None] * np.float32([0.96, 1.65, 1.56]) + [2, 17, 29]
    screen += 24 * np.exp(-80 * (u + v * 0.22 + 0.63) ** 2)[:, :, None]
    mask = (u / 0.92) ** 8 + (v / 0.88) ** 8
    bezel = cv2.resize(BOAT[:138, 50:287], (240, 190)).astype(np.float32)
    bezel *= np.float32([0.37, 0.45, 0.56])
    bezel[(mask > 0.75) & (mask < 1.12)] = (6, 15, 22)
    bezel[(mask > 1.13) & (mask < 1.3)] = (127, 164, 150)
    bezel[mask < 0.75] = screen[mask < 0.75]
    cv2.circle(bezel, (209, 182), 3, (255, 104, 31), -1)
    return pixels(bezel)


@lru_cache(maxsize=3)
def sea(phase):
    """Project the chorus onto the receding tiers, keeping spray in front of the glass."""
    base = cv2.resize(BOAT, (W, H)).astype(np.float32)
    wall = base.copy()
    cell = panel(phase).astype(base.dtype)
    origin = np.float32([[0, 0], [239, 0], [239, 189], [0, 189]])
    for row in range(9):
        z = 0.642 * 0.722**row
        for col in (-1, 0, 1):
            quad = np.float32([
                ((0.5 + (col + side) * depth * 0.72) * W, (0.595 - depth) * H)
                for side, depth in [(-0.5, z), (0.5, z), (0.5, z * 0.722), (-0.5, z * 0.722)]
            ])
            transform = cv2.getPerspectiveTransform(origin, quad)
            cv2.warpPerspective(cell, transform, (W, H), wall, borderMode=cv2.BORDER_TRANSPARENT)
    fog = np.clip((base.min(axis=2) - 77) / 85, 0, 1)
    strength = ((1 - fog) * np.clip(1.18 - Y * 1.32, 0, 0.96))[:, :, None]
    art = base + strength * (wall - base)
    art += PAPER[:, :, None] * strength * 0.8
    return art


def ocean(frame):
    phase = 0.5 if frame in (59, 63) else int(CROWD_BLINK <= frame < 63)
    a = sea(phase).copy()
    if phase:
        a *= 1 - phase * np.clip(0.38 - Y * 0.47, 0, 1)[:, :, None]
    glow(a, 0.504, 0.601, 0.096, (94, 47, 5), 0.36 + phase)
    # Water moves every third frame; the horizon and the red hull stay pinned.
    offset = frame // 3
    wave = np.sin(Y * 1100 + offset) * 2 + np.sin(Y * 300 - offset) * 3
    dx = wave * np.clip((Y - 0.878) * 20, 0, 1)
    return cv2.remap(a, X * W + dx, Y * H, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def eye(frame):
    # Re-ink the macro at shot resolution so a tiny source pupil can hold a city.
    a = crop(MEGAN, 119, 316, 76).astype(np.float32)
    x, y = (X - 0.51) * W, (Y - 0.499) * H
    r, angle = np.hypot(x, y) / 112, np.arctan2(y, x)
    ray = 0.35 * np.sin(97 * angle) + 0.22 * np.cos(151 * angle + 4 * r)
    ring = np.clip((r - 0.42) * 13, 0, 1) * np.clip((1 - r) * 7, 0, 1)
    iris = (ring * (0.63 + y / 170 + ray * 0.28))[:, :, None] * [182, 91, 25] + [18, 13, 22]
    iris += np.exp(-3200 * (r - 0.43) ** 2)[:, :, None] * [198, 100, 32]
    # Bend the reflections around the cornea, leaving a dark center.
    lens = 1 + 0.38 * r**2
    reflected = cv2.remap(panel(0), 119 + 2.85 * x * lens, 94 + 2.85 * y * lens,
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    alpha = (0.3 + 0.035 * (frame // 3)) * (0.38 + 0.62 * ring)
    iris += reflected * alpha[:, :, None]
    alpha = np.clip((1 - r) * 17, 0, 1) * np.clip((y + 94 - x * 0.16) / 8, 0, 1)
    a += alpha[:, :, None] * (iris - a)
    light = np.clip((Y + 0.16 * X - 0.44) * 24, 0, 1)
    a = pixels(a * (0.62 + 0.48 * light[:, :, None]))
    ink = (15, 15, 25)
    brush(a, [(-45, 239), (168, 165), (306, 235), (591, 270)], 14, ink)
    brush(a, [(30, 354), (199, 230), (455, 366), (482, 451)], 3, (63, 36, 37))
    brush(a, [(53, 460), (106, 290), (413, 341), (466, 505)], 12, ink)
    brush(a, [(41, 432), (141, 286), (327, 346), (428, 441)], 5, ink)
    for x0, y0, size in [(74, 425, 49), (82, 415, 61), (98, 404, 59), (119, 385, 42),
                         (143, 375, 55), (153, 371, 49), (178, 366, 40), (203, 360, 32)]:
        brush(a, [(x0 + 13, y0), (x0, y0), (x0 - size * 0.76, y0 - 13),
                  (x0 - size * 0.77, y0 - size)], 4, ink)
    brush(a, [(87, 553), (147, 628), (305, 639), (409, 587)], 3, (52, 29, 29))
    brush(a, [(128, 564), (206, 622), (302, 624), (342, 598)], 3, (248, 197, 125))
    for i in range(5):
        x0, y0 = 117 + i * 18, 580 + i * 8 - i**2 * 0.46
        brush(a, [(x0, y0), (x0 - 3, y0 + 8), (x0 - 8, y0 + 15), (x0 - 18, y0 + 16)], 1.6, ink)
    for cx, cy, radius in [(201, 503, 8), (230, 532, 4), (355, 437, 5), (331, 426, 2), (166, 584, 3)]:
        cv2.circle(a, (cx, cy), radius, (255, 245, 203), -1, cv2.LINE_AA)
    a = a.astype(np.float32)
    glow(a, 0.385, 0.533, 0.045, (252, 136, 39), 1.12)
    glow(a, 0.383, 0.532, 0.016, (255, 247, 192))
    gleam = np.exp(-((Y - 0.532 + 0.049 * (X - 0.38)) / 0.0025) ** 2)
    a += (gleam * np.exp(-12 * (X - 0.4) ** 2))[:, :, None] * [154, 87, 23]
    a += (PAPER * 0.29)[:, :, None]
    return crop(a, W / 2, H / 2, W - 2 * (frame // 3))


def portrait(frame):
    phase = {67: 0.5, MEGAN_BLINK: 1, 69: 1, 70: 1, 71: 1, 72: 0.5}.get(frame, 0)
    face = blink(MEGAN, [(119, 316, 31, 21), (248, 322, 30, 21)], phase, (88, 111, 138))
    close = frame > CROWD_BLINK
    a = crop(face, 181, 316, 232 if close else 352).astype(np.float32)
    stripe = np.exp(-((Y - 0.51 + (X - 0.5) * 0.12) / 0.11) ** 4)
    a *= 0.69 + 0.43 * stripe[:, :, None]
    if phase == 0:
        glow(a, 0.197 if close else 0.30, 0.507, 0.029, (245, 105, 17), 0.6)
        glow(a, 0.746 if close else 0.666, 0.516, 0.026, (244, 111, 22), 0.56)
    return a


def firefly(frame):
    a = np.full((H, W, 3), (3, 10, 20), np.float32)
    size = np.interp(frame, [79, 82, 85, 89, BEDROOM], [0.002, 0.006, 0.031, 0.015, 0.012])
    glow(a, 0.591, 0.463, size * 2.4, (157, 57, 12))
    glow(a, 0.591, 0.463, size, (255, 248, 188))
    return a


def chat(frame):
    # Draw pixel letters at the native pitch of the phosphor grid.
    letters = [(17, 17, 17, 31, 17, 17, 17), (4, 0, 12, 4, 4, 4, 14), (4, 4, 4, 4, 4, 0, 4)]
    screen = np.zeros((40, 48, 3), np.float32)
    for col, row, n, color in [(6, 9, sum(frame >= f for f in TYPING), (255, 192, 85)),
                                (25, 23, 3 if frame >= REPLY else 0, (142, 239, 255))]:
        for i, glyph in enumerate(letters[:n]):
            for j, bits in enumerate(glyph):
                for k in range(5):
                    if bits & (16 >> k):
                        screen[row + j, col + 6 * i + k] = color
    if frame < SEND and (frame >= TYPING[0] or frame % 16 < 9):
        col = 6 + 6 * sum(frame >= f for f in TYPING)
        screen[16, col:col + 4] = [240, 209, 121]
    return screen


def bedroom(frame):
    t = (frame - BEDROOM) // 3
    close = frame >= 126
    x, y, width = (126, 215, 123) if close else (107, 179, 201)
    a = crop(ROOM, x, y, width).astype(np.float32)
    if not close:
        cloth = np.exp(-((X - 0.26) / 0.12) ** 2 - ((Y - 0.36) / 0.087) ** 2)
        a = cv2.remap(a, W * X - cloth * 8 * sin(0.53 * t), H * Y + cloth * t, cv2.INTER_LINEAR)
        glow(a, 0.595, 0.465, 0.023, (255, 126, 34), 0.38 + 0.28 * np.cos(0.6 * t))
    if frame >= 120:
        corners = np.float32([(115, 188), (177, 186), (171, 245), (108, 242)])
        dst = (corners - (x, y)) * (W / width) + (W / 2, H / 2)
        transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [48, 0], [48, 40], [0, 40]]), dst.astype(np.float32))
        letters = cv2.warpPerspective(chat(frame), transform, (W, H), flags=cv2.INTER_NEAREST)
        a += cv2.GaussianBlur(letters, (0, 0), 0.85) + cv2.GaussianBlur(letters, (0, 0), 5) * 0.44
        if frame >= REPLY:
            glow(a, 0.69, 0.53, 0.32, (35, 81, 102), np.exp(-(frame - REPLY) / 5))
    return a


def compose(frame):
    if frame < 22:
        a = eye(frame)
    elif frame < 36:
        a = portrait(frame)
    elif frame < 65:
        a = ocean(frame)
    elif frame < 79:
        a = portrait(frame)
    elif frame < BEDROOM:
        a = firefly(frame)
    else:
        a = bedroom(frame)
    falloff = 1.08 - 0.72 * ((X - 0.5) ** 2 + (Y - 0.5) ** 2)
    grain = np.random.default_rng(frame // 2).normal(0, 3.1, (H, W)).astype(np.float32)
    return pixels(a * falloff[:, :, None] + grain[:, :, None])


def render(layout=False, summer=False):
    import opening

    name = "late-blink-layout" if layout else "internet-friends-pilot"
    if summer:
        from summer import drawings
        name = "internet-friends-summer"
    path = OUT / f"{name}.mp4"
    audio = OUT / ("late-blink-effects.wav" if layout else "internet-friends-mix.wav")
    if not summer or not audio.exists():
        write_mix(audio, pilot=not layout)
    frames = layout_frames() if layout else opening.frames(drawings() if summer else None)
    w, h = (W, H) if layout else (opening.W, opening.H)
    credit = ("Adapted from Internet Friends by Randall Munroe, https://xkcd.com/3338/ "
              "(CC BY-NC 2.5, https://creativecommons.org/licenses/by-nc/2.5/). "
              "New artwork, animation, voices and sound.")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{w}x{h}", "-framerate", str(FPS), "-i", "-",
           "-i", str(audio), "-af", "volume=6dB" if layout else "anull",
           "-metadata", "title=Internet Friends", "-metadata", f"comment={credit}",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
           "-color_primaries", "bt709", "-color_trc", "bt709",
           "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", "-c:a", "aac",
           "-b:a", "192k", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for frame in frames:
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise SystemExit(encoder.returncode)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--layout", action="store_true")
    options.add_argument("--summer", action="store_true")
    render(**vars(parser.parse_args()))
