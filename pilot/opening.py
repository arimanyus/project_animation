"""Exposure sheet and compositing for the first nine panels of Internet Friends."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sound import FRAMES, MEDIA, PRESS, PUSH, SKY, WELCOME

ROOT = Path(__file__).resolve().parent
W, H = 1080, 1920
Y, X = np.ogrid[:H, :W]
X, Y = X.astype("f"), Y.astype("f")

# Each pair is (first exposed frame, source drawing). The gaps are intentional holds.
ASK = [(0, 0), (2, 4), (4, 8), (6, 11), (8, 14), (10, 17), (12, 19), (15, 21),
       (18, 23), (21, 25), (24, 27), (27, 30), (30, 33), (33, 36), (36, 40), (38, 44)]
CONNECT = [
    (40, 0), (43, 3), (46, 6), (49, 8), (52, 11), (55, 14), (58, 17), (61, 19), (64, 21),
    (66, 22), (69, 23), (72, 24), (75, 25), (78, 26), (80, 27), (82, 29), (84, 31), (86, 33),
    (88, 35), (90, 37), (92, 39), (94, 41), (96, 43), (98, 45), (100, 47), (102, 49),
    (104, 52), (107, 55), (PRESS, 61), (112, 65), (114, 67), (117, 70), (119, 72),
    (121, 74), (124, 76), (127, 79), (129, 81), (WELCOME, 83), (133, 85), (136, 88),
    (139, 91), (142, 93), (145, 95), (147, 96)]
STEPS = {PUSH: 1490, 154: 1070, 158: 818, 161: 616}


def read(path):
    return np.asarray(Image.open(ROOT / path).convert("RGB"))


def add(a, strength, rgb):
    a += strength[..., None] * np.float32(rgb)


def circle(x, y, radius):
    return np.exp(-(((X - x) / radius)**2 + ((Y - y) / radius)**2))


def expose(a, f, grain=3.0):
    noise = np.random.default_rng(3338 + f).standard_normal((H, W), dtype=np.float32)
    return np.clip(a + noise[..., None] * grain, 0, 255).astype(np.uint8)


def crop(a, x, y, width):
    s = W / width
    transform = np.float32([[s, 0, W / 2 - x*s], [0, s, H / 2 - y*s]])
    return cv2.warpAffine(a, transform, (W, H), flags=cv2.INTER_CUBIC)


def paint():
    """Keep the original paper and trees locked behind the two moving cels."""
    original = cv2.resize(read("picks/bedroom.png"), (720, 1284), interpolation=cv2.INTER_AREA)[2:-2]
    matte = np.zeros((1280, 720), "f")
    cv2.fillPoly(matte, [np.int32([(0, 160), (171, 157), (344, 337), (340, 551),
                                  (177, 695), (0, 718)]),
                         np.int32([(0, 659), (338, 659), (340, 835), (507, 865),
                                   (515, 1190), (0, 1250)])], 1)
    matte = cv2.GaussianBlur(matte, (0, 0), 10)[..., None]
    for file, sheet in [("ask", ASK), ("connect", CONNECT)]:
        cap = cv2.VideoCapture(str(MEDIA / f"{file}.mp4"))
        try:
            n = -1
            for frame, target in sheet:
                while n < target:
                    if not cap.grab():
                        raise ValueError(f"Missing drawing {target} in {file}")
                    n += 1
                cel = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
                yield frame, original * (1 - matte) + cel * matte
        finally:
            cap.release()


@lru_cache(maxsize=2)
def lettering(welcome):
    """The period sign-on art is part of the glass, never a title overlay."""
    im = Image.new("RGB", (800, 700))
    draw = ImageDraw.Draw(im)
    ivory, blue = (255, 249, 210), (106, 250, 255)

    def label(pos, text, font, size, color):
        face = ImageFont.truetype(font, size)
        draw.text(pos, text, font=face, anchor="mm", fill=color)

    if welcome:
        label((400, 340), "Welcome!", "timesbi.ttf", 138, ivory)
    else:
        draw.polygon([(400, 106), (275, 305), (525, 305)], blue)
        draw.ellipse((329, 193, 475, 322), fill="black")
        draw.ellipse((350, 210, 440, 300), fill=ivory)
        draw.arc((343, 183, 487, 295), 241, 343, fill=ivory, width=12)
        label((400, 366), "A M E R I C A", "arialbd.ttf", 54, blue)
        label((400, 451), "Online", "timesbi.ttf", 128, ivory)
        draw.arc((207, 486, 600, 620), 188, 308, fill=blue, width=7)
    return np.asarray(im).astype("f")


def sign_on(a, frame, x, y, scale):
    # Register the phosphors to the bowed inner edge, not the plastic housing.
    corners = np.float32([(383, 620), (598, 613), (575, 816), (357, 808)])
    dst = (corners - np.float32([x, y])) * scale + np.float32([W/2, H/2])
    src = np.float32([(0, 0), (800, 0), (800, 700), (0, 700)])
    project = cv2.getPerspectiveTransform(src, dst)
    v, u = np.ogrid[-1:1:700j, -1:1:800j]
    radius = (u**2 + v**2).astype("f")
    edge = np.clip((0.99 - u**14 - v**12) * 7, 0, 1).astype("f")
    light = np.interp(frame, [88, 92, 107, PRESS, 114, 129, WELCOME, 139, 145, 147],
                      [0.23, 0.38, 0.39, 0.9, 0.6, 0.62, 1.45, 1.0, 1.7, 2.25])
    wash = np.interp(frame, [142, 145, 147], [0, 0.22, 0.9])
    logo = lettering(frame >= WELCOME).copy()
    if frame < PRESS:
        k = min((frame - 88) / 15, 1)
        pointer = np.int32([(0, 0), (5, 89), (29, 66), (48, 105),
                            (65, 96), (45, 59), (80, 55)]) + (int(665 - 167*k), int(550 - 89*k))
        cv2.fillPoly(logo, [pointer], (255, 255, 255))
        cv2.polylines(logo, [pointer], True, (0, 10, 15), 7)
    elif frame < WELCOME:
        for i in range(3):
            cv2.circle(logo, (330 + i*70, 595), 14, (255, 178, 71) if frame >= 111+i*3 else (47, 86, 100), -1)
    raster = (0.953 + 0.047 * np.sin(v * 310)).astype("f")
    phosphor = logo * (0.91 - 0.4 * wash) + cv2.GaussianBlur(logo, (0, 0), 12) * 0.58
    base = np.float32([4, 29, 53]) * light + np.float32([260, 234, 180]) * wash
    phosphor += np.exp(-0.78 * radius)[..., None] * base
    a += cv2.warpPerspective((edge * raster)[..., None] * phosphor, project, (W, H))
    cx, cy = dst.mean(0)
    add(a, circle(cx, cy, 149 * scale), np.float32([8, 34, 46]) * light)
    add(a, circle(cx, cy, 305 * scale), np.float32([2, 11, 19]) * light)
    if frame >= 112:
        # Catch the same blue on the child's sunlit hair, cheek, arm and keys.
        highlights = np.clip((a[..., 0] - 60) / 90, 0, 1)
        pool = circle(449, 1280, 242) + circle(652, 1387, 176)
        add(a, highlights * pool, np.float32([14, 54, 81]) * light)


def room(frame, cel):
    if frame < 40:
        x, y, width = 351, 719, 626
    elif frame < 66:
        x, y, width = 278, 406, 408
    elif frame < 88:
        x, y, width = 293, 821, 434
    elif frame < 112:
        x, y, width = 450, 809, 334
    else:
        x, y, width = 360, 640, 720
    scale = W / width
    # Keep warm vermilion against the evening blues as the room dims on connection.
    cel += 0.47 * (cel - cv2.GaussianBlur(cel, (0, 0), 1.4))
    a = crop(cel, x, y, width)
    luma = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    a += 0.13 * (a - luma[..., None])
    a *= np.float32([1.04, 1.01, 1.05])
    a += np.float32([1, -4, 5])
    a *= 1 - 0.45 * np.interp(frame, [111, 131, 147], [0, 0.56, 1])
    a *= (1.04 - 0.43*((X/W - 0.5)**2 + (Y/H - 0.5)**2))[..., None]

    # A single glint carries from the window to the last drawing.
    sx, sy = (424 - x) * scale + W/2, (556 - y) * scale + H/2
    flash = np.interp(frame, [0, 8, 18, 40, 55, 72, 111, 129, 147],
                      [1.3, 0.9, 0.47, 0.78, 1.23, 0.42, 0.62, 0.95, 0.24])
    add(a, circle(sx, sy, 48*scale), np.float32([68, 26, 4]) * flash)
    add(a, circle(sx, sy, 11*scale), np.float32([162, 162, 88]) * flash)
    ray = np.exp(-((Y - sy + 0.057*(X - sx)) / (0.85*scale))**2)
    add(a, ray * np.exp(-((X - sx)/(96*scale))**2), np.float32([179, 92, 27]) * flash)
    dust = np.zeros((H, W), "f")
    for i in range(36):
        px = (78 + i*241 % 558 + 9*np.sin(frame/24 + i) - x)*scale + W/2
        py = (205 + i*143 % 515 - frame*0.37 - y)*scale + H/2
        cv2.circle(dust, (round(px), round(py)), round((1 + i%3 * 0.4)*scale),
                   float(max(0, np.sin(i + frame/13))**3), -1)
    add(a, dust + 6 * cv2.GaussianBlur(dust, (0, 0), 3*scale), [190, 108, 34])
    if frame >= 88:
        sign_on(a, frame, x, y, scale)
    return expose(a, frame)


def tube():
    rgba = np.asarray(Image.open(ROOT / "art/tube.png").convert("RGBA"))
    face = rgba[..., :3].astype("f") * (rgba[..., 3:] / np.float32(255))
    face = cv2.copyMakeBorder(face, 0, 0, 320, 320, cv2.BORDER_REPLICATE)
    for frame, width in STEPS.items():
        s = W / width
        a = crop(face, 1520, 1170, width*2)
        # Continue the dark desktop below the cel, and spill light over each bezel.
        add(a, np.exp(-np.abs(Y - H/2 - 630*s) / (130*s)) * circle(W/2, H/2 + 630*s, 640*s),
            [4, 19, 27])
        add(a, circle(W/2, H/2, 610*s), [5, 25, 36])
        add(a, circle(W/2 + 322*s, H/2 + 316*s, 13*s), [188, 67, 11])
        bright = cv2.resize(a[..., 1], (135, 240), interpolation=cv2.INTER_AREA)
        bloom = cv2.GaussianBlur(np.maximum(0, bright - 143), (0, 0), 5*s)
        add(a, cv2.resize(bloom, (W, H)), [0.44, 0.66, 0.72])
        a += np.float32([4, 6, 13])
        line = 1 - 0.039 * (0.5 + 0.5*np.sin(Y*1.65/s))
        a = np.minimum(a, 255) * line[..., None]
        if frame == 161:
            a = 0.74 * a + np.float32([66, 67, 68])
        yield frame, expose(a, frame)


def cloudscape():
    """Paint a daylit void from the two cloud banks at the edges of the boat reference."""
    sky = np.empty((H, W, 3), "f")
    sky[:] = [10, 56, 100]
    add(sky, np.clip(Y/1300, 0, 1), [27, 111, 99])
    add(sky, circle(515, 955, 575), [126, 93, 53])
    add(sky, circle(781, 770, 234), [91, 39, 14])
    art = read("references/boat.jpg").astype("f")
    # Independent fields of depth, with the brushwork kept at its original aspect.
    for source, scale, x, y, flip in [
        (art[617:868, :229], 4.9, 0, 906, False),
        (art[636:867, 344:], 5.4, W, 786, False),
        (art[641:864, 358:][::-1], 3.3, W, -375, True),
        (art[620:861, :208][::-1], 4.1, 0, -370, True),
    ]:
        h, w = source.shape[:2]
        u = (X - x) / scale + (w if x else 0)
        v = (Y - y) / scale
        cloud = cv2.remap(source, *np.broadcast_arrays(u, v), cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)
        red, green, blue = cv2.split(cloud)
        mask = np.clip(1.65 - (green - red) / 49, 0, 1)
        mask *= np.clip((u if x else w-u) / 32, 0, 1) * np.clip(np.minimum(v, h-v) / 27, 0, 1)
        # Split the light into cool shadows, warm paper-white tops.
        shade = np.clip((red - 118) / 122, 0, 1)
        c = np.float32([18, 81, 121]) + shade[..., None] * np.float32([255, 179, 133])
        c += ((blue-green)*0.5)[..., None]
        if flip:
            c *= [0.8, 0.85, 0.94]
        sky += (c - sky) * mask[..., None]
    sky *= (1 - 0.56*np.clip((Y - 1330) / 570, 0, 1)**1.6)[..., None]
    for offset, width, power in [(-54, 36, 0.36), (0, 8, 0.36), (50, 76, 1), (147, 13, 0.7)]:
        ray = np.exp(-((X + 0.43*Y - 1120 - offset)/width)**2)
        add(sky, ray * power * np.clip(1-Y/1430, 0, 1), [102, 79, 40])
    return sky


def drift():
    sky = cloudscape()
    boy = np.asarray(Image.open(ROOT / "art/weightless.png").convert("RGBA"))
    rng = np.random.default_rng(3338)
    motes = rng.uniform([0, 0, 0, 0], [W, H, 1, 1], (208, 4))
    for i, r in enumerate([445, 356, 296, 266, 251, 240, 234]):
        # The white of the tube clears in three exposures, revealing a single bubble.
        f = SKY + 2*i
        cx, cy = 518 + 4*i, 991 - 11*i
        a = sky.copy()
        dust = np.zeros((H, W), "f")
        for x, y, z, phase in motes:
            sparkle = 0.6 + 0.38 * np.sin(phase*23 + i*0.37)
            point = (round(x - 4*z*i), round(y + 9*z*i))
            cv2.ellipse(dust, point, (1 + int(z**4*2), 2 + int(z**6*9)), 24, 0, 360, float(sparkle), -1)
        add(a, dust + 3*cv2.GaussianBlur(dust, (0, 0), 7), [255, 154, 49])
        dx, dy = (X-cx)/r, (Y-cy)/r
        d = np.sqrt(dx**2 + dy**2)
        theta = np.arctan2(dy, dx)
        inside = np.clip((1-d)*r, 0, 1)
        # Sky reflection and the thin colour fringes of a soap film.
        a += inside[..., None] * (np.float32([187, 244, 251]) - a) * 0.43
        add(a, inside * d**6, [-113, -70, -25])
        for n, col in enumerate(([245, 116, 53], [70, 212, 224], [249, 244, 210])):
            band = 0.978 - 0.019*n + 0.015*np.sin(4*theta + 0.32*i + n)
            shine = 0.59 + 0.4*np.cos(3*theta - 0.17*i + n*2.2)
            add(a, np.exp(-((d-band)*79)**2) * shine, col)
        add(a, np.exp(-((d-1)*r/1.65)**2), [135, 198, 210])
        for angle, length, radius, weight in [(-2.19, 0.42, 0.884, 0.049), (-2.71, 0.09, 0.85, 0.033),
                                               (0.94, 0.34, 0.92, 0.015), (1.63, 0.25, 0.84, 0.023)]:
            gleam = ((theta-angle-0.016*i)/length)**4 + ((d-radius)/weight)**2
            add(a, np.exp(-gleam), [195, 221, 216])
        matrix = cv2.getRotationMatrix2D((600, 600), -14 - 2.9*i, r/730)
        matrix[:, 2] += [cx-600, cy-600]
        figure = cv2.warpAffine(boy, matrix, (W, H), flags=cv2.INTER_CUBIC)
        a += (figure[..., :3] - a) * (figure[..., 3:] / np.float32(255))
        fx, fy = matrix @ [1032, 156, 1]
        add(a, circle(fx, fy, 0.16*r), [83, 16, -42])
        add(a, circle(fx, fy, 0.049*r), [221, 78, -103])
        add(a, circle(fx, fy, 0.02*r), [255, 253, 254])
        if i < 3:
            a += (255 - a) * [0.85, 0.42, 0.14][i]
        yield f, expose(a, f, 4.1)


def drawings():
    for frame, cel in paint():
        yield frame, room(frame, cel)
    yield from tube()
    yield from drift()


def frames(sheet=None):
    poses = iter(drawings() if sheet is None else sheet)
    start, previous = next(poses)
    if start != 0:
        raise ValueError("The first exposure must start at frame 0")
    for end, pose in poses:
        if not start < end < FRAMES:
            raise ValueError(f"Invalid exposure: {start} to {end}")
        yield from [previous] * (end - start)
        start, previous = end, pose
    yield from [previous] * (FRAMES - start)
