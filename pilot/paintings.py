"""Limited animation, drawn in 574 × 1024 layout coordinates on the original plates."""

from functools import lru_cache
from math import cos, pi, sin

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from opening import ROOT, read
from summer import X, Y
from summer_flight import layers

S = 1456 / 1024
SIZE = (816, 1456)
v, u = np.mgrid[:1024:2, :574:2].astype("f")


def point(x, y):
    return round(S*x), round(S*y)


def ease(t):
    t = min(1, max(0, t))
    return t*t*(3 - 2*t)


@lru_cache(maxsize=3)
def plate(name):
    return read(f"picks/film/{name}.png")


@lru_cache(maxsize=32)
def soft(x, y, w, h):
    return np.exp(-((u-x)/w)**2 - ((v-y)/h)**2)


def bend(a, dx, dy):
    """Displacement at the moving joints only. Outside the mattes pixels stay put."""
    return cv2.remap(a, X - cv2.resize(dx*S, SIZE), Y - cv2.resize(dy*S, SIZE),
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def light(a, x, y, radius, color):
    x, y = point(x, y)
    r = round(S*radius*2)
    area = np.s_[max(0, y-r):y+r, max(0, x-r):x+r]
    d = (X[area]-x)**2 + (Y[area]-y)**2
    halo = np.exp(-d/(radius*S)**2)
    a[area] = cv2.add(a[area], halo[..., None]*np.float32(color), dtype=cv2.CV_8U)


def spark(a, x, y, strength, size=1):
    if strength <= .04:
        return
    light(a, x, y, size*11, np.float32([119, 76, 14])*strength)
    cv2.circle(a, point(x, y), max(1, round(size*3*strength)), (255, 244, 156), -1, cv2.LINE_AA)


def summer_air(a, t, count, low=0, high=1024):
    for i in range(count):
        x = (i*117 + 55*t + 12*sin(6*t+i)) % 574
        y = low + (i*193 - 45*t + 7*cos(i+10*t)) % (high-low)
        spark(a, x, y, max(0, sin(13*t+i*17))**3, .42 + .28*(i % 3))


@lru_cache(maxsize=1)
def traveler():
    _, boy = layers(read("picks/summer/flight.png"))
    return cv2.resize(boy[720:1196, 181:586], (97, 114), interpolation=cv2.INTER_AREA)


def bubbles(t):
    dx, dy = np.zeros_like(u), np.zeros_like(v)
    for i, (x, y, r) in enumerate([(96, 623, 72), (131, 321, 46), (475, 89, 49),
                                   (176, 446, 33), (313, 205, 22), (351, 132, 27),
                                   (77, 493, 32), (360, 264, 23), (420, 545, 53)]):
        mask = np.clip(1.9 - np.hypot(u-x, v-y)/r, 0, 1)
        dx += mask*(8*sin(i*7+t*4) + 5*t)
        dy -= mask*((13+i%4*3)*t + 5*sin(5*t+i))
    a = bend(plate("bubbles"), dx, dy)
    x, y = point(96 + 8*sin(4*t) + 5*t, 623 - 13*t - 5*sin(5*t))
    boy = traveler()
    dest = a[y-57:y+57, x-48:x+49]
    dest[:] = dest + (boy[:, :, :3].astype("f")-dest)*(boy[:, :, 3:]/290.)
    light(a, 100, 599, 68, [35, 21, 4])
    summer_air(a, t, 34)
    return a


@lru_cache(maxsize=1)
def field():
    # Lift the painted firefly off the boy's palm, retaining its pool of light.
    a = plate("firefly")
    mask = np.zeros(a.shape[:2], "uint8")
    cv2.ellipse(mask, point(229, 742), (26, 22), 0, 0, 360, 255, -1)
    return cv2.inpaint(a, mask, 6, cv2.INPAINT_TELEA)


def firefly(t):
    rise = ease((t-.15)/.78)
    grass = (soft(85, 800, 101, 247) + soft(541, 845, 55, 255))*np.sin(.021*v+10*t)
    face = soft(327, 620, 120, 106)
    palm = soft(234, 778, 46, 68)
    a = bend(field(), grass*7 - rise*face*9 - palm*8*rise,
             face*(4*sin(5*t)-7*rise) + palm*12*rise)
    x, y = 229-85*rise+12*sin(12*t), 741-188*rise+5*sin(18*t)
    summer_air(a, t, 59, 315, 1008)
    light(a, 239, 782, 87, np.float32([44, 25, 0])*(1-rise))
    light(a, x, y, 36, [81, 67, 10])
    spark(a, x, y, .87+.12*sin(24*t), 2.6)
    return a


def performances(name, poses):
    """Use the moving parts of the two silent takes over the untouched holds."""
    if name == "friend":
        outline = [(0, 478), (90, 497), (80, 323), (401, 320), (409, 440),
                   (544, 471), (490, 838), (397, 929), (0, 985)]
    else:
        outline = [(156, 548), (391, 565), (403, 953), (277, 984), (158, 967)]
    mask = np.zeros((1456, 816), "f")
    cv2.fillPoly(mask, [np.int32(np.array(outline)*S)], 1)
    mask = cv2.GaussianBlur(mask, (0, 0), 9)[..., None]
    base = plate(name).astype("f")
    take = cv2.VideoCapture(str(ROOT / "media" / f"{name}.mp4"))
    current = -1
    try:
        for t in poses:
            target = round(72*min(1, t*1.04))
            while current < target:
                if not take.grab():
                    raise ValueError(f"Missing {name} pose {target}")
                current += 1
            cel = cv2.cvtColor(take.retrieve()[1], cv2.COLOR_BGR2RGB)
            a = (base + mask*(cv2.resize(cel, SIZE, interpolation=cv2.INTER_CUBIC)-base)).astype("uint8")
            if name == "friend":
                light(a, 351, 570, 142, [5, 19+5*sin(9*t), 29+6*sin(9*t)])
            else:
                summer_air(a, t, 46)
            yield a
    finally:
        take.release()


def laptop(seconds, scene):
    """Three visits to the same forum. Only the phosphors and plants change."""
    leaf = soft(110, 86, 188, 98) + soft(506, 661, 38, 186)
    a = bend(plate("laptop"), leaf*4*sin(seconds*3), leaf*2*cos(seconds*4))
    tint = [.54, .63, .78] if scene == "invitation" else [.42, .54, .68]
    a = cv2.transform(a, np.diag(np.float32(tint)))
    im = Image.new("RGB", (500, 192), (7, 27, 36))
    pen = ImageDraw.Draw(im)
    gold, mint, blue = (255, 212, 119), (163, 243, 229), (115, 182, 198)

    def line(y, text, color, size=36):
        pen.text((22, y), text, font=ImageFont.truetype("consolab.ttf", size), fill=color, anchor="lt")

    cursor = "_" if seconds % 1 < .56 else ""
    if scene == "invitation":
        line(12, "02:30 AM", blue, 28)
        line(49, "I'll be in your city", gold)
        line(90, "next week.", gold)
        reply = "We should meet up!"[:int(max(0, seconds-2.21)*28)]
        line(140, reply + cursor, mint)
    elif scene == "hello":
        line(12, "Connecting to forum..." if seconds < 1.26 else "Forum", blue, 30)
        n = sum(seconds >= k for k in (.14, .36, .54, .67, .91, 1.26))
        line(51, "Hello?"[:n] + (cursor if seconds < 3.45 else ""), gold, 42)
        if seconds >= 3.45:
            line(105, "Hey, I saw you", mint)
            line(145, "were online.", mint)
    elif seconds < 3.55:
        line(13, "Forum", blue, 28)
        line(54, "I assume accounts", gold)
        line(96, "are fake unless", gold)
        line(138, "I know them IRL." + cursor, gold)
    else:
        line(13, "Forum", blue, 28)
        line(53, "Or if a friend", mint)
        line(94, "vouches for them.", mint)
        line(141, "Friends of friends?"[:int((seconds-3.55)*12)] + cursor, gold)
    corners = np.float32([[101, 276], [456, 276], [443, 414], [113, 414]])*S
    src = np.float32([[0, 0], [500, 0], [500, 192], [0, 192]])
    raster = np.asarray(im).copy()
    raster[::3] = raster[::3]*.84
    raster = cv2.addWeighted(raster, 1, cv2.GaussianBlur(raster, (0, 0), 3), .32, 0)
    cv2.warpPerspective(raster, cv2.getPerspectiveTransform(src, corners), SIZE,
                        dst=a, borderMode=cv2.BORDER_TRANSPARENT)
    light(a, 278, 356, 181, [1, 14, 21])
    return a


def invitation(t):
    return laptop(t*3.9, "invitation")


def hello(t):
    return laptop(t*5.62, "hello")


def trust(t):
    return laptop(t*6.7, "trust")


def balcony(t):
    head = soft(297, 628, 61, 71)
    slouch = ease((t-.26)/.45)
    arm = soft(224, 697, 21, 15)
    a = bend(plate("balcony"), -6*head*slouch + arm*3*sin(8*t),
             head*12*slouch + soft(298, 758, 86, 65)*sin(6*t)*4 - arm*4*slouch)
    for i in range(62):
        x, y = (173*i-26*t) % 574, (417*i+1920*t) % 640
        if x > 121 and y < 516:
            cv2.line(a, point(x, y), point(x-1, y+8), (78, 102, 101), 1, cv2.LINE_AA)
    light(a, 238, 642, 94, np.float32([12, 36, 62])*(1-.74*slouch))
    return a


def forum(t):
    dx, dy = np.zeros_like(u), np.zeros_like(v)
    for i, (x, y) in enumerate([(144, 591), (224, 531), (366, 531), (428, 610),
                                (323, 654), (192, 665)]):
        head = soft(x, y, 31, 38)
        dx += head*4*sin(5*t+i)
        dy += head*(3*sin(9*t+2*i) + 4*sin(15*t+i)**4)
    a = bend(plate("forum"), dx, dy)
    light(a, 272, 632, 145, np.float32([39, 20, 4])*(1+.12*sin(19*t)))
    for i in range(18):
        age = (t*1.4+i*.37) % 1
        spark(a, 272 + (16+51*age)*sin(i+age*4), 610-230*age, sin(pi*age), .76)
    return a


def threads(a, t, nodes, edges):
    """A message leaves one window and arrives at the next, lighting a new link."""
    ink = np.zeros(a.shape[:2], np.uint8)
    for i, (src, dst) in enumerate(edges):
        k = ease((t-.71*i/len(edges))/.24)
        if k == 0:
            continue
        p = np.linspace(0, k, 65, dtype="f")[:, None]
        path = nodes[src]*(1-p) + nodes[dst]*p
        path[:, 1] -= 37*np.sin(pi*p[:, 0])
        cv2.polylines(ink, [np.int32(path*S)], False, 174, 2, cv2.LINE_AA)
        spark(a, *path[-1], .91, 1.65)
    halo = cv2.GaussianBlur(ink, (0, 0), 5)
    for c, amount in enumerate((1.22, .82, .32)):
        a[..., c] = cv2.addWeighted(a[..., c], 1, cv2.add(ink, halo), amount, 0)


def links(t):
    a = plate("links").copy()
    nodes = np.float32([(261, 804), (169, 531), (394, 576), (323, 466), (170, 318),
                        (359, 329), (75, 205), (266, 222), (386, 213), (540, 236)])
    threads(a, t, nodes, [(0, 1), (0, 2), (1, 2), (2, 3), (1, 3), (3, 4), (3, 5),
                         (5, 4), (4, 6), (4, 7), (5, 8), (7, 8), (8, 9)])
    summer_air(a, t, 23)
    return a


def walls(t):
    a = plate("walls").copy()
    nodes = np.float32([(272, 868), (278, 630), (190, 447), (480, 386), (187, 352),
                        (54, 254), (425, 156), (478, 536), (33, 687)])
    threads(a, 1-ease((t-.06)/.56), nodes, [(1, 5), (1, 6), (1, 7), (1, 8),
                                          (0, 1), (1, 2), (1, 3), (2, 4), (2, 3)])
    for i, (x, y) in enumerate([(82, 329), (452, 233), (464, 643)]):
        power = ease((t-.27-i*.11)/.21)
        ink = np.zeros((80, 80), np.uint8)
        if i == 0:
            cv2.putText(ink, "f", (24, 66), cv2.FONT_HERSHEY_DUPLEX, 2, 240, 6, cv2.LINE_AA)
        elif i == 1:
            cv2.fillConvexPoly(ink, np.int32([[24, 16], [63, 40], [24, 64]]), 255, cv2.LINE_AA)
        else:
            cv2.rectangle(ink, (14, 14), (66, 66), 255, 5, cv2.LINE_AA)
            cv2.circle(ink, (40, 40), 14, 255, 5, cv2.LINE_AA)
            cv2.circle(ink, (59, 23), 3, 255, -1)
        stamp = cv2.warpAffine(ink, np.float32([[.74, 0, 9], [-.31, 1, 12]]), (80, 80))
        x, y = point(x, y)
        area = a[y-40:y+40, x-40:x+40]
        area[:] = area + (np.float32([19, 49, 63])-area)*(stamp[..., None]*(power/275))
    return a


def map_table(t):
    bounce = max(0, 1-abs(t-.375)*6)
    dice = soft(386, 838, 28, 33) + soft(238, 884, 30, 31)
    a = bend(plate("map"), dice*5*bounce, -dice*10*bounce)
    for i, (x, y) in enumerate([(104, 90), (116, 105), (240, 117), (160, 194), (190, 258),
                                (293, 254), (351, 183), (408, 205), (440, 228), (398, 278)]):
        spark(a, x, y, .58+.4*sin(7*t-i*.63), 2.1)
    return a


def chair(t):
    curtains = soft(29, 593, 45, 332) + soft(531, 570, 47, 320)
    wind = np.sin(6*t-v/130)*curtains
    a = bend(plate("chair"), wind*10, -wind*4)
    summer_air(a, t, 24)
    return a
