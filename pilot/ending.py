"""Locked-off closing shots. Coordinates are in the original paintings."""

from functools import cache
from math import pi, sin
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _painting(name):
    path = Path(__file__).parent / "picks" / "film" / f"{name}.png"
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


@cache
def _road_layers():
    plate = _painting("road")
    area = plate[1020:1220, 220:420]
    mask = np.zeros(area.shape[:2], np.uint8)
    outline = [
        (302, 1054), (317, 1054), (324, 1043), (336, 1040), (378, 1040),
        (406, 1045), (407, 1055), (411, 1057), (410, 1065), (407, 1066),
        (397, 1174), (397, 1192), (393, 1194), (390, 1202), (277, 1201),
        (264, 1193), (244, 1192), (242, 1186), (248, 1167), (290, 1095),
        (302, 1091), (313, 1063), (302, 1062),
    ]
    cv2.fillPoly(mask, [np.array(outline, np.int32) - np.int32([220, 1020])], 255)

    # Borrow clean pavement from farther up the lane, following the white edge.
    y, x = np.indices(mask.shape, np.float32)
    edge = 119 - .58*y + .00083*y*y
    sx = 403 - .37*y + .51*(x - edge)
    patch = cv2.remap(plate, sx, 926 + .555*y, cv2.INTER_LINEAR)
    lower = cv2.remap(plate, 256 + .8*x, 1211 + .17*(y - 90), cv2.INTER_LINEAR)
    mix = ((y - 100) / 80).clip(0, 1)[..., None]
    patch = patch * (1 - mix) + lower * mix
    feather = cv2.GaussianBlur(cv2.dilate(mask, np.ones((17, 17), np.uint8)), (11, 11), 2)
    alpha = feather[..., None].astype(np.float32) / 255
    # Store paint relative to the underlying asphalt: cast shadow and soft
    # antialiased edges travel with the tires without a light-colored fringe.
    paint = (area - patch) * alpha
    opacity = (-paint[..., 1:2] / 142).clip(0, 1)
    body = ((x > 67) & (y > 150) & (x < 174) & (y < 163))
    opacity[body] = 1
    area[:] = np.rint(area - paint).clip(0, 255)
    return plate, np.dstack((paint + opacity * patch, opacity))


def road(t):
    t = float(t)
    plate, paint = _road_layers()
    out = plate.copy()
    scale = 1 / (1 + 1.24*t)
    distance = 350 * 2.24*t * scale
    turn = distance / 350
    cx = 341 + distance * (.112 + .00095*distance) - 8*sin(pi*turn)**2
    cy = 1191 - distance

    # Inverse projection about the rear axle. The roof foreshortens while
    # the visible passenger side opens up; the hatch stays upright.
    left, top = int(cx - 125*scale), int(cy - 182*scale)
    w, h = int(255*scale), int(218*scale)
    y, x = np.indices((h, w), np.float32)
    x = (x + left - cx) / scale
    y = (y + top - cy) / scale - .15*turn*x
    dx, dy = 45*turn, 39*turn
    roof = (-82 - y) / (86 - dy)
    side = (x - 32 - .25*(y + 82)) / (47 + dx - .25*dy)
    depth = np.maximum(roof, side).clip(0, 1)
    car = cv2.remap(paint, x + 121 - dx*depth, y + 171 - dy*depth, cv2.INTER_LINEAR)
    area = out[top:top+h, left:left+w]
    area[:] = np.rint(area * (1 - car[..., 3:]) + car[..., :3]).clip(0, 255)
    return out


@cache
def _night():
    plate = _painting("stars")
    # Lift the still streak so the later, brighter meteor can trace its path.
    sky = plate[64:211, 320:510]
    mask = np.zeros(sky.shape[:2], np.uint8)
    cv2.line(mask, (20, 24), (163, 124), 255, 19)
    sky[:] = cv2.inpaint(sky, mask, 4, cv2.INPAINT_NS)
    return plate


@cache
def _trail(x0, y0, x1, y1):
    region = np.s_[y0-15:y1+16, x0-15:x1+16]
    y, x = np.mgrid[-15:y1-y0+16, -15:x1-x0+16].astype(np.float32)
    dx, dy = x1 - x0, y1 - y0
    length = float(np.hypot(dx, dy))
    along = (x*dx + y*dy) / length
    # Break up the fine line slightly, like the brushwork of the painting.
    across = (y*dx - x*dy) / length + .34*np.sin(along*.28) + .16*np.sin(along*1.7)
    u = along / length
    envelope = np.clip(np.minimum(4*u, 5*(1-u)), 0, 1)
    return region, u, across, envelope * (.92 + .08*np.sin(along*.76))


def _meteor(out, phase, path, strength):
    if not 0 < phase < 1.7:
        return
    region, u, across, luminosity = _trail(*path)
    age = phase - u
    fade = np.clip(1 - age / .7, 0, 1)
    width = .55 + 1.65*fade
    d2 = across**2 + (np.minimum(age, 0)*250)**2
    glow = np.exp(-d2 / (2*width**2)) + .22*np.exp(-d2 / 96)
    glow += .7*np.exp(-((age*300)**2 + across**2)/29)
    light = (strength * luminosity * fade**2 * glow)[..., None]
    out[region] = np.minimum(255, out[region] + np.rint(light * (201, 177, 120)))


@cache
def _glow():
    y, x = np.mgrid[-14:15, -14:15].astype(np.float32)
    r2 = (x*x + y*y)[..., None]
    return np.exp(-r2 / 4), np.exp(-r2 / 56)


def stars(t):
    out = _night().copy()
    seconds = 5.6*float(t)
    _meteor(out, (seconds - .58) / .78, (302, 209, 498, 334), .95)
    _meteor(out, (seconds - 1.85) / .66, (210, 110, 338, 201), .54)
    _meteor(out, (seconds - 2.83) / 1.04, (242, 20, 540, 228), 1.24)

    core, halo = _glow()
    points = [(217, 97), (298, 154), (326, 60), (453, 50), (490, 36),
              (518, 145), (337, 236), (478, 260), (445, 270), (259, 354),
              (329, 383), (527, 317), (403, 479), (315, 453), (487, 401)]
    for i, (x, y) in enumerate(points):
        pulse = sin(seconds * (2.1 + .42*(i % 6)) + 4*i)
        patch = out[y-14:y+15, x-14:x+15]
        light = 44*pulse*core + 11*max(0, pulse)**2*halo
        patch[:] = np.clip(patch + np.rint(light), 0, 255)

    # Short, overlapping rises over the grass; each light dies on its own.
    lights = [(144, 1172, .22), (638, 1113, .65), (361, 1020, 1.14),
              (104, 1249, 1.62), (701, 1177, 1.94), (203, 1075, 2.48),
              (534, 1069, 2.91), (171, 1198, 3.56), (653, 1142, 4.12),
              (283, 1050, 4.64), (123, 1266, 5.14), (728, 1113, 5.61)]
    for i, (x, y, peak) in enumerate(lights):
        age = (seconds - peak) / (.88 + .11*(i % 4))
        if abs(age) >= 1:
            continue
        x += round(6*sin(2*age + i))
        y -= round(11*age + 2*sin(3*age + i))
        patch = out[y-14:y+15, x-14:x+15]
        light = (core + .18*halo) * (1 - age**2)**2
        patch[:] = np.minimum(255, patch + np.rint(light * (124, 113, 39)))
    return out
