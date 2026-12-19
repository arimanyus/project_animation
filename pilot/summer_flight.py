"""The first drawing on the other side of the screen."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def layers(art):
    # Trace the cel in the original painting, including both shoes.
    outline = [(234,86),(238,55),(253,36),(277,30),(304,36),(320,50),
               (329,68),(325,97),(315,109),(298,114),(290,128),(276,131),
               (278,140),(304,154),(333,229),(373,261),(394,259),(411,269),
               (412,274),(399,271),(412,286),(409,295),(391,301),(378,295),
               (364,279),(311,248),(290,259),(273,235),(262,274),(244,297),
               (223,325),(213,353),(198,360),(151,416),(130,433),(139,437),
               (143,450),(137,463),(86,485),(73,474),(78,460),(99,441),
               (124,405),(165,355),(154,342),(160,313),(145,321),(86,404),
               (92,416),(62,455),(48,444),(51,422),(47,402),(60,381),
               (72,378),(79,390),(91,356),(114,312),(107,289),(128,232),
               (165,177),(164,168),(127,172),(123,155),(74,150),(51,161),
               (33,151),(35,131),(46,126),(70,134),(138,123),(173,107),
               (210,105),(237,113),(241,105),(232,98)]
    mask = np.zeros(art.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.int32(outline) + (160, 700)], 255, cv2.LINE_AA)
    # Warm skin/shirt and dark hair/shorts against pale green clouds.
    red, green, _ = cv2.split(art)
    mask[(red <= green) & (green > 126) & (np.arange(len(mask))[:, None] < 1079)] = 0
    cel = np.dstack((art, cv2.GaussianBlur(mask, (3, 3), .7)))
    sky = art.copy()
    cv2.circle(mask, (605, 273), 82, 255, -1)
    for y, dx, dy in [(slice(125, 420), -215, -104), (slice(690, 1220), 220, 91)]:
        patch = np.roll(art, (-dy, -dx), axis=(0, 1))[y]
        if dx > 0:
            # Skip past the entire silhouette, including the outstretched arm.
            blend = np.clip((np.arange(376, dtype="f") - 353) / 22, 0, 1)[:, None]
            patch[:, :376] = art[872:1402, 440:] * (1 - blend) + patch[:, :376] * blend
        alpha = cv2.dilate(mask[y], np.ones((27, 27), np.uint8))
        alpha = cv2.GaussianBlur(alpha, (0, 0), 4)[..., None] / np.float32(255)
        sky[y] = art[y] * (1 - alpha) + patch * alpha
    return sky, cel


def flight(locked=False, last_pose=177):
    art = np.asarray(Image.open(Path(__file__).parent / "picks/summer/flight.png").convert("RGB"))
    sky, cel = layers(art)
    y, x = np.indices(art.shape[:2], np.float32)
    # Lift the brushwork from the painting's small bubble for the new glass.
    light = cv2.cvtColor(art, cv2.COLOR_RGB2GRAY).astype("f")
    exposures = range(159, last_pose + 1, 3 if locked else 2)
    for f in exposures:
        progress = (f - 159) / (last_pose - 159)
        # The figure settles inside the rising bubble on a separate, eased beat.
        t = .55 + .45 * progress if locked else progress
        ease = 1 - (1 - t) ** 2
        if locked:
            dx, dy = x - (399 + 16 * progress), y - (824 - 65 * progress)
            r = 289
            frame = sky.astype("f")
        else:
            dx, dy = x - (354 + ease * 55), y - (937 - ease * 150)
            r = 303 - ease * 14
        u, v = dx / r, dy / r
        dist = np.hypot(u, v)
        if not locked:
            bend = np.maximum(0, 1 - dist**2) ** .5 * .17
            frame = cv2.remap(sky, x - dx * bend - x * ease * .031, y - dy * bend - y * ease * .044,
                              cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).astype("f")

        bank = .105 - .19 * ease
        a, b = np.float32([np.cos(bank), np.sin(bank)]) / .79
        cx = a * dx + b * dy + 377
        cy = a * dy - b * dx + 952 + np.float32(7 * np.cos(t * np.pi))
        cy += np.maximum(abs(cx - 373) - 90, 0) * (.1 * np.sin(t * 3.6 - 1))
        boy = cv2.remap(cel, cx, cy, cv2.INTER_CUBIC)
        frame += (boy[:, :, :3] - frame) * (boy[:, :, 3:] / np.float32(255))

        roll = .68 - .11 * ease
        a, b = np.float32([74 * np.cos(roll), 74 * np.sin(roll)])
        glints = cv2.remap(light, 605 + a * u + b * v, 273 + a * v - b * u,
                           cv2.INTER_LINEAR)
        edge = np.clip((1.017 - dist) * 65, 0, 1)
        shine = np.clip((glints - 67) / 185, 0, 1) ** 1.45
        film = np.clip((dist - .68) * 3.2, 0, 1)
        frame += ((shine + .045) * edge)[..., None] * (np.float32([255, 255, 235]) - frame)
        frame += (film * edge)[..., None] * np.stack((18 * u - 15, -5 * v, 17 * v), axis=2)
        frame -= np.exp(-((dist - 1.008) / .011)**2)[..., None] * np.float32([48, 32, 37])
        if not locked and f == 159:
            frame += .58 * (np.float32([255, 254, 240]) - frame)
        yield f, cv2.resize(frame[3:-3].clip(0, 255).astype("uint8"),
                            (1080, 1920), interpolation=cv2.INTER_CUBIC)
