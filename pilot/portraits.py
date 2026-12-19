"""Local cel animation for the three locked portrait shots. Coordinates are native pixels."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(None)
def _art(name):
    path = Path(__file__).parent / "picks" / "film" / (name + ".png")
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def _ease(t, a, b):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


# Canthi, upper and lower extremum, and the side carrying the longer lashes.
# Include the cropped faces at both edges of the painting.
_EYES = (
    (391,1331,460,1343,1320,1356,-1), (520,1350,592,1336,1324,1359,1),
    (-21,1126,36,1141,1121,1148,-1), (85,1144,142,1133,1127,1152,1),
    (688,1095,733,1106,1088,1114,-1), (783,1108,828,1096,1091,1117,1),
    (303,989,363,1000,979,1009,-1), (414,1001,472,990,981,1010,1),
    (61,755,110,766,749,773,-1), (159,767,208,760,750,776,1),
    (474,777,516,784,770,791,-1), (552,784,596,775,768,790,1),
    (719,717,756,726,712,731,-1), (784,727,821,718,714,733,1),
    (322,607,352,613,602,617,-1), (385,612,417,599,596,612,1),
    (577,565,598,575,563,578,-1), (622,576,655,571,565,581,1),
    (20,571,48,562,560,574,1), (217,566,245,562,556,569,1),
    (498,484,521,492,482,495,-1), (540,491,562,482,480,493,1),
    (693,475,710,483,474,485,-1), (729,483,752,477,474,485,1),
    (795,550,816,556,548,558,-1),
    (93,471,111,480,470,483,-1), (122,483,145,475,474,485,1),
    (608,423,629,430,421,432,-1), (645,429,665,421,419,430,1),
    (424,415,444,420,413,422,-1), (462,419,480,413,411,421,1),
    (312,417,331,425,417,427,-1), (347,430,363,427,424,432,1),
    (20,396,35,401,396,403,-1), (45,402,59,398,396,403,1),
    (166,407,180,411,404,413,-1), (186,408,201,402,402,410,1),
)


@lru_cache(None)
def _crowd_cel(close):
    art = _art("crowd")
    if not close:
        return art
    out = art.copy()
    for x0, y0, x1, y1, top, bottom, side in _EYES:
        w, h = x1 - x0, bottom - top
        pad = max(3, round(w * .09))
        l, r = max(0, x0 - pad), min(816, x1 + pad)
        y, x = np.mgrid[top-pad:bottom+pad, l:r]
        u = (x - x0) / w
        arch = np.maximum(0, 4 * u * (1 - u)) ** .72
        axis = y0 + (y1 - y0) * u
        upper = axis + (top - (y0 + y1) / 2) * arch
        lower = axis + (bottom - (y0 + y1) / 2) * arch
        region = np.s_[top-pad:bottom+pad, l:r]
        eye = art[region]
        mask = ((y >= upper) & (y <= lower) & (u >= 0) & (u <= 1)).astype(np.uint8)
        mask = cv2.dilate(mask, np.ones((pad, pad), np.uint8))
        skin = cv2.inpaint(eye, mask, pad, cv2.INPAINT_NS).astype(np.float32)
        # Borrow broken brush texture from the cheek, with a lit plane below the fold.
        cheek = art[bottom:bottom+eye.shape[0], l:r].astype(np.float32)
        skin += .33 * (cheek - cv2.GaussianBlur(cheek, (5, 5), 0))
        skin *= (1 + .13 * arch * np.clip((y-upper)/h, 0, 1))[..., None]
        lash = upper + close * (lower - upper - .16 * h * arch)
        ink = np.maximum(eye.reshape(-1, 3)[eye.sum(2).argmin()], [32,21,22])
        weight = (.029 + .047 * arch + .028 * side * (2*u-1)) * h
        stroke = np.clip(weight + .7 - abs(y - lash), 0, 1) * (arch > 0)
        painted = skin * (1 - stroke[..., None]) + ink * stroke[..., None]
        alpha = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), .65)
        if close < 1:
            alpha *= np.clip(lash + weight + .8 - y, 0, 1)
        out[region] = np.clip(eye + (painted - eye) * alpha[..., None], 0, 255)
    return out


def crowd(t):
    # The nearest listener falls out of step on the last word of the question.
    frame = round(t * 5.25 * 12)
    phases = {0: .57, 1: 1, 2: 1, 3: .72, 4: .27}
    out = _crowd_cel(phases.get(frame - (35 if frame < 52 else 52), 0)).copy()
    if frame >= 52:
        out[1290:] = _crowd_cel(phases.get(frame-57, 0))[1290:]
    return out


def _mask(shape, points, blur):
    layer = np.zeros(shape, np.float32)
    cv2.fillPoly(layer, [np.int32(points)], 1)
    return cv2.GaussianBlur(layer, (0, 0), blur)


@lru_cache(None)
def _alone_rig():
    y, x = np.indices((820, 816), np.float32)
    y += 500
    head = _mask((1456, 816), [
        (222,806),(254,706),(343,570),(419,593),(465,548),(528,542),
        (603,589),(661,668),(680,778),(650,761),(678,837),(628,834),
        (647,902),(576,907),(513,1014),(468,1104),(363,1100),(295,985),
        (251,792),(236,828)], 9)[500:1320]
    # Pitch about the base of the neck. The fringe travels with the brow.
    pitch = head * (.25 + .75 * _ease(y, 710, 916)) * (1 - _ease(y, 980, 1118))
    chest = _mask((1456, 816), [
        (0,1180),(39,998),(129,922),(284,879),(558,889),(688,976),
        (749,1103),(814,1254),(553,1320),(165,1320),(0,1345)], 11)[500:1320]
    lift = (head * .55 + chest * (1 - head)) * (1 - _ease(y, 1040, 1300))
    # Pin both sides of the rigid window sill where they meet the hair.
    sill = _ease(abs(x-444), 110, 178) * _ease(y, 615, 682) * (1 - _ease(y, 797, 886))
    pitch *= 1 - sill
    lift *= 1 - sill
    light = np.zeros((1456, 816), np.float32)
    for cx, cy, sx, sy, power in [(415,1002,88,79,.68), (394,1324,138,60,1)]:
        yy, xx = np.ogrid[:1456, :816]
        light += power * np.exp(-.5 * (((xx-cx)/sx)**2 + ((yy-cy)/sy)**2))
    return x, y, pitch, lift, (light[800:, :, None] * [5, 12, 16]).astype(np.uint8)


@lru_cache(None)
def _downcast(closed):
    art = _art("alone").copy()
    if closed:
        # Preserve the strand of hair bisecting his shadowed eye.
        cv2.fillPoly(art, [np.int32([(341,890),(359,901),(396,902),(402,909),
                                    (397,917),(380,919),(360,914)])], (187,137,88))
        cv2.fillPoly(art, [np.int32([(344,895),(361,904),(384,905),(395,908),
                                    (386,914),(365,911)])], (225,174,115))
        cv2.fillPoly(art, [np.int32([(339,891),(356,904),(374,910),(400,911),
                                    (393,916),(370,915),(352,906)])], (40,29,19))
        for a,b in [(474,496),(507,533)]:
            eye = art[915:932,a:b]
            eye[:] = art[907:913,a:b].mean(0)
        cv2.polylines(art,[np.int32([(474,920),(488,926),(504,928),(520,925),
                                    (535,916)])], False, (34,26,17), 3)
    return art


def alone(t):
    f = round(t * 7.15 * 12)
    s = f / 12
    art = _downcast(17 <= f <= 19 or 40 <= f <= 44 or 75 <= f <= 76)
    out = art.copy()
    x, y, pitch, lift, light = _alone_rig()
    breath = float(4.5 * np.sin(1.58*s) + 1.5 * np.sin(3.16*s))
    drop = float(5 * _ease(s, 1.18, 1.95) + 10 * _ease(s, 2.7, 3.85) - 3 * _ease(s, 5, 6.6))
    out[500:1320] = cv2.remap(art, x + drop*.22*pitch - breath*(x-410)*lift/520,
                              y - drop*pitch + breath*lift, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    glow = .65 + .22*np.cos(2.3*s) + .12*np.sin(4*s)
    cv2.addWeighted(out[800:], 1, light, glow, 0, dst=out[800:])
    # Short rivulets, confined to the dark window glass.
    for x0, y0, start, distance in [(146,49,.2,59),(276,16,2.3,108),(456,264,.9,68),
                                     (550,334,3.6,91),(773,50,1.5,71),(269,275,4.7,98)]:
        d = round(distance * _ease(s, start, start+2.9))
        if 0 < d < distance:
            y1 = y0 + d
            k = min(1, d/9, (distance-d)/10)
            patch = out[y1-11:y1+4, x0-3:x0+4]
            bead = patch.copy()
            cv2.line(bead, (3,0), (3,11), (99,124,98), 1)
            cv2.ellipse(bead,(3,11),(2,3),0,0,360,(126,159,125),1)
            cv2.addWeighted(patch, 1-.56*k, bead, .56*k, 0, dst=patch)
    return out


@lru_cache(None)
def _hat_rig():
    y, x = np.indices((960, 816), np.float32)
    y += 390
    face = _mask((1456,816), [
        (110,831),(139,766),(240,706),(343,661),(373,557),(457,493),
        (522,444),(647,438),(754,538),(788,649),(830,659),(826,1043),
        (764,1053),(735,1168),(643,1283),(514,1282),(406,1182),
        (403,934),(310,938),(192,903),(136,873)], 8)[390:1350]
    # Hold the key and fingers perfectly still, easing into the moving cheek.
    edge = 398 + 28 * _ease(y, 880, 965)
    hand = (1 - _ease(x, edge, edge+60)) * _ease(y, 682, 770)
    nod = face * (1-hand) * (.32 + .68*_ease(y, 450, 806)) * (1-_ease(y, 1060, 1325))
    return x, y, nod


def _say(art, amount):
    if amount <= 0:
        return
    y, x = np.indices((210, 238), np.float32)
    x += 450
    y += 1080
    # Separate the painted lips at their seam, carrying the chin down less.
    seam = 1131 + .055*(x-490)
    arch = np.maximum(0, 1-((x-570)/86)**2)**1.5
    gap = amount * arch
    dy = np.clip(y-seam, 0, gap) - .18*gap*_ease(y, 1090, 1125)
    dy *= 1 - _ease(y, 1158, 1287)
    lips = cv2.remap(art, x, y-dy, cv2.INTER_LINEAR)
    inside = (y > seam-.18*gap) & (y < seam+.82*gap)
    lips[inside] = (46, 19, 21)
    lips[inside & (y > seam+.54*gap) & (arch > .6)] = (100,44,38)
    art[1080:1290,450:688] = lips


def _glint(out, s):
    power = float(np.interp(s, [2.35,2.55,2.74,2.88,3.26], [0,.14,1,.48,0]))
    if not power:
        return
    patch = out[740:846,284:390]
    shine = patch.copy()
    radius = round(6 + 27*power)
    points = [(53,53-radius),(56,50),(53+radius,53),(56,56),
              (53,53+radius),(50,56),(53-radius,53),(50,50)]
    cv2.fillPoly(shine,[np.int32(points)],(255,252,200),cv2.LINE_AA)
    cv2.circle(shine,(53,53),4,(255,255,240),-1,cv2.LINE_AA)
    cv2.addWeighted(patch, 1-power, shine, power, 0, dst=patch)


def hat(t):
    s = round(t * 3.8 * 12) / 12
    art = _art("hat").copy()
    opening = np.interp(s, [0,.1,.24,.41,.55,.7,.84,1.04,1.18,1.34,1.55,
                            2.18,2.31,2.47,2.61,2.71,2.85,2.97,3.12,3.25,3.44,3.7],
                           [0,0,12,4,10,0,6,17,0,19,0, 0,12,6,13,0,15,0,11,4,16,0])
    _say(art, float(opening))
    x, y, nod = _hat_rig()
    dip = float(14 * (_ease(s,.44,.96) - .89*_ease(s,1.04,1.65)))
    art[390:1350] = cv2.remap(art, x + .15*dip*nod, y - dip*nod, cv2.INTER_LINEAR)
    _glint(art, s)
    return art
