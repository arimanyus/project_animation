"""Held summer drawings. All puppet coordinates are in the 816 × 1456 paintings."""

from functools import lru_cache
from math import sin

import cv2
import numpy as np

from opening import H, W, add, crop, lettering, read
from sound import PRESS, WELCOME
from summer_flight import flight

Y, X = np.indices((1456, 816), np.float32)


def key(f, frames, values):
    return float(np.interp(f, frames, values))


def spot(x, y, rx, ry):
    return np.exp(-(((X - x) / rx)**2 + ((Y - y) / ry)**2))


def matte(points, feather=1):
    mask = np.zeros(X.shape, "f")
    cv2.fillPoly(mask, [np.int32(points)], 1)
    return cv2.GaussianBlur(mask, (0, 0), feather)


def move(a, dx, dy):
    return cv2.remap(a, X - dx, Y - dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def pollen(a, f, count, locked=False):
    if locked:
        count //= 3
        f *= .55
    dust = np.zeros(X.shape, "f")
    for i in range(count):
        x = round((i * 317 + 17 * sin(f / 16 + i) + .76*f) % 816)
        y = round((i * 193 - f * (.3 + .26*(i % 4))) % 1456)
        cv2.ellipse(dust, (x, y), (1 + i % 2, 1 + i % 4), 40, 0, 360,
                    max(0, sin(i * 17 + f / 10))**2, -1)
    add(a, dust + 3 * cv2.GaussianBlur(dust, (0, 0), 4),
        [106, 70, 24] if locked else [205, 135, 47])


def window(locked=False):
    art = read("picks/summer/hills.png")
    curtain = spot(656, 1070, 71, 625) * np.clip((1296-Y)/72, 0, 1)
    head = spot(523, 846, 92, 114)
    if locked:
        sunlight = spot(360, 402, 284, 326)
        for f, turn in [(0, 0), (3, .08), (6, .39), (9, .86)]:
            wind = curtain * 8 * np.sin(Y/162 + f*.11)
            a = move(art, wind - 13*turn*head, 5*turn*head).astype("f")
            add(a, sunlight, [33, 23, 9])
            pollen(a, f, 74, locked)
            yield f, crop(a, 408, 729, 810)
        return
    sky = matte([(206, 95), (628, 95), (628, 747), (207, 789)], 12)
    for f, turn, width in [(0, 0, 810), (2, 0, 790), (4, .06, 765), (6, .18, 732),
                           (8, .47, 702), (10, 1, 683)]:
        wind = curtain * (16 + 14*sin(f*.28)) * np.sin(Y/162 + f*.23)
        dx = wind - sky * f * 1.7 - 17*turn*head
        dy = 7*turn*head - curtain * (11 + f) - spot(525, 948, 86, 80)*7*sin(f*.33)
        a = move(art, dx, dy).astype("f")
        add(a, spot(328 + 12*f, 402, 284, 326), [33, 23, 9])
        pollen(a, f, 74)
        yield f, crop(a, 408 + f*5, 729 + 5*f, width)


def eyelids(art, shut):
    """Carry the brush texture of the skin over the eye; ink the moving lash."""
    if not shut:
        return art
    a = art.copy()
    for x, y, w, h, tilt in [(278, 819, 26, 28, 7), (403, 842, 40, 31, 2)]:
        u = np.linspace(-1, 1, 56)
        base = y + tilt*u
        arch = (1 - u*u)**.69
        top = base - h*arch - 4
        lower = base + (shut*1.45 - 1)*h*arch + 1
        edge = np.column_stack((x + w*u, lower))
        cap = np.column_stack((x + w*u, top))
        cover = matte(np.vstack((cap, edge[::-1])), 1)
        if shut == 1:
            cv2.ellipse(cover, (x, y-3), (w, 22), 5, 0, 360, 1, -1)
        region = np.s_[y-40:y+30, x-w-3:x+w+3]
        skin = art[y-48:y-30, x-w-3:x+w+3]
        shade = cv2.resize(skin, (2*w+6, 70)).astype("f")
        shade += np.linspace(-2, 14, 70)[:, None, None]
        a[region] = art[region] + (shade - art[region])*cover[region][..., None]
        edge[:, 1] -= 1
        lash = edge.copy()
        lash[:, 1] += 5*arch
        cv2.fillPoly(a, [np.int32(np.vstack((edge, lash[::-1])))], (34, 27, 24), cv2.LINE_AA)
    return a


def speak(art, gap, roundness, grin):
    """Change the aperture along the original diagonal seam, preserving teeth and lips."""
    box = np.s_[923:1087, 228:406]
    x, y = X[box], Y[box]
    cheek = np.exp(-((x-305)/53)**4 - ((y-980)/42)**4)
    u = x + roundness * (x-301) * cheek
    seam = 976 + .205*(u-299) + .0045*(u-299)**2
    half = 7.6 * np.maximum(0, 1-((u-298)/34)**2)
    lift = grin*26*np.exp(-((x-340)/23)**2 - ((y-982)/43)**2)
    d = y - seam - (gap-1)*half*.68 + lift
    falloff = np.clip(np.minimum(1087-y, y-923)/34, 0, 1)
    v = y + (lift - (gap-1)*(.68*half + np.clip(d/gap, -half, half)))*falloff
    a = art.copy()
    a[box] = cv2.remap(art, u, v, cv2.INTER_CUBIC)
    return a


def question(locked=False):
    art = read("picks/summer/ask.png")
    cloud = matte([(235, 0), (815, 0), (815, 524), (657, 534), (398, 447), (235, 504)], 25)
    cloud *= np.clip((X-234)/118, 0, 1)
    head = matte([(233, 452), (728, 480), (756, 915), (579, 1083),
                  (295, 1103), (254, 986), (249, 780), (151, 634)], 38)
    brows = spot(405, 770, 65, 31) + spot(270, 748, 43, 25)
    eyes = spot(412, 840, 24, 15) + spot(287, 816, 17, 14)
    fringe = spot(270, 612, 105, 110) + spot(574, 561, 151, 85)
    # The open vowel in "I", rounded "go", two beats in "online?", then listen.
    mouths = [(12, .45, 0), (14, 1.55, 0), (16, .49, 0), (18, 2.18, 0),
              (20, 1.15, 0), (22, 1.46, .54), (24, 2, .39), (26, .66, .15),
              (28, .91, 0), (30, 2.28, 0), (32, 1.69, 0), (34, .91, 0), (36, .46, 0)]
    for f, gap, rounded in mouths + [(i, .14, 0) for i in (38, 41, 44, 46, 48, 50, 52, 55, 57, 59)]:
        shut = {44: .58, 46: 1, 48: .43}.get(f, 0)
        grin = key(f, [47, 51, 55], [0, .67, 1])
        a = speak(eyelids(art, shut), gap, rounded, grin)
        lean = key(f, [12, 16, 24, 35, 44, 50, 55, 59], [-1, .1, 0, .45, .38, 0, -.2, -1.6])
        nod = key(f, [12, 16, 24, 34, 44, 48, 52, 59], [17, -3, 6, -12, -10, 3, -6, 24])
        lift = key(f, [12, 19, 23, 34, 41, 46, 53], [2, 6, 2, 12, 9, -3, 3])
        glance = key(f, [12, 14, 49, 52, 57], [-6, 2, 2, -4, -6])
        dx = head * (1035-Y)*.066*lean + fringe*9*sin(f*.37) + glance*eyes
        dx *= np.clip((X-233)/76, 0, 1)
        dy = head * (nod + (X-380)*.042*lean) - lift*brows - fringe*7*sin(f*.55)
        dy += eyes * (4 if f >= 51 else -2) + spot(575, 1230, 180, 164)*nod*.6
        if locked:
            dx *= .62
            dy *= .65 * np.clip((X-233)/40, 0, 1)
        else:
            dx -= cloud*f*.55
        a = move(a, dx, dy).astype("f")
        add(a, spot(557, 912+nod, 137, 144), [28, 18, 6])
        if locked:
            pollen(a, f, 28, locked)
            yield f, crop(a, 407, 805, 694)
            continue
        if f in (32, 34, 50):
            add(a, spot(413+lean*13, 838+nod, 14, 13), [40, 28, 5])
        pollen(a, f, 28)
        push = key(f, [12, 23, 38, 52, 59], [0, .55, .96, 1, .82])
        yield f, crop(a, 397-18*push, 772+37*push, 722-105*push)


def phone(locked=False):
    art = read("picks/summer/phone.png")
    petals = sum(spot(x, y, 83, 98) for x, y in
                 [(181, 450), (329, 332), (244, 609), (435, 586), (146, 938)])
    if locked:
        for f in range(85, 103, 3):
            breeze = petals * 4 * np.sin(Y/155 + (f-85)*.14)
            a = move(art, breeze, breeze*.24).astype("f")
            pollen(a, f, 36, locked)
            yield f, crop(a, 436, 797, 730)
        return
    cable = spot(420, 1300, 188, 106)
    curtain = spot(775, 552, 62, 331)
    for f in (85, 87, 89, 91, 93, 95, 97, 99, 101):
        t = (f-85)/16
        dx = petals * 10*np.sin(Y/155 + t*5) + cable*14*sin(t*4) - curtain*18*sin(t*3)
        a = move(art, dx, petals*4*sin(t*6) - curtain*13*t).astype("f")
        glint = spot(411 + 205*t, 875 - 94*t, 44, 25) * max(0, sin(t*3.6))
        add(a, glint, [93, 68, 32])
        pollen(a, f, 36)
        yield f, crop(a, 413 + 103*t, 743 + 124*t, 783 - 177*t)


def seated(art):
    """Separate the chair from the desk, extending the rows of keys behind his head."""
    boy = matte([(163, 1278), (170, 1238), (227, 1122), (229, 1050), (217, 1024),
                 (260, 989), (267, 1005), (282, 968), (328, 928), (387, 924),
                 (428, 952), (479, 961), (505, 991), (513, 1016), (523, 991),
                 (548, 1002), (555, 1018), (575, 1004), (584, 1032), (568, 1052),
                 (567, 1110), (615, 1236), (613, 1303), (592, 1339), (530, 1343),
                 (524, 1360), (637, 1349), (641, 1339), (690, 1339), (697, 1395),
                 (697, 1456), (94, 1456), (94, 1340), (145, 1340), (151, 1355),
                 (273, 1360), (272, 1340), (196, 1320)], 2)
    plate = art.copy()
    plate[920:993, 270:510] = np.tile(art[920:993, 210:270], (1, 4, 1))
    plate[993:1123, 215:595] = np.tile(art[993:1123, 198:217], (1, 20, 1))
    # Continue the shaded floor and the diagonal of sunlight behind the moving chair.
    floor = cv2.resize(art[1123:, :83], (816, 333))
    floor[:, 445:] = cv2.resize(art[1123:, 715:], (371, 333))
    fill = cv2.dilate(boy[1123:], np.ones((35, 35), np.uint8))[..., None]
    plate[1123:] = art[1123:]*(1-fill) + floor*fill
    return plate, boy


@lru_cache(maxsize=2)
def phosphor(welcome):
    logo = lettering(welcome)
    if welcome:
        logo = logo[169:519]
    else:
        logo = logo[64:581, 92:708]
    return cv2.resize(logo, (299 if welcome else 221, 128 if welcome else 183),
                      interpolation=cv2.INTER_AREA)


def screen(a, f, locked=False):
    # Work inside the bowed edges of the CRT.
    box = np.s_[630:880, 200:630]
    u, v = (X[box]-413)/199, (Y[box]-751)/117
    edge = np.clip((1 - abs(u)**12 - abs(v+.055*u*u)**10)*4, 0, 1)
    greeting = f >= WELCOME
    if locked:
        # Let the phosphors warm up under the greeting without dimming the room.
        light = key(f, [103, PRESS, WELCOME, 147, 155], [.62, .71, .8, 1.09, 1.12])
    else:
        light = key(f, [103, PRESS, 114, 129, WELCOME, 136, 145, 158],
                    [.6, 1.26, .73, .84, 1.7, .91, 1.82, 2.91])
    raster = np.zeros_like(a[box])
    text = phosphor(greeting)
    x, y = (64, 58) if greeting else (102, 24)
    raster[y:y+len(text), x:x+text.shape[1]] = text
    if f < PRESS:
        arrow = np.int32([(0, 0), (0, 34), (8, 26), (17, 40), (24, 36), (16, 22), (31, 22)])
        arrow += [int(331 - (f-103)*11), int(183 - (f-103)*4)]
        cv2.fillPoly(raster, [arrow], (255, 250, 203))
        cv2.polylines(raster, [arrow], True, (4, 17, 31), 2)
    elif not greeting:
        for i in range(3):
            color = (255, 174, 56) if f >= 111 + i*3 else (33, 83, 103)
            cv2.circle(raster, (190 + 23*i, 219), 5, color, -1)
    raster += cv2.GaussianBlur(raster, (0, 0), 3)*.51
    raster += np.exp(-.8*(u*u+v*v))[..., None]*np.float32([1, 26, 48])*light
    raster *= (1-.09*np.cos(Y[box]*2.17))[..., None]
    if not locked:
        wash = key(f, [140, 143, 145, 149, 154, 158], [0, .23, .89, .94, .98, 1])
        raster += wash * (np.float32([254, 255, 232]) - raster)
        a *= 1 - key(f, [109, 131, 145, 158], [0, .19, .59, .2])
    a[box] += raster*edge[..., None]
    add(a, spot(413, 764, 247, 179)*light, [10, 31, 36])
    if not locked:
        add(a, spot(412, 795, 316, 315)*wash, [82, 87, 72])
    hands = spot(532, 1027, 64, 54) + spot(255, 1024, 53, 50)
    add(a, (hands + spot(398, 954, 128, 61))*light, [7, 26, 34])


def desk(locked=False):
    art = read("picks/summer/desk.png")
    plate, boy = seated(art)
    head = spot(392, 1029, 133, 197)
    finger = spot(523, 1011, 22, 37)
    if locked:
        poses = (61, 63, 65, 67, 69, 72, 75, 78, 81, 103, 105, 107, PRESS,
                 111, 114, 117, 120, 124, 128, WELCOME, 134, 137, 140, 143, 147, 151, 155)
    else:
        sky = matte([(0, 0), (815, 0), (710, 494), (110, 494)], 11)
        sky *= np.clip((720-X)/136, 0, 1)
        steps = {145: 542, 149: 418, 154: 273, 157: 154}
        poses = (61, 63, 65, 67, 69, 72, 75, 78, 81, 83, 103, 105, 107, PRESS,
                 111, 114, 117, 119, 121, 123, 125, 127, 129, WELCOME, 133, 136, 139, 141, 143, *steps)
    for f in poses:
        if f == 103:
            yield from phone(locked)
        if locked:
            sit = key(f, [61, 63, 65, 67, 69, 72, 75, 78], [87, 72, 50, 29, 13, 2, -2, 0])
            lean = key(f, [61, 75, 81, 103, PRESS, 117, WELCOME, 140, 151],
                       [13, -3, 1, 4, -5, 0, -13, -5, -8])
            a = plate.astype("f")
        else:
            sit = key(f, [61, 63, 65, 67, 69, 72, 77], [104, 69, 35, 11, -4, 2, 0])
            lean = key(f, [61, 71, 83, 103, 109, 117, 129, 133, 143], [20, -3, 4, 5, -6, 1, -22, 4, -12])
            a = move(plate, -sky*(f-61)*.69, sky*(f-61)*.24).astype("f")
        press = key(f, [103, 107, 109, 111, 114], [4, -12, 8, 0, 1])
        dx = sit*.18 + head*(6 if locked else 13)*sin((f-70)/11)
        dy = sit + lean*head + press*finger
        a += (move(art, dx, dy) - a)*move(boy, dx, dy).clip(0, 1)[..., None]
        if f >= 103:
            screen(a, f, locked)
        if locked:
            pollen(a, f, 37, locked)
            yield f, crop(a, 408, 756, 770)
            continue
        if f < 145:
            pollen(a, f, 37)
        if f in steps:
            yield f, crop(a, 413, 751, steps[f])
        elif f < 85:
            yield f, crop(a, 408, 729, 810)
        else:
            push = key(f, [103, 119, 131, 144], [0, .46, .81, 1])
            yield f, crop(a, 408 + 5*push, 789 - 23*push, 716 - 97*push)


def finish(a, f, paper):
    """A fixed paper tooth under the moving paint, with a finer grain on each exposure."""
    a = a.astype("f", copy=False)
    luma = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    a += .26*(a-luma[..., None])
    add(a, np.clip(1-luma/148, 0, 1), [-2, 2, 13])
    add(a, np.clip((a[..., 0]-a[..., 1])/70, 0, 1), [16, -2, -1])
    # Dry-brush highlights bleed a little into the surrounding dark pigment.
    light = cv2.resize(luma, (135, 240), interpolation=cv2.INTER_AREA)
    bloom = cv2.GaussianBlur(np.maximum(light-183, 0), (0, 0), 4)
    add(a, cv2.resize(bloom, (W, H)), [.34, .25, .11])
    rng = np.random.default_rng(492484395 + f)
    noise = rng.standard_normal((H, W), dtype="f")
    shade = np.clip((230-luma)/108, 0, 1)
    a += (paper*(.43 + .57*shade) + 4.8*noise)[..., None]
    return a.clip(0, 255).astype("uint8")


def _graded(*reels):
    rng = np.random.default_rng(3338)
    grain = rng.standard_normal((H//2, W//2), dtype="f")
    dots = np.float32([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
    grain += (np.tile(dots, (H//8, W//8))-7.5)*.24
    paper = cv2.resize(grain*5.8, (W, H), interpolation=cv2.INTER_NEAREST)
    for reel in reels:
        for f, pose in reel:
            yield f, finish(pose, f, paper)


def drawings():
    yield from _graded(window(), question(), desk(), flight())


def locked_opening(last_pose=177):
    """Graded 24 fps exposures. Hold each until the next pair."""
    yield from _graded(window(locked=True), question(locked=True),
                       desk(locked=True), flight(locked=True, last_pose=last_pose))
