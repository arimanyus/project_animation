"""Internet Friends — original instrumental and Foley stem. No speech or samples.

All spotting is in film seconds. Render a cut with its own zero-based event times.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import butter, oaconvolve, resample_poly, sosfilt

RATE = 48_000
FS = RATE // 2

# D–G–F# / B–A is the call. Its two rising fourths also live in the
# notification sounds. In the feed the fourth closes to a semitone.
# Each bar: chord, then eight eighths. Dots let a note ring, '-' lifts it.
CALL = "G D4 . G4 F#4 . . B4 .|D . . A4 . . E4 . ."
SWEET = "Bm F#4 . . D4 . . C#4 .|G B3 . . . D4 . E4 ."
TRUST = "Em B3 . E4 . D4 . . .|A C#4 . . A3 . . E4 ."
COAST = "G . D4 . G4 F#4 . B4 .|A A4 . . E4 . . C#4 .|D D4 . . . . . . ."

CHORDS = {
    "D": "D2 A2 F#3 E4", "D/F": "F#2 A2 D3 A3", "G": "G2 D3 B3 F#4",
    "A": "A2 E3 A3 C#4", "As": "A2 E3 G3 D4", "Bm": "B2 F#3 A3 D4",
    "Em": "E2 B2 G3 D4", "F#m": "F#2 C#3 A3 E4", "B": "B2 F#3 C#4 F#4",
    "Bb": "Bb2 F3 A3 D4", "C": "C3 G3 B3 E4", "Gm": "G2 D3 Bb3 F4",
    "Eb": "Eb2 Bb2 G3 D4", "F": "F2 C3 A3 E4", "Dm": "D2 A2 F3 C4",
    "Am": "A2 E3 C4 G4", "E": "E2 B2 G#3 D4", "Bs": "B2 F#3 A3 E4",
}

# Text landmarks, orchestration, seconds per bar, part. Each entry is played
# once, never looped to fill a reading hold. Rest bars belong to the bass.
PARTS = (
    ("^welcome$|whee|age sex location", "felt", 4.4,
     CALL + "|Bm D4 . . . . . B3 .|As E4 . . . . . . ."),
    ("california|virginia", "nylon", 3.7, COAST),
    ("chemtrails|check out this picture|check out this game", "nylon", 3.2,
     "Bm . B3 . D4 . A4 F#4 .|G . . E4 . D4 . . B3|A C#4 . . . . . . ."),
    ("sailor scout|trade pc|my spoon|zombo", "reeds", 3.15,
     "D F#4 . E4 . D4 . - A3|Em B3 . . . G4 . F#4 E4|As D4 . - . A3 . E4 .|D F#4 . . . . . . ."),
    ("trade mp3|sending encrypted|public key", "glass", 3.45,
     TRUST + "|D F#4 . A4 . . . E4 .|G D4 . . . . . . ."),
    ("chat rules|open source|scram microsoft", "felt", 3.8,
     "F#m . C#4 . . F#4 . E4 .|Bm D4 . . . A3 . B3 .|Em G3 . . . B3 D4 E4 .|A C#4 . . . . . . ."),
    ("message board|east valley|star trek fan", "nylon", 3.55,
     "G B3 . . A3 B3 . D4 .|D/F F#4 . . . D4 . . .|Em E4 . . . B3 . D4 .|A A3 . . . . . . ."),
    ("white witch|came from charn|first time i read", "reeds", 4.2,
     "D . A3 . . D4 . E4 .|C G4 . . . E4 . D4 .|Bm F#4 . . . . E4 D4 .|G B3 . . . . . . ."),
    ("made turkish delight|confections|betrayed them|genuine turkish", "felt", 4.8,
     SWEET + "|Em G4 . . . B4 . A4 .|D/F F#4 . . . . . . ."),
    ("fantasy recipe|livejournal|tagging|feast descriptions", "nylon", 4.0,
     "G . B3 . . D4 . G4 .|A E4 . . . C#4 . B3 .|D A3 . . . D4 . F#4 .|Em E4 . . . . . . ."),
    ("meet up irl|gotta go|goodnight", "bows", 4.45,
     CALL + "|G B3 . . . . . . .|D F#3 . . A3 . . . ."),
    ("geology|mountains form|hotspot", "reeds", 3.55,
     "Em E4 . . B3 . E4 F#4 .|G G4 . . . A4 . B4 .|C E4 . . . . D4 E4 .|As D4 . . . . . . ."),
    ("confirm someone|decentralized web|future of email", "glass", 3.9,
     TRUST + "|Bm D4 . . . . A3 B3 .|G G3 . . . . . . ."),
    ("statue of liberty|look at this screenshot|internet explorer", "nylon", 3.55,
     "D/F . . A3 . D4 . E4 .|G B3 . . . F#4 . E4 .|As D4 . . . A3 . . ."),
    ("freezing up|staring at myself|talked to someone about", "solo", 5.1,
     "Bm A3 . . . . . D4 .|G B3 . . . . . . .|Em . . . E4 . . D4 .|A C#4 . . . . . . ."),
    ("your city|love birch|belong in a painting", "bows", 5.2,
     "G . . D4 . G4 F#4 . .|A B4 . . A4 . . . .|D/F F#4 . . . E4 . D4 .|G B3 . . . D4 . . .|As E4 . . . . . . ."),
    ("learning about the yellowstone|pretty scary stuff|about to erupt", "reeds", 4.8,
     "Em E4 . . B3 . E4 F#4 .|C G4 . . . . . E4 .|Bb F4 . . . E4 . D4 .|B C#4 . . . . . . ."),
    ("tied in with|insiders post|so much here|rabbit holes", "tape", 5.0,
     "Bm D4 . . C#4 . . . .|Bb D4 . . . F4 . . E4|Gm D4 . . . . . Bb3 .|F#m C#4 . . . . . . ."),
    ("getting devoured|walled gardens|centralized platforms", "tape", 5.55,
     "B . . F#3 . . . C#4 .|C E4 . . . . . . .|Bb . . F3 . . A3 . .|Am B3 . . . . . C4 .|F#m C#4 . . . . . . ."),
    ("screen time|refreshing your feed", "glass", 3.7,
     "F#m . . C#4 D4 . . . .|F . C4 . . . E4 . .|Em . . . B3 C4 . . .|B F#3 . . . . . . ."),
    ("old forum|pretty quiet|huge scandal", "solo", 5.1,
     "G D4 . . G4 F#4 . . .|Bm . . . . . A3 . .|F#m C#4 . . . . . . ."),
    ("everyone on my feed|recommendation system", "tape", 4.5,
     "C . . B3 C4 . . . .|Bs . . . . A3 Bb3 . .|Bb . F3 . . . A3 . .|A E3 . . . . . . ."),
    ("large language model|million new|garbage text", "glass", 3.8,
     "Dm D4 . . Eb4 . . A3 .|Eb Bb3 . . . D4 . . Eb4|Dm . . . . . . F3 .|Am E3 . . . . . . ."),
    ("can write emails|writing is communication|misses the point", "solo", 5.15,
     "Am . . E4 . . . C4 .|F A3 . . . . G3 . .|C B3 . . . . . . .|Em G3 . . . . . . ."),
    ("shannon|information per letter|design you made", "tape", 4.65,
     "C B3 . . . . E4 D4 .|B C#4 . . . . . . .|Bb A3 . . . . . D4 .|A C#4 . . . . . . ."),
    ("reading it won|ai email|actual thought|what are we even", "solo", 4.75,
     "Em . . G3 . . . B3 .|D/F . . A3 . . . . .|F . . . . E4 . . .|Am C4 . . . . . . ."),
    ("shrimp jesus|these people even real|tips for how", "glass", 3.4,
     "C . . . B3 C4 . . E4|Eb . . D4 . . Eb4 . .|Bb . . . A3 . . . ."),
    ("grove of birch|does it matter", "solo", 5.2,
     "G . . D4 . G4 F#4 . .|Gm . . . . . . . .|Dm A3 . . . . . . ."),
    ("rescue dogs|supervolcano eruption|appreciate the feedback", "tape", 4.3,
     "Dm . . A3 . . . C4 .|Eb D4 . . . . . Bb3 .|B F#3 . . . . . . ."),
    ("feel lonely|maintain friendships|without judgment", "tape", 5.45,
     "G D4 . G4 F#4 . . . .|F#m . . C#4 . . . . .|F E4 . . . . . . .|Em B3 . . . . . . ."),
    ("mediterranean pastries|new viral|try my turkish", "solo", 4.8, SWEET),
    ("miss my friends|connecting to forum", "solo", 5.8,
     "Bm . . . D4 . . . .|Bs . . . . . E4 . .|B . . . . . . . ."),
    ("saw you were online|place is still around", "felt", 4.95,
     "G . . D4 . G4 F#4 . .|D/F . . . . A3 . . .|Em B3 . . . . . . ."),
    ("miss internet strangers|someone cool|random account", "reeds", 4.6,
     "Bm D4 . . . . B3 . .|G G3 . . . D4 . E4 .|Em G4 . . F#4 . . E4 .|A C#4 . . . . . . ."),
    ("know who my friends|way to extend|distributed network", "nylon", 3.9, TRUST),
    ("know about protocols|verifying identity|long years", "nylon", 3.55,
     "Em . B3 . . E4 . D4 .|A C#4 . . . A3 . B3 .|Bm F#3 . . . . . . ."),
    ("distributed the clients|sign the keys|cryptographically", "bows", 4.05,
     TRUST + "|Bm D4 . . . . F#4 A4 .|G B4 . . . A4 . G4 .|A E4 . . . . . . ."),
    ("until we build|build a net", "reeds", 4.1,
     CALL + "|Bm F#4 . . . A4 . . B4|Em G4 . . . E4 . . .|A C#4 . . . . . . ."),
    ("boston|ottawa|ontario|great stargazing", "nylon", 3.95, COAST),
)


def _time(seconds):
    return np.arange(round(seconds * FS)) / FS


def _sin(t, frequency):
    return np.sin((2 * np.pi * frequency) * t)


def _fade(t, attack, release):
    return np.sin(np.minimum(1, np.minimum(t / attack, (t[-1] - t) / release)) * np.pi / 2) ** 2


def _noise(rng, t, low, high):
    sos = butter(2, (low, high), btype="bandpass", fs=FS, output="sos")
    x = sosfilt(sos, rng.standard_normal(len(t)))
    return x / max(x.std(), 1e-8)


def _put(bus, at, x, gain, pan=0):
    start = round(at * FS)
    n = min(len(x), len(bus) - start)
    if n <= 0:
        return
    y = x[:n] * gain
    bus[start:start+n, 0] += y * np.sqrt(.5 - .5 * pan)
    bus[start:start+n, 1] += y * np.sqrt(.5 + .5 * pan)


def _hz(note):
    pitch = "C C# D Eb E F F# G G# A Bb B".split().index(note[:-1])
    return 440 * 2 ** (int(note[-1]) - 4 + (pitch - 9) / 12)


@lru_cache(maxsize=96)
def _sample(voice, note):
    """Build a small virtual instrument bank from resonant modes, not recordings."""
    hz = _hz(note)
    t = _time(5)
    if voice == "reed":
        wind = t + .00021 * _sin(t, 4.85) * (1 - np.exp(-3*t)) + .00061 * _sin(t, .71)
        return (_sin(wind, hz) + .14*_sin(wind, 2*hz) + .31*_sin(wind, 3*hz)
                + .075*_sin(wind, 5*hz)).astype("f")
    if voice == "glass":
        x = _sin(t, hz) + .28*_sin(t, hz*2.008) + .08*_sin(t, hz*4.17)
        return (x * -np.expm1(-t/.004) * np.exp(-t/.65)).astype("f")
    if voice == "tape":
        clock = t + .0018*_sin(t, .42) + .000065*_sin(t, 6)
        x = _sin(clock, hz) + .35*_sin(clock, hz*1.997) + .16*_sin(clock, hz*3)
        return (x * -np.expm1(-t/.063) * np.exp(-t/1.45)).astype("f")
    pluck = voice == "nylon"
    amps = (1, .55, .2, -.09, -.13, -.04) if pluck else (1, .48, .24, .15, .082, .051, .024)
    life = (.82 if pluck else 1.55) * (220/hz)**.43
    clock = t - .00019*np.expm1(-t/.047) if pluck else t
    x = np.zeros_like(t)
    for n, amp in enumerate(amps, 1):
        f = hz * n * (1 + (.000009 if pluck else .000071) * (n*n - 1))
        mode = _sin(clock, f)
        if not pluck:
            mode *= .69 + .31*np.cos(t*2*np.pi*f*.00155)
        x += amp * mode * np.exp(-t * n**.94 / life)
    return (x * -np.expm1(-t / (.002 if pluck else .006))).astype("f")


def _play(bus, rng, at, voice, note, hold, level, pan):
    at = max(0, at + rng.normal(0, .014))
    t = _time(min(5, hold + .24))
    x = _sample(voice, note)[:len(t)]
    if voice == "reed":
        x = (x + .025*_noise(rng, t, 750, 3800)) * _fade(t, .17, .28)
        x *= .86 + .14*_sin(t, .64)
        level *= .56
    else:
        x = x * np.exp(-np.maximum(0, t-min(hold, 4.76)) * 26)
        if voice in ("felt", "nylon"):
            s = _time(.068)
            x[:len(s)] += .077*_noise(rng, s, 430, 3600) * np.exp(-s/.011)
    _put(bus, at, x, level*rng.uniform(.91, 1.06), pan)


def _swell(bus, rng, at, length, notes, level, width):
    # Independent bow onsets, vibrato and slow pitch drift at each music stand.
    for i, note in enumerate(notes):
        t = _time(length - rng.uniform(0, .19))
        hz = _hz(note)
        clock = t + .00042*_sin(t, rng.uniform(.29, .47)) + .00014*_sin(t, rng.uniform(4.25, 5.15))
        x = _sin(clock, hz) + .36*_sin(clock, 2*hz) + .17*_sin(clock, 3*hz) + .09*_sin(clock, 4*hz)
        x *= _fade(t, rng.uniform(1, 1.7), 1.55) * (.85 + .15*_sin(t, .44))
        _put(bus, at + rng.uniform(0, .12), x, level, (-1)**i*width)


def _phrase(bus, rng, start, stop, voice, pace, part):
    bars = part.split("|")
    space = stop - start
    if space < .65:
        return
    # Protect the tempo when an exchange is quick: omit the end of the phrase.
    pace = np.clip((space - .7) / len(bars), pace*.89, pace*1.09)
    length = min(space, len(bars)*pace + 2.3)
    dry = np.zeros((round(length*FS), 2), "f")
    lead = {"bows": "felt", "solo": "felt", "reeds": "reed"}.get(voice, voice)
    volume = {"bows": .095, "solo": .072, "glass": .057, "tape": .052}.get(voice, .083)
    line = []
    for i, bar in enumerate(bars):
        at = i*pace
        if at > length - .65:
            break
        name, *pitches = bar.split()
        bass, fifth, third, top = CHORDS[name].split()
        cold = voice in ("glass", "tape")
        hand = "tape" if cold else "nylon" if voice in ("reeds", "nylon") else "felt"
        if hand == "nylon" and _hz(bass) < 82:
            bass = bass[:-1] + "3"
        _play(dry, rng, at, hand, bass, .89*pace, .044 if cold else .056, -.15)
        if voice != "solo":
            delay = rng.choice([.013, .125, .245, .373])
            _play(dry, rng, at + delay*pace, hand, fifth, .61*pace, .035, -.33)
            if i % 3 != 1 or voice == "nylon":
                _play(dry, rng, at + (.39 if cold else .51)*pace, hand, third, .46*pace, .039, -.25)
        if voice in ("bows", "tape") or (voice in ("reeds", "felt") and i % 3 != 0):
            harmony = [fifth, third, top] if voice == "bows" else [fifth, third]
            _swell(dry, rng, at, pace+1.6, harmony, .024 if voice == "bows" else .015, .15 if cold else .62)
        for j, note in enumerate(pitches):
            if note != ".":
                line.append((at + j*pace/8, note))
    line.append((length, "-"))
    for (at, note), (following, _) in zip(line, line[1:]):
        if note == "-" or at > length - .45:
            continue
        hold = max(.14, following-at)
        touch = volume * (.78 if hold < pace*.2 else 1)
        _play(dry, rng, at, lead, note, hold, touch, .2 if voice != "tape" else 0)
        if voice == "bows" and hold > 1.18:
            _play(dry, rng, at+.07, "nylon", note, hold, .036, -.41)

    # Stereo early reflections and a dark, diffuse tail. Keep this off the Foley.
    mono = dry.mean(axis=1)
    t = _time(1.8)
    for channel in range(2):
        ir = _noise(rng, t, 140, 3400) * -np.expm1(-t/.08) * np.exp(-t/.31)
        ir *= .59 / np.sqrt(np.sum(ir*ir))
        for delay, amount in ((.024, .38), (.041, -.26), (.075, .19)):
            ir[round((delay+rng.uniform(-.004, .004))*FS)] += amount
        dry[:, channel] += .34*oaconvolve(mono, ir.astype("f"))[:len(dry)]
    dry *= _fade(_time(length), .048, min(1.45, .33*length))[:, None]
    first = round(start*FS)
    out = bus[first:first+len(dry)]
    out += dry[:len(out)]


def _tap(bus, rng, at, hz, gain, pan, life=.013):
    t = _time(7*life)
    x = _sin(t, hz) + .4*_sin(t, 1.8*hz) + .22*_sin(t, 2.76*hz)
    x += .83*_noise(rng, t, 690, min(8400, 12*hz)) * np.exp(-t/(.55*life))
    _put(bus, at, x * -np.expm1(-t/.00054) * np.exp(-t/life), gain, pan)


def _keys(bus, rng, at, length):
    end = at + min(length, 2.1)
    while at < end - .24:
        hz, pan = rng.uniform(420, 635), rng.uniform(-.34, .13)
        _tap(bus, rng, at, hz, rng.uniform(.023, .041), pan)
        _tap(bus, rng, at+rng.uniform(.05, .084), 1.3*hz, .014, pan, .008)
        at += rng.uniform(.085, .19) + (.17 if rng.random() < .17 else 0)
    _tap(bus, rng, end, 311, .055, .17, .019)
    _tap(bus, rng, end+.075, 465, .021, .17, .009)


def _modem(bus, rng, start, stop):
    # Hook switch, touch tones, a phase-reversing carrier, training noise.
    span = min(3.5, stop-start)
    if span < .19:
        return
    start = stop - span
    _tap(bus, rng, start, 285, .063, -.18)
    pairs = [(697, 1336), (770, 1336), (852, 1477), (770, 1209), (941, 1336)]
    for i, (a, b) in enumerate(pairs):
        t = _time(.063*span)
        x = (_sin(t, a) + _sin(t, b)) * _fade(t, .007, .009)
        _put(bus, start + (.028 + i*.082)*span, x, .042, .15)
    t = _time(span*.56)
    u = t / t[-1]
    carrier = _sin(t, 2100) * np.tanh(15*_sin(t+.07, 1.12)) * (.74+.22*_sin(t, 15))
    sweep = _sin(t, 525 + u*1530) + .28*_sin(t, 1150)
    hiss = _noise(rng, t, 490, 3270) * (.72+.14*_sin(t, 42))
    x = carrier + .44*sweep
    x += (hiss-x) * np.clip((u-.46)*7, 0, 1)
    _put(bus, start+.44*span, x*_fade(t, .017, .074), .057, .13)


def _ping(bus, at, gain=.042, pair=True):
    t = _time(1.4)
    for i, note in enumerate(("D5", "G5") if pair else ("D5",)):
        x = _sample("glass", note)[:len(t)] * np.exp(-t*3.6)
        _put(bus, at + i*.153, x, gain*(1-.24*i), .28-.5*i)
        _put(bus, at + i*.153 + .094, x, gain*.11, -.42)


def _air(bus, rng, start, end, low, high, gain, width):
    # Overlap short gusts, keeping the working set independent of the cut.
    while end-start > .1:
        duration = min(end-start, rng.uniform(9, 16))
        t = _time(duration)
        env = _fade(t, min(.9, duration/4), min(1.2, duration/4))
        knots = np.arange(0, duration+1, .79)
        for pan in (-width, width):
            wind = np.interp(t, knots, rng.uniform(.43, 1, len(knots)))
            _put(bus, start, _noise(rng, t, low, high) * env * wind, gain, pan)
        if end-start <= duration:
            break
        start += duration-1.1


def _rustle(bus, rng, at, length, gain, pan):
    t = _time(length)
    x = _noise(rng, t, 860, 5100) * (.25 + abs(_noise(rng, t, 4, 27)))
    _put(bus, at, x*np.hanning(len(t)), gain, pan)


def _summer(bus, rng, start, end, level):
    if end-start < .1:
        return
    _air(bus, rng, start, end, 95, 1100, .009*level, .94)
    _air(bus, rng, start, end, 3100, 4250, .0013*level, .73)
    for pan, hz in ((-.81, 3540), (.54, 4260), (.86, 3190)):
        at = start + rng.uniform(.04, .82)
        while at < end-.37:
            rate = rng.uniform(14, 22)
            t = _time(rng.integers(3, 6)/rate)
            pulse = (.5-.5*_sin(t-.25/rate, rate))**2
            x = _sin(t, hz+rng.uniform(-36, 36)-116*t) + .13*_noise(rng, t, hz-310, hz+330)
            _put(bus, at, x*pulse*_fade(t, .025, .06), level*rng.uniform(.007, .018), pan)
            at += rng.uniform(.72, 2.29)


def _drive(bus, rng, start, end):
    if end-start < .25:
        return
    t = _time(min(end-start, 7))
    u = t/t[-1]
    cycles = t*(65 + 21*u - 17*u**2)
    motor = _sin(cycles, 1) + .52*_sin(cycles, 2) + .17*_sin(cycles, 4)
    wheels = _noise(rng, t, 160, 1580) + .16*_noise(rng, t, 2000, 4800)
    car = (motor+.59*wheels) * _fade(u, .28, .66)
    _put(bus, start, car*np.cos(u*np.pi/2), .017, -.65)
    _put(bus, start, car*np.sin(u*np.pi/2), .017, .65)


def _clean(s):
    return re.sub("[^a-z0-9]+", " ", s.casefold().replace("’", "").replace("'", "")).strip()


@dataclass
class _Beat:
    start: float
    end: float
    act: str
    kind: str
    text: str
    image: str


def _find(beats, pattern, image=False):
    match = re.compile(pattern).search
    return next((b for b in beats if match(b.text) or (image and match(b.image))), None)


def _foley(bus, rng, beats, end):
    # Thin the air around the platforms; restore the room at the neglected desk.
    for i, b in enumerate(beats):
        if i and beats[i-1].act == b.act:
            continue
        stop = next((x.start for x in beats[i+1:] if x.act != b.act), end)
        band = {"e": (80, 830, .0054, .71), "m": (100, 490, .0042, .16),
                "l": (75, 660, .005, .79)}
        _air(bus, rng, b.start, min(stop, end), *band.get(b.act, band["e"]))

    logo = _find(beats, "^america online$")
    if logo:
        _tap(bus, rng, logo.start+.12, 870, .035, .31, .007)
        _tap(bus, rng, logo.start+.19, 690, .023, .31, .009)
    welcome = _find(beats, "^welcome$|^welcome to america")
    dial = _find(beats, "beep beep|ksh+h*|dial up|modem", True)
    if dial or welcome:
        stop = min(welcome.start, dial.end) if welcome and dial else (welcome.start if welcome else dial.end)
        start = dial.start if dial and dial.start < stop else max(0, stop-2.4)
        _modem(bus, rng, start, stop)
    if welcome:
        _ping(bus, welcome.end, .054)
        _air(bus, rng, welcome.start, min(end, welcome.end+3), 180, 1850, .014, .9)

    for pattern in ("can i save it|my documents", "open source|downloading", "tag system",
                    "statue of liberty", "old forum", "ai email", "connecting to forum",
                    "distributed the clients", "tabletop"):
        b = _find(beats, pattern)
        if b:
            _keys(bus, rng, b.start, min(b.end-b.start, rng.uniform(.58, 1.51)))
    for pattern in ("a s l|age sex location", "better come in", "livejournal", "2 30",
                    "screen time", "^beep$", "saw you were online", "until we build"):
        b = _find(beats, pattern)
        if b:
            _ping(bus, b.start+.06, .031, b.act != "m")
    for pattern in ("goodnight", "good night|2 30 am"):
        b = _find(beats, pattern)
        if b:
            _summer(bus, rng, max(0, b.start-1.8), min(end, b.end+6), .59)
    birch = _find(beats, "love birch|belong in a painting")
    if birch:
        _air(bus, rng, max(0, birch.start-2), min(end, birch.end+9), 155, 1330, .011, .9)
        for delay in (0, 1.73, 4.8, 6.17):
            _rustle(bus, rng, birch.start+delay, 2.2, .0057, rng.uniform(-.84, .84))
    feed = _find(beats, "weekly screen time|refreshing your feed")
    if feed:
        for i, delay in enumerate((0, 1.73, 2.86, 3.58, 4.07, 4.37, 4.59)):
            _ping(bus, feed.end+delay, .024-i*.002, False)
    sigh = _find(beats, "^sigh$")
    if sigh:
        t = _time(.97)
        breath = _noise(rng, t, 400, 1020) + .39*_noise(rng, t, 1500, 3800)
        _put(bus, sigh.start, breath * _fade(t, .18, .78) * np.exp(-1.7*t), .021, .12)
    crash = _find(beats, "^crash$") or _find(beats, "hat bursts", True)
    if crash:
        for i, hz in enumerate((152, 338, 529, 285, 697, 583, 716)):
            _tap(bus, rng, crash.start+i*.077, hz, .067*.8**i, .62-i*.13, .061/(i+1))
    exchange = _find(beats, "hybrid key exchange")
    if exchange:
        _ping(bus, exchange.start)
        _ping(bus, exchange.start+.43, .019, False)
    dice = _find(beats, "tabletop|board game|roll.*di[ce]|dungeons", True)
    if dice:
        for delay, pan in ((.27, -.37), (.34, .12)):
            for i, bounce in enumerate((0, .109, .18, .23, .268, .29)):
                _tap(bus, rng, dice.start+delay+bounce, rng.uniform(550, 920), .042*.73**i, pan+i*.057, .009)
    paper = _find(beats, "dark sky map|meteor showers|paper map|unfold", True)
    if paper:
        _rustle(bus, rng, paper.start, .47, .011, -.28)
        _rustle(bus, rng, paper.start+.36, .56, .008, .27)


def _hush(bus, start, end, release, attack):
    """Fade both edges into a region of digital silence."""
    # Include the interpolator's support so even the first/last output
    # samples of the pause remain zero after conversion to 48 kHz.
    a, b = max(0, round(start*FS)-16), min(len(bus), round(end*FS)+16)
    left = bus[max(0, a-round(release*FS)):a]
    left *= np.linspace(1, 0, len(left))[:, None]
    bus[a:b] = 0
    right = bus[b:b+round(attack*FS)]
    right *= np.linspace(0, 1, len(right))[:, None]


def _arrange(bus, beats, duration):
    rng = np.random.default_rng(3127)
    late = [b for b in beats if b.act == "l"]
    goodbye = _find(late, "jealous")
    road = _find(late, "country road|car drives|driving|car on|car along|highway|gravel|headlights", True)
    sky = _find([b for b in late if b.kind == "silent" and (not road or b.start > road.start)],
                "meteor|shooting star|night sky|under the stars|six friends|stargaz|sky full of stars", True)
    finish = sky.start if sky else duration
    cues = []
    for pattern, voice, pace, part in PARTS:
        b = _find(beats, pattern)
        if b:
            at = b.end if b.text == "welcome" else b.start
            cues.append((at, voice, pace, part))
    if goodbye or road or sky:
        table = _find(late, "tabletop|board game|empty desk|dark sky map|meteor showers", True)
        at = goodbye.end if goodbye else (table or road or sky).start
        # Keep the resolution, even if the empty desks are only held briefly.
        middle = ["Bm F#4 . . . D4 . . B3", "Em E4 . . G4 F#4 . E4 .", "A C#4 . . A3 . . E4 ."]
        bars = min(6, max(3, round((finish-at)/4.1)))
        coda = "|".join([CALL, *middle[6-bars:], "D D4 . . . . . . ."])
        cues.append((at, "bows", 4.1, coda))
    if not cues and not _find(beats, "go online|need the phone|^hello$|not my friend"):
        if beats and beats[0].act == "m":
            cues.append((0, "tape", 4.8, SWEET))
        else:
            cues.append((0, "felt", 4.3, CALL))
    cues.sort()
    for i, (start, voice, pace, part) in enumerate(cues):
        stop = min(finish, cues[i+1][0]) if i+1 < len(cues) else finish
        _phrase(bus, rng, start, stop, voice, pace, part)
    _foley(bus, rng, beats, finish)

    rejection = _find(beats, "not my friend")
    if rejection:
        _hush(bus, rejection.start, rejection.end, 1.6, .6)
    hello = _find(beats, "^hello$")
    if hello:
        answer = next((b.start for b in beats if b.start > hello.start and b.kind == "speech"), duration)
        _hush(bus, hello.start, answer, 1.2, .22)
    if sky:
        _hush(bus, finish, duration, 1.65, 0)
        _summer(bus, rng, max(0, finish-1.25), duration, 1.43)
    if road:
        _drive(bus, rng, road.start, finish)


def score(events, duration):
    """Return (round(duration*48000), 2) float32 samples, ready for dialogue."""
    n = round(duration*RATE)
    output = np.zeros((n, 2), "f")
    if n < 2:
        return output
    beats = sorted((_Beat(max(0, e["start"]), min(duration, e["end"]),
                          (e["scene"] or e["panel"])[0].lower(), e["kind"],
                          _clean(e["text"]), _clean(e["beat"] + " " + e["scene"]))
                    for e in events if e["start"] < duration and e["end"] > 0),
                   key=lambda b: b.start)
    bus = output[:(n+1)//2]
    _arrange(bus, beats, duration)
    _sample.cache_clear()
    edge = min(len(bus)//2, round(.02*FS))
    bus[:edge] *= np.linspace(0, 1, edge)[:, None]
    bus[-min(len(bus), FS//3):] *= np.linspace(1, 0, min(len(bus), FS//3))[:, None]
    power = np.einsum("ij,ij->", bus, bus, dtype="d") / bus.size
    gain = min(3.8, 10**(-31/20) / np.sqrt(max(1e-12, power)))

    # Upsample backwards inside the return allocation. The 32-sample guard
    # exceeds the interpolator's support; no joins or full-length scratch mix.
    block = 12*FS
    for a in reversed(range(0, len(bus), block)):
        b = min(a+block, len(bus))
        lo = max(0, a-32)
        x = resample_poly(bus[lo:b+32], 2, 1, axis=0)
        out = output[2*a:2*b]
        out[:] = gain * x[2*(a-lo):2*(a-lo)+len(out)]
        peaks = np.abs(out) > .28
        y = out[peaks]
        out[peaks] = np.sign(y)*(.28 + .098*np.tanh((np.abs(y)-.28)/.098))
    return output
