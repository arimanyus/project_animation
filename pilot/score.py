"""Instrumental and location sound for Internet Friends. Times are film seconds."""

import numpy as np
from scipy.signal import butter, oaconvolve, resample_poly, sosfilt


RATE = 48_000
# Synthesize at half rate: even the brightest transients sit below 10 kHz.
FS = RATE // 2
PITCHES = "C C# D Eb E F F# G G# A Bb B".split()


def _hz(note):
    return 440 * 2 ** (int(note[-1]) - 4 + (PITCHES.index(note[:-1]) - 9) / 12)


def _time(seconds):
    return np.arange(round(seconds * FS)) / FS


def _wave(t, hz):
    return np.sin((2 * np.pi * hz) * t)


def _strike(t, attack, decay):
    return -np.expm1(-t / attack) * np.exp(-t / decay)


def _fade(t, attack, release):
    return np.sin(np.minimum(1, np.minimum(t / attack, (t[-1] - t) / release)) * (np.pi / 2)) ** 2


def _noise(rng, t, lo, hi):
    band = butter(2, (lo, hi), btype="bandpass", fs=FS, output="sos")
    x = sosfilt(band, rng.standard_normal(len(t)))
    return x / x.std()


def _put(bus, at, x, gain, pan=0):
    start = round(at * FS)
    out = bus[start:start + len(x)]
    x = x[:len(out)] * gain
    out[:, 0] += x * np.sqrt(0.5 - 0.5 * pan)
    out[:, 1] += x * np.sqrt(0.5 + 0.5 * pan)


def _note(rng, hz, hold, nylon):
    """Hammer or fingertip, then the individual modes of the vibrating string."""
    t = _time(hold + 0.45)
    if nylon:
        partials = (1, 0.51, 0.20, 0.04, -0.12, -0.09, -0.04, 0.012)
        attack, life, stiffness = 0.002, 0.77, 0.000017
    else:
        partials = (1, 0.46, 0.28, 0.19, 0.12, 0.06, 0.025, 0.01)
        attack, life, stiffness = 0.006, 1.48, 0.00015
    life *= (220 / hz) ** 0.43
    # A plucked string starts slightly sharp, then relaxes as the finger lets go.
    clock = t - 0.00019 * np.expm1(-t / 0.052) if nylon else t
    x = np.zeros_like(t)
    for n, amp in enumerate(partials, 1):
        freq = n * hz * np.sqrt(1 + stiffness * (n * n - 1))
        if nylon:
            mode = np.cos(clock * (2 * np.pi * freq))
        else:
            # The two outside strings drift in and out of phase with the centre.
            mode = _wave(t, freq) * (0.66 + 0.34 * np.cos(t * 2 * np.pi * freq * 0.0013))
        x += amp * mode * np.exp(-t * n ** 0.94 / life)
    x *= -np.expm1(-t / attack) * np.exp(-np.maximum(0, t - hold) * 17)
    contact = _time(0.095)
    brush = _noise(rng, contact, 920 if nylon else 170, 4900 if nylon else 1450)
    x[:len(brush)] += 0.095 * brush * _strike(contact, 0.001, 0.013)
    return x


def _strings(bus, rng, at, end, chord, level):
    # Players have independent bow changes, intonation, swell and slow vibrato.
    for note in chord.split():
        hz = _hz(note)
        for side in (-1, 1):
            onset = at + rng.uniform(0, 0.12)
            t = _time(end - onset)
            f = hz * (1 + side * rng.uniform(0.0005, 0.002))
            vibrato = _wave(t, rng.uniform(4.1, 5.2)) * (1 - np.exp(-2 * t))
            phase = t * (2 * np.pi * f) + hz * (0.00038 * vibrato + 0.002 * _wave(t, 0.37))
            x = np.sin(phase) + 0.39 * np.sin(2 * phase) + 0.21 * np.sin(3 * phase)
            x += 0.12 * np.sin(4 * phase) + 0.064 * np.sin(5 * phase)
            x *= _fade(t, rng.uniform(0.7, 1.45), rng.uniform(0.9, 1.6))
            x *= 0.88 + 0.12 * _wave(t, rng.uniform(0.29, 0.56))
            _put(bus, onset, x, level * 0.001, side * 0.58)


def _room(bus, rng):
    """One small scoring room. Early wall reflections precede a darker diffuse tail."""
    source = bus.mean(axis=1)
    t = _time(2.3)
    for channel in (0, 1):
        ir = rng.standard_normal(len(t)) * _strike(t, 0.065, 0.34)
        ir = sosfilt(butter(2, 3100, fs=FS, output="sos"), ir / np.linalg.norm(ir))
        for delay, level in [(0.021, 0.45), (0.042, -0.32), (0.074, 0.24)]:
            ir[round((delay + rng.uniform(-0.005, 0.005)) * FS)] += level
        wet = oaconvolve(source, ir.astype(np.float32))
        bus[:, channel] += 0.30 * wet[:len(bus)]


def _music(bus, rng):
    # Times are the edges of the swells, not downbeats. Leave the desk solo,
    # the two lines in the rain, HELLO and White Hat's pause unaccompanied.
    for cue in (
        (6.81, 11.4, "D3 A3 F#4", 16), (9.71, 14.2, "G2 D3 B3", 14),
        (12.62, 17.95, "F#2 A3 E4", 12),
        (25.31, 29.7, "G2 D3 F#3 B3", 16), (28.31, 32.27, "A2 D3 E3 F#4", 16),
        (30.97, 35.04, "Bb2 F3 A3 E4", 13), (33.68, 37.43, "A2 E3 G3", 12),
        (35.93, 41.9, "F#2 C#3 G#3", 10), (40.69, 46.99, "B2 F#3", 11),
        (55.92, 60.12, "F#2 A3 D4", 13), (58.27, 62.27, "G2 D3 B3", 14),
        (60.77, 64.34, "B2 F#3 A3", 13), (63.06, 66.96, "E3 G3 D4", 13),
        (65.62, 68.85, "A2 E3 C#4", 12),
        (72.18, 75.65, "G2 D3 F#3 B3", 16), (74.02, 77.43, "A2 E3 A3 C#4", 15),
        (75.97, 79.82, "F#2 D3 A3", 13), (78.13, 81.06, "E2 B2 D3 G3", 12),
        (79.82, 82.76, "G2 D3 Bb3", 11), (81.42, 85.53, "A2 E3 G3", 12),
        (83.81, 89.47, "D2 A2 F#3 E4", 16),
    ):
        _strings(bus, rng, *cue)

    # Felt piano, a short question (E, F#, A) and the high D that answers it.
    # Chords roll from the lower key; last two columns are pedal time and touch.
    piano = (
        (7.58, "E4", 2.2, 56), (8.19, "F#4", 2.1, 64), (8.65, "A4", 1.9, 69),
        (9.93, "D5", 2.5, 73), (11.22, "B4", 1.3, 50), (11.88, "A4", 2.0, 56),
        (12.96, "D4 F#4", 2.1, 47), (15.34, "E4", 1.7, 48), (16.11, "D4", 2, 42),
        (18.34, "B2 F#3", 3.7, 47), (18.82, "C#4", 2.6, 51), (19.36, "D4", 2, 46),
        (21.09, "A3", 1.8, 35), (22.86, "G2 D3 B3", 3.3, 43), (23.64, "F#4", 2.4, 49),
        (25.83, "E4", 1.9, 62), (26.36, "F#4", 1.7, 59), (26.98, "A4", 1.6, 64),
        (28.61, "F#4 D5", 2.5, 70), (29.81, "C#5", 1.2, 48), (30.36, "A4", 1.7, 47),
        (31.32, "F3 D4", 2.7, 45), (32.83, "E4", 1.7, 46), (34.29, "E3 C#4", 2.9, 42),
        (36.56, "C#3", 3.5, 36),
        # The question stalls. Let the damper close before the first line.
        (41.46, "B2 F#3", 4, 40), (42.31, "E4", 2, 42), (43.24, "F#4", 2.1, 45),
        (45.35, "D4", 1.4, 35),
        (56.49, "E4", 2.0, 54), (57.14, "F#4", 1.9, 62), (57.59, "A4", 1.7, 65),
        (58.85, "B3 D5", 2.4, 62), (60.12, "B4", 1.5, 51),
        (61.21, "F#3 A4", 1.9, 48), (62.65, "F#4", 1.4, 40),
        (63.68, "G3 B3", 2.2, 48), (64.28, "F#4", 1.7, 54), (65.42, "E4", 2.3, 51),
        (66.92, "C#4", 1.7, 41),
        (72.78, "G2 D3 B3", 2.2, 54), (73.23, "A4", 1.6, 62), (73.75, "B4", 1.3, 62),
        (74.64, "E4 C#5", 1.8, 60), (75.58, "A4", 1.6, 49), (76.61, "D4 F#4", 2.2, 46),
        (78.69, "G3 B3", 1.6, 41), (80.29, "Bb3 D4", 1.6, 42),
        (81.97, "E4", 1.7, 48), (82.69, "F#4", 1.6, 49), (83.27, "A4", 2, 60),
        (84.43, "D2 A2 D3", 5, 56), (84.69, "F#4 D5", 4.8, 67),
    )
    nylon = (
        (9.97, "G2 D3", 2.3, 48), (10.55, "B3", 1.3, 48),
        (12.91, "A3", 2, 40), (13.72, "B4", 1.5, 43), (14.17, "E5", 1, 38),
        (14.67, "D5", 1.3, 42), (16.49, "A3 F#4", 1.3, 33),
        (26.25, "G2 D3", 1.8, 46), (27.57, "B3 D4", 1.4, 44),
        (28.75, "A2 E3", 1.8, 46), (30.04, "F#3", 1, 39),
        (56.23, "D3 A3", 2, 39), (58.66, "G2", 2.2, 48), (59.41, "D4", 1.3, 45),
        (61.55, "B2", 1.9, 51), (62.15, "A3 D4", 1.3, 37),
        (64.89, "B4", 1.3, 40), (66.24, "A3 D4", 1.1, 39),
        (67.56, "B3", 1, 34), (68.09, "A3", 1, 30),
        (73.67, "D4", 1.3, 43), (74.46, "A2 E3", 1.8, 50), (75.23, "B3", 1.8, 43),
        (77.47, "A4", 1.4, 39), (78.05, "F#4", 1.5, 38), (79.29, "E4", 1.5, 37),
        (81.86, "A2 E3", 2.1, 39), (83.41, "C#4", 1.6, 37), (84.95, "A3 E4", 3, 36),
    )
    for is_nylon, parts in [(False, piano), (True, nylon)]:
        for at, chord, hold, level in parts:
            for i, note in enumerate(chord.split()):
                hz = _hz(note)
                pan = -0.39 if is_nylon else 0.11 + 0.13 * np.log2(hz / 220)
                x = _note(rng, hz, hold, is_nylon)
                _put(bus, at + i * 0.046, x, level * 0.001, pan)
    _room(bus, rng)


def _air(bus, rng):
    # The trees are wide; the air contracts to a single point in the feed.
    # Start, end, low/high cut, level, stereo width.
    for at, end, lo, hi, level, width in (
        (6.88, 18.47, 95, 930, 0.0065, 0.88),
        (17.35, 26.6, 62, 395, 0.0045, 0.48),
        (24.86, 33.19, 125, 1250, 0.009, 0.93),
        (30.83, 37.18, 80, 460, 0.006, 0.54),
        (35.66, 42.45, 135, 720, 0.004, 0.04),
        (40.99, 52.38, 58, 330, 0.0065, 0.68),
        (51.71, 53.5, 92, 430, 0.004, 0.42),
        (55.57, 73.85, 108, 980, 0.0055, 0.74),
        (72.33, 80.55, 140, 1220, 0.006, 0.88),
        (79.66, 90, 84, 840, 0.0075, 0.87),
    ):
        t = _time(end - at)
        env = _fade(t, 0.88, 1.23)
        knots = np.arange(0, end - at + 1, 0.7)
        for side in (-width, width):
            drift = np.interp(t, knots, rng.uniform(0.42, 1, len(knots)))
            _put(bus, at, _noise(rng, t, lo, hi) * env * drift, level, side)

    # Short, overlapping flutters among the birches, then the paper map.
    for at, length, pan, level in (
        (12.21, 2.2, 0.46, 0.003), (15.73, 1.6, -0.71, 0.004),
        (25.64, 2.7, -0.66, 0.008), (27.07, 2.9, 0.81, 0.007),
        (29.36, 1.8, 0.54, 0.005), (31.18, 0.85, -0.32, 0.004),
        (72.85, 2.1, -0.55, 0.003), (78.06, 0.46, -0.28, 0.013),
        (85.86, 2.4, 0.72, 0.004),
    ):
        t = _time(length)
        flutter = np.abs(_noise(rng, t, 2, 18))
        leaves = _noise(rng, t, 780, 3850) * (0.4 + 0.6 * flutter)
        _put(bus, at, leaves * np.hanning(len(t)), level, pan)


def _summer(bus, rng, at, end, level):
    """Distant insect chorus, with individual field crickets at three distances."""
    t = _time(end - at)
    for pan, hz in [(-0.76, 3690), (0.57, 4280), (0.91, 3320)]:
        bed = _noise(rng, t, hz - 360, hz + 360)
        bed *= 0.68 + 0.32 * _wave(t, rng.uniform(0.42, 0.79))
        _put(bus, at, bed * _fade(t, 1.4, 0.74), level * 0.00092, pan)
        onset = at + rng.uniform(0.23, 1.28)
        while onset < end - 0.58:
            rate = rng.uniform(15, 24)
            s = _time(rng.integers(3, 7) / rate)
            wings = (0.5 - 0.5 * np.cos(2 * np.pi * rate * s)) ** 2
            chirr = _wave(s, hz + rng.uniform(-28, 28) - 110 * s)
            chirr += 0.17 * _noise(rng, s, hz - 250, hz + 180)
            x = chirr * wings * _fade(s, 0.046, 0.088)
            _put(bus, onset, x, level * rng.uniform(0.005, 0.014), pan)
            onset += rng.uniform(0.81, 2.64)


def _rain(bus, rng):
    # Fine spray beyond the window; irregular drops striking the sill nearby.
    t = _time(10.8)
    env = _fade(t, 1.9, 3.28)
    for pan in (-0.83, 0.83):
        sheet = _noise(rng, t, 350, 2150) + 0.41 * _noise(rng, t, 2300, 7100)
        sheet *= 0.86 + 0.14 * _wave(t, 0.24 + pan * 0.056)
        _put(bus, 41.19, sheet * env, 0.0078, pan)
        # A sparse impact train through two slightly different window resonances.
        drops = np.zeros_like(t)
        drops[rng.integers(len(t), size=620)] = rng.random(620) ** 3
        s = _time(0.078)
        tick = _noise(rng, s, 760, 5550) + 0.78 * _wave(s, 1150 + pan * 320)
        tick *= _strike(s, 0.00035, 0.007)
        _put(bus, 41.19, oaconvolve(drops, tick)[:len(t)] * env, 0.026, pan)


def _tap(bus, rng, at, hz, gain, pan, decay):
    t = _time(6 * decay)
    body = _wave(t, hz) + 0.48 * _wave(t, 1.67 * hz) + 0.24 * _wave(t, 2.9 * hz)
    hit = body * _strike(t, 0.00074, decay)
    hit += _noise(rng, t, 710, min(9000, 11 * hz)) * _strike(t, 0.00029, decay * 0.31)
    _put(bus, at, hit, gain, pan)


def _desk(bus, rng):
    for at in (19.93, 20.05, 20.26, 20.59, 24.4, 24.54, 24.63, 24.93,
               52.14, 52.36, 52.54, 52.67, 52.91, 53.26):
        pan = rng.uniform(-0.31, 0.11)
        enter = at in (24.93, 53.26)
        hz = 317 if enter else rng.uniform(460, 670)
        _tap(bus, rng, at, hz, 0.072 if enter else rng.uniform(0.032, 0.052), pan, 0.014)
        _tap(bus, rng, at + rng.uniform(0.044, 0.082), hz * 1.25, 0.018, pan, 0.007)

    # One muted message; the same glass D–A interval as the opening on sign-on.
    for at, note, gain, pan in [(22.1, "D5", 0.036, -0.25),
                                (55.45, "D5", 0.057, 0.17), (55.58, "A5", 0.047, 0.32)]:
        t = _time(1.27)
        f = _hz(note)
        ring = _wave(t, f) + 0.22 * _wave(t, 2.01 * f) + 0.075 * _wave(t, 3.88 * f)
        x = ring * _strike(t, 0.004, 0.14 if at < 30 else 0.23)
        _put(bus, at, x, gain, pan)
        _put(bus, at + 0.083, x, gain * 0.14, -pan)

    t = _time(0.115)
    _put(bus, 38.45, _wave(t, 740) * _fade(t, 0.009, 0.033), 0.026)
    t = _time(0.29)
    motor = (_wave(t, 128) + 0.32 * _wave(t, 256)) * _fade(t, 0.062, 0.118)
    _put(bus, 41.23, motor, 0.023, 0.25)


def _foley(bus, rng):
    # Wood settling, a garden panel closing, White Hat's stumble, two dice.
    for at, hz, gain, pan, decay in (
        (12.78, 218, 0.025, -0.57, 0.045), (12.9, 339, 0.014, -0.53, 0.032),
        (16.62, 187, 0.021, 0.63, 0.056), (31.81, 131, 0.033, -0.35, 0.077),
        (70.55, 223, 0.068, 0.52, 0.038), (70.63, 547, 0.043, 0.37, 0.017),
        (70.69, 386, 0.051, 0.28, 0.022), (70.85, 714, 0.026, 0.18, 0.013),
        (70.91, 510, 0.015, 0.15, 0.009),
    ):
        _tap(bus, rng, at, hz, gain, pan, decay)
    for at, hz, pan in [(78.77, 760, -0.32), (78.83, 980, 0.15)]:
        for i, delay in enumerate((0, 0.113, 0.184, 0.224, 0.245)):
            _tap(bus, rng, at + delay, hz, 0.027 * 0.69 ** i, pan + 0.062 * i, 0.009)

    # A little engine climbing in pitch and receding along the gravel.
    t = _time(2.9)
    turns = 66 * t + 11 * t * t - 2.3 * t ** 3
    engine = _wave(turns, 1) + 0.62 * _wave(turns, 2) + 0.2 * _wave(turns, 4)
    wheels = _noise(rng, t, 180, 1500) + 0.24 * _noise(rng, t, 1800, 4200)
    car = (engine + 0.61 * wheels) * _fade(t, 0.57, 2.32)
    _put(bus, 81.82, car, 0.016, -0.42 + t * 0.4)


def score() -> np.ndarray:
    """Return 90 s of stereo music and effects, float32 at 48 kHz. No dialogue."""
    rng = np.random.default_rng(9807)
    bus = np.zeros((90 * FS, 2), np.float32)
    _music(bus, rng)
    _air(bus, rng)
    _summer(bus, rng, 11.64, 18.24, 0.93)
    _summer(bus, rng, 76.59, 80.39, 0.55)
    _summer(bus, rng, 81.91, 90, 1.14)
    _rain(bus, rng)
    _desk(bus, rng)
    _foley(bus, rng)
    bus *= 1.2
    out = resample_poly(bus, RATE // FS, 1, axis=0)
    out[:round(6.8 * RATE)] = 0
    out[round(53.5 * RATE):round(55.45 * RATE)] = 0
    out[-RATE // 2:] *= np.linspace(1, 0, RATE // 2)[:, None]
    return out
