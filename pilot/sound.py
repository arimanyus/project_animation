"""Stereo mix for Internet Friends. Cue positions are 24 fps frames."""

from pathlib import Path
import subprocess
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

FPS, FRAMES, RATE = 24, 180, 48_000
STEP = RATE // FPS
MEDIA = Path(__file__).parent / "media"
PRESS, WELCOME, PUSH, SKY = 109, 131, 149, 165
CROWD_BLINK, MEGAN_BLINK, BEDROOM = 60, 68, 96
TYPING, SEND, REPLY = (130, 133, 136), 139, 154


def time(seconds):
    return np.arange(round(RATE * seconds)) / RATE


def tone(t, hz):
    return np.sin(2 * np.pi * hz * t)


def envelope(t, attack, decay):
    return -np.expm1(-t / attack) * np.exp(-t / decay)


def voice(name, spans, tempo, band):
    """Join takes at silent boundaries, then shorten without changing pitch."""
    source = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(MEDIA / f"{name}.mp3"),
        "-ar", str(RATE), "-ac", "1", "-f", "f32le", "-"])
    x = np.frombuffer(source, "<f4")
    parts = []
    for a, b in spans:
        piece = x[round(a * RATE):round(b * RATE)].copy()
        fade = np.linspace(0, 1, 240)
        piece[:240] *= fade
        piece[-240:] *= fade[::-1]
        parts.append(piece)
    paced = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "1",
        "-i", "-", "-af", f"atempo={tempo}", "-f", "f32le", "-"],
        input=np.concatenate(parts).tobytes())
    x = sosfilt(butter(2, band, fs=RATE, btype="bandpass", output="sos"),
                np.frombuffer(paced, "<f4"))
    return np.tanh(x / (4 * x.std()))


def opening(mix, noise, place, glass):
    kid = voice("kid2", [(0.04, 0.59), (0.68, 1.98)], 1.10, (95, 14800))
    mom = voice("mom1", [(0.15, 0.82), (0.92, 2.39), (2.6, 3.83)], 1.13, (125, 7800))
    greeting = voice("welcome1", [(0.05, 1.03)], 1.06, (310, 5400))
    place(0, kid, 0.93, -0.05)
    place(40, mom, 0.86, -0.22)
    place(WELCOME - 1, greeting, 0.91, 0.12)

    # The doorway is left of the desk. The little speaker opens into a large space.
    for line, start, decay, level in [(kid, 0, 0.08, 0.07), (mom, 40, 0.12, 0.19),
                                      (greeting, WELCOME - 1, 0.32, 0.26)]:
        t = time(4 * decay)
        for pan in (-0.75, 0.75):
            ir = noise(t, 200, 5000) * envelope(t, 0.014, decay)
            echo = fftconvolve(line, ir / np.linalg.norm(ir))
            place(start + 0.7 + 0.24 * pan, echo / echo.std(), level * 0.12, pan)

    # Air in the birches, a night insect, a sustained open fifth.
    t = time(PUSH / FPS)
    for pan in (-0.8, 0.8):
        breeze = noise(t, 140, 1400) * (0.65 + 0.3 * tone(t, 0.32 + pan * 0.08))
        place(0, breeze, 0.008, pan)
    for f, pan in [(4, 0.66), (36, -0.7), (56, -0.63), (86, 0.6)]:
        t = time(0.26)
        place(f, tone(t, 3670 + pan * 86) * tone(t, 8)**6 * np.hanning(len(t)), 0.018, pan)
    for f, hz in [(0, 146.83), (34, 220), (51, 293.66), (75, 329.63)]:
        t = time((PRESS - f) / FPS)
        pad = (tone(t, hz) + tone(t, hz + 0.54) + 0.2 * tone(t, 2 * hz))
        place(f, pad * np.sin(np.pi * t / t[-1]), 0.014, (-1)**f * 0.35)

    # Finger meets plastic, three pairs of dialing tones, carrier and static.
    t = time(0.13)
    key = tone(t, 320) * envelope(t, 0.001, 0.025)
    key += noise(t, 800, 7400) * envelope(t, 0.0004, 0.007)
    place(PRESS, key, 0.27, 0.07)
    place(PRESS + 1.45, key, 0.13)
    for f, low, high in [(111, 770, 1336), (113.7, 852, 1477), (116.3, 770, 1209)]:
        t = time(0.085)
        place(f, (tone(t, low) + tone(t, high)) * np.hanning(len(t))**0.4, 0.105, 0.12)
    t = time(0.49)
    carrier = tone(t, 2100) * (0.72 + 0.28 * tone(t, 15)) + tone(t, 465 + 1660 * t)
    blend = np.clip((t - 0.21) / 0.03, 0, 1)
    handshake = (1 - blend) * carrier + blend * noise(t, 480, 3430)
    place(118.8, handshake * np.hanning(len(t))**0.36, 0.111, 0.1)

    # The last modem pitch resolves into the sky. Leave the voice in front.
    t = time(1.75)
    place(138, noise(t, 150, 4900) * np.exp(-((t - 1.01) / 0.31)**2), 0.034)
    for f, hz in [(PUSH, 293.66), (154, 440), (158, 587.33), (161, 880)]:
        glass(f, hz, 0.073, (f - 155) / 10)
    t = time(0.78)
    place(162, tone(t, 66 + 67 * np.exp(-18 * t)) * envelope(t, 0.004, 0.22), 0.29)
    for hz, pan in [(146.83, 0), (220, -0.6), (293.66, 0.6), (369.99, 0.25)]:
        place(SKY, (tone(t, hz) + tone(t, hz + 0.44)) * envelope(t, 0.06, 0.72), 0.047, pan)
    glass(SKY + 2, 1174.66, 0.105, 0.28)
    mix[-STEP * 3:] *= np.linspace(1, 0, STEP * 3)[:, None]
    return mix * (0.83 / np.max(np.abs(mix)))


def effects(pilot=False):
    rng = np.random.default_rng(3338)
    mix = np.zeros((FRAMES * STEP, 2))

    def noise(t, low, high):
        band = butter(3, [low, high], fs=RATE, btype="bandpass", output="sos")
        x = sosfilt(band, rng.standard_normal(len(t)))
        return x / x.std()

    def place(frame, x, gain, pan=0):
        start = round(frame * STEP)
        out = mix[start:start + len(x)]
        fade = np.minimum(1, np.arange(len(out))[::-1] / (RATE * 0.004))
        out += (gain * x[:len(out)] * fade)[:, None] * np.sqrt([(1 - pan) / 2, (1 + pan) / 2])

    def glass(frame, hz, gain, pan=0):
        t = time(0.85)
        ring = tone(t, hz) + 0.25 * tone(t, 2.01 * hz) + 0.1 * tone(t, 3.88 * hz)
        hit = ring * envelope(t, 0.002, 0.16)
        place(frame, hit, gain, pan)
        place(frame + 1.8, hit, gain * 0.17, -pan)
        place(frame + 3.1, hit, gain * 0.08, pan)

    if pilot:
        return opening(mix, noise, place, glass)

    # Pings multiply around the voice, then collapse to mono on the crowd blink.
    t = time(MEGAN_BLINK / FPS)
    place(0, (tone(t, 73.42) + tone(t, 74.1)) * np.sin(np.pi * t / t[-1]), 0.028)
    for i, frame in enumerate([0, 13, 29, 39, 46, 50, 53, 55, 57, 58, 59]):
        hz = (880, 1174.66, 1318.51, 1760)[i % 4]
        glass(frame, hz, 0.17 if i == 0 else 0.047, (-1) ** i * 0.65)
    t = time(0.23)
    place(CROWD_BLINK, tone(t, 68 + 82 * np.exp(-34 * t)) * envelope(t, 0.001, 0.064), 0.33)
    place(CROWD_BLINK, noise(t, 700, 6200) * envelope(t, 0.0006, 0.009), 0.07)
    cut = MEGAN_BLINK * STEP
    mix[cut - 192:cut] *= np.linspace(1, 0, 192)[:, None]
    mix[cut:] = 0

    # After the silence, the opening notification returns as a distant summer chirp.
    glass(85, 1760, 0.052, 0.22)
    t = time((FRAMES - BEDROOM) / FPS)
    place(BEDROOM, noise(t, 95, 520) * (1 - np.exp(-t * 6)), 0.012)
    for frame, pan in [(96, -0.64), (117, 0.5), (146, -0.6), (165, 0.55)]:
        t = time(0.27)
        trill = np.sin(2 * np.pi * 8 * t) ** 6
        place(frame, tone(t, 3570 + 65 * pan) * trill * np.hanning(len(t)), 0.015, pan)

    # Compress the dial-up handshake into the time it takes the CRT to wake up.
    for frame, frequencies in [(99, (770, 1336)), (102, (852, 1477)), (105, (770, 1209))]:
        t = time(0.088)
        place(frame, sum(tone(t, f) for f in frequencies) * np.hanning(len(t)), 0.063, 0.25)
    t = time(0.76)
    carrier = tone(t, 2100) * (0.6 + 0.4 * tone(t, 15))
    sweep = tone(t, 480 + t * 740)
    hiss = noise(t, 460, 3390)
    blend = np.clip((t - 0.26) / 0.09, 0, 1)
    place(108, ((1 - blend) * (carrier + sweep) + blend * hiss) * np.hanning(len(t)), 0.085, 0.25)

    # Three key presses, a heavier return, then a two-note answer from the other side.
    for frame, hz in zip((*TYPING, SEND), (610, 520, 685, 310)):
        t = time(0.1)
        key = (tone(t, hz) + 0.45 * tone(t, 1.62 * hz)) * envelope(t, 0.0008, 0.019)
        key += noise(t, 1000, 7200) * envelope(t, 0.0003, 0.004)
        place(frame, key, 0.19 if frame == SEND else 0.112, -0.15)
        place(frame + 1.3, key, 0.044, -0.08)
    glass(REPLY, 587.33, 0.14, 0.15)
    glass(REPLY + 3, 880, 0.13, 0.15)
    mix[-5 * STEP:] *= np.linspace(1, 0, 5 * STEP)[:, None]
    return mix


def write_mix(path, pilot=True):
    path.parent.mkdir(exist_ok=True)
    samples = effects(pilot)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, RATE, 0, "NONE", ""))
        wav.writeframes((samples.clip(-1, 1) * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    write_mix(Path(__file__).resolve().parents[1] / "output" / "internet-friends-mix.wav")
