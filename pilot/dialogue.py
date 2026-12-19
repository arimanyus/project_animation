"""Voice edit and optional English captions for the full cut. Times in seconds."""

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve

from score import score
from sound import RATE, voice, write_mix

# In, subtitle out, take, source handles, tempo, caption. Cuts fall in breaths.
LINES = [
    (7.42, 8.65, "boy2", [(0, 1.32)], 1, "Whee!"),
    (8.72, 10.46, "ca1", [(0, 1.86)], 1, "Hi! Where do you live?"),
    (10.49, 12.08, "boy2", [(2.10, 3.76)], 1, "Virginia. You?"),
    (12.10, 15.10, "ca1", [(2.87, 3.97), (4.19, 6.24)], 1.02,
     "California. Does Virginia\nhave fireflies?"),
    (15.14, 15.97, "boy2", [(4.44, 5.35)], 1, "Yeah!"),
    (16.0, 17.79, "ca2", [(7.12, 8.97)], 1, "Ooh, jealous!"),
    (17.95, 20.78, "lead1", [(.06, 2.93)], 1,
     "I've never talked to someone\nabout this stuff before."),
    (20.88, 22.0, "friend1", [(.05, 1.21)], 1, "Me neither."),
    (24.44, 25.78, "friend2", [(1.91, 3.08)], 1, "We should meet up!"),
    (25.98, 27.84, "friend1", [(3.91, 5.80)], 1, "I love birch trees."),
    (27.92, 30.98, "lead1", [(6.17, 9.12)], 1,
     "Yeah. They look like they belong\nin a painting."),
    (31.29, 36.02, "hat2", [(0, 4.87)], 1.01,
     "Soon it won't have any weird corners\nat all. Just a few big walled gardens."),
    (36.15, 38.54, "bot1", [(.02, 2.45)], 1, "[Bot] Hi. I'm a large language model."),
    (38.62, 41.03, "friend1", [(6.38, 8.72)], 1, "Are any of these people even real?"),
    (41.25, 42.54, "bot1", [(3.70, 4.93)], 1, "[Bot] How are you today?"),
    (42.60, 44.91, "lead1", [(9.83, 12.22)], 1, "Honestly? I feel lonely."),
    (44.97, 48.07, "bot1", [(6.13, 9.20)], 1,
     "[Bot] You're not alone.\nWhat should we explore together?"),
    (48.39, 50.02, "lead1", [(12.97, 14.35)], 1, "You're not my friend."),
    (50.44, 51.82, "lead1", [(15.03, 16.32)], 1, "I miss my friends."),
    (53.43, 54.47, "lead1", [(17.02, 17.77)], 1, "Hello?"),
    (55.46, 57.57, "friend1", [(9.38, 11.53)], 1, "[Chime] Hey, I saw you were online."),
    (57.66, 59.85, "lead1", [(18.52, 20.82)], 1.02, "I hate that I can't trust anyone."),
    (59.93, 63.62, "friend1", [(12.24, 16.30)], 1.07,
     "I never thought I'd say this,\nbut I miss internet strangers."),
    (64.09, 65.91, "friend1", [(16.75, 18.86)], 1.08, "Or if a friend vouches for them."),
    (65.91, 68.91, "on2", [(.83, 1.88), (2.08, 4.24)], 1.06,
     "Some kind of, like,\ndistributed network of trust."),
    (68.95, 70.65, "hat2", [(5.68, 7.36)], 1, "[White Hat] Everybody stand back."),
    (70.97, 72.72, "hat2", [(7.75, 9.55)], 1, "I know about protocols."),
    (72.78, 76.39, "hat1", [(10.53, 14.23)], 1,
     "We sign the keys of the people we know\nto vouch for their identities."),
    (76.43, 77.75, "lead1", [(21.31, 22.65)], 1, "What's Ontario like?"),
    (77.78, 81.56, "on1", [(5.69, 9.59)], 1,
     "Beautiful summers.\nGreat stargazing outside the cities."),
    (81.64, 83.34, "lead1", [(23.00, 24.71)], 1, "Ooh, jealous!"),
]


def stamp(t):
    minutes, ms = divmod(round(t*1000), 60_000)
    return f"00:{minutes:02}:{ms//1000:02},{ms%1000:03}"


def captions(path):
    cues = [(a, b, text) for a, b, *_, text in LINES]
    cues += [(22.09, 24.40, "[Message] I'll be in your city\nnext week."),
             (52.0, 53.36, "[Keys tapping] Connecting to forum..."),
             (83.45, 85.31, "[Engine fades into crickets]"),
             (85.46, 88.27, "[Soft piano and strings]")]
    intro = path.with_name("internet-friends-pilot.en.srt").read_text(encoding="utf-8")
    blocks = [intro.strip()]
    last = 0
    for i, (a, b, text) in enumerate(sorted(cues), 6):
        assert last <= a < b
        blocks.append(f"{i}\n{stamp(a)} --> {stamp(b)}\n{text}")
        last = b
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def mix(path, srt):
    intro = path.with_name("internet-friends-mix.wav")
    if not intro.exists():
        write_mix(intro)
    rate, opening = wavfile.read(intro)
    assert rate == RATE and opening.shape == (round(7.5*RATE), 2)
    master = score()
    master[:len(opening)] += opening/32768.
    rng = np.random.default_rng(3338)
    t = np.arange(int(.48*RATE))/RATE
    room = rng.normal(size=len(t))*np.exp(-t/.078)*(1-np.exp(-t/.018))
    room /= np.linalg.norm(room)
    for at, _, take, spans, pace, _ in LINES:
        role = take[:-1]
        pan = {"lead": -.07, "boy": -.08, "ca": .13, "friend": .11, "on": .09}.get(role, 0)
        band = (190, 6900) if role == "bot" else (84, 14900)
        line = voice(f"cast/{take}", spans, pace, band)
        level = .126 if 42 < at < 55 else .151
        line *= level/line.std()
        start = round(at*RATE)
        master[start:start+len(line)] += line[:, None]*np.sqrt([1-pan, 1+pan])
        if role != "bot":
            wet = fftconvolve(line, room)*(.13 if at < 9 else .059)
            for c in range(2):
                offset = start + round((.014+.009*c)*RATE)
                master[offset:offset+len(wet), c] += wet
    # Round only peaks, leaving quiet breaths and the long final chord intact.
    peaks = np.abs(master) > .61
    master[peaks] = np.sign(master[peaks])*(.61 + .22*np.tanh((abs(master[peaks])-.61)/.22))
    # Leave headroom for intersample peaks after AAC encoding.
    wavfile.write(path, RATE, np.rint(master*.86*32767).astype("<i2"))
    captions(srt)
