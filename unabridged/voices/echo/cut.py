"""Rebuild frozen event WAVs from the verified local masters and write the edit log."""
import json

import numpy as np
import soundfile as sf

from inspect_takes import RATE, RAW, decode, regions
from scripts import CAST, HERE, NEW, PILOT, ROWS

# Windows around individual lines in the pilot masters (silence on both sides).
WINDOWS = {
    "kid2": [(0, 2.16)], "mom1": [(0, 3.92)], "welcome1": [(0, 1.2)],
    "boy2": [(0, 1.6), (1.8, 4), (4.1, 5.6)],
    "ca1": [(2.4, 4.05)], "ca2": [(6.7, 9.4)],
    "bot1": [(0, 3), (0, .76), (3, 5.5), (7.43, 9.2)],
    "on1": [(5, 7.18), (7.18, 9.6)],
}

# Per-generation credit_costs at submission (integer), distinct from final price.credits.
SUBMITTED = dict(kid=249, california=77, extra=359, friend=188,
                 stranger=35, bot=223, companion=271, ontario=15)


def spans(take, x):
    if take in WINDOWS:
        for start, end in WINDOWS[take]:
            speech = regions(x[round(start*RATE):round(end*RATE)])
            yield start+speech[0][0], start+speech[-1][1]
    else:
        speech = regions(x, gap=.28, db=-55)
        if take == "california":  # The greeting and initials share one event.
            speech[:2] = [(speech[0][0], speech[1][1])]
        yield from speech


def render(i, x, a, b):
    # Tighten on a consistent -48 dB RMS reference after identifying the line.
    core = regions(x[round(a*RATE):round(b*RATE)])
    a, b = a+core[0][0], a+core[-1][1]
    # Keep real room tone and fill missing edge handles with digital silence.
    lo, hi = round((a-.115)*RATE), round((b+.115)*RATE)
    y = np.pad(x[max(0,lo):hi], (max(0,-lo), max(0,hi-len(x))))
    fade = np.linspace(0, 1, RATE//200)
    y[:len(fade)] *= fade
    y[-len(fade):] *= fade[::-1]
    y *= min(1, .98/np.max(abs(y)))
    path = HERE/f"{i:03}.wav"
    sf.write(path, y, RATE, subtype="PCM_16")
    with sf.SoundFile(path) as file:
        assert (file.samplerate, file.channels, file.subtype) == (RATE, 1, "PCM_16")
        audio = file.read()
    active = regions(audio, db=-48)
    duration = len(audio)/RATE
    lead, tail = active[0][0], duration-active[-1][1]
    assert .07 <= lead <= .15 and .07 <= tail <= .15, (i, lead, tail)
    assert .01 < np.max(abs(audio)) < 1
    return dict(id=i, speaker=ROWS[i]["speaker"], text=ROWS[i]["text"],
                start=round(a,3), end=round(b,3), duration=duration,
                lead=round(lead,3), tail=round(tail,3))


if __name__ == "__main__":
    takes, events = {}, []
    for take, ids in (PILOT | NEW).items():
        if not ids:
            continue
        x = decode(RAW/f"{take}.mp3")
        for i, (a, b) in zip(ids, spans(take,x), strict=True):
            events.append(dict(take=take, **render(i,x,a,b)))
        if take in NEW:
            receipt = json.loads((RAW/f"{take}.json").read_text())
            receipt.pop("words")
            receipt["submitted"] = SUBMITTED[take]
            receipt["charged"] = round(receipt["charged"], 2)
            takes[take] = receipt
        else:
            takes[take] = dict(name=CAST[ROWS[ids[0]]["speaker"]][0], pilot=True, charged=0)
    assert sorted(e["id"] for e in events) == sorted(ROWS)
    assert {p.name for p in HERE.glob("*.wav")} == {f"{i:03}.wav" for i in ROWS}
    stats = dict(files=len(events), duration=round(sum(e["duration"] for e in events),3),
                 credits={k:sum(t.get(k,0) for t in takes.values()) for k in ("estimate","submitted","charged")})
    print(stats)
    log = dict(**stats, takes=takes, events=sorted(events,key=lambda e:e["id"]))
    (HERE/"edit.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf8")
