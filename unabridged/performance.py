"""Time the edit from each performance, then lay dialogue over the original score."""
import json
import sys
import wave
from pathlib import Path

import numpy as np

import lettering
import music

ROOT = Path(__file__).resolve().parent
RATE = 48000
HOLD = {
    2: 1.4, 3: 1.3, 4: 3.1, 6: .65, 7: .45, 8: .45, 9: .65, 10: 2.0, 12: 1.6,
    36: .75, 37: 4.2, 38: .75, 66: 12.5, 75: 1, 79: 1.25, 80: 1.25, 111: 1.0,
    87: 3.8, 134: 2.1, 189: 2.5, 194: 2.1, 195: 3.5, 202: 3.4, 213: 2.3, 221: 3.3, 222: 3.0,
    277: 1.5, 278: 1.2, 280: .8, 282: 2.3, 306: 1.4, 353: 2.8, 354: 2.6, 356: 2.7,
    358: 3.2, 359: 2.6, 360: 1.8, 361: 2.2, 363: 3, 364: 2.4, 378: 1.15, 392: 3,
    404: 6, 405: 1.6, 406: 3.5, 407: 2, 408: 2.3, 409: 2.6, 410: 2.7, 411: 6, 412: 13,
}
BREATH = {24: .5, 131: .65, 135: .95, 136: 1.35, 180: .75, 191: .8, 193: .6,
          340: 1.2, 355: 1.15, 357: 1.55, 362: .9, 383: .85, 384: 1, 403: 1.25}


def dialogue():
    return {int(p.stem): p for p in (ROOT / "voices").glob("*/*.wav") if p.stem.isdigit()}


def read(path):
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (RATE, 2, 1), path
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype("f") / 32768


def timing(events, paths, proof):
    pending = [e["id"] for e in events if e["voice"] and e["id"] not in paths]
    if pending and not proof:
        raise ValueError(f"Missing voice lines {pending}")
    frame = 0
    k = 0
    while k < len(events):
        first = events[k]
        group = [first]
        if first["kind"] == "crowd":
            for other in events[k+1:k+3]:
                if other["kind"] != "crowd" or other["scene"] != first["scene"]:
                    break
                if sum(len(e["text"]) for e in group) + len(other["text"]) > 87:
                    break
                group.append(other)
        k += len(group)
        voice_end = 0
        for e in group:
            i = e["id"]
            if e["voice"]:
                length = len(read(paths[i])) / RATE if i in paths else len(e["text"].split()) / 2.8
                lead = .1 if not voice_end else max(.5, voice_end - .22)
                e["at"] = frame / 24 + lead
                voice_end = lead + length + .09
        chars = sum(len(e["text"]) for e in group)
        if first["kind"] == "crowd":
            reading = max(1.4, chars / 18 + .42)
        elif first["voice"]:
            reading = max(.85, chars / 20.5)
        else:
            reading = HOLD.get(first["id"], max(1.15, chars / 16 + .2))
        end = frame + round(max(voice_end, reading) * 24)
        for e in group:
            e.update(start=frame / 24, end=end / 24)
        frame = end + round(BREATH.get(first["id"], .13 if first["voice"] else 0) * 24)
        if k < len(events) and first["scene"] != events[k]["scene"] and first["kind"] != "silent":
            frame += 6
    return events[-1]["end"]


def soundtrack(events, duration, paths):
    mix = music.score(events, duration)
    for e in events:
        if not e["voice"]:
            continue
        samples = read(paths[e["id"]])
        active = samples[np.abs(samples) > .008]
        assert len(active) > 300, e
        target = {"crowd": -24, "thought": -21}.get(e["kind"], -18)
        gain = 10**(target/20) / np.sqrt(np.mean(active**2))
        samples *= min(gain, .93 / np.max(np.abs(samples)))
        at = round(e["at"] * RATE)
        assert at + len(samples) <= round(e["end"] * RATE) + 1, e
        pan = .13 if e["speaker"] in {"blogger", "pony", "companion", "mom", "ontario"} else -.06
        mix[at:at+len(samples)] += samples[:, None] * np.array([1-pan, 1+pan], "f")
    with wave.open(str(ROOT / "mix.wav"), "wb") as wav:
        wav.setparams((2, 2, RATE, 0, "NONE", ""))
        for p in range(0, len(mix), RATE*10):
            x = mix[p:p+RATE*10]
            hot = np.abs(x) > .78
            x[hot] = np.sign(x[hot]) * (.78 + .16 * np.tanh((np.abs(x[hot])-.78)/.16))
            wav.writeframes((x * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    proof = "--proof" in sys.argv
    events = json.loads((ROOT/"panels.json").read_text(encoding="utf8"))
    if proof:
        events = [e for e in events if e["id"] < 10 or 125 <= e["id"] <= 136]
    paths = dialogue()
    duration = timing(events, paths, proof)
    cards = lettering.cards(events)
    print(f"{duration:.2f}s / {len(cards)} cues / {len(events)} beats", flush=True)
    target = ROOT / ("proof-timed.json" if proof else "timed.json")
    target.write_text(json.dumps(events, indent=2, ensure_ascii=False), encoding="utf8")
    if not proof:
        soundtrack(events, duration, paths)
