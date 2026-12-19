"""Inspect silences and export reviewed cuts from the original takes and pickups."""
import json
import wave

import numpy as np

from prepare import panels, recorded, replaced, roles, raw
from recognize import decode

rate = 48000
step = 240  # 5 ms


def gaps(rms, threshold, shortest):
    active = np.flatnonzero(rms > threshold)
    return [(int(a + 1), int(b)) for a, b in zip(active, active[1:]) if b - a > shortest]


def inspect(role, rms, words):
    print(f"{role}: {len(rms)/200:.3f}s")
    print("RMS percentiles:", np.percentile(rms, [2, 10, 25, 50, 95]).round(5))
    for a, b in gaps(rms, .004, 28):
        cut = (a + b) / 400
        n = sum((x+y)/2 < cut for x, y, _ in words)
        before = " ".join(w for _, _, w in words[max(0, n-4):n])
        after = " ".join(w for _, _, w in words[n:n+4])
        print(f"{a/200:6.3f}-{b/200:6.3f} {cut:6.2f} {before:>30} | {after}")


def write_clip(event, audio, rms, a, b):
    left, right = round(a * 200), round(b * 200)
    # Low breath noise continues through the pause between 266 and 268.
    threshold = .004 if event in (266, 268) else .001
    active = np.flatnonzero(rms[left:right] > threshold)
    start, stop = left + int(active[0]), left + int(active[-1]) + 1
    lo, hi = max(left, start - 20), min(right, stop + 22)
    clip = audio[lo*step:hi*step].copy()
    fade = np.linspace(0, 1, step)
    clip[:step] *= fade
    clip[-step:] *= fade[::-1]
    clip = np.pad(clip, ((20-start+lo)*step, (22-hi+stop)*step))
    if event == 211:
        # The original "I've found" sounds like "I found". Use the clearer
        # "I've" from 203 on the same take, crossfading into the F for 10 ms.
        opening = audio[round(7.39*rate):round(7.675*rate)].copy()
        opening[:step] *= fade
        body = clip[round((21.275 - start/200 + .1)*rate):]
        blend = np.linspace(0, 1, 2*step)
        opening[-2*step:] += (body[:2*step] - opening[-2*step:]) * blend
        clip = np.concatenate([opening, body[2*step:]])
    name = f"{event:03}.wav"
    with wave.open(str(raw.parent / name), "wb") as fp:
        fp.setparams((1, 2, rate, len(clip), "NONE", ""))
        fp.writeframes(np.rint(np.clip(clip, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"{name}  {start/200:6.3f} - {stop/200:6.3f}  {len(clip)/rate:5.2f}s  "
          f"cut margins {(start-left)*5:3d} {(right-stop)*5:3d}ms  peak {max(abs(clip)):.3f}")
    result = dict(file=name, start=start/200, stop=stop/200, duration=len(clip)/rate)
    if event == 211:
        result["edit"] = "Opening from 7.390-7.675 s; body from 21.275 s; 10 ms crossfade."
    return result


if __name__ == "__main__":
    cuts = json.loads((raw / "cuts.json").read_text())
    results = []
    for role, ids in recorded.items():
        path = raw / f"{role}.mp3"
        audio = decode(path)
        rms = np.sqrt(np.mean(audio[:len(audio)//step*step].reshape(-1, step)**2, axis=1))
        if role not in cuts:
            word_path = raw / f"{role}.json"
            inspect(role, rms, json.loads(word_path.read_text()) if word_path.exists() else [])
            continue
        # The fourth pilot line is a shortened version of 386 and must be excluded.
        bounds = [0, *cuts[role], 9.9 if role == "pilot" else len(rms)/200]
        assert len(bounds) == len(ids)+1, (role, len(bounds), len(ids))
        for event, a, b in zip(ids, bounds, bounds[1:]):
            if role in roles and event in replaced:
                continue
            clip = write_clip(event, audio, rms, a, b)
            results.append(dict(source=path.name, speaker=panels[event]["speaker"],
                                text=panels[event]["text"], **clip))
    (raw / "alignment.json").write_text(json.dumps(results, indent=2))
