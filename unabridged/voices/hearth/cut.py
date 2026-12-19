"""Regenerate the approved, sample-aligned WAV cuts from the local MP3s."""
import json
import wave

import numpy as np

from inspect_audio import RATE, STEP, rms, samples
from scripts import PILOT, RAW, ROOT, ROWS, take

# Midpoints of inter-line silences, reviewed against the Whisper transcripts.
# Leave the pauses within a single event intact.
CUTS = {
    'teen': [2.04, 3.70, 4.46, 6.55, 8.66, 9.77, 10.5, 11.33, 13.62, 15.01,
             25.18, 25.87, 28.05, 30.60, 34.42, 35.19, 37.55, 41.86, 43.37, 44.65,
             45.65, 47.77],
    'blogger': [1.24, 2.46, 10.37, 14.25, 17.63, 18.82, 21.48, 24.26, 27.48,
                32.08, 33.73, 39.20, 42.10, 43.02, 47.20, 48.92],
    'lead_a': [4.46, 7.12, 8.16, 10.82, 11.86, 14.72, 17.23, 18.46, 19.21, 20.98,
               22.98, 26.62, 29.88, 34.24, 36.07, 37.12, 38.80, 40.15, 43.44],
    'lead_b': [5.1, 7.83, 12.92, 17.98, 20.66, 26.55, 30.28, 32.94, 38.15, 40.20,
               41.46, 43.29, 46.34, 47.72, 49.31, 50.67, 52.31, 54.38, 55.34,
               59.44, 64.19, 69.10, 73.73, 79.16, 80.18],
}


def cut(i, x, left, right):
    low, high = round(left*RATE), round(right*RATE)
    active = np.flatnonzero(rms(x[low:high]) >= 90)
    assert len(active) > 15, i
    first = low + active[0]*STEP
    last = low + (active[-1]+1)*STEP
    start = first - round(.105*RATE)
    end = last + round(.11*RATE)
    # Some sources begin or end before the full handle. Pad without borrowing
    # any audio from an adjacent event.
    a, b = max(start, low), min(end, high)
    audio = np.pad(x[a:b], (a-start, end-b))
    ramp = np.linspace(0, 1, round(.006*RATE))
    audio[:len(ramp)] = audio[:len(ramp)] * ramp
    audio[-len(ramp):] = audio[-len(ramp):] * ramp[::-1]
    path = ROOT / f'{i:03}.wav'
    with wave.open(str(path), 'wb') as out:
        out.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        out.writeframes(audio.tobytes())
    return dict(id=i, speaker=ROWS[i]['speaker'], text=ROWS[i]['text'], source=take(i),
                start=a/RATE, end=b/RATE, duration=len(audio)/RATE)


if __name__ == '__main__':
    edits = []
    for name in dict.fromkeys(map(take, ROWS)):
        x = samples(name)
        ids = [i for i in ROWS if take(i) == name]
        if name in CUTS:
            times = [0, *CUTS[name], len(x)/RATE]
            spans = list(zip(times, times[1:]))
        else:
            spans = [PILOT[i][1:3] for i in ids]
        for i, (a, b) in zip(ids, spans, strict=True):
            edits.append(cut(i, x, a, b))
    edits.sort(key=lambda row: row['id'])
    assert [row['id'] for row in edits] == list(ROWS)
    (RAW / 'edits.json').write_text(json.dumps(edits, indent=2), 'utf-8')
    print(len(edits), 'files;', round(sum(row['duration'] for row in edits), 3), 'seconds')
