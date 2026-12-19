"""Read back the final WAVs and check them against the frozen event list."""
import json
import wave
from collections import Counter

import numpy as np

from inspect_audio import RATE, rms
from scripts import RAW, ROOT, ROWS

assert {p.name for p in ROOT.glob('*.wav')} == {f'{i:03}.wav' for i in ROWS}
edits = json.loads((RAW / 'edits.json').read_text('utf-8'))
assert [e['id'] for e in edits] == list(ROWS)
frames = 0
peak = 0
for edit in edits:
    i = edit['id']
    with wave.open(str(ROOT / f'{i:03}.wav'), 'rb') as f:
        assert f.getparams()[:3] == (1, 2, RATE) and f.getcomptype() == 'NONE', i
        data = np.frombuffer(f.readframes(f.getnframes()), '<i2')
        assert len(data) == f.getnframes() == round(edit['duration']*RATE), i
    frames += len(data)
    peak = max(peak, int(np.max(np.abs(data.astype(float)))))
    levels = rms(data)
    active = np.flatnonzero(levels >= 90)
    assert len(active) > 15 and max(levels) > 350, i
    assert 14 <= active[0] <= 30 and 14 <= len(levels)-1-active[-1] <= 30, i
    assert not data[0] and not data[-1], i

print(Counter(e['speaker'] for e in edits), 'verified, seconds:', frames/RATE,
      'peak:', peak, 'mono, PCM16, 48 kHz')
