import json
import re
import wave
from difflib import SequenceMatcher

import numpy as np

from prepare import panels, raw, recorded, roles
from split import rate, step


def tokens(text):
    text = re.sub(r"9\s*[-/]11", "nine eleven", text.lower()).replace("30", "thirty")
    return re.findall(r"[a-z0-9]+", text.replace("'", ""))


rows = [r for r in panels if r["speaker"] in roles and r["voice"]]
files = {f"{r['id']:03}.wav" for r in rows}
assert files == {p.name for p in raw.parent.glob("*.wav")}
edits = json.loads((raw / "alignment.json").read_text())
assert len(files) == len(edits) and {e["file"] for e in edits} == files
total = 0
for e in edits:
    role = panels[int(e["file"][:3])]["speaker"]
    assert e["speaker"] == role
    assert e["source"] == "pilot.mp3" or e["source"].removesuffix(".mp3").split("-")[0] == role
    with wave.open(str(raw.parent / e["file"])) as fp:
        assert fp.getparams()[:3] == (1, 2, rate) and fp.getcomptype() == "NONE"
        y = np.frombuffer(fp.readframes(fp.getnframes()), dtype="<i2").astype(float)/32768
    total += len(y)/rate
    assert .01 < max(abs(y)) < .99999, e["file"]
    rms = np.sqrt((y.reshape(-1, step)**2).mean(axis=1))
    ix = np.flatnonzero(rms > (.004 if e["file"] in ("266.wav", "268.wav") else .001))
    margins = (ix[0], len(rms)-ix[-1]-1)
    assert min(margins) >= 14 and max(margins) <= 30, (e["file"], margins)
    if np.max(abs(y[:2400])) > .01 or np.max(abs(y[-2400:])) > .01:
        print("Edge", e["file"])
print(f"Verified {len(files)} mono PCM16 WAVs at 48000 Hz, {total:.3f}s")

for source in dict.fromkeys(e["source"] for e in edits):
    text = " ".join(panels[i]["text"] for i in recorded[source.removesuffix(".mp3")])
    words = json.loads((raw / source).with_suffix(".json").read_text())
    if source == "pilot.mp3":
        words = [w for w in words if w[0] < 9.9]
    reference = tokens(text)
    actual = tokens(" ".join(w[2] for w in words))
    print(source, len(reference), "reference tokens,", len(actual), "detected in original take")
    for op, a, b, x, z in SequenceMatcher(None, reference, actual, autojunk=False).get_opcodes():
        if op != "equal":
            print("  ", reference[max(0,a-3):b+3], "=>", actual[max(0,x-3):z+3])
