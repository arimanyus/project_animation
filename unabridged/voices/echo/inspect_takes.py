"""Inspect takes locally: Whisper word anchors plus RMS voiced regions in seconds."""
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
RATE = 48000


def decode(path):
    audio = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-ar", str(RATE),
        "-ac", "1", "-f", "f32le", "-"])
    return np.frombuffer(audio, "<f4")


def regions(x, gap=.22, db=-48):
    step = RATE // 200
    rms = np.sqrt(np.mean(x[:len(x)//step*step].reshape(-1, step)**2, axis=1))
    idx = np.flatnonzero(rms > 10**(db/20))
    return [(a[0]/200, (a[-1]+1)/200) for a in np.split(idx, np.where(np.diff(idx) > gap*200)[0]+1)
            if len(a) >= 2]


if __name__ == "__main__":
    from faster_whisper import WhisperModel
    RAW.mkdir(exist_ok=True)
    if sys.argv[1] == "pilot":
        pilot = HERE.parents[2] / "pilot/media"
        names = "kid2 mom1 welcome1 cast/boy2 cast/ca1 cast/ca2 cast/bot1 cast/on1".split()
        for name in names:
            shutil.copy(pilot / (name+".mp3"), RAW)
        files = [RAW / (Path(n).name+".mp3") for n in names]
    else:
        files = [RAW / (n+".mp3") for n in sys.argv[1:]]
    model = WhisperModel("small", device="cpu", local_files_only=True, cpu_threads=3, compute_type="int8")
    for path in files:
        x = decode(path)
        segments, _ = model.transcribe(str(path), language="en", word_timestamps=True,
                                       condition_on_previous_text=False, beam_size=3)
        words = [f"{w.start:.2f}-{w.end:.2f} {w.word.strip()}" for seg in segments for w in seg.words]
        report = (f"{path.stem} {len(x)/RATE:.3f}s\n" +
                  " ".join(f"{a:.3f}-{b:.3f}" for a,b in regions(x)) + "\n" +
                  " ".join(words) + "\n")
        path.with_suffix(".txt").write_text(report, encoding="utf8")
        print(report, flush=True)
