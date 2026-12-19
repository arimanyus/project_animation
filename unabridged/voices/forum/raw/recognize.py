import json
import subprocess
import sys

import numpy as np

from prepare import raw, roles


def decode(file, rate=48000):
    cmd = ["ffmpeg", "-v", "error", "-i", str(file), "-ac", "1", "-ar", str(rate),
           "-f", "f32le", "-"]
    return np.frombuffer(subprocess.check_output(cmd), dtype="<f4")


if __name__ == "__main__":
    from faster_whisper import WhisperModel

    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=3,
                         local_files_only=True)
    for role in sys.argv[1:] or [*roles, "pilot"]:
        audio = decode(raw / f"{role}.mp3", 16000)
        print(role, len(audio) / 16000, flush=True)
        segments, _ = model.transcribe(audio, language="en", word_timestamps=True,
                                       condition_on_previous_text=False, beam_size=3)
        words = []
        for s in segments:
            print(f"{s.start:6.2f}-{s.end:6.2f}", s.text, flush=True)
            words.extend([round(float(w.start), 3), round(float(w.end), 3), w.word.strip()]
                         for w in s.words)
        (raw / f"{role}.json").write_text(json.dumps(words), encoding="utf8")
