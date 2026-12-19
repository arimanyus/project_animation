"""Transcribe the saved recordings offline and inspect gaps in the waveform."""
import json
import shutil
import subprocess
import sys

import numpy as np

from scripts import PILOT, RAW, ROOT

RATE = 48000
STEP = RATE // 200


def samples(name):
    path = RAW / (name + '.mp3')
    if not path.exists() and name in {x[0] for x in PILOT.values()}:
        shutil.copyfile(ROOT.parents[2] / 'pilot/media/cast' / path.name, path)
    data = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path),
                                    '-ac', '1', '-ar', str(RATE), '-f', 's16le', '-'])
    return np.frombuffer(data, '<i2')


def rms(audio):
    frames = audio[:len(audio) // STEP * STEP].reshape(-1, STEP).astype(float)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def islands(audio, threshold=90, gap=.22):
    hits = np.flatnonzero(rms(audio) >= threshold)
    for group in np.split(hits, np.where(np.diff(hits) > round(gap * 200))[0] + 1):
        if len(group) >= 3:
            yield float(group[0]/200), float((group[-1]+1)/200)


if __name__ == '__main__':
    model = None
    for name in sys.argv[1:]:
        path = RAW / (name + '.json')
        x = samples(name)
        if not path.exists():
            if model is None:
                from faster_whisper import WhisperModel
                model = WhisperModel('small', local_files_only=True, device='cpu',
                                     compute_type='int8', cpu_threads=3)
            segments, _ = model.transcribe(str(path.with_suffix('.mp3')), language='en',
                                            word_timestamps=True, condition_on_previous_text=False,
                                            beam_size=4, temperature=0.0)
            words = [[w.start, w.end, w.word] for s in segments for w in s.words]
            path.write_text(json.dumps(words), encoding='utf-8')
        words = json.loads(path.read_text('utf-8'))
        print(name, round(len(x)/RATE, 3))
        spans = list(islands(x))
        prev = 0
        for idx, (a, b) in enumerate(spans):
            end = (b+spans[idx+1][0])/2 if idx+1 < len(spans) else len(x)/RATE + 1
            text = ''.join(t for l, r, t in words if prev <= (l+r)/2 < end)
            print(f'{idx:02} {a:6.3f}-{b:6.3f} {text}')
            prev = end
