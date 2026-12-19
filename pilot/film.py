"""Render the 90-second locked-camera cut of Internet Friends."""

from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import ending
import paintings as paint
import portraits
from opening import ROOT, W, H
from sound import FPS
from summer import locked_opening

OUT = ROOT.parent / "output"
TITLE = "internet-friends"
MP4 = OUT / f"{TITLE}.mp4"
MIX = OUT / f"{TITLE}-full-mix.wav"
SRT = OUT / "captions" / f"{TITLE}.en.srt"
LENGTH = 90

# First exposed frame, drawing, frames held per pose, palette.
SHOTS = [
    (208, paint.bubbles, 3, "sun"),
    (315, paint.firefly, 3, "dusk"),
    (430, "friend", 3, "warm"),
    (530, paint.invitation, 3, "room"),
    (622, "birch", 3, "sun"),
    (752, paint.walls, 3, "cool"),
    (864, portraits.crowd, 2, "cool"),
    (990, portraits.alone, 2, "rain"),
    (1161, paint.balcony, 3, "rain"),
    (1248, paint.hello, 3, "room"),
    (1383, paint.forum, 3, "dusk"),
    (1494, paint.trust, 3, "room"),
    (1654, portraits.hat, 2, "warm"),
    (1746, paint.links, 3, "dusk"),
    (1871, paint.map_table, 2, "warm"),
    (1920, paint.chair, 3, "sun"),
    (1961, ending.road, 2, "sun"),
    (2026, ending.stars, 2, "night"),
]


@lru_cache(maxsize=1)
def paper():
    rng = np.random.default_rng(492484395)
    tooth = rng.standard_normal((728, 408), dtype="f") * 4.6
    bayer = np.float32([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
    tooth += (np.tile(bayer, (182, 102)) - 7.5)*1.3
    grain = cv2.resize(tooth, paint.SIZE, interpolation=cv2.INTER_NEAREST)
    return [np.rint(grain + rng.standard_normal(grain.shape, dtype="f")*3.9).astype("int16")
            for _ in range(7)]


@lru_cache(maxsize=None)
def palette(name):
    # Saturate midtones, cool the pooled shadows and leave the sunlight warm.
    shadows, highlights = {
        "sun":   ((-3, 2, 13), (23, 16,  3)),
        "warm":  ((-2, 2, 14), (21,  8, -3)),
        "dusk":  (( 0, 0, 26), (18,  9,  0)),
        "cool":  (( 1, 1, 17), ( 1,  2,  8)),
        "rain":  (( 2, 4, 26), ( 4,  4, 14)),
        "room":  ((-2, 1, 12), ( 6, 10,  8)),
        "night": (( 2, 0, 34), (15,  3, 12)),
    }[name]
    matrix = np.eye(3, dtype="f")*1.26 - np.float32([.30, .59, .11])*.26
    tones = np.linspace(0, 1, 256)[:, None]
    tint = (1-tones)**2*shadows + tones*highlights
    reds = np.clip(np.arange(256)/75, 0, 1)[:, None]*[16, -2, -1]
    return matrix, np.int16(tint), np.int16(reds)


def finish(a, name, pose):
    matrix, tint, reds = palette(name)
    luma = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    chroma = cv2.subtract(a[..., 0], a[..., 1])
    color = cv2.transform(a, matrix)
    # Same registration and paper tooth for every exposure, with a little paint boil.
    grain = paper()[pose % 7]
    bright = cv2.resize(luma, (136, 242), interpolation=cv2.INTER_AREA)
    bloom = cv2.GaussianBlur(cv2.subtract(bright, 179), (0, 0), 4)
    light = cv2.resize(bloom, paint.SIZE)
    channels = []
    for c, pigment in enumerate(cv2.split(color)):
        shade = cv2.add(cv2.LUT(luma, tint[:, c]), cv2.LUT(chroma, reds[:, c]))
        shade += grain
        lift = cv2.addWeighted(shade, 1, light, (.34, .25, .11)[c], 0, dtype=cv2.CV_16S)
        channels.append(cv2.add(pigment, lift, dtype=cv2.CV_8U))
    return cv2.resize(cv2.merge(channels)[3:-3], (W, H), interpolation=cv2.INTER_CUBIC)


def drawings():
    yield from locked_opening(last_pose=204)
    stops = [shot[0] for shot in SHOTS[1:]] + [LENGTH*FPS]
    for (start, scene, hold, look), stop in zip(SHOTS, stops):
        print(f"{start/FPS:5.2f}s", scene if isinstance(scene, str) else scene.__name__, flush=True)
        frames = range(start, stop, hold)
        times = [i/(len(frames)-1) for i in range(len(frames))]
        cels = paint.performances(scene, times) if isinstance(scene, str) else map(scene, times)
        for i, (frame, cel) in enumerate(zip(frames, cels, strict=True)):
            yield frame, finish(cel, look, i)


def picture(path):
    cv2.setNumThreads(5)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{W}x{H}", "-framerate", str(FPS), "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-pix_fmt", "yuv420p",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-threads", "8", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        start, data = 0, None
        for f, image in drawings():
            assert image.shape == (H, W, 3) and image.dtype == np.uint8
            assert f == 0 if data is None else start < f < FPS*LENGTH
            for _ in range(start, f):
                encoder.stdin.write(data)
            start, data = f, image.tobytes()
        for _ in range(start, FPS*LENGTH):
            encoder.stdin.write(data)
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, cmd)


def deliver(path):
    credit = ("Adapted from Internet Friends by Randall Munroe, https://xkcd.com/3338/ "
              "(CC BY-NC 2.5, https://creativecommons.org/licenses/by-nc/2.5/). "
              "Abridged with new paintings, animation, performances and score.")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-i", str(MIX),
                    "-i", str(SRT), "-map", "0:v", "-map", "1:a", "-map", "2:s",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "mov_text",
                    "-metadata:s:s:0", "language=eng", "-metadata:s:a:0", "language=eng",
                    "-disposition:s:0", "0", "-metadata", "title=Internet Friends — The Late Blink",
                    "-metadata", f"comment={credit}", "-movflags", "+faststart", str(MP4)], check=True)
    cap = cv2.VideoCapture(str(MP4))
    frames = []
    for at in (1.45, 15.9, 29.6, 43.35, 75.88, 88.05):
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(at*FPS))
        frames.append(cv2.resize(cap.read()[1], (216, 384), interpolation=cv2.INTER_AREA))
    cap.release()
    cv2.imwrite(str(MP4.with_suffix(".jpg")), np.hstack(frames), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(MP4)


if __name__ == "__main__":
    from dialogue import mix
    mix(MIX, SRT)
    with TemporaryDirectory() as folder:
        silent = Path(folder) / "picture.mp4"
        picture(silent)
        deliver(silent)
