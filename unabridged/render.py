"""Render the unabridged edit, or the silent opening/recipe reel with --proof."""

import argparse
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from av.video.reformatter import VideoReformatter
from PIL import Image

import lettering


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TITLE = "internet-friends-unabridged"
W, H, FPS = 1080, 1920, 24


def fit(rgb):
    """Keep all four edges. Only non-portrait-ratio art needs padding."""
    h, w = rgb.shape[:2]
    ratio = min(W / w, H / h)
    if ratio != 1:
        method = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LANCZOS4
        w, h = round(w * ratio), round(h * ratio)
        rgb = cv2.resize(rgb, (w, h), interpolation=method)
    if (w, h) == (W, H):
        return rgb
    x, y = (W - w) // 2, (H - h) // 2
    return cv2.copyMakeBorder(rgb, y, H - h - y, x, W - w - x, cv2.BORDER_CONSTANT)


def drawings(shot, length):
    """Yield (unlettered painting, hold in output frames), sampling by source PTS."""
    path = ROOT / shot["source"]
    if path.suffix.lower() != ".mp4":
        with Image.open(path) as image:
            yield fit(np.asarray(image.convert("RGB"))), length
        return

    offset = shot.get("offset", 0)
    stop = shot.get("stop", float("inf"))
    delay = round(shot.get("hold_first", 0) * FPS)
    if delay < 0 or delay >= length:
        raise ValueError(f"Invalid first hold: {shot}")
    if not 0 <= offset < stop:
        raise ValueError(f"Invalid source interval: {shot}")
    with av.open(str(path)) as movie:
        rate = movie.streams.video[0].average_rate
        step = 3 if rate in (8, 16) else 2
        convert = VideoReformatter()
        frames = movie.decode(video=0)
        current = next(frames, None)
        if current is None:
            raise ValueError(f"No drawings in {path}")
        origin = current.time
        upcoming = next(frames, None)
        for i in range(delay, length, step):
            t = offset + (i - delay) / FPS
            while upcoming is not None and upcoming.time - origin < stop - 1e-9:
                if upcoming.time - origin > t + 1e-9:
                    break
                current = upcoming
                upcoming = next(frames, None)
            rgb = fit(convert.reformat(current, format="rgb24").to_ndarray())
            if i == delay and delay:
                yield rgb, delay
            # Hold the last drawing on cadence, never the extra endpoint frame.
            if upcoming is None or t + step / FPS >= stop - 1e-9:
                yield rgb, length - i
                return
            yield rgb, min(step, length - i)


def outside_ink(card):
    # A static ink pixel cannot preserve both a white and a black background.
    black = lettering.draw(np.zeros((H, W, 3), np.uint8), card)
    white = lettering.draw(np.full((H, W, 3), 255, np.uint8), card)
    outside = cv2.inRange(cv2.subtract(white, black), (255,) * 3, (255,) * 3)
    # Never exempt stray marks away from the card's assigned lettering lanes.
    lanes = card.get("layers", [card])
    if all("region" in cue for cue in lanes):
        guard = np.ones((H, W), np.uint8)
        for cue in lanes:
            x, y, r, b = cue["region"]
            guard[max(0, y - 32):b, x:r] = 0  # allow for the fixed subtitle baseline
        outside |= guard
    return outside


def pictures(shots, cards, total):
    # Cue cuts are independent of drawing holds, including during the final freeze.
    timeline = [None] * total
    for card in cards:
        a, b = round(card["start"] * FPS), round(card["end"] * FPS)
        if not 0 <= a <= b <= total:
            raise ValueError(f"Caption outside edit: {card}")
        timeline[a:b] = [card] * (b - a)

    pos = 0
    previous = mask = None
    for shot in shots:
        end = round(shot["end"] * FPS)
        if round(shot["start"] * FPS) != pos or not pos < end <= total:
            raise ValueError(f"Expected a consecutive shot at frame {pos}: {shot}")
        for original, count in drawings(shot, end - pos):
            original.flags.writeable = False
            limit = pos + count
            while pos < limit:
                card = timeline[pos]
                if card is not previous:
                    mask = outside_ink(card) if card else None
                    previous = card
                rgb = lettering.draw(original, card)
                if rgb is not original and cv2.norm(original, rgb, cv2.NORM_INF, mask):
                    raise ValueError(f"Image changed outside lettering at frame {pos}")
                first = pos
                while pos < limit and timeline[pos] is card:
                    pos += 1
                yield rgb, first, pos


def encode(paths, shots, cards, total):
    # Keep compressed video only. Reuse one YUV buffer for an entire hold.
    with ExitStack() as stack:
        outputs = []
        for path, width, height, crf in paths:
            movie = stack.enter_context(av.open(str(path), "w", options={"movflags": "+faststart"}))
            video = movie.add_stream("libx264", rate=FPS)
            video.width, video.height, video.pix_fmt = width, height, "yuv420p"
            video.options = {"preset": "veryfast", "crf": str(crf)}
            codec = video.codec_context
            codec.colorspace = codec.color_primaries = codec.color_trc = 1  # BT.709
            codec.color_range = 1  # limited
            outputs.append((movie, video, VideoReformatter()))

        checked = 0
        for rgb, first, end in pictures(shots, cards, total):
            source = av.VideoFrame.from_numpy_buffer(rgb)
            for movie, video, convert in outputs:
                frame = convert.reformat(source, width=video.width, height=video.height,
                                         format="yuv420p", dst_colorspace="ITU709",
                                         dst_color_range="MPEG", interpolation="LANCZOS")
                for index in range(first, end):
                    frame.pts = index
                    movie.mux(video.encode(frame))
            checked += 1
            if first // (30 * FPS) != end // (30 * FPS):
                print(f"{end}/{total} frames", flush=True)
        for movie, video, _ in outputs:
            movie.mux(video.encode())
    print(f"Checked {checked} distinct drawing/caption runs ({total} frames).")


def render(proof=False):
    prefix = "proof-" if proof else ""
    events, shots = (json.loads((HERE / f"{prefix}{name}.json").read_text(encoding="utf-8-sig"))
                     for name in ("timed", "shots"))
    cards = lettering.cards(events)
    total = round(shots[-1]["end"] * FPS)
    out = HERE if proof else ROOT / "output"
    out.mkdir(exist_ok=True)
    mix = HERE / "mix.wav"
    if not proof:
        with av.open(str(mix)) as audio:
            stream = audio.streams.audio[0]
            if abs(stream.duration * stream.time_base * FPS - total) > 1:
                raise ValueError(f"mix.wav must match the {total / FPS:.3f}s edit within one frame")

    with TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        paths = [(work / ("proof.mp4" if proof else TITLE + ".mp4"), W, H, 17)]
        if not proof:
            paths.append((work / (TITLE + "-mobile.mp4"), 720, 1280, 22))
        encode(paths, shots, cards, total)
        for path, *_ in paths:
            if not proof:
                muxed = work / "muxed.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-i", str(mix),
                                "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                                "-b:a", "192k", "-af",
                                "aresample=192000,alimiter=limit=0.815:attack=5:release=85:"
                                "level=false:latency=true,aresample=48000,apad", "-t", str(total / FPS),
                                "-metadata", "title=Internet Friends",
                                "-metadata", "comment=Adapted from Randall Munroe, https://xkcd.com/3338/ (CC BY-NC 2.5)",
                                "-movflags", "+faststart", str(muxed)], check=True)
                muxed.replace(path)
            with av.open(str(path)) as result:
                if result.streams.video[0].frames != total:
                    raise ValueError(f"Unexpected frame count in {path.name}")
        for path, *_ in paths:
            print(path.replace(out / path.name))
    if not proof:
        (out / "captions").mkdir(exist_ok=True)
        lettering.write_srt(cards, out / "captions" / (TITLE + ".en.srt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", action="store_true")
    render(parser.parse_args().proof)
