"""Check the film against its source script, recordings, take logs and delivery files."""
import json
import sys
from pathlib import Path

import av
from PIL import Image

import lettering
from render import FPS, HERE, ROOT, TITLE

OUT = ROOT / "output"


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def check_text(events, cards):
    original = load("panels.json")
    assert len(events) == len(original) == 413
    assert len({e["panel"] for e in events}) == 166
    recordings = (load("voices/hearth/raw/edits.json") + load("voices/forum/raw/alignment.json")
                  + load("voices/echo/edit.json")["events"])
    voices = {}
    for row in recordings:
        i = row["id"] if "id" in row else int(Path(row["file"]).stem)
        assert i not in voices
        voices[i] = row["speaker"], row["text"]
    assert voices == {e["id"]: (e["speaker"], e["text"]) for e in original if e["voice"]}
    assert voices[72][0] == voices[73][0] == "whitehat"
    assert voices[117][0] == "pony"
    for i, e in enumerate(events):
        assert e["id"] == i and original[i].items() <= e.items()
    assert all(x["end"] <= y["start"] for x, y in zip(cards, cards[1:]))
    assert all(c["end"] > c["start"] for c in cards)
    # Whitespace includes caption wrapping. Keep case, punctuation and repeats.
    words = " ".join(e["text"] for e in original).split()
    assert words == " ".join(c["text"] for c in cards).split()
    for e in events:
        if e["kind"] == "silent":
            assert not any(c["start"] < e["end"] and c["end"] > e["start"] for c in cards)
    print(len(voices), "verified script/take entries;", len(cards), "cues;", len(words), "tokens")


def check_takes(shots):
    jobs = {}
    for unit in ("dawn", "middle", "dusk", "pickups"):
        ledger = load(f"motion/{unit}.json")
        for job in ledger["jobs"]:
            assert job["name"] not in jobs and job["status"] == "completed"
            assert (ROOT / job["source"]).is_file(), job["source"]
            jobs[job["name"]] = job
    total = sum(round(j["quote_usd"]*100) for j in jobs.values())
    assert total <= 1000
    used = set()
    for shot in shots:
        if "/motion/" not in shot["source"]:
            continue
        name = Path(shot["source"]).stem
        start, stop = jobs[name]["trim_seconds"]
        assert start <= shot["offset"] < shot["stop"] <= stop, shot
        used.add(name)
    print(f"{len(used)} new takes used; {len(jobs)} jobs, ${total/100:.2f} quoted")
    assert all((ROOT / s["source"]).is_file() for s in shots)
    assert all(a["end"] == b["start"] for a, b in zip(shots, shots[1:]))
    assert shots[0]["start"] == 0
    print(len(shots), "shots, runtime", shots[-1]["end"])


def preview(movie, events):
    # Pull from the encoded movie, including the letterforms, not the still library.
    choices = (0, 11, 22, 24, 83, 129, 195, 205, 355, 380, 411, 412)
    sheet = Image.new("RGB", (4 * 270, 3 * 480))
    for k, i in enumerate(choices):
        e = events[i]
        t = (e["start"] + e["end"]) / 2 if i != 412 else e["start"] + 1
        movie.seek(int(t * av.time_base))
        image = next(f for f in movie.decode(video=0) if f.time >= t)
        sheet.paste(image.to_image().resize((270, 480), Image.Resampling.LANCZOS),
                    (k % 4 * 270, k // 4 * 480))
    sheet.save(OUT / f"{TITLE}.jpg", quality=95, subsampling=0)


def check_outputs(events, cards):
    lines = (OUT / "captions" / f"{TITLE}.en.srt").read_text(encoding="utf8").strip().split("\n\n")
    for number, (chunk, c) in enumerate(zip(lines, cards, strict=True), 1):
        ix, times, text = chunk.split("\n", 2)
        assert ix == str(number) and text == c["text"]
        assert times == f"{lettering._stamp(c['start'])} --> {lettering._stamp(c['end'])}"
    duration = events[-1]["end"]
    for suffix, size in (("", (1080, 1920)), ("-mobile", (720, 1280))):
        path = OUT / f"{TITLE}{suffix}.mp4"
        with av.open(str(path)) as movie:
            v, a = movie.streams.video[0], movie.streams.audio[0]
            assert (v.width, v.height) == size and v.average_rate == FPS
            assert v.frames == round(duration * FPS)
            assert (v.codec_context.name, a.codec_context.name) == ("h264", "aac")
            assert a.rate == 48000 and a.channels == 2
            assert abs(duration - float(a.duration * a.time_base)) < 1/FPS
            print(path.name, v.frames, "frames", round(path.stat().st_size / 1e6, 1), "MB")
            if not suffix:
                preview(movie, events)


if __name__ == "__main__":
    events, shots = load("timed.json"), load("shots.json")
    cards = lettering.cards(events)
    check_text(events, cards)
    check_takes(shots)
    assert events[-1]["end"] == shots[-1]["end"]
    if "--preflight" not in sys.argv:
        check_outputs(events, cards)
