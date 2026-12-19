"""Collect the original drawings in screen order and typeset a companion folio."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from art import font
from render import FPS, HERE, ROOT, TITLE

OUT = ROOT / "output"
CAST = HERE / "cast/lineup.png"
BOOK = OUT / f"{TITLE}-art.pdf"
ARCHIVE = OUT / f"{TITLE}-art.zip"

# Chapter, three paintings (by cut), and dialogue to print beneath them.
SPREADS = [
    ("The phone line", (0, 10, 12), (0,)),
    ("Fireflies", (20, 23, 29), (22, 23, 24)),
    ("After midnight", (125, 134, 136), (135, 136)),
    ("In the same place", (185, 189, 192), (192, 193)),
    ("Walled gardens", (221, 224, 263), (263,)),
    ("The offer", (315, 351, 354), (352, 355)),
    ("Thirty years", (365, 380, 385), (381,)),
    ("Outside the cities", (407, 411, 412), (402, 403)),
]


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def folio(events, paintings):
    pages = []
    ivory, amber = "#f3ecd5", "#efb06c"
    for number, (title, trio, lines) in enumerate(SPREADS, 2):
        page = Image.new("RGB", (2460, 2480), "#152523")
        pen = ImageDraw.Draw(page)
        pen.text((72, 35), title, font=font("georgia", 99), fill=ivory)
        pen.text((2350, 107), f"{number:02}    /    INTERNET FRIENDS", anchor="rm",
                 font=font("consola", 33), fill=amber)
        for i, key in enumerate(trio):
            x = 75 + 780*i
            with Image.open(paintings[key]) as im:
                im.thumbnail((750, 1340), Image.Resampling.LANCZOS)
                page.paste(im, (x, 198))
            m, s = divmod(int(events[key]["start"]), 60)
            pen.text((x, 1565), f"{m:02}:{s:02}", font=font("consola", 35), fill=amber)
        for i, key in enumerate(lines):
            text = events[key]["text"]
            if not text.startswith("“"):
                text = f"“{text}”"
            y = 1955 + (2*i + 1 - len(lines))*65
            pen.text((1230, y), text, anchor="mm", font=font("georgiai", 79), fill=ivory)
        pen.text((1230, 2350), "After Internet Friends by Randall Munroe    /    xkcd.com/3338    /    CC BY-NC 2.5",
                 font=font("segoeui", 33), anchor="mm", fill=amber)
        pages.append(page)
    with Image.open(CAST) as cover:
        cover.convert("RGB").save(BOOK, save_all=True, append_images=pages, quality=95,
                                  resolution=240, title="Internet Friends — Paintings",
                                  subject="After xkcd #3338 by Randall Munroe, CC BY-NC 2.5")


def publish():
    events = read("timed.json")
    stills = {j["name"]: j["source"] for unit in ("dawn", "middle", "dusk", "pickups")
              for j in read(f"motion/{unit}.json")["jobs"]}
    stills["friend"] = "pilot/picks/film/friend.png"
    index = io.StringIO(newline="")
    rows = csv.writer(index)
    rows.writerow(["shot", "first_frame", "end_exclusive", "first_event", "artwork", "take"])
    unique, paintings = {}, {}
    with zipfile.ZipFile(ARCHIVE, "w") as archive:
        for n, shot in enumerate(read("shots.json"), 1):
            path = Path(shot["source"])
            key = shot["event"]
            take = path.stem if path.suffix == ".mp4" else ""
            original = ROOT / (stills[take] if take else path)
            paintings.setdefault(key, original)
            digest = hashlib.sha256(original.read_bytes()).digest()
            if digest not in unique:
                unique[digest] = f"paintings/{n:03}-{events[key]['scene']}.png"
                archive.write(original, unique[digest])
            rows.writerow([n, round(shot["start"]*FPS), round(shot["end"]*FPS), key, unique[digest], take])
        folio(events, paintings)
        credits = (OUT / f"{TITLE}-credits.md").read_text(encoding="utf8")
        archive.writestr("Credits.md", credits.split("## Files")[0])
        archive.writestr("Shot index.csv", index.getvalue())
        archive.write(HERE / "panels.json", "panels.json")
        archive.write(CAST, "Character studies.png")
        archive.write(BOOK, BOOK.name)
    with zipfile.ZipFile(ARCHIVE) as archive:
        assert archive.testzip() is None
    print(len(unique), "unique originals;", len(SPREADS)+1, "folio pages")
    print(BOOK, ARCHIVE, sep="\n")


if __name__ == "__main__":
    publish()
