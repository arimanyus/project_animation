"""Index original MJ exports, make contact prints, and mount the cast sheet."""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FONTS = Path("C:/Windows/Fonts")


def font(name, size):
    return ImageFont.truetype(str(FONTS / f"{name}.ttf"), size)


def ingest(folder, archive):
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(".png"))
        if folder.name in ("extras", "details"):
            for previous in ("plates", "extras"):
                if folder.name == previous:
                    break
                existing = json.loads((ROOT / previous / "sources.json").read_text())
                names = sorted(set(names) - set(existing.values()))
        index = {}
        for name in names:
            data = z.read(name)
            with Image.open(io.BytesIO(data)) as im:
                if (im.width > im.height) != (folder.name == "cast"):
                    continue
            key = f"{len(index):03}"
            index[key] = name
            (folder / f"{key}.png").write_bytes(data)
        (folder / "sources.json").write_text(json.dumps(index, indent=2), encoding="utf8")
    wide = folder.name == "cast"
    w, h, cols, n = (282, 160, 4, 24) if wide else (132, 233, 8, 40)
    for start in range(0, len(index), n):
        keys = list(index)[start:start+n]
        sheet = Image.new("RGB", (w * cols, (h + 20) * ((len(keys)+cols-1)//cols)), "#152021")
        draw = ImageDraw.Draw(sheet)
        for j, key in enumerate(keys):
            x, y = (j % cols) * w, (j // cols) * (h+20)
            with Image.open(folder / f"{key}.png") as im:
                im.thumbnail((w-2, h))
                sheet.paste(im, (x, y))
            draw.text((x+3, y+h), key, font=font("consolab", 16), fill="#F7D98C")
            if j % 4 == 0:
                print(key, index[key][:40], index[key][-42:])
        sheet.save(folder / f"print{start}.jpg", quality=92)


def mount(picks):
    folder = ROOT / "cast"
    panel = Image.new("RGB", (2460, 2480), "#152523")
    draw = ImageDraw.Draw(panel)
    pale, gold = "#f3ecd5", "#efb06c"
    draw.text((72, 35), "Internet Friends", font=font("georgia", 99), fill=pale)
    draw.text((2350, 107), "01    /    CHARACTER STUDIES", anchor="rm",
              font=font("consola", 33), fill=gold)
    labels = ["Eleven to adulthood", "After midnight", "The recipe keeper",
              "The regulars", "Strangers & doubles", "Under the same sky"]
    notes = ["Russet cotton, scuffed shoes. One lock of hair refuses to settle.",
             "Same man. Listen for the silence after the last message.",
             "Cream knit, a brass clip, the red book of impossible feasts.",
             "White Hat, the ponytail, the spikes and the beard.",
             "A winter cap, a striped collar, a smile that never quite changes.",
             "Six different silhouettes. Leave room above them for August."]
    index = json.loads((folder/"sources.json").read_text())
    for j, number in enumerate(picks):
        x, y = 75 + (j % 2) * 1170, 198 + (j // 2) * 754
        im = Image.open(folder / f"{number}.png").convert("RGB")
        im.thumbnail((1125, 627), Image.Resampling.LANCZOS)
        panel.paste(im, (x, y))
        draw.text((x, y+638), f"{j+1:02}   {labels[j]}", font=font("georgia", 39), fill=pale)
        draw.text((x, y+694), notes[j], font=font("segoeui", 25), fill=gold)
        print(labels[j], re.search(r"([a-f0-9-]{36})_(\d).png", index[number]).groups())
    panel.save(folder / "lineup.png")
    panel.thumbnail((960, 960))
    panel.save(folder / "lineup.jpg", quality=94)


if __name__ == "__main__":
    if sys.argv[1] == "mount":
        mount(sys.argv[2:])
    else:
        archives = (Path.home() / "Downloads").glob("midjourney_session*.zip")
        ingest(ROOT / sys.argv[1], max(archives, key=lambda p: p.stat().st_mtime))
