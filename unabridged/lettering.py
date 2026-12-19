"""Static lettering for 1080 × 1920 RGB paintings. Times are seconds, end exclusive.

Optional event keys: style (see FACES) and region (left, top, right, bottom)
in final-frame pixels, e.g. the inside of a particular monitor or a blank page.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PAPER = "#fffaf0"
INK = "#101923"
# Face, em in final pixels, first and following line colours.
FACES = {
    "speech": ("seguisb", 58, PAPER, PAPER),
    "thought": ("seguisbi", 58, PAPER, PAPER),
    "sound": ("FRADMIT", 56, "#ffebba", "#ffebba"),
    "terminal": ("consolab", 52, "#acfbe0", "#e4fff3"),
    "files": ("consolab", 45, "#acfbe0", "#e4fff3"),
    "search": ("segoeuib", 50, "#b3e5ff", PAPER),
    "letter": ("constanz", 61, "#ffe8b8", PAPER),
    "zine": ("FRADMCN", 70, "#ffdf97", PAPER),
    "song": ("FRADMIT", 62, "#ffedb2", "#ffedb2"),
    "signon": ("timesbi", 90, "#adfaff", "#fff2bd"),
}
SUBTITLE = (72, 1530, 1008, 1712)
INSERT = (88, 194, 992, 416)

# Split only the long spoken turns. Offsets from the event start include
# the recording handles; spotted against the take transcripts in voices/.
SPOKEN_BREAKS = {
    68: (1.77,), 83: (2.26, 4.50), 120: (4.61, 7.29), 123: (5.26,),
    137: (2.78,), 148: (3.51, 6.65), 174: (1.92,), 175: (1.68,),
    203: (3.11,), 219: (1.75,), 270: (1.74,), 285: (1.96,), 286: (2.26,),
    294: (2.57,), 299: (3.28,), 300: (2.16,), 302: (1.36,), 305: (2.86,),
    313: (1.90,), 371: (3.16,), 372: (1.87,), 375: (3.05,), 380: (1.51,),
    386: (2.30,),
}


def _style(event):
    if event.get("style"):
        return event["style"]
    text, kind = event["text"], event["kind"]
    if re.search("[♪♫♬♩]", text):
        return "song"
    if kind in ("speech", "thought"):
        return kind
    if kind == "sfx":
        return "sound"
    if text.strip().lower() in ("america online", "welcome!"):
        return "signon"
    if re.search(r"\b(?:[a-f0-9]{2} ){4}", text, re.I):
        return "terminal"
    if kind == "crowd":
        if event.get("scene") in ("e_song", "e_globe") or re.search(
            r"\b(notes|musical|music|singing|song|lyrics)\b", event.get("beat", ""), re.I
        ):
            return "song"
        return "zine"
    if text.startswith("[C:]") or ".mp3" in text.lower():
        return "files"
    context = " ".join((text, event.get("beat", ""), event.get("scene", "")))
    if re.search(r"search|autocomplete|google|screen time report", context, re.I):
        return "search"
    if re.search(r"letter\b|e-?mail|postcard|recipe|journal|soon\b|correspondence", context, re.I):
        return "letter"
    if re.search(r"placard|notice|poster|flyer|zine|banner|map\b|meteor|jokes|warez|tabletop|links\b", context, re.I):
        return "zine"
    return "terminal"


@lru_cache(maxsize=48)
def _font(face, size):
    return ImageFont.truetype(f"C:/Windows/Fonts/{face}.ttf", size * 2)


_WEAK = set("a an the my your his her our their this these to of for in by at on with "
            "from into and or but if that i you we he she they i'm it's".split())


def _break_cost(word):
    word = word.rstrip("”’\"')")
    if word.endswith((".", "!", "?", "…")):
        return 0
    if word.endswith((",", ";", ":", "—")):
        return 1
    return 7 if word.lower() in _WEAK else 3


def _wrap(text, font, width, insert):
    """Choose line and cue breaks together, balancing length against phrasing."""
    words = text.split()
    hard = set()
    if insert:
        count = 0
        for line in text.splitlines():
            count += len(line.split())
            hard.add(count)
    # Allow a modest reduction to keep a whole phrase or name together.
    limit = (width - 18) * 2
    widths = [font.getlength(w) for w in words]
    space = font.getlength(" ")
    n = len(words)

    @lru_cache(None)
    def lines(i):
        options = []
        length = 0
        for j in range(i, n):
            length += widths[j] + (space if j > i else 0)
            if length > limit * 1.09 and j > i:
                break
            options.append((j + 1, length / limit))
            if j + 1 in hard:
                break
        return options

    # Cheapest continuation from each word. Short final fragments cost more
    # than a slightly earlier cut at a comma or the end of a sentence.
    cost = [0.0] * (n + 1)
    cuts = {}
    breaks = [_break_cost(w) for w in words]
    for j in range(1, n):
        if breaks[j - 1] == 3 and words[j - 1].istitle() and words[j].istitle():
            breaks[j - 1] = 8
    for i in reversed(range(n)):
        cost[i] = float("inf")
        for mid, first in lines(i):
            for end, second in [(mid, 0)] + lines(mid):
                score = 5 + (1.55 - first - second) ** 2 * 2 + cost[end]
                score += 100 * max(0, first - 1, second - 1) ** 2
                if end < n:
                    score += 1.5 * breaks[end - 1]
                if second:
                    score += 4 * (first - second) ** 2 + .45 * breaks[mid - 1]
                    if min(first, second) < .23:
                        score += 2
                if score < cost[i]:
                    cost[i] = score
                    cuts[i] = mid, end
    i = 0
    while i < n:
        mid, end = cuts[i]
        cue = " ".join(words[i:mid])
        if end > mid:
            cue += "\n" + " ".join(words[mid:end])
        yield cue
        i = end


def _cues(event, region, style):
    face, size, *_ = FACES[style]
    text = event["text"].strip()
    if re.search("[♪♫♬♩]", text):
        face = "seguisym"
    if style == "signon" and text.lower() == "america online":
        text = text.replace(" ", "\n")
    insert = event["kind"] in ("prop", "crowd")
    width = region[2] - region[0]
    # Keep a directory or code block as one static image for the entire
    # reading hold; page only the companion subtitles in two-line pairs.
    block = "\n" in text and (event["kind"] == "prop" or style == "terminal")
    if event["kind"] == "crowd" and "\n" in text:
        # Keep a complete chant/code beside the other messages in the
        # same panel. Paging only one layer would repeat its neighbours.
        parts = [text]
    elif style == "files":
        lines = text.splitlines()
        parts = ["\n".join(lines[i:i + 2]) for i in range(0, len(lines), 2)]
    else:
        parts = list(_wrap(text, _font(face, size), width, insert))
    if block:
        text = "\n".join(parts)
    weights = [sum(1 + min(len(w), 10) * .055 + (.45 if _break_cost(w) <= 1 else 0)
                   for w in part.split()) for part in parts]
    start, end = float(event["start"]), float(event["end"])
    elapsed, total = 0, sum(weights)
    breaks = SPOKEN_BREAKS.get(event.get("id"), ())
    if breaks and len(breaks) + 1 != len(parts):
        raise ValueError(f"Check the speech breaks for {event['id']}")
    left = start
    for i, (part, weight) in enumerate(zip(parts, weights)):
        elapsed += weight
        right = end if i == len(parts) - 1 else start + (end - start) * elapsed / total
        if i < len(breaks):
            right = start + breaks[i]
        right = round(right * 24) / 24
        assert right > left, part
        yield dict(event, text=part, start=left, end=right, region=region,
                   style=style, face=face, size=size, art_text=text if block else part)
        left = right


def cards(events):
    """Return disjoint cues. A simultaneous interval carries its individual layers."""
    cues = []
    occupied = {}
    for event in sorted(events, key=lambda e: e["start"]):
        if event["kind"] == "silent" or not event["text"].strip():
            continue
        if event["end"] <= event["start"]:
            raise ValueError(f"Missing reading time for {event['text']!r}")
        style = _style(event)
        region = event.get("region")
        if not region:
            region = INSERT if event["kind"] in ("prop", "crowd") else SUBTITLE
            if style == "files":
                region = (88, 194, 992, 700)
            elif event["text"].lower() in ("soon...", "20"):
                region = (88, 150, 340, 268)
            # Keep each voice in its original lane until it finishes.
            while any(t > event["start"] and y < region[3] and b > region[1]
                      for (_, y, _, b), t in occupied.items()):
                if region == SUBTITLE:
                    region = INSERT
                else:
                    x, y, r, b = region
                    region = x, y + 232, r, b + 232
                    if region[3] > SUBTITLE[1]:
                        raise ValueError("Split the crowd into smaller reading holds")
        region = tuple(region)
        x, y, r, b = region
        if not (0 <= x < r <= 1080 and 0 <= y < b <= 1920):
            raise ValueError(f"Lettering region outside frame: {region}")
        occupied[region] = event["end"]
        cues.extend(_cues(event, region, style))

    starts = {}
    boundaries = set()
    for cue in cues:
        starts.setdefault(cue["start"], []).append(cue)
        boundaries.update((cue["start"], cue["end"]))
    times = sorted(boundaries)
    result, active = [], []
    for a, b in zip(times, times[1:]):
        active = [c for c in active if c["end"] > a] + starts.get(a, [])
        if len(active) == 1:
            result.append(dict(active[0], start=a, end=b))
        elif active:
            layers = sorted(active, key=lambda c: c["region"][1])
            result.append(dict(layers[0], start=a, end=b, layers=layers,
                               text="\n".join(c["text"] for c in layers),
                               speaker=" / ".join(c["speaker"] for c in layers)))
    return result


@lru_cache(maxsize=16)
def _patch(text, style, face, size, region):
    """Rasterize only the letterforms and their ink edges, at double resolution."""
    x, y, right, bottom = region
    lines = text.splitlines()
    _, _, first, rest = FACES[style]
    font = _font(face, size)
    edge = round(size * .16)
    leading = round(size * 2.36)
    boxes = [font.getbbox(s, anchor="ls", stroke_width=edge) for s in lines]
    top = boxes[0][1]
    # Indent the original folder path down to Pretty, then align its children.
    tree = style == "files" and text.startswith("[C:]")
    offsets = [min(i, 4) * size if tree else 0 for i in range(len(lines))]
    w = max(r - l + dx for (l, _, r, _), dx in zip(boxes, offsets)) + 8
    h = (len(lines) - 1) * leading + boxes[-1][3] - top + 8
    art = Image.new("RGBA", (w, h))
    pen = ImageDraw.Draw(art)
    for i, (line, (l, _, r, _)) in enumerate(zip(lines, boxes)):
        origin = 4 + offsets[i] - l if style == "files" else (w - r - l) // 2
        color = "#ffdc89" if tree and line == "Space" else (rest if i else first)
        pen.text((origin, 4 - top + i * leading), line, anchor="ls",
                 font=font, fill=color, stroke_width=edge, stroke_fill=INK)
    if text == "RIAA":  # The protest sign has a diagonal strike in the comic.
        slash = (edge, h - edge, w - edge, edge)
        pen.line(slash, fill=INK, width=edge * 2)
        pen.line(slash, fill="#ffae8a", width=edge)
    scale = min(.5, (right - x) / w, (bottom - y) / h)
    w, h = round(w * scale), round(h * scale)
    art = art.resize((w, h), Image.Resampling.LANCZOS)
    left = (x + right - w) // 2
    # A fixed last baseline prevents jumps between one and two lines.
    if region == SUBTITLE:
        top = bottom - 26 - h + round((boxes[-1][3] + 4) * scale)
    else:
        top = (y + bottom - h) // 2
    return left, top, art


def draw(frame, card):
    """Copy just once per captioned frame. A clear frame passes through untouched."""
    if card is None:
        return frame
    out = frame.copy()
    for cue in card.get("layers", [card]):
        x, y, patch = _patch(cue["art_text"], cue["style"], cue["face"],
                             cue["size"], tuple(cue["region"]))
        area = out[y:y + patch.height, x:x + patch.width]
        rgb = Image.fromarray(area)
        rgb.paste(patch, mask=patch)
        area[:] = np.asarray(rgb)
    return out


def _stamp(seconds):
    minutes, ms = divmod(round(seconds * 1000), 60000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{ms // 1000:02},{ms % 1000:03}"


def write_srt(cards, path):
    """Write all text, including signs, sounds and concurrent voices, as UTF-8."""
    with Path(path).open("w", encoding="utf-8", newline="\n") as out:
        for i, c in enumerate(cards, 1):
            out.write(f"{i}\n{_stamp(c['start'])} --> {_stamp(c['end'])}\n{c['text']}\n\n")
