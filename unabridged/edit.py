"""A cut list keyed by the first panel event in each composition."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

OPEN = {
    0: "summer/ask", 2: "summer/desk", 5: "rooms/018",
    125: "rooms/007", 128: "rooms/002", 132: "media/friend",
    134: "rooms/010", 136: "rooms/014",
}
# Integers refer to the numbered portrait archive. The cut is on the
# performance, not the end of a generated clip; we hold its last drawing.
CUTS = {
    # The modem and the sky over Virginia.
    0: "motion/ask", 2: "motion/dial", 5: "motion/glass",
    10: "motion/bubble", 12: "motion/chamber", 20: "motion/pacific",
    23: "motion/bugs", 29: 53, 32: 54, 37: 57, 39: 55,
    41: 6, 47: 4, 52: 7, 61: "details/032", 65: "details/014",
    # Initiation and the book club.
    68: 60, 72: 63, 75: "details/028", 77: 110, 81: "motion/arrive",
    84: 31, 90: 84, 96: 5, 102: 30, 109: 62,
    112: "motion/club", 117: 16, 120: 69, 121: "extras/018", 123: 15,
    125: "rooms/007", 128: "motion/recipe", 132: "media/friend",
    134: "motion/night", 136: "motion/window",
    # Routes through the same world, and the first time in the same place.
    137: 72, 141: 180, 146: 183, 148: 158, 151: 181,
    158: 21, 162: "film/forum", 165: 23, 169: 182,
    174: 89, 175: 135, 178: 91, 181: 180, 185: 181, 187: 134,
    189: "motion/meet", 192: "motion/clasp", 196: 183, 202: 169,
    # The islands give way to platforms.
    203: "motion/spring", 206: 86, 211: 160, 213: 162, 216: 11,
    219: "film/walls", 221: 26, 222: 27, 223: 120, 224: "motion/station",
    232: 42, 241: 121, 249: 123, 258: 122, 263: "film/balcony",
    264: 3, 268: 84, 271: 50, 274: "film/hat",
    # The word faucet and the receipt.
    277: "details/042", 278: 145, 282: 88, 284: 124,
    286: "motion/paper", 288: "details/037", 290: "motion/pony",
    294: 45, 297: "motion/receipt", 299: 47, 302: 46, 305: 126,
    # The pictures, then the dessert. Stay still through the refusal.
    308: 144, 312: 147, 315: "details/009", 318: 146, 321: "extras/014",
    324: 123, 327: 41, 330: 146, 334: 99, 337: "details/011",
    338: 32, 339: 142, 341: "motion/companion", 345: 35,
    347: "rooms/007", 351: "motion/offer",
    354: "motion/refusal", 356: 97, 358: "film/laptop",
    # Reopening the forum. White Hat finally gets his moment.
    360: 149, 363: 151, 365: "motion/porch", 370: 152, 373: "details/006", 376: 127,
    377: 3, 378: 37, 380: "motion/protocol", 385: "motion/knots",
    387: "film/links", 389: 168, 392: 170,
    # Ontario, then no more dialogue.
    393: "motion/ontario", 397: 171, 400: 117,
    404: "details/019", 405: 165, 407: 102, 409: "film/chair", 410: 175,
    411: "motion/road", 412: "motion/meteors",
}
HOLDS = {"motion/club": 1.25, "motion/clasp": 1.25, "motion/protocol": 4, "motion/knots": 1}


def source(name):
    if isinstance(name, int):
        return f"unabridged/plates/{name:03}.png"
    folder = name.split("/")[0]
    if folder in {"summer", "film"}:
        return f"pilot/picks/{name}.png"
    if folder == "media":
        return f"pilot/{name}.mp4"
    return "unabridged/" + name + (".mp4" if folder == "motion" else ".png")


def edit(proof):
    prefix = "proof-" if proof else ""
    events = json.loads((ROOT / f"{prefix}timed.json").read_text(encoding="utf8"))
    cuts = OPEN if proof else CUTS
    trims = {}
    if not proof:
        for unit in ("dawn", "middle", "dusk", "pickups"):
            ledger = json.loads((ROOT / "motion" / f"{unit}.json").read_text(encoding="utf-8-sig"))
            for job in ledger["jobs"]:
                trims[f"motion/{job['name']}"] = job["trim_seconds"]
    shots = []
    for e in events:
        if e["id"] in cuts:
            name = cuts[e["id"]]
            shot = dict(event=e["id"], start=e["start"], source=source(name))
            if name in HOLDS:
                shot["hold_first"] = HOLDS[name]
            if name in trims:
                shot["offset"], shot["stop"] = trims[name]
            if name == "motion/glass":
                shot["offset"] = .875  # Match the white CRT at the end of the dial shot.
            assert (ROOT.parent/shot["source"]).exists(), shot
            if shots:
                assert shots[-1]["start"] < e["start"], shot
                shots[-1]["end"] = e["start"]
            shots.append(shot)
            if e["id"] == 404:
                shot["end"] = e["start"] + 3
                shots.append(dict(event=404, start=shot["end"], source=source("details/021")))
    shots[-1]["end"] = events[-1]["end"]
    (ROOT / f"{prefix}shots.json").write_text(json.dumps(shots, indent=2), encoding="utf8")
    print(len(shots), "shots;", round(shots[-1]["end"], 2), "seconds")


if __name__ == "__main__":
    edit("--proof" in sys.argv)
