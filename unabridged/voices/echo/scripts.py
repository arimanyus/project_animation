"""Prepare the eight single-take scripts. No generation or network calls."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
CAST = {
    "mom": ("Sydney", None, 0),
    "welcome": ("Curtis", None, 0),
    "kid": ("Valf", "loY1uopAz31XyhAEhNSa", 248.5),
    "california": ("Krysti", "uTwFpJfcJ2BPrjaTIqlc", 77),
    "extra": ("Will", "bIHbv24MWmeRgasZH58o", 359),
    "friend": ("Adam", "gBDv2oGht23KfZZMSUEi", 188.5),
    "stranger": ("Dillan", "9DBpq4d3I5VhJDVjADwk", 34.5),
    "bot": ("Sloane", "lrfe24jkwfbITko9bwYN", 222.5),
    "companion": ("Sloane", "lrfe24jkwfbITko9bwYN", 271),
    "ontario": ("Jason", "ddInHvnsYt4CIfy3fYLV", 14.5),
}
ROWS = {r["id"]: r for r in json.loads((HERE.parents[1]/"panels.json").read_text(encoding="utf8"))
        if r["voice"] and r["speaker"] in CAST}
PILOT = {
    "kid2": [0], "mom1": [1], "welcome1": [5], "boy2": [11,19,23],
    "ca1": [20], "ca2": [24], "bot1": [279,281,338,345], "on1": [401,402],
}
NEW = {s: [i for i,r in ROWS.items() if r["speaker"] == s and
           not any(i in ids for ids in PILOT.values())] for s in CAST}
DELIVERY = {
    13:"friendly", 15:"curious", 21:"amazed", 26:"innocently", 29:"warmly",
    31:"disappointed", 34:"excited", 41:"shyly", 46:"nervous", 51:"disgusted",
    62:"flatly", 64:"annoyed", 67:"delighted",
    14:"friendly", 22:"warmly", 27:"amused", 399:"casual",
    16:"casual", 32:"excited", 42:"curious", 44:"surprised", 45:"casual",
    98:"sarcastic", 112:"casual", 166:"disgusted", 236:"dryly", 397:"warmly",
    53:"playfully", 95:"casual", 105:"dramatically", 118:"curious", 121:"amused",
    153:"excited", 233:"dryly", 257:"softly", 398:"warmly",
    30:"excited", 50:"mischievously", 394:"warmly",
    308:"brightly", 313:"friendly", 315:"enthusiastic", 319:"curious", 321:"warmly",
    330:"reassuring", 337:"brightly", 341:"sympathetically", 342:"reassuring",
    346:"warmly", 348:"encouraging", 351:"softly",
}


def spoken(i):
    line = ROWS[i]["text"].replace("A/S/L", "A S L").replace("Age/sex/location", "Age, sex, location")
    line = line.replace("O RLY?", "Oh, really?")
    if i in (53,233,236,247,257):
        line += "."
    return (f"[{DELIVERY[i]}] " if i in DELIVERY else "") + line


if __name__ == "__main__":
    for s, ids in NEW.items():
        if ids:
            prompt = "\n[pause] ".join(map(spoken, ids))
            print(s, ids, len(prompt)/2, CAST[s][2])
            (HERE/"raw"/f"{s}.prompt.txt").write_bytes(prompt.encode())
    print(len(ROWS), "events;", sum(c[2] for c in CAST.values()), "estimated credits")
