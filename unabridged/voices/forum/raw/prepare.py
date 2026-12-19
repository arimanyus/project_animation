from pathlib import Path
import json
import shutil

raw = Path(__file__).resolve().parent
panels = json.loads((raw.parents[2] / "panels.json").read_text(encoding="utf8"))
roles = ["whitehat", "pony", "spike", "beard"]
pilot = {218, 377, 379}
# The original multi-line recordings retain the two superseded readings.
# Keep their slots so the subsequent silence boundaries do not shift.
replaced = {72: "beard", 117: "whitehat"}
recorded = {"pilot": sorted(pilot)}
for role in roles:
    recorded[role] = [r["id"] for r in panels if r["voice"] and r["id"] not in pilot
                      and replaced.get(r["id"], r["speaker"]) == role]
for i in replaced:
    recorded[f"{panels[i]['speaker']}-{i:03}"] = [i]
delivery = {
    68: "matter of fact", 73: "dryly", 81: "warmly", 117: "amused",
    150: "optimistic", 168: "firmly", 216: "wistful", 220: "reluctantly",
    274: "dryly", 276: "deadpan", 380: "intrigued", 381: "quietly excited",
    383: "slowly", 384: "satisfied", 386: "patiently", 389: "warmly",
    83: "casual", 114: "thoughtful", 272: "bemused", 284: "frustrated",
    286: "wryly", 290: "earnest", 292: "gently", 296: "deadpan",
    304: "encouraging", 365: "softly", 367: "weary", 373: "thoughtful",
    376: "hopeful", 91: "earnest", 93: "quietly", 203: "concerned",
    206: "conspiratorial", 212: "fascinated", 266: "distracted",
    270: "casual", 288: "sheepish", 295: "curious", 303: "hesitant",
    305: "delighted", 69: "confident", 72: "sternly", 148: "patiently",
}

if __name__ == "__main__":
    shutil.copyfile(raw.parents[3] / "pilot/media/cast/hat2.mp3", raw / "pilot.mp3")
    for role, ids in recorded.items():
        if role == "pilot":
            continue
        lines = []
        for i in ids:
            tag = delivery.get(i)
            lines.append((f"[{tag}] " if tag else "") + panels[i]["text"])
        prompt = "\n[pause]\n".join(lines)
        (raw / f"{role}.txt").write_bytes(prompt.encode())
        print(role, len(lines), len(prompt))
