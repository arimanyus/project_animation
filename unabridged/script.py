"""Assemble panel order, including second-pass readings of the speech leaders."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
events = []
for section in ("early", "middle", "late"):
    events.extend(json.loads((ROOT / f"{section}.json").read_text(encoding="utf-8-sig")))

for i, e in enumerate(events):
    e["id"] = i
    text = e["text"]
    if text.startswith("Wrong! You can do"):
        e.update(speaker="beard", beat="The man with the beard holds the paper up to White Hat.")
    if text == "Does it matter?":
        e.update(speaker="bot", beat="The smiling figure at left answers. The leader goes to her head.")
    if text == "I guess not? The trees are pretty.":
        e.update(speaker="lead", beat="The central figure concedes. His friend at right is silent.")
    if text == "He has an away message.":
        e["speaker"] = "friend"
    if e["scene"] == "e_forum" and text.startswith("I tried so hard"):
        e["speaker"] = "spike"
    if text == "Toronto.":
        e["speaker"] = "friend"
    if text == "St. Louis.":
        e["speaker"] = "california"
    e["voice"] = (e["kind"] in ("speech", "thought") and any(c.isalnum() for c in text))
    if text in ("Welcome to ZomboCom", "O RLY?", "It's a trap!", "Do a barrel roll!",
                "Read the room", "This is fine", "Please clap", "Birds aren't real",
                "Shrimp Jesus returns!", "Want to see more trees?", "Look at this painting.",
                "I appreciate the pushback.", "Look at these spectacular birch trees."):
        e.update(voice=True, speaker=e["speaker"] or ("friend" if i % 2 else "extra"))

assert events[0]["text"] == "Mom, can I go online?"
assert [e["text"] for e in events if e["voice"]][-1] == "Ooh, jealous!"
(ROOT / "panels.json").write_text(json.dumps(events, indent=2, ensure_ascii=False), encoding="utf8")
print(len(events), "events,", len({e["panel"] for e in events}), "panels")
for speaker in sorted({e["speaker"] for e in events if e["voice"]}):
    lines = [e["text"] for e in events if e["speaker"] == speaker and e["voice"]]
    print(speaker, len(lines), len(" ".join(lines)))
