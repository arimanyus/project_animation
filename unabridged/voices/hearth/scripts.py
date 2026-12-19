import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'raw'
PANELS = ROOT.parents[1] / 'panels.json'
ROWS = {r['id']: r for r in json.loads(PANELS.read_text('utf-8'))
        if r['voice'] is True and r['speaker'] in ('lead', 'blogger', 'teen')}

# Handles from pilot/dialogue.py. Only identical lines, same role and cast.
PILOT = {
    176: ('lead1', 0, 3.16, "I've never talked to someone about this stuff before."),
    177: ('friend1', .05, 1.21, "Me neither."),
    188: ('friend2', 1.91, 3.08, "We should meet up!"),
    192: ('friend1', 3.91, 5.80, "I love birch trees."),
    312: ('friend1', 6.38, 8.72, "Are any of these people even real?"),
    362: ('lead1', 17.02, 17.77, "Hello?"),
    400: ('lead1', 21.31, 22.65, "What's Ontario like?"),
    403: ('lead1', 23, 24.71, "Ooh, jealous!"),
}

TAGS = {
    70: 'curious', 90: 'nervous', 110: 'warmly', 120: 'playfully',
    135: 'softly', 137: 'curious', 161: 'hesitant', 165: 'amused',
    115: 'warmly', 123: 'playfully', 136: 'softly', 140: 'excited',
    175: 'confiding', 179: 'tired', 191: 'softly', 273: 'confused', 318: 'quietly',
    174: 'confiding', 178: 'surprised', 187: 'nervous', 190: 'softly',
    193: 'warmly', 204: 'reassuring', 214: 'concerned', 263: 'thoughtfully',
    269: 'amused', 283: 'weary', 289: 'dryly', 294: 'thoughtfully', 301: 'frustrated',
    314: 'whispers', 316: 'awed', 339: 'hesitant', 340: 'softly', 355: 'hurt',
    357: 'voice breaking', 369: 'warmly', 370: 'wistful', 374: 'thoughtfully',
    393: 'shyly', 395: 'warmly',
}

def take(i):
    if i in PILOT:
        return PILOT[i][0]
    role = ROWS[i]['speaker']
    if role == 'lead':
        return 'lead_a' if i < 283 else 'lead_b'
    return role

def line(i):
    return (f'[{TAGS[i]}] ' if i in TAGS else '') + ROWS[i]['text']

if __name__ == '__main__':
    RAW.mkdir(exist_ok=True)
    for i, (_, _, _, text) in PILOT.items():
        assert ROWS[i]['text'] == text, i
    for name in ['teen', 'blogger', 'lead_a', 'lead_b']:
        ids = [i for i in ROWS if take(i) == name]
        prompt = '\n[pause]\n'.join(map(line, ids))
        (RAW / f'{name}.txt').write_bytes(prompt.encode())
        print(name, len(prompt), ids)
        for i in ids:
            print(i, line(i))
