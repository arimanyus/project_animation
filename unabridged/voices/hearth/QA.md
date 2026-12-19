94 WAVs verified against the frozen panel IDs: 50 lead, 21 blogger, 23 teen.
86 new events and 8 matching pilot lines, 220.305 seconds including handles.
All are 48 kHz mono PCM16. Peak absolute sample: 29324. No extra voiced IDs.

`scripts.py` reproduces the four prompts. The originals, local Whisper small
word timestamps and source edit list are under `raw/`. `cut.py` uses the reviewed
pause boundaries, then 5 ms RMS windows with a 90/32768 threshold and
105/110 ms handles. `verify.py` reads back every WAV.

The second offline recognition pass on exported clips confirmed the short
replies, including the shush, “You're not my friend”, “I miss my friends”,
and the interrupted teen line. No missing lines or clipped words detected.
Pronunciation check: 273 has the scripted “Gorpman-Bleemer” in the prompt;
Whisper twice heard “Gortman” for the first half. 297 voices “yes/no” as
“yes slash no”. Neither was regenerated.
