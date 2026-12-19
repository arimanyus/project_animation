# Internet Friends — forum dialogue

62 voiced events, 195.730 s including handles. All filenames match the global IDs.
Mono PCM16, 48 kHz. RMS-based trimming retains 100 ms before and 110 ms after speech.

ElevenLabs v4, one multi-line take per role and two single-line corrections.
The initial receipts reported 1,953 credits. The two corrections used another
62 included credits at submission (2,015 total, cap 7,900). See credits.csv.

- White Hat: JB, 23 new lines including the first warning (072), plus 218, 377 and 379 from the matching JB pilot.
  The pilot's abbreviated last line was excluded; 386 is the full new reading.
- Pony: Jessica, 20 lines including the later-books observation (117). The continuous transcription inserted "Look" in the
  silent gap between 286 and 287. Both isolated WAVs transcribed as scripted.
- Spike: Adam, 14 lines. The original 211 contraction sounded reduced. The clearer
  "I've" from 203 was crossfaded into "found" on the same take. The final isolated
  211 transcribed as "I've found these forums where FEMA insiders post leaked tips."
- Beard: Ernie, 2 lines.

The speech tails in e032 and e047 determine the two corrections. The original
Ernie 072 and JB 117 are retained inside their source MP3s but excluded from the
mix. Recognition matched all 14 and 6 words in the respective replacement takes.

`split.py` rebuilds the WAVs from the retained MP3s and reviewed cuts in seconds.
`verify.py` checks coverage, format, peak and handles, then reports the original
uncut Whisper transcripts' differences above. These comparisons are not new takes.
