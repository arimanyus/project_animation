# Internet Friends — echo dialogue

86 voiced events, 152.380 seconds including handles. `edit.json` lists the original
panel text, speaker, take, source speech boundaries, WAV duration and measured
handles. Filenames use global event IDs, not panel numbers. No mix effects.

14 clips reuse the pilot recordings, including the bot's isolated "Hi." at 281.
72 clips come from eight new single v4 takes. The estimate and completed
generation prices total 1,415.5 credits; the integer `credit_costs` fields on
submission total 1,417. No retries. The actual account-wide balance also reflects
the other teams' work. `raw/` contains the masters, prompts, generation receipts,
vendor word alignments, and local Whisper transcripts with RMS activity spans.

`python -B cut.py` rebuilds and verifies these WAVs offline. It requires ffmpeg,
NumPy and SoundFile. `inspect_takes.py` additionally uses a locally cached
faster-whisper small model, CPU int8 with three threads. Scripts do not generate
speech or make billable requests.

QA: 48 kHz, mono, PCM16, no clipped peaks; 115–120 ms handles at -48 dB RMS.
No apparent missing events or words. ASL is spelled out; "O RLY?" is spoken as
"Oh, really?". Whisper rendered ZomboCom (053) as "Zomocom" on two passes;
the exact pronunciation is unconfirmed. It also spelled Charn as "Charne".
