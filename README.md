# Internet Friends

An illustrated adaptation of [Randall Munroe's xkcd #3338](https://xkcd.com/3338/).
16:43 · 24 fps · stereo · English captions.

[1080p film](output/internet-friends-unabridged.mp4) · [720p film](output/internet-friends-unabridged-mobile.mp4) · [Subtitles](output/captions/internet-friends-unabridged.en.srt) · [Art book](output/internet-friends-unabridged-art.pdf) · [Credits](output/internet-friends-unabridged-credits.md)

The two finished films use Git LFS. If a checkout contains small pointer files, run
`git lfs install` and `git lfs pull` from the repository root.

## Project files

- `comic-ref.png` is the supplied comic.
- `unabridged/` contains the [cast sheet](unabridged/cast/lineup.png), drawings, animation, recorded dialogue, [transcript](unabridged/panels.json), [shot list](unabridged/shots.json) and renderer.
- `pilot/` contains the earlier experiments and source assets reused by the final cut.
- `output/` contains the finished editions. Both have captions burned in; the SRT is for editing.

## Rebuild offline

Use Windows, Python 3.12, FFmpeg on `PATH` and the Windows fonts referenced in
`unabridged/lettering.py` and `unabridged/art.py`. From the repository root:

```powershell
python -m pip install -r requirements.txt
python unabridged/script.py
python unabridged/voices/hearth/cut.py
python unabridged/voices/echo/cut.py
python unabridged/voices/forum/raw/split.py
python unabridged/performance.py
python unabridged/edit.py
python unabridged/verify.py --preflight
python unabridged/render.py
python unabridged/verify.py
```

The build uses the saved MP3s, paintings and video takes. No generation accounts
are required. `python unabridged/publish.py` rebuilds the art book and a local ZIP
of the source paintings with a shot index. Intermediate WAVs, proof renders,
vendor receipts and the duplicate ZIP are not versioned.

The original comic is licensed under [CC BY-NC 2.5](https://creativecommons.org/licenses/by-nc/2.5/).
This adaptation is noncommercial. Keep the attribution with the film.
