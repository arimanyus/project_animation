"""Measure camera drift; this only reads frames, never stabilizes them."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def measure(path):
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    drifts, thumbs = [], []
    for i in range(total):
        assert video.grab()
        if i not in (total // 2, total-1) and i % round(fps/3):
            continue
        ok, image = video.retrieve()
        assert ok
        if i in (0, total // 2, total-1):
            thumbs.append(cv2.resize(image, (135, 240), interpolation=cv2.INTER_AREA))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if i == 0:
            first = gray
            h, w = first.shape
            mask = np.full_like(gray, 255)
            mask[h//4:-h//4, w//4:-w//4] = 0
            points = cv2.goodFeaturesToTrack(first, 500, .003, 12, mask=mask)
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            continue
        dest, status, _ = cv2.calcOpticalFlowPyrLK(first, gray, points, None)
        a = status.ravel() == 1
        if a.sum() < 10:
            continue
        m, valid = cv2.estimateAffinePartial2D(points[a], dest[a], ransacReprojThreshold=2)
        if m is None:
            continue
        shift = (corners @ m[:, :2].T + m[:, 2]) - corners
        drifts.append([i / fps, np.linalg.norm(shift, axis=1).max(), valid.sum() / len(a)])
    video.release()
    worst = max(drifts, key=lambda x: x[1])
    print(f"{path.stem:12} {total/fps:5.2f}s   largest corner shift: {worst[1]:6.1f}px "
          f"at {worst[0]:5.2f}s, matches: {worst[2]:.0%}")
    strip = np.hstack(thumbs)
    cv2.putText(strip, path.stem, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, .57, (255, 255, 255), 2)
    return strip


if __name__ == "__main__":
    paths = sorted((ROOT / "motion").glob("*.mp4"))
    paths += [ROOT.parent / "pilot/media" / f"{name}.mp4" for name in ("friend", "birch")]
    strips = [measure(p) for p in paths]
    for i in range(0, len(strips), 10):
        page = strips[i:i+10]
        if len(page) % 2:
            page.append(np.zeros_like(strips[0]))
        sheet = np.vstack([np.hstack(page[j:j+2]) for j in range(0, len(page), 2)])
        cv2.imwrite(str(ROOT / f"takes-{i}.jpg"), sheet)
