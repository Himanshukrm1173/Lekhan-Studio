"""Verify event-specific ink against frames decoded from the delivered MP4."""
from dataclasses import replace
import math

import cv2
import numpy as np

from annotator.checkers.evidence import WRITING
from annotator.renderer import snapshot_pixels


def audit_encoded_ink(path, image, plan, scene, drift_ms, transcript=None):
    cap = cv2.VideoCapture(str(path))
    issues = []
    verified = 0
    events = sorted((e for e in plan.events if e.action in WRITING | {"checkmark"}),
                    key=lambda e: e.start_time)
    words = {w.id: w for w in transcript.words if w.source != "interpolated" and w.end > w.start} if transcript else {}
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or count <= 0:
            return ["Cannot decode the finished MP4."], 0
        for e in events:
            strokes = [s for s in scene.strokes if s.event_id == e.id and s.total_length > 0 and s.alpha > 0]
            if not strokes:
                issues.append(f"{e.id}: no encoded ink to verify.")
                continue
            without = replace(scene, strokes=[s for s in scene.strokes if s.event_id != e.id])
            drift = drift_ms / 1000
            spoken_start = words.get(e.anchor_word_start_id)
            spoken_end = words.get(e.anchor_word_end_id)
            if transcript is not None and (spoken_start is None or spoken_end is None):
                issues.append(f"{e.id}: encoded ink has no measured word window to check.")
                continue
            start_time = spoken_start.start if spoken_start is not None else e.start_time
            end_time = max(spoken_end.end, start_time + 0.25) if spoken_end is not None else e.end_time
            # Require a visible onset near the audio anchor and completed ink by
            # the end of the spoken window; check for premature ink separately.
            probes = [("onset", start_time + drift + 2 / fps, False),
                      ("completion", end_time + drift + 1 / fps, False)]
            if start_time > drift + 2 / fps:
                probes.insert(0, ("premature", start_time - drift - 1 / fps, True))
            passed = True
            for label, secs, early in probes:
                index = min(count - 1, max(0, math.floor(secs * fps + 1e-6)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, actual = cap.read()
                if not ok:
                    issues.append(f"{e.id}: decoded {label} frame unavailable.")
                    passed = False
                    continue
                t = index / fps
                base = snapshot_pixels(image, without, t)
                # At completion the whole event must be visible, even if actual
                # scheduling deferred some glyphs. For the early probe compare
                # against a modestly written version of that event.
                if early or label == "completion":
                    expected_strokes = [replace(s, start_time=0, end_time=0, erase_time=None) for s in strokes]
                    expected_scene = replace(without, strokes=[*without.strokes, *expected_strokes])
                else:
                    expected_scene = scene
                ink = snapshot_pixels(image, expected_scene, t)
                h, w = actual.shape[:2]
                sh, sw = base.shape[:2]
                scale = min(w / sw, h / sh)
                matrix = np.array([[scale, 0, (w - sw * scale) / 2],
                                   [0, scale, (h - sh * scale) / 2]])
                old = cv2.warpAffine(base, matrix, (w, h)).astype(np.float32)
                new = cv2.warpAffine(ink, matrix, (w, h)).astype(np.float32)
                delta = new - old
                mask = np.max(np.abs(delta), axis=2) > 30
                if np.count_nonzero(mask) < 4:
                    if not early:
                        issues.append(f"{e.id}: {label} ink not distinguishable from slide.")
                        passed = False
                    continue
                # Fraction of expected contrast actually visible, pixel by pixel.
                d = delta[mask]
                a = actual[mask].astype(np.float32) - old[mask]
                projected = np.sum(a * d, axis=1) / np.sum(d * d, axis=1)
                visible = float(np.mean(projected > .45))
                if (early and visible > .15) or (not early and visible < .60):
                    issues.append(f"{e.id}: {label} check failed in MP4 at {t:.2f}s.")
                    passed = False
            verified += int(passed)
    finally:
        cap.release()
    return issues, verified
