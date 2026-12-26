"""Run every song program on a made-up track and report the ones that fail or are slow.

    uv run python -m cube_dance.songcheck songs
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one core each, as several run side by side

import numpy as np

RATE = 44100
_model = None


def tune(seconds: float, bpm: float) -> np.ndarray:
    """Beat, bass and a lead; the beat stops in the third quarter and comes back for the last."""
    t = np.arange(int(seconds * RATE)) / RATE
    beat = t * bpm / 60
    playing = (t < seconds / 2) | (t >= seconds * 3 / 4)
    kick = np.exp(-9 * (beat % 1)) * np.sin(2 * np.pi * 55 * t) * playing
    hat = np.random.default_rng(1).normal(size=len(t)) * np.exp(-30 * ((beat + 0.5) % 1)) * playing
    note = 220 * 2 ** (np.array([0, 3, 7, 12, 10, 7, 5, 3])[(beat * 2).astype(int) % 8] / 12)
    lead = np.sin(2 * np.pi * np.cumsum(note) / RATE) * np.exp(-3 * (beat * 2 % 1))
    left = 0.5 * kick + 0.05 * hat + 0.2 * lead
    return np.column_stack((left, 0.5 * kick + 0.04 * hat + 0.15 * lead)).astype(np.float32)


def check(path: Path, seconds: float = 12.0, fps: int = 30) -> dict:
    """Play one program: with sound, a jump, silence, and all without a deck to ask."""
    global _model
    from .audio.file import AudioFile
    from .audio.source import AudioSource
    from .hardware.model import build_hardware_model
    from .songmatch import read_song
    from .visuals.engine.mixer import DeckMixer

    path = Path(path)
    out = {"name": path.stem, "error": "", "ms": 0.0, "peak": 0.0}
    try:
        song = read_song(path)
        if song is None:
            raise ValueError("it has no SONG")
        _model = _model or build_hardware_model()
        mixer = DeckMixer(_model)
        mixer.load_code(0, path.read_text(encoding="utf-8"), path.stem)
        mixer.volumes = [1, 0, 0, 0]
        sound = tune(seconds, song.bpm or 126.0)
        costs, clock = [], 0.0
        for part in (sound, sound[len(sound) // 2:], np.zeros((RATE, 2), np.float32)):
            source = AudioSource(AudioFile(part.copy(), RATE), mute=True)
            source.playing = True
            while source.position < source.duration - 0.05:
                source.update(1 / fps)
                _, features = source.visual_frame(1 / fps)
                clock += 1 / fps
                before = time.perf_counter()
                mixer.update(_model, clock, features)
                costs.append(time.perf_counter() - before)
                if mixer.errors[0]:
                    raise RuntimeError(mixer.errors[0])
                if not np.isfinite(_model.colors).all():
                    raise ValueError("a light got a value that isn't a number")
                out["peak"] = max(out["peak"], float(_model.colors.max()))
        if out["peak"] < 0.05:
            raise ValueError("it never lights up")
        out["ms"] = float(np.percentile(costs, 95) * 1000)
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {error}"
    return out


def song_files(folder: Path, part: str = "1/1") -> list[Path]:
    """The programs in a folder, or one share of them: "2/4" is the second of four."""
    k, n = map(int, part.split("/"))
    if not 1 <= k <= n:
        raise ValueError(f"no part {part}")
    return sorted(p for p in Path(folder).glob("*.py") if not p.name.startswith("_"))[k - 1::n]


def check_folder(folder: Path, seconds: float = 12.0, workers: int | None = None, part: str = "1/1") -> list[dict]:
    files = song_files(folder, part)
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(min(workers, 60)) as pool:  # Windows allows no more than 61
        return list(pool.map(check, files, [seconds] * len(files)))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder", nargs="?", default="songs", type=Path)
    p.add_argument("--workers", type=int, default=None, help="How many to run at once (default: all cores but two).")
    p.add_argument("--slow", type=float, default=5.0, metavar="MS", help="List programs slower than this per frame.")
    ns = p.parse_args(argv)
    results = check_folder(ns.folder, workers=ns.workers)
    bad = [r for r in results if r["error"]]
    slow = sorted((r for r in results if r["ms"] > ns.slow), key=lambda r: -r["ms"])
    for r in bad:
        print(f"FAILED  {r['name']}: {r['error']}")
    for r in slow:
        print(f"slow    {r['name']}: {r['ms']:.1f} ms a frame")
    typical = np.median([r["ms"] for r in results if not r["error"]] or [0])
    print(f"{len(results)} programs, {len(bad)} failed, {len(slow)} over {ns.slow:g} ms, typically {typical:.1f} ms a frame")
    return 1 if bad or not results else 0


if __name__ == "__main__":
    sys.exit(main())
