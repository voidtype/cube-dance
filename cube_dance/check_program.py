"""Smoke-test a trusted Python lighting program on a repeatable audio trace."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .audio.events import Event
from .hardware.model import build_hardware_model
from .visuals.base import Features
from .visuals.engine.mixer import DeckMixer


def trace():
    for i in range(120):
        t = i / 60
        bass = np.exp(-(i % 30) / 5.0) if i >= 15 else 0.0
        bands = np.zeros(8, np.float32)
        bands[(i // 15) % 8] = bass
        wave = (bass * np.sin(np.arange(96) * 0.16)).astype(np.float32)
        events = [Event("kick", 1.0)] if i and i % 30 == 0 else []
        yield (
            t,
            Features(
                level=bass,
                bass=bass,
                bass_l=bass,
                bass_r=bass,
                mid=bass * 0.7,
                treble=bass * 0.4,
                beat=(2 * t) % 1,
                beat_confidence=1.0,
                events=events,
                buckets_l=bands,
                buckets_r=bands,
                wave=np.column_stack((wave, wave)),
                mono=True,
            ),
        )


def check(path):
    model = build_hardware_model()
    mx = DeckMixer(model)
    mx.load_code(0, path.read_text(encoding="utf-8"), path.name)
    timings = []
    maximum = 0.0
    for i, (t, audio) in enumerate(trace()):
        if i % 30 == 4:
            mx.surface.press(0, i // 30)
        elif i % 30 == 12:
            mx.surface.release(0, i // 30)
        start = perf_counter()
        mx.update(model, t, audio)
        timings.append((perf_counter() - start) * 1000)
        if mx.errors[0]:
            raise ValueError(mx.errors[0])
        mx.surface.cells()
        maximum = max(maximum, float(model.colors.max()))
    print(
        f"{path.name} · {model.n} LEDs · {len(timings)} frames · "
        f"peak {maximum:.2f} · p95 {np.percentile(timings, 95):.2f} ms (CPU mix only)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="+")
    for file in parser.parse_args().file:
        check(file)
