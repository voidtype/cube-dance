"""Lazy, cheap waveform lookahead helpers: ``is_quiet``, ``is_riser``, ``is_drop``.

Operates directly on the full-track Pioneer ``WaveformData`` (PWV5 color detail @ 150 Hz
or PWV4 color/monochrome overview) already cached in memory by ``dj_link_db``, or on plain
energy/bass arrays for offline tracks and tests.

Design goals:
- **100% lazy:** nothing is decoded or summed until a preset, program, or controller
  actually calls ``is_quiet()``, ``is_riser()``, ``is_drop()``, or ``drop_in()``.
- **Cheap O(1) queries:** once built on first access, prefix sums answer arbitrary time
  windows in microseconds with zero per-frame allocations.
- **Volume-invariant:** each track's energy and bass curves are self-normalised against
  the track's own 95th percentile so quiet rips and loud masters behave identically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class WaveformEnvelope:
    """Self-normalised per-track energy curves with O(1) prefix-sum range queries."""

    rate_hz: float
    duration_s: float
    energy: np.ndarray  # (N,) float32 in [0, 1]
    bass: np.ndarray    # (N,) float32 in [0, 1]
    high: np.ndarray    # (N,) float32 in [0, 1]
    _cs_energy: np.ndarray
    _cs_bass: np.ndarray
    _cs_high: np.ndarray

    @classmethod
    def from_arrays(
        cls,
        energy: np.ndarray,
        bass: np.ndarray | None = None,
        high: np.ndarray | None = None,
        *,
        rate_hz: float = 150.0,
    ) -> WaveformEnvelope:
        e = np.asarray(energy, dtype=np.float32).ravel()
        n = e.size
        b = e.copy() if bass is None else np.asarray(bass, dtype=np.float32).ravel()[:n]
        h = e.copy() if high is None else np.asarray(high, dtype=np.float32).ravel()[:n]

        def _norm(arr: np.ndarray) -> np.ndarray:
            if arr.size == 0:
                return arr
            scale = float(np.percentile(arr, 95))
            if scale <= 1e-6:
                scale = float(arr.max())
            if scale <= 1e-6:
                return np.zeros_like(arr)
            return np.clip(arr / scale, 0.0, 1.0).astype(np.float32, copy=False)

        en = _norm(e)
        bn = _norm(b)
        hn = _norm(h)

        def _prefix(arr: np.ndarray) -> np.ndarray:
            out = np.empty(arr.size + 1, dtype=np.float64)
            out[0] = 0.0
            if arr.size:
                np.cumsum(arr, dtype=np.float64, out=out[1:])
            return out

        duration = (n / rate_hz) if (n > 0 and rate_hz > 0) else 0.0
        return cls(
            rate_hz=float(rate_hz),
            duration_s=float(duration),
            energy=en,
            bass=bn,
            high=hn,
            _cs_energy=_prefix(en),
            _cs_bass=_prefix(bn),
            _cs_high=_prefix(hn),
        )

    @classmethod
    def from_waveform(cls, wf, duration_s: float | None = None) -> WaveformEnvelope | None:
        """Decode a Pioneer ``WaveformData`` (PWV5 detail, PWV4 color preview, or mono)."""
        raw = getattr(wf, "data", None)
        if not raw:
            return None
        buf = np.frombuffer(raw, dtype=np.uint8)
        is_detail = bool(getattr(wf, "is_detail", False))
        is_color = bool(getattr(wf, "is_color", False))

        if is_detail:
            rate_hz = 150.0
            if is_color:
                n = buf.size // 2
                if n <= 0:
                    return None
                words = (buf[: 2 * n : 2].astype(np.uint16) << 8) | buf[1 : 2 * n : 2].astype(np.uint16)
                height = ((words >> 2) & 0x1F).astype(np.float32) / 31.0
                # PWV5 colour bits: R[15:13] = low/bass, B[12:10] = high, G[9:7] = mid
                r = ((words >> 13) & 0x07).astype(np.float32) / 7.0
                b = ((words >> 10) & 0x07).astype(np.float32) / 7.0
                return cls.from_arrays(height, bass=height * r, high=height * b, rate_hz=rate_hz)
            # Blue monochrome detail: 1 byte/frame, bits 0..4 = height, bits 5..7 = whiteness/high
            height = (buf & 0x1F).astype(np.float32) / 31.0
            whiteness = ((buf >> 5) & 0x07).astype(np.float32) / 7.0
            return cls.from_arrays(height, bass=height * (1.0 - 0.5 * whiteness), high=height * whiteness, rate_hz=rate_hz)

        # Overview waveform (PWV4 color: 6 bytes/seg; monochrome: 2 bytes/seg)
        stride = 6 if is_color else 2
        n = buf.size // stride
        if n <= 0:
            return None
        dur = float(duration_s) if (duration_s and duration_s > 0) else 240.0
        rate_hz = n / dur
        if is_color:
            seg = buf[: n * 6].reshape(n, 6)
            r = seg[:, 3].astype(np.float32)
            g = seg[:, 4].astype(np.float32)
            b = seg[:, 5].astype(np.float32)
            peak = np.maximum(np.maximum(r, g), b)
            return cls.from_arrays(peak, bass=r, high=b, rate_hz=rate_hz)
        seg = buf[: n * 2].reshape(n, 2)
        height = (seg[:, 0] & 0x1F).astype(np.float32)
        intensity = (seg[:, 1] & 0x07).astype(np.float32) / 7.0
        return cls.from_arrays(height, bass=height * (1.0 - 0.4 * intensity), high=height * intensity, rate_hz=rate_hz)

    def _mean(self, cs: np.ndarray, start_s: float, end_s: float) -> float:
        n = cs.size - 1
        if n <= 0 or end_s <= start_s:
            return 0.0
        i0 = max(0, min(n, int(start_s * self.rate_hz)))
        i1 = max(i0, min(n, int(end_s * self.rate_hz)))
        if i1 <= i0:
            return 0.0
        return float((cs[i1] - cs[i0]) / (i1 - i0))

    def mean_energy(self, start_s: float, end_s: float) -> float:
        return self._mean(self._cs_energy, start_s, end_s)

    def mean_bass(self, start_s: float, end_s: float) -> float:
        return self._mean(self._cs_bass, start_s, end_s)

    def mean_high(self, start_s: float, end_s: float) -> float:
        return self._mean(self._cs_high, start_s, end_s)

    # --- Cheap lookahead predicates -----------------------------------------

    def is_quiet(
        self,
        t_s: float,
        ahead_s: float = 0.0,
        window_s: float = 4.0,
        *,
        threshold: float = 0.35,
    ) -> bool:
        """True when ``[t_s + ahead_s, t_s + ahead_s + window_s]`` is a quiet section/breakdown."""
        start = max(0.0, t_s + ahead_s)
        win = max(0.25, window_s)
        end = start + win
        if start >= self.duration_s:
            return True
        energy = self.mean_energy(start, end)
        bass = self.mean_bass(start, end)
        if not (energy < threshold and bass < (threshold + 0.08)):
            return False
        # Exclude active risers whose first half is still quiet while energy is climbing out.
        mid = start + win * 0.5
        first_half = self.mean_energy(start, mid)
        second_half = self.mean_energy(mid, end)
        return (second_half - first_half) < 0.08 and second_half < (threshold + 0.06)

    def is_riser(
        self,
        t_s: float,
        ahead_s: float = 0.0,
        window_s: float = 6.0,
        *,
        min_rise: float = 0.14,
    ) -> bool:
        """True when energy climbs monotonically across ``[t_s + ahead_s, +window_s]`` without full bass drop."""
        start = max(0.0, t_s + ahead_s)
        win = max(1.0, window_s)
        end = start + win
        if start >= self.duration_s or end > self.duration_s + 0.5:
            return False
        third = win / 3.0
        e1 = self.mean_energy(start, start + third)
        e2 = self.mean_energy(start + third, start + 2.0 * third)
        e3 = self.mean_energy(start + 2.0 * third, end)
        if not (e2 >= e1 + min_rise * 0.25 and e3 >= e2 + min_rise * 0.25 and (e3 - e1) >= min_rise):
            return False
        # Distinguish a riser/build from an already-full main drop by checking either rising
        # treble/tension or restrained early bass.
        b1 = self.mean_bass(start, start + third)
        h1 = self.mean_high(start, start + third)
        h3 = self.mean_high(start + 2.0 * third, end)
        return b1 < 0.72 and (h3 >= h1 or e3 >= 0.45)

    def drop_in(
        self,
        t_s: float,
        max_ahead_s: float = 8.0,
        *,
        pre_s: float = 4.0,
        post_s: float = 4.0,
        step_s: float = 0.25,
    ) -> float | None:
        """Return seconds until the next drop within ``[t_s, t_s + max_ahead_s]``, or ``None``."""
        if self.duration_s <= 0.0 or max_ahead_s <= 0.0:
            return None
        step = max(0.05, step_s)
        horizon = min(self.duration_s, t_s + max_ahead_s)
        # Search fixed track positions, so the answer doesn't wobble as the playhead moves.
        k = math.ceil(max(0.0, t_s) / step - 1e-6)
        cursor = k * step
        best_cursor: float | None = None
        best_score = 0.0
        while cursor <= horizon:
            if best_cursor is not None and cursor - best_cursor > 2.0:
                break  # the next drop, not the biggest
            pre_start = max(0.0, cursor - pre_s)
            post_end = min(self.duration_s, cursor + post_s)
            if (cursor - pre_start) >= 0.5 and (post_end - cursor) >= 0.5:
                pre_e = self.mean_energy(pre_start, cursor)
                post_e = self.mean_energy(cursor, post_end)
                pre_b = self.mean_bass(pre_start, cursor)
                post_b = self.mean_bass(cursor, post_end)
                # Require the drop to actually start right at `cursor` (not 1-2 s later).
                onset_end = min(post_end, cursor + 0.5)
                onset_e = self.mean_energy(cursor, onset_end)
                onset_b = self.mean_bass(cursor, onset_end)
                energy_jump = post_e - pre_e
                bass_jump = post_b - pre_b
                if (
                    post_e >= 0.68
                    and post_b >= 0.55
                    and onset_e >= 0.65
                    and onset_b >= 0.50
                    and (energy_jump >= 0.26 or (bass_jump >= 0.32 and energy_jump >= 0.16))
                    and (pre_b < 0.50 or pre_e < 0.58)
                ):
                    score = energy_jump + 0.5 * bass_jump
                    if score > best_score:
                        best_score = score
                        best_cursor = cursor
            k += 1
            cursor = k * step
        if best_cursor is None:
            return None

        def jump(at: float) -> float:
            a, b = max(0.0, at - pre_s), min(self.duration_s, at + post_s)
            return (self.mean_energy(at, b) - self.mean_energy(a, at)
                    + 0.5 * (self.mean_bass(at, b) - self.mean_bass(a, at)))

        centre = round(best_cursor * 50)
        reach = int(step * 50)
        onset = max(range(max(0, centre - reach), centre + reach + 1), key=lambda i: jump(i / 50)) / 50
        return None if onset - t_s > max_ahead_s else max(0.0, onset - t_s)

    def is_drop(
        self,
        t_s: float,
        ahead_s: float = 4.0,
        *,
        pre_s: float = 4.0,
        post_s: float = 4.0,
    ) -> bool:
        """True when a bass/energy drop lands within the next ``ahead_s`` seconds."""
        return self.drop_in(t_s, max_ahead_s=ahead_s, pre_s=pre_s, post_s=post_s) is not None


class TrackLookahead:
    """Lazy per-frame facade passed to presets and Cube programs.

    Defers decoding the track's ``WaveformData`` into a ``WaveformEnvelope`` until the
    first call to ``is_quiet``, ``is_riser``, ``is_drop``, or ``drop_in``. Safe when no
    waveform or playhead is available (returns ``False`` / ``None``).
    """

    def __init__(
        self,
        envelope_provider: Callable[[], WaveformEnvelope | None],
        playhead_s: float | None,
        bpm: float | None = None,
        rate: float = 1.0,
    ) -> None:
        self._provider = envelope_provider
        self._playhead_s = playhead_s
        self.bpm = bpm
        self.rate = rate if rate > 0 else 1.0  # callers think in real seconds, waveforms in track seconds
        self._resolved = False
        self._env: WaveformEnvelope | None = None

    def _get(self) -> tuple[WaveformEnvelope, float] | None:
        if self._playhead_s is None:
            return None
        if not self._resolved:
            self._resolved = True
            self._env = self._provider()
        if self._env is None:
            return None
        return self._env, self._playhead_s

    def bars_to_seconds(self, bars: float) -> float:
        bpm = self.bpm if (self.bpm and self.bpm > 0) else 128.0
        return float(bars) * 4.0 * 60.0 / bpm

    def is_quiet(self, ahead_s: float = 0.0, window_s: float = 4.0, *, threshold: float = 0.35) -> bool:
        pair = self._get()
        if pair is None:
            return False
        env, t_s = pair
        return env.is_quiet(t_s, ahead_s=ahead_s * self.rate, window_s=window_s * self.rate, threshold=threshold)

    def is_riser(self, ahead_s: float = 0.0, window_s: float = 6.0, *, min_rise: float = 0.14) -> bool:
        pair = self._get()
        if pair is None:
            return False
        env, t_s = pair
        return env.is_riser(t_s, ahead_s=ahead_s * self.rate, window_s=window_s * self.rate, min_rise=min_rise)

    def is_drop(self, ahead_s: float = 4.0, *, pre_s: float = 4.0, post_s: float = 4.0) -> bool:
        pair = self._get()
        if pair is None:
            return False
        env, t_s = pair
        return env.is_drop(t_s, ahead_s=ahead_s * self.rate, pre_s=pre_s, post_s=post_s)

    def drop_in(self, max_ahead_s: float = 16.0, *, pre_s: float = 4.0, post_s: float = 4.0) -> float | None:
        pair = self._get()
        if pair is None:
            return None
        env, t_s = pair
        found = env.drop_in(t_s, max_ahead_s=max_ahead_s * self.rate, pre_s=pre_s, post_s=post_s)
        return None if found is None else found / self.rate


# Standalone module-level helpers for direct calling on any Frame / Features / TrackLookahead
def is_quiet(source, ahead_s: float = 0.0, window_s: float = 4.0, *, threshold: float = 0.35) -> bool:
    lk = _unwrap_lookahead(source)
    return lk.is_quiet(ahead_s=ahead_s, window_s=window_s, threshold=threshold) if lk is not None else False


def is_riser(source, ahead_s: float = 0.0, window_s: float = 6.0, *, min_rise: float = 0.14) -> bool:
    lk = _unwrap_lookahead(source)
    return lk.is_riser(ahead_s=ahead_s, window_s=window_s, min_rise=min_rise) if lk is not None else False


def is_drop(source, ahead_s: float = 4.0, *, pre_s: float = 4.0, post_s: float = 4.0) -> bool:
    lk = _unwrap_lookahead(source)
    return lk.is_drop(ahead_s=ahead_s, pre_s=pre_s, post_s=post_s) if lk is not None else False


def drop_in(source, max_ahead_s: float = 16.0, *, pre_s: float = 4.0, post_s: float = 4.0) -> float | None:
    lk = _unwrap_lookahead(source)
    return lk.drop_in(max_ahead_s=max_ahead_s, pre_s=pre_s, post_s=post_s) if lk is not None else None


def _unwrap_lookahead(source) -> TrackLookahead | None:
    if source is None:
        return None
    if isinstance(source, TrackLookahead):
        return source
    lk = getattr(source, "lookahead", None)
    if isinstance(lk, TrackLookahead):
        return lk
    audio = getattr(source, "audio", None)
    if audio is not None:
        lk = getattr(audio, "lookahead", None)
        if isinstance(lk, TrackLookahead):
            return lk
    return None
