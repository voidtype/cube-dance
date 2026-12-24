"""A smooth local playhead for position reports that arrive late or in clumps.

Wi-Fi can hold broadcasts back for most of a second, then deliver them together. A
report can be late but never early, so the reports furthest ahead are the true ones.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

EASE = .2         # seconds over which a small correction is blended in
JUMP = 120.       # ms; larger corrections are a real move, so show them at once
SPARE = .06       # seconds of lateness allowed beyond the longest recent gap
GAP_MEMORY = 3.   # seconds
SETTLE = 1.5      # seconds in which a new clock may still jump while a clump arrives
LOST = 2.         # seconds without a report before starting again


@dataclass(frozen=True)
class PlayClock:
    """Track position in ms as a straight line in local time, plus a fading correction."""

    rate: float  # ms of track per second, negative in reverse
    offset: float
    last_at: float
    changed_at: float
    correction: float = 0.
    late: float = 0.  # how late the last report was, in seconds
    samples: tuple = ()
    gaps: tuple = ()
    quiet_until: float = 0.  # jumps before this belong to the last one
    moves: int = 0  # seeks, loops and other real jumps so far

    @classmethod
    def start(cls, now: float, position_ms: float, rate: float, gaps: tuple = (), moves: int = 0,
              settle: float = SETTLE) -> PlayClock:
        offset = position_ms - rate * now
        return cls(rate, offset, now, now, samples=((now, offset),), gaps=gaps, quiet_until=now + settle, moves=moves)

    def at(self, now: float) -> float:
        fade = math.exp(-max(0., now - self.changed_at) / EASE)
        return self.offset + self.rate * now + self.correction * fade

    def report(self, now: float, position_ms: float, rate: float) -> PlayClock:
        """Take in one position report and return the updated clock."""
        gap = now - self.last_at
        if gap > LOST or rate * self.rate <= 0 or abs(rate) < 1:
            return self.start(now, position_ms, rate, moves=self.moves + 1)
        gaps = tuple(g for g in self.gaps if now - g[0] < GAP_MEMORY) + ((now, gap),)
        allowed = max(g for _, g in gaps) + SPARE
        ahead = 1 if rate > 0 else -1
        # Turn the old lines about this moment, so a pitch change moves nothing.
        turn = (self.rate - rate) * now
        reported = position_ms - rate * now
        if ahead * (reported - self.offset - turn) < -allowed * abs(rate):
            return self.start(now, position_ms, rate, gaps, self.moves + 1, 1.5 * allowed)  # too far back to be lateness
        # A shorter jump back is accepted once nothing fresher has arrived for longer
        # than reports have recently been held up.
        samples = tuple((t, o + turn) for t, o in self.samples if now - t < 1.5 * allowed)
        samples += ((now, reported),)
        offset = ahead * max(ahead * o for _, o in samples)
        correction = self.at(now) - (offset + rate * now)
        jumped = abs(correction) > JUMP
        return replace(
            self, rate=rate, offset=offset, last_at=now, changed_at=now,
            correction=0. if jumped else correction,
            moves=self.moves + (jumped and now > self.quiet_until),
            quiet_until=now + 1.5 * allowed if jumped else self.quiet_until,
            late=ahead * (offset - reported) / abs(rate), samples=samples, gaps=gaps,
        )
