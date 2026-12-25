"""The beat: from the deck when it says where it is, checked and timed by the sound.

A deck knows its track's beats and reports every nudge of the pitch fader, so while it can
be heard it sets the pace and says which hits are the beat, in any genre and through
breakdowns with no drums. The sound does what a deck can't:

* It confirms that this is what's playing. If it clearly runs at some other speed, the deck
  is ignored.
* It measures how far the sound trails the deck's reports, which depends on the cables and
  the sound card, and that delay is taken off.
* It picks the deck's BPM, its double or its half, whichever is a speed people dance at.

Without a deck, or when LINK goes away in the middle of a song, the beat is followed in the
sound alone. Kicks usually give it away. Music that leans on the offbeat can fool it, and a
very plain pattern above about 165 BPM can be taken for one at two thirds of the speed.
"""

from __future__ import annotations

import math

import numpy as np

HOP = 0.01  # seconds between onset measurements
SECONDS = 8.0  # how much sound the tempo is judged on
SLOWEST, FASTEST = 68.0, 190.0
MULTIPLES = (1.0, 2.0, 0.5)
# Seconds the sound may trail the deck. LINK takes about a millisecond and a sound card much
# more, so it can only seem early by the little a track's beat grid is out.
LAG = (-0.05, 0.14)
NEAR = 0.015  # how far from the deck's figure the sound may pull it
BINS = 48


class BeatClock:
    """Feed it each window of sound with ``process``; read ``phase``, ``bpm``, ``hit``."""

    def __init__(self, sr: int) -> None:
        self.sr = sr
        self.hop = max(1, round(sr * HOP))
        self.size = 512 if sr <= 50000 else 1024
        self.window = np.hanning(self.size).astype(np.float32)
        freqs = np.fft.rfftfreq(self.size, 1 / sr)
        self.bands = [np.flatnonzero((freqs >= lo) & (freqs < hi))
                      for lo, hi in ((20, 180), (180, 2000), (2000, 12000))]
        self.n = round(SECONDS * sr / self.hop)
        # The level at 40, 52 and 64 Hz, over as much sound as a frame leaves room for
        self.deep_size = 1280
        t = np.arange(self.deep_size) / sr
        self.deep = (np.exp(-2j * np.pi * np.array([[40], [52], [64]]) * t)
                     * np.hanning(self.deep_size)).astype(np.complex64)
        self.grid = np.exp(np.linspace(math.log(SLOWEST), math.log(FASTEST), 260))
        self.lag = 0.02  # seconds the sound trails the deck; kept from song to song
        self._judged = 0  # checks behind it
        self._lags = np.zeros(39)  # how well each delay in LAG has fitted, 5 ms apart
        self.reset()

    def reset(self) -> None:
        self.onsets = np.zeros((self.n, 4), np.float32)  # oldest first
        self._bank = None
        self._deep = 0.0
        self._scale = 1e-4
        self.t = 0.0  # seconds of sound followed since the start or the last gap
        self._owed = 0  # samples since the last measured hop
        self._filled = 0
        self._until = 0
        self.phase = 0.0
        self.period = 0.0  # seconds; 0 until a tempo is found
        self.multiple = None  # how the deck's BPM was used, None when it wasn't
        self.confidence = 0.0
        self.hit = False  # True on the frame of a beat
        self.beats = 0
        self._since = 9.0
        self._led = 0.0  # up to 1 while a deck keeps telling us its place
        self._sworn = 0.0  # how sure a deck has made us of which hits are the beat
        self._apart = 0  # checks in a row where the sound put the beat elsewhere
        self._unlike = 0  # how long the deck's tempo hasn't matched the sound
        self._other = 0  # checks in a row that preferred another tempo
        self._tag = 0.0  # the deck's first BPM for this track
        self._was = None  # the deck's BPM at the last check
        self._moving = 0.0  # seconds until the fader's last move is out of earshot

    @property
    def bpm(self) -> float:
        return 60 / self.period if self.period else 0.0

    def process(self, window: np.ndarray, new: int, deck: tuple | None = None) -> None:
        """``window`` ends now and its last ``new`` samples haven't been seen before.

        ``deck`` is the heard deck's ``(bpm, place in the beat 0-1 or None)``, as fresh as
        possible: the pitch fader moves it. A third figure, the track's BPM before pitch,
        keeps the choice of normal, half or double speed the same however far it is pitched.
        """
        self.hit = False
        if new <= 0:
            return
        dt = new / self.sr
        self.t += dt
        self._listen(window, new)
        if self.period:
            self._advance(dt / self.period)
        self._since += dt
        self._led = min(1.0, self._led + dt / 2) if deck and deck[1] is not None else 0.0
        if self._until <= 0 and self._filled * HOP >= 2.0:
            self._until = 10  # ten looks a second
            self._think(*(deck if deck and deck[0] and 30 < deck[0] < 300 else (None, None)))
            self._was = deck[0] if deck else None

    def _advance(self, step: float) -> None:
        self.phase += step
        if self.phase >= 1.0:
            self.phase %= 1.0
            if self._since > 0.6 * self.period:  # a correction must not repeat a beat
                self._since = 0.0
                self.beats += 1
                self.hit = self.confidence > 0.3

    def _listen(self, window: np.ndarray, new: int) -> None:
        mono = window.mean(axis=1) if window.ndim == 2 else window
        self._owed += new
        rows = []
        while self._owed >= self.hop:
            self._owed -= self.hop
            end = len(mono) - self._owed
            if end < self.size:  # sound we were too slow to see
                rows.append(np.zeros(4, np.float32))
                continue
            mag = np.abs(np.fft.rfft(mono[end - self.size:end] * self.window))
            self._scale = max(float(mag.mean()), self._scale * 0.9985, 1e-4)
            bank = np.log1p(20 * mag / self._scale)
            rise = np.maximum(bank - self._bank, 0) if self._bank is not None else np.zeros_like(bank)
            self._bank = bank
            swell = 0.0
            if end >= self.deep_size:
                deep = float(np.abs(self.deep @ mono[end - self.deep_size:end]).max())
                swell, self._deep = max(0.0, deep - self._deep), deep
            rows.append(np.array([*(rise[b].mean() for b in self.bands), swell], np.float32))
        if not rows:
            return
        rows = rows[-self.n:]
        self.onsets = np.concatenate([self.onsets[len(rows):], np.stack(rows)])
        self._filled = min(self.n, self._filled + len(rows))
        self._until -= len(rows)

    # --- ten times a second --------------------------------------------------
    def _think(self, deck: float | None, place: float | None, tag: float | None = None) -> None:
        x = self.onsets[-self._filled:]
        spread = x.std(axis=0)
        if spread[:3].max() < 1e-3:
            self.confidence *= 0.9
            return
        x = np.minimum((x - x.mean(axis=0)) / (spread + (0.02, 0.02, 0.02, 1e-3)), 4)
        pull = x @ np.array([1.0, 0.6, 0.5, 0.0], np.float32)

        n = len(pull)
        spec = np.fft.rfft(pull, 2 * n)
        same = np.fft.irfft(spec * spec.conj())[:n]
        # Sharp hits a beat apart that isn't a whole number of hops are split between two.
        # Blur a little, or tempos that happen to fit the hops would win.
        same[1:-1] = 0.25 * same[:-2] + 0.5 * same[1:-1] + 0.25 * same[2:]
        same = same / (same[0] + 1e-9) * n / np.maximum(n - np.arange(n), n // 4)

        def score(bpm):
            """How well the sound repeats at this tempo: after 1, 2, 4 and 8 beats."""
            lag = 60 / np.atleast_1d(np.asarray(bpm, float)) / (self.hop / self.sr)
            at = lag[:, None] * np.array([1, 2, 4, 8])
            return np.where(at < n - 1, np.interp(at, np.arange(n), same), 0) @ np.array([0.25, 0.2, 0.3, 0.25])

        def taste(bpm):  # people mostly dance near 128
            return np.exp(-0.5 * np.square(np.log2(np.asarray(bpm) / 128) / 0.7))

        free = score(self.grid) * taste(self.grid)
        best = int(free.argmax())
        bpm, multiple, near = float(self.grid[best]), None, 0.04
        coasting = not deck and self._sworn > 0.2 and self.period
        if coasting:  # LINK went away: carry on at the speed it gave us
            deck = self.bpm
            self._sworn -= 0.0008  # about two minutes
        if deck:
            # Every other beat always repeats at least as well as every beat, so the sound
            # can't rule a slow answer out. Take the one at a dancing speed.
            # Judge that by the track's own BPM, or drum & bass would drop to half speed when
            # it's pitched up. Without it, go by the first figure this track gave.
            if tag is None:
                if not self._tag or not 0.8 < deck / self._tag < 1.25:
                    self._tag = deck
                tag = self._tag
            options = ([m for m in MULTIPLES if 90 <= tag * m <= FASTEST]
                       or [m for m in MULTIPLES if SLOWEST <= tag * m <= FASTEST])
            # While the fader moves, eight seconds of sound hold many speeds, so none of them
            # can prove the deck wrong.
            if self._was and abs(deck / self._was - 1) > 5e-4:
                self._moving = SECONDS
            self._moving = max(0.0, self._moving - 0.1)
            if coasting:
                options = [1.0]
            elif self._moving and self.multiple in options:
                options = [self.multiple]  # nor is it the time to change our mind
            found = []
            for m in options:
                close = deck * m * np.linspace(1 - NEAR, 1 + NEAR, 7)
                found.append(float(score(close).max()))
            if found:
                top = int(np.argmax([s * (1.3 if m == (self.multiple or 1) else 1)
                                     for s, m in zip(found, options)]))
                # A strong pulse at an unrelated speed, for three seconds, means that deck
                # isn't what we hear. A breakdown has no pulse, and keeps the deck's figure.
                # Measured on real songs: the right tempo scores about as well as the best
                # one found freely, and a wrong one a tenth of it.
                heard = float(score(bpm)[0])
                unlike = heard > 0.12 and found[top] < 0.45 * heard
                if not (unlike and self._moving):
                    self._unlike = min(40, self._unlike + 1) if unlike else max(0, self._unlike - 2)
                if self._unlike >= 30:
                    self._sworn = 0.0
                else:
                    multiple, near = options[top], NEAR
                    bpm = deck * multiple

        # Take a new tempo once it has been preferred for a second. A moving pitch fader
        # changes the deck's figure a little at a time, and that is followed at once.
        now = self.bpm
        if not now or (multiple is not None and (multiple == self.multiple or abs(bpm / now - 1) < 0.06)):
            if not now or abs(bpm / now - 1) > near:
                self.period = 60 / bpm
            self.multiple, self._other = multiple, 0
        elif abs(bpm / now - 1) > near:
            self._other += 1
            if self._other >= (10 if multiple is not None else 20):
                self.period, self.multiple, self._other = 60 / bpm, multiple, 0
                self._sworn = 0.0
        else:
            self._other = 0
            self.multiple = multiple
        if place is not None and self.multiple in (1.0, 2.0):
            place = place * self.multiple % 1.0
        else:
            place = None
        self._place(x, bpm, near, place)

    def _place(self, x: np.ndarray, bpm: float, near: float, place: float | None) -> None:
        """Find where in the beat the hits fall and steer the clock there."""
        step = self.hop / self.sr
        age = (np.arange(len(x))[::-1] * step) + self._owed / self.sr + 0.5 * self.size / self.sr
        weight = np.maximum(x @ np.array([1.0, 0.45, 0.35, 0.0], np.float32), 0) * np.exp(-age / 3.0)
        spot = (-age / self.period) % 1.0 * BINS  # phase of each onset if the beat were now
        low = spot.astype(int) % BINS
        part = spot - np.floor(spot)
        hist = np.bincount(low, weight * (1 - part), BINS) + np.bincount((low + 1) % BINS, weight * part, BINS)
        hist = (hist + 0.6 * (np.roll(hist, 1) + np.roll(hist, -1))) / 2.2
        # Deep sound swells just after a kick, so favour hits that have it behind them
        deep = np.bincount(low, np.maximum(x[:, 3], 0) * np.exp(-age / 3.0), BINS)
        after = np.stack([np.roll(deep, -i) for i in range(BINS * 3 // 8)]).sum(axis=0)
        liked = hist * (0.35 + after / (after.max() + 1e-9))
        turn = 2 * np.pi * np.arange(BINS) / BINS
        led = None if place is None else (place - self.lag / self.period) % 1.0
        # Stay on the beat we have rather than hop to the offbeat over a few bars of bass.
        # Once a deck has agreed with us, hold on harder: LINK can go away mid-song.
        hold = 0.25 + 0.5 * self._sworn if led is None else 0.95
        liked = liked * (1 + hold * np.cos(turn + 2 * np.pi * (self.phase if led is None else led)))
        fit = hist * (0.35 + after / (after.max() + 1e-9))
        peak = int(liked.argmax())
        around = np.arange(peak - 2, peak + 3)
        mass = np.maximum(hist[around % BINS] - np.median(hist), 0)
        centre = float((around * mass).sum() / (mass.sum() + 1e-9)) / BINS
        sure = float((hist[peak] - hist.mean()) / (hist[peak] + hist.mean() + 1e-9))
        sure = min(1.0, max(0.0, (sure - 0.15) / 0.35))
        self.confidence += 0.15 * (sure - self.confidence)

        want = -centre % 1.0  # the phase now, given hits fall at `centre`
        off = (want - self.phase + 0.5) % 1.0 - 0.5
        if led is not None:
            self._follow(place, fit, sure, bpm)
            return
        if self.beats == 0 and self._since > 5:
            self.phase, self._since = want, 0.0
        elif abs(off) < 0.12:
            self._apart = 0
            pull = (0.05 if self._sworn > 0.2 else 0.18) * sure * off
            self._advance(pull) if pull > 0 else self._ease_back(-pull)
            if self._sworn <= 0.2:
                self.period *= 1 - 0.012 * sure * off
            self.period = min(max(self.period, 60 / bpm * (1 - near)), 60 / bpm * (1 + near)) \
                if abs(self.bpm / bpm - 1) < 0.06 else self.period
        elif sure > 0.25 and self._sworn < 0.2:
            self._apart += 1
            if self._apart >= 12:  # over a second of hits somewhere else: we were wrong
                self.phase, self._apart = want, 0
        else:
            self._apart = max(0, self._apart - 1)

    def _follow(self, place: float, fit: np.ndarray, sure: float, bpm: float) -> None:
        """Run at the deck's pace, where the sound says the deck's beats are heard."""
        self.period = 60 / bpm
        if sure > 0.25:
            # The delay is the same all night, so add up the evidence for every possible one
            lags = np.linspace(*LAG, len(self._lags))
            spots = -(place - lags / self.period) % 1.0 * BINS
            self._lags = 0.9985 * self._lags + np.interp(spots, np.arange(BINS + 1), np.append(fit, fit[0])) / fit.max()
            likely = np.exp(-0.5 * np.square((lags - 0.02) / 0.13))  # long delays are rare
            best = np.abs(lags - lags[(self._lags * likely).argmax()]) < 0.012
            weight = self._lags[best] - 0.9 * self._lags[best].min()
            aim = float((lags[best] * weight).sum() / weight.sum())
            # A quiet intro can suggest anything, so lean on the usual delay to begin with
            self._judged += 1
            aim = 0.02 + (aim - 0.02) * min(1.0, self._judged / 250) ** 2
            self.lag += 0.05 * (aim - self.lag)
        led = (place - self.lag / self.period) % 1.0
        self._sworn = min(1.0, self._sworn + 0.05)
        self.confidence = max(self.confidence, 0.9 * self._led)
        off = (led - self.phase + 0.5) % 1.0 - 0.5
        if self._since > 5 or abs(off) > 0.12:
            self._apart += 1
            if self._since > 5 or self._apart >= 3:  # a jump or a loop, not one odd report
                self.phase, self._apart = led, 0
                self._since = min(self._since, 1.0)
        else:
            self._apart = 0
            self._advance(0.3 * off) if off > 0 else self._ease_back(-0.3 * off)

    def _ease_back(self, step: float) -> None:
        self.phase = max(0.0, self.phase - step)
