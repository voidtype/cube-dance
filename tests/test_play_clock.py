"""The deck display must glide even when Wi-Fi delivers positions in clumps."""
from dataclasses import replace
import random

import pytest

from cube_dance.dj_link_udp import (
    BeatPacket, CdjStatusPacket, LinkStateStore, PITCH_NEUTRAL, PLAY_STATE_1_PAUSED, PLAY_STATE_1_PLAYING,
    PrecisePositionPacket,
)

BEAT = 60 / 174


def status(playing=True):
    return CdjStatusPacket(
        3, "CDJ", 3, 3, 1, 101, 1, "1", PLAY_STATE_1_PLAYING if playing else PLAY_STATE_1_PAUSED, 0, 9, 0,
        playing, True, True, False, False, PITCH_NEUTRAL, 174., 174., None, 1, 0, 1)


def position(ms, pitch=0.):
    return PrecisePositionPacket(3, "CDJ", 600_000, round(ms), pitch, 174.)


def beat(number):
    return BeatPacket(3, "CDJ", round(BEAT * 1000), 0, PITCH_NEUTRAL, 174., 174., number % 4 + 1)


def clumped(t, held, rng):
    """Arrival time when the network releases packets only now and then."""
    return next(h for h in held if h >= t) + rng.uniform(0, .003)


def releases(rng, end, wifi=True):
    out, t = [], 0.
    while t < end + 2:
        t += rng.uniform(.1, .8) if wifi else .001
        out.append(t)
    return out


def play(track, end=12., wifi=True, seed=1):
    """Feed one deck and sample the display at 60 Hz: (time, shown, phase, beat)."""
    rng = random.Random(seed)
    held = releases(rng, end, wifi)
    sent = [(i * .029, position(track(i * .029))) for i in range(int(end / .029))]
    sent += [(i * BEAT, beat(i)) for i in range(1, int(end / BEAT))]
    events, last = [(i * .2, status()) for i in range(int(end / .2))], 0.
    for at, packet in sorted(sent, key=lambda e: e[0]):
        last = max(last, clumped(at, held, rng))  # packets keep their order
        events.append((last, packet))
    events.sort(key=lambda e: e[0])
    store, shown, n = LinkStateStore(), [], 0
    for frame in range(int(end * 60)):
        now = frame / 60
        while n < len(events) and events[n][0] <= now:
            store.apply(events[n][1], now=events[n][0])
            n += 1
        if store._players and (p := store._players[3]).live_time_ms(now) is not None:
            shown.append((now, p.live_time_ms(now), p.live_beat_phase(now), p.live_beat_within_bar(now), p.transport_revision))
    return shown


@pytest.mark.parametrize("seed", range(8))
def test_playhead_glides_through_wifi_clumps(seed):
    shown = [s for s in play(lambda t: 10_000 + t * 1000, seed=seed) if s[0] > 3]
    steps = [b[1] - a[1] for a, b in zip(shown, shown[1:])]
    assert min(steps) >= 10 and max(steps) <= 24  # an even frame is 16.7 ms
    assert max(abs(s[1] - 10_000 - s[0] * 1000) for s in shown) < 45


@pytest.mark.parametrize("seed", range(4))
def test_beats_keep_time_through_wifi_clumps(seed):
    for now, _, phase, number, _ in play(lambda t: t * 1000, seed=seed):
        if now > 3:
            true = now / BEAT
            assert abs((phase - true + .5) % 1 - .5) < .15
            if .15 < true % 1 < .85:
                assert number == int(true) % 4 + 1


@pytest.mark.parametrize("jump", [-60_000, -5_000, -345, 345, 5_000])
def test_a_seek_or_loop_shows_at_once_on_a_wired_network(jump):
    def track(t):
        return 100_000 + t * 1000 + (jump if t >= 6 else 0)

    for now, shown, *_ in play(track, wifi=False):
        if 1 < now < 6 or now > 6.1:
            assert shown == pytest.approx(track(now), abs=10)


@pytest.mark.parametrize("jump", [-60_000, -500, 5_000])
def test_a_seek_on_wifi_settles_and_stays(jump):
    def track(t):
        return 100_000 + t * 1000 + (jump if t >= 6 else 0)

    for now, shown, *_ in play(track, wifi=True):
        if now > 9:
            assert shown == pytest.approx(track(now), abs=45)


def test_pitch_changes_do_not_move_the_playhead():
    store = LinkStateStore()
    at = 50_000.
    for i in range(300):
        now, pitch = 1 + i * .03, 6. if i >= 150 else 0.
        store.apply(status(), now=now)
        store.apply(position(at, pitch), now=now)
        assert store._players[3].live_time_ms(now) == pytest.approx(at, abs=3)
        at += 30 * (1 + pitch / 100)


def test_pause_holds_still_and_play_resumes_from_there():
    store = LinkStateStore()
    store.apply(status(), now=0.)
    store.apply(position(10_000), now=0.)
    store.apply(status(False), now=1.)
    store.apply(position(11_000), now=1.)
    store.apply(position(11_000), now=2.5)
    assert store._players[3].live_time_ms(3.) == 11_000
    store.apply(status(), now=3.)
    assert store._players[3].live_time_ms(3.5) == 11_500


def revisions(track, **kwargs):
    return [s[4] for s in play(track, **kwargs)]


@pytest.mark.parametrize("seed", range(8))
def test_revision_ignores_wifi_clumps(seed):
    assert len(set(revisions(lambda t: 10_000 + t * 1000, seed=seed))) == 1


@pytest.mark.parametrize("wifi", [True, False])
@pytest.mark.parametrize("jump", [-60_000, -500, 5_000])
@pytest.mark.parametrize("seed", range(6))
def test_revision_goes_up_once_for_a_seek(jump, wifi, seed):
    seen = revisions(lambda t: 100_000 + t * 1000 + (jump if t >= 6 else 0), wifi=wifi, seed=seed)
    assert seen[-1] - seen[0] == 1


def test_revision_goes_up_for_each_loop_play_and_reload():
    seen = revisions(lambda t: 100_000 + (t % 1.379) * 1000, wifi=False)
    assert seen[-1] - seen[0] == int(12 / 1.379)
    store = LinkStateStore()
    empty = replace(status(False), rekordbox_id=0, track_source_slot=0, track_source_player=0)
    numbers = [store.apply(p, now=1 + i * .2).transport_revision for i, p in enumerate(
        [status(), status(), status(False), status(False), status(), empty, status(False)])]
    assert numbers == [1, 1, 1, 1, 2, 3, 4]
