from types import SimpleNamespace

import numpy as np
import pytest

from cube_dance import songkit as kit
from cube_dance.hardware.model import build_hardware_model
from cube_dance.program import Cube
from cube_dance.songcheck import check

CUBE = Cube(build_hardware_model())


def test_solids_are_negative_inside_and_measure_metres():
    p = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [2, 0, 0]], np.float32)
    assert np.allclose(kit.ball(p, 0.5), [-0.5, 0.5, 0.5, 1.5])
    assert np.allclose(kit.slab(p, 0.1), [-0.1, 0.9, -0.1, -0.1])
    assert np.allclose(kit.box(p, 0.5, 0.5, 0.5), [-0.5, 0.5, 0.5, 1.5])
    assert np.allclose(kit.tube(p, 0.5), [-0.5, -0.5, 0.5, 1.5])
    assert np.allclose(kit.donut(p, 1.0, 0.2)[2:], [-0.2, 0.8])
    assert kit.cone(p)[1] < 0 < kit.cone(p)[2]
    assert np.allclose(kit.inside(np.array([-1, 0, 1])), [1, 0.5, 0])
    assert np.allclose(kit.skin(np.array([-1, 0, 1])), [0, 1, 0])


def test_turning_a_solid_keeps_distances():
    p = kit.turned(CUBE.xyz, 0.4, 1.1, -0.7, at=(0.2, -0.3, 0.5))
    assert np.allclose(np.linalg.norm(p, axis=1), np.linalg.norm(CUBE.xyz - [0.2, -0.3, 0.5], axis=1), atol=1e-4)
    # A quarter turn forwards stands the sheet on its side.
    side = kit.turned(np.array([[0, 0, 1.0]]), pitch=np.pi / 2)
    assert abs(side[0, 1]) == pytest.approx(1.0, abs=1e-6)


def test_walkers_stay_on_the_frame_and_light_only_their_spot():
    dots = kit.Walkers(CUBE, 5)
    for _ in range(300):
        before = dots.at
        dots.move(0.03)
        assert (np.linalg.norm(dots.at - before, axis=1) < 0.2).all()
        # On an edge, at least two of the three coordinates are those of a corner.
        assert (np.isclose(abs(dots.at), abs(dots.corner[0]), atol=1e-6).sum(axis=1) >= 2).all()
    light = dots.light(0.2)
    far = np.linalg.norm(CUBE.xyz[:, None] - dots.at[None], axis=2) > 0.2
    assert light.shape == (CUBE.n, 5) and light.max() > 0.9
    assert (light[far] == 0).all()
    assert dots.light(np.linspace(0.05, 0.4, 5)).shape == light.shape


PROGRAM = '''API = 1
SONG = {"title": "Test", "bpm": 128}
def render(f, rgb): rgb += %s
'''


@pytest.mark.parametrize("code, error", [
    ("f.audio.bass", ""), ("0", "never lights up"), ("nothing", "nothing"),
])
def test_songcheck_finds_programs_that_fail(tmp_path, code, error):
    file = tmp_path / "test.py"
    file.write_text(PROGRAM % code, encoding="utf-8")
    found = check(file, seconds=2.0)["error"]
    assert (error in found) if error else found == ""


def _drops(parts, phrases=None, light=None):
    """Seconds where Score lands a drop, 120 bpm, and the light at each frame in ``light``. ``parts``: (seconds, drive, ear hears a drop as it starts)."""
    score, landed = kit.Score(), []
    starts, t = [], 0.0
    for seconds, drive, hit in parts:
        starts.append((t, drive, hit))
        t += seconds
    heard = SimpleNamespace(hear=lambda f: ear)
    score.ear = heard
    for i in range(int(t * 60)):
        now = i / 60
        began, drive, hit = [s for s in starts if s[0] <= now][-1]
        beat = i % 30 == 0
        ear = SimpleNamespace(drive=drive, beat=beat and drive > 0.4, thump=drive, rumble=drive, beats=i // 30,
                              drop=hit and now - began < 1 / 60)
        track = None
        if phrases:
            kind = [k for s, k in phrases if s <= now][-1]
            nxt = next(((s, k) for s, k in phrases if s > now), None)
            track = SimpleNamespace(phrase=SimpleNamespace(kind=kind), next_phrase=nxt and SimpleNamespace(kind=nxt[1]),
                                    next_phrase_in=nxt and nxt[0] - now)
        score.follow(SimpleNamespace(audio=SimpleNamespace(bpm=120, beat=i % 30 / 30), dt=1 / 60, energy=0.5,
                                     discontinuity=False, track=track))
        if light is not None:
            light.append(score.light)
        if score.drop:
            landed.append(round(now, 1))
    return landed


def test_a_thin_patch_in_a_chorus_is_not_another_drop():
    chorus = [(0, "verse"), (16, "chorus")]
    assert _drops([(36, 1, False), (8, 0.2, False), (20, 1, False)], chorus) == [16.0]
    # but the bass slamming back in is one
    assert _drops([(36, 1, False), (8, 0.2, False), (20, 1, True)], chorus) == [16.0, 44.0]
    # and without a deck, a steady beat after a breakdown still counts
    assert len(_drops([(36, 1, False), (8, 0.2, False), (20, 1, False)])) >= 1


def test_the_beat_before_a_chorus_goes_dark_even_without_a_breakdown():
    light = []
    assert _drops([(40, 1, False)], [(0, "verse"), (16, "chorus"), (28, "verse"), (32, "chorus")], light) == [16.0, 32.0]
    assert light[15 * 60] > 0.95 and light[int(15.95 * 60)] < 0.15 and light[int(16.1 * 60)] > 0.9
    assert min(light[17 * 60:31 * 60]) > 0.95


def _deck(moves, phrases, quiet=(), lost=(0, 0), seen=None):
    """Play a deck that jumps about: ``moves`` are (from, to) places in the song, None a second of silence.

    Returns where in the song each drop landed. 120 bpm, and no drums in ``quiet`` (from, to). No deck data in ``lost``.
    """
    score, landed, i = kit.Score(), [], 0
    score.ear = SimpleNamespace(hear=lambda f: ear)
    for move in moves:
        a, b = move or (None, None)
        for k in range(int(round(((b - a) if move else 1) * 60))):
            at = a + k / 60 if move else moves[0][0]
            full = float(bool(move) and not any(s <= at < e for s, e in quiet))
            n = int(round(at * 60)) if move else 0
            ear = SimpleNamespace(drive=full, beat=bool(full) and n % 30 == 0, thump=full, rumble=full, beats=i // 30, drop=False)
            track = None
            if move and not lost[0] <= at < lost[1]:
                kind = [x for s, x in phrases if s <= at][-1]
                nxt = next(((s, x) for s, x in phrases if s > at), None)
                track = SimpleNamespace(elapsed=at, phrase=SimpleNamespace(kind=kind),
                                        next_phrase=nxt and SimpleNamespace(kind=nxt[1]), next_phrase_in=nxt and nxt[0] - at)
            score.follow(SimpleNamespace(audio=SimpleNamespace(bpm=120, beat=n % 30 / 30), dt=1 / 60,
                                         energy=0.5 if move else 0.0, discontinuity=False, track=track))
            if score.drop:
                landed.append(round(at, 1))
            if seen is not None:
                seen.append((score.light, score.hero_light, score.togo))
            i += 1
    return landed


@pytest.mark.parametrize("quiet", [(), ((20, 40),)])
def test_a_loop_before_the_drop_holds_it_back(quiet):
    song = [(0, "verse"), (40, "chorus"), (80, "verse")]
    assert _deck([(0, 60)], song, quiet) == [40.0]
    held = _deck([(0, 40), (36, 40), (36, 40), (36, 40), (36, 60)], song, quiet)
    assert 40.0 <= held[-1] <= 40.15  # a moment to be sure the deck has left the loop
    assert len(held) == 1


def test_stopping_during_the_fade_is_not_the_drop():
    song, quiet = [(0, "verse"), (40, "chorus"), (80, "verse")], ((20, 40),)
    assert _deck([(0, 39), None, None, (39, 60)], song, quiet) == [40.0]
    assert _deck([(0, 39), (24, 60)], song, quiet) == [40.0]  # cued back to the breakdown


def test_a_song_brought_in_at_its_chorus_opens_with_the_drop():
    song = [(0, "verse"), (40, "chorus"), (80, "verse"), (96, "chorus")]
    assert _deck([(50, 100)], song)[0] < 51
    assert _deck([(77, 100)], song) == [96.0]  # but not for the last bars of one


def test_a_bouncy_beat_is_not_taken_for_a_breakdown():
    score, i = kit.Score(), 0
    score.ear = SimpleNamespace(hear=lambda f: ear)

    def play(seconds, drive):
        nonlocal ear, i
        for _ in range(int(seconds * 60)):
            level = drive(i)
            ear = SimpleNamespace(drive=level, beat=i % 30 == 0, thump=level, rumble=level, beats=i // 30, drop=False)
            score.follow(SimpleNamespace(audio=SimpleNamespace(bpm=120, beat=i % 30 / 30), dt=1 / 60, energy=0.5,
                                         discontinuity=False, track=None))
            i += 1
        return score.drive

    ear = None
    dips = lambda i: 0.7 if i % 30 > 24 else 1.0  # thins out a little before every beat
    play(20, dips)
    play(0.2, lambda i: 0.2)  # one gap in the beat
    assert play(8, dips) > 0.5
    assert play(8, lambda i: 0.1) < 0.1  # a real breakdown still counts


def test_losing_the_deck_just_before_a_chorus_does_not_bring_the_drop_forward():
    song, quiet = [(0, "verse"), (40, "chorus"), (80, "verse")], ((20, 36),)
    assert _deck([(0, 60)], song, quiet) == [40.0]
    assert _deck([(0, 60)], song, quiet, lost=(35, 60)) == [40.0]
    assert _deck([(0, 60)], song, quiet, lost=(35, 36.5)) == [40.0]


@pytest.mark.parametrize("quiet", [(), ((20, 40),)])
@pytest.mark.parametrize("beats", [0.25, 0.5, 1, 2, 4])
def test_a_loop_held_just_before_the_drop_keeps_the_lights_on(quiet, beats):
    song, back = [(0, "verse"), (40, "chorus"), (80, "verse")], 40 - beats / 2
    before, held, after = [], [], []
    _deck([(0, 40)], song, quiet, seen=before)
    assert min(x[0] for x in before[-20:]) < 0.2  # played straight, it goes dark
    loops = [(0, 40)] + [(back, 40)] * int(48 / beats)
    _deck(loops, song, quiet, seen=held)
    tail = held[len(before) + 120:]
    assert min(x[0] for x in tail) > 0.5 and min(x[1] for x in tail) > 0.9 and min(x[2] for x in tail) == 8.0
    landed = _deck(loops + [(back - 4, 60)], song, quiet, seen=after)  # let go from further back
    assert len(landed) == 1 and 40.0 <= landed[0] <= 40.15
    assert after[-20 * 60 - 20][2] < 1  # the countdown is back for the last beat
    if quiet:
        assert min(x[0] for x in after[-20 * 60 - 30:-20 * 60]) < 0.2  # and out of a breakdown it goes dark first


@pytest.mark.parametrize("bass, landed", [(0.5, [24.0, 80.0]), (0.13, [40.0, 80.0])])
def test_a_drop_the_deck_has_marked_late_lands_when_the_bass_does(bass, landed):
    """A breakdown, then the drop a phrase before the chorus in the analysis. A return that's no heavier waits for the chorus."""
    phrases = [(0, "intro"), (16, "down"), (24, "up"), (40, "chorus"), (56, "down"), (80, "chorus"), (100, "end")]
    score, seen = kit.Score(), []
    ear = None
    score.ear = SimpleNamespace(hear=lambda f: ear)
    tone = np.sin(np.arange(96) / 96 * np.pi)[:, None]
    for i in range(90 * 60):
        now, beat = i / 60, i % 30 == 0
        k = max(j for j, (s, _) in enumerate(phrases) if s <= now)
        calm = phrases[k][1] == "down"
        ear = SimpleNamespace(drive=0.1 if calm else 1.0, beat=beat and not calm, thump=0.0 if calm else 1.0,
                              rumble=0.0 if calm else 1.0, beats=i // 30, drop=False)
        loud = 0.01 if calm else 0.12 if now < 24 else bass if now < 40 else 0.5
        track = SimpleNamespace(id="song", elapsed=now, phrase=SimpleNamespace(kind=phrases[k][1], time=phrases[k][0]),
                                next_phrase=SimpleNamespace(kind=phrases[k + 1][1]), next_phrase_in=phrases[k + 1][0] - now)
        score.follow(SimpleNamespace(audio=SimpleNamespace(bpm=120, beat=i % 30 / 30, wave=tone * loud), dt=1 / 60,
                                     energy=0.5, discontinuity=False, track=track))
        if score.drop:
            seen.append(now)
    assert seen == pytest.approx(landed, abs=0.3)
