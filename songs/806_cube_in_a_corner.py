"""A cube in a corner. One tiny copy of the frame, no bigger than a corner piece, plays its own little jade show in
the dark and hops from corner to corner along the front with the melody. When the drums come there are four, and
every beat swaps their sizes: two swell to nearly half an edge while two shrink to a hand. Before the drop only the
tiny one is left. The drop swaps the scales for good: it bursts out of its corner to the size of the whole cube, and
another starts up where it was, and another, each doubling as it goes, an endless zoom that lurches on every kick.
Snares flash the violet copies nested between them. The second drop zooms out of two corners and they meet.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Miniatures", "artist": "Noisia", "bpm": 172.0, "seconds": 173}
SWATCHES = {"jade": "#00d25a", "deep": "#00461e", "violet": "#7d1eff", "china": "#f0ffe6"}
FRONT = (1, 3, 7, 5)  # the crowd's corners: low left, high left, high right, low right


def setup(cube):
    g = Place(cube)
    xyz = np.stack((g.x, g.y, g.z), 1).astype(np.float32)
    signs = np.sign(cube.corner_xyz).astype(np.float32)
    off = np.abs(xyz[:, None] - signs[None]) / 2  # to each corner along each axis, 1 is an edge
    walk = off.sum(axis=2)  # 0 in the corner, 3 in the opposite one
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "xyz": xyz, "signs": signs,
            "near": g.near, "box": off.max(axis=2)[np.arange(cube.n), g.near],
            "octave": np.log2(walk + 0.12).astype(np.float32),
            "depth": np.where(g.z > 0.8, 1.0, np.where(g.z > -0.8, 0.8, 0.12)).astype(np.float32),
            "size": np.zeros(8), "goal": np.zeros(8), "beat": 0, "at": 3, "pos": signs[FRONT[3]].copy(), "blink": 0.0,
            "zoom": 0.0, "burst": 9.0, "big": False, "storm": 0.0, "inner": 0.0, "crack": 0.0, "home": 3}


def nest(octave, zoom, duty):
    """Copies inside copies: each band is one cube's skin, twice as big as the one inside it."""
    inside = (zoom - octave) % 1.0  # 0 at the leading edge
    return (inside < duty).astype(np.float32), (inside < 0.09).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["big"], st["storm"], st["burst"] = False, 0.0, 9.0
        st["size"][:] = 0
    live = min(1.0, 3 * f.energy)
    drive = s.drive
    st["blink"] *= np.exp(-beats / 0.6)
    st["crack"] = 1.0 if ear.snap else st["crack"] * np.exp(-beats / 0.45)
    st["inner"] = (st["inner"] + beats * 0.5) % 1.0

    # Big from the drop on, small again for the eight bars that lead to the next one
    if s.drop:
        st["big"], st["storm"], st["burst"] = True, 1.0, 0.0
        st["zoom"], st["home"] = -0.5, st["at"] - s.scene
    elif s.togo < 32 or s.storm < 0.25:
        st["big"] = False
    elif s.storm > 0.7:
        st["big"] = True
    st["storm"] += (st["big"] - st["storm"]) * (1 - np.exp(-beats / 0.8))
    storm = st["storm"] if st["storm"] > 0.02 else 0.0
    st["burst"] += beats

    if storm > 0:
        # --- the endless zoom. It lurches on the kick, and the first copy bursts out in a beat
        rate = 0.16 + 0.75 * ear.thump * drive + 6.0 * np.exp(-st["burst"] / 0.35)
        st["zoom"] += beats * rate * (-1 if f.reverse else 1)
        out = 1 if s.scene % 4 != 3 else -1  # every fourth scene it falls back into its corner
        home = FRONT[(st["home"] + s.scene) % 4]
        octave = st["octave"][:, home]
        duty = 0.36 + 0.20 * ear.rumble + 0.45 * np.exp(-st["burst"] / 2.5)  # nearly solid as it bursts, then it splits
        zoom = st["zoom"] * out
        body, lip = nest(octave, zoom, duty)
        violet = nest(octave, zoom + 0.42, 0.20)[0] * st["crack"]
        if s.drops % 2 == 0 or s.scene % 4 == 2:  # out of the opposite front corner as well
            other = st["octave"][:, FRONT[(st["home"] + s.scene + 2) % 4]]
            body2, lip2 = nest(other, zoom + 0.25, duty * 0.8)
            meet = body * body2
            violet = np.maximum(violet, body2 * (0.55 + 0.45 * ear.thump) * (1 - body))
            lip = np.maximum(np.maximum(lip, lip2 * 0.7), meet * 0.8)
        if st["burst"] < 3:  # nothing is lit yet where the first copy hasn't reached
            reach = np.clip((st["zoom"] - octave) * 12, 0, 1)
            body, lip, violet = body * reach, lip * reach, violet * reach
        amount = storm * live * st["depth"]
        body = body * (1 - lip) * (0.55 + 0.45 * ear.thump)
        rgb += c["jade"] * (body * amount)[:, None]
        rgb += c["violet"] * (violet * (1 - lip) * amount)[:, None]
        rgb += c["china"] * (lip * amount * (0.55 + 0.35 * ear.thump))[:, None]

    small = 1 - storm
    if small > 0.02:
        # --- four miniatures on the crowd's corners, swapping sizes on the beat
        if ear.beat:
            st["beat"] += 1
        squeeze = min(1.0, s.togo / 8)
        for i, k in enumerate(FRONT):
            pair = (i // 2 if (s.opened // 32) % 2 else i % 2)  # diagonal pairs, then side against side
            large = pair == st["beat"] % 2
            st["goal"][k] = (0.46 if large else 0.15) * squeeze * min(1.0, 1.6 * drive)
        for k in (0, 2, 4, 6):  # the back ones only answer the snare
            st["goal"][k] = 0.24 * st["crack"] * drive * squeeze
        st["size"] += (st["goal"] - st["size"]) * (1 - np.exp(-beats / 0.13))
        size = st["size"][st["near"]].astype(np.float32) * (1 + 0.10 * ear.thump)
        box = st["box"]
        inside = (box < size) * (size > 0.05)
        skin = (np.abs(box - size) < 0.018) * (size > 0.05)
        share = box / np.maximum(size, 0.05)
        ring = np.abs(share - st["inner"]) < 0.13  # each plays its own little show inside
        amount = small * live * st["depth"]
        slim = inside * (1 - skin)
        rgb += c["jade"] * (slim * (0.30 + 0.40 * ear.thump + 0.45 * ring) * amount)[:, None]
        rgb += c["violet"] * (slim * (share < 0.62) * st["crack"] * 0.9 * amount)[:, None]
        rgb += c["china"] * (skin * 0.85 * amount)[:, None]
    rgb *= s.light

    # --- the one tiny copy. It hops along the front, a corner for each note, and lasts until the drop
    if h.note and h.since == 0.0 and np.abs(st["pos"] - st["signs"][FRONT[st["at"]]]).max() < 0.25:
        st["at"] = (st["at"] + (1 if h.pitch > 0.35 else -1)) % 4
        st["blink"] = 1.0
    st["pos"] += (st["signs"][FRONT[st["at"]]] - st["pos"]) * (1 - np.exp(-beats / 0.28))
    alone = max(1 - 1.4 * drive, 0.0, 1 - s.togo / 6 if s.togo < 6 else 0.0) * small
    if alone > 0.02:
        gap = np.abs(st["xyz"] - st["pos"]).max(axis=1) / 2
        twin = np.abs(st["xyz"] - st["pos"] * np.array([-1, -1, 1], np.float32)).max(axis=1) / 2  # its reflection
        r = 0.17 + 0.05 * h.level
        tiny = gap < r
        shell = np.abs(gap - r) < 0.02
        turn = np.abs(gap / r - st["inner"]) < 0.22
        # A faint ghost of the big cube it's a copy of: the same show, seen across the front
        ghost = (st["xyz"][:, 2] > 0.8) * (np.abs(np.abs(st["xyz"][:, :2] - st["pos"][:2]).max(axis=1) / 2 - st["inner"]) < 0.10)
        show = alone * min(1.0, 6 * f.energy) * max(s.hero_light, 0.5 if s.togo < 1 else 0.0)
        rgb *= 1 - (0.9 * alone * tiny)[:, None]
        rgb += c["jade"] * (tiny * (0.45 + 0.4 * turn + 0.4 * st["blink"]) * show)[:, None]
        rgb += c["china"] * (shell * (0.7 + 0.3 * st["blink"]) * show)[:, None]
        rgb += c["jade"] * (ghost * (1 - tiny) * 0.6 * show * min(1.0, s.togo / 8))[:, None]
        rgb += c["violet"] * ((twin < r) * (0.5 + 0.5 * (np.abs(twin / r - st["inner"]) < 0.25)) * show * min(1.0, s.togo / 8))[:, None]
        rgb += c["china"] * ((np.abs(twin - r) < 0.02) * 0.6 * show * min(1.0, s.togo / 8))[:, None]
