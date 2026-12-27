"""A snail with its shell turned up to ten. A cream spiral, its coils wider the further out they
are, crawls to and fro along the front of the floor and leaves a wet silver trail that dries up speck
by speck. It swells with the bass under the pads and pulls right in when that goes. The singer pushes
white growth rings out through the coils and two feelers ahead of it.

Just before the drop it tucks into a small dim curl. Then it bursts up a front post and along the top of
the front in solid cream, all in one beat, and draws back into fat turning coils that unwind over the roof
and down the front, every snare another ring. Then the shell gets so big the cube is
inside it: one cream band wound round all four posts, turning. The second drop sends two snails up both
front posts to meet in the middle of the roof.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Turn Up (The Music) - Pola & Bryson Remix", "artist": "Camo & Krooked, Pola & Bryson",
        "bpm": 175, "seconds": 284}
SWATCHES = {"cream": "#ffd49a", "toffee": "#a83c08", "silver": "#8fb4d8", "feeler": "#e8ffd0"}
RIGHT, LEFT = 5, 1  # the front corners on the floor


def setup(cube):
    at = Place(cube)
    p = np.asarray(cube.xyz, np.float32)
    x, up = at.x, at.up
    paths = {}  # from each front foot: 0-1 up the post, 1-2 along the top of the front
    for post, side in ((RIGHT, np.sign(cube.corner_xyz[RIGHT][0])), (LEFT, np.sign(cube.corner_xyz[LEFT][0]))):
        path = np.where(up > 0.87, 1 + (1 - side * x) / 2, np.where(side * x > 0.8, up, 99.0))
        paths[post] = np.where(at.z > 0.8, path, 99.0).astype(np.float32)
    return {
        "paths": paths, "lately": 0.0, "tuck": 0.0, "tucked": 0.0,
        "hero": Hero("voice", 280, 1300), "score": Score(fade=False),
        "p": p, "corner": np.asarray(cube.corner_xyz, np.float32),
        "up": at.up.astype(np.float32), "dry": (at.grain * 0.85 + 0.05).astype(np.float32),
        "band": (2.16 * (1 - at.up) ** 0.7 + at.around).astype(np.float32),
        "glint": (5 * p[:, 0] + 4 * p[:, 2] + 6 * p[:, 1]).astype(np.float32),
        "wet": np.zeros(cube.n, np.float32), "crawl": 0.0, "turn": 0.0, "reach": 0.8,
        "rings": [], "post": RIGHT, "go": 0.0, "beats": 0.0,
        "low": 0.0, "deep": 0.0, "quick": 0.0, "usual": 0.0, "body": 0.0, "full": 1e-3,
        "heard": 0.0, "since": 99.0, "heavy": 0.0, "drops": 0,
    }


def landed(f, m, drive):
    """True as the music slams back in at about twice the loudness with real bass under it."""
    wave, dt = f.audio.wave, f.dt
    if f.discontinuity:
        m.update(low=0.0, deep=0.0, quick=0.0, usual=0.0, body=0.0, heard=0.0, since=99.0, heavy=0.0, drops=0)
    if dt <= 0 or wave is None or len(wave) < 64:
        return False
    mono = np.asarray(wave).mean(axis=1)
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
    low, loud = float(np.sqrt(np.square(spec[6:29]).sum())), float(np.sqrt(np.square(mono).mean()))
    beats = dt / m["score"].span
    m["heard"] += dt
    m["since"] += beats
    m["low"] += (low - m["low"]) * (1 - np.exp(-dt / 0.06))
    m["deep"] += (low - m["deep"]) * (1 - np.exp(-dt / 0.5))
    m["quick"] += (loud - m["quick"]) * (1 - np.exp(-dt / 0.06))
    hit = m["heard"] > 4 and m["since"] > 24 and m["quick"] > 2.1 * m["usual"] and m["low"] > 0.5 * m["quick"]
    m["usual"] += (loud - m["usual"]) * (1 - np.exp(-dt / 3))
    m["body"] += (loud - m["body"]) * (1 - np.exp(-dt / 1.0))
    solid = drive > 0.6 and m["deep"] > 0.85 * m["usual"] and m["body"] > 0.7 * m["full"]
    m["heavy"] = m["heavy"] + beats if solid else max(0.0, m["heavy"] - 2 * beats)
    if not m["drops"] and m["heavy"] > 32:
        hit = True  # mixed in halfway: the bass has been here all along
    if hit:
        m["drops"] += 1
        m["since"], m["body"] = 0.0, max(m["body"], m["quick"])
    m["full"] = max(m["full"] * np.exp(-dt / 200), m["body"], 1e-3)
    return bool(hit)


def tucking(m, beats):
    """0-1, pulling in: the bass that was swelling a moment ago has been taken away, as it is before a drop."""
    m["lately"] = max(m["lately"] * np.exp(-beats / 24), m["deep"])
    gone = m["low"] < 0.35 * m["lately"] and m["lately"] > 0.12 * m["usual"] and m["body"] > 0.5 * m["usual"]
    m["tucked"] = m["tucked"] + beats if gone else 0.0
    goal = 1.0 if 0.5 < m["tucked"] < 14 else 0.0
    m["tuck"] += (goal - m["tuck"]) * (1 - np.exp(-beats / 0.45))
    return float(m["tuck"])


def shell(m, light, centre, reach, gain, hand=1.0, fat=0.65, side=0.0, fill=1.0):
    """A spiral cut by the frame, solid cream bands with solid toffee between. Each coil is wider than the one
    inside it. ``side`` keeps to one half, ``fill`` is how much of the gap is toffee."""
    centre = np.asarray(centre, np.float32)
    q = m["p"] - centre
    r = np.sqrt(np.einsum("ij,ij->i", q, q))
    keep = r < reach
    if side:
        keep &= m["p"][:, 0] * np.float32(side) > 0
    idx = np.flatnonzero(keep)
    if len(idx):
        # Lying along the corner's diagonal, so the three edges are a third of a turn apart
        d = -np.sign(centre + 1e-6) / np.sqrt(3)
        e1 = np.cross(d, (0.0, 1.0, 0.0))
        e1 /= np.linalg.norm(e1)
        flat = q[idx] @ np.stack((np.cross(d, e1), e1), 1).astype(np.float32)
        rr = r[idx]
        coil = (np.float32(4.0) * rr ** np.float32(0.6) - np.arctan2(flat[:, 0], flat[:, 1]) * np.float32(hand / TAU)
                - np.float32(m["turn"] % 1.0)) % 1.0
        rim = np.minimum((np.float32(reach) - rr) * 25, 1) * np.float32(gain)
        on = (coil < fat) * rim
        light[idx, 0] += on * (0.55 + 0.35 * coil / np.float32(fat))
        light[idx, 1] += ((coil >= fat) & (coil < fat + (1 - fat) * fill)) * rim * np.float32(0.6)
        for age in m["rings"]:  # what the singer adds
            power = min(1.0, 1.6 - age / 1.6)
            if power > 0:
                grown = np.clip(1.5 - np.abs(rr - np.float32(0.15 + age * 1.1)) * 10, 0, 1)
                light[idx, 2] += grown * np.maximum(on, np.float32(0.25 * gain)) * np.float32(1.1 * power)
    return r, q, keep


def feelers(light, r, q, keep, ahead, level, gain):
    """Two eyes on stalks, out in front, that shrink back when nobody sings."""
    far = np.float32(0.30 + 0.75 * level)
    front = (q @ np.asarray(ahead, np.float32) > 0.12) & keep
    light[:, 4] += (front & (np.abs(r - far) < 0.07)) * np.float32(gain * (0.35 + 0.85 * level))
    light[:, 3] += (front & (r < far) & (r > 0.12)) * np.float32(gain * 0.12)


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = float(min(1.0, 4 * f.energy))
    if f.discontinuity:
        m.update(rings=[], reach=0.8, go=0.0, lately=0.0, tuck=0.0, tucked=0.0)
        m["wet"][:] = 0
    hit = landed(f, m, s.drive)
    tuck = tucking(m, beats)
    up = m["drops"] > 0 and m["body"] > 0.5 * m["full"]
    m["rings"] = [age + beats / 1.2 for age in m["rings"] if age < 2.5]
    if h.note or hit or (ear.snap and m["go"] > 0.5):
        m["rings"] = m["rings"][-2:] + [0.0]
    if hit:
        m.update(beats=0.0, reach=0.9, post=LEFT if 0.5 < m["crawl"] % 2 < 1.5 else RIGHT)
    m["go"] += ((1.0 if up else 0.0) - m["go"]) * (1 - np.exp(-beats / (0.15 if up else 1.5)))
    if hit:
        m["go"] = 1.0
    go = float(m["go"])
    m["turn"] += beats * (0.07 + go * (0.17 + 0.14 * ear.rumble))
    m["wet"] *= np.float32(np.exp(-beats / 30))
    light = np.zeros((len(rgb), 5), np.float32)  # cream, toffee, ring, silver, feeler

    # --- crawling: to and fro along the front, and the shell swells with the bass
    if go < 0.98:
        m["crawl"] += beats / 48 * (1 - go)
        part = m["crawl"] % 2
        back = part > 1
        part = 2 - part if back else part
        part += 0.05 * np.sin(TAU * part * 2)  # stretch and catch up
        a, b = m["corner"][RIGHT], m["corner"][LEFT]
        swell = float(np.clip((m["deep"] / max(m["usual"], 1e-3) - 0.12) / 0.5, 0, 1))
        grown = 1.0 + 0.2 * min(1.0, m["crawl"] / 2) + 0.95 * min(1.0, 1.6 * swell) + 0.15 * h.held
        grown += (0.42 - grown) * tuck  # a small curl, holding its breath
        m["reach"] += (grown - m["reach"]) * (1 - np.exp(-beats / (2.5 - 2.1 * tuck)))
        gain = (1 - go) * alive * (0.75 + 0.45 * swell) * (1 - 0.6 * tuck)
        r, q, keep = shell(m, light, a + (b - a) * part, m["reach"], gain, -1.0 if back else 1.0)
        feelers(light, r, q, keep | True, (b - a) / (-2.6 if back else 2.6), h.shine, (1 - go) * alive)
        m["wet"][r < 0.22] = 1.0

    # --- turned up
    if go > 0.02:
        m["beats"] += beats
        gain = go * alive * (1.3 + 0.35 * ear.thump)
        two = m["drops"] > 1
        phrase = m["beats"] % 96
        if phrase < 64:  # up a post, then out over the roof, the coils thinner as they spread
            climb = 2
            lift = np.clip(phrase / climb, 0, 1)
            lift = lift * lift * (3 - 2 * lift)
            spread = float(np.clip((phrase - climb) / 4, 0, 1))
            wide = 1.9 + (0.85 if two else 1.35) * spread
            if phrase > 60:  # and draw back in before the next thing
                wide -= 1.3 * (phrase - 60) / 4
            fat = 0.58 - 0.08 * spread + 0.10 * ear.thump
            for post, hand in ((RIGHT, 1), (LEFT, -1)) if two else ((m["post"], 1),):
                foot = m["corner"][post]
                r, q, keep = shell(m, light, foot * np.array([1, 1 - 2 * lift, 1], np.float32), wide, gain, hand, fat,
                                   foot[0] if two else 0.0, 0.85)
                m["wet"][r < 0.22] = 1.0
                feelers(light, r, q, keep, (0, 1, 0) if lift < 1 else (-foot[0] / 1.3, 0, 0), h.shine, gain)
            if phrase < 5:  # the burst: solid cream up the post and along the top, then back into the coils
                for post in (RIGHT, LEFT) if two else (m["post"],):
                    path = m["paths"][post]
                    head = 0.45 + 2.0 * phrase
                    span = 1.2 * min(1.0, (5 - phrase) / 3)
                    solid = (path < head) & (np.abs(path - 1) < span)
                    if two:
                        solid &= path < 1.52
                    light[solid] = (1.4 * alive, 0, 0, 0, 0)
        else:  # the shell round the whole cube, narrow at the top and wide at the floor
            fat = 0.42 + 0.10 * ear.thump
            band = (m["band"] - np.float32(m["turn"] % 1.0)) % 1.0
            on = ((band < fat) & (m["up"] < 0.25 + 0.85 * min(1.0, (phrase - 64) / 4))) * np.float32(gain)
            light[:, 0] += on * 0.75
            light[:, 1] += ((band >= fat) & (band < fat + 0.2) & (m["up"] < 0.25 + 0.85 * min(1.0, (phrase - 64) / 4))
                            ) * np.float32(0.6 * gain)
            for age in m["rings"]:
                light[:, 2] += on * np.clip(1.5 - np.abs(m["up"] - np.float32(age / 1.8)) * 14, 0, 1)

    # --- the trail, drying speck by speck
    left = np.flatnonzero(m["wet"] > m["dry"])
    if len(left):
        shine = 0.55 + 0.45 * np.sin(m["glint"][left] - np.float32(0.5 * f.t % TAU))
        light[left, 3] += m["wet"][left] * (0.18 + 0.42 * shine) * np.float32(alive * (1 - 0.35 * go))
    paint = np.stack([c["cream"], c["toffee"], c["cream"] * 0.7 + 0.3, c["silver"], c["feeler"]]).astype(np.float32)
    rgb += light @ paint
