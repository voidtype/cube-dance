"""A snail with its shell turned up to ten. A cream spiral, its coils wider the further out they
are, crawls along the floor from one corner and leaves a wet silver trail that dries up speck by
speck. The singer pushes a white growth ring out through the coils and two feelers ahead of it.

The drop slides the whole shell smoothly up a post, and at the top it unwinds right across the
roof. Then the shell gets so big the cube is inside it: one cream band wound round all four posts,
turning. The second drop sends two snails up opposite posts to meet on the roof.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Turn Up (The Music) - Pola & Bryson Remix", "artist": "Camo & Krooked, Pola & Bryson",
        "bpm": 175, "seconds": 284}
SWATCHES = {"cream": "#ffd49a", "toffee": "#a83c08", "silver": "#8fb4d8", "feeler": "#e8ffd0"}
WALK = (5, 1, 0, 4)  # the floor, corner by corner


def setup(cube):
    return {
        "hero": Hero("voice", 280, 1300), "score": Score(fade=False), "at": Place(cube),
        "p": np.asarray(cube.xyz, np.float32), "corner": np.asarray(cube.corner_xyz, np.float32),
        "wet": np.zeros(cube.n, np.float32), "crawl": 0.0, "turn": 0.0, "reach": 0.25,
        "rings": [], "post": 5, "go": 0.0, "beats": 0.0,
        "low": 0.0, "hole": 0.0, "usual": 0.0, "top": 0.0, "heard": 0.0, "drops": 0, "since": 99.0,
        "body": 0.0, "heavy": 0.0, "slam": 0.0,
    }


def landed(f, m, need=2.5):
    """True as the bass slams back in after a hole. Nothing else about a drop is this sharp."""
    wave, dt = f.audio.wave, f.dt
    if f.discontinuity:
        m.update(low=0.0, hole=0.0, usual=0.0, heard=0.0, drops=0, since=99.0,
                 body=0.0, heavy=0.0, slam=0.0)
    if dt <= 0 or wave is None or len(wave) < 64:
        return False
    mono = np.asarray(wave).mean(axis=1)
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
    now, loud = float(np.sqrt(np.square(spec[6:29]).sum())), float(np.sqrt(np.square(mono).mean()))
    m["heard"] += dt
    m["since"] += dt / f.state["score"].span
    m["low"] += (now - m["low"]) * (1 - np.exp(-dt / 0.03))
    low = m["low"]
    hit = (m["heard"] > 4 and m["since"] > 24 and m["hole"] < 0.3 * low and low > 0.6 * m["top"]
           and loud > 1.3 * m["usual"] and low > need * m["usual"])
    m["hole"] += (low - m["hole"]) * (1 - np.exp(-dt / 0.45))
    m["usual"] += (loud - m["usual"]) * (1 - np.exp(-dt / 4))
    m["top"] = max(m["top"] * np.exp(-dt / 200), low)
    m["body"] += (low - m["body"]) * (1 - np.exp(-dt / 0.6))
    m["heavy"] = m["heavy"] + dt / f.state["score"].span if m["body"] > 0.55 * m["usual"] else 0.0
    if hit:
        m["drops"] += 1
        m["since"], m["slam"] = 0.0, low
    elif 3 < m["since"] < 14 and m["body"] < 0.35 * m["slam"]:
        m["drops"] -= 1  # one boom in a quiet stretch, not the drop
        m["since"], m["slam"] = 99.0, 0.0
    elif not m["drops"] and m["heavy"] > 16:
        m["drops"], m["since"], hit = 1, 0.0, True  # mixed in halfway: the bass has been here all along
        m["slam"] = 0.0
    return bool(hit)


def shell(f, rgb, m, centre, axis, reach, gain, hand=1.0, fat=0.52):
    """A spiral cut by the frame. Each coil is wider than the one inside it."""
    c, q = f.colour, m["p"] - np.asarray(centre, np.float32)
    r = np.sqrt(np.square(q).sum(axis=1))
    if axis == "up":
        angle = np.arctan2(q[:, 2], q[:, 0])
    else:  # lying along the corner's diagonal, so the three edges are a third of a turn apart
        d = -np.sign(centre) / np.sqrt(3)
        e1 = np.cross(d, (0.0, 1.0, 0.0))
        e1 /= np.linalg.norm(e1)
        angle = np.arctan2(q @ np.cross(d, e1).astype(np.float32), q @ e1.astype(np.float32))
    coil = (6.3 * r**0.6 - hand * angle / TAU - m["turn"]) % 1.0
    on = (coil < fat) * np.clip((reach - r) * 25, 0, 1) * gain
    lip = np.clip(1 - np.abs(coil - fat + 0.06) / 0.07, 0, 1)
    shade = np.clip(coil / fat, 0, 1)[:, None]
    rgb += (c["toffee"] * (0.45 * (1 - shade)) + c["cream"] * (0.62 * shade**2)) * on[:, None]
    rgb += c["cream"] * (0.45 * lip * on)[:, None]
    for ring in m["rings"]:  # what the singer adds
        grown = np.clip(1.5 - np.abs(r - 0.15 - ring[0] * 1.1) / 0.10, 0, 1) * np.clip(1.6 - ring[0] / 1.6, 0, 1)
        rgb += (c["cream"] * 0.7 + 0.3) * (grown * np.maximum(on, 0.25 * gain * (r < reach)) * 1.1)[:, None]
    return r, q


def feelers(f, rgb, m, r, q, ahead, level, gain):
    """Two eyes on stalks, out in front, that shrink back when nobody sings."""
    far = 0.30 + 0.75 * level
    front = (q @ np.asarray(ahead, np.float32) > 0.12) * gain
    rgb += f.colour["feeler"] * (front * (np.abs(r - far) < 0.055) * (0.35 + 0.75 * level))[:, None]
    rgb += f.colour["silver"] * (front * (r < far) * (r > 0.12) * 0.12)[:, None]


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, p, beats = s.ear, m["p"], dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m.update(rings=[], reach=0.25, go=0.0)
        m["wet"][:] = 0
    if h.note:
        m["rings"] = m["rings"][-2:] + [[0.0]]
    for ring in m["rings"]:
        ring[0] += beats / 1.2
    m["rings"] = [ring for ring in m["rings"] if ring[0] < 2.6]
    if landed(f, m):
        m["rings"].append([0.0])
        m.update(beats=0.0, reach=0.9, post=WALK[int(m["crawl"] + 0.5) % 4])
    up = m["drops"] > 0 and s.drive > 0.45
    m["go"] += ((1.0 if up else 0.0) - m["go"]) * (1 - np.exp(-beats / (0.15 if up else 1.5)))
    go = m["go"]
    m["turn"] += beats * (0.055 + go * (0.17 + 0.12 * ear.rumble))
    m["wet"] *= np.exp(-beats / 30)

    # --- crawling: along the floor, a side every 32 beats, and the shell grows as it goes
    if go < 0.98:
        m["crawl"] += beats / 32 * (1 - go)
        k = int(m["crawl"])
        part = m["crawl"] - k
        part = part + 0.10 * np.sin(TAU * part * 2) / 2  # stretch and catch up
        a, b = m["corner"][WALK[k % 4]], m["corner"][WALK[(k + 1) % 4]]
        body = a + (b - a) * part
        grown = 0.50 + 0.35 * min(1.0, m["crawl"] / 3) + 0.25 * h.held
        m["reach"] += (grown - m["reach"]) * (1 - np.exp(-beats / 4))
        r, q = shell(f, rgb, m, body, "corner", m["reach"], (1 - go) * alive)
        feelers(f, rgb, m, r, q, (b - a) / 2.6, h.shine, (1 - go) * alive)
        m["wet"] = np.where(r < 0.20, 1.0, m["wet"])

    # --- turned up
    if go > 0.02:
        m["beats"] += beats
        gain = go * alive * (1.3 + 0.35 * ear.thump)
        two = m["drops"] > 1
        phrase = m["beats"] % 96
        if phrase < 64:  # up a post, then out over the roof, the coils thinner as they spread
            lift = np.clip(phrase / (8 if two else 12), 0, 1)
            lift = lift * lift * (3 - 2 * lift)
            wide = 1.75 + 2.1 * np.clip((phrase - (8 if two else 12)) / 14, 0, 1)
            if phrase > 52:  # and draw back in before the next thing
                wide = max(0.3, wide - 3.4 * (phrase - 52) / 12)
            for hand in ((1, -1) if two else (1,)):
                foot = m["corner"][m["post"] if hand == 1 else m["post"] ^ 5]
                body = foot * np.array([1, 1 - 2 * lift, 1], np.float32)
                own = 1.0 if not two else (((p[:, 0] * foot[0] + p[:, 2] * foot[2]) > 0) if wide > 1.4 else 1.0)
                r, q = shell(f, rgb, m, body, "corner", wide, gain * own, hand, 0.60 - 0.22 * min(1.0, max(0.0, wide - 1.75) / 2.1))
                m["wet"] = np.where(r < 0.20, 1.0, m["wet"])
                feelers(f, rgb, m, r, q, (0, 1, 0) if lift < 1 else -foot / 1.84, h.shine, gain * own)
        else:  # the shell round the whole cube, narrow at the top and wide at the floor
            at = m["at"]
            band = (1.35 * (1 - at.up) ** 0.7 * 1.6 + at.around - m["turn"]) % 1.0
            grow = np.clip((phrase - 64) / 6, 0, 1)
            on = (band < 0.42) * (at.up < grow * 1.05) * gain
            shade = np.clip(band / 0.42, 0, 1)[:, None]
            rgb += (c["toffee"] * (0.5 * (1 - shade)) + c["cream"] * (0.75 * shade**2)) * on[:, None]
            for ring in m["rings"]:
                rgb += (c["cream"] * 0.7 + 0.3) * (on * np.clip(1.5 - np.abs(at.up - ring[0] / 1.8) / 0.07, 0, 1))[:, None]

    # --- the trail, drying speck by speck
    left = (m["wet"] > m["at"].grain * 0.85 + 0.05) * m["wet"]
    shine = 0.55 + 0.45 * np.sin(5 * p[:, 0] + 4 * p[:, 2] + 6 * p[:, 1] - 0.5 * f.t)
    rgb += c["silver"] * (left * (0.18 + 0.42 * shine) * alive * (1 - 0.35 * go))[:, None]
