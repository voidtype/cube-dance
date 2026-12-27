"""A sleeper's eyelids from the inside. Two dark curved lids part a crack on warm apricot light, one eye on
each front post. They open a little wider for the singer, flutter, droop and shut to a thin red seam again.

The drop throws the lids apart. The light drains away and leaves two amber irises staring at the crowd, darting
about together, their pupils swelling with the kick while the snare fans red lashes along the beams. Every eight
beats a blink wipes them black. One sharp white glint sings on the top edge. Later the crack rolls right over like
a cat's slit, and then the eyes take turns to wink. When the bass thins out the lids grow heavy again, until the
next drop flings them open.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Wake Up", "artist": "Hoax, Hugh Hardie, SOLAH", "bpm": 175, "seconds": 274}
SWATCHES = {"apricot": "#ff8a3c", "peach": "#ffc890", "blood": "#b01424", "amber": "#ff5a00", "glint": "#ffffff"}


def setup(cube):
    at = Place(cube)
    xyz = np.asarray(cube.xyz, np.float32)
    return {
        "hero": Hero("voice", 260, 1300), "score": Score(fade=False),
        "unit": xyz / np.linalg.norm(xyz, axis=1, keepdims=True),
        "y": at.y.astype(np.float32),
        "wide": np.hypot(1 - np.abs(at.x), 0.30 * (1 - at.z)).astype(np.float32),  # 0 at the front posts
        "x": at.x.astype(np.float32), "right": at.x > 0,
        "halves": [np.flatnonzero((at.x <= 0) & (at.z > -0.3)), np.flatnonzero((at.x > 0) & (at.z > -0.3))],
        "roof": np.flatnonzero((at.y > 0.9) & (np.abs(at.z) > 0.8)),
        "lash": np.flatnonzero((np.abs(at.y) > 0.8) & (np.abs(at.x) < 0.80) & (at.z > 0.7)), "droop": 0.0, "behind": (at.z < -0.3).astype(np.float32),
        "open": 0.0, "speed": 0.0, "nap": 0.0, "go": 0.0, "beats": 0.0, "flood": 0.0, "blink": 9.0,
        "gaze": np.zeros(2), "look": np.zeros(2), "dart": 0.0, "pupil": 0.3, "roll": 0.0, "pair": 0,
        "at_edge": 0.0, "slide": 0.0,
        "low": 0.0, "hole": 0.0, "usual": 0.0, "top": 0.0, "heard": 0.0, "drops": 0, "since": 99.0,
        "body": 0.0, "heavy": 0.0, "slam": 0.0, "full": 0.0, "loud": 0.0,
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
    m["full"] = max(m["full"] * np.exp(-dt / 200), m["usual"])
    m["loud"] = m["usual"] / max(m["full"], 1e-3)  # against the loudest stretch so far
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


def lids(m, gape, sag=0.0):
    """How far inside the opening each light is, in half cube widths. Below 0 it's behind a lid."""
    curve = np.maximum(1 - m["wide"] ** 2, -0.5)
    return np.minimum(sag + gape * curve - m["y"], m["y"] - sag + 0.85 * gape * curve)


def slit(m, gape, roll):
    """The crack as one long slit right across the front, turned over."""
    a, b = np.float32(np.cos(roll)), np.float32(np.sin(roll))
    u, v = m["x"] * a + m["y"] * b, m["y"] * a - m["x"] * b
    return gape * (1 - 0.30 * u * u) - np.abs(v)


def iris(f, rgb, m, right, seen, gain):
    """A ring of amber fibres round a black pupil, looking out of one front post."""
    c, unit = f.colour, m["unit"]
    side = np.pi * (0.25 if right else 0.75) + m["gaze"][0]
    tilt = m["gaze"][1]
    d = np.array([np.cos(side) * np.cos(tilt), np.sin(tilt), np.sin(side) * np.cos(tilt)], np.float32)
    half = m["halves"][int(right)]  # its own side of the front
    unit, seen = unit[half], seen[half]
    near = unit @ d
    on = np.flatnonzero((near > np.cos(0.80)) & (seen > 0))  # only the lights it falls on
    idx, away, unit, seen = half[on], np.arccos(np.clip(near[on], -1, 1)), unit[on], seen[on]
    e = np.array([-np.sin(side), 0, np.cos(side)], np.float32)
    turn = np.arctan2(unit[:, 1] - d[1], unit @ e)
    inner, outer = m["pupil"], 0.80
    ring = (away > inner) * (away < outer) * seen * gain
    out = np.clip((away - inner) / (outer - inner), 0, 1)
    fibre = 0.45 + 0.75 * ((turn / TAU * 22 + 0.5 * out) % 1.0 < 0.55)
    hot = np.clip(1 - np.abs(away - inner - 0.05) / 0.06, 0, 1)
    edge = np.clip(1 - np.abs(away - outer + 0.05) / 0.06, 0, 1)
    rgb[idx] += c["amber"] * (ring * fibre * (1.0 - 0.35 * out))[:, None]
    rgb[idx] += c["peach"] * (ring * hot * 0.9)[:, None] + c["blood"] * (ring * edge * 1.0)[:, None]


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m.update(open=0.0, speed=0.0, go=0.0, flood=0.0, blink=9.0, beats=0.0)
    if landed(f, m, 1.5):
        m.update(beats=0.0, flood=1.0, speed=16.0, blink=9.0, roll=0.0, droop=0.0)
    up = m["drops"] > 0 and (m["since"] < 12 or m["loud"] > 0.55)
    m["go"] += ((1.0 if up else 0.0) - m["go"]) * (1 - np.exp(-beats / (0.10 if up else 2.0)))
    go = m["go"]
    m["beats"] += beats * up
    m["flood"] *= np.exp(-beats / 2.5)
    # The bass thinning out makes the lids heavy, down to the next drop
    heavy = np.clip((0.50 - m["body"] / max(m["usual"], 1e-3)) / 0.15, 0, 1) if m["since"] > 8 else 0.0
    m["droop"] += (heavy - m["droop"]) * (1 - np.exp(-beats / (3.0 if heavy > m["droop"] else 0.8)))
    droop = m["droop"] * go
    scene = (int(m["beats"] // 32) + 2 * max(0, m["drops"] - 1)) % 3 if up else 0

    # --- the lids. Asleep: a slow drowsy swell. Awake: flung wide, with a blink every eight beats
    m["nap"] += beats / 32
    nap = m["nap"] % 1.0
    drowsy = np.clip(nap / 0.30, 0, 1) * np.clip((1 - nap) / 0.22, 0, 1)
    drowsy *= 1 - 0.75 * (np.abs(nap - 0.46) < 0.012) - 0.75 * (np.abs(nap - 0.52) < 0.012)  # flutters
    asleep = 0.10 + 0.38 * drowsy + 0.45 * h.shine * (0.35 + 0.65 * drowsy)
    before, m["blink"] = m["blink"], m["blink"] + beats
    if up and ear.beat and m["blink"] > (1.8 if scene == 2 else 7.5) and m["beats"] > 4:
        m["blink"] = 0.0
    shut = np.clip(1 - np.abs(m["blink"] - 0.30) / 0.30, 0, 1)
    if scene == 2 and before < 0.30 <= m["blink"]:
        m["pair"] ^= 1  # the other pair of posts opens
    awake = ({0: 1.60, 1: 0.50, 2: 1.45}[scene] + 0.25 * ear.thump) * (1 - 0.78 * droop)
    want = asleep * (1 - go) + awake * go
    step = min(dt, 0.03)
    m["speed"] += ((want - m["open"]) * 130 - m["speed"] * 14) * step
    m["open"] = float(np.clip(m["open"] + m["speed"] * step, 0.0, 2.2))
    gape = m["open"] * (1 - shut) + 0.02
    m["roll"] = (m["roll"] + beats * TAU / 32) % TAU if scene == 1 and up else m["roll"] * np.exp(-beats / 2)
    tilt = 0.10 * np.sin(TAU * m["nap"] * 0.7)
    if scene == 1 and up:
        deep = slit(m, gape, m["roll"] + tilt)
    else:
        closed = 1 - 0.93 * (m["right"] == bool(m["pair"])) if scene == 2 and up else 1.0  # one of them winks
        deep = lids(m, gape * closed, -0.12 * (1 - go))
    seen = np.clip(deep / 0.02, 0, 1)
    rim = np.clip(1.4 - np.abs(deep - 0.03) / 0.045, 0, 1)

    # --- the light behind them, which floods in and then drains to leave the eye
    light = (1 - go) * 0.62 + go * {0: 0.05 + 0.35 * ear.thump, 1: 0.55 + 0.45 * ear.thump, 2: 0.08 + 0.35 * ear.thump}[scene] * (1 - 0.6 * droop) + 0.55 * m["flood"] * go
    lit = np.flatnonzero(deep > -0.06)
    warm = np.clip(deep[lit] / 0.45, 0, 1)[:, None]
    glow = (c["apricot"] * (1 - 0.5 * warm) + c["peach"] * (0.45 * warm)) * (seen[lit] * light * alive * (1 - m["behind"][lit] * go * (scene != 1)))[:, None]
    seam = 0.30 + 0.70 * min(1.0, gape * 3)
    rgb[lit] += glow + (c["blood"] * (1 - seam) + c["apricot"] * seam) * (rim[lit] * alive * (0.35 + 0.6 * seam))[:, None]

    # --- the eyes
    if go > 0.05 and scene != 1:
        m["dart"] -= beats
        if m["dart"] < 0 and ear.beat:
            m["dart"] = 3.5 if scene == 0 else 1.5
            m["look"] = f.cube.rng.uniform((-0.42, -0.38), (0.42, 0.38))
        m["gaze"] += (m["look"] - m["gaze"]) * (1 - np.exp(-beats / 0.12))
        m["pupil"] += (0.16 + 0.30 * ear.thump + 0.08 * ear.rumble - m["pupil"]) * (1 - np.exp(-beats / 0.10))
        for right in (True, False):
            iris(f, rgb, m, right, seen, go * alive * (1 - 0.6 * m["flood"]) * (1 - 0.6 * droop) * 1.2)

    # --- the lashes: the snare fans them along the front beams
    if go > 0.05:
        idx = m["lash"]
        far = np.abs(m["x"][idx])  # from the middle out towards each eye
        hair = (far * 6.0) % 1.0 < 0.42
        long = far > 0.75 - 0.75 * ear.crack
        rgb[idx] += (c["blood"] + 0.35 * c["amber"]) * (hair * long * ear.crack * go * alive * (1 - 0.7 * droop) * 1.8)[:, None]

    # --- the glint, last: it stays on the top edge through every blink, and it's the voice
    if go > 0.03:
        if h.note:
            m["slide"] = 1.5 * h.pitch - 0.75
        m["at_edge"] += (m["slide"] - m["at_edge"]) * (1 - np.exp(-beats / 0.18))
        roof = m["roof"]
        off = np.abs(m["x"][roof] - m["at_edge"])
        size = 0.05 + 0.20 * h.shine
        white = np.clip((size - off) * 60, 0, 1) * go * alive * (0.65 + 0.6 * h.shine)
        rgb[roof] = rgb[roof] * (off > size + 0.04)[:, None] + c["glint"] * white[:, None]
