"""The town map by the station, worn white where everyone has put a finger. Three long streets, two sage and one
brick-red, run solid along the front of the cube, and up on the top rail there's one big bare spot with no street left.
Every snare taps it and it swells, a little wider each time. Each sung note lights the next street. At the end of every
sixteen bars the streets fade away until only the spot is left. The drop is the finger going through: a hard lemon beam
bursts out of the hole and owns the front, each kick throws it at another part of the frame, and what's left of the
streets hangs off in ragged strips. Later there's a second hole, and in the second drop the beams never stop turning.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "03. Right Here (Andy C Remix)", "artist": "", "bpm": 174, "seconds": 271}
SWATCHES = {"paper": "#fff3e2", "sage": "#3fc06a", "brick": "#d8331a", "lemon": "#f6ff00", "ink": "#123a6b"}

HOLES = np.array([[0.45, 1.15], [-1.15, -0.55]], np.float32)  # on the top rail, and low on the left post
AIMS = np.array([[-1.1, -1.1], [1.1, -0.7], [-1.2, 0.3], [0.2, -1.3], [1.2, 0.2], [-0.5, -1.3]])
# Each street: which way it runs, how far from the middle, sage or brick
STREETS = ((0.35, 0.15, 0), (1.25, -0.55, 1), (2.05, 0.35, 0), (2.75, -0.45, 1), (0.85, 0.95, 0), (1.62, 0.62, 1),
           (2.40, -1.05, 0), (0.05, -0.72, 1), (1.05, 0.20, 0))


WHITE = 0.62  # how far the bare spot reaches


def setup(cube):
    g = Place(cube)
    x, y, z = np.array(cube.xyz, np.float32).T
    across, along = [], []
    for way, off, _ in STREETS:
        across.append(np.sin(way) * x - np.cos(way) * y - off)
        along.append(np.cos(way) * x + np.sin(way) * y)
    along = np.stack(along, 1).astype(np.float32)
    torn = cube.rng.random((len(STREETS), 24))
    rip = np.stack([torn[k][np.clip(((along[:, k] + 2) * 6).astype(int), 0, 23)] for k in range(len(STREETS))], 1)
    # The three long streets, before it tears: down the left, along the bottom, and up the right as far as the paper lasts
    near = np.where(z > 1.0, 1.0, 0.16)
    left, right, low = (x < -1.0) & (y > -1.0), (x > 1.0) & (np.abs(y) < 1.0), y < -1.0
    long = np.stack((left, low, right), 1) * near[:, None]
    views = []
    for hx, hy in HOLES:
        dx, dy = x - hx, y - hy
        views.append((np.hypot(dx, dy).astype(np.float32), np.arctan2(dy, dx).astype(np.float32)))
    return {"hero": Hero("voice"), "score": Score(), "at": g, "across": np.stack(across, 1).astype(np.float32),
            "along": along, "rip": rip.astype(np.float32), "views": views, "grain": g.grain,
            "long": long.astype(np.float32), "front": (z > 1.0).astype(np.float32),
            "beam": np.where(z > 1.0, 1.0, np.clip((z + 0.6) / 1.6, 0, 0.7)).astype(np.float32),
            "lo": 0.0, "mass": 0.0, "most": 0.30, "low": 0.0, "count": 0.0, "tempo": float(SONG["bpm"]), "fade": 0.0,
            "lit": np.zeros(len(STREETS)), "street": 0, "taps": [], "worn": 0.0, "tap": 0.0, "aim": 0, "angle": [-2.3, 0.4],
            "curl": 0.0, "slam": 0.0, "through": False, "bursts": 0, "ago": 999.0, "turn": 0.0, "scene": 0,
            "heavy": 0.0, "sure": False}


def weigh(f, st, s):
    """How heavy the low end is, against the heaviest heard. The build has a fifth of it at most."""
    wave, dt = f.audio.wave, f.dt
    if wave is None or len(wave) < 32:
        return s.drive
    total = np.cumsum(np.asarray(wave).mean(axis=1), dtype=np.float64)
    n = len(total) // 16
    now = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    st["lo"] += (now - st["lo"]) * (1 - np.exp(-dt / (0.05 if now > st["lo"] else 0.25)))
    st["mass"] += (st["lo"] - st["mass"]) * (1 - np.exp(-dt))
    st["most"] = max(0.30, st["mass"], st["most"] * np.exp(-dt / 300))
    return st["lo"] / st["most"]


def finger(f, st, s, weight):
    """True when the finger goes through: the weight lands after at least two bars without it."""
    dt = f.dt
    beats = dt * st["tempo"] / 60
    st["ago"] += beats
    go = not st["through"] and weight > 0.65 and (st["low"] > 6 or st["heavy"] > 12)
    st["heavy"] = st["heavy"] + beats if weight > 0.65 else 0.0
    st["low"] = st["low"] + beats if weight < 0.45 else 0.0 if weight > 0.65 else st["low"]
    if st["through"] and st["ago"] < 8 and st["low"] > 0.7 and not st["sure"]:
        st["through"], st["ago"] = False, 999.0  # only one big hit: the finger poked and the paper held
        st["bursts"] -= 1
        st["low"] = 6.0
    elif st["through"] and st["ago"] >= 4 and not st["sure"]:
        st["sure"], st["count"] = True, st["ago"]
    if st["through"] and st["low"] > 6:
        st["through"] = False
    if go:
        st["through"], st["ago"], st["sure"] = True, 0.0, False
        st["bursts"] += 1
    return go


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["taps"].clear()
        st.update(through=False, ago=999.0, worn=0.0, curl=0.0, bursts=0, lo=0.0, mass=0.0, low=0.0, heavy=0.0, count=0.0,
                  fade=0.0, sure=False)
    # The beat is often heard at three quarters of its speed, so take whichever reading is nearest to the song's
    heard = min((f.audio.bpm * q for q in (1, 2, 0.5, 4 / 3, 2 / 3, 0.75, 1.5)), key=lambda v: abs(v - SONG["bpm"]))
    if abs(heard / SONG["bpm"] - 1) < 0.006:  # as good as unpitched, and the count has to last a hundred beats
        heard = SONG["bpm"]
    if abs(heard / SONG["bpm"] - 1) < 0.07:
        st["tempo"] += (heard - st["tempo"]) * (1 - np.exp(-f.dt / 3))
    st["count"] += f.dt * st["tempo"] / 60
    burst = finger(f, st, s, weigh(f, st, s))
    alive = min(1.0, 3 * f.energy)
    open_ = st["through"]
    scene = int(st["ago"] // 32) if open_ else 0
    st["slam"] = 1.0 if burst else st["slam"] * np.exp(-beats / 5)
    st["curl"] += (float(open_) - st["curl"]) * (1 - np.exp(-beats / (0.25 if open_ else 6)))
    st["tap"] *= np.exp(-beats / 0.45)
    st["lit"] *= np.exp(-beats / 1.6)
    two = open_ and (scene % 2 == 1 or st["bursts"] >= 2)

    if h.note or ear.kick and s.drive > 0.5:
        st["street"] = (st["street"] + (1 if h.note else 4)) % len(STREETS)
        st["lit"][st["street"]] = st["lit"][st["street"] % 3] = 1.0
    if ear.snap or burst or s.drive < 0.5 and ear.beat and ear.beats % 4 == 0:
        st["tap"] = 1.0
        st["worn"] = 0.15 if burst else min(1.0, st["worn"] + 0.012)
        st["taps"] = st["taps"][-2:] + [[0.0, ear.beats // 2 % 2 if two else 0]]
    if ear.kick or burst:
        st["aim"] = (st["aim"] + 1) % len(AIMS)
    if open_ and st["bursts"] >= 2:
        st["turn"] += beats * 2 * np.pi / 16 * (1 + ear.thump)

    # Two bars before the end of each sixteen the streets go, and only the bare spot is left
    place = st["count"] % 64
    gone = not open_ and (place > 56 or place < 2.5 and st["count"] > 60)
    st["fade"] += (float(gone) - st["fade"]) * (1 - np.exp(-beats / (1.6 if gone else 1.0)))

    # Streets, ending where the paper has worn away. Torn, they curl back in strips
    curl = st["curl"]
    roads = np.zeros((f.cube.n, len(STREETS)), np.float32)
    if curl > 0.02:
        bend = curl * (0.34 + 0.16 * ear.thump + 0.10 * np.sin(0.4 * st["ago"]))
        signs = np.array([1, -1, 1, 1, -1, -1, 1, -1, 1], np.float32)
        gap = np.abs(st["across"] - (np.square(st["along"]) * signs * float(bend)) if bend > 0.01 else st["across"])
        wide = 0.10 + 0.03 * ear.rumble * s.drive + 0.05 * curl
        roads = (gap < wide) * (0.42 + 0.58 * st["lit"]).astype(np.float32)
        roads *= st["rip"] > 0.70 * curl
    kinds = np.array([k for _, _, k in STREETS])
    bare = WHITE * (0.72 + 0.28 * st["worn"]) + 0.16 * st["tap"] if not open_ else 0.45
    r0, a0 = st["views"][0]
    paper = r0 > bare * (1.15 + 0.5 * st["grain"])
    solid = st["long"] * ((0.42 - 0.10 * st["worn"]) + 0.40 * st["lit"][:3] + 0.10 * ear.thump).astype(np.float32) * (paper * (1 - curl))[:, None]
    torn = alive * st["front"] * paper * curl * 0.7
    dim = alive * (1 - st["fade"])
    sage = np.maximum(solid[:, 0], solid[:, 2]) * dim + roads[:, kinds == 0].max(axis=1) * torn
    brick = solid[:, 1] * dim + roads[:, kinds == 1].max(axis=1) * torn

    # The bare spot, furry at the edge. Every tap makes it swell
    furry = r0 < bare * (0.85 + 0.25 * st["grain"])
    near = np.maximum(st["front"], 0.3)
    white = furry * near * alive * (0.55 + 0.45 * max(st["tap"], h.level)) * (1 - 0.35 * st["fade"])
    if open_:  # taps still ring out over the front, under the beam
        ring = np.zeros(f.cube.n, np.float32)
        for tap in st["taps"]:
            r = st["views"][tap[1]][0]
            np.maximum(ring, (np.abs(r - 0.25 - 1.7 * tap[0]) < 0.08) * max(0.0, 1 - tap[0] / 1.9), out=ring)
        white = np.maximum(white * 0.5, ring * st["front"] * alive * 0.45)
    for tap in st["taps"]:
        tap[0] += beats

    # The beam through the hole
    lemon = np.zeros(f.cube.n, np.float32)
    if open_:
        fresh = 0.35 + 3.2 * st["ago"]  # how far it has got
        for i in range(2 if two else 1):
            r, a = st["views"][i]
            if st["bursts"] >= 2:
                to = (-1.6 if i == 0 else 0.3) + 1.45 * np.sin(st["turn"] + 1.6 * i)
            else:
                to = np.arctan2(*(AIMS[(st["aim"] + 2 * i) % len(AIMS)] * (1 if i == 0 else -1) - HOLES[i])[::-1])
            gone = (to - st["angle"][i] + np.pi) % (2 * np.pi) - np.pi
            st["angle"][i] += gone * (1 - np.exp(-beats / 0.10))
            off = np.abs((a - float(st["angle"][i]) + np.pi) % (2 * np.pi) - np.pi)
            half = 0.60 + 0.14 * ear.thump + 0.55 * st["slam"]
            np.maximum(lemon, inside(off - half, 0.02) * (r < fresh) * (0.8 + 0.2 * ear.rumble), out=lemon)
            np.maximum(lemon, r < 0.30 + 0.12 * ear.thump, out=lemon)
        lemon *= st["beam"] * alive
        white = white * (r0 > 0.30)
    under = (1 - lemon) * s.light
    layers = np.stack((sage * (1 - white) * under, brick * (1 - white) * under, white * under, lemon * s.light), axis=1)
    rgb += layers.astype(np.float32) @ np.stack((c["sage"], c["brick"], c["paper"], c["lemon"])).astype(np.float32)
