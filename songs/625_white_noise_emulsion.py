"""Two chemicals that won't mix. An oily magenta layer, banded like a film of petrol, lies on a clear
teal one, and where they touch there's a sharp wobbling line. White static fizzes only along that line,
as loud as the synth, and each note sets the whole flask sloshing. The intro is the line alone. The drop
shakes the flask into a coarse speckled emulsion, magenta and teal drops with darkness between, that
churns on the kick and slowly parts again until the next shake. After the second drop the oil no longer
floats: it gathers into one great blob that swims through the teal, still hissing at its skin.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "White Noise", "artist": "Disclosure, AlunaGeorge", "bpm": 120, "seconds": 340}
SWATCHES = {"oil": "#ff0a8c", "sheen": "#7a18ff", "water": "#00d2b4", "deep": "#003f66", "static": "#f4fbff"}
SETS = 12


def setup(cube):
    rng = cube.rng
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    # Drops: every light belongs to a chunk of space, so neighbouring strips share a drop
    def cells(size):
        _, one = np.unique(np.floor((xyz + 5 + size / 3) / size).astype(int), axis=0, return_inverse=True)
        one = one.ravel()
        return rng.uniform(-1, 1, (SETS, one.max() + 1)).astype(np.float32)[:, one]
    return {
        "hero": Hero("stab", 350, 1900), "score": Score(), "at": at, "xyz": xyz,
        "drops": 0.80 * cells(0.31) + 0.34 * cells(0.12),
        "fizz": rng.random(cube.n * 2).astype(np.float32), "rng": rng,
        "tilt": np.zeros(2), "vel": np.zeros(2), "yaw": 0.0, "mix": 0.0, "stir": 0.0, "t": 0.0,
        "ripple": 0.0, "amount": 0.0, "scene": 0, "blob": 0.0, "side": 1.0, "hiss": 0.0,
        "shakes": 0, "place": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(f.dt / s.span, 0.5)
    # Which shake this is, kept when the deck skips forward and forgotten when it goes back
    place = getattr(f.track, "elapsed", None) or 0.0
    if f.discontinuity and place <= st["place"]:
        st["shakes"], st["blob"] = 0, 0.0
    st["place"] = place
    if f.discontinuity:
        st.update(mix=0.0, vel=np.zeros(2), tilt=np.zeros(2))
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5
    still = s.calm > 6 and not storm
    st["t"] += beats

    # Shaking: a hard one at a drop, another every eight bars while the chorus lasts
    if s.drop:
        st["mix"], st["scene"], st["amount"] = 1.0, 0, 1.0
        st["shakes"] += 1
        st["vel"] += np.array([2.6, -1.8])
        st["blob"] = float(st["shakes"] >= 2)
    elif storm and s.scene != st["scene"]:
        st["scene"], st["mix"] = s.scene, 1.0
        st["side"] = -st["side"]
        st["vel"] += np.array([-2.2, 2.0]) * st["side"]
    st["mix"] *= np.exp(-beats / ((8 if st["blob"] > 0.5 else 13) if storm else 5))
    mix = st["mix"]
    st["stir"] += beats * (0.10 + 1.1 * ear.thump * mix)

    # The slosh: a pendulum in two directions, pushed by every note
    if h.note:
        st["side"] = -st["side"]
        st["vel"] += (0.16 if still else 0.34) * st["side"] * np.array([1.0, 0.45])
        st["ripple"] = 1.0
    st["vel"] += (-0.55 * st["tilt"] - 0.13 * st["vel"]) * beats
    st["tilt"] = np.clip(st["tilt"] + st["vel"] * beats, -1.1, 1.1)
    st["yaw"] += beats * (0.035 + 0.22 * mix)
    st["ripple"] *= np.exp(-beats / 1.2)
    st["hiss"] += (h.level - st["hiss"]) * (1 - np.exp(-beats / 0.12))
    cy, sy = float(np.cos(st["yaw"])), float(np.sin(st["yaw"]))
    a, b = xyz[:, 0] * cy + xyz[:, 2] * sy, xyz[:, 2] * cy - xyz[:, 0] * sy
    lean = st["tilt"] * 0.75 + np.array([0.16 * np.sin(st["t"] * 0.11), 0.12])
    wob = 0.05 + 0.10 * st["ripple"]
    la, lb, t = float(lean[0]), float(lean[1]), float(st["t"])
    flat = (xyz[:, 1] - la * a - lb * b) / float(np.sqrt(1 + la * la + lb * lb))
    wob = float(wob)
    flat += wob * np.sin(3.1 * a + 2.2 * t) + 0.6 * wob * np.sin(4.7 * b - 3.1 * t)

    # Later on, the oil balls up into a blob
    to = 1.0 if st["shakes"] >= 2 and (storm or still) else 0.0
    st["blob"] += (to - st["blob"]) * (1 - np.exp(-beats / 5))
    if st["blob"] > 0.01:
        q = st["t"] * 0.13
        mid = np.array([1.15 * np.cos(q), 0.65 * np.sin(q * 1.6) + 0.2 * st["tilt"][0], 1.15 * np.sin(q)], np.float32)
        p = xyz - mid
        r = np.sqrt(np.einsum("ij,ij->i", p, p))
        ball = float(1.25 + 0.10 * ear.thump) + wob * np.sin(3 * p[:, 1] + 2 * t) - r
        d = flat * float(1 - st["blob"]) + ball * float(st["blob"])
    else:
        d = flat
    k = int(st["stir"])
    w = float(np.clip((st["stir"] - k) * 2.5, 0, 1))
    spray = st["drops"][k % SETS] * (1 - w) + st["drops"][(k + 1) % SETS] * w
    e = d + float((1.15 - 0.65 * st["blob"]) * mix) * spray

    # The layers get thicker as the beat arrives. Oil has bands like petrol on water
    goal = 0.5 if still else 1.0 if storm else min(1.0, 0.12 + s.opened / 40) * 0.75
    st["amount"] += (goal - st["amount"]) * (1 - np.exp(-beats / (0.2 if storm else 3)))
    amt = st["amount"]
    thick = 0.62 * amt * (1 - 0.12 * mix) * (1 + 0.15 * st["blob"])
    bright = (0.40 + (0.40 + 0.15 * st["blob"]) * s.storm + 0.25 * ear.thump) * alive * min(1.0, 0.25 + amt)
    oil = (e > 0.03) & (e < thick)
    water = (e < -0.03) & (e > -thick * 0.85)
    rgb[oil] = c["oil"] * float(bright)
    rgb[water] = c["water"] * float(bright)
    calm = 1 - mix
    if calm > 0.1:
        for j, wide in ((1.28, 0.05), (1.6, 0.03)):
            band = np.abs(d - thick * j - 0.03) < wide
            rgb[band] += c["sheen"] * float(bright * calm * 0.8)
        far = np.flatnonzero(d < -thick * 0.85)
        rgb[far] += (np.exp(d[far] * 1.6) * float(0.16 * calm * alive * amt))[:, None] * c["deep"]
    rgb *= s.light

    # The static, only where the two touch
    near = np.abs(d) - (0.05 + 0.13 * st["hiss"])
    seam = near < 0
    dim = 1 - 0.75 * mix
    rgb[seam] *= 1 - 0.8 * dim
    j = int(st["rng"].integers(0, len(xyz)))
    crackle = st["fizz"][j:j + len(xyz)] < 0.22 + 0.5 * st["hiss"]
    line = np.abs(d) < 0.028
    rgb[seam & crackle] += c["static"] * float((0.25 + 0.75 * st["hiss"]) * alive * dim * s.hero_light)
    rgb[line] += c["static"] * float(0.55 * alive * dim * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
