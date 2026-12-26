"""A bomb bay seen from underneath. Two long doors of olive light split along the middle of the top and swing down,
and one heavy black shape drops out: it falls slowly down the lit posts, putting them out as it goes, its tail
fins blinking red, denting the ground where it lands, one after another, until the real one. The drop is the floor giving
way into a crater: a white-hot rim rolls out from the middle, round the corners, up the posts and shuts overhead,
with ember grit tumbling behind it and black where it's been, a new one for each kick. Later the bombs walk
along the front from end to end, and then the crater itself stands burning with a ragged lip. In a breakdown
the doors hang open and a single bomb comes down very, very slowly through the settling dust."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Drop The Bomb", "artist": "Far Too Loud", "bpm": 128, "seconds": 302}
SWATCHES = {"olive": "#4c5814", "fin": "#ff0818", "rim": "#ffdc90", "ember": "#ff4a08", "dust": "#a07840"}
KNOBS = {"blast": Knob(1.0, 0, 1.4), "bay": Knob(1.0, 0, 1.4)}
PADS = {"bomb": Pad("fire", "ember")}
SPOTS = (-0.7, -0.25, 0.0, 0.25, 0.7)  # where along the front they land
WALK = (0, 1, 3, 4, 4, 3, 1, 0)


def setup(cube):
    x, y, z = np.clip(cube.xyz.T / 1.3, -1, 1).astype(np.float32)
    g = Place(cube)
    column = g.post | g.corner
    low, top = ~column & (y < 0), ~column & (y > 0)
    long = np.abs(z) >= np.abs(x)  # rails that run across, front and back
    up = (y + 1) / 2
    # How far a blast has to travel to each light: along the floor, up a post, in over the top
    travel = []
    for s in SPOTS:
        near = 1 - np.sign(x) * s
        w = np.where(column, near + 2 * up, 0)
        w = np.where(low, np.where(long, np.abs(x - s), np.abs(z)), w)
        w = np.where(top, np.where(long, np.minimum(4 + s + x, 4 - s - x), 4 - np.abs(z)), w)
        travel.append(w.astype(np.float32))
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "up": up, "column": column, "low": low, "top": top, "side": np.abs(x), "near": np.where(z > 0, 1.0, 0.18).astype(np.float32),
            "travel": np.array(travel), "grain": g.grain, "clod": cube.rng.random(cube.n // 5 + 1)[np.arange(cube.n) // 5].astype(np.float32),
            "lip": (0.10 * np.sin(5 * g.around * 6.283) + 0.07 * np.sin(11 * g.around * 6.283 + 1)).astype(np.float32),
            "rims": [], "fall": 0.0, "n": 0, "doors": 0.0, "pump": 0.0, "crack": 0.0, "dust": 0.0, "heat": 0.0, "blink": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rims"].clear()
        st["fall"], st["heat"] = 0.0, 0.0
    alive = min(1.0, 3 * f.energy + 0.08)
    up, column = st["up"], st["column"]
    storm, busy = s.storm > 0.6, s.drive > 0.4
    if s.drop:
        st["n"] = 0
    if ear.beat:
        st["n"] += 1
    act = (s.scene + s.drops - 1) % 3 if storm else -1
    st["pump"] = 1.0 if ear.beat and busy else st["pump"] * np.exp(-beats / 0.40)
    st["crack"] = 1.0 if ear.snap else st["crack"] * np.exp(-beats / 0.35)
    st["dust"] += beats
    st["heat"] += ((act == 2) - st["heat"]) * (1 - np.exp(-beats / 0.4))

    # Impacts. In the storm there's one a beat, before it one for each bomb that lands
    if s.drop or f.pad["bomb"].pressed:
        st["rims"].append([0.0, 2, 1.5])
    elif ear.beat and storm and (act != 2 or st["n"] % 2):
        st["rims"].append([0.0, WALK[st["n"] % 8] if act == 1 else 2, 1.0])
    elif ear.beat and busy and not storm:
        st["rims"].append([0.0, 2, 0.45])

    if not storm:
        # The bay. The doors part over the front and swing down until they hang along the posts
        before = st["fall"]
        if s.togo < 16:
            st["fall"] = 1 - s.togo / 16
        else:
            st["fall"] = (st["fall"] + beats / (16 if busy else 32)) % 1.0
        if st["fall"] < before - 0.5 and s.togo > 16:  # it hit the ground
            st["rims"].append([0.0, 2, 0.8])
        t = st["fall"]
        swing = np.clip(t / 0.22, 0, 1) * np.clip((1.0 - t) / 0.06, 0, 1)
        gap = 0.03 + 0.52 * swing
        doors = st["top"] * np.clip((st["side"] - gap) / 0.03, 0, 1)
        lit = doors * st["near"] * (0.75 + 0.25 * st["pump"])
        # What comes down through the gap lights the posts, until the bomb has passed
        high = 1.18 - 1.25 * np.clip((t - 0.10) / 0.90, 0, 1) ** 1.4
        shaft = column * np.clip((up - (1 - 1.05 * swing)) / 0.03, 0, 1)
        away = up - high
        hole = np.clip((-away - 0.11) / 0.02, 0, 1)
        lit += shaft * hole * st["near"] * (0.50 + 0.35 * st["pump"] + 0.25 * h.level)
        rgb += c["olive"] * (lit * alive * k["bay"])[:, None]
        # Dust hanging in the light, always coming down
        if not busy:
            speck = (st["clod"] * 7 + up * 2.2 + st["dust"] / 9) % 1.0
            rgb += c["dust"] * ((speck < 0.10) * (st["grain"] > 0.3) * ~st["low"] * st["near"] * 0.40 * alive)[:, None]
            rgb += c["dust"] * (st["low"] * (st["clod"] > 0.72) * (0.26 + 0.5 * h.level) * alive)[:, None]

    # The crater, standing: burning from the ground to a torn lip that jumps with the riff
    if st["heat"] > 0.02:
        edge = 0.34 + st["lip"] + 0.26 * h.level + 0.28 * st["pump"]
        depth = edge - up
        wall = column * (depth > 0) * np.clip(1 - depth / 0.75, 0.0, 1)
        lip = column * np.clip(1.5 - np.abs(depth) / 0.045, 0, 1)
        flick = 0.45 + 0.55 * ((st["clod"] + st["dust"] * 0.5) % 1.0 > 0.4)
        ground = st["low"] * (st["side"] > 0.35) * 0.6
        rgb += c["ember"] * ((wall + ground) * flick * st["heat"] * alive * k["blast"])[:, None]
        rgb += c["rim"] * (lip * st["heat"] * alive)[:, None]

    # The rims: a hot front edge, grit behind it, thinning out, then nothing
    for rim in st["rims"]:
        rim[0] += beats
        behind = (0.12 + 1.75 * rim[0]) - st["travel"][rim[1]]
        weak = rim[2] * np.exp(-rim[0] / (3.2 if rim[2] > 0.7 else 0.55))
        width = 0.42 + 0.18 * h.level * storm if storm else 0.24
        hot = (behind > 0) * np.clip((width - behind) / 0.05, 0, 1)
        if rim[2] > 0.7:
            grit = (behind > 0.2) * (st["clod"] > 0.25 + 0.42 * behind)
            rgb += c["ember"] * (grit * weak * (0.6 + 0.4 * st["crack"]) * alive * k["blast"])[:, None]
        rgb += c["rim"] * (hot * min(1.2, weak) * alive * k["blast"])[:, None]
    st["rims"] = [r for r in st["rims"] if r[0] < (2.7 if r[2] > 0.7 else 1.0)][-4:]
    rgb *= s.light

    if not storm:
        # Two tail fins above the hole, blinking faster as it nears the ground. They go out last.
        st["blink"] = (st["blink"] + beats * (1 if t < 0.75 else 2)) % 1.0
        fins = column * np.clip((0.075 - np.abs(up - high - 0.10)) / 0.015, 0, 1)
        on = 1.0 if st["blink"] < 0.5 else 0.22
        rgb += c["fin"] * (fins * on * max(alive, 0.5 * (f.energy > 0.02)) * s.hero_light)[:, None]
        nose = st["low"] * np.clip((0.16 + 0.5 * t - st["side"]) / 0.03, 0, 1) * (t > 0.35)  # the target on the ground
        rgb += c["fin"] * (nose * (0.10 + 0.5 * (t - 0.35)) * on * alive * s.hero_light)[:, None]
    f.light("bomb", c["ember"], 0.2 + 0.8 * st["pump"])
