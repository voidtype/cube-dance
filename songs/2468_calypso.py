"""A blue-footed booby who knows he looks good. Two absurd turquoise paddles are all there is at first: one front
foot is lifted off a cracked lava floor, carried up the post, held against the roof for inspection and put down with
a slap, then the other. Each steel-pan note pops a mango bubble. On the drop he points at the sky: feathered wings
sweep up from the floor to the roof on every bar, the beak snaps open on the pan, and there are four paddles, one
to a corner, dancing doubles. Later they march round the ring, or both front feet go up together to show off."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob

API = 1
SONG = {"title": "Calypso", "artist": "Round Table Knights", "bpm": 126.0, "seconds": 226}
SWATCHES = {"web": "#00d8c8", "toe": "#58f0ff", "lava": "#e01800", "mango": "#ff9408", "papaya": "#ff4a28",
            "feather": "#ffe0a8", "quill": "#b05818", "beak": "#8078ff"}
KNOBS = {"strut": Knob(1.0, 0.4, 1.3), "bubbles": Knob(1.0, 0.0, 1.5)}
FEET = ((-1, 1), (1, 1), (1, -1), (-1, -1))  # front left, front right, back right, back left
POOL = 6


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    feet = []
    for sx, sz in FEET:
        i = np.flatnonzero((sx * x > 0.16) & (sz * z > 0.52))
        out = np.abs(x[i])
        # Three long toes with webbing between them
        toe = np.abs((out * 3.6) % 1 - 0.5) < 0.2
        feet.append({"i": i, "y": at.up[i].astype(np.float32), "out": (out - 0.6).astype(np.float32), "toe": toe})
    low = np.flatnonzero(y < -0.72)
    way = np.arctan2(z[low], x[low])
    crack = sum(np.sin(way * n + p) for n, p in ((5, 0.4), (11, 2.0), (17, 4.1), (29, 1.3))) / 4
    order = np.argsort(np.argsort(crack)) / max(1, len(low) - 1)
    return {"hero": Hero("lead", 600, 1500), "score": Score(), "feet": feet,
            "low": low, "crack": order.astype(np.float32),
            "wing": np.arctan2(y + 0.35, np.abs(x) + 1e-3).astype(np.float32),  # angle up from the shoulder
            "beak": np.flatnonzero((y > 0.72) & (z > 0.6) & (np.abs(x) < 0.34)), "x": x,
            "xyz": cube.xyz.astype(np.float32), "front": np.flatnonzero(z > 0.72), "rng": cube.rng,
            "where": np.zeros((POOL, 3), np.float32), "age": np.full(POOL, 9.0), "tint": np.zeros(POOL), "next": 0,
            "height": np.zeros(4), "air": np.zeros(4), "slap": np.zeros(4), "show": np.array([1.0, 1.0, 0.0, 0.0]),
            "pos": 0.0, "clap": 0.0, "pan": 0.0, "angle": -0.6, "wings": 0.0}


def lift(p, up, hold, down):
    """A foot raised, held and put down fast."""
    if p < up:
        v = p / up
        return v * v * (3 - 2 * v)
    if p < up + hold:
        return 1.0
    v = min(1.0, (p - up - hold) / down)
    return 1 - v * v


def steps(pos, scene, dancing, calm):
    if calm:  # very slowly, one and then the other
        p = pos % 32
        return [lift(p % 16, 5, 8, 2) if p // 16 == j else 0.0 for j in (0, 1)] + [0.0, 0.0]
    if not dancing:
        p = pos % 8
        return [lift(p % 4, 1.2, 1.9, 0.7) if p // 4 == j else 0.0 for j in (0, 1)] + [0.0, 0.0]
    if scene == 0:  # doubles, on opposite corners
        hop = 0.5 * abs(np.sin(2 * np.pi * pos))
        return [hop if int(pos) % 2 == j % 2 else 0.0 for j in range(4)]
    if scene == 1:  # a march round the ring
        return [float(np.sin(np.pi * ((pos - j) % 4))) if (pos - j) % 4 < 1 else 0.0 for j in range(4)]
    up = lift(pos % 4, 0.8, 2.4, 0.6)  # look at both of these
    return [up, up, 0.5 * abs(np.sin(np.pi * pos)), 0.5 * abs(np.sin(np.pi * pos))]


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["pos"], st["age"][:] = 0.0, 9.0
    st["pos"] += beats
    if ear.beat:
        st["pos"] += 0.5 * (round(st["pos"]) - st["pos"])
    if s.drop:
        st["pos"], st["wings"], st["angle"] = 0.0, 1.0, -0.9
        st["show"][:] = st["slap"][:] = 1.0
        st["height"][:] = 0.0
    pos = st["pos"]
    dancing = s.storm > 0.6
    calm = s.drive < 0.4 and not dancing
    scene = (int(s.scene) + max(s.drops, 1) - 1) % 3
    alive = min(1.0, 3 * f.energy)
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.35)
    st["pan"] = 1.0 if h.note else st["pan"] * np.exp(-beats / 0.5)

    # --- the lava floor glows through its cracks with the bass
    heat = 0.10 + 0.26 * ear.rumble if s.drive > 0.4 else 0.07
    glow = np.clip((heat - st["crack"]) / 0.04, 0, 1) * (0.35 + 0.4 * ear.thump)
    rgb[st["low"]] += (alive * glow)[:, None] * c["lava"]

    # --- the wings: up to the sky by the second beat of each bar, then folding down
    st["wings"] += (float(dancing) - st["wings"]) * (1 - np.exp(-beats / 0.6))
    if st["wings"] > 0.03:
        p = pos % 4
        goal = -0.9 + 2.25 * (1 - (1 - min(1.0, p / 1.5)) ** 2) if p < 3 else 1.35 - 2.25 * (p - 3)
        st["angle"] = goal
        d = goal - st["wing"]
        lead = np.clip((0.12 - np.abs(d)) / 0.03 + 0.5, 0, 1)
        plume = ((d > 0.12) & (d < 0.75) & ((d - 0.12) % 0.21 > 0.10)) * (0.75 - d)
        power = alive * st["wings"]
        rgb += (power * 0.85 * lead)[:, None] * c["feather"]
        rgb += (power * 1.1 * plume)[:, None] * c["quill"]
        # and the beak, straight up between them
        i = st["beak"]
        gap = 0.05 + 0.12 * st["pan"]
        side = np.abs(st["x"][i])
        rgb[i] += (power * (0.5 + 0.5 * st["pan"]) * ((side > gap) & (side < gap + 0.13)))[:, None] * c["beak"]

    # --- the paddles
    want = steps(pos, scene, dancing, calm)
    on = [1.0, 1.0, float(dancing), float(dancing)]
    if s.togo < 4 and not dancing:  # one foot in the air, waiting
        want, on = [1.0, 0.0, 0.0, 0.0], [0.8, 0.25, 0.0, 0.0]
    follow = 1 - np.exp(-beats / 0.05)
    for j, foot in enumerate(st["feet"]):
        was = st["height"][j]
        now = was + (min(1.0, want[j] * k["strut"]) - was) * follow
        st["height"][j] = now
        if was > 0.08 >= now:
            st["slap"][j] = 1.0
        else:
            st["slap"][j] *= np.exp(-beats / 0.4)
        st["show"][j] += (on[j] - st["show"][j]) * (1 - np.exp(-beats / 0.5))
        if st["show"][j] < 0.03:
            continue
        air = np.sin(np.pi * min(1.0, now))
        turn = 0.35 * air + (0.10 * np.sin(np.pi * pos / (4 if calm else 1)) if now > 0.95 else 0.0)
        mid = 0.09 + 0.82 * now + turn * foot["out"]
        fat = 0.13 + 0.05 * air
        body = np.clip((fat - np.abs(foot["y"] - mid)) / 0.02 + 0.5, 0, 1)
        hit = st["slap"][j]
        web = body * (0.36 + 0.5 * hit + 0.12 * (now > 0.95))
        bone = body * foot["toe"] * (0.35 + 0.3 * hit + 0.35 * st["clap"])
        power = alive * st["show"][j]
        rgb[foot["i"]] += (power * web)[:, None] * c["web"] + (power * bone)[:, None] * c["toe"]
    rgb *= s.light

    # --- the steel pan: mango bubbles, low notes on the left and high ones on the right
    slow = 2.6 if calm else 1.1
    st["age"] += beats / slow
    if h.note:
        n = st["next"] = (st["next"] + 1) % POOL
        pick = st["rng"].choice(st["front"], 24)
        aim = (2 * h.pitch - 1) * 1.2
        st["where"][n] = st["xyz"][pick[np.abs(st["xyz"][pick, 0] - aim).argmin()]]
        st["age"][n], st["tint"][n] = 0.0, st["rng"].random()
    st["where"][:, 1] += 0.25 * beats / slow
    size = (0.85 if calm else 0.55) * min(1.2, 0.4 + 0.6 * k["bubbles"])
    for n in np.flatnonzero(st["age"] < 1):
        age = st["age"][n]
        d = st["xyz"] - st["where"][n]
        d = np.sqrt(np.einsum("ij,ij->i", d, d)) - (0.12 + size * (1 - (1 - age) ** 2))
        ring = np.clip(1.5 - np.abs(d) / 0.07, 0, 1) * (1 - age ** 3) * min(1.0, k["bubbles"])
        ink = c["mango"] * (1 - st["tint"][n]) + c["papaya"] * st["tint"][n]
        i = np.flatnonzero(ring > 0.01)
        v = ring[i, None] * s.hero_light * alive
        rgb[i] = rgb[i] * (1 - 0.8 * v) + v * ink
