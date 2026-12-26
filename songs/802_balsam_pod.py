"""A balsam pod, the kind that bursts if you brush against it. A swollen green capsule hangs from one top
corner and its ribs wind tighter with every wobble until it's nearly yellow. The drop touches it: five strips
whip out along the frame and curl back into coils that flex with the bass, while black seeds in lime skins
ricochet from corner to corner on the kicks. Then small pods swell and pop at other corners, one a bar, and in
the breakdown a new pod grows from the next corner along, for the next touch."""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers

API = 1
SONG = {"title": "Split The Atom (Kito Remix)", "artist": "Noisia", "bpm": 145, "seconds": 253}
SWATCHES = {"leaf": "#0b8f2a", "lime": "#8cff10", "ripe": "#ffe21a", "petal": "#ff3f9c", "pith": "#f4ffd0"}
IN, EDGE = 1.15, 2.3
STRIPS = ((7, 3, 1), (7, 5, 4), (7, 6, 2), (7, 3, 2), (7, 5, 1))  # all five ways on from a corner, two edges each
HOMES = (7, 3, 6, 2)  # the four top corners


def spot(k):
    return np.array([1 if k & b else -1 for b in (4, 2, 1)], np.float32) * IN


def lay(xyz, points):
    """The lights along a path, and how many edges along it each one is."""
    near, along, gone = np.full(len(xyz), 0.33), np.full(len(xyz), 99.0), 0.0
    for a, b in zip(points[:-1], points[1:]):
        t = np.clip((xyz - a) @ (b - a) / EDGE**2, -0.12, 1.12)
        gap = np.linalg.norm(xyz - a - np.clip(t, 0, 1)[:, None] * (b - a), axis=1)
        closer = gap < near
        near[closer], along[closer] = gap[closer], gone + t[closer]
        gone += 1
    idx = np.flatnonzero(along < 9)
    return idx, along[idx].astype(np.float32)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    pods = []
    for k in range(8):
        away = p - spot(k)
        side = np.arctan2(away[:, 0], away[:, 2]) / (2 * np.pi)
        idx = np.flatnonzero(np.abs(away).sum(axis=1) < 3.0)
        q = away[idx]
        pods.append((idx, np.hypot(q[:, 0], q[:, 2]), q[:, 1] * (-1 if k & 2 else 1), side[idx],
                     np.sqrt(np.square(q).sum(axis=1))))
    strips = {h: [lay(p, [spot(k ^ 7 ^ h) for k in way]) for way in STRIPS] for h in HOMES}
    return {"hero": Hero("bass", 60, 330), "score": Score(), "pods": pods, "strips": strips,
            "seeds": Walkers(cube, 9), "speed": np.zeros(9), "home": 7, "wind": 0.0, "ripe": 0.0, "size": 0.35,
            "burst": 99.0, "lash": 99.0, "open": False, "bursts": 0, "small": 0, "pop": 9.0, "popped": 3, "bar": 0,
            "rest": 0.0, "press": 0.0}


def pod(rgb, st, c, k, size, tight, wobble, bright):
    """A ribbed capsule hanging at corner k. Hard outside, dark between the ribs."""
    idx, wide, drop, side, far = st["pods"][k]
    w, long = np.float32(0.42 + 1.05 * size), np.float32(0.55 + 1.25 * size)
    shell = np.sqrt((wide / w) ** 2 + ((drop + 0.55 * long) / long) ** 2)
    skin = np.clip((1 - shell) / 0.04, 0, 1)
    rib = (side * 5 + far * np.float32(1.2 + 4.2 * tight) - np.float32(st["wind"])) % 1.0
    ridge = np.clip((0.66 - rib) / 0.05, 0, 1) * np.clip(rib / 0.05, 0, 1)
    line = np.clip((shell - 0.88) / 0.04, 0, 1)  # the taut outline
    green = c["leaf"] + (c["lime"] - c["leaf"]) * min(1.0, 1.4 * tight + 0.35 * wobble)
    green = green + (c["ripe"] - green) * max(0.0, 1.6 * tight - 0.6)
    light = skin * (ridge * (0.62 + 0.75 * wobble) + line * (0.35 + 0.5 * tight)) * bright
    rgb[idx] *= (1 - skin)[:, None]
    rgb[idx] += green * light[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(open=False, burst=99.0, lash=99.0, rest=0.0, ripe=0.0, size=0.35, bursts=0, home=7, pop=9.0)
    st["burst"] += beats
    st["lash"] += beats
    st["pop"] += beats
    st["press"] += (h.level - st["press"]) * (1 - np.exp(-f.dt / 0.05))
    wobble = float(st["press"])

    # --- the touch ---
    st["rest"] = st["rest"] + beats if ear.drive < 0.45 else st["rest"]
    back = st["rest"] > 12 and ear.drive > 0.75 and ear.beat and s.togo > 60 and not (f.track and f.track.phrase)
    late = not st["open"] and s.opened > 220 and s.drive > 0.9 and ear.beat and s.togo > 60
    if ear.drive > 0.75 and ear.beat:
        st["rest"] = 0.0
    if s.drop or (back or late) and st["burst"] > 20:
        st.update(open=True, burst=0.0, lash=0.0, bar=0, pop=9.0)
        st["bursts"] += 1
        st["speed"][:] = 5.0
        seeds = st["seeds"]  # they all start from the pod
        seeds.start[:], seeds.along[:] = st["home"], 0.0
        seeds.axis[:] = np.arange(seeds.count) % 3
    if st["open"] and s.calm > 5 and st["burst"] > 16:
        st.update(open=False, size=0.0, ripe=0.0, home=HOMES[st["bursts"] % 4])  # a new one, on the next corner
    home = st["home"]

    if not st["open"]:
        # --- it hangs there, swells and winds itself up ---
        goal = min(1.0, s.opened / 144) if not st["bursts"] else min(1.0, 0.25 + s.calm / 110)
        if s.togo < 32:
            goal = max(goal, 1 - s.togo / 40)
        goal = max(goal, 0.8 * ear.lift)
        st["ripe"] += (goal - st["ripe"]) * (1 - np.exp(-beats / 4))
        st["size"] += (0.25 + 0.75 * st["ripe"] - st["size"]) * (1 - np.exp(-beats / 5))
        ripe = st["ripe"]
        st["wind"] += beats * (0.05 + 0.9 * wobble * (0.4 + ripe))
        # the stalk: a thin green light creeps down from the far end of the rail and feeds it on each beat
        idx, u = st["strips"][home][0]
        sap = (u * 3 + (ear.beats + f.audio.beat) * 0.5) % 1.0
        rgb[idx] += c["leaf"] * ((sap < 0.16) * (u > 0.35) * (0.35 + 0.4 * ear.thump) * alive)[:, None]
        if ear.air > 0.3 and s.calm > 4:  # its pink flower, opposite, only in the quiet
            idx, wide, drop, _, far = st["pods"][home ^ 5]
            rgb[idx] += c["petal"] * (np.clip((0.30 + 0.12 * ear.voice - far) / 0.04, 0, 1) * 0.55 * alive)[:, None]
        rgb *= s.light
        tremble = 0.05 * wobble * (1 + ripe) + 0.03 * ear.thump
        pod(rgb, st, c, home, st["size"] + tremble, ripe, wobble, alive * s.hero_light)
        return

    # --- burst ---
    scene = int(s.scene) % 4 if s.drops else int(st["burst"] // 32) % 4
    st["wind"] += beats * (0.2 + 1.2 * wobble)
    if ear.beat:
        st["bar"] += 1
        if st["bar"] % 16 == 1 and st["burst"] > 8:
            st["lash"] = 0.0
        st["speed"][:] = rng.uniform(1.4, 3.4, len(st["speed"]))
        if scene % 2 and st["bar"] % 4 == 1:  # the next small pod, on any other corner
            st["popped"] = int((st["popped"] + rng.integers(1, 8)) % 8)
            st["pop"] = 0.0
        if scene == 3 and st["bar"] % 4 == 3:
            st["speed"][:] = 3.6

    # five strips: out in half a beat, then each curls up at its far end and flexes with the bass
    lash = st["lash"]
    out = 2.05 * (1 - np.exp(-lash / 0.16))
    curl = 1 - np.exp(-max(0.0, lash - 0.6) / 0.7)
    for n, (idx, u) in enumerate(st["strips"][home]):
        flex = wobble if n % 2 == st["bar"] % 2 else 0.35 * wobble
        tail = 1.72 * curl - 0.95 * flex * curl
        on = (u < out) * (u > tail - 0.02)
        # wound tighter the further it has curled, with clear gaps
        turns = (u * np.float32(1.5 + 5.5 * curl) - np.float32(st["wind"] * 0.5) + 0.2 * n) % 1.0 < 0.62
        edge = np.clip(1 - np.abs(u - tail) / 0.05, 0, 1) * curl + np.clip(1 - np.abs(u - out) / 0.08, 0, 1) * (1 - curl)
        tone = c["lime"] + (c["ripe"] - c["lime"]) * (1 - curl)
        glow = on * turns * (0.42 + 0.68 * wobble + 0.4 * (1 - curl))
        rgb[idx] = np.maximum(rgb[idx], tone * (glow * alive)[:, None] + c["pith"] * (edge * on * 0.8 * alive)[:, None])
    if st["burst"] < 3:  # the empty husk, torn open
        idx, _, _, side, far = st["pods"][home]
        husk = (far < 0.35 + 0.9 * (1 - np.exp(-st["burst"] / 0.2))) * (far > 1.1 * (1 - np.exp(-st["burst"] / 0.5)))
        rgb[idx] += c["ripe"] * (husk * np.exp(-st["burst"] / 0.9) * 1.1)[:, None]
    if scene % 2:  # small pods swell for three beats and pop on the bar
        age = st["pop"]
        if age < 3.6:
            grown = min(1.0, age / 3)
            pod(rgb, st, c, st["popped"], 0.05 + 0.42 * grown + 0.10 * wobble, grown, wobble, alive)
        elif age < 5:
            idx, _, _, _, far = st["pods"][st["popped"]]
            ring = np.abs(far - 0.4 - 1.6 * (age - 3.6)) < 0.13
            rgb[idx] += c["ripe"] * (ring * (5 - age) / 1.4 * alive)[:, None]

    # --- seeds: black, in a lime skin, thrown by each kick ---
    seeds = st["seeds"]
    st["speed"] *= np.exp(-beats / 0.45)
    seeds.move(np.minimum(st["speed"] * beats, 0.45))
    near = seeds.light(0.34 * f.size).max(axis=1)
    skin = (near > 0.02) * (near < 0.62)
    rgb *= (near <= 0.02)[:, None]
    fast = min(1.0, float(st["speed"].mean()) / 1.5)
    rgb += (c["lime"] + (c["pith"] - c["lime"]) * fast) * (skin * (0.75 + 0.4 * fast) * alive)[:, None]
    rgb *= s.light
