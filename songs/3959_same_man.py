"""A three-armed turnstile at the end of a shift. Its hub is the top front right corner, where three
edges of the cube already jut out like arms: the three steel bars turn a third at a time about the
cube's diagonal, leave the frame, and slam into the next edges. Clunk. Behind them a pool of sodium
yellow travels the walls, and in it walks a man you only see as a shadow: feet on the bottom rail, a flat
cap with a peak on the top one, a lunch tin that passes each post just after he does. One step a clunk,
always the same cap and tin. At the drop the ratchet lets go: the arms spin into a wheel that throws
steel rims across the cube, and the one man streams round in copies. In the later drops, or a long one, he also comes the
other way, and where he meets himself the frame goes cold white. Every eight bars the ratchet bites
again and the whole queue marches. With the beat gone he just stands under the lamp and waits."""
import numpy as np
from cube_dance.songkit import Hero, Score, inside, skin

API = 1
SONG = {"title": "Same Man (Original Mix)", "artist": "Franky Rizardo", "bpm": 125.0, "seconds": 388}
SWATCHES = {"steel": "#9fbbe0", "sodium": "#ffa400", "deep": "#ff6a00", "cold": "#eaf4ff"}
TAU = 2 * np.pi
LAP = 16  # steps once round the cube


def setup(cube):
    p = np.array(cube.xyz, np.float32)
    x, y, z = p.T
    # Everything seen from the hub, along the diagonal it turns about
    q = p - np.array([1.3, 1.3, 1.3], np.float32)
    n = -np.ones(3) / np.sqrt(3)
    a = np.array([-1.0, 0, 0]) - n * (np.array([-1.0, 0, 0]) @ n)
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    axes = (q @ np.stack((n, a, b)).T).astype(np.float32)
    # Distance walked round the outside, by the walls and not by angle, so a step is always as long
    r = np.maximum(np.abs(x), np.abs(z))
    u, v = np.clip(x / r, -1, 1), np.clip(z / r, -1, 1)
    walk = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, (1 - u) / 2, 2 + (1 + u) / 2),
                    np.where(x < 0, 1 + (1 - v) / 2, 3 + (1 + v) / 2)) / 4
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "axes": axes, "far": np.linalg.norm(q, axis=1).astype(np.float32),
            "walk": (walk % 1.0).astype(np.float32), "y": y.copy(), "cap": y > 1.12, "feet": y < -1.12,
            "tin": (y > -0.75) & (y < -0.25), "hub": np.linalg.norm(q, axis=1) < 0.34,
            "third": 0, "clunk": 9.0, "n": 0, "last": 0.0, "steps": 5, "man": 5.0, "flare": 0.0, "spin": 0.0, "stream": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(clunk=9.0, flare=0.0)
    raging = s.storm > 0.7 and s.drops > 0
    loose = raging and s.scene % 2 == 0  # the ratchet has let go
    again = s.drops >= 2 or s.since > 64

    # --- the ratchet
    st["clunk"] += beats
    if s.drop:
        st["n"] = 0
    if ear.beat and s.drive > 0.3 or s.drop:
        every = 1 if raging else 4 if s.opened < 32 and not s.drops else 2
        if st["n"] % every == 0 and way:
            st["third"], st["steps"], st["clunk"] = st["third"] + way, st["steps"] + way, 0.0
        st["n"] += 1
    age = st["clunk"]
    if loose:
        st["spin"] += way * beats  # one third a beat, so an arm comes by on every beat
        st["stream"] += way * beats * 0.10
        turn = st["spin"]
    else:
        st["stream"] += (np.ceil(st["stream"] * LAP) / LAP - st["stream"]) * (1 - np.exp(-beats / 0.5))
        go = min(1.0, age / 0.42)
        knock = 0.07 * np.sin(14 * (age - 0.42)) * np.exp(-(age - 0.42) / 0.16) if age > 0.42 else 0.0
        turn = st["third"] - 1 + go * go + knock  # speeds up, hits the stop, judders
        turn += 0.05 * ear.lift * np.sin(TAU * 2 * f.t) * (1 - s.drive)
        st["spin"] = float(np.round(st["spin"]))
    st["man"] += (st["steps"] - st["man"]) * (1 - np.exp(-beats / 0.22))
    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.45)

    # --- the lamp and the man
    walk = st["walk"]
    cap, feet, tin = st["cap"], st["feet"], st["tin"]

    def man(place, size=1.0, faces=1):
        """How far each light is ahead of him, his shadow and his pool of light."""
        ahead = ((walk - place + 0.5) % 1.0 - 0.5) * faces
        body = np.abs(ahead) < 0.021
        shade = np.where(cap, (ahead > -0.030) & (ahead < 0.052), np.where(feet, np.abs(np.abs(ahead) - 0.017) < 0.012, body))
        shade = shade | tin & (ahead > -0.060) & (ahead < -0.018)
        return shade, inside(np.abs(ahead) - size, 0.004)

    flare = st["flare"]
    if raging:
        crowd = 2 if again else 3
        base = st["stream"] if loose else st["man"] / LAP
        shade = np.zeros(len(walk), bool)
        pool = np.zeros(len(walk), np.float32)
        for k in range(crowd):
            dark, light = man(base + k / crowd, 0.074)
            shade |= dark
            pool = np.maximum(pool, light)
        rgb += c["sodium"] * (pool * ~shade * (0.60 + 0.45 * flare) * alive)[:, None]
        if again:  # he comes round the other way too
            shade2 = np.zeros(len(walk), bool)
            pool2 = np.zeros(len(walk), np.float32)
            for k in range(crowd):
                dark, light = man(-base + (k + 0.5) / crowd, 0.074, -1)
                shade2 |= dark
                pool2 = np.maximum(pool2, light)
            rgb *= (1 - pool2)[:, None]
            rgb += c["deep"] * (pool2 * ~shade2 * (0.55 + 0.35 * flare) * alive)[:, None]
            meet = pool * pool2 * (0.75 + 0.25 * flare)
            rgb *= (1 - meet)[:, None]
            rgb += c["cold"] * (meet * ~(shade & shade2) * alive)[:, None]
    else:
        rest = 1 - s.drive
        shade, light = man(st["man"] / LAP, 0.105 + 0.015 * rest)
        flicker = 1 - 0.35 * rest * (np.sin(9.1 * f.t) * np.sin(5.3 * f.t) > 0.55)
        rgb += c["sodium"] * (light * ~shade * (0.38 + 0.22 * rest + 0.40 * flare) * flicker * alive)[:, None]

    # --- the arms
    n, a, b = st["axes"].T
    t = turn * TAU / 3
    hit = np.exp(-age / 0.35)
    steel = np.zeros(len(walk), np.float32)
    lean, out = np.sqrt(2 / 3), np.sqrt(1 / 3)  # an edge leaves the diagonal at 54.7 degrees
    size = 0.20 if loose else 0.15
    long = 2.7 if loose else 1.9
    for k in range(3):
        w = t + k * TAU / 3
        dx, dy = np.cos(w) * lean, np.sin(w) * lean
        along = n * out + a * dx + b * dy
        gap = np.sqrt(np.square(n - along * out) + np.square(a - along * dx) + np.square(b - along * dy))
        rod = inside(gap - size, 0.03) * (along < long) * (along > -0.2)
        if loose:
            much = 0.75
        else:  # one arm is the bright one, so you can see it go round
            much = (0.42 if k == 0 else 0.17) * (0.55 + 0.45 * s.drive) + (0.75 if k == 0 else 0.45) * hit
        steel = np.maximum(steel, rod * much)
    if loose:  # the wheel's rims fly off across the cube
        rim = (st["far"] / 1.9 - st["spin"]) % 1.0
        rim = np.clip((0.045 - np.abs(rim - 0.045)) * 45, 0, 1) * (st["far"] > 0.5)
        steel = np.maximum(steel, rim * (0.9 - 0.10 * st["far"]))
    steel = np.maximum(steel, st["hub"] * (0.35 + 0.6 * max(hit, ear.thump * loose)))
    rgb *= (1 - np.minimum(1, 1.3 * steel))[:, None]
    rgb += c["steel"] * (1.15 * steel * alive)[:, None]
    if s.since < 2:
        rgb += c["cold"] * (skin(st["far"] - 2.6 * s.since, 0.22) * (1 - s.since / 2))[:, None]
    rgb *= s.light
