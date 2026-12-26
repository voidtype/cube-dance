"""A gull breaking mussels on a concrete harbour wall, under a dirty yellow sky.

Two hard blue-black shells ride the front posts. Every kick hauls one higher, every snare lets go: it falls,
bounces, and orange cracks run out along the concrete from where it hit. Each try is carried higher, and the
growling bass prises the shells open so the raw orange shows. Before the drop the sky shuts down to a slit.
The drop is the throw that breaks: two huge halves skid to opposite corners with raw orange between them, and
then it rains shells. Every eight bars the split jumps to another line; the second drop breaks it in four.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Shellshock", "artist": "Noisia, Foreign Beggars", "bpm": 172, "seconds": 230}
SWATCHES = {"sky": "#c99a12", "smog": "#6b5a08", "shell": "#1238b8", "edge": "#6fa4ff", "flesh": "#ff4a08", "pearl": "#ffe2b0"}
RAIN = 12


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    rx = rng.choice([-1.3, -0.62, 0.0, 0.62, 1.3], RAIN)
    rz = np.where(np.arange(RAIN) % 3 < 2, 1.3, -1.3)
    off = [np.maximum(np.abs(x - a), np.abs(z - b)) for a, b in zip(rx, rz)]
    floor = [np.flatnonzero((y < -1.0) & (q < 0.9)) for q in off]
    # only the lights a shell on each post could ever touch
    reach = {(a, b): np.flatnonzero((np.abs(x - a) < 0.72) & (np.abs(z - b) < 0.72)) for a in (-1.3, 1.3) for b in (-1.3, 1.3)}
    return {"drops_on": [np.flatnonzero(q < 0.24) for q in off], "floor": floor, "ring": [q[i] for q, i in zip(off, floor)], "reach": reach,
            "hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "front": np.clip(0.54 + 0.46 * z / 1.3, 0.10, 1),
            "h": np.zeros(2), "v": np.zeros(2), "goal": np.zeros(2), "free": np.zeros(2, bool), "hit": np.full(2, 9.0),
            "top": 0.35, "turn": 0, "drift": 0.0, "open": 0.0, "skid": 0.0, "way": 0, "flip": 9.0,
            "ry": rng.uniform(-1.3, 2.2, RAIN), "rv": rng.uniform(0.75, 1.3, RAIN), "splash": np.full(RAIN, 9.0)}


def shell(x, y, z, cx, cy, cz, wide, tall, gape):
    """An upright mussel. Returns the two valves, and the flesh that shows where they've been prised apart."""
    q = np.sqrt(((x - cx) / wide) ** 2 + ((y - cy) / tall) ** 2 + ((z - cz) / wide) ** 2)
    d = (q - 1) * wide
    lip = np.abs(y - cy) - gape
    return inside(np.maximum(d, -lip), 0.02), inside(np.maximum(d, lip), 0.02), np.clip(1 - np.abs(d) / 0.07, 0, 1)


def render(f, rgb):
    st, c, hero = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, hero)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["h"][:] = st["v"][:] = st["goal"][:] = 0
        st["free"][:] = False
        st["hit"][:] = st["splash"][:] = 9.0
        st["top"], st["flip"], st["skid"] = 0.35, 9.0, 0.0
    storm = float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    alive = min(1.0, 3 * f.energy)
    busy = alive * (0.45 + 0.55 * s.drive)
    brace = float(np.clip((8 - s.togo) / 7, 0, 1)) if s.togo < 8 else 0.0  # the sky shuts before a drop
    st["drift"] += beats
    st["open"] += (hero.level - st["open"]) * (1 - np.exp(-f.dt / 0.04))
    gape = st["open"]
    st["flip"] += beats
    st["hit"] += beats
    st["splash"] += beats
    if s.drop:
        st["skid"], st["way"], st["flip"] = 0.0, s.drops, 0.0
        st["top"] = 0.35
        st["ry"][:] = 1.4 + 2.6 * st["at"].lane[:RAIN] + 0.22 * np.arange(RAIN)

    # --- the sky: hard strata of yellow smog sliding past each other, only above the wall ------------------
    level = -0.15 + 1.15 * brace
    band = np.sin(y * 7.5 + 0.9 * np.sin(x * 1.7 + st["drift"] * 0.20) + st["drift"] * 0.11)
    sky = ((y > level) & (band > 0.25)) * st["front"] * (0.26 + 0.20 * ear.voice) * alive
    sky *= (1 - 0.85 * storm)
    cover = np.zeros_like(x)
    glow = np.zeros_like(x)
    blue = np.zeros_like(x)
    rim = np.zeros_like(x)

    if storm < 0.95:
        # --- carried up, let go, bounced ------------------------------------------------------------------
        if ear.kick or (ear.beat and s.drive < 0.4):
            k = st["turn"] % 2
            st["free"][k] = False
            st["goal"][k] = min(1.0, max(st["goal"][k], st["h"][k]) + 0.55 * st["top"] + 0.12)
        if ear.snap and st["h"].max() > 0.12:
            k = int(st["h"].argmax())
            st["free"][k], st["v"][k], st["goal"][k] = True, 0.0, 0.0
            st["turn"] = k + 1  # the other one goes up next
            st["top"] = min(1.0, st["top"] + 0.03)
        for k in (0, 1):
            if st["free"][k]:
                st["v"][k] -= 9.0 * beats
                st["h"][k] += st["v"][k] * beats
                if st["h"][k] <= 0:
                    st["h"][k] = 0.0
                    if st["v"][k] < -0.7:
                        st["hit"][k] = 0.0
                    st["v"][k] = -0.42 * st["v"][k] if st["v"][k] < -0.7 else 0.0
            else:
                st["h"][k] += (st["goal"][k] - st["h"][k]) * (1 - np.exp(-beats / 0.16))
            side = -1.3 if k == 0 else 1.3
            cy = -0.85 + 1.65 * st["h"][k]
            for cz, dim in ((1.3, 1.0), (-1.3, 0.55)):
                sx = side if cz > 0 else -side  # the far pair is crossed over
                on = st["reach"][sx, cz]
                valve, flesh, lip = shell(x[on], y[on], z[on], sx, cy, cz, 0.62, 0.62 if cz > 0 else 0.4, 0.03 + 0.20 * gape)
                cover[on] = np.maximum(cover[on], np.maximum(valve, flesh))
                blue[on] = np.maximum(blue[on], valve * dim)
                rim[on] = np.maximum(rim[on], lip * valve * dim)
                glow[on] = np.maximum(glow[on], flesh * dim * (0.45 + 0.55 * gape))
            # orange cracks run out along the concrete from where it landed, and up the wall a little
            t = st["hit"][k]
            if t < 1.6:
                reach = 2.7 * (1 - np.exp(-t / 0.25))
                gap = np.abs(x - side) + 0.5 * (1.3 - z)
                jag = (np.sin(gap * 21 + k * 2) > -0.35 - 0.6 * (t < 0.3))
                glow = np.maximum(glow, (gap < reach) * (y < -1.02) * jag * (1 - t / 1.6))
        keep = busy * (1 - storm) * (1 - 0.55 * brace)
        rgb += np.outer(sky * (1 - cover), c["sky"])
        rgb += np.outer(blue * keep * (0.60 + 0.40 * ear.thump), c["shell"])
        rgb += np.outer(rim * keep * 0.55, c["edge"])
        rgb += np.outer(glow * keep, c["flesh"])

    if storm > 0.02:
        # --- it broke: two halves skidding apart, orange between ------------------------------------------
        way = st["way"] + s.scene
        if ear.snap and s.since > 1:
            st["flip"] = 0.0
        st["skid"] += (1 - st["skid"]) * (1 - np.exp(-beats / 0.45))
        a = (0.785, -0.785, 0.38, 1.2)[way % 4]
        jolt = np.exp(-st["flip"] / 0.5)
        u = x * np.cos(a) + y * np.sin(a) + 0.10 * np.sin(5 * (y * np.cos(a) - x * np.sin(a)) + way)  # a broken edge isn't straight
        w = y * np.cos(a) - x * np.sin(a)
        four = s.drops >= 2
        far = np.minimum(np.abs(u), np.abs(w)) if four else np.abs(u)
        wide = st["skid"] * (0.26 + 0.24 * gape + 0.36 * jolt) * (0.72 if four else 1.0)
        gap = far - wide
        raw = inside(gap, 0.015)
        ribs = 0.55 + 0.45 * (np.sin(w * 11 + st["drift"] * 1.6 * (1 if way % 2 else -1)) > -0.2)
        # the halves: only a thick rind of blue behind the broken edge, pearl on the edge itself
        rind = inside(np.abs(gap - 0.20) - 0.13, 0.015)
        pearl = inside(np.abs(gap - 0.03) - 0.035, 0.015)
        depth = st["front"]
        rgb += np.outer(raw * ribs * depth * (0.60 + 0.40 * gape) * storm, c["flesh"])
        rgb += np.outer(rind * depth * (0.45 + 0.45 * ear.thump) * storm, c["shell"])
        rgb += np.outer(pearl * depth * (0.45 + 0.55 * jolt) * storm, c["pearl"])
        # --- the rain of shells, and the orange each one leaves on the floor -------------------------------
        fall = beats * st["rv"] * (0.85 + 0.5 * ear.thump)
        st["ry"] -= fall
        down = st["ry"] < -1.3
        st["splash"][down] = 0.0
        st["ry"][down] += 3.1
        wet = np.zeros_like(x)
        burst = np.zeros_like(x)
        for j in range(RAIN):
            on = st["drops_on"][j]
            wet[on] = np.maximum(wet[on], inside(np.abs(y[on] - st["ry"][j]) - 0.17, 0.02))
            if st["splash"][j] < 0.7:
                on = st["floor"][j]
                burst[on] = np.maximum(burst[on], (np.abs(st["ring"][j] - st["splash"][j]) < 0.13) * (1 - st["splash"][j] / 0.7))
        rgb *= (1 - wet * storm)[:, None]
        rgb += np.outer(wet * storm * 0.95, c["edge"])
        rgb += np.outer(burst * storm, c["pearl"])
    rgb *= s.light * (0.15 + 0.85 * alive)
    np.clip(rgb, 0, 1, out=rgb)
