"""One more tattoo, just the one. The front left post is a bare arm in warm brown and a steel-blue needle buzzes
up it, leaving black-green bands, thorns and swallows with sore pink round every fresh line. The other arm asks
for some too. At the drop the skin runs out and the needle doesn't care: several of them race on round the roof,
the far post and the floor, leaping on every kick, while each snare makes all the ink itch. What's drawn stays."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Addicted", "artist": "Seba", "bpm": 175, "seconds": 394}
SWATCHES = {"skin": "#b0622c", "ink": "#0fa468", "sore": "#ff3f74", "steel": "#b9dcff"}
OLD = 200.0


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # Round a face from the bottom of the left post: up it 0-1, the roof 1-2, down the right post 2-3, the floor 3-4
    left, roof, right = (-x >= np.abs(y)), (y > np.abs(x)), (x >= np.abs(y))
    lap = np.where(left, (y + 1) / 2, np.where(roof, 1 + (x + 1) / 2, np.where(right, 2 + (1 - y) / 2, 3 + (1 - x) / 2)))
    deep = (at.edge != -1) & (np.abs(z) < 0.72)  # the four edges that run away from the crowd
    corner = np.where(x < 0, np.where(y < 0, 0, 1), np.where(y < 0, 3, 2))
    lap = np.where(deep, corner + 0.35 * (1 - z), lap) % 4
    far = (~deep) & (z < 0)
    lap = np.where(far, (lap + 0.5) % 4, lap).astype(np.float32)
    weight = np.where(deep, 0.6, np.where(far, 0.24, 1.0)).astype(np.float32)
    # Which side of the truss a strip is on, so a pattern can lean across it
    outer = np.where(np.maximum(np.abs(x), np.abs(y)) > 0.93, 0.5, -0.5) + np.where(np.abs(z) > 0.93, 0.25, -0.25)
    f = lambda v: v - np.floor(v)
    bands = f(lap * 5) < 0.45
    thorns = np.abs(f(lap * 6 + 0.5 * outer) - 0.5) < 0.24
    swallow = np.abs(f(lap * 3 + 0.55 * np.abs(outer)) - 0.5) < 0.23
    scales = f(lap * 8 + outer) < 0.45
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "lap": lap, "weight": weight,
            "front": (~deep) & (z > 0), "far": far, "flash": np.stack((bands, thorns, swallow, scales)).astype(np.float32),
            "ink": np.zeros(cube.n, np.float32), "age": np.full(cube.n, OLD, np.float32), "grain": at.grain,
            "heads": np.array([0.0, 1.33, 2.67]), "leap": 0.0, "kick": 0.0, "itch": 0.0, "skin": 1.0, "buzz": 0.0,
            "second": 0.0, "n": 0, "dir": 1.0, "wide": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span * (0 if f.freeze else 1)
    way = -1 if f.reverse else 1
    lap, age, heads = st["lap"], st["age"], st["heads"]
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    wild = storm > 0.35 or s.drops > 0 and s.drive > 0.6
    beating = s.drive > 0.4
    scene = (s.scene + s.drops - 1) % 4 if wild else 0
    if f.discontinuity:
        age[:] = OLD
        st.update(leap=0.0, kick=0.0, itch=0.0)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    age += beats
    np.minimum(age, OLD, out=age)
    st["kick"] *= np.exp(-beats / 0.5)
    st["itch"] *= np.exp(-beats / 0.45)
    if ear.kick:
        st["kick"], st["leap"] = 1.0, 1.0
        st["n"] += 1
    if ear.snap and beating:
        st["itch"] = 1.0
    st["leap"] *= np.exp(-beats / 0.3)
    ease("skin", 0.0 if wild else 1.0, 0.4 if wild else 4.0)
    ease("second", 1.0 if beating and s.opened > 24 or s.drops else 0.0, 3.0)
    ease("wide", 1.0 if wild else 0.0, 0.3 if wild else 3.0)
    kind = st["flash"][scene if wild else (s.opened // 16 + s.drops) % 4]
    st["buzz"] += beats * 41

    def draw(where):
        age[where] = 0.0
        st["ink"][where] = kind[where]

    # --- the needles ---
    if s.drop:  # it jumps off the arm and stabs every corner at once
        draw((np.abs(lap - np.round(lap)) < 0.22))
        st["heads"] = heads = np.array([0.0, 1.0, 2.5]) + 0.05
    if wild and scene == 2:  # no more lines, just stabs: one place a kick, wherever it likes
        if ear.kick or ear.snap:
            heads[:] = (np.floor(np.array([0.0, 1.0, 2.0]) * 4 / 3 + st["n"] * 1.37) + 0.5 + 0.3 * np.sin(st["n"] * 2.1)) % 4
        spot = np.min([np.abs((lap - p + 2) % 4 - 2) for p in heads], axis=0)
        draw(spot < 0.10 + 0.34 * (1 - st["leap"]) * (st["kick"] > 0.15))
    elif wild:
        go = beats * (0.16 + 1.1 * st["leap"])
        signs = (1, 1, 1) if scene in (0, 3) else (1, -1, 1)  # or they cross each other
        for i, sign in enumerate(signs):
            step = go * sign * way * (1.4 if scene == 3 else 1.0)
            a = heads[i] if step >= 0 else heads[i] + step
            draw((lap - a) % 4 <= abs(step) + 0.02)
            heads[i] = (heads[i] + step) % 4
    else:  # one needle on the arm, up and down, and later its twin on the other arm
        speed = 0.05 + 0.35 * st["leap"] * s.drive + 0.10 * h.level
        heads[0] = heads[0] if heads[0] < 1.2 else 1.0  # back from the far side to the shoulder
        step = beats * speed * st["dir"] * way
        new = float(np.clip(heads[0] + step, -0.08, 1.12))
        low, high = min(new, heads[0]), max(new, heads[0])
        st["dir"] = -1.0 if new >= 1.1 else 1.0 if new <= -0.06 else st["dir"]
        heads[0] = new
        there = st["front"] & (lap >= low - 0.01) & (lap <= high + 0.01)
        if st["second"] > 0.5:
            there |= st["front"] & (3 - lap >= low - 0.01) & (3 - lap <= high + 0.01)
        draw(there)
        heads[1:] = (3 - new, 9.0) if st["second"] > 0.5 else (9.0, 9.0)

    # --- bare skin: one arm, then two. The muscle moves with the kick ---
    ink, weight = st["ink"], st["weight"] * np.where(st["front"], 1.0, 0.25 + 0.75 * st["wide"])
    drawn = (age < OLD - 1) * ink
    if st["skin"] > 0.01:
        arm = st["front"] * ((lap < 1.13) + (lap > 3.87) + ((lap > 1.87) & (lap < 3.13)) * st["second"])
        flex = 0.34 + 0.30 * st["kick"] * s.drive * (np.abs(lap % 2 - 0.55) < 0.3) + 0.10 * h.level
        rgb += (arm * flex * (1 - 0.95 * drawn) * st["skin"] * alive)[:, None] * c["skin"]
    # --- the ink: it stays, it darkens as it heals, and the bass runs under it ---
    healed = np.exp(-age / (7.0 if wild else 40.0))
    glow = ((0.16 - 0.10 * st["wide"]) + 0.60 * healed) * (0.55 + 0.45 * ear.rumble) * (age < OLD - 1)
    itch = st["itch"] * (0.35 + 0.65 * st["wide"])
    sore = np.clip(1.15 - age / (1.2 if wild else 3.0), 0, 1) ** 1.3 * weight
    rgb += (ink * glow * (1 - np.minimum(1, 1.6 * sore)) * weight * alive)[:, None] * c["ink"]
    # The itch: a snare lights the bare gaps between the lines, scratched in hard strokes
    scratch = (1 - ink) * (age < (5 if wild else 24)) * weight * itch
    rgb += (scratch * 0.75 * alive)[:, None] * c["sore"]
    # --- sore: hot right behind the needle, gone in a few beats ---
    rgb += (sore * (0.65 + 0.55 * st["kick"] * st["wide"]) * alive)[:, None] * c["sore"]
    rgb *= s.light

    # --- the needle itself: tiny, steel, never still ---
    shake = 0.018 * np.sin(st["buzz"] * 2.4)
    near = np.min([np.abs((lap - p - shake + 2) % 4 - 2) if p < 5 else np.full(lap.shape, 9.0) for p in heads], axis=0)
    dot = np.clip((0.055 * f.size + 0.03 * st["leap"] - near) * 60, 0, 1) * weight * (1 if wild else st["front"])
    dot = dot * alive * s.hero_light * (0.7 + 0.3 * max(h.level, st["kick"]))
    rgb *= (1 - dot)[:, None]
    rgb += (dot * 1.2)[:, None] * c["steel"]
