"""Coarse sandpaper on copper. A grey block scrubs back and forth along one rail of the front, a stroke a
beat, with its twin going the other way on the rail across from it. Every stroke throws a spray of tan grit
off the end, and where the block has been the bare copper shines and slowly dulls again. Every eight beats it
starts on fresh rails.

The drop switches on the belt sander. One long belt of coarse grit runs up the left front post, over the roof
rail, down the right one and home round the back, never breaking, lurching forward on every kick, with a hot
seam that comes round again and again. The front floor rail is the workpiece, ground to glowing copper. The snare
throws grit off the front corners. Later every other strip of the belt runs against its neighbour, then
the block comes back to scrub under the belt.

The rough bass is the pressure: each growl leans on the work, and it glows white-hot as wide as the growl is loud.
"""

import numpy as np

from cube_dance.program import colour
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ruff Stuff", "artist": "Justin Martin", "bpm": 123.0, "seconds": 327}
SWATCHES = {"grey": "#77808c", "tan": "#d8a25a", "copper": "#ff4a12", "hot": "#ffc07a", "dust": "#5c3216"}
LOOP = (1, 3, 7, 5, 4, 6, 2, 0, 1)  # the belt's way round, corner to corner
CELLS = 26  # grains of the belt along one edge
# The front rails in the order they're worked: which way they run, and which side they're on
RAILS = ((0, -1.0), (1, 1.0), (0, 1.0), (1, -1.0))


def setup(cube):
    at, rng = Place(cube), cube.rng
    belt = np.full(cube.n, -1.0)
    for leg, (a, b) in enumerate(zip(LOOP[:-1], LOOP[1:])):
        idx, along = cube.route(a, b)
        fresh = belt[idx] < 0
        belt[idx[fresh]] = leg + along[fresh]
    front = at.z > 0.72
    # Coarse: runs of a few grains that are bare, dull or sharp, different on each strip
    grit = np.repeat(rng.random((8, len(LOOP) * CELLS)), 2, axis=1)[:, :8 * CELLS]
    rails = [front & (np.abs((at.y if way == 0 else at.x) - side) < 0.28) for way, side in RAILS]
    corners = np.linalg.norm(cube.xyz[:, None] - cube.corner_xyz[[1, 3, 5, 7]][None], axis=2).min(axis=1)
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "at": at, "belt": belt, "on_belt": belt >= 0, "grit": grit.astype(np.float32),
        "strip": at.run % 8, "against": np.where(at.run % 2, 1.0, -1.0), "rails": rails, "off": corners.astype(np.float32),
        "work": front & (at.y < -0.72), "near": np.where(at.z > 0.72, 1.0, np.where(at.z > -0.72, 0.6, 0.35)).astype(np.float32),
        "wear": np.zeros(cube.n, np.float32), "strokes": 0, "from": -0.7, "to": 0.7, "age": 9.0, "roll": 0.0, "burst": 9.0, "power": 0.0,
        "grain": np.repeat(rng.random(cube.n // 5 + 1), 5)[:cube.n].astype(np.float32),
        "metal": np.array([colour(SWATCHES[k]) for k in ("grey", "tan", "copper", "hot", "dust")]),
    }


def render(f, rgb):
    m, h, g = f.state, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["wear"][:] = 0
        m.update(age=9.0, burst=9.0, power=0.0)
    alive = min(1.0, 3 * f.energy)
    # The belt takes a moment to run down, so a short gap in the drums doesn't stop it
    m["power"] = max(float(np.clip(3 * max(s.storm, s.drive * (s.drops > 0)) - 1.2, 0, 1)), m["power"] * np.exp(-beats / 5))
    full = m["power"]
    scene = (s.scene + s.drops - 1) % 3 if s.drops else 0
    near, wear, grain = m["near"], m["wear"], m["grain"]
    growl = h.level * alive

    # --- the beat: another stroke -----------------------------------------------------------
    m["age"] += beats
    m["burst"] += beats
    if ear.beat:
        m["strokes"] += 1
        m["from"], m["to"], m["age"] = m["to"], -m["to"], 0.0
    if ear.snap:
        m["burst"] = 0.0
    go = min(1.0, m["age"] / 0.55)
    place = m["from"] + (m["to"] - m["from"]) * go * go * (3 - 2 * go)
    kick = float(np.exp(-m["age"] / 0.35))
    grey, tan, copper, hot, dust = np.zeros((5, f.cube.n), np.float32)

    # --- the block ------------------------------------------------------------------------------
    by_hand = max(1 - full, 0.9 * (scene == 2))
    wear *= np.exp(-beats / 4)
    if by_hand > 0.02:
        turn = (m["strokes"] // 8) % 4
        pairs = ((turn, place),) if full > 0.5 else ((turn, place), ((turn + 2) % 4, -place))
        for one, spot in pairs:
            way, side = RAILS[one]
            rail, along = m["rails"][one], g.x if way == 0 else g.y
            gap = np.abs(along - spot)
            block = rail & (gap < 0.27)
            wear[block] = np.minimum(1.0, wear[block] + 4.0 * beats)
            solid = block * (0.75 + 0.25 * (grain > 0.5)) * by_hand * alive
            grey += solid
            # its working edge heats up as the growl leans on it
            hot += (rail & (np.abs(gap - 0.27) < 0.05 + 0.10 * growl)) * by_hand * (0.25 + 0.95 * growl)
            # and grit sprays off the end of the stroke, on round the corner
            far = np.hypot(along - np.sign(m["to"] if spot == place else -m["to"]) * 0.55, (g.y if way == 0 else g.x) - side)
            fly = np.maximum(m["age"] - 0.3, 0)
            spray = (np.abs(far - 2.2 * fly) < 0.10 + 0.30 * fly) & (grain > 0.45 + 0.3 * fly) & ~block & (fly > 0) & (fly < 0.9)
            tan += spray * near * by_hand * alive * (1.1 - fly) * (0.3 + 0.7 * s.drive)
        copper += wear * (wear > 0.24) * near * alive * (1 - 0.6 * full) * (0.12 + 0.55 * wear + 0.15 * ear.rumble) * (grey == 0)
        # What hasn't been touched stays rough and dull, and rattles with the bass
        dust += (grain > 0.86) * (wear < 0.1) * near * alive * (1 - full) * (0.25 + 0.75 * ear.rumble * s.drive)

    # --- the belt ----------------------------------------------------------------------------------
    m["roll"] += beats * full * (0.55 + 1.1 * kick + 0.7 * growl)
    if full > 0.02:
        on, belt, k = m["on_belt"], m["belt"], full * alive
        run = m["against"] * m["roll"] if scene == 1 else m["roll"]
        spot = (belt - run) % 8.0
        cell = np.minimum((spot * CELLS).astype(int), 8 * CELLS - 1)
        grit = m["grit"][m["strip"], cell]
        k = k * on * near
        tan += ((grit > 0.56) & (grit < 0.80)) * k * (0.60 + 0.40 * kick)
        dust += ((grit > 0.38) & (grit <= 0.50) & (near == 1)) * k * 0.7
        copper += (grit >= 0.80) * k * (0.85 + 0.40 * kick)
        # the glued seams, two to a belt
        seam = (spot % 4.0) < 0.24
        hot += seam * k * 1.1
        # the workpiece under it
        work = m["work"] * full * alive
        teeth = (g.x * 7 + 2 * m["roll"]) % 1.0 < 0.55 + 0.45 * growl
        copper += work * teeth * (0.55 + 0.55 * kick) * (scene != 2)
        hot += work * (np.abs(g.x) < 0.08 + 0.55 * growl ** 2) * h.shine * (0.35 + 0.65 * growl)
        tan *= 1 - 0.8 * (hot > 0.4)

    # Grit off the corners with the snare
    t = m["burst"]
    if t < 1.1:
        off = m["off"] / 1.3
        fling = (np.abs(off - 1.1 * t) < 0.09 + 0.10 * t) & (grain > 0.35 + 0.4 * t)
        tan += fling * near * alive * (0.3 + 0.7 * s.drive) * (1.25 - t)
        hot += fling * (grain > 0.85) * near * alive * (1.1 - t) * full

    # --- switched on -----------------------------------------------------------------------------------
    if s.since < 2.5:  # a white-hot bite runs the whole belt once, dragging the grit on behind it
        head = 8 * (s.since / 2.5) ** 1.5
        lead = head - m["belt"]
        shown = (lead > 0) | m["work"]
        for metal in (grey, tan, copper, dust):
            metal *= np.where(shown, 1.0, 0.1)
        hot += (np.abs(lead) < 0.45) * m["on_belt"] * 1.2
        hot += m["work"] * float(np.exp(-s.since / 0.5))

    light = np.stack((grey, tan, copper, hot * s.hero_light / max(s.light, 0.02), dust), 1) @ m["metal"]
    rgb += (light * s.light).astype(np.float32)
