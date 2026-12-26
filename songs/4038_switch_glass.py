"""Glass that goes milky at a switch, and a woman in violet on the other side of it. The front of
the cube is the pane. She's a hard-edged block of violet cut out of its rails and posts, and each
word he sings puts her somewhere else along it; where she was softens to a mauve smear, a thumbprint,
nothing. Breath fogs the glass from the floor up with the voice and a clap wipes it.

At the drop the switch jams. On the bass the pane flicks milk, clear, milk, clear, and in every
clear beat she's caught sharp and very close, holding a different half of the frame. Eight bars on,
the pane splits and she and the fog swap sides; then the fog comes in slats; then it wins, and
all that's left of her is a black shape moving through pearl.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Faded", "artist": "ZHU", "bpm": 125.0, "seconds": 223}
SWATCHES = {"her": "#7a10ff", "edge": "#d58cff", "smear": "#8a4a9c", "milk": "#e6e2f2", "blush": "#ff9fc0"}
INK = {name: i for i, name in enumerate(SWATCHES)}
SPOTS = (-1.0, -0.30, 0.42, 1.0, 0.18, -0.55)      # where she stands along the glass
CLOSE = (-0.95, 0.95, 0.0, -0.45, 0.95, -0.95, 0.45, 0.0)


def setup(cube):
    at = Place(cube)
    x, z, y = (v.astype(np.float32) for v in (at.x, at.z, at.up))
    front = z > 0.6
    sides = (np.abs(x) > 0.6) & ~front & (z > -0.6)
    return {"hero": Hero("voice", 280, 1300), "bass": Hero("bass", 45, 240), "score": Score(),
            "x": x, "y": y, "z": z, "front": front.astype(np.float32), "sides": sides.astype(np.float32),
            "back": (z < -0.6).astype(np.float32), "ink": np.zeros((len(SWATCHES), cube.n), np.float32),
            "wave": (0.05 * np.sin(4.1 * x + 1) + 0.035 * np.sin(9.7 * x + 2 * z)).astype(np.float32),
            "grain": at.grain, "spot": 0, "ghosts": [], "fog": 0.0, "wipe": 9.0, "flick": 0,
            "age": 9.0, "drift": 0.0, "gap": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, front = st["hero"], st["x"], st["y"], st["front"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass = st["bass"].hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["ghosts"].clear()
        st["fog"] = 0.0
    w = st["ink"]
    w.fill(0)
    alive, storm = min(1.0, 3 * f.energy), s.storm
    st["drift"] += beats
    st["age"] += beats
    st["gap"] += beats
    st["wipe"] += beats
    jammed = storm > 0.5

    # --- the quiet glass: she moves with his words and leaves a mark each time ---
    quiet = 1 - np.clip(storm * 2 - 0.4, 0, 1)
    if h.note and not jammed and st["gap"] > 0.9:
        st["ghosts"] = st["ghosts"][-3:] + [[0.0, SPOTS[st["spot"]]]]
        st["spot"] = (st["spot"] + 1) % len(SPOTS)
        st["gap"] = 0.0
    if ear.snap and not jammed:
        st["wipe"] = 0.0
    if quiet > 0.01:
        want = 0.02 + 0.55 * h.level * h.shine + 0.18 * ear.rumble
        st["fog"] += (want - st["fog"]) * (1 - np.exp(-beats / (0.9 if want > st["fog"] else 1.8)))
        fog = st["fog"] * min(1.0, 0.45 + 0.4 * st["wipe"])
        breath = np.clip((fog - y + st["wave"] * (1 + np.sin(0.8 * st["drift"]))) * 4, 0, 1)
        w[INK["milk"]] += breath * (0.30 + 0.12 * ear.thump) * quiet * alive * (front + 0.4 * st["sides"])
        for ghost in st["ghosts"]:
            ghost[0] += beats
            old = ghost[0]
            if old < 3:
                wide = 0.16 + 0.07 * old
                print_ = np.clip(1.2 - np.abs(x - ghost[1]) / wide, 0, 1) ** 1.5
                w[INK["smear"]] += print_ * front * (0.8 * (1 - old / 3) ** 1.4 * quiet * alive * s.light)
        # Her: hard sides, a paler outline, and nearer when he's louder
        half = 0.17 + 0.13 * h.level
        gap = np.abs(x - SPOTS[st["spot"]])
        body = (gap < half) * front
        rim = body * (gap > half - 0.05)
        shown = (0.40 + 0.75 * h.level) * alive * quiet * s.hero_light
        w[INK["milk"]] *= (1 - 0.95 * body) * s.light
        w[INK["her"]] += body * shown
        w[INK["edge"]] += rim * (shown * 0.7)

    # --- the jammed switch ---
    if s.drop:
        st["flick"], st["age"] = 0, 0.0
    elif jammed and ear.beat:
        st["flick"] += 1
        st["age"] = 0.0
    if storm > 0.2:
        on = np.clip(storm * 2 - 0.4, 0, 1) * alive
        n, age = st["flick"], st["age"]
        milky = n % 2 == 1
        scene = (s.scene + (s.drops > 1)) % 4
        hit = np.exp(-age / 0.4)
        growl = 0.35 + 0.65 * bass.level
        spot = CLOSE[(n // 2) % len(CLOSE)]
        up = np.clip((min(1.15, 0.15 + age * 3.2) - y + st["wave"]) * 7, 0, 1)  # fog always from the floor
        if scene == 0:                                # the whole pane: fog, her, fog, her
            pane = front + 0.45 * st["sides"]
            fogged = up * pane if milky else np.zeros_like(y)
            gap = np.abs(x - spot)
            body = (gap < 0.80) * front * (not milky)
        elif scene == 1:                              # split down the middle, swapping
            left = (x < 0) == (n % 2 == 0)
            fogged = up * left * (front + 0.5 * st["sides"])
            gap = np.abs(x - (0.62 if n % 2 == 0 else -0.62))
            body = (gap < 0.42) * front
        elif scene == 2:                              # slats, sliding up a notch every beat
            slat = (y * 3.5 + x * 0.5 - (n + min(1.0, age * 4)) * 0.25) % 1.0
            fogged = (slat < 0.45) * (front + 0.5 * st["sides"])
            gap = np.abs(x - spot)
            body = (slat > 0.55) * (gap < 0.75) * front
        else:                                         # the fog wins. She's a hole in it.
            fogged = np.clip(0.72 + 6 * st["wave"] * np.sin(st["drift"] * 0.8) + 0.3 * hit, 0, 1) * front
            old, new = CLOSE[(n - 1) % len(CLOSE)], CLOSE[n % len(CLOSE)]
            gap = np.abs(x - (old + (new - old) * min(1.0, age * 2.5)))
            fogged = fogged * (gap > 0.40)
            body = (gap < 0.40) * (gap > 0.33) * front
        w[INK["milk"]] += fogged * (on * (0.34 + 0.34 * hit + 0.18 * growl))
        w[INK["blush"]] += fogged * (on * 0.25 * hit * (1 - y))
        w[INK["her"]] += body * (on * (0.75 + 0.55 * growl))
        w[INK["edge"]] += body * (on * (0.30 * hit + 0.25 * h.shine * h.level))
        # The click itself: a hard violet spark along the back of the room, so the depth shows
        w[INK["her"]] += st["back"] * (np.abs(x + spot) < 0.3) * (on * 0.6 * hit)
        # The clap leaves a thumbprint low on each post
        thumb = np.clip(1.4 - np.abs(y - 0.42) / 0.13, 0, 1) * (np.abs(x) > 0.82) * front
        w[INK["blush"]] += thumb * (on * ear.crack * 0.9)
    if quiet < 0.01:
        w *= s.light
    rgb += w.T @ np.array([c[name] for name in SWATCHES], np.float32)
