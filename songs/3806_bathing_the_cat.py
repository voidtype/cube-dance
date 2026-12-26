"""Bathing the cat. A white enamel tub with an inch of pale blue waits on the floor, and above it the cat has turned
itself into a star: four stiff legs braced against four posts, white claws out, two lime eyes on the crowd. The
synth pushes from above in cobalt, the cat drops a notch and scrabbles back up, and a snare is three white claw
marks slashed across the front. Now and then it gets loose and tears round every edge. When the weight comes back
after the quiet part it goes in: a bar of nothing but foam, then two soaked streaks with furious eyes.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kicking & Screaming", "artist": "The Presets", "bpm": 128.98, "seconds": 344}
SWATCHES = {"enamel": "#e8f2ff", "water": "#4fb4ff", "push": "#1b3cff", "fur": "#4a3a78", "lime": "#a4ff00", "foam": "#d4ecff"}
# A way round every edge that is hardly ever off the front. Corners are numbered x, y, z: 3 is top left, 7 top right.
TOUR = (3, 7, 5, 1, 3, 7, 6, 4, 5, 1, 0, 2, 3)
LEGS = len(TOUR) - 1


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    at = Place(cube)
    rng = cube.rng
    blobs = cube.xyz[rng.integers(0, cube.n, 70)] / 1.3  # bubbles sit on the frame, big and small
    size = rng.uniform(0.10, 0.34, 70)
    foam = (np.linalg.norm(cube.xyz[:, None] / 1.3 - blobs[None], axis=2) / size).min(axis=1)
    slashes = []
    for tilt in (0.75, -0.75, 1.9, -1.9):  # three claws, four ways to swipe
        line = (x + tilt * y) / np.hypot(1, tilt) + 0.12 * z
        slashes.append((np.abs(line) < 0.075) | (np.abs(np.abs(line) - 0.40) < 0.075))
    return {"hero": Hero("bass", 60, 420), "score": Score(), "x": x, "y": y, "z": z,
            "front": np.where(z > 0.75, 1.0, np.where(z > -0.75, 0.65, 0.4)).astype(np.float32),
            "face": (z > 0.75).astype(np.float32), "post": ((np.abs(x) > 0.68) & (np.abs(z) > 0.68)).astype(np.float32),
            "foam": foam.astype(np.float32), "slashes": [v.astype(np.float32) for v in slashes],
            "swipe": (x * 0.5 + 0.5).astype(np.float32), "fuzz": at.grain,
            "legs": [cube.route(a, b) for a, b in zip(TOUR[:-1], TOUR[1:])],
            "h": 0.45, "press": 0.0, "slash": 9.0, "which": 0, "run": 0.0, "splash": 0.0, "wag": 0.0, "scene": 0.0, "blink": 0.0,
            "beats": 0.0,
            "calm": 0.0, "since": 999.0, "dives": 0, "dim": 1.0}


def streak(st, rgb, c, head, long, bright, eyes):
    """A wet cat going flat out: eyes first, a ribbed body, then the scratches it leaves."""
    first = int(np.floor(head))
    for back in range(int(long) + 4):
        leg = first - back
        idx, along = st["legs"][leg % LEGS]
        gap = head - leg - along  # edges since the head went by
        body = (gap > 0.14) & (gap < long) & (np.sin(26 * gap) > -0.55)
        rgb[idx] += c["water"] * (body * bright * 0.8)[:, None]
        rgb[idx] += c["lime"] * (((gap > -0.02) & (gap < 0.20)) * bright * eyes)[:, None]
        torn = (gap > long) & (gap < long + 1.8) & (np.sin(50 * along) > 0.45)
        rgb[idx] += c["enamel"] * (torn * np.clip(1 - (gap - long) / 1.8, 0, 1) * bright * 0.7)[:, None]


def since_dive(st):
    return st["since"] < 2


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, front, face, post = st["hero"], st["x"], st["y"], st["front"], st["face"], st["post"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["slash"], st["calm"], st["since"], st["dives"] = 9.0, 0.0, 999.0, 0
    beats = float(f.dt / s.span)
    alive, drive = min(1.0, 3 * float(f.energy)), float(max(s.drive, ear.drive if s.opened >= 8 else 0))
    decay = lambda n: float(np.exp(-beats / n))
    st["beats"] += beats

    # In it goes: the weight is back after at least two quiet bars. This is quicker than waiting for a steady beat.
    st["since"] = min(999.0, st["since"] + beats)
    if s.drop and st["since"] > 20 or drive > 0.7 and st["calm"] > 8:
        st["since"], st["dives"], st["calm"] = 0.0, st["dives"] + 1, 0.0
    st["calm"] = st["calm"] + beats if drive < 0.6 else max(0.0, st["calm"] - 2 * beats) if drive > 0.7 else st["calm"]
    st["dim"] += ((0.2 if st["calm"] > 3 else 1.0) - st["dim"]) * (1 - decay(0.1 if since_dive(st) else 1.0))
    since, dives = st["since"], st["dives"]

    # Which game it is: holding on, holding on harder, loose, back in with bubbles
    act = (ear.beats // 32) % 4 if not dives else 2 + int(since // 32) % 4  # 2 3 4 5 after the drop
    plunge = float(np.clip(1.25 - since / 8, 0, 1)) if dives else 0.0
    loose = drive * (act in (2, 4)) if not dives else drive * (act in (2, 3, 5))
    if dives and since < 4:
        loose = 0.0
    st["scene"] += (float(loose) - st["scene"]) * (1 - decay(0.4))
    loose = st["scene"]
    hold = (1 - loose) * (1 - plunge)

    # --- the tub, and an inch of water that jumps up the posts on the kick ------------------------
    st["splash"] = 1.0 if ear.kick else st["splash"] * decay(0.5)
    wet = st["splash"] * drive
    tub = (y < -0.68) * front * alive
    rim = np.abs(x) > 0.82 + 0.1 * (1 - wet)
    rgb += c["enamel"] * (tub * rim * (0.28 + 0.6 * wet) * (1 - 0.6 * loose))[:, None]
    slop = np.sin(7 * x + 3 * st["beats"]) + np.sin(5 * st["z"] - 4 * st["beats"]) > 0.75
    rgb += c["water"] * (tub * slop * ~rim * (0.45 + 0.4 * wet))[:, None]
    drops = (y > -0.68) & (y < -0.68 + 0.55 * wet) & (st["fuzz"] > 0.45)
    rgb += c["water"] * (drops * post * front * alive * 0.9)[:, None]

    # --- three claws across the front on the snare --------------------------------------------------
    st["slash"] += beats
    if ear.snap and drive > 0.35:
        st["slash"], st["which"] = 0.0, st["which"] + 1
    if st["slash"] < 1.6:
        n = st["which"] % 4
        cut = np.clip((st["slash"] * 6 - (st["swipe"] if n % 2 else 1 - st["swipe"])) * 10, 0, 1)
        rgb += c["enamel"] * (st["slashes"][n] * (y > -0.68) * cut * front * (1 - st["slash"] / 1.6) ** 1.3 * drive * alive)[:, None]

    # --- the push from above, and the cat that won't go down -----------------------------------------
    if h.note:
        st["press"] = 1.0
        st["h"] = max(-0.40, st["h"] - 0.20)
    st["press"] *= decay(0.7)
    st["h"] = min(0.62, st["h"] + beats * (0.22 + 0.10 * (act == 1)))
    level = st["h"] + 0.03 * float(np.sin(23 * st["beats"])) * drive  # scrabbling
    if hold > 0.01:
        push = max(st["press"], 0.5 * float(h.level)) * hold * alive
        above = (y > level + 0.24) & (np.sin(20 * (y + 0.8 * st["beats"])) > 0.1 + 0.6 * (1 - st["press"]))
        rgb += c["push"] * (above * post * front * push * (0.35 + 0.65 * drive))[:, None]
        paw = np.abs(y - level) < 0.15
        rgb += c["fur"] * (paw * post * front * hold * alive)[:, None]
        claws = (np.abs((y - level) % 0.13 - 0.065) < 0.028) & (y > level - 0.02) & (y < level + 0.24)
        rgb += c["enamel"] * (claws * post * front * hold * alive)[:, None]
        # its tail, a bottle brush along the roof
        st["wag"] += beats * (0.25 + 0.5 * drive)
        tip = 0.75 * float(np.sin(np.pi * st["wag"]))
        brush = np.abs(x - tip) + 0.25 * st["fuzz"] < 0.28 + 0.10 * st["press"]
        rgb += c["fur"] * (brush * (y > 0.68) * (1 - face) * hold * alive)[:, None]

    # --- loose ------------------------------------------------------------------------------------------
    st["run"] = (st["run"] + beats * (0.85 + 0.55 * ear.thump)) % (LEGS * 50)
    if loose > 0.02:
        glare = 0.75 + 0.6 * float(h.level)
        streak(st, rgb, c, st["run"], 1.5, loose * alive, glare)
        if dives:
            streak(st, rgb, c, st["run"] + LEGS / 2, 1.5, loose * alive, glare)
        # the hands that nearly had it: the synth shoves at the top corners
        shove = post * front * (y > 1.0 - 0.75 * st["press"]) * st["press"]
        rgb += c["push"] * (shove * loose * alive * 0.9)[:, None]

    # --- foam: hard round bubbles ------------------------------------------------------------------------
    grow = plunge * (0.75 + 0.35 * ear.thump)
    if act in (3, 4) and drive > 0.3:
        grow = max(grow, 0.62 * drive * (0.7 + 0.5 * ear.thump))
    if grow > 0.05:
        bubble = np.clip((1.15 * grow - st["foam"]) * 9, 0, 1) * np.where(st["foam"] < 0.55 * grow, 0.45, 1.0)
        rgb += (c["foam"] * (0.55 + 0.45 * plunge)) * (bubble * front * alive)[:, None]
    # In the quiet part all but the cat goes dark
    rgb *= float(s.light) * (0.25 + 0.75 * drive) * st["dim"]

    # --- two lime eyes, always on the crowd, wide when it's pushed ----------------------------------------
    st["blink"] = st["blink"] - beats if st["blink"] > -15 else 0.4
    if st["blink"] <= 0 or drive > 0.5:
        look = 0.10 * float(np.sin(0.4 * st["beats"])) * hold
        wide = 0.09 + 0.10 * max(st["press"], 0.4 * float(h.level))
        eyes = (np.abs(np.abs(x - look) - 0.42) < wide) * (y > 0.68) * face
        show = max(hold, 0.0) * alive * float(s.hero_light)
        rgb *= (1 - 0.9 * eyes * show)[:, None]
        rgb += c["lime"] * (eyes * show)[:, None]
