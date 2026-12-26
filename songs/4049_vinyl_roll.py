"""A roll of dance floor, laid in a hurry. A fat bolt of black and white vinyl comes over the roof from the back,
down the front posts and under, a nudge for each synth poke, leaving big hard checks behind it that swap over on
the beat. Each snare zips hot pink tape down one side of the front, and cobalt feet stamp left, right, left, right.
At the chorus the last strip slaps flat and the whole floor becomes a tray: it slams down at the front, the feet
slide down it to the crowd, and it tips back up for another go. The second chorus tips it sideways as well."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ready For The Floor", "artist": "Hot Chip", "bpm": 128.98, "seconds": 234}
SWATCHES = {"vinyl": "#f4f7ff", "tape": "#ff0f7b", "cobalt": "#0a35ff", "old": "#5b35d6"}
VINYL, TAPE, COBALT, OLD = range(4)


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    roof, floor, front = y > 0.86, y < -0.86, z > 0.8
    # How far along the vinyl each light is: over the roof 0-1, down the front 1-2, under 2-3. The back posts have none.
    laid = np.where(roof, (z + 1) / 2, np.where(front & ~floor, 1 + (1 - y) / 2, np.where(floor, 2 + (1 - z) / 2, -1)))
    check = (np.floor(laid * 4 + 0.001) + np.floor((x + 1) * 1.999)) % 2
    # The front frame as four sides, each with its own way along for the tape
    sides = [(front & roof, (x + 1) / 2), (front & (x > 0.8), (1 - y) / 2),
             (front & floor, (1 - x) / 2), (front & (x < -0.8), (1 + y) / 2)]
    sole = (np.abs(x) > 0.08) & (np.abs(x) < 0.90) & (np.abs(np.abs(x) - 0.38) > 0.05)  # a toe and a heel
    return {"hero": Hero("lead", 300, 950), "score": Score(), "x": x, "y": y, "z": z, "front": front, "floor": floor, "roof": roof,
            "laid": laid.astype(np.float32), "check": check > 0.5, "on": laid >= 0, "sides": sides, "sole": sole, "left": x < 0,
            "far": (0.55 + 0.45 * front).astype(np.float32), "post": g.post & ~front,
            "roll": 1.0, "to": 1.0, "layer": 0, "turn": 0.0, "tape": [], "side": 0, "foot": 0, "stamp": 0.0, "poke": 0.0,
            "flip": 0, "tray": 0.0, "slap": 0.0, "wind": 0.0}


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    x, y, z, front, floor, roof, laid = (st[k] for k in ("x", "y", "z", "front", "floor", "roof", "laid"))
    beats, alive, drive = dt / s.span, min(1.0, 3 * f.energy), s.drive
    if f.discontinuity:
        st.update(tape=[], tray=0.0, slap=0.0, roll=1.0, to=1.0)
    chorus = s.drops > 0 and s.since < 32 or s.storm > 0.75
    if s.drop:
        st["slap"], st["tray"], st["foot"] = 1.0, 0.0, 0
    if ear.beat:
        st["foot"] += 1
        st["stamp"] = 1.0
        st["flip"] = st["foot"] // 2
    st["stamp"] *= np.exp(-beats / 0.7)
    st["slap"] *= np.exp(-beats / 1.2)
    st["poke"] *= np.exp(-beats / 0.45)

    # Each poke nudges the bolt on. It creeps between them, and starts a fresh layer when it's all down.
    if h.note and st["poke"] < 0.6:
        st["to"] += 0.085
        st["poke"] = 1.0
    st["to"] += beats * (0.02 + 0.05 * drive)
    if st["to"] >= 3.1:
        st["to"], st["roll"], st["layer"] = 0.7, 0.6, st["layer"] + 1
    st["roll"] += (st["to"] - st["roll"]) * (1 - np.exp(-beats / 0.15))
    st["wind"] += beats * 0.25 + (st["poke"] > 0.6) * beats

    ink = np.zeros((4, len(x)), np.float32)
    swap = (st["flip"] + st["layer"]) % 2 == 1
    white = st["check"] ^ swap
    new = laid < st["roll"]
    far = st["far"]
    quiet = 0.45 + 0.55 * drive

    if chorus:
        # The tray: a thick sheet right through the cube. Down with a slam on the bar, up again by its end.
        st["tray"] += beats
        bar = st["tray"] % 4
        lean = 1 - 2 * min(1.0, bar / 0.22) if bar < 2 else -np.cos(np.pi * (bar - 2) / 2)
        second = s.drops > 1
        slant = (0.0, 0.75, 0.0, -0.75)[int(st["tray"] // 4) % 4] if second else 0.0
        sheet = lean * 0.93 * (z * (1 - 0.35 * abs(slant)) + slant * x)
        gap = np.abs(y - np.clip(sheet, -0.96, 0.96))
        tray = gap < 0.30
        ink[VINYL] = tray * white * (0.9 * far)
        ink[OLD] = (gap > 0.46) * front * white * 0.6
        ink[TAPE] = (gap > 0.30) * (gap < 0.40) * (0.8 * far)
        # The feet slide down it, and land at the crowd's edge
        slide = -1 + 2 * min(1.0, bar / 1.0)
        feet = tray & (np.abs(z - slide) < 0.34) & (st["sole"] | (np.abs(x) > 0.8)) & (bar < 2.6)
        ink *= 1 - feet
        ink[COBALT] = feet * 1.0
        # When it's up, the kick still stamps the ground
        ground = floor & front & st["sole"] & (st["left"] == (st["foot"] % 2 == 0)) & ~tray
        ink[COBALT] += ground * st["stamp"]
    else:
        ink[VINYL] = new * st["on"] * white * (far * quiet * (0.62 + 0.2 * st["stamp"]))
        ink[OLD] = ~new * white * (0.85 * far * quiet)
        # Cobalt feet, one each beat, from the front of the floor up onto the post
        shoe = (front | floor) & (y < -0.15) & (st["sole"] | (np.abs(x) > 0.8)) & (st["left"] == (st["foot"] % 2 == 0))
        shoe = shoe & (st["stamp"] > 0.12)
        ink *= 1 - shoe
        ink[COBALT] = shoe * (st["stamp"] ** 0.5 * drive)
        # and their echo on the back posts
        ink[COBALT] += st["post"] * (st["left"] == (st["foot"] % 2 == 0)) * (y < 0.1) * (0.5 * st["stamp"] * drive)

    # Tape: a solid pink line zips down one side of the front, then lets go from its tail
    if ear.snap and (not st["tape"] or st["tape"][-1][0] > 0.6):
        st["tape"] = st["tape"][-2:] + [[0.0, st["side"] % 4]]
        st["side"] += 1
    for one in st["tape"]:
        one[0] += beats
        mask, along = st["sides"][one[1]]
        if one[0] < 1.8:
            strip = mask & (along < one[0] / 0.35) & (along > (one[0] - 1.0) / 0.7)
            ink *= 1 - strip
            ink[TAPE] += strip * (0.95 * max(0.35, drive))

    # The slap that starts the chorus: pink dust shoots up all four posts from the floor
    if st["slap"] > 0.05:
        up = -1 + 2.6 * (1 - st["slap"])
        dust = np.abs(y - up) < 0.22
        ink *= 1 - dust * st["slap"]
        ink[TAPE] += dust * st["slap"]
    ink *= s.light * alive * (0.80 + 0.20 * chorus)

    # The bolt: the poke itself, a fat bright roll with its end grain spinning
    if not chorus:
        near = np.abs(laid - st["roll"])
        bolt = st["on"] & (near < 0.10 + 0.05 * st["poke"])
        grain = ((x * 2 + st["wind"] + laid * 6) % 1.0) < 0.72
        shine = s.hero_light * alive * (0.6 + 0.4 * st["poke"])
        ink *= 1 - (st["on"] & (near < 0.20))
        ink[VINYL] += bolt * grain * shine
    elif st["poke"] > 0.05:
        # On the tray each poke rings out along the front rim
        rim = front & roof & (np.abs(np.abs(x) - 1.1 * (1 - st["poke"])) < 0.20)
        ink *= 1 - rim
        ink[VINYL] += rim * (s.hero_light * alive)
    rgb += ink.T @ np.stack([c["vinyl"], c["tape"], c["cobalt"], c["old"]])
    np.clip(rgb, 0, 1, out=rgb)
