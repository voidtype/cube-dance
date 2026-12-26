"""Carry a ladder and nobody stops you. A long yellow ladder marches along the frame at shoulder height, its
rungs lighting each post they pass, with a splash of hi-vis orange under each end. A red and white barrier drops
across the front, sees it and lifts; a white torch swings over and nods. Each phrase the door behind is grander:
steel, green glass, red velvet. On the drop they've walked out on the main stage: hot silver beams slam on, the
ladder stands up across the whole front, a rung higher with every kick, and two orange gloves climb it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Act Like You Know", "artist": "Nero", "bpm": 174, "seconds": 340}
SWATCHES = {"ladder": "#ffc800", "hivis": "#ff4a00", "silver": "#c4dcff", "red": "#ff0818", "steel": "#5878a0",
            "glass": "#00b860", "velvet": "#c00030"}


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    side = np.abs(x) > np.abs(z)
    walk = np.where(~side & (z > 0), (x + 1) / 2, np.where(side & (x > 0), 1 + (1 - z) / 2,
                    np.where(~side, 2 + (1 - x) / 2, 3 + (z + 1) / 2)))
    front = z > 0.75
    return {
        "hero": Hero("lead", 360, 1000), "score": Score(), "x": x, "y": y, "z": z, "walk": walk, "front": front,
        "f": front.astype(np.float32), "depth": np.where(front, 1.0, 0.55), "post": p.post,
        "top": (y > 0.6) & ~p.post, "floor": (y < -0.6) & ~p.post, "turn": np.arctan2(x, y), "grain": p.grain,
        "plank": ((z * 2.5 + x * 1.5) % 1.0 < 0.55) & ~front,
        "pos": 0.0, "step": 0.0, "climb": 0.0, "rung": 0.0, "clock": 0.0, "torch": 0.8, "goal": 0.8, "sweep": 0.0, "hand": 0,
        "hands": np.array([-0.6, -0.2]), "roar": 0.0,
    }


def add(rgb, colour, much):
    lit = np.flatnonzero(much > 0.004)
    rgb[lit] += np.multiply.outer(much[lit].astype(np.float32), colour)


def march(st, rgb, c, much, depth):
    """Two ladders, one on each side of the building, so one is always coming."""
    y, u = st["y"], (st["walk"] - st["pos"]) % 2.0
    on = u < 1.24
    rung = on & (np.abs((u / 0.31) % 1.0 - 0.5) < 0.17)
    lift = st["top"] | (y > -0.15) & st["post"]
    stile = on & (st["top"] | (np.abs(y + 0.1) < 0.1))
    add(rgb, c["ladder"], np.maximum(rung & lift, 0.30 * (stile & (depth > 0.9))) * depth * much)
    feet = st["floor"] & ((np.abs(u - 0.18) < 0.13) | (np.abs(u - 1.06) < 0.13))
    add(rgb, c["hivis"], feet * depth * much)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, front, post = st["x"], st["y"], st["z"], st["front"], st["post"]
    if f.discontinuity:
        st.update(step=0.0, roar=0.0)
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    st["clock"] += beats
    clock = st["clock"]
    whistle = 0.72 + 0.4 * h.level
    hold = 0.35 + 0.65 * np.clip((s.togo - 1) / 15, 0, 1) if s.togo < 16 else 1.0
    show = float(np.clip(storm * 4 - 2.3, 0, 1))
    walkon = 1 - show

    # They walk in steps: each beat gives a push
    if ear.beat:
        st["step"] = 1.0
        if int(clock) % 8 < 2:
            st["goal"] = float(f.cube.rng.uniform(-2.6, 2.6))
    push = st["step"]
    st["step"] *= np.exp(-beats / 0.45)
    pace = 0.10 + 0.32 * push * max(drive, 0.35)

    if walkon > 0.02:
        st["pos"] = (st["pos"] + beats * pace) % 4.0
        level = walkon * alive * hold
        # The door behind, grander every eight bars
        door = ("steel", "glass", "velvet")[min(2, s.opened // 32) if s.drops == 0 else 2]
        add(rgb, c[door], st["plank"] * (level * (0.10 + 0.55 * ear.thump * drive)))
        # The barrier: down along the floor of the front, then up against the right post
        beat16 = clock % 16
        down = np.clip(beat16 / 1.0, 0, 1) if beat16 < 9 else np.clip(1 - (beat16 - 9) / 1.5, 0, 1)
        arm = front & (st["floor"] & (x > 1 - 1.15 * down) | (x > 0.8) & (y < 1 - 2 * down))
        stripe = ((x - y) * 2.2) % 1.0 < 0.5
        add(rgb, c["red"], (arm & stripe) * (level * 0.9))
        add(rgb, c["silver"], (arm & ~stripe) * (level * 0.35))
        # The torch: swings, stops, nods
        st["torch"] += (st["goal"] - st["torch"]) * (1 - np.exp(-beats / 0.8))
        nod = st["torch"] + 0.14 * np.sin(clock * np.pi) * (clock % 8 > 4)
        off = np.abs((st["turn"] - nod + np.pi) % (2 * np.pi) - np.pi)
        add(rgb, c["silver"], np.clip(1.8 - off / 0.16, 0, 1) * st["f"] * (level * (0.6 + 0.5 * ear.crack)))

    second = s.drops >= 2
    scene = s.scene % 3
    if show > 0.02:
        # The main stage: hot silver beams from the roof, chopped by the snare
        st["sweep"] += beats * (0.07 + 0.05 * second)
        way = 1 if s.scene % 2 else -1
        place = 0.8 * x * way + 0.65 * z + 0.45 * y
        beam = (place + st["sweep"]) % 0.9 < 0.27
        if second:
            beam = beam | ((0.65 * z - 0.8 * x * way + 0.45 * y - st["sweep"]) % 1.3 < 0.2)
        add(rgb, c["silver"], (beam & ~front) * (show * alive * (0.42 + 0.5 * ear.crack)))
        st["roar"] += (ear.air - st["roar"]) * (1 - np.exp(-beats / 0.5))
        clap = (st["grain"] + 0.15 * clock) % 1.0 < 0.07 * st["roar"]
        add(rgb, c["velvet"] if second else c["hivis"], (clap & ~front) * (show * 0.8))
        # The snare hits the top of the stage, the kick the boards
        add(rgb, c["silver"], (st["top"] & front) * (show * ear.crack * 0.95))
        add(rgb, c["hivis"], (st["floor"] & front) * (show * (0.06 + 0.94 * ear.thump)))
    rgb *= s.light

    # The ladder, on top of everything
    if walkon > 0.02:
        march(st, rgb, c, walkon * alive * whistle * s.hero_light, st["depth"])
    if show > 0.02:
        lit = show * alive * s.hero_light
        if ear.kick or s.drop:
            st["climb"] += 1.0
            st["hand"] ^= 1
            st["hands"][st["hand"]] += 0.42
            if st["hands"][st["hand"]] > 0.95:
                st["hands"][st["hand"]] = -0.95
        st["rung"] += (st["climb"] - st["rung"]) * (1 - np.exp(-beats / 0.14))
        if scene == 1:  # carried off across the stage at a run, twice the ladder
            st["pos"] = (st["pos"] + beats * 0.42) % 4.0
            march(st, rgb, c, lit * whistle, st["depth"])
        else:
            lean = 0.45 * np.sin(clock * np.pi / 8) if scene == 2 else 0.0
            high = y + lean * x
            rungs = ((high * 2.0 - 0.5 * st["rung"]) % 1.0 < 0.46) & post
            where = st["depth"] if second or scene == 2 else st["f"]
            rgb *= (1 - 0.9 * (front & post))[:, None]
            add(rgb, c["ladder"], np.where(rungs, 1.0, 0.07 * post) * where * (lit * whistle))
            # Its foot and its head, dead centre
            mid = front & ~post & (np.abs(x) < 0.42) & (np.abs(np.abs(x) - 0.3) < 0.12)
            add(rgb, c["ladder"], mid * lit)
        for k, sidex in enumerate((-1, 1)):
            glove = front & (x * sidex > 0.7) & (np.abs(y - st["hands"][k]) < 0.17)
            rgb[glove] = c["hivis"] * lit + c["silver"] * (0.35 * lit * (st["hand"] == k) * ear.thump)
