"""A pair of yellow shoes slung over a telephone wire at dusk. The wire is the top of the front, the crowd's side.
The shoes swing out and down the two front posts and back, and knock together in the middle on every snare. Bass
notes pluck the wire, so it shivers in hard violet waves that run down the posts, and tunes land on it as small teal
birds. At the drop the wire twangs right round the cube, the shoes come loose, and they dance down the wall by
themselves, left, right, left, right, leaving yellow footprints, while a rose pair answers on the far side.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Yellow Shoes", "artist": "DJ Marky/S.P.Y", "bpm": 175.0, "seconds": 318}
SWATCHES = {"yellow": "#ffd000", "sole": "#fff6dc", "violet": "#6a18ff", "rose": "#ff2a78", "teal": "#10e0c0"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    flat = np.abs(y) > np.abs(x)
    # From the middle of the top: 1 in the upper corners, 3 in the lower ones, 4 in the middle of the floor
    out = np.where(flat, np.where(y > 0, np.abs(x), 4 - np.abs(x)), 2 - y).astype(np.float32)
    return {"hero": Hero("lead", 330, 910), "bass": Hero("bass"), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "out": out, "right": x > 0, "front": z > 0.7, "back": z < -0.7, "side": np.abs(z) <= 0.7,
            "loop": np.where(x > 0, out, 8 - out).astype(np.float32) % 8, "clock": 0.0, "vote": 0.0, "twang": 0.0,
            "phase": 0.0, "nodes": 3, "spark": 9.0, "birds": [], "prints": [], "step": -1, "loud": False, "quiet": 1.0,
            "tones": 0}


def add(rgb, amount, tone):
    lit = np.flatnonzero(amount > 0.004)
    if len(lit):
        rgb[lit] += amount[lit].astype(np.float32)[:, None] * tone


def block(gap, half):
    return np.clip((half - np.abs(gap)) / 0.03 + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    low = st["bass"].hear(f.audio, ear, f.dt, s.span)
    x, y, z, out = st["x"], st["y"], st["z"], st["out"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["birds"].clear(), st["prints"].clear()
        st.update(clock=0.0, vote=0.0, twang=0.0, spark=9.0, step=-1, quiet=1.0)

    # --- time. The knock belongs on the snare, so if snares keep landing on the other beat, change feet
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.5 * (round(st["clock"]) - st["clock"])
    if ear.snap and abs(st["clock"] - round(st["clock"])) < 0.2:
        st["vote"] = 0.9 * st["vote"] + (1 if round(st["clock"]) % 2 else -1)
        if st["vote"] < -3:
            st["clock"], st["vote"] = st["clock"] + 1, 0.0
    if s.drop:
        st["clock"], st["step"], st["twang"], st["phase"] = 0.0, -1, 1.6, 0.0
        st["prints"].clear()
    st["loud"] = s.drive > (0.45 if st["loud"] else 0.65)
    loud = st["loud"] and (s.opened >= 32 or s.drops > 0)  # it starts with just the wire, the shoes and dusk
    loose = loud and s.drops > 0 and s.since < 900  # off the wire, for good while there's a beat to dance to
    hush = 0.22 if s.togo < 12 else 1.0
    st["quiet"] += (hush - st["quiet"]) * (1 - np.exp(-beats / (0.1 if s.since < 2 else 1.0)))
    world = st["quiet"] * s.light * alive
    clock = st["clock"]

    # --- the wire, plucked by the bass
    if low.note:
        st["twang"] = max(st["twang"], 0.55 + 0.45 * low.level)
        st["nodes"] = 2 + (st["nodes"] + 1) % 3
    st["twang"] *= np.exp(-beats / (3.0 if s.since < 8 else 1.4))
    st["phase"] += beats
    amp = min(1.0, max(st["twang"], 0.6 * low.level * s.drive))
    reach = 1.05 + (3.1 if s.since < 4 else 1.3 if loud else 0.4) * amp  # how far down the posts the shiver runs
    run = np.where(st["side"], z, out)  # the wire also runs along the sides
    wave = np.sin(np.pi * st["nodes"] * run + 0.35 * np.pi * st["phase"] * (1 if loose else 0.5))
    hard = np.clip((wave - (0.80 - 0.42 * amp)) / 0.12, 0, 1)
    on_wire = (out < reach) & ((loud & ~st["back"]) | st["front"])
    top = y > 0.7
    add(rgb, hard * on_wire * (0.12 + 0.75 * amp) * world, c["violet"])
    add(rgb, top * st["front"] * (0.10 + 0.10 * ear.voice) * world, c["violet"])  # the wire at rest
    # the street below: a rose glow each kick throws up the bottom of the frame
    if loud:
        rise = -1.02 + 0.55 * ear.thump
        add(rgb, np.clip((rise - y) / 0.05, 0, 1) * (0.1 + 0.65 * ear.thump) * ~st["back"] * world, c["rose"])

    # --- the knock: a white spark runs out along the wire both ways
    st["spark"] += beats
    if loud and ear.snap or not loud and clock % 4 < beats and s.calm > 2:
        st["spark"] = 0.0
    if st["spark"] < 1.2:
        k = st["spark"]
        amount = block(out - 0.15 - 2.4 * k, 0.16) * (1 - k / 1.2)
        add(rgb, amount * (loud | st["front"]) * world * (1.2 if loud else 0.7), c["sole"])

    # --- birds, one for each note of the tune
    if h.note:
        st["birds"] = st["birds"][-4:] + [[0.0, -0.85 + 1.7 * float(np.clip(h.pitch, 0, 1)), st["tones"] % 2]]
        st["tones"] += 1
    for bird in st["birds"]:
        bird[0] += beats
        if bird[0] < 4:
            fly = max(0.0, bird[0] - 1.5) * 0.5  # sits for a while, then off along the wire
            there = bird[1] + (fly if bird[2] else -fly)
            add(rgb, block(x - there, 0.10) * top * (st["front"] | (loud & st["back"])) * (1 - bird[0] / 4) * world, c["teal"])
            if loud:  # and more of them on the wires behind
                add(rgb, block(z - there, 0.12) * st["side"] * (1 - bird[0] / 4) * (y > 0.7) * 0.9 * world, c["teal"])
    s_light = s.hero_light * alive * max(st["quiet"], 0.45)

    # --- the shoes
    if not loose:
        pace = 0.5 if loud else 0.25
        swing = abs(np.cos(np.pi * clock * pace))  # 0 as they knock
        wide = 1.75 if loud else 1.45
        middle = 0.40 + wide * swing
        for face, bright in (("front", 1.0), ("back", 0.6)):
            if face == "back" and not loud:
                continue
            gap = out - middle
            rgb *= 1 - 0.95 * (block(gap, 0.52) * st[face])[:, None]
            shoe = block(gap, 0.40) * st[face]
            add(rgb, shoe * bright * s_light, c["yellow"] if face == "front" else c["rose"])
            add(rgb, block(gap - 0.46, 0.07) * st[face] * bright * s_light, c["sole"])
        # the laces they hang by
        add(rgb, (out < middle) * st["front"] * 0.12 * s_light, c["yellow"])
    else:
        # A step on every half beat. First down the wall, then laps, then both feet jumping
        step = int(clock * 2)
        dance = (step // 32) % 3
        if step != st["step"]:
            st["step"] = step
            foot, k = step % 2, step % 16
            if dance == 0:  # left, right, down each side, and they meet at the bottom
                gone = 0.35 + 3.4 * (k // 2) / 7
                spots = [gone if foot else 8 - gone]
            elif dance == 1:  # one after the other round the front
                spots = [(0.5 * step) % 8, (0.5 * step + 4) % 8]
            else:  # jumps: apart, together, apart, together, a bit lower every time
                gone = (0.4 if foot else 1.4) + 2.2 * (k // 4) / 3
                spots = [gone, 8 - gone]
            st["prints"] = st["prints"][-6:] + [[0.0, v] for v in spots]
        yellow = np.zeros_like(out)
        sole = np.zeros_like(out)
        for one in st["prints"]:
            one[0] += beats
            fade = 1.0 if one[0] < 0.55 else 0.62 * np.exp(-(one[0] - 0.55) / 1.3)
            if fade < 0.04:
                continue
            gap = (st["loop"] - one[1] + 4) % 8 - 4
            np.maximum(yellow, block(gap, 0.46) * fade, out=yellow)
            if one[0] < 0.55:
                np.maximum(sole, block(np.abs(gap) - 0.52, 0.06), out=sole)
        rgb *= 1 - (0.92 * np.minimum(1, 1.4 * yellow) * ~st["side"])[:, None]  # nothing else shows through a shoe
        add(rgb, yellow * st["front"] * 1.15 * s_light, c["yellow"])
        add(rgb, sole * st["front"] * s_light, c["sole"])
        add(rgb, yellow * st["back"] * 0.8 * s_light, c["rose"])
