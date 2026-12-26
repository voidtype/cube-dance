"""A long exposure of a moped in a night market. One hard white head lunges along the front of the frame and drags its
whole path behind it: headlight white on some strips, tail-light red on others, as smears that hang in the air.

Kicks make it lunge a whole edge. Snares are the shutter: every smear in the air freezes into razor-thin leaning slices
that jerk sideways, until the next kick smooths them out again, and the growling bass sets how thick the slices are.
Quiet parts are one slow ride past teal and pink stalls with trails that take bars to fade. When the full weight lands
the picture stops dead: thin white slices over the whole front, jerking twice a beat, and then two riders mirror each
other, race one another round, and finally ride through a picture that never stops being cut up. In the last bars
before a drop the film runs out: the smears go dark and only the headlight is left, then the frozen picture fills
the front with white blades and the sides with red.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Motion Blur", "artist": "Noisia", "bpm": 172.0, "seconds": 204}
SWATCHES = {"tail": "#ff0a14", "lamp": "#ffe9c4", "teal": "#00d8b4", "pink": "#ff2a9a", "flash": "#f4f8ff"}
TAIL, LAMP, TEAL, PINK = range(4)


def setup(cube):
    at = Place(cube)
    lean = (at.x + 0.38 * at.y + 0.30 * at.z).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(fade=False), "lane": (at.run % 4 / 4).astype(np.float32), "lean": lean, "front": at.z > 0.72,
            "gain": np.where(at.z > 0.72, 1.0, 0.45).astype(np.float32),
            "seen": np.full(cube.n, 99.0, np.float32), "tint": np.zeros(cube.n, np.int8),
            "riders": [rider(1), rider(7), rider(3)], "cut": 0.0, "shift": 0.0, "pop": 0.0,
            "quick": 0.0, "slow": 0.0, "level": 0.0, "peak": 1e-3, "slams": 0, "stopped": 0.0, "age": 99.0,
            "side": (at.z <= 0.72), "hold": 0.0, "turns": 0, "way": 1, "half": 0}


def rider(corner):
    return {"at": corner, "to": corner ^ 4, "u": 0.0, "go": False}


def paint(f, st, r, start, stop, stall):
    """Expose the lights a rider passes between two places on its edge."""
    idx, along = f.cube.route(r["at"], r["to"])
    a, b = np.searchsorted(along, (start, stop))
    if stop >= 1:
        b = len(idx)
    path = idx[a:b]
    if len(path):
        lane = st["lane"][path]
        st["seen"][path] = 0.0
        st["tint"][path] = np.where(lane < 0.7, TAIL, LAMP) if stall is None else np.where(lane < 0.7, stall, LAMP)


def ride(f, st, r, far, stall=None):
    """Move along the edge, at most to its end."""
    goal = min(1.0, far)
    if goal > r["u"]:
        paint(f, st, r, r["u"], goal, stall)
        r["u"] = goal


def turn(f, st, r, how, stall=None):
    """Finish the edge and pick the next one. The front face is bits 4 (across) and 2 (up)."""
    ride(f, st, r, 1.0, stall)
    came = r["at"] ^ r["to"]
    r["at"], r["u"] = r["to"], 0.0
    if how == "deep":  # through the stalls: away from the crowd, across, and back
        step = {1: 4 if not r["at"] & 1 else 2, 4: 1, 2: 1}[came]
    else:
        step = 6 - came if came in (2, 4) else 4
        if how == "back":
            step = came if came in (2, 4) else 4
    r["to"] = r["at"] ^ step


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["seen"][:] = 99.0
        st.update(slams=0, stopped=0.0, age=99.0, quick=0.0, slow=0.0, level=0.0)
    alive = min(1.0, 3 * f.energy)

    # --- how hard the song is hitting, in its own terms ---
    if a.wave is not None and len(a.wave) >= 32:
        loud = float(np.sqrt(np.mean(np.square(a.wave))))
    else:
        loud = 0.3 * float(a.level)
    for name, slow in (("quick", 0.25), ("level", 1.0), ("slow", 3.5)):
        st[name] += (loud - st[name]) * (1 - np.exp(-dt / slow))
    st["peak"] = max(st["level"], st["peak"] * np.exp(-dt / 300), 1e-3)
    st["age"] = min(999.0, st["age"] + beats)
    power = st["level"] / st["peak"]
    slam = s.drop or st["age"] > 24 and s.opened > 24 and st["quick"] > 1.45 * st["slow"] and st["quick"] > 0.8 * st["peak"]
    if slam and beats > 0:
        st["slams"] += 1
        st["age"], st["stopped"], st["half"] = 0.0, 4.0, 0
    playing = s.drive > 0.4 or ear.thump > 0.3
    full = playing and power > 0.62 and (st["slams"] > 0 or s.opened > 112)
    half = playing and not full and s.opened > 16
    scene = int(st["age"] // 32) % 3 if st["slams"] else 0
    st["seen"] += beats

    one, two, three = st["riders"]
    stall = TEAL if (s.opened // 16 + st["turns"] // 4) % 2 == 0 else PINK
    if st["stopped"] > 0:  # the shutter is shut: nothing rides, the slices jerk twice a beat
        st["stopped"] -= beats
        tick = int((4 - st["stopped"]) * 2)
        if tick != st["half"]:
            st["half"] = tick
            st["shift"] += 0.37
        st["cut"] = 1.0
    elif full:
        if scene == 1:  # a race: both go round without a pause, and a snare turns them back
            for r in (one, two):
                if r["u"] >= 1:
                    turn(f, st, r, "on")
                ride(f, st, r, r["u"] + beats * (1.15 + 0.5 * ear.thump))
            if ear.snap and s.ear.beats % 4 == 3:
                turn(f, st, one, "back"), turn(f, st, two, "back")
        else:
            if ear.kick or ear.beat and ear.thump < 0.5:
                turn(f, st, one, "on"), turn(f, st, two, "on")
            for r in (one, two):
                ride(f, st, r, r["u"] + (1.02 - r["u"]) * (1 - np.exp(-beats / 0.13)))
        if three["u"] >= 1:
            turn(f, st, three, "deep")
        ride(f, st, three, three["u"] + 0.8 * beats)
    elif half:
        if ear.beat:
            turn(f, st, one, "on", stall if s.ear.beats % 8 < 4 else None)
        ride(f, st, one, one["u"] + (1.02 - one["u"]) * (1 - np.exp(-beats / 0.25)), stall if s.ear.beats % 8 < 4 else None)
    elif alive > 0.1:
        if one["u"] >= 1:
            turn(f, st, one, "on", stall)
            st["turns"] += 1
        ride(f, st, one, one["u"] + beats * (0.32 + 0.25 * h.level), stall)

    # --- the shutter ---
    always = full and scene == 2
    if (full or half) and st["stopped"] <= 0:
        if ear.snap:
            st["cut"], st["pop"] = 1.0, 1.0
            st["shift"] += 0.37 * st["way"]
            st["way"] = -st["way"]
            np.minimum(st["seen"], 0.35, out=st["seen"], where=st["seen"] < (1.3 if full else 2.0))  # still in the air
        elif ear.kick:
            st["cut"] = 1.0 if always else 0.0
            st["shift"] += 0.21 * always
    elif st["stopped"] <= 0:
        st["cut"] *= np.exp(-beats / 0.5)
    st["pop"] *= np.exp(-beats / 0.30)

    # --- develop the picture ---
    hold = float(np.clip((11 - s.togo) / 5, 0, 1)) if st["stopped"] <= 0 else 0.0
    st["hold"] += (hold - st["hold"]) * (1 - np.exp(-beats / (0.7 if hold else 0.1)))
    seen = st["seen"]
    last = 1.25 + 1.5 * float(np.clip(1.5 - st["age"] / 16, 0, 1)) * (st["slams"] > 0)  # the first bars smear furthest
    last = last if full else 2.1 if half else 5.5  # beats until a smear is only a ghost
    left = np.clip(1.12 - seen / last, 0, 1)
    glow = np.sqrt(left) * (0.95 if full else 0.75) + 0.07 * (seen < 4 * last)
    slices = ((st["lean"] * 3.3 + st["shift"]) % 1.0) < 0.22 + 0.22 * h.level
    if st["cut"] > 0.02:
        glow *= np.where(slices, 1.0 + 0.25 * st["cut"], 1 - st["cut"])
    glow *= 1 - 0.85 * st["hold"]
    glow[glow < 0.05] = 0
    table = np.array([c["tail"], c["lamp"], c["teal"], c["pink"]], np.float32)
    rgb += table[st["tint"]] * (glow * st["gain"])[:, None]
    if st["pop"] > 0.05:
        rgb += c["flash"] * (glow * slices * st["front"] * (0.7 * st["pop"]))[:, None]
    if st["stopped"] > 0:  # the frozen picture: red ghosts behind white blades
        beat_in = (4 - st["stopped"]) * 2 % 1.0
        blades = slices * st["front"] * (1.0 - 0.45 * beat_in)
        ghost = ((st["lean"] * 3.3 + st["shift"] - 0.37) % 1.0 < 0.30) * ~slices * st["front"]
        rgb += c["flash"] * blades[:, None] + c["tail"] * (ghost * 0.75)[:, None]
        sides = ((st["lean"] * 3.3 - st["shift"]) % 1.0 < 0.42) * st["side"]
        rgb += c["tail"] * (sides * (0.85 - 0.12 * beat_in))[:, None]
    # the lamp itself, with hard sides
    if st["stopped"] <= 0:
        head = seen < (0.14 if full else 0.16 if half else 0.10)
        rgb += c["flash"] * (head * st["gain"] * (1.0 + 0.4 * ear.thump))[:, None]
    rgb *= alive
