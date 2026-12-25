"""A goods lift in a loud factory, where every floor has its own colour: furnace, stores, acid bath,
welders, paint shop. The growling bass works the freight doors: two leaves that part up and down from the
middle of ONE side, white-hot at the lips and lit by whichever floor we have stopped at.

Intro: a lone cage ratchets up one post a notch a kick, its counterweight sinks on the far post, and later
the cable shows over the top. Then the cage grows to four posts, and a crate turns inside it.
Breakdown: the power's out. The platform hangs from one cable, swinging as it's slowly winched up, while
the floor lamps come on one by one round the roof.
First drop: the platform is fired from pit to roof in a beat and leaves a stack of coloured floors below,
which switch off from the bottom. Then the ride, a new floor every beat with landings on alternating sides;
four lifts that never agree; a tumbling crate; and a paternoster, cabins up one side and down the other.
Second drop: no rainbow stack. Two solid pink lifts go up as two blue ones go down on the other diagonal,
white-hot where they pass, and lock the roof and the pit; then a two-colour paternoster, a whole edge long.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, slab, turned

API = 1
SONG = {"title": "Elevate This Sound", "artist": "Calyx/TeeBee", "bpm": 172, "seconds": 317}
SWATCHES = {"furnace": "#ff2a00", "stores": "#ffb000", "acid": "#4dff1a", "weld": "#1a8cff", "paint": "#ff1a8c",
            "lamp": "#fff1d6", "outage": "#1c3cff"}
FLOORS = ("furnace", "stores", "acid", "weld", "paint")
KNOBS = {"doors": Knob(1.0, 0, 1.5), "factory": Knob(1.0, 0.2, 1.5)}
PADS = {"launch": Pad("fire", "lamp"), "outage": Pad("hold", "outage")}
SIDES = np.array([0, 2, 1, 3, 2, 0, 3])  # which side each landing opens on


def _path(cube, corners):
    """How far each light is along a walk between corners, -9 off it."""
    along = np.full(cube.n, -9.0, np.float32)
    for i, (a, b) in enumerate(zip(corners, corners[1:])):
        idx, go = cube.route(a, b)
        new = along[idx] < -1
        along[idx[new]] = i + go[new]
    return along


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": at,
            "sides": np.stack([at.z > 0.84, at.x > 0.84, at.z < -0.84, at.x < -0.84]).astype(np.float32),
            "cable": _path(cube, [5, 7, 6, 2, 0]), "cable2": _path(cube, [1, 3, 2, 6, 4]),
            "loops": [_path(cube, [0, 2, 6, 4, 0]), _path(cube, [5, 7, 3, 1, 5])],
            "roof": (at.y > 0.86), "xyz": np.array(cube.xyz, np.float32),
            "ride": 0.0, "stop": 0, "gap": 0.0, "side": 0, "weld": 0.0, "corner": 0,
            "post": np.zeros(4), "goal": np.array([0.1, 0.9, 0.35, 0.6]), "launch": 99.0, "turn": 0.0,
            "swing": 0.0, "lift": 0.0, "side_at": 9.0,
            "power": 0.8, "on": True, "peak": False, "notches": 0, "drops": 0, "verse": 0.0, "storm": 0.0, "calm": 0.0, "gone": 1.0}


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, y, dt = s.ear, g.y, f.dt
    beats = dt / s.span
    paint = np.stack([c[n] for n in FLOORS])
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(launch=99.0, gap=0.0, weld=0.0, side_at=9.0, power=0.8, on=True, peak=False, notches=0, drops=0)
    out = f.pad["outage"].held
    # The drums stagger and leave holes, so the power only fails when they're gone for good
    st["power"] += (ear.drive - st["power"]) * (1 - np.exp(-beats / 7))
    st["on"] = not out and st["power"] > (0.28 if st["on"] else 0.55) or s.since < 16
    landed = s.drop and not st["peak"]  # a stumble in the drums mid-chorus isn't another drop
    st["drops"] += landed
    if s.drop or s.storm > 0.8:
        st["peak"] = True
    st["peak"] = st["peak"] and st["on"]
    for name, goal in (("verse", st["on"] and not st["peak"]), ("storm", st["peak"]), ("calm", not st["on"])):
        st[name] += (goal - st[name]) * (1 - np.exp(-beats / (0.05 if landed or st["launch"] < 2 else 1.2)))
    verse, storm, calm = st["verse"], st["storm"], st["calm"]
    st["notches"] += bool(ear.beat and st["on"])

    def add(colour, amount):
        on = np.flatnonzero(amount)  # most of the cube is dark, so only touch what's lit
        rgb[on] += (colour if np.ndim(colour) == 1 else colour[on]) * amount[on, None]

    # The winch: a notch on each beat, quick and then still
    if ear.beat and st["on"]:
        st["stop"] += 1
        i = st["stop"] % 4
        st["goal"][[i, (i + 2) % 4]] = f.cube.rng.integers(0, 5, 2) / 4
    st["ride"] += (st["stop"] - st["ride"]) * (1 - np.exp(-beats / 0.16))
    st["post"] += (st["goal"] - st["post"]) * (1 - np.exp(-beats / 0.2))
    st["turn"] += beats * (0.10 + 0.12 * ear.thump)
    ride, floor = st["ride"], st["stop"] // 2 % 5
    up_down = 1 - abs((ride / 8) % 2 - 1)  # eight notches up, eight down
    kick = 0.45 + 0.55 * ear.thump
    if landed or f.pad["launch"].pressed:
        st["launch"] = 0.0
    else:
        st["launch"] += beats
    launch = st["launch"]
    world = alive * f.knob["factory"]

    # --- before the drop: machinery, one piece at a time -------------------------------
    if verse > 0.01:
        act = 2 if st["drops"] and st["notches"] < 64 else st["notches"] // 32
        act = act if act < 3 else 2 + (act - 2) % 3
        here = 0.08 + 0.84 * up_down
        level = paint[min(4, int(up_down * 4.99))]
        # One cage on its own, then its cable, and before the drop a second lift working against it
        lifts = [("cable", here, 0.14)] if act < 2 else [("cable", here, 0.24), ("cable2", 1 - here, 0.24)]
        for name, spot, half in lifts if act < 2 or act == 4 else ():
            cable, tone = st[name], paint[min(4, int(spot * 4.99))]
            add(tone, (np.abs(cable - spot) < half) * (verse * world * 1.3 * kick))
            add(c["lamp"], ((np.abs(np.abs(cable - spot) - half) < 0.02)
                            + (np.abs(cable - (4 - spot)) < 0.05)) * (verse * world))
            if act:  # the cable, running over the roof
                dash = (cable > spot + half + 0.03) & (cable < 3.94 - spot) & (((cable - spot) * 9) % 1 < 0.35)
                add(c["stores"], dash * (verse * world * 0.6))
        if act in (2, 3):
            mid = -0.75 + 1.5 * up_down
            if act == 3:  # goods aboard: a crate turning on the platform
                p = turned(st["xyz"], yaw=st["turn"], roll=0.6, at=(0, mid * 0.5, 0))
                add(level, skin(box(p, 1.15, 0.62, 1.15), 0.09) * (verse * world * kick))
                near = np.abs(y - mid)  # and the platform under it, on all four posts
                add(level, (near < 0.17) * (verse * world * 0.8 * kick))
                add(c["lamp"], (np.abs(near - 0.19) < 0.022) * (verse * world))
            else:
                near = np.abs(y - mid)
                add(level, (near < 0.22) * (g.quarter % 2 == st["stop"] // 8 % 2) * (verse * world * 0.75 * kick))
                add(c["lamp"], (np.abs(near - 0.24) < 0.022) * (verse * world))

    # --- the drop's four rides ---------------------------------------------------------
    if storm > 0.01:
        ride_now = (int(launch) // 32 + (3 if st["drops"] >= 2 else 0)) % 4
        full = storm * world * float(np.clip((launch - 3) / 1.0, 0, 1))
        if ride_now == 0:  # we ride, the landings rush down past us
            v = y * 1.25 + ride + 50
            n = v.astype(int)
            bay = v % 1
            landing = st["sides"][SIDES[n % 7], np.arange(g.n)] * (bay > 0.2) * (bay < 0.72)
            sill = st["sides"][SIDES[n % 7], np.arange(g.n)] * (np.abs(bay - 0.2) < 0.035)
            add(paint[n % 5], landing * (full * 1.0 * kick))
            add(c["lamp"], sill * full * 0.8)
        elif ride_now == 1:  # four lifts, each with somewhere else to be
            there = -0.8 + 1.6 * st["post"][g.quarter]
            near = np.abs(y - there)
            tone = paint[np.clip((st["post"] * 4 + 0.5).astype(int), 0, 4)][g.quarter]
            add(tone, (near < 0.2) * full * kick * 1.1)
            add(c["lamp"], (np.abs(near - 0.22) < 0.025) * full)
        elif ride_now == 2:  # the crate has come loose
            p = turned(st["xyz"], yaw=1.7 * st["turn"], pitch=st["turn"], roll=0.7)
            solid = box(p, 0.95, 0.95, 1.9)
            add(paint[st["stop"] // 4 % 5], skin(solid, 0.17) * full * kick * 1.2)
            add(paint[(st["stop"] // 4 + 2) % 5], inside(np.maximum(solid, slab(p, 0.13))) * full * 0.8)
        else:  # a paternoster: cabins up one side, over and down the other
            for k, loop in enumerate(st["loops"]):
                if st["drops"] >= 2:  # pink climbs one side while blue sinks down the other
                    v = (loop + (-ride if k == 0 else ride) / 4) * 0.5 + 400
                    v = v % 1
                    cabin = (loop > -1) & (v < 0.56)
                    add(c["paint" if k == 0 else "weld"], cabin * full * 0.95 * (0.3 + 0.7 * kick))
                    add(c["lamp"], cabin * (np.abs(v - 0.28) > 0.255) * full * 0.9)
                    continue
                spin = ride / 4 * (1 if k == 0 or st["drops"] < 2 else -1)
                v = (loop - spin) * 1.0 + 40
                cabin = (loop > -1) & (v % 1 < 0.46)
                lip = (loop > -1) & (np.abs(v % 1 - 0.23) > 0.20) & cabin
                add(paint[np.floor(v).astype(int) % 4 + k], cabin * full * 0.75 * kick)
                add(c["lamp"], lip * full * 0.7)

    # A press comes down on the snare: one corner, welder's light
    st["weld"] *= np.exp(-beats / 0.22)
    if ear.snap and st["on"] and st["weld"] < 0.15:
        st["weld"], st["corner"] = 1.0, (st["corner"] + 3) % 8
    spot = f.cube.corner[st["corner"]]
    rgb[spot] += c["weld"] * (0.9 * st["weld"] * world * (0.35 + 0.65 * storm))

    # --- power cut: the platform hangs, swings and is wound up by hand --------------------
    st["swing"] += beats
    st["lift"] = min(1.0, st["lift"] + beats / 72) if calm > 0.3 else st["lift"] * np.exp(-beats / 4)
    if calm > 0.01:
        lift, w = st["lift"], st["swing"] * 2 * np.pi / 16
        dim = calm * (0.35 + 0.65 * alive) * f.knob["factory"]
        p = turned(st["xyz"], yaw=0.5 * w, roll=0.42 * np.sin(w) * (1.1 - lift), at=(0, -0.95 + 1.9 * lift, 0))
        sheet = slab(p, 0.0)
        add(c["outage"], skin(sheet, 0.17) * dim * 0.8)
        add(c["lamp"], skin(sheet, 0.045) * dim * 0.9)
        # the rope it hangs from, plucked by whatever is still sounding
        rope = (np.abs(st["cable"] - 0.5) < 0.5) & (p[:, 1] > 0.05) & (g.up * 22 % 1 < 0.4)
        add(c["outage"], rope * dim * (0.25 + 0.6 * h.level))
        lamps = (g.around * 20).astype(int)
        lit = st["roof"] & (g.around * 20 % 1 < 0.45) & (lamps < 20 * lift)
        add(paint[lamps // 4], lit * dim * 0.85)

    # --- the launch --------------------------------------------------------------------
    if launch < 5:
        climb = -1.08 + 2.2 * (1 - (1 - min(1.0, launch / 1.1)) ** 2)
        rgb *= np.clip(launch - 3.5, 0, 1)
        if st["drops"] >= 2:  # this time they pass: one diagonal pair up, the other pair down
            up = g.quarter % 2 == 0
            beam = ~g.post
            h_y = np.where(up, y, -y)
            leave = -1.4 + 2.8 * float(np.clip((launch - 2.6) / 1.8, 0, 1))  # and they drain the same way
            shaft = ~beam & (h_y < climb) & (h_y > leave)
            # Home: pink takes two roof beams, blue the two pit beams across them
            dock = beam & np.where(y > 0, np.abs(g.z) > 0.7, np.abs(g.x) > 0.7)
            dock = dock & (launch > 0.45) & (launch < 4.2)
            pink = np.where(beam, y > 0, up)
            add(c["paint"], ((shaft | dock) & pink) * (alive * 1.0))
            add(c["weld"], ((shaft | dock) & ~pink) * (alive * 1.0))
            edge = climb if launch < 1.5 else leave
            add(c["lamp"], (~beam & (np.abs(h_y - edge) < 0.09)) * (alive * 1.3))
        else:
            cell = np.clip((y + 1) * 2.5, 0, 4.99)
            n = cell.astype(int)
            gone = np.clip((launch - 1.6 - 0.62 * n) / 0.15, 0, 1)  # off from the bottom, one after another
            blind = st["sides"][n % 4, np.arange(g.n)] > 0  # each floor is walled up on one side
            bands = (y < climb) & (cell % 1 > 0.22) & ~blind
            add(paint[n], bands * (1 - gone) * alive * 0.95)
            add(c["lamp"], (np.abs(y - climb) < 0.07) * float(launch < 1.5) * 1.3)

    # All stop: the lights drop out just before the lift goes
    halt = float(np.clip((s.togo - 0.6) / 2.5, 0, 1)) if s.togo < 4 and not st["peak"] else 1.0
    st["gone"] = min(halt, st["gone"] + beats / 0.15) if launch < 2 else halt
    rgb *= s.light * st["gone"]

    # --- the doors: the bass opens them ----------------------------------------------------
    st["side_at"] += beats
    if h.note and st["side_at"] > 0.95:
        st["side"], st["side_at"] = (st["side"] + 1 + 2 * (st["stop"] % 8 > 5)) % 4, 0.0
        st["gap"] *= 0.3
    want = h.level * (0.22 + 0.85 * h.pitch) * (h.level > 0.25)
    st["gap"] += (want - st["gap"]) * (1 - np.exp(-beats / (0.10 if want > st["gap"] else 0.3)))
    gap, shine = st["gap"], h.shine * alive * f.knob["doors"] * s.hero_light * st["gone"]
    shine *= 0.25 + 0.75 * (1 - calm) if st["notches"] >= 32 or st["drops"] else 0.0
    shine *= float(np.clip((launch - 2.5) / 1.5, 0, 1))
    if gap > 0.03 and shine > 0.01:
        side = st["sides"][st["side"]]
        rgb *= (1 - 0.8 * shine * side)[:, None]
        rgb *= 1 - 0.35 * shine
        tall = np.abs(y)
        add(paint[floor], side * (tall < gap) * shine * 0.9)
        add(c["lamp"], side * (np.abs(tall - gap) < 0.055) * shine * 1.35)
    if out:  # emergency beacon: two opposite posts, swapping with the other two every two beats
        post = int(st["swing"] / 2) % 2
        add(c["outage"], ((g.quarter % 2 == post) & g.post) * (0.9 * f.knob["factory"]))
    f.light("launch", c["lamp"], 0.2 + 0.8 * st["lift"])
