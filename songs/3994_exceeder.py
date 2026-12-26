"""A steel tape measure pushed further than it can hold. One yellow blade with black ticks slides out
of its case in the far top corner, an inch longer on every stab of the riff: along one beam, past the
front post, on into the air, drooping and trembling. The drop is the buckle: it snaps at the front
post, the loose half swings down through the frame and hits the floor, and then the whole blade whips
back into the case so hard that the corner jumps red. After that the case spits short blades down its three beams,
one for each stab, moves to another corner every eight bars, and later two cases duel from opposite corners.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Exceeder", "artist": "Mason", "bpm": 128, "seconds": 202}
SWATCHES = {"tape": "#ffd000", "steel": "#fff3c8", "case": "#ff1206", "pencil": "#8a9099"}

CASE, POST, PAST, FOOT = 6, 7, 3, 5  # far top corner, front post, the way it overhangs, the floor
HOMES = (6, 5, 3, 0)


def _path(cube, *corners):
    """Distance along a string of corners in edges, 9 for every light that isn't on it."""
    s = np.full(cube.n, 9.0, np.float32)
    for i, (a, b) in enumerate(zip(corners, corners[1:])):
        idx, along = cube.route(a, b)
        s[idx] = np.minimum(s[idx], along + i)
    return s


def _blade(s, length, tick=0.10):
    """The tape out to this length. The ticks are printed on it, so they slide along with the tip."""
    from_tip = length - s
    inch = from_tip / tick
    ink = (inch % 1.0 < 0.24) | (inch % 5.0 < 0.55)
    return (s < length) & ~(ink & (from_tip > 0.05)), np.abs(from_tip - 0.02) < 0.035


def setup(cube):
    at = Place(cube)
    spits = {}
    for home in range(8):
        for k, turn in enumerate((4, 2, 1)):
            then = (2, 1, 4)[k]
            spits[home, k] = _path(cube, home, home ^ turn, home ^ turn ^ then)
    # The loose half, swinging about the front post in the plane of the front
    front = at.z > 0.70
    dx, dy = 0.96 - at.x, 0.96 - at.y
    return {"hero": Hero("stab", 200, 1600), "score": Score(), "at": at, "spits": spits,
            "main": _path(cube, CASE, POST, PAST), "fallen": _path(cube, CASE, POST, FOOT),
            "front": front, "swing": np.arctan2(dy, np.maximum(dx, 0)).astype(np.float32),
            "far": np.hypot(dx, dy).astype(np.float32), "high": np.clip((at.y - 0.70) / 0.28, 0, 1).astype(np.float32),
            "floor": (at.y < -0.93) & (at.z > 0.93) & ~at.corner, "ruler": np.floor((at.x + 1) * 4 - 1e-4),
            "home_gap": at.gaps, "long": 0.12, "shown": 0.12, "shots": [], "turn": 0, "jump": 0.0, "stress": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    hero, at = st["hero"], st["at"]
    s = st["score"].follow(f, hero)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["shots"].clear()
        st.update(long=0.12, shown=0.12, jump=0.0, stress=0.0)
    alive = min(1.0, 3 * f.energy)
    st["jump"] *= np.exp(-beats / 0.45)
    if s.drop:
        st["shots"].clear()
        st["long"] = max(st["long"], 1.7)
    buckling = s.since < 4
    loose = s.drops > 0 and s.since >= 4 and s.storm > 0.5

    # --- the pencil marks on the floor: one a beat, along the front ------------------------------
    if not buckling:
        mark = (ear.beats - 1) % 8
        marks = st["floor"] & (st["ruler"] <= mark) & ((at.x * 4 + 0.5) % 1.0 < 0.28)
        now = st["floor"] & (st["ruler"] == mark) & ((at.x * 4 + 0.5) % 1.0 < 0.28)
        rgb += c["pencil"] * ((marks * 0.45 + now * ear.thump * 0.8) * s.drive * alive)[:, None]

    if buckling:
        # --- the drop: snap, swing, floor, and home ---------------------------------------------------
        b, old = s.since, st["long"]
        st["jump"] = max(st["jump"], np.exp(-b / 0.25))
        kink = np.clip(1.5 - at.gaps[:, POST] / 0.13, 0, 1)
        if b < 2.5:
            on, _ = _blade(st["main"], 1.0)
            rgb += c["tape"] * (on * 1.0)[:, None]
            angle = np.pi / 2 * min(1.0, (b / 1.6) ** 1.7)
            wide = 0.07 + 0.05 * (b < 0.4)
            line = st["front"] & (np.abs(st["swing"] - angle) * np.maximum(st["far"], 0.3) < wide) & (st["far"] < 2.15)
            blur = st["front"] & (st["swing"] < angle) & (st["swing"] > angle - 0.35) & (st["far"] < 2.15) & (at.x < 0.7)
            if b < 1.6:
                rgb += c["steel"] * (line * 1.1)[:, None] + c["tape"] * (blur * 0.55)[:, None]
                rgb += c["case"] * (kink * 1.2)[:, None]
            else:  # it has hit the floor and hangs down the post
                on, _ = _blade(np.where(st["fallen"] >= 1, st["fallen"], 9), 2.0)
                rgb += c["tape"] * on[:, None]
                slap = np.exp(-(b - 1.6) / 0.3)
                rgb += c["steel"] * (np.clip(1.5 - at.gaps[:, FOOT] / 0.2, 0, 1) * slap)[:, None]
        else:
            length = 2.0 * (1 - min(1.0, (b - 2.5) / 0.5) ** 2)
            on, tip = _blade(st["fallen"], length)
            if length > 0:
                rgb += c["tape"] * on[:, None] + c["steel"] * (tip * 1.0)[:, None]
            else:
                st["jump"] = max(st["jump"], np.exp(-(b - 3.0) / 0.5))
            st["long"] = st["shown"] = 0.12
    elif not loose:
        # --- the measure: an inch longer on every stab ----------------------------------------------------
        if hero.note:
            st["long"] += 0.085 * (1.02 - st["long"] / 2.0)
            st["stress"] = 1.0
        if st["long"] > 1.6 and s.drive > 0.5 and s.opened % 64 == 0 and ear.beat:
            st["long"] = 0.12  # thought better of it
            st["jump"] = 1.0
        st["stress"] *= np.exp(-beats / 0.35)
        st["shown"] += (st["long"] - st["shown"]) * (1 - np.exp(-beats / 0.09))
        long = st["shown"]
        over = np.clip(long - 0.9, 0, 1.1) / 1.1
        shiver = 0.012 * over * (0.4 + st["stress"]) * np.sin(f.t * 47)
        on, tip = _blade(st["main"], long + shiver)
        # It leaves the top strips for the lower ones towards the tip
        droop = over * np.clip(st["main"] / max(long, 0.1), 0, 1) ** 3 * (1 + 0.25 * np.sin(f.t * 23) * st["stress"])
        bend = np.clip(1.5 - 6 * np.abs(st["high"] - (1 - droop)), 0, 1)
        flat = np.where(droop < 0.12, st["high"] > 0.8, bend)
        power = (0.62 + 0.25 * hero.level + 0.35 * st["stress"]) * s.hero_light
        rgb += c["tape"] * (on * flat * power)[:, None]
        rgb += c["steel"] * (tip * (0.5 + 0.7 * st["stress"]) * s.hero_light)[:, None]
        # The strain shows red where it bends over the front post
        if over > 0.15:
            rgb += c["case"] * (np.clip(1.5 - at.gaps[:, POST] / 0.10, 0, 1) * (over - 0.15) * (0.5 + 0.5 * st["stress"]) * s.hero_light)[:, None]
    else:
        # --- after the buckle: a blade for every stab ----------------------------------------------------------
        home = HOMES[(s.scene + s.drops - 1) % 4]
        duel = s.drops >= 2 or s.scene % 4 == 3
        if hero.note or ear.beat and hero.since > 1.2 * s.span:
            st["turn"] += 1
            who = home ^ 7 if duel and st["turn"] % 2 else home
            st["shots"] = st["shots"][-3:] + [[0.0, who, st["turn"] % 3, 0.75 + 0.95 * hero.pitch, 0.0, False]]
        st["long"] = st["shown"] = 0.12
        for shot in st["shots"]:
            newest = shot is st["shots"][-1]
            shot[0] += beats
            if not shot[5] and (not newest or shot[0] > 0.35 and not hero.on or shot[0] > 1.5):
                shot[5] = True
            goal = -0.1 if shot[5] else shot[3]
            shot[4] += (goal - shot[4]) * (1 - np.exp(-beats / (0.16 if shot[5] else 0.10)))
            if shot[5] and shot[4] < 0.06:
                st["jump"] = max(st["jump"], 0.7)
                shot[4] = -1.0
                continue
            on, tip = _blade(st["spits"][shot[1], shot[2]], shot[4])
            rgb += c["tape"] * (on * (1.05 if newest else 0.6) * s.hero_light)[:, None]
            rgb += c["steel"] * (tip * 1.1 * s.hero_light)[:, None]
        st["shots"] = [x for x in st["shots"] if x[4] >= 0]
        rgb += c["case"] * (np.clip(1.5 - at.gaps[:, home] / 0.13, 0, 1) * (0.35 + 0.35 * ear.thump))[:, None]
        if duel:
            rgb += c["case"] * (np.clip(1.5 - at.gaps[:, home ^ 7] / 0.13, 0, 1) * (0.35 + 0.35 * ear.thump))[:, None]

    # --- the case --------------------------------------------------------------------------------------
    if not loose:
        rgb += c["case"] * (np.clip(1.5 - at.gaps[:, CASE] / 0.10, 0, 1) * (0.22 + 0.25 * ear.thump * s.drive) * s.hero_light)[:, None]
    if st["jump"] > 0.02:
        where = CASE if not loose else HOMES[(s.scene + s.drops - 1) % 4]
        size = 0.13 + 0.22 * st["jump"]
        rgb += c["case"] * (np.clip(1.5 - at.gaps[:, where] / size, 0, 1) * min(1.0, 1.3 * st["jump"]))[:, None]
