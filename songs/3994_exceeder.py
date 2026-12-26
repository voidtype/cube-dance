"""A steel tape measure pushed further than it can hold. One yellow blade with black ticks slides out of its case in the
front top corner and across the whole front, a notch on every beat, past the far post and on into the air, drooping and
trembling, while its blades plumb the posts on every stab and the beats are counted off along the floor. The drop is
the buckle: it snaps at the post, the loose half swings down through the frame, whips across the floor and shoots
back into the case so hard that the corner jumps red. After that every stab fires blades down all three beams of a corner, and
the corners they hit flash red. When the song stops dead and comes back, two tapes buckle at once from opposite sides,
crash down both front posts and cross on the floor, and then two cases duel.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Exceeder", "artist": "Mason", "bpm": 128, "seconds": 202}
SWATCHES = {"tape": "#ffd000", "steel": "#fff3c8", "case": "#ff1206", "pencil": "#a8b0ba"}

CASE, POST, PAST, FOOT, END = 7, 3, 2, 1, 5  # front top right, front top left, the way it overhangs, the floor, across it
HOMES = (7, 1, 3, 5)  # the case moves round the four front corners


class Weight:
    """Hears the bass leave and come back, on the very frame it does. ``gone`` is seconds without it."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.peak = self.usual = self.heard = self.gone = self.away = 0.0
        self.full, self.since, self.count, self.hit = 0.02, 999.0, 0, False

    def follow(self, f, s):
        dt, wave, loud = f.dt, f.audio.wave, 0.3 * f.audio.bass
        if f.discontinuity:
            self.clear()
        if wave is not None and len(wave) >= 32:
            run = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
            n = len(run) // 16
            loud = float(np.sqrt(np.mean(np.square((run[n:] - run[:-n]) / n))))
        self.heard += dt if f.energy > 0.05 else 0.0
        self.since = min(999.0, self.since + dt / s.span)
        self.away = max(self.gone, self.away - 3 * dt)  # remembered for a moment while the bass swells
        self.peak = max(loud, self.peak * np.exp(-dt / 0.5))
        self.full = max(loud, self.full * np.exp(-dt / 120), 0.02)
        jump = loud > 0.5 * self.full and loud > 0.03 and loud > 2.5 * self.usual
        back = self.heard > 4 and jump and (self.away > 1.2 or loud > 4.5 * self.usual)
        self.hit = bool(self.since > 12 and back)
        self.usual += (self.peak - self.usual) * (1 - np.exp(-dt / 1.3))
        self.gone = self.gone + dt if self.peak < 0.42 * self.full and self.heard > 4 else 0.0
        if self.hit:
            self.since, self.gone, self.away = 0.0, 0.0, 0.0
            self.count += 1
        return self


def _path(cube, *corners):
    """The lights along a string of corners, and how far along it each is, in edges."""
    s = np.full(cube.n, 9.0, np.float32)
    for i, (a, b) in enumerate(zip(corners, corners[1:])):
        idx, along = cube.route(a, b)
        s[idx] = np.minimum(s[idx], along + i)
    here = np.flatnonzero(s < 9)
    return here, s[here]


def _blade(s, length, tick=0.10):
    """The tape out to this length. The ticks are printed on it, so they slide along with the tip."""
    from_tip = length - s
    inch = from_tip / tick
    ink = (inch % 1.0 < 0.24) | (inch % 5.0 < 0.45)
    return (s < length) & ~(ink & (from_tip > 0.05)), np.abs(from_tip - 0.03) < 0.045


def setup(cube):
    at = Place(cube)
    spits = {(home, turn): _path(cube, home, home ^ turn) for home in HOMES for turn in (4, 2, 1)}
    # The loose half, swinging about the front post in the plane of the front
    front = at.z > 0.70
    dx, dy = at.x + 0.96, 0.96 - at.y
    return {"hero": Hero("stab", 200, 1600), "score": Score(fade=False), "weight": Weight(), "at": at, "spits": spits,
            "main": _path(cube, CASE, POST, PAST), "fallen": _path(cube, CASE, POST, FOOT, END),
            "pair": (_path(cube, 6, 7, 5, 1), _path(cube, 2, 3, 1, 5)), "lintel": _path(cube, CASE, POST),
            "front": front, "swing": np.arctan2(dy, np.maximum(dx, 0)).astype(np.float32),
            "far": np.hypot(dx, dy).astype(np.float32), "high": np.clip((at.y - 0.70) / 0.28, 0, 1).astype(np.float32),
            "floor": front & (at.y < -0.70) & ~at.corner, "ruler": np.floor((at.x + 1) * 2 - 1e-4),
            "mark": (at.x * 2 + 4) % 1.0 < 0.72, "red": np.zeros(8),
            "long": 0.15, "shown": 0.15, "shots": [], "plumb": [], "turn": 0, "stress": 0.0, "still": 0.0,
            "calm": 0.0, "thin": 9.0, "since": 999.0, "drops": 0, "double": False}


def _add(rgb, tone, power):
    """Add light only where there is some."""
    i = np.flatnonzero(power)
    if len(i):
        rgb[i] += np.multiply.outer(power[i].astype(np.float32), tone)


def _draw(rgb, c, path, length, body, end=0.0):
    """Tape and its steel tip, out to this length along a path."""
    here, s = path
    on, tip = _blade(s, length)
    for tone, power in ((c["tape"], on * body), (c["steel"], tip * end)):
        i = np.flatnonzero(power)
        if len(i):
            rgb[here[i]] += np.multiply.outer(power[i].astype(np.float32), tone)


def _buckle(st, c, rgb, b):
    """Four beats: snap, fall, floor, and home."""
    at, red = st["at"], st["red"]
    if st["double"]:
        # Two tapes, in along the sides, down both posts and across each other on the floor
        length = 1.0 if b < 0.3 else min(3.0, 1 + (b - 0.3) / 0.5) if b < 2.4 else 3 * (1 - min(1.0, (b - 2.4) / 0.8) ** 2)
        if b < 0.6:
            red[[7, 3]] = 1.0
        if 0.75 < b < 1.3:
            red[[5, 1]] = 1.0
        if b > 3.1:
            red[[6, 2]] = 1.0
        for path in st["pair"]:
            _draw(rgb, c, path, length, 1.05, 1.2)
        if b < 2.4:
            _draw(rgb, c, st["lintel"], 1.1, 1.0)
            if b < 0.5:
                rgb[st["lintel"][0]] += c["steel"] * np.float32(0.8 * (1 - 2 * b))
        return
    if b < 0.5:
        red[POST] = 1.0
    if b < 1.4:
        _draw(rgb, c, st["lintel"], 1.0, 1.0)
        angle = np.pi / 2 * min(1.0, (b / 1.3) ** 1.6)
        reach = st["front"] & (st["far"] < 2.2)
        line = reach & (np.abs(st["swing"] - angle) * np.maximum(st["far"], 0.3) < 0.13)
        blur = reach & (st["swing"] < angle) & (st["swing"] > angle - 0.45) & (at.x > -0.7)
        _add(rgb, c["steel"], line * 1.1)
        _add(rgb, c["tape"], blur * 0.6)
    else:  # it has hit the post, and the end of it whips across the floor
        length = min(3.0, 2 + (b - 1.4) / 0.4) if b < 2.6 else 3 * (1 - min(1.0, (b - 2.6) / 0.6) ** 2)
        if b < 1.7:
            red[FOOT] = 1.0
        if 1.75 < b < 2.0:
            red[END] = 1.0
        if b > 3.1:
            red[CASE] = 1.0
        if length > 0:
            _draw(rgb, c, st["fallen"], length, 1.0, 1.2)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    hero, at, red = st["hero"], st["at"], st["red"]
    s = st["score"].follow(f, hero)
    ear, beats, up = s.ear, dt / s.span, st["weight"].follow(f, s)
    if f.discontinuity:
        st["shots"].clear()
        st["plumb"].clear()
        red[:] = 0.0
        st.update(long=0.15, shown=0.15, stress=0.0, still=0.0, calm=0.0, thin=9.0, since=999.0, drops=0, double=False)
    alive = min(1.0, 3 * f.energy)
    red *= np.exp(-beats / 0.4)
    st["since"] = min(999.0, st["since"] + beats)
    if ear.drive < 0.45 and st["since"] > 16:
        st["calm"] += beats
    elif ear.drive > 0.85:
        st["calm"] = 0.0
    # Holding its breath: nearly no bass, or no sound at all
    hold = up.heard > 4 and (up.usual < 0.42 * up.full or up.gone > 0.25) and st["since"] > 8
    st["thin"] = 0.0 if hold else st["thin"] + dt
    st["still"] += (hold - st["still"]) * (1 - np.exp(-dt / 0.08))
    # A hard stop and the bass back is the double. The weight creeping back on a beat buckles one.
    one = st["since"] > 28 and st["thin"] < 4 and (s.drop or st["calm"] > 5 and ear.drive > 0.6 and ear.beat)
    if up.hit or one:
        st["double"] = up.hit
        st.update(since=0.0, calm=0.0, thin=9.0, still=0.0, stress=0.0, long=0.15, shown=0.15)
        st["drops"] += 1
        st["shots"].clear()
        st["plumb"].clear()
    since, drops = st["since"], st["drops"]
    buckling = since < 3.4
    loose = drops > 0 and since >= 3.4 and st["calm"] < 6
    move = 1 - st["still"]
    dim = (0.28 + 0.72 * move) * alive
    stab = (hero.note or ear.beat and hero.since > 0.9 * s.span) and move > 0.5

    if buckling:
        _buckle(st, c, rgb, since)
    elif not loose:
        # --- the beats counted along the floor, four to the bar --------------------------------------------
        count = (ear.beats - 1) % 4
        marks = st["floor"] & st["mark"]
        _add(rgb, c["pencil"], ((marks & (st["ruler"] <= count)) * 0.40 + (marks & (st["ruler"] == count)) * ear.thump * 0.7) * dim * move)
        # --- the measure: out across the front in about eight bars, then an inch at a time past the post -----------
        st["long"] = min(1.98, st["long"] + beats * alive * move * (0.036 if st["long"] < 1.05 else 0.007))
        if hero.note and move > 0.5:
            st["long"] = min(1.98, st["long"] + 0.015)
            st["stress"] = 1.0
        if st["long"] > 1.9 and s.drive > 0.5 and s.opened % 32 == 0 and ear.beat:
            st["long"] = 0.15  # thought better of it
            red[CASE] = 1.0
        st["stress"] *= np.exp(-beats / 0.35)
        st["shown"] += (st["long"] - st["shown"]) * (1 - np.exp(-beats / 0.09))
        long = st["shown"]
        over = np.clip(long - 1.0, 0, 1.0)
        shiver = 0.015 * over * (0.4 + st["stress"]) * np.sin(f.t * 47) * move
        # Past the post it sags on to the lower strips towards the tip
        here, along = st["main"]
        droop = over * np.clip(along - 1, 0, 1) ** 2 * (1 + 0.25 * np.sin(f.t * 23) * st["stress"] * move)
        flat = np.where(along <= 1, 1.0, np.clip(1.6 - 1.6 * droop * st["high"][here], 0.1, 1))
        _draw(rgb, c, st["main"], long + shiver, flat * (0.72 + 0.35 * st["stress"]) * dim, (0.7 + 0.5 * st["stress"]) * dim)
        red[POST] = max(red[POST], over * (0.35 + 0.5 * st["stress"]) * dim)  # the strain
        # --- a short blade plumbs one front post or the other on every stab ---------------------------------------------
        if stab and s.opened >= 16:
            st["turn"] += 1
            st["plumb"] = st["plumb"][-2:] + [[0.0, (CASE, POST)[st["turn"] % 2 if long > 1 else 0], 0.45 + 0.6 * hero.pitch]]
        for shot in st["plumb"]:
            shot[0] += beats
            a = shot[0]
            length = shot[2] * (1 - np.exp(-a / 0.08)) if a < 0.6 else shot[2] * (1 - (a - 0.6) / 0.3)
            if length > 0:
                _draw(rgb, c, st["spits"][shot[1], 2], length, 0.95 * dim, 1.1 * dim)
        st["plumb"] = [x for x in st["plumb"] if x[0] < 0.9]
    else:
        # --- after the buckle: three full blades for every stab, red where they hit ------------------------------------
        home = HOMES[(int(since // 32) + drops - 1) % 4]
        duel = st["double"] or int(since // 32) % 4 == 3
        if stab:
            st["turn"] += 1
            st["shots"] = st["shots"][-1:] + [[0.0, home ^ 6 if duel and st["turn"] % 2 else home, 0.0, False]]
        st["long"] = st["shown"] = 0.15
        for shot in st["shots"]:
            newest = shot is st["shots"][-1]
            shot[0] += beats
            if not shot[3] and (not newest or shot[0] > 1.4 or shot[0] > 0.6 and not hero.on):
                shot[3] = True
            before = shot[2]
            shot[2] += ((-0.1 if shot[3] else 1.12) - shot[2]) * (1 - np.exp(-beats / (0.14 if shot[3] else 0.09)))
            if shot[3] and shot[2] < 0.06:
                red[shot[1]] = max(red[shot[1]], 0.7)
                shot[2] = -1.0
                continue
            for turn in (4, 2, 1):
                _draw(rgb, c, st["spits"][shot[1], turn], shot[2], (1.0 if newest else 0.6) * dim, 1.1 * dim)
                if before < 0.95 <= shot[2]:
                    red[shot[1] ^ turn] = 1.0
        st["shots"] = [x for x in st["shots"] if x[2] >= 0]
        for k in (home, home ^ 6)[:1 + duel]:
            red[k] = max(red[k], (0.45 + 0.45 * ear.thump) * dim)

    # --- the corners: the case, and wherever a blade has just hit -----------------------------------------------
    if not loose and not buckling:
        red[CASE] = max(red[CASE], (0.40 + 0.35 * ear.thump * s.drive) * dim)
    for k in np.flatnonzero(red > 0.04):
        near = np.clip(1.5 - at.gaps[:, k] / (0.10 + 0.10 * red[k]), 0, 1) * min(1.0, 1.2 * red[k])
        i = np.flatnonzero(near)
        rgb[i] = rgb[i] * (1 - 0.8 * near[i, None]).astype(np.float32) + np.multiply.outer(near[i].astype(np.float32), c["case"])
