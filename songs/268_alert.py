"""A motion alarm in a museum at night, and a thief small enough to beat it.

Four ideas. The BEAMS are thin red laser sheets, seen only as hard marks where they cut the frame,
and they go out around whatever slips between them. The THIEF is one cold white dot: every alert
note makes it leap to another corner, leaving a short streak, and between notes it creeps.
The JEWEL is one gold corner that glows alone in the dark. The ALARM is what the bass sets off.

Intro: a few beams arm, one more every eight beats, and hunt up and down. Breakdown: the jewel, one
slow beam and the creeping thief. First drop: every beam snaps through the thief like pins, then
shutters slam, the motion sensor pings shells round the thief, a siren lamp turns, a web of beams
tilts. Second drop: the jewel is gone. The thief is gold now, runs with a double in the opposite
corner, and the beams are broken into dashes. Outro: one beam guarding an empty corner.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Alert", "artist": "En_Vy", "bpm": 140, "seconds": 219}
SWATCHES = {"laser": "#ff0618", "alarm": "#ff3a00", "thief": "#d8f4ff", "jewel": "#ffb01c", "night": "#06203c"}
JEWEL = 7


def setup(cube):
    n = cube.rng.normal(size=(5, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    return {"hero": Hero("lead", 380, 1100), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "corners": np.asarray(cube.corner_xyz, np.float32), "pins": n.astype(np.float32),
            "from": 0, "to": 1, "step": 0.0, "leap": False, "streak": np.zeros(cube.n, np.float32),
            "clock": 0.0, "pulse": 0.0, "count": 0, "pings": [], "turn": 0.0, "growl": 0.0}


def _cut(d, width):
    """A laser sheet where it meets the frame: a hard line."""
    return np.clip(2.0 - 2.0 * np.abs(d) / width, 0, 1)


def _next(s, rng):
    """Arrive, then pick another way on, never straight back."""
    was, s["from"] = s["from"], s["to"]
    ways = [s["from"] ^ a for a in (4, 2, 1) if s["from"] ^ a != was]
    s["to"], s["step"] = int(ways[int(rng.integers(2))]), 0.0


def render(f, rgb):
    h, g, st, c = f.state["hero"], f.state["at"], f.state, f.colour
    s = st["score"].follow(f, h)
    ear, xyz, beats = s.ear, st["xyz"], f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["streak"][:] = 0
        st["count"], st["pings"] = 0, []
    st["clock"] += beats
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-beats / 0.4)
    st["growl"] += (ear.rumble - st["growl"]) * (1 - np.exp(-f.dt / 0.04))
    st["pings"] = [[age + beats, at] for age, at in st["pings"] if age < 2.6]
    if ear.beat:
        st["count"] += 1
    clock, pulse, growl = st["clock"], st["pulse"], st["growl"]
    storm = s.storm * (s.drops > 0 or s.opened > 24)  # the first few kicks don't trip anything
    stolen = s.drops >= 2

    # --- the thief: a leap for each note, a creep between ---------------------
    ping = ear.beat and st["count"] % 2 == 0
    if h.note or s.drop:
        if st["leap"] or st["step"] > 0.5:
            _next(st, f.cube.rng)
        st["leap"] = True
        ping = storm > 0.5
    st["step"] += beats * (2.6 if st["leap"] else 0.10 + 0.25 * storm)
    if st["step"] >= 1:
        _next(st, f.cube.rng)
        st["leap"] = False
    a, b = st["corners"][st["from"]], st["corners"][st["to"]]
    thief = a + (b - a) * st["step"]
    if ping:  # the sensor hears it move: a shell from the thief, or from the jewel's corner
        st["pings"] = st["pings"][-4:] + [[0.0, st["corners"][JEWEL] if s.scene // 4 % 2 else thief]]
    gap = np.sqrt(np.square(xyz - thief).sum(axis=1))
    dot = np.clip(2.0 - gap / (0.11 + 0.07 * h.shine), 0, 1)
    if stolen:  # the double, always in the opposite corner
        dot = np.maximum(dot, np.clip(2.0 - np.sqrt(np.square(xyz + thief).sum(axis=1)) / 0.13, 0, 1))
    st["streak"] *= np.exp(-beats / 0.55)
    np.maximum(st["streak"], dot, out=st["streak"])
    hide = np.clip((gap - 0.38) * 12, 0, 1)  # beams go out where it slips through

    # --- the beams ------------------------------------------------------------
    red = np.zeros(f.cube.n, np.float32)
    scene, again = s.scene % 4, s.scene // 4 % 2  # the second time round, each trap is reversed
    order = (3, 0, 2, 1) if stolen else (0, 1, 2, 3)
    scene = order[scene]
    if storm < 0.98:
        armed = 1 if s.drive < 0.5 else min(4, 1 + s.opened // 8)
        calm = np.zeros_like(red)
        for i in range(armed):  # sheets that stop, look, and move on: no smooth sweep
            t = clock / (8 if armed == 1 else 4) + 0.37 * i
            k = np.floor(t) + np.clip((t % 1.0 - 0.45) / 0.55, 0, 1)
            axis = (1, 0, 2, 1)[i]
            calm = np.maximum(calm, _cut(xyz[:, axis] - 1.22 * np.sin(1.9 * k + i), 0.08))
        red += calm * (0.5 + 0.5 * pulse * s.drive) * (1 - storm)
    pinned = np.clip(1.5 - s.since / 3.0, 0, 1) if s.since < 5 else 0.0
    if pinned > 0:  # tripped: five sheets all through the thief, swinging shut on it
        for i, n in enumerate(st["pins"]):
            tilt = np.roll(n, 1) * np.exp(-s.since * 1.6) * 0.9
            red = np.maximum(red, _cut((xyz - thief) @ (n + tilt), 0.15) * pinned)
    if storm > 0.02:
        loud = storm * (1 - min(1.0, 1.4 * pinned))
        if scene == 0:  # shutters: hazard bars slam down a quarter at a time, one side then the other
            q = st["count"] % 8
            side = (g.x > 0) == (q < 4)
            up = 1 - g.up if again else g.up
            low = 1 - (q % 4 + 1) / 4
            bars = ((g.up * 9) % 1.0 < 0.6) & g.post & (up > low) & side
            edge = ((np.abs(up - low) < 0.06) | (up > 0.95)) & side
            red += (bars * (0.75 + 0.45 * growl) + edge * (0.5 + 0.7 * pulse)) * loud
        elif scene == 1:  # the motion sensor: a shell leaves the thief on every alert, and on every other beat
            for age, at in st["pings"]:
                far = np.sqrt(np.square(xyz - at).sum(axis=1))
                red += _cut(far - 0.2 - 1.5 * age, 0.2) * loud * (1.15 - 0.3 * age)
        elif scene == 2:  # the siren lamp: two hard blades of light, faster as the bass opens
            st["turn"] += beats * (0.10 + 0.16 * growl)
            blade = np.abs((g.around - st["turn"]) * 2 % 1.0 - 0.5)
            red += (blade > 0.36) * loud * (0.45 + 0.55 * growl)
            red += (np.abs(blade - 0.34) < 0.012) * loud
        else:  # a web of tilted beams that jolts on the beat
            st["turn"] += beats * 0.03 + (0.06 if ear.beat else 0.0)
            for i in range(4):
                v = 6.283 * (st["turn"] * (1 if i % 2 else -1) + i / 4)
                n = np.array([np.cos(v), 0.75 * (1 if i < 2 else -1), np.sin(v)], np.float32)
                red += _cut(xyz @ n / 1.25 - 0.35 * (i - 1.5), 0.11 + 0.11 * growl) * loud
    red *= hide
    if stolen:  # the system is failing
        red *= ((g.up + g.across) * 7 + np.floor(clock * 2) * 0.5) % 1.0 < 0.72
    np.clip(red, 0, 1.2, out=red)
    rgb += c["laser"] * (red * alive * (1 - 0.35 * h.shine))[:, None]
    rgb += c["alarm"] * (red**3 * 0.4 * storm * alive)[:, None]

    # --- the jewel ------------------------------------------------------------
    away = g.gaps[:, JEWEL]
    still = 1 - storm
    if not stolen:
        glint = 0.7 + 0.3 * np.sin(1.57 * clock + 30 * g.grain)
        rgb += c["jewel"] * ((away < 0.15) * glint * alive * (0.10 + 0.6 * still * (1 - 0.6 * s.drive)))[:, None]
    # moonlight on two edges when everything holds its breath
    moon = ((g.edge == 0) | (g.edge == 6)) * (1 - s.drive) * still * alive
    rgb += c["night"] * moon[:, None]
    rgb *= s.light

    # --- the hero last --------------------------------------------------------
    tone = c["jewel"] if stolen else c["thief"]
    level = (0.55 + 0.75 * h.shine) * alive * s.hero_light
    rgb += tone * (st["streak"] ** 1.5 * level)[:, None]
    rgb += c["thief"] * (dot * level * 0.6)[:, None]
