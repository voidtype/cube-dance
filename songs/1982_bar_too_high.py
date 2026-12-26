"""A pole vault with the bar set too high. A lime runner sprints the red track along the front floor,
one stride a beat, plants a glassy blue pole in the corner, climbs it and slides back down, and has
another go the other way. In the build the pole bends almost double: the light coils into the planted
corner until only a hard blue knot is left. At the drop it whips straight right across the front and
the runner is over, lying on their back above the bar while slabs of sky fall slowly past and the red
landing mat heaves on every kick. Later drops send them round in lazy somersaults.

The singer is the crossbar: her voice draws it outwards along the front top rail and down its stands.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Atmosphere (Extended Mix)", "artist": "FISHER", "bpm": 126, "seconds": 351}
SWATCHES = {"lime": "#a8ff00", "glass": "#009dff", "sky": "#1238ff", "track": "#ff2a12", "chalk": "#fff1dc"}


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("voice", 280, 900), "score": Score(), "at": at, "clock": 0.0, "whip": 9.0,
            "side": 1.0, "fall": 0.0, "knot": 0.0, "say": 0.0,
            "near": np.where(at.z > 0, 1.0, 0.55).astype(np.float32),
            "air": np.where(at.z > 0.6, 1.0, 0.06).astype(np.float32),
            "floor": np.where(at.z > 0.6, 1.0, np.where(at.z > -0.7, 0.5, 0.0)).astype(np.float32),
            "bar": (at.y > 0.8) & (at.z > 0.75), "stand": (np.abs(at.x) > 0.75) & (at.z > 0.75)}


def over(rgb, mask, colour, bright=1.0):
    """Lay a hard shape on top of what's there."""
    at = np.flatnonzero(mask > 0.004)
    if len(at):
        m = np.minimum(mask[at], 1).astype(np.float32)[:, None]
        rgb[at] = rgb[at] * (1 - m) + m * (colour * np.float32(bright))


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, near = s.ear, f.dt / s.span, st["near"]
    if f.discontinuity:
        st.update(whip=9.0, knot=0.0, say=0.0)
    clock = st["clock"] + beats * (1.0 if s.drive > 0.4 else 0.5)  # slow motion with no beat
    if ear.beat and s.drive > 0.4:
        clock += 0.6 * (round(clock) - clock)
    if s.drop:
        clock, st["whip"], st["side"] = 0.0, 0.0, st["side"]
    st["clock"] = clock
    st["whip"] = whip = min(99.0, st["whip"] + beats)
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    up = float(np.clip((storm - 0.4) * 3, 0, 1))  # over the bar, or still on the ground
    thump = ear.thump
    st["say"] += (h.level - st["say"]) * (1 - np.exp(-f.dt / 0.12))
    # Coiling: only the last bars before a chorus
    goal = np.clip((14 - s.togo) / 13, 0, 1) if s.togo < 14 else 0.0
    st["knot"] += (goal - st["knot"]) * (1 - np.exp(-f.dt / (0.15 if goal > st["knot"] else 0.03)))
    knot = st["knot"]

    # --- the sky, falling past in slabs ----------------------------------------------
    st["fall"] += beats * (0.06 + 0.07 * drive + 0.09 * up)
    band = (g.y * 0.42 + 0.05 * g.x + st["fall"]) % 1.0
    wide = 0.28 + 0.20 * up
    slab = np.clip((wide - band) * 40, 0, 1) * np.clip(band * 40, 0, 1)
    rgb += c["sky"] * (slab * st["air"] * alive * (0.32 + 0.68 * up))[:, None]
    lip = np.clip(1 - np.abs(band - wide + 0.025) * 32, 0, 1) * (0.25 + 0.75 * up)
    over(rgb, lip * st["air"] * alive * 0.9, c["glass"], 1.0)

    # --- the red track. When the runner is up, it's the mat they'll land on ------------------
    heave = -0.80 + 0.12 * drive * thump + up * (0.20 + 0.40 * thump * (1 - 0.35 * np.abs(g.x)))
    mat = np.clip((heave - g.y) * 14, 0, 1)
    over(rgb, mat * st["floor"] * alive, c["track"], (0.22 + 0.42 * up) + (0.42 - 0.06 * up) * thump * drive)
    lanes = (np.abs((g.x * 4 + 0.5) % 1.0 - 0.5) < 0.10) & (g.y < -0.86) & (g.z > 0.7)
    over(rgb, lanes * (alive * (1 - up) * 0.8), c["chalk"], 0.6)

    # --- one attempt: eight beats, then back the other way -------------------------------------
    lap, u = int(clock // 8), clock % 8
    way = 1.0 if lap % 2 == 0 else -1.0
    ground = alive * (1 - up) * (1 - knot)
    if ground > 0.02:
        if u < 4:  # four strides
            step = np.floor(u) + min(1.0, 1.7 * (u % 1.0)) ** 0.7
            dx, dy = way * (-0.95 + 1.9 * step / 4), -0.9 + 0.12 * np.sin(np.pi * (u % 1.0))
            behind = (dx - g.x) * way
            trail = np.clip(1.1 - behind, 0, 1) * (behind > 0) * (g.y < -0.72)
            over(rgb, trail * near * ground * 0.75, c["lime"], 0.5)
            pole = ((g.x - dx) * way > 0) & ((g.x - dx) * way < 0.95) & (np.abs(g.y + 0.88) < 0.14)
        else:  # up the pole and, the bar being where it is, down again
            v = u - 4
            high = np.sin(np.pi * min(1.0, v / 4)) ** 0.6
            dx, dy = way * 0.92, -0.9 + 1.55 * high
            wobble = 0.10 * high * np.sin(2 * np.pi * v)
            pole = (np.abs(g.x - dx - wobble * way) < 0.26) & (g.y < dy)
            slant = np.abs((g.x * way + 1) * 0.5 * (dy + 1) - (g.y + 1)) < 0.10  # its shadow on the far rails
            over(rgb, slant * near * ground * 0.6, c["glass"], 0.55)
        over(rgb, pole * near * ground, c["glass"], 0.75 + 0.25 * thump)
        dot = np.hypot(np.hypot(g.x - dx, g.y - dy), 0.7 * (g.z - 0.95))
        over(rgb, np.clip((0.36 + 0.08 * thump - dot) * 12, 0, 1) * ground, c["lime"], 1.0)

    # --- the crossbar sings --------------------------------------------------------------------
    say = st["say"]
    rattle = 0.04 * ear.crack * np.sin(9 * g.x + 40 * f.t)
    bar = st["bar"] * np.clip((0.18 + 1.0 * say - np.abs(g.x + rattle)) * 8, 0, 1)
    stand = st["stand"] * np.clip((g.y - 1.0 + 1.5 * max(0.0, say - 0.35)) * 8, 0, 1)
    bright = (0.35 + 0.65 * say) * alive * (1 - 0.35 * up)
    over(rgb, np.maximum(bar, stand) * bright, c["chalk"], 0.95)

    # --- the bend: all the light is squeezed into the corner where the pole is planted ----------
    side = st["side"]
    if knot > 0.01:
        r = np.hypot(np.hypot(g.x - side, g.y + 1), g.z - 1)
        size = 3.0 * (1 - knot) ** 1.3 + 0.42 + 0.12 * thump
        rgb *= np.clip((size - r) * 6, 0, 1)[:, None] * 0.8 + 0.2 * (1 - knot)
        over(rgb, np.clip(1 - np.abs(r - size + 0.13) * 6, 0, 1) * knot, c["glass"], 1.0)
    rgb *= s.light
    if knot > 0.6:
        over(rgb, np.clip((0.42 - r) * 9, 0, 1) * s.hero_light, c["glass"], 0.8)

    # --- the whip: a straight pole swings from that corner clean across the front -----------------
    if whip < 1.6 and up > 0:
        swing = np.pi * 0.95 * min(1.0, whip / 1.1) ** 0.6
        angle = np.arctan2(g.y + 1.02, (side * 1.02 - g.x) * side)  # 0 along the floor
        gone = np.clip((swing - angle) * 6, 0, 1)
        hot = np.clip(1 - np.abs(angle - swing) * 5, 0, 1) * (1.6 - whip)
        rgb *= (0.35 + 0.65 * gone)[:, None]
        over(rgb, hot, c["chalk"], 1.0)

    # --- the runner, on their back above the bar -----------------------------------------------
    if up > 0.02:
        if s.drops >= 2 and s.scene % 2 == 1:  # a lazy somersault round the front
            a = 2 * np.pi * clock / 16 + np.pi / 2
            k = 0.95 / max(abs(np.cos(a)), abs(np.sin(a)))
            dx, dy = k * np.cos(a), k * np.sin(a)
        else:
            dx, dy = 0.62 * np.sin(2 * np.pi * clock / 16), 0.92
        rise = min(1.0, whip / 0.7)
        dx, dy = side * (1 - rise) + dx * rise, -1 + (dy + 1) * rise
        spots = [(dx, dy)] + ([(-dx, dy if s.scene % 2 == 0 else -dy)] if s.drops >= 3 else [])
        for px, py in spots:
            gap = np.hypot(np.hypot((g.x - px) * 0.75, g.y - py), 0.8 * (g.z - 0.95))
            over(rgb, np.clip((0.52 - gap) * 14, 0, 1) * up, c["sky"], 0.10)  # dark air round them
            over(rgb, np.clip((0.38 + 0.07 * thump - gap) * 14, 0, 1) * up * s.hero_light, c["lime"], 1.0)
    if s.since > 24 and s.togo > 90 and s.storm < 0.3:
        st["side"] = way
