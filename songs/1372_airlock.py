"""An airlock with two solid shutters, left and right, and never both open. Behind the left one an
orange warning beacon turns; behind the right one there's only black with stars. Pale mist drains
to the gap between them, and a pressure line sinks down the posts, a notch with every clear note.

When the drums come in the lock cycles faster: one side slams shut in striped steel as the other opens, each
kick puffs mist out of the gap. At the drop both shutters are open. The mist blasts from the middle and
everything loose, orange, stars and scraps of steel, is sucked out sideways in long flat streaks. Kicks are
gusts, snares throw a striped shutter across one side for a moment, and the bass keeps the beacon burning on
the floor. After eight bars it all blows one way, right across the cube. The second drop starts that way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Airlock", "artist": "Kove", "bpm": 175.0, "seconds": 296}
SWATCHES = {"warning": "#ff6200", "steel": "#8fa6b8", "mist": "#c8e6e0", "space": "#1c1f8c", "deep": "#3038ff", "star": "#f4f6ff"}


def setup(cube):
    at, rng = Place(cube), cube.rng
    row = (np.clip((at.y + 1) * 3, 0, 5.99).astype(int) + 10 * np.clip((at.z + 1) * 3, 0, 5.99).astype(int))
    stripe = ((at.y * 0.9 + np.abs(at.x) * 0.9 + at.z * 0.25) * 2.1).astype(np.float32)
    return {"hero": Hero("lead", 320, 900), "score": Score(), "at": at, "row": row, "stripe": stripe,
            "pace": (0.75 + 0.5 * rng.random(60)).astype(np.float32)[row],
            "slot": (9 * rng.random(60)).astype(np.float32)[row],
            "long": (0.26 + 0.22 * rng.random(60)).astype(np.float32)[row], "kinds": rng.integers(0, 6, 256),
            "left": at.x < -0.10, "right": at.x > 0.10, "near": (0.6 + 0.4 * (at.z > 0.6)).astype(np.float32),
            "rail": np.abs(at.x) < 0.72, "angle": at.around,
            "shut": np.array([1.0, 1.0]), "open": 0, "clock": 0.0, "travel": 0.0, "beam": 0.0,
            "gust": 9.0, "slam": np.zeros(2), "last": 0, "line": 0.0, "power": 0.0, "notch": 0.0}


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, line=0.0, power=0.0, gust=9.0)
        st["slam"][:] = 0
    alive = min(1.0, 3 * f.energy)
    storming = s.since < 20 or s.storm > 0.6 or s.drops > 0 and s.drive > 0.6
    st["power"] += (storming - st["power"]) * (1 - np.exp(-beats / (0.05 if storming else 1.5)))
    power, busy = st["power"], s.drive * (1 - st["power"])
    near, x, y = st["near"], at.x, at.y

    st["gust"] += beats
    st["slam"] *= np.exp(-beats / 0.5)
    st["notch"] *= np.exp(-beats / 0.8)
    if ear.beat:
        st["gust"] = 0.0
    if s.drop:
        st["travel"], st["gust"] = 0.0, 0.0
    if ear.snap and power > 0.5 and st["slam"].max() < 0.35 and s.since > 3:
        st["last"] ^= 1
        st["slam"][st["last"]] = 1.0
    if h.note:
        st["notch"] = 1.0
        st["line"] += 0.03
    puff = np.exp(-st["gust"] / 0.5)

    # --- the lock, cycling: one side shuts before the other opens
    lock = (1 - power) * alive
    if lock > 0.01:
        building = 0.5 if s.togo < 16 and s.drive > 0.5 else 1 - 0.2 * busy
        st["clock"] += beats / (4 if s.drive > 0.5 else 16)
        side, phase = int(st["clock"]) % 2, st["clock"] % 1.0
        ajar = np.clip(min(phase, 1 - phase) * 6, 0, 1)  # shut at both ends of its turn
        goal = [1.0, 1.0]
        goal[side] = 1.0 - ajar
        st["shut"][:] = goal
        st["beam"] += beats / 4
        for k, half in enumerate((st["left"], st["right"])):
            low = 1.02 - 2.04 * st["shut"][k]  # the shutter comes down from the top
            door = half * np.clip((y - low) * 14, 0, 1)
            bars = np.clip((0.24 - np.abs((st["stripe"] - 0.25 * ear.beats * (s.drive > 0.5)) % 1.0 - 0.5) * 2) * 9, 0, 1)
            steel = door * bars * (0.13 + 0.30 * busy + 0.30 * busy * puff)
            lip = half * np.clip(1 - np.abs(y - low) / 0.07, 0, 1) * (st["shut"][k] < 0.99)
            rgb += ((steel + 0.7 * lip) * near * lock * building)[:, None] * c["steel"]
            way = half * (1 - door)
            if k == 0:
                sweep = np.abs((st["angle"] - st["beam"] + 0.5) % 1.0 - 0.5)
                sweep = np.clip((0.115 - np.minimum(sweep, 0.5 - sweep)) * 14, 0, 1)
                lamp = way * (0.07 + sweep * (0.55 + 0.45 * puff * busy))
                rgb += (lamp * lock * near * building)[:, None] * c["warning"]
            else:
                twinkle = 0.5 + 0.5 * np.sin(TAU * (at.grain * 7 + 0.12 * f.t * (1 + 3 * at.lane)))
                stars = (at.grain > 0.90) * twinkle * (0.7 + 0.3 * h.level)
                rgb += (way * stars * lock * near)[:, None] * c["star"]
                rgb += (way * (0.18 + 0.50 * busy * puff) * lock * near * building)[:, None] * c["space"]
        # mist drains along the rails to the gap
        st["travel"] = (st["travel"] + beats * (0.12 + 0.35 * busy)) % 256
        off = np.abs(x)
        wisp = 0.5 + 0.5 * np.sin(TAU * (off * 1.5 + st["travel"] + at.lane))
        fog = np.clip(0.36 - off, 0, 1) * wisp + np.clip((0.06 + 0.22 * puff * busy - off) * 9, 0, 1) * (0.35 + 0.4 * busy)
        rgb += (fog * st["rail"] * near * lock * 0.75 * building)[:, None] * c["mist"]
        # the pressure line
        st["line"] = (st["line"] + beats / 32) % 1.0
        level = 1.0 - 2.0 * st["line"]
        thin = np.clip(1.5 - np.abs(y - level) / 0.05, 0, 1) * ~st["rail"]
        under = np.clip((level - y) * 14, 0, 1) * ~st["rail"] * 0.10
        rgb += ((thin * (0.45 + 0.55 * st["notch"]) + under) * lock)[:, None] * c["mist"]

    # --- both open: everything goes out sideways
    if power > 0.01:
        blast = max(0.0, 1 - s.since / 16)
        st["travel"] = (st["travel"] + beats * power * (0.40 + 0.75 * puff + 0.8 * blast)) % 256
        one_way = (s.scene + (s.drops >= 2)) % 2 == 1
        q = 0.5 * (x + 1) * 2 if one_way else np.abs(x)
        run = q * 0.65 - st["travel"] * st["pace"] + st["slot"]
        cell = np.floor(run)
        # each scrap has a hard nose and a tail that thins out behind it
        behind = 1 - (run - cell)
        size = st["long"] * (0.85 + 0.30 * puff) + 0.06 + 0.06 * blast
        scrap = np.clip((size - behind) * 20, 0, 1) * (1 - 0.55 * behind / size)
        kind = st["kinds"][(cell.astype(int) * 7 + st["row"] * 13) % 256]
        glow = scrap * near * power * (0.65 + 0.35 * puff)
        # orange from behind the left shutter, the night from behind the right. One way, they mix.
        orange = (kind + st["row"]) % 2 == 0 if one_way else st["left"] | (~st["right"] & (kind % 2 == 0))
        rgb += (glow * ((kind < 5) & orange))[:, None] * c["warning"]
        rgb += (glow * ((kind < 4) & ~orange) * 1.1)[:, None] * c["deep"]
        rgb += (glow * ((kind == 4) & ~orange))[:, None] * c["star"]
        if s.since < 5:  # the first breath takes everything with it
            swept = np.clip((s.since * 1.8 + 0.25 - np.abs(x)) * 12, 0, 1) * np.exp(-s.since / 1.4) * near * power
            rgb += (swept * (x < 0))[:, None] * c["warning"]
            rgb += (swept * (x >= 0))[:, None] * c["deep"]
        # a gust: a wall of mist from the gap, or from one side to the other
        reach = st["gust"] * (2.2 if one_way else 1.25)
        wall = np.clip((0.09 + 0.14 * blast - np.abs(q - reach)) * 12, 0, 1) * np.exp(-st["gust"] / 0.9)
        rgb += (wall * near * power * 0.75)[:, None] * c["mist"]
        # the beacon burns on the floor with the bass
        floor = np.clip((-0.97 + 0.25 * ear.rumble - y) * 14, 0, 1) * ear.rumble
        rgb += (floor * 0.5 * power)[:, None] * c["warning"]
        # a shutter tries to close
        for k, half in enumerate((x < -0.55, x > 0.55)):
            hit = st["slam"][k]
            if hit > 0.05:
                door = half * np.clip((y - 1.0 + 2.6 * min(1.0, 3.0 * (1.0 - hit) + 0.4)) * 14, 0, 1)
                bars = np.clip((0.55 - np.abs(st["stripe"] % 1.0 - 0.5) * 2) * 9, 0, 1)
                rgb *= (1 - door * min(1.0, 2 * hit) * power)[:, None]
                tone = c["warning"] if k == 0 else c["star"]
                rgb += (door * bars * min(1.0, 1.6 * hit) * near * power)[:, None] * tone
    rgb *= s.light
    # The clear notes pulse in the gap, front and centre, on top
    if h.level > 0.05:
        gap = np.clip((0.10 + 0.14 * h.level - np.abs(x)) * 14, 0, 1) * (at.z > 0.6)
        rgb += (gap * h.level * h.shine * alive * s.hero_light * (0.8 - 0.4 * power))[:, None] * c["mist"]
