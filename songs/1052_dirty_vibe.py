"""A rally windscreen caked in mud. Every word of the rap slaps a wet ochre lump onto the frame, the snare
swings two hard white wiper bars across the front and they really clear the arc they pass, and it dirties
again. The drop is the ford: a brown wall of water slams in at the front and tears off to the back, with two
acid-lime headlights punching through it. In turn the car spins doughnuts, its beams raking round the frame."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dirty Vibe ft. Diplo", "artist": "Skrillex", "bpm": 159.99, "seconds": 206}
SWATCHES = {"dry": "#6b3003", "wet": "#ff8c0a", "wiper": "#f4f8ff", "lamp": "#b4ff00", "water": "#8a4208"}

LUMPS = 72
SWING = 1.25  # how far the wipers lean each way, radians


def splats(xyz, rng):
    """Ragged lumps, seven in eight of them on the front."""
    out = np.zeros((LUMPS, len(xyz)), np.float32)
    front, rest = np.flatnonzero(xyz[:, 2] > 0.95), np.flatnonzero(xyz[:, 2] <= 0.95)
    for i in range(LUMPS):
        at = xyz[rng.choice(front if i % 8 else rest)]
        gap = xyz - at
        turn = np.arctan2(gap[:, 1], gap[:, 0] + 0.6 * gap[:, 2])
        ragged = 1 + 0.28 * np.sin(5 * turn + rng.random() * 6) + 0.16 * np.sin(11 * turn + rng.random() * 6)
        out[i] = np.clip((rng.uniform(0.42, 0.78) * ragged - np.linalg.norm(gap, axis=1)) / 0.05, 0, 1)
    return out


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, z = xyz.T
    lump = splats(xyz, cube.rng)
    pivots = [(np.arctan2(x - p, y + 1.5), np.hypot(x - p, y + 1.5)) for p in (-0.75, 0.75)]
    froth = (np.sin(3.3 * x + 2.1 * y) + np.sin(5.2 * y - 2.7 * x + 1) + np.sin(7.1 * x + 4.3 * y + 2)) / 3
    return {"hero": Hero("voice", 250, 1600), "score": Score(), "at": Place(cube), "xyz": xyz, "lump": lump,
            "pivots": pivots, "froth": froth.astype(np.float32), "mud": lump[1:7].max(axis=0) * 0.8,
            "wet": np.zeros(cube.n, np.float32), "next": 8, "swing": 1.0, "way": 1, "lean": SWING, "rest": 0.0,
            "wave": 9.0, "count": 0, "behind": (z < 0.8).astype(np.float32), "spin": 0.0, "sway": 0.0}


def beam(xyz, start, aim, spread):
    """A hard-sided headlight beam, lit where the frame cuts it."""
    way = np.array(aim, np.float32) - np.array(start, np.float32)
    way /= np.linalg.norm(way)
    gap = xyz - np.array(start, np.float32)
    along = gap @ way
    wide = np.sqrt(np.maximum(np.square(gap).sum(axis=1) - along * along, 0))
    return np.clip((spread * along - wide) / 0.05, 0, 1) * (along > 0)


def render(f, rgb):
    st, c = f.state, f.colour
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    z, y = xyz[:, 2], xyz[:, 1]
    mud, wet = st["mud"], st["wet"]
    if f.discontinuity:
        mud[:] = st["lump"][1:7].max(axis=0) * 0.8
        wet[:] = 0
        st["wave"], st["swing"], st["rest"] = 9.0, 1.0, 0.0
    ford = (s.scene + max(s.drops, 1)) % 2 == 1  # the ford, or doughnuts
    storm = float(np.clip(s.storm * 1.5 - 0.6, 0, 1))
    hold = float(np.clip((7 - s.togo) / 4, 0, 1)) if s.togo < 7 else 0.0  # wiped clean before the drop

    # Mud: thrown by the voice, and by the wheels on each kick
    mud *= np.exp(-beats * (0.035 + 0.12 * st["behind"] + 0.5 * hold))
    wet *= np.float32(np.exp(-beats / 0.75))
    thrown = int(h.note) + 2 * int((ear.kick or ear.beat) and f.energy > 0.15)
    if s.drop:
        thrown = 5
    for _ in range(thrown if hold < 0.6 or s.drop else 0):
        lump = st["lump"][st["next"] % LUMPS]
        np.maximum(mud, lump, out=mud)
        np.maximum(wet, lump, out=wet)
        st["next"] += 1

    # Wipers: one swing for each snare, or every four beats if none is heard
    st["rest"] += beats
    if st["swing"] >= 1 and (ear.snap and st["rest"] > 1.6 or st["rest"] > (1.6 if hold > 0 else 4)):
        st["swing"], st["way"], st["rest"] = 0.0, -st["way"], 0.0
    before = st["lean"]
    st["swing"] = min(1.0, st["swing"] + beats / 1.5)
    ease = st["swing"] ** 2 * (3 - 2 * st["swing"])
    st["lean"] = lean = st["way"] * SWING * (2 * ease - 1)
    moving = 1.0 if st["swing"] < 1 else 0.0
    bars = np.zeros(len(z), np.float32)
    lo, hi = min(before, lean) - 0.03, max(before, lean) + 0.03
    for angle, far in st["pivots"]:
        np.maximum(bars, np.clip(2.2 - np.abs(angle - lean) * far / 0.075, 0, 1), out=bars)
        if moving:
            mud[(angle > lo) & (angle < hi)] *= 0.12
    bars *= z > 0.2

    # Dry mud, dim and cracked, that shakes with the bass
    rgb += c["dry"] * (mud * (0.8 + 0.45 * ear.rumble) * (1 - 0.45 * st["behind"]) * (1 - 0.35 * hold))[:, None]

    # The bonnet: a line along the bottom of the front that revs out from the middle with the bass
    rev = (np.abs(xyz[:, 0]) < 0.15 + 1.2 * ear.rumble) & (z > 1.2) & (y < -1.2)
    rgb += c["lamp"] * (rev * (0.35 + 0.5 * ear.thump) * (1 - hold))[:, None]

    if storm > 0.01:
        st["count"] = 0 if s.drop else st["count"] + int(ear.beat)
        st["sway"] += beats
        punch = (0.75 + 0.4 * ear.thump) * storm
        if ford:
            if s.drop or ear.beat and st["count"] % 4 == 0:
                st["wave"] = 0.0
            st["wave"] += beats
            at = 1.45 - 1.05 * st["wave"] + 0.22 * st["froth"]
            tall = 1.4 if s.since < 8 or st["count"] % 8 < 4 else 0.35 + 0.5 * st["froth"]
            wall = (z > at) & (z < at + 1.25) & (y < tall)
            lip = wall & (z < at + 0.28)
            rgb += c["water"] * (wall * 0.75 * storm)[:, None]
            rgb += c["wet"] * (lip * 0.8 * storm)[:, None]
            np.maximum(mud, wall * (st["froth"] > 0.12) * 0.75, out=mud)
            slide = 0.5 * np.sin(st["sway"] * np.pi / 8)
            lift = 0.35 * np.sin(st["sway"] * np.pi / 4)
            lights = np.maximum(beam(xyz, (-0.35, -0.7, -1.7), (-0.95 + slide, -0.25 + lift, 1.3), 0.21),
                                beam(xyz, (0.35, -0.7, -1.7), (0.95 + slide, -0.25 - lift, 1.3), 0.21))
        else:
            st["spin"] += beats * np.pi / 4  # a beam passes the front every four beats
            a = st["spin"]
            tip = np.array([np.sin(a), 0.45 * np.sin(a / 2), np.cos(a)])
            lights = np.maximum(beam(xyz, (0, 0, 0), tip, 0.42), beam(xyz, (0, 0, 0), -tip, 0.42))
            # and a pair of parked lamps keep the front alive
            eyes = np.hypot(np.abs(xyz[:, 0]) - 1.15, y + 0.75) < 0.3 + 0.18 * ear.thump
            lights = np.maximum(lights, eyes * (z > 0.9) * 0.9)
        rgb *= (1 - 0.85 * lights * storm)[:, None]  # the beams cut through the mud
        rgb += c["lamp"] * (lights * punch)[:, None]

    rgb *= s.light * (1 - 0.35 * hold)
    # The fresh lumps and the blades, on top of everything
    if storm > 0.01:
        wet = wet * (1 - 0.85 * lights * storm)
    fresh = wet * (0.75 + 0.35 * h.level) * s.hero_light * (1 - 0.6 * hold)
    rgb += c["wet"] * fresh[:, None]
    blades = bars * (0.35 + 0.65 * moving) * max(s.hero_light, 0.15)
    rgb *= (1 - 0.9 * blades)[:, None]
    rgb += c["wiper"] * blades[:, None]
