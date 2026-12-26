"""The ground under a tree while the sun is being eaten. Every gap between the leaves is a pinhole, so the
floor is dappled with little round suns, and when the moon takes a bite they are all bitten at once.

Quiet: round straw-coloured sun-spots lie along the bottom and climb the front posts, stirring with the leaves.
Every phrase of the song is one eclipse: the bite deepens until all the suns are thin sickles facing one way,
then they shut together and only violet rims are left. The new phrase flicks them open facing the other way.
At full power you look up: the front face is the sun itself, with one huge brass sickle filling a post and curling
round both ends of it, and an indigo moon over the rest. Each snare snaps the moon through to the other side,
each kick and the bass push it wider, and each new phrase it crosses another way: sideways, then up and down, then
aslant. The lead is the diamond ring: a white bead bursting out on the rim of the front, higher notes further round.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Eclipse", "artist": "Sub Focus", "bpm": 174.11, "seconds": 281}
SWATCHES = {"straw": "#ffe08a", "brass": "#ff9a1f", "ember": "#c43a08", "moon": "#2a2cb0", "rim": "#a88cff",
            "diamond": "#fffaf0"}
KNOBS = {"bite": Knob(1.0, 0.5, 1.6), "diamond": Knob(1.0, 0, 1.4)}
R, MID = 0.30, 1.17  # a sun's radius, and the middle of a truss, in metres


def setup(cube):
    ticks = np.array([-MID, -MID / 2, 0, MID / 2, MID])
    grid = np.stack(np.meshgrid(ticks, ticks, ticks, indexing="ij"), -1).reshape(-1, 3)
    suns = grid[(np.abs(np.abs(grid) - MID) < 0.01).sum(axis=1) >= 2]  # only where there's a truss
    gaps = np.linalg.norm(cube.xyz[:, None] - suns[None], axis=2)
    which = gaps.argmin(axis=1)
    front = suns[:, 2] > 1
    # The order they come out in: the front's floor, its posts, the rest of the floor, the top
    order = (suns[:, 1] + MID) / (2 * MID) * 0.55 + np.where(front, 0.0, 0.42) + 0.03 * cube.rng.random(len(suns))
    xy = cube.xyz[:, :2]
    return {"hero": Hero("lead", 330, 1100), "score": Score(fade=False), "at": Place(cube),
            "which": which, "off": (cube.xyz - suns[which]).astype(np.float32), "order": order[which],
            "front": front[which], "phase": cube.rng.random((len(suns), 3)) * 6.283,
            "disc": np.hypot(xy[:, 0], xy[:, 1]), "face": cube.xyz[:, 2] > 0.95,
            "xy": xy.astype(np.float32), "turn": 0, "loud": 0.0, "full": 0.4, "moon": np.array([2.2 * R, 0.0]), "side": 1.0, "togo": 64.0, "count": 0.0,
            "snare": 9.0, "ring": 9.0, "kick": 0.0, "wind": 0.0, "bead": np.array([MID, MID, MID]), "burst": 0.0,
            "open": 9.0, "power": 0.0}


def render(f, rgb):
    st, g, c, h = f.state, f.state["at"], f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(count=0.0, snare=9.0, ring=9.0, open=9.0, kick=0.0, burst=0.0)

    # How hard it's playing, against the loudest so far
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.3 * f.energy
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / 0.35))
    st["full"] = max(0.4, st["loud"], st["full"] * np.exp(-dt / 300))
    want = np.clip((st["loud"] / st["full"] - 0.38) / 0.45, 0, 1)
    st["power"] += (want - st["power"]) * (1 - np.exp(-dt / (0.15 if want > st["power"] else 0.8)))
    power, alive = st["power"], min(1.0, 3 * f.energy)

    # Every phrase is one eclipse. With no deck, count sixty-four beats.
    st["count"] = (st["count"] + beats) % 64
    song = f.track if f.track and f.track.phrase else None
    left = song.next_phrase_in if song else None
    togo = left / s.span if left is not None else 64 - st["count"]
    if togo > st["togo"] + 3 and st["togo"] < 2 or s.drop:
        st["side"], st["open"] = -st["side"], 0.0
        st["turn"] += 1
    st["togo"] = togo
    st["open"] += beats
    shut = np.clip((togo - 1.6) / 13, 0, 1) ** 0.6
    flare = np.exp(-st["open"] / 5)  # just after they flick open

    # The drums
    st["snare"] += beats
    st["ring"] += beats
    if ear.snap and st["snare"] > 1.5 and power > 0.3:
        st["snare"] = st["ring"] = 0.0
        st["side"] = -st["side"]
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.45)
    kick = st["kick"] * power

    # The moon goes straight through the middle to change sides, so every flip shuts them for a blink
    reach = (2.1 - 1.25 * power + 0.35 * ear.rumble * power + 0.5 * flare) * R * shut / f.knob["bite"]
    tilt = (0.0, 1.57, 0.7, 0.0, 2.4)[st["turn"] % 5] + 0.15 * np.sin(st["wind"] * 0.21)
    goal = reach * st["side"] * np.array([np.cos(tilt), np.sin(tilt)])
    st["moon"] += (goal - st["moon"]) * (1 - np.exp(-dt / 0.045))

    # The leaves stir, and the suns with them
    st["wind"] += beats * (0.25 + 0.5 * power)
    stir = 0.055 * np.sin(st["phase"] + st["wind"] * np.array([1.0, 0.7, 0.8]))
    p = st["off"] - stir[st["which"]].astype(np.float32)
    size = R * (0.86 - 0.16 * power + 0.10 * flare) * (1 + 0.28 * kick * st["front"])
    here = np.square(p).sum(axis=1)
    sun = np.sqrt(here) - size
    m = st["moon"]
    moon = np.sqrt(np.maximum(here - 2 * (p[:, 0] * m[0] + p[:, 1] * m[1]) + m @ m, 0)) - 1.02 * size
    out = np.clip((0.42 + 0.62 * power + 0.2 * flare - st["order"]) * 12, 0, 1) * alive
    disc, bite = inside(sun, 0.025), inside(moon, 0.02)
    # At full power the front face is one sun, and the same moon crosses it
    huge = np.clip(power * 2.2 - 0.9, 0, 1) * alive
    big = m / max(1e-3, 1.2 * R) * (1.0 + 0.16 * kick)
    cut = np.hypot(st["xy"][:, 0] - big[0], st["xy"][:, 1] - big[1]) - (1.92 - 0.24 * min(1.0, float(np.hypot(*big))))
    sickle = (1 - inside(cut, 0.03)) * st["front"] * huge
    small = np.where(st["front"], 1 - huge, 1 - 0.25 * huge)
    lit = disc * (1 - bite) * out * small

    warm = c["straw"] + (c["brass"] - c["straw"]) * power
    deep = c["brass"] + (c["ember"] - c["brass"]) * 0.75 * power
    tint = np.where(st["front"][:, None], warm, deep)
    rgb += tint * (lit * (0.62 + 0.25 * kick + 0.3 * flare) * np.where(st["front"], 1.0, 0.8))[:, None]
    rgb += c["brass"] * (sickle * (0.72 + 0.2 * kick + 0.3 * flare))[:, None]
    rgb += c["moon"] * (inside(cut, 0.03) * st["front"] * huge * shut * (0.30 + 0.25 * ear.rumble))[:, None]
    hem = skin(cut, 0.09) * st["front"] * huge * min(1.0, float(np.hypot(*big)))
    rgb += c["straw"] * (hem * 0.8)[:, None]
    # The dark disc in front of each sun, and the violet rim when it's covered
    rgb += c["moon"] * (disc * bite * out * shut * (0.08 + 0.30 * power * st["front"]))[:, None]
    cover = np.clip(1 - np.hypot(*m) / (0.5 * R), 0, 1)
    rgb += c["rim"] * (skin(sun, 0.05) * out * cover * np.where(st["front"], 0.4, 0.0))[:, None]

    # A snare throws the corona outward from the middle of the face
    if st["ring"] < 1.4:
        wide = 0.95 + 0.95 * st["ring"]
        glow = skin(st["disc"] - wide, 0.17) * (1 - st["ring"] / 1.4) * power * shut
        rgb += c["rim"] * (glow * np.where(st["face"], 0.85, 0.3))[:, None]

    # The diamond ring: the lead breaks out on the rim of the front face
    rgb *= 1 - 0.35 * h.shine * st["burst"]
    if h.note:
        turn = np.pi * (1.25 - 1.5 * np.clip(h.pitch, 0, 1))
        way = np.array([np.cos(turn), np.sin(turn)])
        st["bead"] = np.array([*(way * MID / np.abs(way).max()), MID])
        st["burst"] = 1.0
    st["burst"] *= np.exp(-beats / (2.5 if h.on else 0.6))
    if st["burst"] > 0.02:
        away = g_dist(f.cube.xyz, st["bead"])
        bead = np.clip(1.5 - away / (0.18 + 0.22 * st["burst"]), 0, 1)
        rays = np.clip(1 - away / 1.1, 0, 1) ** 2 * st["face"] * 0.45
        rgb += c["diamond"] * ((bead + rays) * st["burst"] * f.knob["diamond"] * alive)[:, None]


def g_dist(xyz, there):
    d = xyz - there.astype(np.float32)
    return np.sqrt(np.einsum("ij,ij->i", d, d))
