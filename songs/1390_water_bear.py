"""A water bear riding a space rock. A tumbling brown boulder fills the cube, lit only where the frame cuts it, and
a plump pale body on stubby legs plods round the crowd's face, claws catching on each hat; every bump makes it tuck
in. At the drop the rock is smashed: for eight beats red splinters pour out of the front without a break, and the
bear is a solid amber barrel with white hoops, longer than an edge, rolling round through the lot unhurt. Eight bars on, its legs pop out and it
gallops over a fresh rock. The second drop has two barrels that chase each other through the wreck."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Asteroids (Noisia Remix)", "artist": "Noisia & Prolix", "bpm": 172, "seconds": 252}
SWATCHES = {"rock": "#7a3a12", "rust": "#ff4a08", "jelly": "#c0f0e0", "claw": "#ffffff", "amber": "#ffa800", "ember": "#d81400"}


def setup(cube):
    at = Place(cube)
    # Clockwise round the crowd's face from its top left corner, 4 edges to a lap
    far = np.maximum(np.maximum(np.abs(at.x), np.abs(at.y)), 1e-3)
    u, v = at.x / far, at.y / far
    lap = np.where(v >= np.abs(u), (u + 1) / 2,
                   np.where(u >= np.abs(v), 1 + (1 - v) / 2, np.where(-v >= np.abs(u), 2 + (1 - u) / 2, 3 + (v + 1) / 2)))
    piece = (at.run * 5 + np.floor(at.x * 4) * 3 + np.floor(at.y * 4) * 7 + np.floor(at.z * 4) * 11).astype(int) % 128
    burst = np.linalg.norm(cube.xyz - np.array([0.0, 0.0, 1.0]), axis=1)
    near = np.flatnonzero(at.z > 0.2)  # the bear and the barrels never leave the crowd's side
    return {"xyz": cube.xyz.astype(np.float32), "hot": np.zeros(cube.n, np.float32), "hole": np.sin(5 * at.x + 2 * at.z) * np.sin(4 * at.y - 3 * at.z + 1) > -0.35,
            "near": near, "near_front": np.clip((at.z[near] - 0.2) / 0.45, 0, 1), "near_lap": lap[near].astype(np.float32), "near_xyz": cube.xyz[near].astype(np.float32), "hero": Hero("bass", 45, 260), "score": Score(), "at": at, "deep": 0.22 + 0.78 * np.clip((at.z + 0.6) / 1.4, 0, 1),
            "burst": burst.astype(np.float32), "pace": (0.7 + 0.6 * cube.rng.random(128))[piece],
            "chip": cube.rng.random(128)[piece],
            "pos": 0.4, "tuck": 0.0, "hit": 0.0, "crack": 0.0, "step": 0, "air": 0.0, "hat": 9.0,
            "yaw": 0.5, "roll": 0.3, "spin": 0.0, "waves": [], "kick": 0.0, "which": 1}


def chorus(f, s):
    """Which drop this is, from the deck if it knows, so a jump into the middle of the song is right too."""
    song = f.track
    if song is None or not song.phrases or song.elapsed is None:
        return s.drops
    n, was = 0, ""
    for part in song.phrases:
        if part.time > song.elapsed + 0.3:
            break
        n += part.kind == "chorus" and was != "chorus"
        was = part.kind
    return max(1, n)


def block(p, x, y, z):
    """Metres to the side of a hard-edged box, negative inside."""
    return np.maximum(np.maximum(np.abs(p[:, 0]) - x, np.abs(p[:, 1]) - y), np.abs(p[:, 2]) - z)


def spot(p):
    """Where a point p edges round the crowd's face is, in metres."""
    p, r = p % 4, 1.2
    k, w = int(p), (p % 1) * 2 - 1
    x, y = ((w, 1), (1, -w), (-w, -1), (-1, w))[k]
    return (r * x, r * y, 1.15)


def render(f, rgb):
    m, c, g = f.state, f.colour, f.state["at"]
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["waves"].clear()
    alive = min(1.0, 3 * f.energy)
    m["hit"] = 1.0 if ear.kick else m["hit"] * np.exp(-beats / 0.6)
    snap = ear.snap and m["crack"] < 0.3
    m["crack"] = 1.0 if snap else m["crack"] * np.exp(-beats / 0.6)
    m["hat"] += beats
    if m["hat"] > 0.4 and (ear.air > 1.2 * m["air"] + 0.04 or ear.beat):
        m["step"], m["hat"] = m["step"] + 1, 0.0
    m["air"] += (ear.air - m["air"]) * (1 - np.exp(-beats / 0.4))
    m["tuck"] += ((1.0 if m["hit"] > 0.5 else 0.0) * s.drive - m["tuck"]) * (1 - np.exp(-beats / 0.12))
    hush = 0.22 + 0.5 * float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0
    drive = s.drive
    fresh = np.exp(-s.since / 24)
    smashed = s.drops > 0 and (drive > 0.5 or s.since < 16)
    barrel = smashed and s.scene % 2 == 0
    if s.drop:
        m["which"] = chorus(f, s)
    first = barrel and m["which"] == 1
    m["spin"] += beats * (0.22 + 0.25 * m["hit"])

    hot = m["hot"]  # everything rust coloured, painted in one go
    hot[:] = 0
    # --- the rock: the frame lights where it runs through it -------------------------------
    if not barrel:
        gait = 1.0 + 1.2 * smashed
        m["yaw"] += beats * (0.05 + 0.10 * drive + 0.25 * m["hit"] * drive) * gait
        m["roll"] += beats * (0.035 + 0.07 * drive + 0.18 * m["crack"] * drive) * gait
        p = turned(m["xyz"], m["yaw"], 0.4 * np.sin(m["roll"]), m["roll"])
        d = block(p, 1.16, 1.42, 1.24)
        body = np.clip(0.5 - d * 12, 0, 1) * m["hole"]
        rim = np.clip(1.5 - np.abs(d) / (0.10 + 0.08 * m["hit"] * drive), 0, 1)
        rgb += c["rock"] * (body * m["deep"] * (0.13 + 0.62 * m["hit"] * h.level * drive) * alive * hush)[:, None]
        hot += rim * ((0.42 + 0.50 * m["hit"] * drive) * alive * hush)

    # --- splinters, thrown out of the crowd's face ------------------------------------------
    if drive > 0.4 and hush == 1.0 and (snap or smashed and ear.kick):
        m["waves"] = m["waves"][-(2 if s.since < 16 else 1):] + [[0.0, 1.0 if snap else 0.0]]
    if s.drop:
        m["waves"] = [[0.0, 0.0], [0.0, 1.0]]
    power = (1.0 if barrel else 0.55 if smashed else 0.40) * (0.85 + 0.4 * fresh)
    for wave in m["waves"]:
        wave[0] += beats
        mine = m["chip"] < 0.42 if wave[1] else m["chip"] > 0.58  # snare's pieces, or the kick's
        gone = m["burst"] - (1.15 + 0.85 * wave[0]) * m["pace"]
        shard = np.clip(1.6 - np.abs(gone + 0.12) / 0.20, 0, 1) * mine
        if not (first and s.since < 8):
            hot += shard * float(np.exp(-wave[0] / 1.3) * power * 1.25)
    if first and s.since < 8:  # the rock keeps coming apart, at full strength
        out = (m["burst"] / m["pace"] - 1.1 * s.since) % 1.3
        hot += (out < 0.62) * (m["chip"] < 0.75) * (0.85 + 0.35 * m["hit"])
    m["waves"] = [w for w in m["waves"] if w[0] < 3.5]
    rgb += (c["ember"] if first else c["rust"]) * (hot * m["deep"])[:, None]

    # --- the bear ------------------------------------------------------------------------
    speed = 0.42 if barrel else 0.09 + 0.16 * drive * (1 + smashed)
    m["pos"] = (m["pos"] + beats * speed * (1 + 0.6 * m["hit"] * barrel)) % 4
    if first:  # one long barrel lying along the frame, hoops running round it as it rolls
        near, part = m["near"], rgb[m["near"]]
        d = (m["near_lap"] - m["pos"] + 2) % 4 - 2
        solid = np.clip((0.75 - np.abs(d)) * 25, 0, 1) * m["near_front"]
        clear = np.clip((0.87 - np.abs(d)) * 25, 0, 1)  # black round it, so it stands out
        hoop = (np.abs((d + 0.5 * m["spin"]) % 0.5 - 0.25) < 0.055) | (np.abs(d) > 0.69)
        part *= (1 - clear)[:, None]
        part += c["amber"] * (solid * ~hoop * alive)[:, None]
        part += c["claw"] * (solid * hoop * alive * (0.8 + 0.2 * m["crack"]))[:, None]
        rgb[near] = part
    elif barrel:
        near, part = m["near"], rgb[m["near"]]
        for k in range(2 if s.drops >= 2 else 1):
            pos = m["pos"] + 2 * k
            q = turned(m["near_xyz"], roll=np.pi * (m["spin"] if k == 0 else -m["spin"]), at=spot(pos))
            solid = np.clip(0.5 - block(q, 0.60, 1.00, 0.7) * 25, 0, 1)
            staves = 0.12 + 0.88 * (q[:, 1] * 2.9 % 1.0 < 0.66)
            hoop = np.abs(np.abs(q[:, 1]) - 0.82) < 0.12
            behind = (pos - m["near_lap"]) % 4
            dust = np.clip(1 - behind / 1.3, 0, 1) * (m["chip"][near] > 0.5)
            part += c["rust"] * (dust * (0.22 + 0.45 * h.level) * alive)[:, None]
            part *= (1 - solid)[:, None]
            part += c["amber"] * (solid * staves * (1.0 + 0.3 * m["hit"]))[:, None]
            part += c["claw"] * (solid * hoop * (0.55 + 0.45 * m["crack"]))[:, None]
        rgb[near] = part
    else:
        length = (1.45 + 0.25 * smashed) * (1 - 0.35 * m["tuck"])
        near_, side = m["near"], m["near_front"]
        part = rgb[near_]
        d = (m["near_lap"] - m["pos"] + 2) % 4 - 2
        near = np.clip((length / 2 - np.abs(d)) * 25, 0, 1) * side
        fold = 0.68 + 0.32 * np.cos(2 * np.pi * d / (length / 4))
        part *= (1 - 0.95 * near)[:, None]
        part += c["jelly"] * (near * fold * (0.80 + 0.20 * m["tuck"] + 0.10 * h.level) * max(alive, 0.2) * hush)[:, None]
        for k in range(4):  # four pairs of legs, every other one stepping ahead
            foot = (k - 1.5) * length / 4 + 0.075 * (1 if (k + m["step"]) % 2 else -1) * (1 - m["tuck"])
            claw = np.clip(1.6 - np.abs(d - foot) / 0.035, 0, 1) * side
            part += c["claw"] * (claw * (1 - m["tuck"]) * (0.55 + 0.5 * np.exp(-3 * m["hat"])) * max(alive, 0.2) * hush)[:, None]
        rgb[near_] = part
    rgb *= s.light
