"""Pogo: the shake that nearly tore moon rockets apart, up and down like a child on a spring.

A tall white stack with black bands stands on the front posts over a steady flame. It is a real spring: each kick
stamps it down, its bands crowd together, and it springs back to hit the roof. Before the drop it squashes and
stretches a little, blue fuel slops from post to post between the bands with the bass, and amber warning lamps
stutter along the front of the roof with the voice. The last bars wind the spring right down to the floor. The drop
lets it go: the whole stack concertinas from floor to roof on every kick and bolts fly off the front and away down the
sides. It then see-saws, claps from both ends and corkscrews. In the breakdown the middle engine is cut and the
stack stretches out long, smooth and silent into indigo.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pogo (Shinichi Osawa Remix)", "artist": "Digitalism", "bpm": 130.14, "seconds": 280}
SWATCHES = {"paint": "#f4f6ff", "flame": "#ff4a00", "core": "#ffc040", "amber": "#ff9a00", "fuel": "#0a50ff",
            "space": "#3a10d0", "bolt": "#ff2010"}
BANDS = 9
LAMPS = 7


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    post = (axis == 1) | (at.corner & (np.abs(at.y) < 0.93))
    front = at.z > 0.6
    rail = ~post
    x = np.clip(at.x, -1, 1)
    lamp = (x * 0.5 + 0.5) * LAMPS
    # Bolts leave the middle of the front, go out to the corners, then away down the sides
    away = np.where(axis == 2, 1 + (1 - np.clip(at.z, -1, 1)), np.where(front, np.abs(x), 9.0))
    return {"hero": Hero("voice", 300, 900), "low": Hero("bass"), "score": Score(), "at": at,
            "up": at.up.astype(np.float32), "post": post.astype(np.float32), "left": at.x < 0,
            "depth": np.where(front, 1.0, 0.55).astype(np.float32),
            "floor": rail & front & (at.y < -0.6) & (axis == 0), "roof": rail & front & (at.y > 0.6) & (axis == 0),
            "side": rail & (axis == 2), "x": np.abs(x).astype(np.float32), "rail": rail,
            "lamp": np.minimum(lamp.astype(int), LAMPS - 1), "lens": np.abs(lamp % 1 - 0.5) < 0.30,
            "away": np.where(rail, away, 9.0).astype(np.float32), "turn": at.around.astype(np.float32),
            "len": np.array([0.9, 0.9]), "vel": np.zeros(2), "tilt": 0.0, "slop": 0.0, "count": 0, "on": 0, "glow": np.zeros(LAMPS),
            "bolts": [], "drift": 0.0, "stamp": 0.0, "bang": 0.0, "long": 0.0, "way": 1.0}


def render(f, rgb):
    q, c = f.state, f.colour
    s = q["score"].follow(f, q["hero"])
    h, ear, beats = q["hero"], s.ear, f.dt / s.span
    low = q["low"].hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        q["bolts"].clear()
        q["len"][:], q["vel"][:] = 0.9, 0.0
    alive = min(1.0, 4 * f.energy)
    storm = 1.0 if s.since < 16 else s.storm
    calm = float(np.clip((s.calm - 2) / 6, 0, 1))
    wound = float(np.clip((9 - s.togo) / 8, 0, 1)) if s.since > 8 else 0.0  # winding the spring before a drop
    scene = int(s.scene + s.drops) % 4 if storm > 0.5 else 0

    # --- the stack is a spring with one bounce to a beat, one for each side
    kick = ear.beat if s.drive > 0.4 else ear.kick and s.drive > 0.2
    if kick or s.drop:
        q["count"] += 1
        q["stamp"] = 1.0
        hard = (0.24 + 0.36 * storm) * (1 - 0.7 * wound) * 6.283
        share = np.ones(2)
        if scene == 2:  # see-saw: one side is stamped down as the other is thrown up
            share = np.array([1.0, -0.8]) * (1 if q["count"] % 2 else -1)
        q["vel"] = q["vel"] * 0.35 - hard * share
        if storm > 0.4 or q["count"] % 4 == 0:
            q["bolts"] = q["bolts"][-3:] + [0.0]
    if s.drop:
        q["len"][:], q["vel"][:] = 0.3, 7.0
    q["stamp"] *= np.exp(-beats / 0.30)
    rest = (0.80 + 0.10 * storm) * (1 - calm) + 1.7 * calm
    rest = rest * (1 - wound) + 0.22 * wound
    for _ in range(3):
        d = min(beats, 0.3) / 3
        soft = 1 - 0.75 * calm
        q["vel"] += d * (39.5 * soft * (rest - q["len"]) - (2.0 + 3 * calm + 7 * wound) * q["vel"])
        q["len"] = np.clip(q["len"] + d * q["vel"], 0.16, 2.0)
    q["drift"] = (q["drift"] + beats * (0.02 + 0.28 * calm)) % 2.0 if calm > 0.05 else q["drift"] * np.exp(-beats)

    side = np.where(q["left"], q["len"][0], q["len"][1]).astype(np.float32)
    up = q["up"]
    if scene == 3:  # two half stacks, from the floor and from the roof, that clap in the middle
        where = np.minimum(up, 1 - up) * 2
    else:
        where = up
    m = where / side  # how far up the stack this light is, squashed or stretched with it
    count = BANDS - 2 * (scene == 3) - 2 * storm
    m2 = m ** (1.0 + 0.35 * np.clip(1 - side, 0, 1))
    twist = 2 * q["turn"] * (1 if scene == 1 and s.drops >= 2 else 0)
    phase = m2 * count - q["drift"] + twist
    band = (phase % 2.0 < 1.0) if calm < 0.5 else (phase % 2.0 < 0.8)
    inside = m < 1.0
    stack = band * inside * q["post"] * q["depth"]
    held = 1 - 0.55 * wound
    level = (0.72 + 0.28 * max(storm, q["stamp"])) * alive * held
    hue = c["paint"] * (1 - 0.85 * calm) + c["space"] * (1.0 * calm)
    rgb += hue * (stack * level)[:, None]
    # the top of the stack is a hard red cap that shows how far it was thrown
    cap = (np.abs(where - side + 0.035) < 0.035) * q["post"] * q["depth"] * (1 - calm)
    rgb *= (1 - cap)[:, None]
    rgb += c["bolt"] * (cap * alive * held)[:, None]

    # --- fuel slops from post to post between the bands
    if low.note:
        q["way"] = -q["way"]
    q["tilt"] += (q["way"] * low.level - q["tilt"]) * (1 - np.exp(-beats / 0.30))
    wet = (1 - storm) * (1 - calm) + 0.0
    if wet > 0.02:
        surface = np.clip(0.42 + 0.34 * q["tilt"] * np.where(q["left"], 1, -1), 0.05, 0.95) * side
        rgb += c["fuel"] * ((up < surface) * ~band * q["post"] * q["depth"] * 0.75 * wet * alive * held)[:, None]

    # --- the flame on the front floor edge coughs with the bass, and spreads when the stack is stamped flat
    line = q["floor"]
    x = q["x"][line]
    burn = max(s.drive, 0.25 * (1 - calm))
    wide = (0.25 + 0.30 * ear.rumble + 0.55 * q["stamp"] * (0.4 + 0.6 * storm)) * burn * (1 - 0.6 * wound)
    rgb[line] += c["flame"] * ((x < wide) * alive)[:, None]
    rgb[line] = np.where((x < 0.45 * wide)[:, None], c["core"] * alive, rgb[line])

    # --- the roof is what the stack hits
    top = float(q["len"].max())
    q["bang"] = max(q["bang"] * np.exp(-beats / 0.22), float(np.clip((top - 0.98) * 6, 0, 1)) * (1 - calm))
    line = q["roof"]
    rgb[line] += c["paint"] * ((q["x"][line] > 1 - 1.1 * q["bang"]) * q["bang"] * alive * (0.3 + 0.7 * storm))[:, None]

    # --- bolts
    q["bolts"] = [b + 2.4 * beats for b in q["bolts"] if b < 3.6]
    if q["bolts"]:
        near = np.zeros(f.cube.n, bool)
        for b in q["bolts"]:
            for gap in (0.0, 0.42, 0.84):
                near |= np.abs(q["away"] - b + gap) < 0.11
        rgb += c["amber"] * (near * alive * (0.45 + 0.55 * storm) * (1 - calm))[:, None]

    # --- a cold engine: the sides trail off into indigo
    if calm > 0.02:
        long = (q["away"] * 0.5 - q["drift"]) % 1.0 < 0.35
        rgb += c["space"] * (long * (q["away"] < 5) * calm * 0.55 * alive)[:, None]
    rgb *= s.light

    # --- amber warning lamps stutter along the roof with the voice, or climb with the wind-up
    q["glow"] *= np.exp(-beats / 0.8)
    if h.note:
        q["on"] = (q["on"] + 1) % LAMPS
        q["glow"][q["on"]] = 1.0
    q["glow"][q["on"]] = max(q["glow"][q["on"]], h.shine)
    lamps = np.maximum(q["glow"], np.arange(LAMPS) < wound * LAMPS + 0.01 if wound > 0 else 0)
    line = q["roof"]
    lit = lamps[q["lamp"][line]] * q["lens"][line] * alive * s.hero_light * (1 - 0.3 * storm)
    rgb[line] = rgb[line] * (1 - np.minimum(1, 1.5 * lit))[:, None] + c["amber"] * lit[:, None]
