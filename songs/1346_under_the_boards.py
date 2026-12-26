"""The sun on the night shift. At dusk an amber ball slides down the left front post and through the floor. All night we
follow it under the boards: its light leaks up in thin upright blades that lean as it crosses below, thumped by the
kick and swapped by the snare. The drop is dawn on the far side: the ball bursts up the right post and every blade
falls flat, pointing back the way it came. The day rides over the roof and the next night begins.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dusk to Dawn", "artist": "Camo & Krooked", "bpm": 175, "seconds": 272}
SWATCHES = {"amber": "#ff8a10", "dusk": "#ff2a3c", "violet": "#5b18e0", "gold": "#ffd070", "dawn": "#ff6fa0"}
BLADES = 11  # in a half turn


def setup(cube):
    at = Place(cube)
    lying = np.abs(at.x) < np.abs(at.z)  # rails that run across the crowd's view
    flat = np.where(at.post, at.y * 2.6, np.where(lying, at.x * 1.7, at.z * 1.3)).astype(np.float32)
    return {"hero": Hero("lead", 330, 1500), "score": Score(), "at": at, "flat": flat,
            "x": at.x.astype(np.float32), "y": at.y.astype(np.float32), "z": at.z.astype(np.float32),
            "deep": (0.45 + 0.275 * (at.z + 1)).astype(np.float32), "slim": np.where(at.z > 0, 1.0, 0.7).astype(np.float32),
            "way": 0.0, "day": 0.0, "power": 0.0, "flow": 0.0, "pulse": [], "swap": 0, "wait": 9.0, "clap": 9.0,
            "sun": np.array([-1.0, 1.0]), "note": 9.0, "blade": 0.0, "burst": 9.0, "from": np.zeros(2)}


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, storm, drive = s.ear, s.storm, s.drive
    b = dt / s.span
    alive = min(1.0, 3 * f.energy)
    near = np.clip(s.togo / 8, 0, 1)
    ease = lambda beats: 1 - np.exp(-b / beats)
    if f.discontinuity:
        m["pulse"].clear()
        m.update(burst=9.0, clap=9.0, wait=9.0, note=9.0)
    m["power"] += (max(drive, storm) - m["power"]) * ease(1.0)
    power = m["power"]
    x, y, z = m["x"], m["y"], m["z"]

    # --- the sun's round: down the left post, under the floor, up the right post, over the roof
    if s.drop:
        m["way"], m["day"], m["burst"] = 2.0, 1.0, 0.0
        m["from"] = np.array([1.0, -1.0])
    elif ear.drop and m["burst"] > 16:
        m["burst"], m["from"] = 0.0, m["sun"].copy()
    way = m["way"]
    if way < 1:                                   # sinking, in 40 beats, faster once the drums are in
        m["way"] += b * (1 / 40 + power / 40)
        goal = np.array([-1.0, 1 - 2.15 * way])
    elif way < 2:                                 # under the boards, a crossing every 16 beats, back and forth
        m["way"] += b / 16 * (0.5 + 0.5 * power)
        if m["way"] >= 2 and s.togo > 8:
            m["way"] = 1.0
            m["back"] = not m.get("back", False)
        m["way"] = min(m["way"], 1.999)
        side = (way - 1) * 2 - 1
        side = -side if m.get("back") else side
        goal = np.array([1.0 if s.togo < 8 else side * 0.95, -1.13])
    elif way < 3:                                 # dawn: up the right post in six beats
        m["way"] += b / 6
        goal = np.array([1.0, -1.1 + 2.1 * (way - 2) ** 0.6])
    else:                                         # the day, over the roof in 64 beats
        m["way"] += b / 64
        goal = np.array([1 - 2 * (way - 3), 1.05])
        if way >= 4:
            m["way"], m["back"] = 0.0, False
    m["sun"] += (goal - m["sun"]) * ease(0.5 if way < 2 else 0.12)
    sx, sy = m["sun"]
    m["day"] += ((way >= 2) - m["day"]) * ease(0.2 if way >= 2 else 4)
    day = m["day"]
    high = way >= 2 and s.scene % 3 == 2          # in the day's third scene the blades hang from the sun

    # --- what's heard
    m["wait"] += b
    m["clap"] += b
    m["note"] += b
    m["burst"] += b
    if ear.kick and drive > 0.35:
        m["pulse"] = m["pulse"][-2:] + [0.0]
    if ear.snap and m["wait"] > 1.5 and drive > 0.35:
        m["wait"] = m["clap"] = 0.0
        m["swap"] += 1
    m["flow"] += b * (0.10 + 0.40 * power)

    # --- blades. By night they fan up from under the floor, by day they lie flat and stream away
    dx, dy = x - np.float32(sx), y - np.float32(sy)
    gap = np.sqrt(dx * dx + dy * dy)
    root = np.float32(sy - 0.45 if not high else sy + 0.45)
    fan = np.arctan2(y - root, dx) / np.pi * BLADES
    if way < 2 or high:
        track = fan + 0.06 * m["flow"]
        thick = (0.25 + 0.15 * power + 0.18 * ear.rumble * power) * (0.4 + 0.6 * near)
    else:
        turn = np.where(x > 0, 1.0, -1.0) if s.scene % 3 == 1 else 1.0
        track = m["flat"] + np.where(g.post, turn, 1.0) * m["flow"]
        thick = 0.29 + 0.15 * ear.rumble
    number = np.floor(track)
    lit = (track - number) < thick * m["slim"]
    # The kick runs out along the blades from the sun
    push = np.zeros(g.n, np.float32)
    for i in range(len(m["pulse"])):
        m["pulse"][i] += b
        push = np.maximum(push, np.clip(1.6 - np.abs(gap - 2.4 * m["pulse"][i]) / 0.28, 0, 1) * max(0.0, 1.2 - 0.7 * m["pulse"][i]))
    m["pulse"] = [p for p in m["pulse"] if p < 1.6]
    # Each snare hands the light to the other half of the blades
    mine = (number + m["swap"]) % 2 < 1
    level = np.where(mine, 0.55 + 0.45 * np.exp(-m["clap"] / 0.5), 0.55 - 0.27 * power)
    warm = np.clip(1.25 - gap / 1.7, 0, 1)[:, None]
    night = c["violet"] + (c["dusk"] - c["violet"]) * warm
    light = c["dawn"] + (c["gold"] - c["dawn"]) * warm
    tint = night + (light - night) * day
    shine = lit * level * m["deep"] * alive * (0.42 + 0.58 * power) * (0.35 + 0.65 * near)
    rgb += tint * (shine * (1 + 0.5 * push))[:, None]
    rgb += (c["amber"] + (c["gold"] - c["amber"]) * day) * (lit * push * power * near * 0.7)[:, None]

    # --- a burst: one hard ring opens from where the sun is
    if m["burst"] < 3:
        r = m["burst"] * 1.3
        off = np.hypot(x - m["from"][0], y - m["from"][1])
        ring = np.clip(1.5 - np.abs(off - r) / 0.22, 0, 1) * np.clip(1.5 - m["burst"] / 2, 0, 1)
        wake = np.clip((r - off) * 6, 0, 1) * np.clip(1 - m["burst"] / 3, 0, 1) * 0.5
        rgb += c["gold"] * ((ring + wake) * (0.5 + 0.5 * day))[:, None]
    rgb *= s.light

    # --- the tune: one blade, picked by its pitch, burns white-gold from root to tip on the crowd's side
    if h.note and m["note"] > 0.4:
        m["note"], m["blade"] = 0.0, float(h.pitch)
    if h.shine > 0.03:
        if way < 2 or high:
            aim = 2.5 + (BLADES - 5) * (1 - m["blade"])
            one = np.abs(np.abs(fan) - aim) < 0.42
        else:
            one = np.abs(y - (1.7 * m["blade"] - 0.85)) < 0.13
        one = one & (z > 0.6)
        glow = h.shine * s.hero_light * alive * (0.45 + 0.55 * h.level)
        rgb[one] = rgb[one] * (1 - glow) + c["gold"] * glow * 1.1

    # --- the sun itself, always on the front, swelling with the bass
    size = 0.30 + 0.10 * ear.rumble * power + 0.10 * day
    off = np.sqrt(gap * gap + np.square(np.minimum(z - 0.75, 0)))
    ball = np.clip((size - off) * 14 + 0.5, 0, 1)
    glow = max(s.hero_light, 0.5 * alive)  # the last thing left before dawn is the light in the crack
    rgb *= (1 - ball)[:, None]
    rgb += (c["amber"] + (c["gold"] - c["amber"]) * 0.6 * day) * (ball * alive * glow * (0.8 + 0.3 * ear.thump * power))[:, None]
