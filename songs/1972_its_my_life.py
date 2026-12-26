"""A free runner over a city that is all gaps. Slate rooftops stand up from the floor at different heights and
slide by; one hot-white streak crosses the front, a ledge a beat. While he's in the air you see where he is on all
four sides of the frame at once, and the four marks close into one hard touch, with an orange scuff, when he lands.
The roofs drift apart through the verse. In the chorus they fall away and he leaps from corner to opposite corner,
dragging the sunset behind him, and the landing rings out through the steel. The later choruses send a second
runner the other way, and then the leap goes right through to the back of the cube as well.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "It's My Life", "artist": "Bon Jovi", "bpm": 119.99, "seconds": 224}
SWATCHES = {"slate": "#3d5f86", "steel": "#8fb6dc", "white": "#fff6e8", "scuff": "#ff5a08", "dusk": "#ff2f10"}

# Where he lands, a beat apart: (x, y) on the front face
LEDGES = [(-0.5, -0.93), (0.35, -0.93), (0.93, -0.05), (-0.93, 0.35), (0.1, 0.93), (0.93, 0.5), (0.0, -0.93), (-0.93, -0.4)]
# The chorus: leap, drop down the wall, crouch. Then back from the other side.
LEAPS = [((-0.93, -0.93), (0.93, 0.93)), ((0.93, -0.93), (-0.93, 0.93))]
HEIGHTS = np.array([-0.2, 0.45, -0.55, 0.15, 0.7, -0.35, 0.3, -0.7])


def setup(cube):
    g = Place(cube)
    return {
        "talk": Hero("stab", 350, 1100), "score": Score(), "at": g,
        "face": [np.flatnonzero(g.z > 0.72), np.flatnonzero(g.z < -0.72)],
        "n": 0, "u": 1.0, "leap": 0, "was": (-0.93, -0.93), "roof": np.array([-0.3, 0.2, 0.4, -0.2]),
        "slide": 0.0, "apart": 0.0, "hits": [], "wall": np.zeros(2), "side": 0, "mode": 0.0, "crouch": 0.0,
    }


def hop(a, b, u, lift):
    """In the air between two ledges: quick off the first, hanging at the top."""
    v = u * u * (3 - 2 * u)
    return a[0] + (b[0] - a[0]) * v, a[1] + (b[1] - a[1]) * v + lift * np.sin(np.pi * u)


def runner(x, y, px, py, way, size, tail):
    """His marks on the four sides of a face, brightest on the side he's closest to."""
    rail = np.abs(y) > 0.72
    post = np.abs(x) > 0.72
    behind = (px - x) * way
    streak = np.clip((size - np.abs(x - px)) / 0.04, 0, 1)
    streak = np.maximum(streak, (behind > 0) * np.clip(1 - behind / tail, 0, 1) ** 2 * 0.7)
    close = 0.22 + 0.78 * np.clip(1.15 - np.abs(y - py), 0, 1)
    level = rail * streak * close
    close = 0.22 + 0.78 * np.clip(1.15 - np.abs(x - px), 0, 1)
    return np.maximum(level, post * np.clip((size - np.abs(y - py)) / 0.04, 0, 1) * close)


def render(f, rgb):
    m, c = f.state, f.colour
    g, talk = m["at"], m["talk"]
    s = m["score"].follow(f, talk)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["hits"].clear()
        m.update(n=0, u=1.0, apart=0.0, mode=0.0, was=(-0.93, -0.93))
    alive = min(1.0, 3.5 * f.energy)
    big = s.storm > 0.6
    if s.drop:
        m["leap"], m["n"], m["u"], m["apart"], m["mode"] = 0, 0, 0.0, 0.0, 1.0
        m["hits"] = [[0.0, -0.93, -0.93, 1.0, 1.6]]
    m["mode"] += (float(big) - m["mode"]) * (1 - np.exp(-beats / 0.6))
    mode = m["mode"]
    near = np.clip(1 - s.togo / 5, 0, 1) if s.togo < 5 else 0.0
    m["crouch"] += (near - m["crouch"]) * (1 - np.exp(-beats / 0.3))
    if s.drop:
        m["crouch"] = 0.0
    crouch = m["crouch"]

    # --- his feet, on the beat ---------------------------------------------------
    m["u"] = min(1.0, m["u"] + beats)
    if ear.beat and not s.drop:
        m["n"] += 1
        m["u"] = 0.0
    n, u = m["n"], m["u"]
    if big:
        a, b = LEAPS[(n // 4) % 2]
        step, floor = n % 4, (b[0], -0.93)
        if step < 2:
            px, py = hop(a, b, (step + u) / 2, 0.12)
        elif step == 2:
            px, py = hop(b, floor, u, 0.0)
        else:
            px, py = floor
        way = np.sign(b[0] - a[0])
        landed = ear.beat and step in (2, 3)
        size, tail = 0.17, 1.5
        here = b if step == 2 else floor
    else:
        a, b = LEDGES[(n - 1) % 8], LEDGES[n % 8]
        px, py = hop(a, b, u, 0.30)
        way = np.sign(b[0] - a[0]) or 1.0
        landed = ear.beat and not s.drop
        size, tail, here = 0.13, 0.6, a
        if crouch > 0.3:
            px, py, landed = -0.93, -0.93, False
    if landed:
        m["hits"] = m["hits"][-3:] + [[0.0, here[0], here[1], 1.0 if big else 0.55, 1.5 if big else 0.7]]
        if not big and abs(here[0]) > 0.9:   # a roof is there to be landed on
            m["roof"][int(here[0] > 0)] = here[1]
    if ear.snap:
        m["wall"][int(px > 0)] = 1.0         # the wall-kick
    m["wall"] *= np.exp(-beats / 0.35)

    # --- the city ------------------------------------------------------------------
    m["slide"] += beats * (0.10 + 0.16 * s.drive + 0.20 * mode)
    m["apart"] = min(1.0, m["apart"] + beats / 72)
    if ear.beat and n % 4 == 0:
        m["roof"][2:] = HEIGHTS[(n // 4 + np.array([0, 3])) % 8]
        if big:
            m["roof"][:2] = HEIGHTS[(n // 4 + np.array([5, 2])) % 8]
    if "tall" not in m:
        m["tall"] = m["roof"].copy()
    punch = 0.28 * ear.thump * s.drive
    m["tall"] += (m["roof"] - m["tall"]) * (1 - np.exp(-beats / 0.12))
    top = m["tall"] * (1 - 0.6 * mode) - 0.35 * mode + punch - 1.1 * crouch
    height = np.where(g.z > 0, np.where(g.x > 0, top[1], top[0]), np.where(g.x > 0, top[3], top[2]))
    wall = np.abs(g.x) > 0.72
    tower = wall & (np.abs(g.z) > 0.72)
    cell = (0.75 * g.x + 0.35 * g.z + m["slide"]) % 1.0
    street = (g.y < -0.72) & ~tower & (cell < 0.74 - 0.36 * m["apart"] - 0.25 * mode)
    under = tower & (g.y < height)
    depth = np.where(g.z > 0.72, 1.0, 0.5)
    low = (0.34 + 0.22 * ear.rumble * s.drive) * alive * (1 - 0.6 * crouch)
    rgb += c["slate"] * ((under * 1.0 + street * 0.85) * depth * low)[:, None]
    # the lip of each roof lights with the talking guitar
    lip = tower & (np.abs(g.y - height + 0.05) < 0.07)
    rgb += c["steel"] * (lip * depth * (0.35 + 0.75 * talk.level) * alive * (1 - 0.7 * crouch))[:, None]

    # --- the front, where he runs -----------------------------------------------------
    faces = [(0, px, py, way)]
    if big and s.drops >= 2:
        faces.append((0, -px, py, -way))
    if big and s.drops >= 3:
        faces.append((1, px, -py, way))
    glow = np.zeros(f.cube.n, np.float32)
    for which, qx, qy, w in faces:
        idx = m["face"][which]
        x, y = g.x[idx], g.y[idx]
        if mode > 0.05:    # the sunset he drags behind him
            behind = (qx - x) * w
            wake = (behind > 0) * np.clip(1 - behind / 2.3, 0, 1)
            wake = np.where(np.abs(y - qy) < 1.4, wake, wake * 0.45)
            fade = 1.0 if n % 4 < 2 else np.exp(-(n % 4 - 2 + u) / 1.5)
            strength = mode * fade * (0.70 + 0.35 * ear.thump) * alive * s.light
            rgb[idx] += (c["dusk"] + (c["scuff"] - c["dusk"]) * wake[:, None]) * (wake * strength)[:, None]
        glow[idx] = np.maximum(glow[idx], runner(x, y, qx, qy, w, size * f.size, tail))

    # the wall he kicks off
    kick = m["wall"] * alive * s.drive
    front = m["face"][0]
    x = g.x[front]
    side = np.where(x > 0.72, kick[1], np.where(x < -0.72, kick[0], 0.0))
    rgb[front] += c["scuff"] * (side * (0.55 + 0.25 * mode))[:, None]

    # --- landings ------------------------------------------------------------------------
    for hit in m["hits"]:
        hit[0] += beats
        age, hx, hy, power, far = hit
        if age > 3:
            continue
        gap = np.sqrt((g.x - hx) ** 2 + (g.y - hy) ** 2 + (g.z - 0.93) ** 2)
        scuff = np.clip((0.42 - gap) / 0.06, 0, 1) * np.exp(-age / 0.45)
        ring = np.clip(1 - np.abs(gap - far * age) / (0.10 + 0.16 * power), 0, 1) * np.exp(-age / 1.1) * power
        rgb += c["scuff"] * ((scuff + 0.9 * ring) * alive)[:, None]

    rgb *= s.light
    bright = glow * alive * s.hero_light * (0.95 + 0.25 * talk.level)
    rgb *= (1 - 0.85 * np.minimum(glow, 1))[:, None]
    rgb += c["white"] * bright[:, None]
