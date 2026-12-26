"""A grandfather clock shoved off the top landing. A tall walnut box with an ivory face at one end teeters on
the highest rail, then goes end over end down the front, landing on a teal tread with every kick, its brass
cogs rattling round the frame. Left alone it stands upright and unhurt at the front, swaying, its pendulum
swinging along the bottom rail at half the speed of the drums, and each clear note is a chime ringing out of
its face. The second flight goes the other way with the door hanging open and the pendulum flying out ahead.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers

API = 1
SONG = {"title": "Push Me Down The Stairs", "artist": "MRSA", "bpm": 171.0, "seconds": 280}
SWATCHES = {"walnut": "#a83a08", "brass": "#ffa800", "ivory": "#fff0c8", "stair": "#009c96", "glass": "#5affea"}
TREADS = 8


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    down = np.where(np.abs(y) > np.abs(x), x, -y)          # how far down the stairs, along rails and down posts
    tread = np.clip((down + 1.35) / 2.7 * TREADS, 0, TREADS - 0.001)
    return {"chime": Hero("lead", 300, 760), "score": Score(), "x": x, "y": y, "z": z,
            "front": z > 0.95, "near": z > -0.95, "tread": tread.astype(int), "on": (tread % 1 < 0.94),
            "cogs": Walkers(cube, 4), "turns": 0.0, "clock": 0.0, "hit": np.zeros(TREADS, np.float32), "bang": 0.0, "door": 0.0,
            "rings": [], "flight": 0.0, "up": 1.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["chime"]
    s = q["score"].follow(f, h)
    e, beats = s.ear, f.dt / s.span
    x, y = q["x"], q["y"]
    if f.discontinuity:
        q["rings"].clear()
        q["hit"][:] = 0
    q["clock"] += beats
    q["hit"] *= np.exp(-beats / 0.8)
    q["bang"] *= np.exp(-beats / 0.35)
    q["door"] *= np.exp(-beats / 0.5)
    loud = max(s.drive, s.storm)
    alive = min(1.0, 4 * f.energy)
    falling = loud > 0.45 and (s.drops > 0 or s.opened > 200)
    second = s.drops > 0 and s.drops % 2 == 0
    if s.drop:
        q["turns"] = q["flight"] = 0.0
    if e.snap:
        q["door"] = 1.0

    if falling:
        # Half a turn every two beats, slow at the top of each and fast as it goes over
        q["turns"] += beats / 2
        whole = np.floor(q["turns"])
        part = q["turns"] - whole
        over = part * part * (3 - 2 * part)
        angle = np.pi * (whole + over)
        step = (whole + over) % TREADS / TREADS
        way = -1.0 if (int(whole) // TREADS + second) % 2 else 1.0
        cx, cy = way * (-0.55 + 1.1 * step), 0.6 - 1.2 * step - 0.18 * np.cos(2 * np.pi * part)
        angle *= -way
        shine, long_, wide = 1.0, 1.9, 0.56 + 0.16 * e.rumble
        tread = int(q["turns"] * 2) % TREADS
    else:
        way = 1.0
        if s.drops == 0 or s.togo < 32:
            # Teetering on the top rail, further each time
            far = 0.12 + 0.30 * min(1.0, s.opened / 64)
            angle = np.pi / 2 + far * np.sin(np.pi * q["clock"] / 2)
            cx, cy = 0.25 * np.sin(np.pi * q["clock"] / 2), 1.05
            shine, long_, wide = 0.55, 1.15, 0.42
        else:
            angle = 0.07 * np.sin(np.pi * q["clock"] / 2)
            cx, cy = -0.95, 0.0
            shine, long_, wide = 0.7, 1.45, 0.42
        tread = int(q["clock"]) % TREADS
    if e.kick:
        q["bang"] = 1.0
        q["hit"][tread] = 1.0
        if loud > 0.5:
            q["hit"][(tread + 4) % TREADS] = 1.0

    # --- the stairs: hard teal treads, two at a time while the drums play
    glow = q["hit"][q["tread"]] * (0.35 + 0.5 * loud)
    if way < 0:
        glow = q["hit"][TREADS - 1 - q["tread"]] * (0.35 + 0.5 * loud)
    rgb += (glow * q["on"] * q["near"])[:, None] * c["stair"]

    # --- the clock
    angle, cx, cy, wide = float(angle), float(cx), float(cy), float(wide)
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    dx, dy = x - cx, y - cy
    u, v = dx * ca + dy * sa, -dx * sa + dy * ca           # across it, and up it towards the face
    au = np.abs(u)
    body = (au < wide) & (np.abs(v) < long_)
    if not falling:
        body &= q["front"] | (q["z"] > 0)
    rim = body & (au > wide - 0.09)
    face = body & (v > long_ - 0.85) & ~rim
    feet = body & (v < -long_ + 0.45)
    rgb[body] = c["walnut"] * (0.62 + 0.38 * q["bang"]) * shine * (0.3 + 0.7 * alive)
    rgb[rim] = c["brass"] * (0.6 + 0.4 * q["bang"]) * shine
    rgb[feet] = c["brass"] * 0.8 * shine
    rgb[face] = c["ivory"] * min(1.0, (0.60 + 0.4 * h.level) * (0.5 + 0.5 * shine))
    if not falling:
        # The hand ticks round: a dark wedge
        fy = v - (long_ - 0.42)
        tick = np.floor(q["clock"] / 2) * np.pi / 3
        hand = np.abs(u * np.cos(tick) + fy * np.sin(tick)) < 0.06
        rgb[face & hand] = 0

    # --- the door: slams with the snare, hangs open the second time
    if falling:
        swing = (1.1 + 0.4 * np.sin(np.pi * q["turns"])) if second else 1.2 * q["door"]
        co, so = float(np.cos(angle + swing)), float(np.sin(angle + swing))
        du, dv = dx * co + dy * so, -dx * so + dy * co
        door = (np.abs(du) < 0.17) & (np.abs(dv) < 1.8) & ~body
        rgb[door] = c["glass"] * (0.25 + 0.75 * q["door"])

    # --- the pendulum
    if falling and second:
        a = angle + way * -0.9
        px, py = 1.25 * np.sign(np.cos(a)) * min(1.0, 1.4 * abs(np.cos(a))), 1.25 * np.sign(np.sin(a)) * min(1.0, 1.4 * abs(np.sin(a)))
        bob = np.hypot(x - px, y - py) < 0.36
        rgb[bob] = c["brass"]
    elif not falling:
        px = 0.25 + 0.95 * np.sin(np.pi * q["clock"] / 2)
        bob = q["near"] & (np.hypot(x - px, y + 1.17) < 0.30)
        rgb[bob] = c["brass"] * (0.5 + 0.5 * alive)
        beat = int(q["clock"] / 2) % 2
        gone = q["clock"] / 2 % 1
        tock = q["front"] & (np.abs(y - (0.45 if beat else -0.35)) < 0.2) & (x > 0.95)
        rgb += (tock * np.exp(-gone * 3) * 0.7 * alive)[:, None] * c["glass"]

    # --- cogs rattling about
    q["cogs"].move(beats * (0.10 + 0.55 * loud) * (0.4 + 1.6 * e.air))
    dots = q["cogs"].light(0.15).max(axis=1)
    m = dots > 0.35
    rgb[m] = c["brass"] * (0.35 + 0.65 * max(e.air, 0.5 * loud)) * alive
    rgb *= s.light

    # --- the chimes: rings out of its face
    if h.note and not falling and (not q["rings"] or q["rings"][-1][2] > 1.9):
        q["rings"].append([cx - sa * (long_ - 0.42), cy + ca * (long_ - 0.42), 0.0])
        del q["rings"][:-2]
    if falling:
        q["rings"].clear()
    for r in q["rings"]:
        r[2] += beats
        out = np.abs(np.hypot(x - r[0], y - r[1]) - 0.5 - 1.0 * r[2])
        ring = (out < 0.13) & q["front"]
        rgb += (ring * max(0.0, 1 - r[2] / 3) * s.hero_light)[:, None] * c["ivory"]
    q["rings"][:] = [r for r in q["rings"] if r[2] < 3]
