"""The focus puller and two people who both want to be seen. A copper figure stands near and a mint one far: when one is
a razor-sharp bar on the front of the cube, the other is a fat soft smear, and each snare turns the lens so they swap. The growl of
the bass shakes the focus, the kick shoves them from side to side, and every eight bars the camera is turned. At the drop both go
to huge overlapping blots, snap razor-hard together for one white beat, and the bass knocks them apart again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Blurred", "artist": "Misanthrop", "bpm": 174.0, "seconds": 237}
SWATCHES = {"copper": "#ff5a14", "mint": "#1cffa8", "hot": "#fff4e0", "glass": "#123a66"}
SPOTS = (-0.99, 0.35, 0.99, -0.35)


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": g, "front": g.z > 0.7,
            "size": np.where(g.z > 0.7, 1.0, np.where(g.z < -0.7, 0.10, 0.34)).astype(np.float32),
            "x": g.x.astype(np.float32), "y": g.y.astype(np.float32), "z": g.z.astype(np.float32),
            "ring": np.sqrt(g.x**2 + g.y**2).astype(np.float32),
            "near": 0.0, "far": 0.0, "near_to": -0.99, "far_to": 0.99, "step": 0, "focus": 0.0, "focus_to": 0.0,
            "tilt": 0.0, "tilt_to": 0.0, "thud": 0.0, "clap": 0.0, "clock": 0.0, "together": 9.0, "iris": 9.0, "shock": 0.0}


def figure(p, at, blur, front):
    """A person seen through the lens. In focus a hard thin bar, out of focus wide, soft and lower."""
    wide = 0.075 + 0.47 * blur**1.3
    soft = 0.02 + 0.26 * blur
    body = np.clip((wide - np.abs(p - at)) / soft + 0.5, 0, 1)
    # Out of focus, the lights behind turn into hard overlapping discs
    if blur > 0.25:
        body = body * (0.72 + 0.28 * (np.abs(np.abs(p - at) - 0.72 * wide) < 0.10 * wide))
    return body * (1.25 - 0.42 * min(blur, 1.0))


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        m["together"] = 9.0
    alive = min(1.0, 3 * f.energy)
    busy, storm = s.drive * alive, s.storm
    m["clock"] += b
    x, y, z, size, front = m["x"], m["y"], m["z"], m["size"], m["front"]

    m["thud"] = 1.0 if ear.kick else m["thud"] * np.exp(-b / 0.7)
    m["clap"] = 1.0 if ear.snap else m["clap"] * np.exp(-b / 0.8)
    m["shock"] *= np.exp(-b / 0.9)
    if ear.kick and s.drive > 0.35:       # the kick shoves both of them on
        m["step"] += 1
        m["near_to"] = SPOTS[m["step"] % 4]
        m["far_to"] = -SPOTS[(m["step"] + (m["step"] // 8) % 2) % 4]
        m["shock"] = 1.0
    if ear.snap and s.drive > 0.35:       # the snare turns the lens
        m["focus_to"] = 1.0 - m["focus_to"]
        m["iris"] = 0.0
    m["iris"] += b
    if s.drive <= 0.35:                   # a slow rack, and a slow walk past each other
        m["focus_to"] = 0.5 - 0.5 * np.cos(np.pi * m["clock"] / 8)
        m["near_to"], m["far_to"] = -0.95 * np.cos(np.pi * m["clock"] / 16), 0.95 * np.cos(np.pi * m["clock"] / 16)
    m["focus"] += (m["focus_to"] - m["focus"]) * (1 - np.exp(-b / (0.22 if s.drive > 0.35 else 1.5)))
    if s.drop:
        m["together"] = 0.0
    m["together"] += b
    # Again at each new scene in a chorus, so it stays an event
    if storm > 0.7 and ear.beat and s.since > 16 and (ear.beats - m.get("last", 0)) >= 32:
        m["together"], m["last"] = 0.0, ear.beats
    if s.drop:
        m["last"] = ear.beats

    # Every eight bars the camera rolls: upright, on its side, slanted. In a chorus it keeps rolling
    scene = (s.scene + s.drops) % 4 if storm > 0.4 else (s.opened // 32) % 3
    m["tilt_to"] = (0.0, np.pi / 2, np.pi / 4, 0.0)[scene]
    if storm > 0.4 and scene == 3:
        m["tilt_to"] = m["tilt"] + 0.35
    way = (m["tilt_to"] - m["tilt"])
    m["tilt"] += way * (1 - np.exp(-b / 0.5))
    if m["tilt"] > np.pi and scene != 3:
        m["tilt"] -= np.pi

    quick = 0.13 if s.drive > 0.35 else 0.8
    m["near"] += (m["near_to"] - m["near"]) * (1 - np.exp(-b / quick))
    m["far"] += (m["far_to"] - m["far"]) * (1 - np.exp(-b / quick))

    growl = 0.22 * h.level * (0.5 + h.pitch) * busy
    blur_near = np.clip(m["focus"] + growl * (0.4 + 0.6 * np.sin(np.pi * 3 * m["clock"])), 0, 1.15)
    blur_far = np.clip(1 - m["focus"] + growl * (0.4 - 0.6 * np.sin(np.pi * 3 * m["clock"])), 0, 1.15)
    near, far, flash = m["near"], m["far"], 0.0
    t = m["together"]
    if t < 2.0:
        if t < 1.0:                       # the lens overshoots
            blur_near = blur_far = 1.8
            near, far = -0.55 + 0.35 * t, 0.55 - 0.35 * t
        else:                             # and there they both are, for one beat
            blur_near = blur_far = 0.12
            near = far = 0.0
            flash = 1.0
    elif t < 3.0:
        k = (t - 2.0) ** 0.5
        near, far = near * k, far * k

    ct, st = np.cos(m["tilt"]), np.sin(m["tilt"])
    p = x * ct + y * st
    q = y * ct - x * st                   # along the figures
    ink = {k: np.zeros(len(x), np.float32) for k in ("copper", "mint", "hot", "glass")}
    lit = (0.24 * alive + busy * (0.42 + 0.30 * storm))
    a = figure(p, near, blur_near, front) * size
    d = figure(p, far, blur_far, front) * size
    kick, clap = 0.75 + 0.6 * m["thud"] * busy, 0.75 + 0.5 * m["clap"] * busy
    ink["copper"] += a * lit * kick
    ink["mint"] += d * lit * clap
    # Whoever is sharp gets their own echo across the frame, so there are always two edges to look at
    sharp_near = 1 - min(1.0, blur_near)
    sharp_far = 1 - min(1.0, blur_far)
    if busy > 0.05 and flash == 0:
        ink["copper"] += (np.abs(q - near) < 0.06) * size * sharp_near * busy * 0.9
        ink["mint"] += (np.abs(q - far) < 0.06) * size * sharp_far * busy * 0.9
    if flash:                             # both sharp in one place: a white cross, razor-hard
        cross = (np.abs(p) < 0.10) | (np.abs(q) < 0.10) | (np.abs(np.abs(p) - np.abs(q)) < 0.10)
        ink["copper"] *= 0.15
        ink["mint"] *= 0.15
        ink["hot"] += cross * size
    # The iris: the snare snaps a ring outward from the middle of the front, over the corners
    if m["iris"] < 0.9 and not flash:
        edge = 0.95 + 0.5 * m["iris"]
        ring = np.abs(m["ring"] - edge) < 0.05
        tint = "mint" if m["focus_to"] > 0.5 else "copper"
        ink[tint] += ring * front * busy * (1 - m["iris"]) * 0.9
    # The kick runs down the depth of the lens along the four side rails
    if m["shock"] > 0.05:
        depth = 1 - 2.2 * (1 - m["shock"])
        ink["copper"] += (np.abs(z - depth) < 0.14) * ~front * busy * m["shock"] * 0.8
    # The room itself, only just there when nobody is playing
    ink["glass"] += front * (np.abs(q) > 0.9) * (1 - s.drive) * alive * 0.45
    for name, much in ink.items():
        rgb += much[:, None] * c[name]
    rgb *= s.light * (0.4 + 0.6 * s.hero_light)
