"""A red phone box on an empty street: the front of the cube is its little square panes. Every ring shivers
them in a double burst, then they stare, while each ring leaves a fainter square hanging further down the
street. The drop lifts the receiver: a big yellow handset swings on its coiled cord from the top of the front
face, down one side, along the floor and up the other, and sound spills out of the door behind it. In the
second drop there are two receivers, swinging through each other, and every other eight bars they go right over the top."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Let It Ring (Extended Mix)", "artist": "Damien N-Drix, STV", "bpm": 125.0, "seconds": 253}
SWATCHES = {"box": "#ff1208", "dusk": "#7a0416", "sound": "#ffb400", "lamp": "#ffe6b0", "street": "#2430c8"}


def setup(cube):
    g = Place(cube)
    f32 = np.float32
    face = np.flatnonzero(g.z > 0.7)          # everything on the front, where the box is
    rest = np.flatnonzero(g.z <= 0.7)         # the street behind it
    x, y = g.x[face], g.y[face]
    # Round the face from the middle of the floor: 0 floor, 2 right post, 4 top, 6 left post
    flat = np.abs(y) >= np.abs(x)
    loop = np.where(flat, np.where(y < 0, x, 4 - x), np.where(x > 0, 2 + y, 6 - y)).astype(f32)
    along = np.where(flat, x, y)
    back = rest[np.abs(g.z[rest]) <= 0.7]
    bx, by, bz = g.x[back], g.y[back], g.z[back]
    pane = (bz + 1) * 3.5
    return {"hero": Hero("lead", 380, 950), "score": Score(), "face": face, "rest": rest, "loop": loop,
            "place": ((along + 1) * 3.5).astype(f32), "cell": np.where(flat, 0, 1) + (loop > 3).astype(int),
            "outer": np.maximum(np.abs(x), np.abs(y)) > 0.86, "sign": (y > 0.7) & (np.maximum(np.abs(x), np.abs(y)) > 0.86),
            "up": ((y + 1) / 2).astype(f32), "depth": ((1 - g.z[rest]) / 2).astype(f32),
            "sides": back, "side_glass": ((pane % 1 > 0.13) & (pane % 1 < 0.87) & (by > 0)).astype(f32),
            "side_odd": (np.floor(pane).astype(int) + (bx > 0)) % 2,
            "ring": 9.0, "strike": 0.0, "ghosts": [], "spill": [], "swing": 0.0, "lift": 0.0, "step": 0, "thud": 0.0, "clap": 0.0}


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        m["ghosts"], m["spill"], m["ring"], m["lift"] = [], [], 9.0, 0.0
    alive = min(1.0, 3 * f.energy)

    m["ring"] += b
    if h.note:
        if m["ring"] > 1.9:
            m["ring"] = 0.0
            m["ghosts"] = [0.0] + m["ghosts"][:3]
        m["strike"] = 1.0
    m["strike"] *= np.exp(-b / 0.45)
    m["thud"] = 1.0 if ear.beat and s.drive > 0.4 else m["thud"] * np.exp(-b / 0.42)
    m["clap"] = 1.0 if ear.snap and s.drive > 0.4 and m["clap"] < 0.3 else m["clap"] * np.exp(-b / 0.35)
    if ear.beat and s.drive > 0.4:
        m["step"] += 1
        m["spill"] = [0.0] + m["spill"][:2]
    m["lift"] += ((1.0 if s.storm > 0.7 else 0.0) - m["lift"]) * (1 - np.exp(-b / 0.35))
    m["swing"] = 0.0 if s.drop else m["swing"] + b
    busy, storm, lift = s.drive * alive, float(np.clip((s.storm - 0.6) / 0.3, 0, 1)), m["lift"]
    door = np.exp(-s.since / 1.2)  # the drop throws the door open: every pane red-hot for a beat
    loop, outer = m["loop"], m["outer"]
    out = np.zeros((len(loop), 3), np.float32)

    # --- the box: panes that shiver when it rings, and stare when it doesn't
    r = m["ring"]
    burst = max(np.clip(1 - abs(r - 0.22) / 0.26, 0, 1), np.clip(1 - abs(r - 0.82) / 0.26, 0, 1)) ** 0.5
    p = m["place"] + 0.26 * burst * np.sin(2 * np.pi * 7 * r)
    k = np.floor(p)
    glass = np.abs(p - k - 0.5) < 0.37
    n = k.astype(int) + m["cell"]
    odd = (n + m["step"]) % 2 == 0
    # Quiet: only every third pane has a light on, and a ring wakes the rest. With the beat: a checkerboard that swaps
    stare = np.where(n % 3 == 0, 0.34, 0.75 * burst) * (1 - busy)
    beat = odd * (0.03 + (0.95 - 0.25 * lift) * m["thud"] ** 1.4) * busy + 0.35 * burst * busy * (1 - lift) * ~odd
    out += c["box"] * (glass * (stare + beat + 1.2 * door) * alive)[:, None]
    # Bass fills the panes from the floor up both posts
    out += c["dusk"] * (glass * (m["up"] < 0.05 + 0.38 * ear.rumble) * (0.9 * ear.rumble * busy))[:, None]
    # The lit sign over the door is the clap
    out += c["lamp"] * (m["sign"] * (0.9 * m["clap"] * busy * alive))[:, None]

    # --- the street behind: the same panes along the sides, answering on the other beat
    side = m["side_glass"] * (m["side_odd"] == m["step"] % 2)
    rgb[m["sides"]] += c["box"] * (side * (0.85 * m["thud"] * busy * (0.3 + 0.7 * storm) * (m["thud"] > 0.3)))[:, None]
    depth, far = m["depth"], np.zeros((len(m["rest"]), 3), np.float32)
    # rings that have been and gone, each hanging fainter and further off
    for i, age in enumerate(m["ghosts"]):
        m["ghosts"][i] = age = age + b
        glow = np.exp(-age / 4) * (1 - storm) * alive * 1.2
        if glow > 0.03:
            far += c["street"] * ((np.abs(depth - (0.18 + 0.62 * (1 - np.exp(-age / 4)))) < 0.05) * glow)[:, None]
    # and sound out of the door on every kick, a hard square that runs to the back
    for i, age in enumerate(m["spill"]):
        m["spill"][i] = age = age + b
        gap = age * 0.75 - depth
        if storm > 0.05 and age < 1.8:
            far += c["sound"] * (((gap > 0) & (gap < 0.2)) * (storm * (0.95 - 0.4 * age)))[:, None]
    rgb[m["rest"]] += far
    rgb *= s.light
    out *= s.light

    # --- the receiver: two fat ends and a thin grip
    def handset(centre, light, cord):
        d = (loop - centre + 4) % 8 - 4
        a = np.abs(d)
        ends = np.abs(a - 0.78) < 0.30
        body = ends | ((a < 0.80) & outer)
        out[body] = c["sound"] * light
        out[ends] += c["lamp"] * (light * 0.35 * m["strike"])
        if cord:  # a coil from the hook at the top to the nearer end, stretched as it goes
            reach = centre % 8 - 4
            part = (loop - 4) / (reach if abs(reach) > 0.3 else 0.3)
            coil = np.sin(2 * np.pi * 9 * part + 1.6 * np.pi * outer) > 0.1
            out[(part > 0) & (part < 1) & (a > 1.15) & coil] = c["lamp"] * (light * 0.6)

    if lift > 0.02:
        t = m["swing"]
        two = s.drops >= 2
        if s.scene % 2:  # right over the top, once every four beats
            place = 2 * t + 0.35 * np.sin(np.pi * t)
        else:            # to and fro, at its highest on every other beat
            place = (2.75 + 0.25 * two) * np.cos(np.pi * t / 2)
        handset(place, 1.1 * lift * s.hero_light, True)
        if two:
            handset(-place + (4 if s.scene % 2 else 0), 1.1 * lift * s.hero_light, False)
    if lift < 0.5:  # on its hook, trembling with the bell
        light = (0.05 + 1.05 * max(burst, 0.6 * m["strike"])) * alive * (1 - 2 * lift)
        handset(4 + 0.12 * burst * np.sin(2 * np.pi * 6 * r), light * s.hero_light, False)
    rgb[m["face"]] += out
