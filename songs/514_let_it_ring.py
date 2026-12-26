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
    x, y, z = g.x, g.y, g.z
    # Round the face from the middle of the floor: 0 floor, 2 right post, 4 top, 6 left post
    flat = np.abs(y) >= np.abs(x)
    loop = np.where(flat, np.where(y < 0, x, 4 - x), np.where(x > 0, 2 + y, 6 - y)).astype(np.float32)
    front = z > 0.7
    along = np.where(flat, x, y).astype(np.float32)
    outer = np.maximum(np.abs(x), np.abs(y)) > 0.86
    return {"hero": Hero("lead", 380, 950), "score": Score(), "at": g, "loop": loop, "front": front, "along": along,
            "cell": np.where(flat, 0, 1) + (loop > 3).astype(int), "outer": outer, "sign": front & (y > 0.7),
            "sides": (np.abs(z) <= 0.7), "back": z < -0.7, "depth": (1 - z) / 2,
            "ring": 9.0, "strike": 0.0, "ghosts": [], "spill": [], "swing": 0.0, "lift": 0.0, "step": 0, "thud": 0.0, "clap": 0.0,
            "over": 0.0}


def panes(along, shift):
    """Seven little windows an edge with dark glazing bars, and which one each light is in."""
    p = (along + shift + 1) * 3.5
    k = np.floor(p)
    q = p - k
    return ((q > 0.13) & (q < 0.87)).astype(np.float32), k.astype(int)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        m["ghosts"], m["spill"], m["ring"], m["lift"] = [], [], 9.0, 0.0
    alive = min(1.0, 3 * f.energy)
    loop, front = m["loop"], m["front"]

    m["ring"] += b
    if h.note:
        if m["ring"] > 1.4:
            m["ring"] = 0.0
            m["ghosts"] = [0.0] + m["ghosts"][:4]
        m["strike"] = 1.0
    m["strike"] *= np.exp(-b / 0.45)
    m["thud"] = 1.0 if ear.beat and s.drive > 0.4 else m["thud"] * np.exp(-b / 0.5)
    m["clap"] = 1.0 if ear.snap and s.drive > 0.4 and m["clap"] < 0.3 else m["clap"] * np.exp(-b / 0.4)
    if ear.beat and s.drive > 0.4:
        m["step"] += 1
        m["spill"] = [0.0] + m["spill"][:3]
    m["lift"] += ((1.0 if s.storm > 0.5 else 0.0) - m["lift"]) * (1 - np.exp(-b / 0.35))
    m["swing"] = 0.0 if s.drop else m["swing"] + b
    busy, storm, lift = s.drive * alive, s.storm, m["lift"]

    # --- the box: panes that shiver when it rings, and stare when it doesn't
    r = m["ring"]
    burst = max(np.clip(1 - abs(r - 0.22) / 0.26, 0, 1), np.clip(1 - abs(r - 0.82) / 0.26, 0, 1)) ** 0.5
    shift = 0.075 * burst * np.sin(2 * np.pi * 7 * r)
    glass, k = panes(m["along"], shift)
    odd = (k + m["cell"] + m["step"]) % 2 == 0
    stare = 0.30 + 0.20 * (1 - busy) * burst
    box = front * glass * (stare + busy * odd * (0.30 + 0.75 * m["thud"]))
    rgb += c["box"] * (box * alive * (1 - 0.35 * lift))[:, None]
    # The same box, dimmer, on the two sides, answering on the other beat
    rgb += c["box"] * (m["sides"] * glass * ~odd * busy * (0.12 + 0.5 * m["thud"]))[:, None]
    # The lit sign over the door is the clap
    rgb += c["lamp"] * (m["sign"] * m["outer"] * (0.10 * (1 - busy) + 0.85 * m["clap"] * busy) * alive)[:, None]

    # --- rings that have been and gone, hanging further and further down the street
    depth = m["depth"]
    for i, age in enumerate(m["ghosts"]):
        m["ghosts"][i] = age = age + b
        here = 0.18 + 0.82 * (1 - np.exp(-age / 5))
        glow = np.exp(-age / 7) * (1 - 0.7 * storm)
        rgb += c["street"] * ((np.abs(depth - here) < 0.055) * glow * 1.3 * alive)[:, None]

    # --- sound out of the door on every kick: a hard square that runs to the back
    for i, age in enumerate(m["spill"]):
        m["spill"][i] = age = age + b
        head = age * 0.75
        wake = np.clip((head - depth) * 12, 0, 1) * np.clip(1 - (head - depth) / 0.28, 0, 1) * ~front
        rgb += c["sound"] * (wake * storm * (0.75 - 0.10 * i))[:, None]
    # Bass fills the panes from the floor up both front posts
    fill = front * glass * (m["at"].up < 0.1 + 0.55 * ear.rumble) * (0.15 + 0.35 * storm) * busy
    rgb += c["dusk"] * fill[:, None]
    rgb *= s.light

    # --- the receiver
    def handset(centre, light, cord):
        d = (loop - centre + 4) % 8 - 4
        a = np.abs(d)
        ends = (np.abs(a - 0.78) < 0.30)
        grip = (a < 0.80) & m["outer"]
        body = front * np.where(ends, 1.0, grip * 0.85)
        rgb[body > 0] *= 0.12
        rgb[:] += c["sound"] * (body * light)[:, None]
        rgb[:] += c["lamp"] * (front * ends * light * 0.35 * m["strike"])[:, None]
        if cord:  # a coil from the hook at the top to the nearer end, stretched as it goes
            reach = (centre - 4 + 4) % 8 - 4
            way = (loop - 4 + 4) % 8 - 4
            part = way / (reach if abs(reach) > 0.3 else 0.3)
            on = front * (part > 0) * (part < 1) * (a > 1.15)
            coil = np.sin(2 * np.pi * 9 * part + 1.6 * m["outer"] * np.pi) > 0.1
            rgb[:] += c["lamp"] * (on * coil * light * 0.55)[:, None]

    if lift > 0.02:
        t = m["swing"]
        two = s.drops >= 2
        if s.scene % 2:  # right over the top, once every four beats
            place = 2 * t + 0.35 * np.sin(np.pi * t)
        else:            # to and fro, at its highest on every other beat
            place = (2.75 + 0.25 * two) * np.cos(np.pi * t / 2)
        handset(place, lift * s.hero_light, True)
        if two:
            handset(-place + (4 if s.scene % 2 else 0), lift * s.hero_light, False)
    if lift < 0.98:  # on its hook, trembling with the bell
        light = (0.16 + 0.95 * max(burst, 0.6 * m["strike"])) * alive * (1 - lift)
        handset(4 + 0.12 * burst * np.sin(2 * np.pi * 6 * r), light * s.hero_light, False)
