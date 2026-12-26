"""Scorpions dancing under a black lamp. Nothing is there until a violet sheet of ultraviolet sweeps
past; then two armoured bodies glow, one cyan and one acid green, and fade again as it leaves.

They stand on the front floor edge with their pincers locked, and every kick shoves the pair one way,
the next kick back. Their jointed tails climb the two front posts, writhing with the bass, and each
snare a sting whips over the roof edge. Legs scuttle down the sides of the floor. In the last bar the
lamp goes out. The drop is every sting coming down at once: tails cross over the middle of the roof,
then a second pair hangs upside down from it. The second drop starts with both pairs fighting.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Desert Orgy (Black Sun Empire Remix)", "artist": "Misanthrop; Phace", "bpm": 172, "seconds": 293}
SWATCHES = {"lamp": "#5a10ff", "cyan": "#08f5d0", "acid": "#6cff1e", "venom": "#e6ffd0", "floor": "#1c0060"}


def setup(cube):
    at = Place(cube)
    flat = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    post, bar, side = flat == 1, flat == 0, flat == 2
    bodies = {}
    for flip in (1, -1):  # standing on the floor, or hanging from the roof
        up = (y * flip + 1) / 2
        for way in (-1, 1):
            # along a tail: 0 at the foot of its post, 1 at the top, 2 at the far end of the roof edge
            tail = np.where(post, up, np.where(bar & (up > 0.5), 1 + (1 - way * x) / 2, 9.0))
            tail = np.where(post & (x * way < 0), 9.0, tail)
            ground = bar & (up < 0.5)
            mine = np.flatnonzero((tail < 9) | ground)  # only these lights belong to it
            bodies[flip, way] = mine, tail[mine].astype(np.float32), ground[mine]
    lateral = np.where(post, (np.abs(x) - 0.86) / 0.14, (np.abs(z) - 0.86) / 0.14)
    return {
        "hero": Hero("bass", 60, 260), "score": Score(), "x": x, "y": y, "z": z, "bodies": bodies,
        "lateral": lateral.astype(np.float32), "near": np.where(z > 0, 1.0, 0.4).astype(np.float32),
        "legs": side, "glow": np.zeros(cube.n, np.float32), "lamp": 0.0, "meet": 0.0, "push": 0.0,
        "goal": 0.0, "kicks": 0, "snaps": 0, "sting": np.zeros(2), "writhe": 0.0, "walk": 0.0, "wave": 9.0,
        "rear": 0.6, "hang": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["glow"][:] = 0
        st["wave"] = 9.0
    alive = min(1.0, 4 * f.energy)
    loud = max(s.drive, s.storm)
    hush = 0.3 if s.togo < 4 and s.since > 8 else 1.0  # the lamp goes out before a drop

    # The lamp: a leaning sheet of ultraviolet that crosses the front and comes back
    st["lamp"] += beats / (4.0 if loud > 0.5 else 8.0)
    u = 1.35 * np.sin(np.pi * st["lamp"])
    lean = x + 0.18 * y - u
    sheet = np.clip(1.4 - np.abs(lean) / 0.10, 0, 1)
    st["glow"] *= np.exp(-beats / (3.0 if loud > 0.5 else 2.2))
    np.maximum(st["glow"], np.clip(1.3 - np.abs(lean) / 0.35, 0, 1), out=st["glow"])
    glow = np.maximum(st["glow"], 0.62 * loud + 0.3 * s.storm)

    # Kicks shove, snares sting
    if ear.beat and loud > 0.4:
        st["kicks"] += 1
        st["goal"] = (0.6 if st["kicks"] % 2 else -0.6) * (0.6 + 0.4 * s.storm)
        st["wave"] = 0.0
    if loud < 0.3:
        st["goal"] = 0.22 * np.sin(0.4 * st["writhe"])
    st["push"] += ((st["goal"] - st["meet"]) * 14 - st["push"] * 5) * min(beats, 0.1)
    st["meet"] += st["push"] * min(beats, 0.1)
    meet = float(np.clip(st["meet"], -0.6, 0.6))
    st["sting"] *= np.exp(-beats / 0.45)
    if ear.snap and loud > 0.4:
        st["snaps"] += 1
        st["sting"][st["snaps"] % 2] = 1.0
        if s.storm > 0.5:
            st["sting"][:] = 1.0
    if s.drop:
        st["sting"][:] = 1.0
    st["writhe"] += beats * (0.6 + 2.2 * h.level * loud)
    st["walk"] += beats * (0.4 + 1.6 * loud) * (1 if st["goal"] > 0 else -1)
    st["wave"] += beats * 3.0
    tense = 0.45 + 0.25 * min(1.0, s.calm / 32) if loud < 0.4 else 0.42 + 0.88 * s.storm + 0.14 * h.level
    st["rear"] += (tense - st["rear"]) * (1 - np.exp(-beats / 0.8))

    scene = (s.scene + (2 if s.drops >= 2 else 0)) % 3 if s.storm > 0.5 else 0
    st["hang"] += (float(scene == 2) - st["hang"]) * (1 - np.exp(-beats / 0.5))

    # --- the floor and the lamp
    floor = np.clip(-y * 6 - 4.6, 0, 1)
    ripple = np.clip(1.3 - np.abs(np.abs(x - meet) - st["wave"] * 0.7) / 0.14, 0, 1) * np.exp(-st["wave"] / 2)
    rgb += c["floor"] * (floor * (0.12 + 0.25 * ear.rumble) * alive)[:, None]
    rgb += c["lamp"] * ((floor * ripple * loud + sheet * (0.75 - 0.3 * s.storm)) * alive * hush)[:, None]

    # --- the two of them, and their reflection when it hangs from the roof
    strength = alive * hush * (0.75 + 0.25 * s.storm) * st["near"] * glow
    # In the drop the tails live over the roof; before it they only reach there to strike
    far = 0.55 if s.storm > 0.5 else 0.62  # how far over the roof a sting goes
    for flip, amount in ((1, 1.0), (-1, st["hang"])):
        if amount < 0.03:
            continue
        for i, way in enumerate((-1, 1)):
            mine, tail, ground = st["bodies"][flip, way]
            power = strength[mine] * amount
            sting = float(st["sting"][i if flip > 0 else 1 - i])
            reach = st["rear"] + far * sting
            sway = 0.42 * np.sin(6.5 * tail - 1.9 * st["writhe"] + 1.5 * way)
            width = np.clip(0.95 - 0.35 * tail, 0.35, 1.0)
            joints = (tail * 8.5) % 1.0 > 0.3
            flesh = (tail < reach) & joints & (np.abs(st["lateral"][mine] - sway) < width)
            tip = np.clip(1.5 - np.abs(tail - reach) / 0.075, 0, 1)
            # armour plates squeezed between the pincers and the post
            gap = way * (x[mine] - meet * flip)
            room = max(0.25, 1.0 - way * meet * flip)
            plate = (gap / room * 6) % 1.0 > 0.22
            body = ground * (gap > 0.27) * plate * (0.65 + 0.35 * h.level)
            open_ = 0.07 + 0.09 * h.level
            claw = ground * np.clip(1.5 - np.abs(gap - open_) / 0.065, 0, 1)
            skin_ = c["cyan"] if way * flip < 0 else c["acid"]
            light = skin_ * ((flesh * (0.6 + 0.4 * h.level) + body) * power)[:, None]
            light += c["venom"] * ((tip * (0.55 + 0.45 * sting) + claw * (0.5 + 0.5 * h.level)) * alive * hush
                                 * st["near"][mine] * amount * (0.35 + 0.65 * glow[mine]))[:, None]
            rgb[mine] += light

    # --- legs down both sides of the floor
    step = ((z * 3.0 + st["walk"] * np.sign(x)) % 1.0 < 0.32) & (y < 0) & st["legs"]
    rgb += np.where(x[:, None] < 0, c["cyan"], c["acid"]) * (step * strength * 0.7)[:, None]
    rgb *= max(s.light, 0.0)
    np.minimum(rgb, 1.0, out=rgb)
