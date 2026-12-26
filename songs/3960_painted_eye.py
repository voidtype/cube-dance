"""An eye painted on the front face like one on an old Nile coffin. The top edge is the upper lid and
the bottom edge the lower one: a wet black brush stroke, seen only by its lapis outline and the gold
bead at its tip. At the outer corner the line flicks away along the depth rails into a tail and a
curl. The iris is a block of turquoise cut by both lids at once, and it glances to a new place on
every syllable that's sung. Kicks press the lids thick, claps lay turquoise and gold leaf in the gaps.
Every eight bars, and whenever the beat comes back, it winks: a lid of solid gold slams down the
front, and when it lifts a second eye is open on another face, already painted.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "My Egyptian Lover (fucked grid", "artist": "Space Cowboy", "bpm": 124.2, "seconds": 304}
SWATCHES = {"lapis": "#1226e8", "turquoise": "#00e0b8", "gold": "#ffa400", "leaf": "#ffd36a", "kohl": "#05020c"}

GLANCES = (0.0, -0.55, 0.45, 0.8, -0.2, -0.85, 0.3, -0.4)


def setup(cube):
    p = Place(cube)
    faces = []
    for wide, near in ((p.x, p.z), (p.z, -p.x), (-p.x, -p.z), (-p.z, p.x)):  # front, left, back, right
        on = near > 0.70
        lids = on & (np.abs(p.y) > 0.70)
        sides = on & (np.abs(wide) > 0.70) & ~lids
        # One stroke: along the upper lid, down the far side, back along the lower lid, up again
        way = np.where(p.y > 0.70, (wide + 1) / 2, np.where(p.y < -0.70, 2 + (1 - wide) / 2,
                       np.where(wide > 0, 1 + (1 - p.y) / 2, 3 + (p.y + 1) / 2))) / 4
        # Across the stroke: 0 on its middle line, 1 at its rim
        faces.append({"wide": wide.astype(np.float32), "on": on.astype(np.float32), "lids": lids.astype(np.float32),
                      "sides": sides.astype(np.float32), "way": way.astype(np.float32)})
    level = np.abs(p.y)
    rim = np.clip(np.abs(level - 0.86) / 0.13, 0, 1)
    rim_side = np.clip(np.abs(np.maximum(np.abs(p.x), np.abs(p.z)) - 0.86) / 0.13, 0, 1)
    tiles = np.floor((p.x + 1) * 5) * 7 + np.floor((p.y + 1) * 5) * 31 + np.floor((p.z + 1) * 5) * 3
    rail = (np.abs(p.z) < 0.70) & (np.abs(p.x) > 0.70)
    return {
        "hero": Hero("voice", 280, 1300), "score": Score(), "faces": faces,
        "rim": rim.astype(np.float32), "rim_side": rim_side.astype(np.float32), "y": p.y.astype(np.float32),
        "tile": (np.abs(tiles) % 11).astype(int), "deep": ((0.8 - p.z) / 1.6).astype(np.float32),
        "tail": (rail & (p.y > 0.70)).astype(np.float32), "curl": (rail & (p.y < -0.70)).astype(np.float32),
        "right": (p.x > 0).astype(np.float32),
        "gaze": 0.0, "aim": 0.0, "look": 0, "press": 0.0, "leaf": 0.0, "clap": 0, "drawn": 0.0,
        "wink": 9.0, "winks": 0, "scene": 0, "calm": 0.0, "flick": 9.0, "bass": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(drawn=0.0, wink=9.0, calm=0.0, scene=0)
    busy = float(np.clip(1.4 * s.drive - 0.2, 0, 1))
    alive = min(1.0, 4 * f.energy)

    # --- when to wink: the beat is back, or eight bars have gone by ---
    if s.drive < 0.4:
        st["calm"] += beats
    back = busy > 0.7 and st["calm"] > 8 and ear.beat
    turn = s.scene != st["scene"] and busy > 0.5
    if (back or turn or s.drop) and st["wink"] > 8:
        st["wink"], st["winks"] = 0.0, st["winks"] + 1
    if busy > 0.7 and ear.beat:
        st["calm"] = 0.0
    st["scene"] = s.scene
    st["wink"] = min(99.0, st["wink"] + beats)

    # --- the hand and the glance ---
    st["drawn"] = min(1.0, st["drawn"] + beats / 16 * (alive > 0.3))
    if h.note or ear.snap and h.held < 0.15 and busy > 0.5:
        st["look"] += 1
        st["aim"] = GLANCES[st["look"] % len(GLANCES)]
    st["gaze"] += (st["aim"] - st["gaze"]) * (1 - np.exp(-dt / 0.045))
    if ear.kick:
        st["press"] = 1.0
        st["flick"] = 0.0
    if ear.snap:
        st["leaf"], st["clap"] = 1.0, st["clap"] + 1
    st["press"] *= np.exp(-beats / 0.40)
    st["leaf"] *= np.exp(-beats / 0.55)
    st["flick"] = min(9.0, st["flick"] + beats)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / 0.04))

    press, leaf = st["press"] * busy, st["leaf"]
    core = 0.50 - 0.62 * press  # the black middle of the stroke, squeezed shut by a kick
    line = np.clip((st["rim"] - core) / 0.12, 0, 1)
    line_side = np.clip((st["rim_side"] - 0.55) / 0.12, 0, 1)
    other = 1 + (st["winks"] - 1) % 3 if st["winks"] else 0
    shown = [(0, 1.0)]
    if other:
        shown.append((other, float(np.clip(st["wink"] - 1, 0, 1)) * (0.35 + 0.4 * busy)))
    size = 0.20 + 0.10 * h.level + 0.10 * st["bass"] * busy
    pick = (st["tile"] + 3 * st["clap"]) % 11
    for number, strength in shown:
        if strength <= 0:
            continue
        e = st["faces"][number]
        done = st["drawn"] if number == 0 else 1.0
        wet = (e["way"] < done).astype(np.float32)
        stroke = (e["lids"] * line * (0.42 + 0.45 * press) + e["sides"] * line_side * (0.14 + 0.38 * st["bass"] * busy)) * wet
        rgb += (stroke * strength * alive)[:, None] * c["lapis"]
        if done < 1:
            tip = np.clip(1.6 - np.abs(e["way"] - done) / 0.02, 0, 1) * e["on"]
            rgb += (tip * alive)[:, None] * c["gold"]
        # leaf pressed into the gaps on the claps
        flat = e["on"] * wet * strength * leaf * alive * (0.25 + 0.75 * busy)
        rgb += (flat * (pick < 2) * 0.95)[:, None] * c["gold"]
        rgb += (flat * (pick == 5) * 0.8)[:, None] * c["turquoise"]

    # --- the flick past the corner, and the curl that falls from it ---
    run = st["flick"] / 0.8
    tail = (st["tail"] * (np.abs(st["deep"] - run) < 0.22) + st["curl"] * (np.abs(st["deep"] - (run - 0.5)) < 0.22))
    side = st["right"] if st["winks"] % 2 == 0 else 1 - st["right"]
    if busy > 0.75:
        side = np.maximum(side, 0.55)
    rgb += (tail * side * busy * alive * 0.9)[:, None] * c["lapis"]
    rgb += (tail * side * busy * alive * leaf * 0.7)[:, None] * c["gold"]
    rgb *= s.light

    # --- the iris, cut by both lids at once ---
    for number, strength in shown:
        e = st["faces"][number]
        gap = np.abs(e["wide"] - st["gaze"] * (1 if number == 0 else -1))
        iris = np.clip((size - gap) / 0.03, 0, 1) * e["lids"]
        ring = iris * (gap > 0.09)
        shine = strength * s.hero_light * alive * (0.38 + 0.62 * max(h.level, 0.6 * leaf))
        rgb *= (1 - 0.95 * iris * strength)[:, None]
        rgb += (ring * shine)[:, None] * c["turquoise"]

    # --- the wink ---
    w = st["wink"]
    if w < 4:
        down = min(1.0, w / 0.30)
        up = float(np.clip((w - 1.0) / 1.5, 0, 1)) ** 2
        low = 1.02 - 2.04 * down
        high = 1.02 if up <= 0 else 1.02 - 2.04 * up  # it carries on down and out of the way
        front = st["faces"][0]["on"]
        lid = ((st["y"] >= low) & (st["y"] <= high)) * front
        rgb *= (1 - lid)[:, None]
        rgb += (lid * (0.72 + 0.28 * np.exp(-w)))[:, None] * c["gold"]
        lash = np.clip(1.5 - np.abs(st["y"] - (low if up <= 0 else high)) / 0.05, 0, 1) * front * (w < 2.5)
        rgb += lash[:, None] * c["leaf"]
    np.clip(rgb, 0, 1, out=rgb)
