"""Breakfast in a chrome toaster, every day. Two thick slices of bread sit low in the frame, one in the
front face and one behind, toasting from pale to gold.

Between them the element wires, short bars up the posts, warm from dull red to orange with the bass and
flare on the snare. A chrome lever dot ticks down the right front post a notch at a time, and the bread
jolts on every kick. The drop is the pop: both slices fly up through the roof, turning over as they go,
drop back in and go again, every eight beats while the chorus runs. Every pop round has a different
topping running down from the crust: butter, then strawberry jam, then blueberry, then all three.
The clear tones of the tune are the steam: blue-white puffs that climb off the bread.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, box, inside, turned

API = 1
SONG = {"title": "Everyday", "artist": "Netsky", "bpm": 173.72, "seconds": 318}
SWATCHES = {"bread": "#ffb050", "gold": "#ff8a12", "crust": "#8a2c04", "wire": "#ff2a00", "chrome": "#cfe6ff",
            "butter": "#ffee55", "jam": "#ff0f4a", "blueberry": "#5a28ff"}
TOPPINGS = (("butter",) * 3, ("jam",) * 3, ("blueberry",) * 3, ("butter", "jam", "blueberry"))
ROUND = 8.0  # beats from one pop to the next


def setup(cube):
    at = Place(cube)
    faces = [np.flatnonzero(np.abs(cube.xyz[:, 2] - z) < 0.36) for z in (1.12, -1.12)]
    tips = np.flatnonzero((at.z > 0.72) & ((np.abs(at.x) > 0.72) | (at.up > 0.9)))
    return {
        "faces": faces, "bread_at": [cube.xyz[i] for i in faces], "tips": tips,
        "tip_up": at.up[tips], "tip_x": at.x[tips], "tip_roof": at.up[tips] > 0.9,
        "slot": np.flatnonzero((at.z > 0.72) & (at.up < 0.12)),
        "hero": Hero("lead", 450, 1500), "score": Score(), "at": at,
        "wires": at.post & (((at.up * 9) % 1.0) < 0.42), "rung": np.floor(at.up * 9).astype(int),
        "third": np.clip(np.floor((at.x + 1) * 1.5), 0, 2).astype(int),
        "drip": 0.10 + 0.32 * (0.5 + 0.5 * np.sin(at.x * 7.0 + 2.0 * np.sin(at.x * 3 + at.z))),
        "lever": (at.x > 0.72) & (at.z > 0.72), "roof": at.up > 0.9,
        "clock": 0.0, "kick": 0.0, "snare": 0.0, "notch": 0, "dot": 0.95, "heat": 0.0, "toast": 0.0, "pop": 0.0,
        "puffs": np.full(6, 9.0), "side": np.zeros(6), "puff": 0, "crumbs": 9.0, "seed": cube.rng.random(cube.n),
    }


def flight(p):
    """Height above the slot and turn of a slice, p beats after it pops. Six beats in the air."""
    q = np.clip(p / 6.0, 0, 1)
    landing = 0.12 * abs(np.sin(np.pi * (p - 6))) * np.exp(-(p - 6) * 1.5) if p > 6 else 0.0
    return 9.6 * q * (1 - q) + landing, np.pi * float(q * q * (3 - 2 * q))


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, s.drive
    if f.discontinuity:
        st["puffs"][:] = 9
        st["pop"] = 0.0
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    st["puffs"] += beats
    st["crumbs"] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.4)
    st["snare"] = 1.0 if ear.snap and st["snare"] < 0.2 else st["snare"] * np.exp(-beats / 0.45)
    to = drive if s.drops else 0.0
    if s.drop:
        st["pop"] = 1.0
    st["pop"] += (to - st["pop"]) * (1 - np.exp(-beats / (0.5 if to > st["pop"] else 2)))
    popping = st["pop"] > 0.45 and s.drops > 0
    hush = float(np.clip((s.togo - 0.5) / 9, 0.0, 1)) if s.togo < 9.5 else 1.0

    # Heat comes up with the beat, and right up as the pop gets near
    near = 1 - hush
    heat = 0.22 + 0.45 * drive + 0.33 * ear.rumble * drive
    st["heat"] += (heat - st["heat"]) * (1 - np.exp(-beats / 1.5))
    st["toast"] += ((1.0 if s.drops or near else min(1.0, s.opened / 110)) - st["toast"]) * (1 - np.exp(-beats / 4))

    # --- the element: bars up the posts, lit in turn, all flaring on the snare ---
    climb = (st["rung"] - int(st["clock"] * (2 if drive > 0.5 else 0.5))) % 3 == 0
    warm = st["wires"] * (0.16 + 0.75 * climb + 0.6 * st["snare"] * drive) * st["heat"]
    rgb += (c["wire"] + (c["gold"] - c["wire"]) * (0.7 * st["snare"])) * (warm * alive)[:, None]

    # --- chrome: the rim of the toaster catches the light on the backbeat ---
    gleam = np.clip((0.30 - np.abs(np.abs(at.x) - 1.3 * (1 - st["snare"]))) * 10, 0, 1)
    rgb += c["chrome"] * (st["roof"] * gleam * st["snare"] * drive * 0.7)[:, None]
    rgb *= 0.10 + 0.90 * hush

    # --- two slices ---
    since = s.since if s.since < 900 else 0.0
    for k, z in enumerate((1.12, -1.12)):
        lift, turn = 0.0, 0.0
        if popping:
            p = (since - 0.5 * ROUND * k * (since >= ROUND)) % ROUND  # together at first, then in turns
            lift, turn = flight(p)
        jolt = (0.13 + 0.10 * drive) * st["kick"] * drive * (not popping)
        sink = 0.35 * near * (not popping)                     # pushed down before it goes
        # Turning over edgeways keeps the slice in its own face, where the crowd can see it
        idx = st["faces"][k]
        q = turned(st["bread_at"][k], roll=turn * (1 - 2 * k), at=(0.0, -0.82 + jolt - sink + lift, z))
        d = box(q, 1.5, 0.52, 0.32)
        on = d < 0.02
        idx, q, d = idx[on], q[on], d[on]
        if k == 0 and popping and lift > 0.5:                  # the empty slot glows while its slice is up
            x = at.x[st["slot"]]
            coil = ((x * 4 + st["clock"] * 0.5) % 1.0 < 0.6) * (0.45 + 0.5 * st["kick"])
            rgb[st["slot"]] += c["wire"] * (coil * st["pop"])[:, None]
        if not len(idx):
            continue
        solid = inside(d, 0.02)
        rim = np.abs(q[:, 1]) > 0.42
        marks = np.where(((q[:, 0] + q[:, 1]) * 1.9 % 1.0 < 0.40) & ~rim, 0.12, 1.0)  # scorched by the grill
        crumb = c["bread"] * (1 - st["toast"]) * 0.55 + c["gold"] * st["toast"]
        tone = np.where(rim[:, None], c["crust"], crumb)
        power = (0.50 + 0.25 * st["kick"] * drive + 0.25 * st["pop"]) * alive * (1 if k == 0 else 0.8)
        rgb[idx] *= (1 - solid)[:, None]
        rgb[idx] += tone * (solid * marks * power * s.light * (1 - 0.5 * near))[:, None]
        if s.drops:                                            # the topping runs down from the top crust
            names = TOPPINGS[(s.drops - 1 + int(since // 32) * (s.drops > 3)) % 4]
            tops = np.stack([c[n] for n in names])[st["third"][idx]]
            runny = solid * np.clip((q[:, 1] - 0.50 + st["drip"][idx] * (0.6 + 1.0 * h.level)) * 20, 0, 1)
            rgb[idx] *= (1 - runny)[:, None]
            rgb[idx] += tops * (runny * st["pop"] * alive)[:, None]

    # --- crumbs thrown out where a slice leaves and lands ---
    if popping:
        beat = since % (ROUND / 2 if since >= ROUND else ROUND)
        if beat < 2.5:
            fly = np.abs(at.up - 0.95 * np.sin(min(beat, 2.5) / 2.5 * np.pi) * (0.4 + 0.6 * st["seed"])) < 0.05
            rgb += c["bread"] * (fly * st["pop"] * (1 - beat / 2.5))[:, None]

    # --- steam: the clear tones of the tune, climbing the front ---
    if h.note:
        i = st["puff"] % 6
        st["puffs"][i], st["side"][i] = 0.0, (-1, 1)[st["puff"] % 2]
        st["puff"] += 1
    up, x = st["tip_up"], st["tip_x"]
    steam = np.zeros(len(up), np.float32)
    for age, side in zip(st["puffs"], st["side"]):
        if age < 3:
            y = 0.42 + 0.22 * age
            puff = np.clip((0.07 + 0.03 * age - np.abs(up - y)) * 30, 0, 1) * (x * side > 0.72)
            if age > 1:
                puff += st["tip_roof"] * np.clip((0.22 - np.abs(x - side * (1.33 - 0.33 * age))) * 10, 0, 1)
            steam += puff * np.exp(-age / 1.6)
    rgb[st["tips"]] += c["chrome"] * (np.minimum(steam, 1) * alive * s.hero_light * 0.8)[:, None]

    # --- the lever: a tick a beat, eight to the bottom, and straight back up at the pop ---
    if ear.beat or drive < 0.5 and int(st["clock"] / 2) != int((st["clock"] - beats) / 2):
        st["notch"] = (st["notch"] + 1) % 8
    goal = 0.95 - 0.11 * st["notch"] if not s.togo < 9 else 0.06 + 0.10 * s.togo
    if popping:
        goal = 0.95 if since % ROUND < 1 else 0.95 - 0.11 * (since % ROUND)
    st["dot"] += (goal - st["dot"]) * (1 - np.exp(-beats / 0.10))
    knob = np.clip((0.065 - np.abs(at.up - st["dot"])) * 50, 0, 1) * st["lever"]
    rgb *= (1 - knob)[:, None]
    rgb += c["chrome"] * (knob * alive * max(s.hero_light, 0.35))[:, None]
