"""The sun's boat on its way through the night. Gates of dark turquoise come out of the back of the cube one after
another; each reaches the front, stands there whole, then parts in the middle of its lintel and sinks into the
water while a low gold hull with a covered ember rocks past underneath. The bass is a long violet serpent that
lurches round the frame with every growl, the kick is the ferryman's pole striking the front right post and
sending a ripple along the water, and every snare throws another gate at you. At the drop the serpent strikes from
the back, the pole goes through it, and a flat red blade of morning opens across the posts. In between, a heart is
weighed against a feather on the two front posts. Each drop leaves the sky above the lintel a little redder."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Anubis - Inside Info Remix", "artist": "Camo & Krooked", "bpm": 175.0, "seconds": 278}
SWATCHES = {"gate": "#00a89a", "hull": "#ffae1c", "ember": "#ff5a10", "snake": "#7a22ff", "eye": "#e6d2ff",
            "morning": "#ff1408", "bone": "#fff1cf"}
# the serpent's way round: it keeps coming back across the front
WAY = (1, 5, 7, 3, 1, 0, 2, 3, 7, 6, 4, 5, 1)
LEGS = len(WAY) - 1


def setup(cube):
    at = Place(cube)
    front = at.z > 0.6
    top, low = at.y > 0.8, at.y < -0.8
    # from the middle of the lintel out to the corners, then down the posts: 0 to 1
    part = np.where(top, 0.35 * np.abs(at.x), 0.35 + 0.65 * (1 - at.y) / 2).astype(np.float32)
    return {"hero": Hero("bass", 50, 260), "score": Score(), "at": at, "front": front, "top": top, "low": low,
            "part": part, "legs": [cube.route(WAY[i], WAY[i + 1]) for i in range(LEGS)],
            "frame": front & ~low, "water": low & front, "pole": front & (at.x > 0.6) & ~low,
            "head": 0.0, "long": 1.0, "lurch": 0.0, "gates": [], "wait": 0.0, "tilt": 0.0, "lean": 1.0,
            "rock": 0.0, "ripple": 9.0, "thrust": 0.0, "burst": 99.0}


def serpent(st, n, head, long, bands, cut):
    """Brightness of its body, and of its head, for every light."""
    body, face = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for i, (idx, along) in enumerate(st["legs"]):
        if (head - i) % LEGS > long + 1:    # it isn't on this edge
            continue
        behind = (head - i - along) % LEGS
        scale = (behind * bands % 1.0 < cut) * (behind < long) * (0.45 + 0.55 * (1 - behind / long))
        body[idx] = np.maximum(body[idx], scale)
        face[idx] = np.maximum(face[idx], behind < 0.16)
    return body, face


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["gates"].clear()
        st.update(burst=99.0, ripple=9.0, thrust=0.0, lurch=0.0)
    alive = min(1.0, 3 * f.energy)
    busy = float(np.clip(1.3 * max(s.drive, s.storm) - 0.15, 0, 1))
    calm = 1 - busy
    scene = s.scene % 4 if s.drops else 0
    if s.drop:
        st["burst"] = 0.0
    st["burst"] = burst = min(99.0, st["burst"] + beats)

    # --- the gates: thrown by the snare, or drifting up on their own in the quiet
    st["wait"] -= beats
    pace = 1.0 if busy > 0.5 else 5.0       # beats from the back of the cube to the front
    if busy > 0.5 and (ear.snap or scene == 1 and ear.beat) and st["wait"] < 0:
        st["gates"].append(0.0)
        st["wait"] = 0.8
    elif busy <= 0.5 and (st["wait"] < 0 or h.note and st["wait"] < 1.5):
        st["gates"].append(0.0)
        st["wait"] = 4.0
    stone = np.zeros(f.cube.n, np.float32)
    shut = 1.1 if busy > 0.5 else 3.6       # beats a gate takes to sink
    st["gates"] = [g + beats / pace for g in st["gates"] if (g - 1) * pace < shut][-5:]
    for g in st["gates"]:
        if g < 1:
            stone = np.maximum(stone, (np.abs(at.z - (2.0 * g - 1.0)) < 0.13) * ~st["low"] * (0.35 + 0.5 * g))
        else:
            gone = (g - 1) * pace / shut
            edge = np.clip((st["part"] - gone * 1.05) * 30, 0, 1) * st["frame"]
            stone = np.maximum(stone, edge * (0.75 + 0.45 * np.exp(-(g - 1) * pace * 3)))
    rgb += c["gate"] * (stone * alive * (0.55 + 0.45 * busy))[:, None]

    # --- the serpent
    if h.note:
        st["lurch"] = 1.0
    st["lurch"] *= np.exp(-beats / 0.35)
    st["head"] = (st["head"] + beats * (0.10 + busy * (0.45 + 0.7 * ear.rumble) + 1.3 * busy * st["lurch"])) % LEGS
    want = (0.9 if busy < 0.5 else (2.7, 1.5, 1.0, 1.7)[scene])
    st["long"] += (want - st["long"]) * (1 - np.exp(-beats / 2))
    cut = 0.45 + 0.35 * h.level
    body, face = serpent(st, f.cube.n, st["head"], st["long"], 4, cut)
    if busy > 0.5 and scene == 3:           # it has been cut in two, and both halves go on
        other, eyes = serpent(st, f.cube.n, st["head"] + LEGS / 2, st["long"], 4, cut)
        body, face = np.maximum(body, other), np.maximum(face, eyes)
    slain = 0.0 if 0.8 < burst < 6 else 1.0     # the pole went through it
    body = body * (0.35 + 0.65 * busy) * alive * slain
    rgb *= (1 - 0.9 * (body > 0.02))[:, None]
    rgb += c["snake"] * (body * (0.65 + 0.6 * h.level))[:, None]
    rgb += c["eye"] * (face * alive * slain * (0.3 + 0.7 * busy))[:, None]

    # --- the weighing: a heart on one post, a feather on the other
    if h.note:
        st["lean"] = -st["lean"]
    st["tilt"] += (st["lean"] * (0.35 + 0.65 * h.level) - st["tilt"]) * (1 - np.exp(-beats / 0.3))
    if busy > 0.3 and scene == 2 and burst > 8:
        side = np.where(at.x > 0, 1.0, -1.0)
        level = side * st["tilt"] * 0.75
        pan = np.clip((level - at.y) * 25, 0, 1) * at.post * np.where(st["front"], 1.0, 0.35)
        beam = st["top"] * st["front"] * (np.abs(at.x - 0.75 * st["tilt"]) < 0.16)
        rgb *= (1 - 0.8 * np.maximum(pan, beam))[:, None]
        rgb += c["ember"] * (pan * (side < 0) * busy * 0.85)[:, None]
        rgb += c["bone"] * ((pan * (side > 0) * 0.6 + beam * 0.9) * busy)[:, None]

    # --- the kick: the pole goes down, and a ripple runs off along the water
    if ear.kick and s.drive > 0.3:
        st["ripple"], st["thrust"] = 0.0, 1.0
    st["ripple"] += beats
    st["thrust"] *= np.exp(-beats / 0.30)
    if st["thrust"] > 0.03:
        rgb += c["bone"] * (st["pole"] * st["thrust"] * (0.25 + 0.75 * busy) * 0.9)[:, None]
    ring = np.abs((1 - at.x) / 2 + (1 - at.z) / 2 - 1.5 * st["ripple"]) < 0.13
    rgb += c["gate"] * (st["low"] * ring * np.exp(-st["ripple"]) * 1.2)[:, None]

    # --- morning
    sky = min(1.0, 0.33 * s.drops) * busy
    rgb += c["morning"] * (st["top"] * ~st["front"] * (st["at"].z < -0.6) * sky * (0.15 + 0.5 * ear.rumble))[:, None]
    if burst < 17:
        rush = np.clip((2.3 * burst - 1 - at.z) * 12, 0, 1) * (at.z < 0.8) * np.clip((1.0 - burst) * 4, 0, 1)
        rgb += c["snake"] * (rush * st["top"] * 0.9)[:, None]
        open_ = np.clip((burst - 0.7) / 1.2, 0, 1) * np.clip((14 - burst) / 5, 0, 1)
        blade = np.clip((0.04 + 0.54 * open_ + 0.10 * ear.thump - np.abs(at.y + 0.05)) * 30, 0, 1) * (open_ > 0)
        rgb *= (1 - 0.85 * blade)[:, None]
        rgb += c["morning"] * (blade * (0.7 + 0.3 * ear.thump))[:, None]
        spear = np.exp(-burst / 0.5) * (np.abs(at.y + 0.05) < 0.10 + 0.1 * burst)
        rgb += c["bone"] * spear[:, None]

    rgb *= s.light
    # --- the boat, always there, low on the front
    st["rock"] += beats * (0.35 + 0.35 * busy)
    x = at.x - 0.30 * np.sin(0.5 * st["rock"]) - 0.05 * np.sin(2.3 * st["rock"])
    hull = (np.abs(x) < 0.52) * st["water"]
    fire = (np.abs(x) < 0.13) * st["water"]
    show = s.hero_light * max(0.25, alive)
    rgb *= (1 - hull * show)[:, None]
    rgb += c["hull"] * (hull * ~fire * (0.40 + 0.25 * ear.thump) * show)[:, None]
    rgb += c["ember"] * (fire * (0.55 + 0.45 * h.level) * show)[:, None]
    rgb += c["bone"] * (fire * 0.45 * h.level * show)[:, None]
