"""A dressmaker's dummy after closing time, in shocking pink taffeta.

In the quiet she's stuck on her pole in a dim blue workroom while a clock ticks up the front post: a narrow pink
block that bows to the coat rack on the left, then the broom on the right, and gets no answer. In the chorus the pole
comes off its base. Her skirt fills the frame from the floor up, its pleats running round and a white lace hem
swinging up one front post and down the other: kicks flare it, handclaps flick the lace. The voice is her neckline,
a bright bow on the roof rail that opens with every word. She twirls, rocks like a bell and does her footwork. Half
a minute into a chorus a turquoise dinner jacket leans in on the right, and if she keeps dancing he steps right down
from above, pinstripes turning, and the claps join their hands.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Wanna Dance With Somebody - Remastered 2000", "artist": "Whitney Houston", "bpm": 118.82,
        "seconds": 289}
SWATCHES = {"taffeta": "#ff0a78", "shade": "#a800a0", "lace": "#ffe4f2", "room": "#1230a8", "jacket": "#00b4a8",
            "satin": "#c8fff4"}
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    ax, ay = np.abs(at.x), np.abs(at.y)
    along_z = ~at.post & ~at.corner & (ax > 0.65) & (ay > 0.65)
    front = np.where(along_z, 0.10 + 0.5 * ((at.z + 1) / 2) ** 2, np.where(at.z > 0.6, 1.0, 0.10)).astype(np.float32)
    return {"hero": Hero("voice", 350, 1400), "score": Score(), "at": at, "front": front,
            "roof": (~at.post & (at.y > 0.6)) * front, "floor": ~at.post & (at.y < -0.6),
            "around": at.around.astype(np.float32), "near": at.z > 0.6,
            "spin": 0.0, "kick": 0.0, "flare": 0.0, "clap": 0.0, "bow": 0.0, "him": 0.0, "rock": 0.0, "neck": 0.0,
            "danced": 0.0, "free": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = min(dt / s.span, 0.5)
    if f.discontinuity:
        st.update(kick=0.0, flare=0.0, clap=0.0, him=0.0, free=0.0, danced=0.0)
    alive = min(1.0, 4 * f.energy)
    chorus = float(np.clip((s.storm - 0.58) / 0.3, 0, 1))
    if s.drop:
        st["free"], st["danced"], st["flare"] = 1.0, 0.0, 1.0
    st["free"] += (chorus - st["free"]) * (1 - np.exp(-beats / 0.8))
    free = st["free"]
    st["danced"] += beats * (chorus > 0.5)
    hold = float(np.clip((s.togo - 0.3) / 8, 0.25, 1)) if chorus <= 0 else 1.0
    drive = max(s.drive, 0.25)
    front = st["front"]

    st["kick"] = 1.0 if ear.beat or ear.kick else st["kick"] * np.exp(-beats / 0.40)
    st["flare"] *= np.exp(-beats / 3.0)
    if ear.snap or ear.beat and ear.beats % 2 == 1:
        st["clap"] = 1.0
    else:
        st["clap"] *= np.exp(-beats / 0.35)
    kick, clap = st["kick"], st["clap"]

    # --- the workroom: she's on her pole ----------------------------------------------------------
    if free < 0.97:
        still = (1 - free) * alive * hold
        who = -1 if ear.beats // 8 % 2 else 1  # the coat rack, then the broom
        reach = who * (0.62 if ear.beats % 8 < 6 else 0.0)
        st["bow"] += (reach - st["bow"]) * (1 - np.exp(-beats / 0.7))
        dress = np.abs(g.x - st["bow"]) < 0.30 + 0.16 * clap * drive
        rgb += c["taffeta"] * (dress * ~g.post * front * still * (0.60 + 0.5 * kick * drive))[:, None]
        hem = np.abs(np.abs(g.x - st["bow"]) - 0.36 - 0.16 * clap * drive) < 0.05
        rgb += c["lace"] * (hem * ~g.post * front * still * (0.35 + 0.65 * clap))[:, None]
        # Whoever she bows to stays blue and says nothing
        rack = g.post & st["near"] & (g.x * who > 0)
        rgb += c["room"] * (rack * still * (0.55 + 0.35 * ear.rumble))[:, None]
        # The clock on the other post, a notch a beat
        tick = (g.x * who < 0) & g.post & (np.abs(g.y + 0.78 - 0.22 * (ear.beats % 8)) < 0.12)
        rgb += c["satin"] * (tick * front * still * (0.45 + 0.6 * kick))[:, None]
        rgb += c["shade"] * (st["floor"] * front * ((g.x + g.z) * 3 % 1 < 0.5) * ear.rumble * drive * still * 0.5)[:, None]

    # --- off her base: the skirt ---------------------------------------------------------------------
    if free > 0.03:
        act = s.scene % 3
        way = 1 if s.scene % 2 == 0 else -1
        st["spin"] += way * beats * (0.25 + 0.55 * kick)
        st["rock"] += beats / 2
        st["him"] += ((st["danced"] > 48) * 1.0 - st["him"]) * (1 - np.exp(-beats / 2))
        him = st["him"]
        lift = -0.20 + 0.32 * kick * drive + 0.55 * st["flare"]
        if act == 0:    # the twirl: the hem goes round in waves
            hem = lift + 0.42 * np.sin(TAU * (st["around"] * 2 + 0.5 * st["spin"]))
        elif act == 1:  # a bell, rocking from side to side
            hem = lift + 0.62 * np.sin(np.pi * st["rock"]) * g.x
        else:           # footwork: one side up, then the other
            step = 1 if ear.beats % 2 else -1
            hem = lift - 0.10 + 0.62 * kick * (g.x * step > 0) + 0.12 * np.sin(TAU * st["around"] * 6)
        body = np.clip((hem - g.y) * 14, 0, 1)
        fold = (st["around"] * 14 - 0.9 * st["spin"] + 0.35 * g.y) % 1  # pleats run along the floor and up the posts
        pleat = fold < 0.62
        glow = body * front * free * alive * (0.72 + 0.35 * kick)
        rgb += c["taffeta"] * (glow * pleat)[:, None]
        rgb += c["shade"] * (glow * ~pleat * (0.18 + 0.75 * ear.rumble * drive))[:, None]
        lace = np.abs(g.y - hem) < 0.075 + 0.07 * clap
        rgb *= (1 - 0.9 * lace * free)[:, None]
        rgb += c["lace"] * (lace * front * free * alive * (0.55 + 0.6 * clap))[:, None]
        # Puffed sleeves on the top corners, one to each clap
        puff = g.corner & (g.y > 0) & (g.x * (1 if ear.beats % 4 < 2 else -1) > 0)
        rgb += (c["taffeta"] * 0.7 + c["lace"] * 0.3) * (puff * front * free * alive * (0.15 + 0.95 * clap) * (1 - him))[:, None]
        # Taffeta catches the light on the hats
        glint = (g.grain + 0.31 * (ear.beats % 7)) % 1 > 0.94
        rgb += c["lace"] * (glint * body * front * ear.air * free * 0.8)[:, None]
        if him > 0.03:  # the dinner jacket, from the shoulders down to wherever her hem is
            coat = np.clip((g.y - hem - 0.30 - 1.5 * (1 - him)) * 14, 0, 1) * front * free * alive
            if st["danced"] < 140:  # at first he only leans in from the right
                coat = coat * (g.x > 0.1)
            stripe = (st["around"] * 10 + 0.8 * st["spin"] + 0.5 * g.y) % 1
            rgb += c["jacket"] * (coat * (stripe < 0.55) * (0.65 + 0.4 * clap))[:, None]
            rgb += c["satin"] * (coat * (np.abs(stripe - 0.62) < 0.05) * 0.9)[:, None]
            hands = g.post & st["near"] & (np.abs(g.y - hem - 0.16) < 0.17)
            rgb += c["satin"] * (hands * clap * him * free)[:, None]

    rgb *= s.light
    # --- the voice: her neckline, a bow in the middle of the roof that opens with every word ------------
    st["neck"] += (0.45 * (h.pitch - 0.45) - st["neck"]) * (1 - np.exp(-beats / 0.5))
    off = np.abs(g.x - st["neck"] * free - st["bow"] * (1 - free))
    wide = 0.10 + 0.14 * free + (0.30 + 0.45 * free) * h.level
    ribbon = np.clip((wide - off) * 14, 0, 1) * st["roof"] * (g.corner == 0)
    knot = off < 0.09
    rgb *= (1 - 0.95 * ribbon)[:, None]
    rgb += (c["taffeta"] * 0.65 + c["lace"] * 0.45) * (ribbon * alive * hold * (0.35 + 0.25 * free + 0.65 * h.level) * s.hero_light)[:, None]
    rgb += c["lace"] * (knot * ribbon * alive * 0.6 * h.level * s.hero_light)[:, None]
