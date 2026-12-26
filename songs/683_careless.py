"""A knocked-over ink bottle. A pool of cream lamplight lies on the front of the desk and breathes with the
kick, while a ragged blot of ink creeps out of one corner and swallows it, wet blue rim first. Claps send
rings through the ink, and every sung word is a pale bead that runs along the lip and down a front post.
At the drop the ink reaches the edge: long glossy strings pour down the posts from a brimming top rail and
each kick splashes lamplight along the floor. Later the strings wind into ropes, then the whole desk slops
from side to side. Every other drop the lamp itself is spilt: the strings run cream and the splashes are ink."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Careless", "artist": "Dusky", "bpm": 120.99, "seconds": 391}
SWATCHES = {"cream": "#ffa840", "ink": "#1a2cff", "gloss": "#b4ccff", "bead": "#fff0e0"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    side = np.abs(x)
    # The front face as one path, the same on both sides: top rail from its middle, post, floor rail
    part = np.stack((1 - y, 1 - side, 1 + y)).argmin(axis=0)
    path = np.choose(part, (side, 2 - y, 4 - side))
    path = np.where(z > 0.8, path, -99.0)
    wobble = 0.16 * np.sin(5 * x + 3 * y) + 0.12 * np.sin(7 * z - 4 * y + 1) + 0.10 * np.sin(9 * y + 6 * x)
    m = cube.xyz
    rail = ~at.post & ~at.corner
    return {"hero": Hero("voice", 250, 1100), "score": Score(), "at": at, "path": path, "side": side,
            "lamp": np.sqrt(m[:, 0] ** 2 + (m[:, 1] + 1.3) ** 2 + (m[:, 2] - 1.3) ** 2),
            "blots": [at.gaps[:, c] * 2.6 + wobble for c in (5, 1, 7, 3)],
            "tall": (at.post | at.corner) * np.where(z > 0, 1.0, at.lane < 0.5),
            "pace": 0.75 + 0.5 * at.lane,
            "lip": (rail & (y > 0.8)) * np.where(z > 0.8, 1.0, (at.lane < 0.45) * 0.6),
            "floor": (y < -0.8) * (z > -0.75), "reach": np.where(z > 0.8, 1 - side, 1 - z),
            "blot": 0.3, "which": 0, "seen": 0, "fall": 0.0, "tick": 0.0, "ring": 9.0, "beads": [], "gap": 9.0, "size": 1.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        st["beads"].clear()
        st.update(blot=0.3, ring=9.0, seen=0)
    alive = min(1.0, 3 * f.energy)
    pour = float(np.clip((s.storm - 0.6) / 0.25, 0, 1)) * min(1.0, 0.3 + s.drive)
    desk = 1 - pour
    st["tick"] += b
    st["fall"] += b * (0.40 + 0.45 * ear.rumble)
    st["ring"] = 0.0 if ear.snap and st["ring"] > 0.8 else st["ring"] + b

    # --- the desk: lamplight, and the blot that eats it
    if desk > 0.02:
        if s.scene != st["seen"] and s.drive > 0.5 and s.togo > 32:  # mopped up, and knocked over again elsewhere
            st["which"], st["blot"] = (st["which"] + 1) % 4, 0.3
        st["seen"] = s.scene
        st["blot"] = min(2.5, st["blot"] + b * 0.055)
        size = 1.35 + 0.55 * s.drive + 0.25 * min(1.0, s.opened / 64)
        st["size"] += (size - st["size"]) * (1 - np.exp(-b / 2))
        r = st["size"] + 0.30 * ear.thump * s.drive
        eaten = max(st["blot"] + 0.12 * ear.thump * s.drive, 3.5 * (1 - s.togo / 28))
        far = st["blots"][st["which"]]
        lamp, blot = inside(st["lamp"] - r, 0.03), inside(far - eaten, 0.03)
        rgb += c["cream"] * (lamp * (1 - blot) * (1 - 0.4 * st["lamp"] / r) * (0.55 + 0.35 * ear.thump * s.drive)
                             * desk * alive)[:, None]
        rgb += c["ink"] * (blot * (0.30 + 0.25 * ear.rumble * s.drive) * desk * alive)[:, None]
        rim = skin(far - eaten + 0.08, 0.17) * (0.55 + 0.45 * h.level)
        ring = blot * skin(far - 0.2 - 1.5 * st["ring"], 0.16) * np.clip(1.6 - st["ring"], 0, 1) * 0.8
        rgb += (c["ink"] * 0.6 + c["gloss"] * 0.4) * (np.maximum(rim, ring) * desk * alive)[:, None]

    # --- the pour
    if pour > 0.02:
        swap = s.drops % 2 == 0 and s.drops > 0
        body, shine = (c["cream"] * 0.8, c["ink"]) if swap else (c["ink"], c["gloss"])
        splash = c["ink"] * 0.8 + c["gloss"] * 0.2 if swap else c["cream"]
        level, fall, scene = pour * alive, st["fall"], s.scene % 3
        lip = st["lip"] * (0.40 + 0.60 * ear.crack)
        glint = (st["side"] * 1.5 - fall * 1.6) % 1.0 < 0.3
        if scene == 0:  # strings
            u = (at.up + fall * st["pace"] + at.lane * 7.3) % 1.0
            long = 0.50 + 0.25 * ear.rumble
            wet, hot = st["tall"] * (u < long), st["tall"] * (u < 0.13)
        elif scene == 1:  # ropes wound round the frame
            u = (3 * at.around + 1.1 * at.up + 0.6 * fall) % 1.0
            wet, hot = 1.0 * (u < 0.34 + 0.12 * ear.thump), 1.0 * (u < 0.09)
            lip = lip * ear.crack
        else:  # the whole desk slops from side to side, two beats each way
            top = 0.36 + 0.34 * np.sin(np.pi * st["tick"] / 2) * at.x + 0.10 * ear.thump
            deep = (at.up - top) * 2.6
            wet, hot = inside(deep, 0.03) * (at.z > -0.8), skin(deep, 0.17)
        if s.since < 1.0:  # over the edge
            open_ = at.up > 1 - 1.25 * s.since
            wet, hot = wet * open_, np.maximum(hot * open_, skin((at.up - 1 + 1.25 * s.since) * 2.6, 0.25) * st["tall"])
        rgb += body * (np.maximum(wet * (0.80 + 0.20 * ear.rumble), lip) * level)[:, None]
        rgb += shine * (np.maximum(hot * 0.85, lip * glint) * level)[:, None]
        puddle = st["floor"] * inside(st["reach"] - 0.12 - 1.0 * ear.thump, 0.04)
        rgb += splash * (puddle * (0.45 + 0.5 * ear.thump) * level)[:, None]

    rgb *= s.light
    # --- the voice: beads that run off the lip
    st["gap"] += b
    if h.note and st["gap"] > 0.9:
        st["gap"] = 0.0
        st["beads"] = st["beads"][-3:] + [[0.55 * float(np.clip(h.pitch, 0, 1)), 0.0]]
    if h.shine > 0.05 or st["beads"]:
        rgb *= 1 - 0.25 * h.shine
    cover = np.zeros(at.n, np.float32)
    for bead in st["beads"]:
        bead[1] += b
        back = bead[0] + 1.7 * bead[1] + 0.2 - st["path"]
        cover = np.maximum(cover, np.clip(back * 20, 0, 1) * np.clip(2.0 - back * 6.5, 0, 1))
    st["beads"] = [q for q in st["beads"] if q[1] < 3]
    cover *= s.hero_light * alive
    rgb *= (1 - 0.8 * cover)[:, None]
    rgb += c["bead"] * cover[:, None]
