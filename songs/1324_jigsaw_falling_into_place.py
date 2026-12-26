"""The tool, not the puzzle. The front of the cube is a sheet of pale birch and a short steel blade chatters
its way round it on the strum, leaving a wriggling black line. The offcuts jump on the drums, kicks and snares
taking turns, and sawdust drifts down the posts. The line keeps nearly closing, then heals and starts again.
When the song breaks open the line meets itself, the odd shape drops out of the front, and red evening light
pours through in hard shafts while loose pieces fall down the front posts and lock together, one a drum hit.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Jigsaw Falling Into Place", "artist": "Radiohead", "bpm": 165.76, "seconds": 248}
SWATCHES = {"birch": "#ffd796", "bark": "#a8480c", "steel": "#cfe6ff", "blue": "#3a78c8", "dust": "#ffb540",
            "red": "#ff1e08", "sun": "#ff6a1a"}
TAU = 2 * np.pi
PIECES = 24            # round the front square, six a side
STACK = 6              # pieces up a post


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    # How far round the square, 0 to 4: up the left, over the top, down the right, back along the floor
    flat = np.abs(y) > np.abs(x)
    u = np.where(flat, np.where(y > 0, 1 + (x + 1.3) / 2.6, 3 + (1.3 - x) / 2.6),
                 np.where(x < 0, (y + 1.3) / 2.6, 2 + (1.3 - y) / 2.6))
    out = np.maximum(np.abs(x), np.abs(y))
    out = out - np.median(out[z > 1.0])
    tab = np.where((out > 0) ^ (z > 1.22), 1.0, -1.0)   # the knobs: neighbours reach into each other
    front = z > 0.95
    k = u * PIECES / 4 + 0.16 * tab
    slot = (y + 1.3) / 2.6 * STACK + 0.13 * tab
    return {
        "hero": Hero("stab", 320, 1800), "score": Score(), "x": x, "y": y, "z": z, "u": u.astype(np.float32),
        "front": front, "piece": np.floor(k).astype(int) % PIECES, "seam": np.abs((k + 0.5) % 1.0 - 0.5).astype(np.float32),
        "grain": (0.55 + 0.45 * np.sin(9 * u + 5 * np.sin(2.3 * u) + 40 * out)).astype(np.float32),
        "deep": np.clip(0.45 + 0.75 * (z + 1.3) / 2.6, 0, 1).astype(np.float32), "post": g.post | g.corner,
        "slot": slot.astype(np.float32), "gap": np.abs((slot + 0.5) % 1.0 - 0.5).astype(np.float32),
        "ray": (np.arctan2(y + 0.35, x) / TAU).astype(np.float32), "lane": g.lane.astype(np.float32),
        "warm": np.clip(0.55 - 0.45 * y / 1.3, 0, 1)[:, None].astype(np.float32), "tone": cube.rng.random(PIECES), "right": x > 0,
        "way": 0.0, "goal": 0.0, "begin": 0.0, "chat": 0.0, "side": 1, "hop": np.zeros(PIECES), "heal": 0.0,
        "dust": 0.0, "dusty": 0.0, "pile": [0, 0], "fall": [9.0, 9.0], "land": [0.0, 0.0], "swing": 0.0, "to": 0.0,
        "full": 0.0, "open": 0.0,
    }


def smooth(now, to, dt, slow):
    return now + (to - now) * (1 - np.exp(-dt / max(slow, 1e-4)))


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span, u = s.ear, s.span, st["u"]
    alive = min(1.0, 3 * f.energy)
    beats = dt / span
    if f.discontinuity:
        st.update(pile=[0, 0], fall=[9.0, 9.0], open=0.0, way=0.0, goal=0.0, begin=0.0)
    if s.drop:
        st.update(pile=[0, 0], fall=[9.0, 9.0], open=1.0)
    if s.drops and s.drive < 0.2 and s.calm > 24:
        st["open"] = smooth(st["open"], 0.0, dt, 4 * span)
    opened = st["open"]
    shut = 1 - opened
    kick = ear.kick and s.drive > 0.35
    snare = ear.snap and s.drive > 0.35 and not ear.kick

    # --- where the blade has got to -----------------------------------------------------
    # An edge every six beats, in little pushes. It gives up just short of where it began.
    st["goal"] += beats * (0.07 + 0.06 * s.drive)
    if h.note:
        st["goal"] += 0.045
        st["side"] = -st["side"]
        st["chat"] = 1.0
        st["dusty"] = 1.0
    st["chat"] *= np.exp(-dt / (0.22 * span))
    st["dusty"] *= np.exp(-dt / (1.5 * span))
    st["way"] = smooth(st["way"], st["goal"], dt, 0.10 * span)
    two = s.opened >= 96 or s.drops > 0       # later a second blade works the other way
    limit = 1.88 if two else 3.72
    if st["way"] > limit:
        st["way"] = st["goal"] = 0.0
        st["begin"] = (st["begin"] + 1.5) % 4
        st["heal"] = 1.0
    st["heal"] *= np.exp(-dt / (0.8 * span))
    since = (u - st["begin"]) % 4.0
    back = 4.0 - since
    if two:
        done = np.minimum(since, back) < st["way"]
        near = np.minimum(np.abs(since - st["way"]), np.abs(back - st["way"]))
    else:
        done = since < st["way"]
        near = np.abs(since - st["way"])

    hop = st["hop"]
    hop *= np.exp(-dt / (0.55 * span))
    if kick:
        hop[::4] = 1.0
        hop[1::4] = 1.0
    if snare:
        hop[2::4] = 1.0
        hop[3::4] = 1.0

    # --- the sheet of birch ----------------------------------------------------------------
    face = st["front"]
    scene = s.scene % 3
    thin = 1 - 0.85 * ear.lift                       # the wood goes dark as the chorus nears
    wood = shut * alive * thin
    seam = st["seam"]
    if wood > 0.02:
        jump = hop[st["piece"]]
        kerf = 0.13 + 0.10 * jump
        cut = np.where(seam < kerf, 0.0, 0.10 + 1.0 * jump * s.drive)
        plain = (st["grain"] > 0.74) * (0.10 + 0.22 * ear.rumble) + 0.50 * jump * s.drive * (seam < 0.17)
        sheet = np.where(done, cut, plain) + 0.35 * st["heal"] * (seam < 0.09)
        sheet = sheet * np.where(face, 1.0, 0.6 * done * jump)
        mix = (st["tone"][st["piece"]] * done * 0.75)[:, None]
        rgb += (c["birch"] + (c["bark"] - c["birch"]) * mix) * (sheet * wood)[:, None]
        # The bass runs back along the sides like a board fed through the saw
        run = (1.1 * st["z"] + 1.4 * st["swing"]) % 1.0 < 0.18 + 0.32 * ear.rumble
        rgb += c["bark"] * (run * ~face * ~st["post"] * (0.30 + 0.55 * ear.thump) * s.drive * wood)[:, None]
        # fresh cut, still hot behind the blade
        rgb += c["dust"] * (done * (near < 0.42) * (seam < 0.16) * face * (0.5 + 0.5 * st["chat"]) * wood)[:, None]

    # --- red evening light through the hole ---------------------------------------------------
    st["swing"] += beats * 0.05
    if kick:
        st["to"] += 0.07
    st["full"] = smooth(st["full"], st["to"], dt, 0.25 * span)
    if opened > 0.02:
        lit = opened * alive * (0.35 + 0.65 * s.drive)
        level = 0.74 + 0.16 * ear.rumble + 0.16 * ear.thump
        if scene == 1:       # the sheet again, dark now, with the light coming through its seams
            jump = hop[st["piece"]]
            glow = np.clip((0.17 + 0.26 * jump - seam) * 14, 0, 1)
            shaft = glow * np.where(face, 1.0, 0.55)
        else:                # shafts of unequal width, fanning out from low down behind
            r = st["ray"] + 0.07 * np.sin(TAU * st["swing"] / 2) + 0.25 * st["full"] * (1 if scene == 0 else -1)
            fan = np.sin(TAU * 3 * r) + 0.7 * np.sin(TAU * 5 * r + 1.0)
            shaft = np.clip((fan + 0.22) * 9, 0, 1) * st["deep"]
            if scene == 2:   # the sun itself, going down across the front
                drop = 1.0 - 2.0 * ((s.since / 32) % 1.0)
                disc = np.abs(st["y"] - drop) < 0.42 + 0.12 * ear.thump
                shaft = np.where(face, np.maximum(disc * 1.0, 0.6 * shaft), shaft)
        rgb += (c["red"] + (c["sun"] - c["red"]) * st["warm"]) * (shaft * level * lit)[:, None]

        # Pieces fall down the front posts and lock: kicks on the left, snares on the right
        for n, hit in enumerate((kick, snare)):
            if hit and s.since > 0.9:
                if st["fall"][n] < 1:
                    st["pile"][n] += 1
                if st["pile"][n] >= STACK:
                    st["pile"][n] = 0
                st["fall"][n] = 0.0
            was = st["fall"][n]
            st["fall"][n] = now = was + beats * 2.4
            if was < 1 <= now:
                st["pile"][n] += 1
                st["land"][n] = 1.0
            st["land"][n] *= np.exp(-dt / (0.35 * span))
            here = st["right"] if n else ~st["right"]
            here = here & st["post"]
            slot, pile = st["slot"], st["pile"][n]
            solid = (slot < pile) & (st["gap"] > 0.09)
            newest = np.floor(slot) == pile - 1
            bright = solid * (0.50 + 0.50 * newest * st["land"][n])
            if now < 1:
                y = STACK + 0.5 + (pile - STACK - 0.5) * now * now
                bright = np.maximum(bright, 1.0 * ((slot > y) & (slot < y + 0.9)))
            bright = bright * here * np.where(face, 1.0, 0.45) * lit
            rgb *= (1 - np.clip(2 * bright, 0, 1))[:, None]
            even = (np.floor(slot).astype(int) % 2 == 0)[:, None]
            rgb += np.where(even, c["birch"], c["steel"] * 0.9) * bright[:, None]
            knock = st["land"][n] * lit * (st["y"] < -1.05) * here * face
            rgb += c["dust"] * (knock * 0.6)[:, None]

    # --- sawdust ---------------------------------------------------------------------------
    st["dust"] += beats * 0.34
    mote = (st["y"] / 2.6 * 1.7 + st["dust"] * (0.7 + 0.6 * st["lane"]) + st["lane"] * 7) % 1.0
    mote = (mote < 0.05) * (st["lane"] < 0.7) * st["post"]
    rgb += c["dust"] * (mote * (0.25 + 0.6 * st["dusty"]) * alive * (1 - 0.6 * opened) * thin)[:, None]

    # --- the drop: the shape falls out of the front ---------------------------------------------
    if s.since < 1.0:
        edge = 1.5 - 3.4 * min(1.0, s.since / 0.6) ** 1.5
        rgb *= (0.05 + 0.95 * (st["y"] > edge))[:, None]
        rgb += c["birch"] * (np.clip(1.4 - np.abs(st["y"] - edge) / 0.16, 0, 1) * face)[:, None]
    rgb *= s.light

    # --- the blade ---------------------------------------------------------------------------
    if shut > 0.05 or scene == 1:
        tooth = 0.10 + 0.10 * st["chat"]
        shift = near + 0.09 * st["side"] * st["chat"] * np.sign(since - 2)
        blade = np.clip((tooth - np.abs(shift)) * 60, 0, 1) * face * alive * s.hero_light
        rgb *= (1 - np.clip(1.5 * (near < 0.27) * face * alive, 0, 0.85))[:, None]
        rgb += c["steel"] * (blade * (0.65 + 0.35 * st["chat"]))[:, None]
        ghost = np.clip((tooth - np.abs(shift)) * 60, 0, 1) * ~face * alive * s.light
        rgb += c["blue"] * (ghost * (0.3 + 0.6 * st["chat"]))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
