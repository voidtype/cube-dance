"""An unbalanced washing machine that has fallen for one red sock. A round porthole of soapy pearl
turns on the front face, its corners dark, and a scarlet lump climbs one side, flops over and climbs
again, lurching at each word she sings. As the spin winds up the circle is dragged off centre, wider
each turn. At the drop the porthole is gone: the white cabinet breaks loose and walks, swivelling on
one foot after another, with the sock squashed on the glass as a big scarlet grin with two bright aqua eyes that
widen with the voice. Every eight bars it goes into the spin, bands twisting down the whole drum with
the sock flung out in a streak. Later drops walk the grin round to the other sides, in rising suds.
When the beat leaves, the water just slops from side to side and the sock floats on it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Crazy Love", "artist": "MJ Cole", "bpm": 132.0, "seconds": 278}
SWATCHES = {"pearl": "#dfe8ff", "lilac": "#a884ff", "aqua": "#4fd8e8", "sock": "#ff1208", "white": "#fff6ea"}
TAU = 2 * np.pi
FEET = ((1.3, 1.3), (-1.3, 1.3), (-1.3, -1.3), (1.3, -1.3))  # x and z, in walking order


def setup(cube):
    p = np.array(cube.xyz, np.float32)
    x, y, z = p.T
    sides = []  # the four faces the grin can be on: its lights, how far across, and how high
    for out, over in ((z, x), (x, -z), (-z, -x), (-x, z)):
        i = np.flatnonzero(out > 1.17)
        sides.append((i, over[i], y[i]))
    front = sides[0][0]
    rng = cube.rng
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": Place(cube), "p": p, "sides": sides,
            "front": front, "turn": (np.arctan2(x, -y) / TAU % 1.0).astype(np.float32),  # 0 at the bottom, a quarter at the right
            "fizz": rng.random(cube.n).astype(np.float32),
            "spin": 0.0, "wind": 0.0, "lump": 0.05, "fall": 0.0, "push": 0.0, "splash": 0.0, "slop": 0.0,
            "foot": 0, "step": 9.0, "mouth": 0.0, "suds": 0.0, "since": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(wind=0.0, lump=0.05, fall=0.0, push=0.0, splash=0.0, step=9.0, suds=0.0)

    raging = s.storm > 0.7 and s.drops > 0
    walking = raging and s.scene % 2 == 0
    calm = 1 - s.drive

    # --- how far out of balance it is
    if s.drop:
        st["wind"] = 0.0
    st["wind"] = min(1.0, st["wind"] + beats / 80 * s.drive) if not raging else st["wind"] * np.exp(-beats / 4)
    wind = max(st["wind"], 0.8 * ear.lift)
    speed = 0.03 + 0.05 * s.drive + 0.12 * wind * s.drive + 0.12 * raging
    st["spin"] += way * beats * speed
    drag = (0.03 + 0.42 * wind**1.5) * (1 - 0.7 * calm)
    lean = st["spin"] * TAU * 1.5
    cx, cy = drag * np.sin(lean), -drag * np.cos(lean)

    # --- the sock: carried up the right side, then it flops over the top and lands
    if h.note:
        st["push"] += 0.07
    take = st["push"] * (1 - np.exp(-beats / 0.12))
    st["push"] -= take
    if st["lump"] > 0.56:
        st["fall"] += 0.9 * beats
        st["lump"] += st["fall"] * beats + take * 0.3
    else:
        st["lump"] += (0.03 + 0.09 * s.drive + 0.10 * wind) * beats + take
    if st["lump"] >= 1.0:
        st.update(lump=st["lump"] - 1.0, fall=0.0, splash=1.0)
    st["splash"] *= np.exp(-beats / 0.45)
    st["mouth"] += (max(h.level, 0.25 * h.shine) - st["mouth"]) * (1 - np.exp(-dt / (0.03 if h.level > st["mouth"] else 0.14)))

    x, y, z = st["p"].T
    i = st["front"]
    turn = st["turn"]

    def soap(where, much):
        """Pearl that slides through lilac and aqua like a bubble."""
        a = 0.5 + 0.5 * np.sin(TAU * (2 * turn[where] - 0.7 * st["spin"]) + 1.7 * y[where])
        b = 0.5 + 0.5 * np.sin(TAU * (3 * turn[where] + 0.4 * st["spin"]) + 2.0)
        tint = c["pearl"] + (c["lilac"] - c["pearl"]) * (0.75 * a * a)[:, None]
        tint = tint + (c["aqua"] - tint) * (0.65 * b * b)[:, None]
        return tint * much[:, None]

    # --- the porthole
    if not raging:
        far = np.hypot(x[i] - cx, y[i] - cy)
        glass = inside(far - 1.60, 0.03)
        bands = (4 * turn[i] - 4 * st["spin"] + 0.10 * np.sin(6 * far)) % 1.0
        bands = np.clip((0.42 - np.abs(bands - 0.42)) * 14, 0, 1)
        filled = np.clip(s.opened / 24 - 0.3, 0, 1) if not s.drops else 1.0
        much = glass * bands * (0.34 + 0.40 * ear.rumble) * filled * max(s.drive, 0.25)
        much += skin(far - 1.60, 0.12) * (0.55 + 0.45 * ear.thump * s.drive)
        rgb[i] += soap(i, much * alive)
        # the water, when the machine rests
        if calm > 0.05:
            st["slop"] += way * beats / 8
            top = -0.45 + 0.42 * np.sin(TAU * st["slop"]) * x[i] / 1.3
            deep = top - y[i]
            rgb[i] += c["aqua"] * ((inside(-deep) * 0.16 + skin(deep, 0.09) * 0.8) * calm * alive)[:, None]
        # a splash each time it lands
        wide = 1.5 * (1 - st["splash"])
        low = (y[i] < -1.15) * skin(np.abs(x[i]) - wide, 0.16)
        rgb[i] += c["pearl"] * (low * st["splash"] * alive)[:, None]

    # --- the spin: bands twist down the whole drum
    elif not walking:
        many = 3 if s.drops % 2 else 4
        twist = 0.10 * z * (1 if s.drops % 2 else -1)
        bands = (many * (turn + twist - 1.1 * st["spin"])) % 1.0
        much = np.clip((0.17 - np.abs(bands - 0.2)) * 16, 0, 1) * (0.42 + 0.35 * ear.thump)
        rgb += soap(slice(None), much * alive)

    # --- it walks: the cabinet swivels on one foot, and is only lit where it still meets the frame
    if s.drop:
        st["step"], st["foot"] = 0.0, 0
    elif ear.beat:
        st["step"], st["foot"] = 0.0, st["foot"] + 1
    st["step"] += beats
    face = 0
    if s.drops >= 2:
        face = (int(s.since) // 16) % 4
    if walking:
        fx, fz = FEET[st["foot"] % 4]
        side = 1 if st["foot"] % 2 else -1
        yaw = side * (0.07 + 0.30 * min(1.0, st["step"]) ** 1.3)
        a, b = np.cos(yaw), np.sin(yaw)
        dx, dz = x - fx, z - fz
        off = np.stack((np.abs(np.abs(a * dx - b * dz + fx) - 1.3), np.abs(np.abs(y - 0.05 * min(1.0, st["step"])) - 1.3),
                        np.abs(np.abs(b * dx + a * dz + fz) - 1.3)))
        off.partition(1, axis=0)
        box = inside(off[1] - 0.12, 0.03)
        rgb += c["white"] * (box * (0.45 + 0.55 * np.exp(-st["step"] / 0.5)) * alive)[:, None]
        foot = np.hypot(np.hypot(dx, dz), y + 1.3)
        rgb += c["white"] * (inside(foot - 0.45) * np.exp(-st["step"] / 0.3) * alive)[:, None]

    # --- suds climb the back of it in the later drops
    st["suds"] += ((0.9 if raging and s.drops >= 2 else 0.0) - st["suds"]) * (1 - np.exp(-beats / 12))
    if st["suds"] > 0.03:
        height = -1.3 + 2.0 * st["suds"]
        blob = np.sin(5.1 * x + 2.2 * z + TAU * st["spin"]) * np.sin(4.3 * z - 5.7 * y + 9 * st["spin"])
        foam = (y < height) * (blob > 0.55) * (0.35 + 0.65 * st["fizz"])
        rgb += c["aqua"] * (foam * 0.38 * alive)[:, None]

    hush = 1 - 0.45 * h.shine
    rgb *= hush * s.light

    # --- the sock itself, always on top
    show = alive * s.hero_light
    if walking:
        j, over, up = st["sides"][face]
        m = st["mouth"]
        grin = (up < -1.12) | (np.abs(over) > 1.12) & (up < -0.95 + 0.85 * m)
        eyes = (up > 1.12) & (np.abs(np.abs(over) - 0.62) < 0.13 + 0.17 * m)
        rgb[j] *= (1 - 0.92 * (grin | eyes))[:, None]
        rgb[j] += c["sock"] * (grin * (0.75 + 0.35 * m) * show)[:, None] + c["aqua"] * (1.25 * eyes * show)[:, None]
    else:
        flung = raging
        j = np.arange(len(x)) if flung else i
        behind = (st["lump"] - turn[j] + 0.5) % 1.0 - 0.5
        if flung:
            behind = (1.6 * st["spin"] - turn[j] - 0.10 * z[j] * (1 if s.drops % 2 else -1)) % 1.0
            lump = np.clip(behind * 40, 0, 1) * np.clip((0.20 + 0.10 * st["mouth"] - behind) * 40, 0, 1)
        else:
            lump = np.clip((0.060 + 0.035 * st["mouth"] - np.abs(behind)) * 60, 0, 1)
        rgb[j] *= (1 - 0.95 * lump)[:, None]
        rgb[j] += c["sock"] * (lump * (0.65 + 0.5 * st["mouth"]) * show)[:, None]
