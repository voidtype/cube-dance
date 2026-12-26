"""A flag that has caught something. The front face is the cloth: red and white stripes run across it, seven
rows with black between, and a blue corner of stars top left. It waves, but every hit of the bass makes a
block of rows slip sideways or skip a row, and in the builds the stars come loose and fall down the cloth
one by one. The drop yanks it taut and upside down: the blue is bottom right, stripes shunt in hard
steps against each other, the stars are jammed and jump from square to square, and the sound that growls tears a
white gash along whichever row it's in."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Illmerica", "artist": "Wolfgang Gartner", "bpm": 129, "seconds": 337}
SWATCHES = {"red": "#ff0a18", "white": "#fff4ea", "blue": "#1030ff", "star": "#dfe8ff"}
ROWS = 7


def setup(cube):
    g = Place(cube)
    # cloth: how far along the flag each light is, 0 to 1 over the front, going on round the sides
    along = np.where(g.z > 0.8, (g.x + 1) / 2, np.where(np.abs(g.x) > 0.8, 1.0 + (1 - g.z) / 2, 2.0 + (1 - np.sign(g.z) * g.x) / 2))
    along = np.where((g.z <= 0.8) & (g.x < -0.8), -(1 - g.z) / 2, along)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": g, "along": along.astype(np.float32), "wave": 0.0,
            "slip": np.zeros(ROWS), "to": np.zeros(ROWS), "skip": 0.0, "upside": 0.0, "n": 0, "falling": [], "left": 9.0,
            "gash": [], "row": 0, "jam": 0, "pulse": 0.0, "front": g.z > 0.8, "yank": 9.0,
            "stars": np.array([(a, b) for b in (0.92, 0.72, 0.52) for a in (0.03, 0.22, 0.41)], np.float32)}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, rng = st["hero"], st["at"], f.cube.rng
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["falling"], st["gash"], st["left"] = [], [], 9.0
        st["slip"][:] = st["to"][:] = 0
    alive = min(1.0, 3 * f.energy)
    drive = 1.0 if s.since < 4 else s.drive
    storm = float(np.clip(s.storm * 1.6 - 0.45, 0, 1)) if s.drops else 0.0
    scene = (s.scene + 2 * max(0, s.drops - 1)) % 4 if storm > 0.3 else 0
    if s.drop:
        st["yank"], st["jam"] = 0.0, 0
        st["slip"][:] = st["to"][:] = 0
        st["falling"] = []
    st["yank"] += beats
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-beats / 0.5)
    loose = 1 - storm

    # --- the infection: rows slip on the bass and the claps --------------------------------------
    if ear.beat and drive > 0.4:
        st["n"] += 1
        sick = 1.0 if storm > 0.3 else min(1.0, 0.25 + s.opened / 96)
        if storm > 0.3 and scene % 2 == 1:  # whole blocks against each other, like gears
            st["to"] += np.where(np.arange(ROWS) // (2 if scene == 1 else 1) % 2, 0.5, -0.5) * (1 if st["n"] % 4 else -2)
        else:
            hit = rng.random(ROWS) < 0.25 + 0.45 * sick
            st["to"] += hit * rng.choice([-0.5, 0.5, 0.25], ROWS) * sick
    if ear.snap and drive > 0.4:
        st["skip"] = 1.0 - st["skip"] if storm > 0.3 else 0.35 * (st["skip"] < 0.1)
    st["slip"] += (st["to"] - st["slip"]) * (1 - np.exp(-beats / 0.07))  # it snaps, it doesn't glide
    if drive < 0.4:
        st["to"] *= np.exp(-beats / 6)
        st["skip"] = 0.0
    st["wave"] += beats * (0.16 + 0.10 * loose)

    # --- the cloth ---------------------------------------------------------------------------------
    up, u = g.up, st["along"]
    if storm > 0.3:  # upside down: half a turn
        up, u = 1 - up, 1 - u
    ripple = (0.10 * loose + 0.012) * np.sin(TAU * (0.8 * u - st["wave"])) + 0.05 * loose * np.sin(TAU * (1.7 * u - 1.6 * st["wave"]))
    if st["yank"] < 1.5:  # the snap when it goes taut
        ripple = ripple + 0.16 * np.exp(-3 * st["yank"]) * np.sin(TAU * (2 * u - 3 * st["yank"]))
    v = (up + ripple) * ROWS + st["skip"]
    row = np.floor(v).astype(int)
    part = v - row
    way = u + st["slip"][row % ROWS]
    if storm > 0.3:  # scrolling as well, neighbours in opposite ways
        way = way + np.where(row % 2, 1, -1) * st["wave"] * (0.9 if scene != 2 else 2.2)
    # up and down the posts it's solid stripes with black between. Along a rail there's only one row to
    # see, so there the cloth is long red and white blocks. Both change places as a row slips
    block = way * 1.6
    piece = np.floor(block).astype(int)
    upright = g.post | g.corner
    red = (row + piece) % 2 == 0
    cloth = np.where(upright, part < 0.74, block - piece < 0.80)
    side = np.where(st["front"], 1.0, 0.62 if storm > 0.3 else 0.32)
    if scene == 3 and storm > 0.3:  # the bad signal: tall slices of the flag are missing, and they move
        tear = (np.floor(u * 4) + st["n"]) % 4 == 0
        side = side * ~tear
    fly = alive * (0.38 + 0.30 * drive + 0.50 * storm * (0.4 + 0.6 * st["pulse"]))
    cloth = cloth & (st["front"] | (red if storm > 0.3 else ~red & (drive > 0.4)))  # one colour only behind the front
    # --- the blue corner ------------------------------------------------------------------------------
    box = (u > -0.22) & (u < 0.52) & (up > 0.45)
    if storm > 0.3 and scene >= 1:  # it has jumped to another corner
        k = (st["n"] // 8) % 2
        box = (u > 0.48 * k - 0.22 * (1 - k)) & (u < 0.52 + 0.70 * k) & (up > 0.45)
    cloth = cloth & ~box
    rgb += c["red"] * (cloth & red).astype(np.float32)[:, None] * (fly * side)[:, None]
    rgb += c["white"] * (cloth & ~red).astype(np.float32)[:, None] * (0.80 * fly * side)[:, None]
    rgb += c["blue"] * (box * (0.45 + 0.35 * st["pulse"] * drive) * (0.35 + 0.65 * alive) * np.where(st["front"], 1.0, 0.6))[:, None]

    # --- the stars ---------------------------------------------------------------------------------------
    nine = st["stars"]
    if storm > 0.3:
        if ear.beat or ear.snap:
            st["jam"] += 1
        st["left"] = 9.0
        k = st["jam"]
        for j in range(5):  # jammed: they jump as a block from square to square of the blue
            a, b = nine[(j * 2 + 5 * k) % 9]
            a = a + (0.55 if scene >= 1 and (st["n"] // 8) % 2 else 0.0)
            spot = st["front"] & (np.abs(u - a) < 0.050) & (np.abs(up - b) < 0.055)
            rgb[spot] = c["star"] * (0.75 + 0.25 * st["pulse"])
    else:
        # a few hang on. In a breakdown or a build one lets go every two beats
        letting = (drive < 0.45 and s.calm > 4) or s.togo < 20
        if ear.beat and letting and st["left"] > 0:
            st["n"] += drive < 0.4
            if st["n"] % 2 == 0:
                st["left"] -= 1
                a, b = nine[int(st["left"]) % 9]
                st["falling"].append([float(a), float(b), 0.0])
        elif not letting:
            st["left"] = min(9.0, st["left"] + beats / 4)
        for a, b in nine[:int(st["left"])]:
            spot = st["front"] & (np.abs(u - a) < 0.045) & (np.abs(up - b) < 0.05)
            rgb[spot] = c["star"] * (0.5 + 0.5 * alive)
        for one in st["falling"]:
            one[1] -= beats * (0.10 + 0.50 * one[2])
            one[2] += beats * 0.55
            y = max(0.04, one[1])  # it runs down the nearest front post and rolls along the floor
            a = 0.02 if one[0] < 0.3 else 0.98
            tail = st["front"] & (np.abs(u - a) < 0.09) & (up > y - 0.05) & (up < y + 0.22)
            if one[1] < 0:
                a = abs(a + one[1] * (1 if a > 0.5 else -1))
                tail = st["front"] & (up < 0.12) & (np.abs(u - a) < 0.09)
            rgb[tail] = c["star"] * max(0.0, min(1.0, 2.2 + one[1])) * min(1.0, 0.3 + alive)
        st["falling"] = [o for o in st["falling"] if o[1] > -2.0]

    hush = 1.0 if s.togo > 8 or s.since < 2 else 0.35 + 0.65 * s.togo / 8
    rgb *= (1 - 0.35 * h.shine * drive) * hush * s.light

    # --- the growl: a white gash through one row ------------------------------------------------------------
    if h.note:
        st["row"] = (st["row"] + 1 + int(rng.integers(3))) % ROWS
        st["gash"] = st["gash"][-2:] + [[0.0, st["row"], 1 if rng.random() < 0.5 else -1]]
    for one in st["gash"]:
        new = one is st["gash"][-1]
        one[0] += beats * (0.4 if new and h.on else 1.0)
        if one[0] > 0.8:
            continue
        far = u if one[2] > 0 else 1 - u
        reach = 1.25 * (1 - (1 - min(1.0, one[0] / 0.45)) ** 2) + 0.12
        lit = st["front"] & (row % ROWS == one[1]) & (far < reach) & (far > reach - 0.75)
        # on the rails a row can be the whole edge, so keep the gash to its running head there
        lit &= g.post | g.corner | (far > reach - 0.40)
        b = (1 - one[0] / 0.8) ** 0.6 * (0.35 + 0.65 * drive) * alive * s.hero_light * (0.5 + 0.5 * hush)
        rgb[lit] = np.maximum(rgb[lit] * (1 - b), c["white"] * min(1.0, 1.2 * b))
    np.clip(rgb, 0, 1, out=rgb)
