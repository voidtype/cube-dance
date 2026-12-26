"""A honey badger with no sense at all. A low black dash with a white stripe down its back trundles along the front floor
rail through short tan grass and runs straight into the posts, which shake. The MC is the swarm: yellow stings hit the
frame on his words, stick there, then drop out. The badger shrugs.

Something much bigger waits: a black shadow, a great bite out of the frame. At the drop it takes a swing and the badger
goes for its ankles, and the two of them spin round the front in a snarl of tan and red, the white stripe always at the
shadow's heel. Every snare is a claw: three slashes rip across the cube, from one side and then the other. After each
fight one more corner is full of honey.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Original Nuttah 25 (Chase & Status remix)", "artist": "Uk Apache with Shy FX feat. IRAH", "bpm": 174.0, "seconds": 223}
SWATCHES = {"tan": "#d8842c", "red": "#ff1a08", "stripe": "#f4f4ff", "sting": "#ffe000", "honey": "#ff9a00"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    lane = rng.random(len(cube.runs)).astype(np.float32)[run]
    spots = rng.permutation(np.flatnonzero((z > 0.9) & (y > -0.8)))[:64]  # where stings land, on the front
    return {
        "hero": Hero("voice", 380, 1100), "score": Score(), "at": Place(cube),
        "x": x, "y": y, "z": z, "lane": lane, "turn": (np.arctan2(y, x) / (2 * np.pi) % 1.0).astype(np.float32),
        "near": np.where(z > 0.9, 1.0, np.where(z < -0.9, 0.5, 0.35)).astype(np.float32),
        "floor": (z > 0.9) & (y < -0.93), "upper": y > -1.17, "blade": ((x * 7.0 + 0.37 * z + lane * 0.5) % 1 < 0.5),
        "slash": [((x * a + y * 0.75 + 0.35 * z) / 1.25).astype(np.float32) for a in (1.0, -1.0)],
        "rough": (0.5 + 0.5 * np.sin(17 * (x + y) + 11 * z + 40 * lane)).astype(np.float32),
        "spots": cube.xyz[spots].astype(np.float32), "corner": [cube.corner[i] for i in (7, 3, 5, 1)],
        "where": 0.0, "way": 1, "bump": 9.0, "side": 1, "spin": 0.0, "claw": 9.0, "claws": 0, "stings": [], "hit": 0,
        "fight": 0.0, "pulse": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, x, y = s.ear, f.dt / s.span, st["x"], st["y"]
    if f.discontinuity:
        st["stings"].clear()
        st.update(bump=9.0, claw=9.0, fight=0.0)
    alive = min(1.0, 3 * f.energy)
    st["bump"] += beats
    st["claw"] += beats
    st["pulse"] *= np.exp(-beats / 0.5)
    if ear.beat or ear.kick:
        st["pulse"] = 1.0
    crouch = float(np.clip(1 - s.togo / 8, 0, 1)) if s.since > 8 else 0.0
    goal = max(float(np.clip((s.storm - 0.6) / 0.2, 0, 1)), 1.0 if s.since < 16 else 0.0) * (1 - crouch)
    st["fight"] += (goal - st["fight"]) * (1 - np.exp(-beats / (0.05 if goal > st["fight"] else 1.0)))
    fight, loud, pulse = st["fight"], s.drive * (1 - crouch), st["pulse"]

    # --- the grass it runs through: it bends over with the bass and flattens before a fight
    grass = 1 - fight
    if grass > 0.02:
        tall = -1.18 + (0.50 + 0.55 * ear.rumble * loud + 0.75 * pulse * loud + 0.12 * np.sin(5 * x + st["where"] * 3)) * (1 - 0.8 * crouch)
        blades = (y < tall) * np.where(np.abs(y) > 0.93, st["blade"], st["lane"] < 0.50)
        rgb += c["tan"] * (blades * st["near"] * grass * alive * (0.26 + 0.34 * loud * (0.4 + 0.6 * pulse)))[:, None]
        # the shadow waits above, only its red outline breathing on the top rail
        eye = (y > 0.93) * (np.abs(np.abs(x) - 0.62) < 0.14 + 0.22 * ear.rumble) * st["near"]
        rgb += c["red"] * (eye * grass * alive * (0.30 + 0.5 * loud * pulse))[:, None]
        # the post it ran into shakes
        if st["bump"] < 2.5:
            climb = -1.3 + 2.2 * st["bump"]
            shake = (x * st["side"] > 0.93) * np.clip((0.42 - np.abs(y - climb)) * 12, 0, 1) * np.exp(-st["bump"] / 1.6)
            rgb += c["red"] * (shake * st["near"] * grass * alive * 1.1)[:, None]

    # --- the fight: tan fur all round, with the shadow a great black bite that spins
    st["spin"] = (st["spin"] + beats * st["way"] * (-1 if f.reverse else 1) * (0.05 + 0.24 * pulse) * (0.3 + 0.7 * max(loud, fight))) % 1.0
    round_ = (st["turn"] - st["spin"]) * st["way"] % 1.0  # 0 at the heel, growing towards the fur
    if fight > 0.02:
        fur = round_ < 0.50 + 0.08 * ear.rumble
        snarl = (st["rough"] > 0.50 - 0.30 * pulse) * (st["lane"] > 0.14)
        body = fur * snarl * st["near"] * fight * alive
        hot = np.clip(1.15 - round_ * 3.2 + 0.25 * pulse, 0, 1)[:, None]
        rgb += (c["tan"] + (c["red"] - c["tan"]) * hot) * (body * (0.38 + 0.25 * ear.rumble + 0.35 * pulse))[:, None]

    # --- claws: three slashes on the snare, from one side and then the other
    if s.drop or ear.snap and st["claw"] > 0.9 and loud > 0.4:
        st["claw"] = 0.0
        st["claws"] += 1
        if s.scene % 2 and st["claws"] % 4 == 0:
            st["way"] = -st["way"]  # it gets a better grip and goes round the other way
    if st["claw"] < 2.2:
        cut = st["slash"][st["claws"] % 2]
        three = (np.abs(cut) < 0.62) & ((cut + 0.62) % 0.45 < 0.17)
        ripped = np.clip((-1.4 + 9.0 * st["claw"] + y * -1.0) * 6, 0, 1)  # torn from the top down
        cool = np.exp(-st["claw"] / 0.75)
        mark = three * ripped * alive * (0.35 + 0.65 * fight) * max(fight, loud)
        rgb *= (1 - 0.95 * mark * min(1.0, 2 * cool))[:, None]
        rgb += (c["red"] + (c["stripe"] - c["red"]) * cool**3) * (mark * cool * 1.15)[:, None]

    # --- honey, one more corner after every fight
    for i in range(min(4, s.drops)):
        rgb[st["corner"][i]] *= 0.35
        rgb[st["corner"][i]] += c["honey"] * (alive * (0.32 + 0.35 * ear.rumble))
    rgb *= s.light

    # --- the stings: each word lands one, and they drop out one after another
    if h.note and len(st["stings"]) < 9:
        for _ in range(2):
            st["hit"] += 1
            st["stings"].append([0.0, st["hit"] % 64])
    st["stings"] = [[age + beats, i] for age, i in st["stings"] if age < 4]
    for age, i in st["stings"]:
        spot = st["spots"][i]
        drop = 2.2 * max(0.0, age - 1.6) ** 2
        dart = (np.abs(x - spot[0]) < 0.17) & (np.abs(y - spot[1] + drop) < 0.17) & (st["z"] > 0.9)
        rgb[dart] = c["sting"] * (alive * s.hero_light * (1.1 if age < 0.4 else 0.75))

    # --- the badger itself, last: black legs, white stripe
    st["where"] += beats * (0.16 + 0.55 * loud * (0.4 + pulse)) * (1 - 0.7 * crouch) * st["way"]
    if abs(st["where"]) > 1.0:
        st["where"] = float(np.sign(st["where"]))
        st["side"], st["way"], st["bump"] = int(st["where"]), -st["way"], 0.0
    if fight < 0.5:
        long = np.abs(x - st["where"])
        me = (long < 0.52) & st["floor"]
        rgb[me] = 0.0
        back = me & st["upper"] & (long < 0.44)
        rgb[back] = c["stripe"] * (alive * s.hero_light * (0.85 + 0.3 * pulse))
    else:  # at its heel
        heel = np.abs((round_ + 0.5) % 1.0 - 0.5)
        rgb[(heel < 0.062) & (st["near"] > 0.45)] = 0.0
        me = (heel < 0.040) & (st["near"] > 0.45)
        rgb[me] = c["stripe"] * (alive * s.hero_light * (0.9 + 0.2 * pulse)) * st["near"][me][:, None]
