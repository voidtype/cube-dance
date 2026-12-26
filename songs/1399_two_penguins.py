"""A penguin brings a present. A round black and white shape waddles along the front floor with one rose-pink
pebble in the black of its belly, rocking on every piano chord, past grey pebbles it turns down.
At the drop the pebble is set down and lights. Two white necks with gold throats shoot up the front posts on the
kick, and the singer makes their heads lean in along the top until they meet. Pink pebbles hop on the snare and
pile up round the floor. In the second drop a whole colony joins in and the pile climbs the posts."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "My Love - Sigma Remix", "artist": "Route 94, Jess Glynne, Sigma", "bpm": 175, "seconds": 270}
SWATCHES = {"snow": "#e9f4ff", "rose": "#ff2f6e", "gold": "#ffa310", "ice": "#1d49b8", "grey": "#4c5a70"}
KNOBS = {"pebbles": Knob(1.0, 0.2, 1.4)}
PADS = {"kiss": Pad("hold", "rose"), "stamp": Pad("fire", "gold")}


def block(d, half, soft=0.02):
    return np.clip((half - np.abs(d)) / soft + 0.5, 0, 1)


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Round the square, 0-4: the front is 0-1 from left to right, then right, back, left
    side = np.argmax(np.stack((z, x, -z, -x)), axis=0)
    u = np.choose(side, ((x + 1) / 2, 1 + (1 - z) / 2, 2 + (1 - x) / 2, 3 + (z + 1) / 2)).astype(np.float32)
    h = ((y + 1) / 2).astype(np.float32)
    cell = np.floor(u * 7)
    return {
        "piano": Hero("stab", 300, 1600), "voice": Hero("voice", 300, 1300), "score": Score(),
        "u": u, "h": h, "x": x.astype(np.float32), "front": (z > 0.6).astype(np.float32),
        "floor": (h < 0.16).astype(np.float32), "roof": (h > 0.84).astype(np.float32),
        "post": ((np.abs(x) > 0.68) & (np.abs(z) > 0.68)).astype(np.float32),
        "shaft": ((np.abs(x) > 0.68) & (np.abs(z) > 0.68) & (np.abs(y) < 0.7)).astype(np.float32),
        "bar": ((np.floor(h * 9) % 3 == 1) * (z > 0)).astype(np.float32),
        "left": x < 0, "back": z < 0,
        # seven pebbles a side, and how soon each arrives: from the front middle outwards and round
        "pebble": block(u * 7 % 1 - 0.5, 0.33, 0.08), "odd": (cell % 2).astype(np.float32),
        "when": (np.abs((cell + 0.5) / 7 - 0.5 - 4 * ((cell + 0.5) / 7 > 2.5)) / 2).astype(np.float32),
        "row": block(h * 9 % 1 - 0.5, 0.33, 0.1), "level": (np.floor(h * 9) / 9).astype(np.float32),
        "walk": 0.5, "way": 1.0, "step": 0.0, "lean": 0.0, "rock": 1.0, "foot": 0, "stamp": 0.0, "hop": 0.0,
        "meet": 0.0, "pile": 0.0, "spark": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    piano, voice = st["piano"], st["voice"]
    s = st["score"].follow(f, piano)
    ear, u, h = s.ear, st["u"], st["h"]
    voice.hear(f.audio, ear, f.dt, s.span)
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(pile=0.0, meet=0.0, step=0.0)
    alive = min(1.0, 3 * f.energy)
    drive = s.drive * alive
    storm = float(np.clip((s.storm - 0.62) / 0.25, 0, 1)) * alive  # only the chorus, not a busy verse
    hold = float(np.clip(s.togo / 14, 0.25, 1)) if s.since > 4 else 1.0  # crouch before the drop

    # --- what the sounds do
    stamp = ear.kick or s.drop or f.pad["stamp"].pressed
    st["stamp"] = 1.0 if stamp else st["stamp"] * np.exp(-beats / 0.7)
    st["hop"] = 1.0 if ear.snap else st["hop"] * np.exp(-beats / 0.6)
    st["foot"] += int(stamp)
    if piano.note:
        st["rock"] = -st["rock"]
        st["step"] = 1.0
    st["step"] *= np.exp(-beats / 0.9)
    st["lean"] += (st["rock"] * (0.4 + 0.6 * piano.level) - st["lean"]) * (1 - np.exp(-beats / 0.35))
    st["spark"] = 1.0 if voice.note else st["spark"] * np.exp(-beats / 1.2)
    kiss = 1.0 if f.pad["kiss"].held else voice.level * (0.5 + 0.5 * voice.shine)
    st["meet"] += (kiss - st["meet"]) * (1 - np.exp(-beats / (0.5 if kiss > st["meet"] else 1.2)))
    if s.drop:
        st["pile"] = 0.0
    st["pile"] = min(1.0, st["pile"] + beats / 28 * storm) if storm > 0.3 else st["pile"] * np.exp(-beats / 6)
    # it walks up and down the front, a little hurry on every chord
    st["walk"] += st["way"] * beats * (0.035 + 0.09 * st["step"] + 0.03 * drive) * alive
    if not 0.2 < st["walk"] < 0.8:
        st["way"] = 1.0 if st["walk"] < 0.5 else -1.0
        st["walk"] = float(np.clip(st["walk"], 0.2, 0.8))

    white = np.zeros(f.cube.n, np.float32)
    pink, gold, ice = white.copy(), white.copy(), white.copy()

    # --- the walk: one penguin, or one on each side while the drums play
    waddle = 1 - storm
    second = s.drops >= 2
    colony = storm * (s.scene % 4 == 1 or second and s.scene % 4 == 3)
    walk = max(waddle, colony)
    if walk > 0.01:
        many = colony > 0.3 or drive > 0.5
        apart = 1 if colony > 0.3 else 2  # a whole colony, or one and its mate behind
        middle = st["walk"] + 0.07 * st["lean"]
        d = (u - middle + apart / 2) % apart - apart / 2 if many else (u - middle + 2) % 4 - 2
        near = np.where(st["back"], 0.55, 1.0)
        low = d - 0.5 * st["lean"] * (h - 0.05)  # the body tips over its feet
        fat = 0.30 * hold ** 0.5 * (1 + 0.12 * st["step"])
        round_ = np.sqrt(np.square(low / fat) + np.square((h - 0.16) / 0.40))
        body = np.clip((1 - round_) * 14 + 0.5, 0, 1)
        belly = block(low, 0.13 * hold, 0.015)
        white += body * (1 - belly) * walk * near * (0.65 + 0.35 * st["step"])
        pink += block(low, 0.075) * st["floor"] * walk * (0.75 + 0.6 * voice.level)
        head = d + 0.10 * st["lean"]
        white += block(head, 0.12 * hold) * st["roof"] * walk * near * 0.8
        gold += block(head - 0.17 * st["way"], 0.045) * st["roof"] * walk * near
        # the grey pebbles it walks past, and the cold posts of the sheet of ice
        ice += st["pebble"] * st["floor"] * st["front"] * (1 - body) * st["odd"] * (np.abs(d) > 0.2) * walk * 0.5
        ice += st["shaft"] * st["row"] * st["bar"] * walk * (0.35 + 0.4 * piano.level) * hold
        # with a beat: feet slap the posts left and right, flippers beat above
        feet = np.where(st["left"] ^ st["back"], st["foot"] % 2 == 0, st["foot"] % 2 == 1)
        gold += st["shaft"] * (h < 0.16 + 0.42 * st["stamp"]) * feet * drive * st["stamp"] * walk * hold
        white += st["shaft"] * st["front"] * (h > 1 - 0.40 * st["hop"]) * drive * st["hop"] * walk * hold

    # --- the pair, and the pile of presents
    if storm > 0.02:
        pair = storm * (1 - colony)
        sway = 0.16 * np.sin(np.pi * ear.beats / 2) if s.scene % 4 == 2 else 0.0
        tall = 0.66 + 0.38 * st["stamp"] + np.where(st["left"], sway, -sway)
        neck = st["post"] * np.clip((tall - h) * 25, 0, 1)
        shown = np.where(st["back"], 0.55 * (feet_turn(st, ear) if not second else 1.0), 1.0)
        throat = block(h - tall + 0.16, 0.10, 0.03) * st["post"]
        collar = block(h - tall + 0.31, 0.045, 0.02) * st["post"]
        white += neck * (1 - throat) * (1 - collar) * shown * pair * (0.62 + 0.38 * st["stamp"])
        gold += throat * shown * pair
        # heads lean in along the top until they touch
        edge = 1 - np.abs(st["x"])  # 0 at a post, 1 in the middle
        reach = 0.14 + 0.86 * st["meet"]
        lean = st["roof"] * st["front"] * np.clip((reach - edge) * 20, 0, 1)
        beak = lean * (edge > reach - 0.14)
        white += (lean - beak) * pair * 0.8 * s.hero_light
        gold += beak * pair * 1.1 * s.hero_light
        pink += st["roof"] * st["front"] * (edge > 0.76) * np.clip(st["meet"] * 5 - 3.6, 0, 1) * pair * 1.4
        # presents pile up: from the front middle round the floor, then up the posts
        here = np.clip((st["pile"] * 1.25 + 0.16 - st["when"]) * 12, 0, 1)
        jump = np.abs(st["odd"] - (st["foot"] % 2)) * st["hop"]
        ring = st["pebble"] * st["floor"] * here * (0.45 + 0.35 * ear.rumble + 0.6 * jump) * np.maximum(st["front"], st["odd"])
        pink += ring * storm
        # tossed up on the snare
        pink += st["pebble"] * st["roof"] * here * st["hop"] * storm * st["front"] * 0.8
        if second or s.scene % 4 >= 2:
            top = 0.12 + (0.5 if second else 0.3) * st["pile"] + 0.12 * st["hop"]
            heap = st["post"] * st["row"] * (st["level"] < top) * (h > 0.14)
            white *= 1 - heap * storm
            gold *= 1 - heap * storm
            pink += heap * storm * (0.6 + 0.5 * ear.rumble)
        # the first one, set down between them
        first = block(u - 0.5, 0.075 + 0.05 * st["spark"]) * st["floor"]
        pink *= 1 - 0.6 * block(u - 0.5, 0.2) * st["floor"]
        pink += first * storm * 1.2
        white += first * storm * 0.5 * st["spark"]

    pink *= f.knob["pebbles"]
    quiet = alive * (0.55 + 0.45 * hold) * (0.75 + 0.25 * min(1.0, storm * 2))
    for name, light in (("snow", white), ("rose", pink), ("gold", gold), ("ice", ice)):
        rgb += c[name] * (np.minimum(light, 1.5) * quiet)[:, None]
    rgb *= max(s.light, 0.0)
    if s.light < 0.98:  # the pebble is the last thing you see
        last = block(u - st["walk"], 0.075) * st["floor"] * (1 - s.light) * s.hero_light * alive
        rgb += c["rose"] * last[:, None]
    f.light("kiss", c["rose"], 0.3 + 0.7 * st["meet"])
    f.light("stamp", c["gold"], 0.3 + 0.7 * st["stamp"])


def feet_turn(st, ear):
    """The two behind take turns."""
    return np.where(st["left"], ear.beats % 4 < 2, ear.beats % 4 >= 2)
