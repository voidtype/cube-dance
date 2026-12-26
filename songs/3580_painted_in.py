"""A man paints himself into a corner. The frame starts as bare honey boards and a fat roller of wet
cobalt closes in on the front right corner, stroke by stroke, until only a warm patch is left. The room goes black for a breath. Then he
shrugs and rolls himself too: a man-shaped piece of the wall, two post-high blue-white legs and nothing else, walks
out through the front, a step a beat. Every boot that lands leaves a honey shoeprint, the only warm thing in a blue room.

The piano riff throws dabs of nearly white blue on the front square, high notes high. The kick shoves the
roller, or plants a boot. The snare spatters paint, or swings the shoulders. After each walk new boards
are laid and he starts again. The second walk has a neighbour stamping on the other leg behind him, the
third takes longer strides.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Blue (Da Ba Dee)", "artist": "Eiffel 65", "bpm": 127.99, "seconds": 281}
SWATCHES = {"cobalt": "#0a2cff", "wet": "#2f74ff", "powder": "#b4dcff", "honey": "#ff9a1f", "man": "#eef6ff"}
HALF = 32  # beats of painting, then as many of walking


def setup(cube):
    at = Place(cube)
    left = np.sqrt((at.x - 1) ** 2 + (at.y + 1) ** 2 + (at.z - 1) ** 2).astype(np.float32)
    along = np.where(np.abs(at.y) > 0.9, at.x + at.z, at.y)
    front = at.z > 0.7
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "at": at,
            "left": left, "board": ((along * 1.45 + 0.37 * at.edge) % 1.0 < 0.30).astype(np.float32) * np.where(at.z > 0.7, 1.0, 0.0).astype(np.float32),
            "front": front, "legs": [front & (at.x < -0.7), front & (at.x > 0.7)],
            "back_legs": [(at.z < -0.7) & (at.x < -0.7), (at.z < -0.7) & (at.x > 0.7)],
            "top": (at.y > 0.7) & front, "floor": (at.y < -0.7) & front,
            "clock": 0.0, "start": 0.0, "walks": 0, "was": False, "power": 0.6, "usual": 0.6, "quiet": 24.0,
            "dabs": [], "spat": 0.0, "spot": 0, "prints": np.zeros(2), "arm": 0.0, "count": 0,
            "hole": 0.0, "dark": 0.0, "freed": False,
            "wall": np.where(front, 1.0, np.where(at.z > -0.7, 0.45, 0.0)).astype(np.float32)}


def hard(v, soft=0.05):
    return np.clip(0.5 + v / soft, 0, 1)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, a = s.ear, f.audio
    if f.discontinuity:
        st["dabs"].clear()
        st.update(clock=0.0, start=0.0, walks=0, was=False, power=0.6, usual=0.6, quiet=24.0, hole=0.0, dark=0.0, freed=False)
    beats = dt / s.span
    st["clock"] += beats
    if a.bpm:  # stay on the music's beat without ever jumping
        st["clock"] += (((a.beat - st["clock"] + 0.5) % 1.0) - 0.5) * min(1.0, 6 * dt)
    clock = st["clock"]

    # How heavy the song is now, against its own loudest
    weight = ear._loud / ear._full if ear._full > 1e-3 else 0.0
    st["power"] += (np.clip((weight - 0.42) / 0.45, 0, 1) - st["power"]) * (1 - np.exp(-beats / 0.6))
    st["usual"] += (st["power"] - st["usual"]) * (1 - np.exp(-beats / 9))
    power = float(st["power"])
    alive = min(1.0, 4 * f.energy)
    st["quiet"] += beats
    # A lull longer than a fill, and then the weight comes back: he walks out
    out = weight > 0.76 and st["hole"] > 1.5
    if weight < 0.70:
        st["hole"] += dt
    elif weight > 0.76:
        st["hole"] = 0.0
    if (out or s.drop) and st["quiet"] > 16:
        st["start"], st["quiet"] = np.floor(clock) - HALF, 0.0
        st["dark"], st["freed"] = 0.0, True
    thin = st["hole"] > 0.6 and weight < 0.52 or st["hole"] > 2.0 and ear.air < 0.09
    st["dark"] += (thin - st["dark"]) * (1 - np.exp(-dt / (0.06 if thin else 0.8)))
    # He only paints until the first drop, unless it's a long time coming
    turn = (clock - st["start"]) % (2 * HALF if st["freed"] or clock > 160 else HALF)
    walking = turn >= HALF and power > 0.25
    if walking and not st["was"]:
        st["walks"] += 1
        st["count"] = 0
    st["was"] = walking
    glow = alive * (0.35 + 0.65 * power) * (0.6 if st["hole"] > 2 else 1.0)

    st["spat"] *= np.exp(-beats / 0.45)
    st["arm"] *= np.exp(-beats / 0.6)
    st["prints"] *= np.exp(-beats / 1.3)
    if ear.snap:
        st["spat"], st["arm"] = 1.0, 1.0
        st["spot"] = (st["spot"] + 1) % 7

    # One layer of light per colour, mixed once at the end
    cobalt, wet, powder, honey, man = lay = np.zeros((5, g.n), np.float32)
    if not walking:
        # One stroke every two beats: shove, then ease back over the wet
        step = min(turn, HALF - 0.01) / 2
        push = 1 - (1 - min(1.0, step % 1.0 * 1.6)) ** 3
        edge = 3.35 - (int(step) + push) * (2.75 / (HALF / 2))
        d = st["left"] - edge  # behind the roller is positive
        boards = st["board"] * hard(-d) * (0.34 + 0.16 * ear.rumble)
        honey += boards * glow
        behind = np.clip(d, 0, None)
        coat = hard(d) * (0.60 * np.exp(-behind / 0.10) + 0.10 * (g.lane < 0.25))  # it dries dark
        cobalt += coat * glow * (0.8 + 0.4 * ear.thump)
        roller = hard(0.22 - np.abs(d - 0.1 - 0.35 * np.sin(np.pi * (step % 1.0))))
        cobalt *= st["wall"]
        fat = roller * st["wall"] * glow * (0.75 + 0.45 * ear.thump)
        wet += fat * (1 - 0.55 * ear.thump)
        powder += fat * (0.55 * ear.thump)
        # Spatter ahead of the roller
        if st["spat"] > 0.03:
            specks = ((g.lane * 7).astype(int) == st["spot"]) & (d < 0.9)
            lay *= 1 - st["spat"] * specks
            wet += specks * (st["spat"] * glow)
    else:
        n = (st["walks"] - 1) % 3
        long = 2.0 if n == 2 else 1.0  # beats to a step
        pace = (clock - st["start"]) / long
        side, part = int(pace) % 2, pace % 1.0
        up = np.sin(np.pi * min(1.0, part / 0.86)) * (1.35 if n == 2 else 1.0)
        if int(pace) != st["count"]:
            st["count"] = int(pace)
            st["prints"][1 - side] = 1.0  # the foot that was in the air has landed
        # The room, freshly rolled: broad strokes sliding down the sides and the back
        stroke = (g.y * 0.75 + 0.5 * (g.x - g.z) + pace * long * 0.25) % 1.0 < 0.13
        here = turn - HALF  # first there's only him, then the room comes back
        cobalt += stroke * (0.55 * (0.7 + 0.6 * ear.thump) * min(1.0, max(0.0, here - 8))) * ~st["front"] * glow
        for legs, lead, shade in ((st["legs"], side, 1.0), (st["back_legs"], 1 - side, 0.75 if n == 1 and here > 8 else 0.0)):
            if not shade:
                continue
            for i, leg in enumerate(legs):
                foot = -1.05 + ((up if n == 2 else 1.15 * up) if i == lead else 0.0)
                y = g.y - foot
                cobalt *= ~leg
                man += leg * hard(y) * (shade * alive)
        # Toes on the bottom rail, pointing inwards while the boot is down
        for i, way in enumerate((-1, 1)):
            toe = st["floor"] & (g.x * way > 0.30) & (g.x * way < 0.86)
            if i != side:
                powder += toe * (0.85 * glow)
            print_ = st["floor"] & (g.x * way > -0.02)
            if i == side:
                honey += print_ * (0.9 * st["prints"][i] * glow)
        # Shoulders roll towards the leg that carries him, and the snare throws them
        lean = (0.30 if side == 0 else -0.30) * np.sin(np.pi * part) * (1 + 0.5 * st["arm"])
        body = st["top"] & (np.abs(g.x - lean) < 0.68 + 0.2 * st["arm"])
        come = min(1.0, max(0.0, here - 8))
        wet += body * (0.75 * glow * come)
        powder += body * (0.5 * st["arm"] * glow * come)
        arm = (g.y > 0.7) & (g.z < 0.7) & (g.z > -0.2) & (np.abs(g.x) > 0.7) & ((g.x > 0) == (side == 0))
        wet += arm * (0.7 * glow * come)
        # The last warm speck goes blue: one ring of wet paint runs out from it as he steps off
        gone = (turn - HALF) / 2.5
        if gone < 1.4:
            wet += hard(0.24 - np.abs(st["left"] - 2.6 * gone)) * ((1 - gone / 1.4) * glow * (st["quiet"] > 6))
    rgb += lay.T @ np.stack([c["cobalt"], c["wet"], c["powder"], c["honey"], c["man"]])
    rgb *= s.light * (1 - (0.0 if walking else 0.25) * h.shine) * (1 - st["dark"])

    # --- the riff: dabs on the front square, high notes high -------------------------
    if h.note:
        way = -1 if len(st["dabs"]) and st["dabs"][-1][1] > 0 else 1
        high = float(np.clip(h.pitch * 1.7 - 0.35, 0, 1))
        st["dabs"] = st["dabs"][-4:] + [[0.0, way * (0.95 if 0.12 < high < 0.88 else 0.45), 2 * high - 1]]
    for dab in st["dabs"]:
        dab[0] += beats
        fade = np.exp(-dab[0] / 0.55)
        if fade > 0.03:
            near = np.maximum(np.abs(g.x - dab[1]), np.abs(g.y - dab[2]))
            spot = st["front"] & (near < 0.17 + 0.12 * min(1.0, 4 * dab[0]))
            rgb[spot] = rgb[spot] * (1 - fade) + (c["powder"] * 1.15) * (fade * alive * s.hero_light * (0.5 + 0.5 * power) * (1 - st["dark"]) * (0.0 if walking and st["quiet"] < 8 else 1.0))
