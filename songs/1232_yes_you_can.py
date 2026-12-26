"""The kick after a try. The front of the cube is the goal: two tall white posts and a crossbar, with one tan oval
waiting on the bar over striped grass. The bass is a pair of blue boots: step back, step in. The question is a
dotted arc that wavers up the left side, then the right, and never quite makes it. The answer is two yellow flags
snapping up the posts. In the drop it's yes you can: the ball sails end over end, up through the posts, over the
top and away, the goal burns solid white and both flags wave, and there's another kick every other bar."""
import numpy as np
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "Can I Kick It?", "artist": "A Tribe Called Quest", "bpm": 96.65, "seconds": 251}
SWATCHES = {"paint": "#fff6ea", "ball": "#ff7a1c", "flag": "#ffd800", "grass": "#0c9a28", "boot": "#1870ff"}


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    x, y, z = p.T
    front = z > 0.95
    post = front & (np.abs(x) > 0.95)
    bar = front & (y < -0.95)
    m = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    u, v = x / m, y / m
    # From the ball up either side to the middle of the top: 0 to 8 half-metre-ish steps
    trip = np.where(np.abs(x) >= np.abs(y), 4 + 2 * v, np.where(y < 0, 2 * np.abs(u), 8 - 2 * np.abs(u)))
    low = (y < -0.95) & ~front
    return {"hero": Hero("bass"), "score": Score(), "x": x, "y": y, "z": z, "front": front.astype(np.float32),
            "post": post, "bar": bar, "goal": (post | bar).astype(np.float32), "thin": ((post & (np.abs(x) > 1.22)) | bar & (y > -1.2)).astype(np.float32),
            "trip": trip.astype(np.float32), "left": x < 0, "low": low, "top": (y > 0.95),
            "sidetop": (y > 0.95) & (np.abs(x) > 0.95) & ~front, "tee": np.flatnonzero(bar & (np.abs(x) < 0.95)),
            "far": np.flatnonzero(~front), "face": np.flatnonzero(front), "mid": np.flatnonzero(np.abs(x) < 0.88), "boots": 0.0, "step": 0.0, "side": 1, "foot": 0.0, "fly": 99.0, "flags": 0.0, "up": 0.0, "wave": 0.0,
            "mow": 0.0, "beat": 0, "tap": 0.0, "clock": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(fly=99.0, up=0.0)
    alive, drive = min(1.0, 3 * f.energy), s.drive
    storm = float(np.clip((s.storm - 0.62) / 0.25, 0, 1)) if s.drops else 0.0
    hold = float(np.clip(s.togo / 8, 0, 1))
    dim = alive * (0.3 + 0.7 * hold)
    if s.drop:
        st["beat"], st["fly"], st["clock"] = 0, 0.0, 0.0
    elif ear.beat:
        st["beat"] += 1
        st["clock"] = 0.0
    st["clock"] = min(1.0, st["clock"] + beats)
    count = st["beat"] % 16
    now = count + st["clock"]
    asking = count < 8
    if ear.beat and not s.drop and (storm > 0.5 and count % 8 == 0 or drive > 0.5 and count == 8 and s.togo > 8):
        st["fly"] = 0.0
    st["fly"] += beats
    st["tap"] = 1.0 if ear.snap else st["tap"] * np.exp(-beats / 0.4)

    # --- striped grass, mown one stripe further with every step of the bass --------------
    if h.note:
        st["step"] = 1.0 - st["step"]
        st["side"] = -st["side"]
        st["mow"] += 1
    st["boots"] += (st["step"] - st["boots"]) * (1 - np.exp(-beats / 0.12))
    st["foot"] += (st["mow"] - st["foot"]) * (1 - np.exp(-beats / 0.25))
    stripe = np.sin(TAU * (z / 1.3 + 0.25 * st["foot"]) + 0.6) > 0
    far = st["far"]
    look = c["grass"] * (st["low"] * stripe * (0.35 + 0.55 * h.level) * dim)[far, None]
    # A band of floodlight steps back and in along the top and the back posts with it
    band = np.abs(z - (0.75 - 1.5 * st["boots"])) < 0.20
    rgb[far] = look + c["boot"] * (band * ~st["low"] * (0.25 + 0.65 * h.level) * dim)[far, None]

    # --- the goal: thin and quiet while they ask, solid when it's yes -------------------------
    yes = max(storm, (0.0 if asking else 1.0) * drive * hold)
    thump = ear.thump * drive
    solid = st["thin"] + (st["goal"] - st["thin"]) * yes * (0.25 + 0.75 * storm)
    paint = solid * (0.35 + 0.25 * thump + 0.35 * storm)
    # Kicks run up the posts as a gap in the paint
    paint *= 1 - 0.85 * ((np.abs(y + 1.0 - 2.6 * (1 - ear.thump)) < 0.16) & st["post"]) * drive
    face = st["face"]
    rgb[face] += c["paint"] * (paint * dim)[face, None]

    # --- the question: a dotted arc, left and then right --------------------------------------
    if drive > 0.2 or s.calm > 2:
        half = now % 8
        lefty = half < 4
        far = min(6.6, 2.4 * (half % 4)) + 0.25 * np.sin(TAU * now)
        dots = (np.abs((st["trip"] - 0.6 * now) % 0.8 - 0.4) < 0.23) & (st["trip"] < far) & (st["left"] == lefty)
        ask = (1.0 if asking or storm > 0.5 else 0.5) * (1 - 0.4 * storm)
        fade = 0.45 + 0.55 * np.clip(1 - (far - st["trip"]) / 5, 0, 1)
        on = dots * st["front"] * ask
        rgb[face] = rgb[face] * (1 - 0.75 * on)[face, None] + c["ball"] * (on * fade * 0.95 * dim)[face, None]

    # --- the answer: two yellow flags snap up ----------------------------------------------------
    wants = (not asking and count % 4 != 3 or storm > 0.5 and count % 4 != 3) and drive > 0.3 and hold > 0.9
    if s.drop:
        st["up"] = 0.3
    st["up"] += ((1.0 if wants else 0.0) - st["up"]) * (1 - np.exp(-beats / (0.12 if wants else 0.25)))
    st["wave"] += beats
    if st["up"] > 0.02:
        # Cloth hangs from the top half of each post and flies back along the side
        cloth = (st["post"] & (y > 1.35 - 1.35 * st["up"])) | (st["sidetop"] & (z > 1.0 - (0.8 + 1.0 * storm) * st["up"]))
        fold = 0.55 + 0.45 * np.sin(TAU * (0.7 * z + 0.5 * y + 0.5 * st["wave"]) + (x > 0) * 1.5)
        flag = cloth * (0.35 + 0.65 * fold) * min(1.0, 1.6 * st["up"])
        at = np.flatnonzero(cloth)
        rgb[at] = rgb[at] * (1 - 0.95 * min(1.0, 1.6 * st["up"])) + c["flag"] * (flag[at] * (0.7 + 0.4 * st["tap"] + 0.15 * storm) * dim)[:, None]

    # --- boots either side of the ball -----------------------------------------------------------
    tee = st["tee"]
    tx, ty = x[tee], y[tee]
    rgb[tee] *= (np.abs(tx) > 0.95)[:, None]  # the ball has the middle of the bar to itself
    place = st["side"] * (0.82 - 0.22 * st["boots"])
    boot = np.clip((0.17 - np.abs(tx - place)) * 20, 0, 1) * (0.5 + 0.7 * h.level)
    rgb[tee] += c["boot"] * (boot * dim)[:, None]
    rgb *= s.light

    # --- the ball ---------------------------------------------------------------------------------
    fly, glow = st["fly"], alive * s.hero_light
    if fly < 3.2:
        # Up between the posts, over the top rail and away to the back, end over end
        rise = min(1.0, fly / 0.8)
        at_y = -1.2 + 2.5 * rise
        at_z = 1.2 - 2.5 * np.clip((fly - 0.9) / 1.6, 0, 1)
        spin = np.abs(np.cos(np.pi * fly * 1.25))
        wide, tall = 0.42 + 0.45 * spin, 0.42 + 0.45 * (1 - spin)
        mid = st["mid"]
        d = np.square(x[mid] / wide) + np.square((y[mid] - at_y) / tall) + np.square((z[mid] - at_z) / 0.55)
        ball = np.clip((1 - d) * 8, 0, 1)
        lace = ball * (np.abs(x[mid]) < 0.05)
        rgb[mid] *= (1 - ball)[:, None]
        rgb[mid] += (c["ball"] * (ball - lace)[:, None] + c["paint"] * lace[:, None]) * (1.15 * glow)
        # The air it pushes aside: an oval that opens across the posts, turning as the ball turns
        size = 0.25 + 1.15 * fly
        turn = np.pi * 0.6 * fly
        fx, fy = x[face], y[face] - at_y * 0.4
        a, b = fx * np.cos(turn) + fy * np.sin(turn), fy * np.cos(turn) - fx * np.sin(turn)
        oval = np.abs(np.hypot(a / 1.35, b / 0.9) - size)
        air = np.clip(1.5 - oval / 0.10, 0, 1) * np.clip(1 - fly / 2.6, 0, 1)
        rgb[face] += c["ball"] * (air * glow * (0.4 + 0.6 * storm))[:, None]
    back = np.clip((fly - 2.6) * 2, 0, 1)  # someone always throws it back
    if back > 0:
        rock = 0.10 * np.sin(TAU * now / 4) + 0.05 * st["tap"]
        d = np.square((tx - rock) / (0.46 + 0.05 * thump)) + np.square((ty + 1.12) / 0.42)
        oval = np.clip((1 - d) * 7, 0, 1) * back
        lace = oval * (np.abs(tx - rock) < 0.045)
        rgb[tee] += (c["ball"] * (oval - lace)[:, None] + c["paint"] * lace[:, None]) * (glow * (0.7 + 0.35 * thump))
