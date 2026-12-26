"""The palm-wine climber at first light. The two front posts are palm trunks, ringed in amber against drifting bars
of rose cloud. A small coral figure goes up like an inchworm: the gold rope hitches higher, he leans back, then his
feet step up after it. The big voice lives in the crown, always one hitch above him, and every line she sings pushes
the green fronds further out along the top. Below, the village is a few green dots on the ground.

Quiet parts: one climber, one trunk, a lot of sky. When the beat plays the second palm gets its own climber and they
go up in turn, and the village jumps with the kick.
Drop: they've reached her. The whole top ring opens into gold-green fronds that hang down and shake with the claps,
the gourds tip, and white wine runs down every post and spreads along the ground into the cups. Every eight bars
they change between dancing in the crown and sliding down the wine for another go.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Higher Love", "artist": "Kygo, Whitney Houston", "bpm": 104.0, "seconds": 228}
SWATCHES = {"rose": "#ff3f78", "dusk": "#8c2fae", "bark": "#a04a08", "coral": "#ff4a26", "rope": "#ffc83a",
            "frond": "#58d81c", "gold": "#e8d820", "wine": "#fff2dc", "village": "#1fe07a"}


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = (np.ascontiguousarray(v) for v in p.T)
    axis = np.zeros(cube.n, int)
    for run in cube.runs:
        axis[run] = np.ptp(p[run], axis=0).argmax()
    post = (np.abs(x) > 1.0) & (np.abs(z) > 1.0) & ((axis == 1) | (np.abs(y) > 1.0))
    front = z > 1.0
    # how far a frond has to grow from the nearest front crown to get here, round the top ring
    grow = np.where(front, 1.3 - np.abs(x), np.where(np.abs(x) > 1.0, 1.3 - z, 2.6 + 1.3 - np.abs(x)))
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "x": x, "y": y, "z": z, "post": post, "front": front,
            "trunk": post & front, "side": (x > 0).astype(int), "grow": grow.astype(np.float32),
            "flat": np.where(axis == 2, z, x), "level": axis != 1, "nearer": np.where(front, 1.0, 0.6).astype(np.float32),
            "hands": np.array([-0.5, -1.0]), "feet": np.array([-0.9, -1.35]), "to_h": np.array([-0.5, -1.0]),
            "to_f": np.array([-0.9, -1.35]), "down": np.zeros(2, bool), "step": 0, "drift": 0.0, "song": 0.0,
            "kick": 0.0, "clap": 0.0, "pour": 0.0, "fill": 0.0, "open": 0.0, "rest": 0.0, "hitch": np.zeros(2)}


def put(rgb, colour, amount):
    """Add a colour where there is any of it."""
    i = np.flatnonzero(amount)
    rgb[i] += (colour * amount[i, None]).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(pour=0.0, fill=0.0, open=0.0, step=0, rest=0.0)
        for name, v in (("hands", (-0.5, -1.0)), ("to_h", (-0.5, -1.0)), ("feet", (-0.9, -1.35)), ("to_f", (-0.9, -1.35))):
            st[name][:] = v
        st["down"][:] = False
    ride = float(np.clip((s.drive - 0.3) / 0.3, 0, 1))
    feast = s.storm > 0.5
    dance = feast and s.scene % 2 == 0

    # --- the climb: rope up, then feet up, one move a beat ---
    st["rest"] += beats
    move = ear.beat or st["rest"] > 1.3 and alive > 0.1
    if s.drop:
        st["to_h"][:], st["to_f"][:], st["down"][:] = 1.0, 0.45, False
        st["fill"] = 0.0
    elif move:
        st["step"] += 1
        st["rest"] = 0.0
        for k in (0, 1):
            if dance:  # they dance at the top, turn and turn about
                up = (st["step"] + k) % 2
                st["to_h"][k], st["to_f"][k], st["down"][k] = (1.05, 0.72, False) if up else (0.72, 0.15, False)
            elif st["down"][k]:
                st["to_h"][k], st["to_f"][k], st["down"][k] = -0.85, -1.25, False
            elif (st["step"] + k) % 2 == 0:
                st["to_h"][k] = st["to_f"][k] + 0.78
                st["hitch"][k] = 1.0
            else:
                st["to_f"][k] = st["to_h"][k] - 0.42
                st["down"][k] = st["to_h"][k] > 0.72
    ease = 1 - np.exp(-beats / 0.13)
    st["hands"] += (st["to_h"] - st["hands"]) * ease
    st["feet"] += (st["to_f"] - st["feet"]) * ease
    st["hitch"] *= np.exp(-beats / 0.5)

    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.35)
    st["drift"] += beats * 0.045
    st["song"] += (h.level * h.on - st["song"]) * (1 - np.exp(-beats / (0.15 if h.on else 0.8)))
    st["open"] += ((1.0 if feast else 0.0) - st["open"]) * (1 - np.exp(-beats / (0.35 if feast else 3)))
    st["fill"] += ((1.0 if feast else 0.0) - st["fill"]) * (1 - np.exp(-beats / (5.0 if feast else 2.0)))
    st["pour"] += beats * 0.8
    kick, clap = st["kick"] * ride, st["clap"] * ride
    # Before she comes back the crown furls up and the wine runs dry. Then the gourds tip over, all at once.
    dry = float(np.clip((9 - s.togo) / 4, 0, 1)) if s.togo > 0.15 else 0.0
    opened = st["open"] * (1 - 0.85 * dry)
    splash = float(np.clip(1.5 - s.since / 10, 0, 1)) * st["open"]
    near = st["nearer"]

    # --- rose sky: long bars of cloud with hard ends, sliding past ---
    cloud = np.where(st["level"], (st["flat"] + 2.6 * st["drift"]) / 1.3 % 1.0 < 0.40, (y - st["drift"]) / 0.86 % 1.0 < 0.36)
    high = np.clip(0.5 + y / 2.6, 0, 1)[:, None]
    sky = cloud * ~st["trunk"] * alive * (0.34 + 0.20 * ear.rumble * ride) * (1 - st["open"]) * (y > -1.0)
    i = np.flatnonzero(sky > 0.01)
    rgb[i] += (c["dusk"] * (1 - high[i]) + c["rose"] * high[i]) * sky[i, None]

    # --- the trunks ---
    second = max(ride, opened)
    lit = np.array([1.0, 0.45 + 0.55 * second])[st["side"]]
    rings = (y / 0.37 % 1.0 < 0.26) * st["trunk"]
    put(rgb, c["bark"], rings * lit * (0.55 + 0.3 * kick) * alive * (1 - st["open"]))

    # --- the village ---
    size = 0.10 + 0.32 * kick
    spot = np.abs((st["flat"] + 1.3) / 1.3 % 1.0 - 0.5) * 1.3
    odd = ((st["flat"] + 1.3) / 1.3).astype(int) % 2 == st["step"] % 2
    dots = np.asarray(spot < np.where(odd | (ride < 0.5), size, 0.10)) * st["level"] * (y < -1.0) * (np.abs(st["flat"]) < 1.28)
    rgb[dots] = 0
    put(rgb, c["village"], dots * (0.5 + 0.5 * kick) * alive * near * (1 - st["fill"]))

    # --- the crown: her voice pushes the fronds out from the two trunks ---
    top = y > 1.0
    reach = 0.12 + 0.85 * st["song"] + 0.22 * clap + 4.0 * opened
    grow = st["grow"]
    rustle = 0.06 * st["clap"] * np.sin(9 * grow)
    leaf = (grow - 0.5 * (1.3 - y) + rustle - 0.25 * st["open"] * st["pour"]) / 0.43 % 1.0 < 0.60
    crown = top * (grow < reach)
    tips = crown * (grow > reach - 0.28)
    # open, they hang down over the posts as well, longer on the claps
    hang = st["post"] & (y > 0.92 - 0.55 * opened * (0.6 + 0.6 * clap)) & bool(opened > 0.1)
    green = np.maximum(crown, hang) * leaf
    rgb[(crown | hang) > 0] *= 0.05
    voice = 0.45 + 0.20 * opened + 0.45 * max(st["song"], 0.75 * clap)
    shade = np.clip((0.10 + 0.55 * st["song"]) * (0.3 + 0.7 * opened) + tips * (0.4 + 0.6 * opened), 0, 1)[:, None]
    i = np.flatnonzero(green)
    rgb[i] += (c["frond"] * (1 - shade[i]) + c["gold"] * shade[i]) * (voice * alive * near[i])[:, None]

    # --- the wine ---
    if opened > 0.05:
        run = (y / 1.5 + st["pour"]) % 1.0
        stream = st["post"] * (run < 0.36 + 0.30 * splash) * (y < 0.75) * (y > -1.15)
        put(rgb, c["wine"], stream * opened * alive * near * (0.8 + 0.4 * kick))
        spread = (0.35 + 0.65 * st["fill"]) * (0.45 + 0.62 * max(kick, 0.8 * splash))
        pool = (y < -1.0) * (1.3 - np.abs(st["flat"]) < spread * 1.3)
        rgb[pool] *= 1 - opened
        put(rgb, 0.8 * c["wine"] + 0.2 * c["rope"], pool * opened * (0.30 + 0.85 * kick) * alive * near)

    # --- the climbers go on top of it all ---
    rgb *= s.light
    glow = alive * s.hero_light
    k = st["side"]
    hands, feet = st["hands"][k], st["feet"][k]
    man = st["trunk"] * (y > feet) * (y < hands)
    clear = st["trunk"] * (y > feet - 0.12) * (y < hands + 0.22)
    who = np.array([1.0, second])[k]
    rgb[clear] *= 1 - who[clear][:, None]
    waist = np.abs(y - (0.45 * hands + 0.55 * feet)) < 0.05  # legs and arms, with a dark belt between
    put(rgb, c["coral"], man * ~waist * who * glow * 1.15)
    rope = st["trunk"] * (np.abs(y - hands - 0.10) < 0.055 + 0.05 * st["hitch"][k])
    put(rgb, c["rope"], rope * who * glow * (0.7 + 0.6 * st["hitch"][k]))
