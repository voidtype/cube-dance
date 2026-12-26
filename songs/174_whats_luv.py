"""Two people behind a plum window blind, late, with the street outside. The cube is the window:
tilted slats of light, and two black figures cut out of them. The singing is the lamp behind the
figures. Low notes backlight him in rose, high notes backlight her in peach, and each one sways.

Verse: a few slats on two sides only, lamplight leaking down one window post beside each figure,
and the figures edge closer every bar. A sung note
opens the light behind its singer at the height of the tune. Before a hook the blind snaps shut
and two faint outlines are left. Then every hook lands its own way: they step together at one
post and headlights tear away from behind them; two hard beams from outside cross on them, and
where rose meets amber it burns peach; the picture turns inside out and the bodies themselves
blaze; they start on opposite posts and run into each other; and last, all of it at once.
Between hits the hook has four scenes: breathing close behind the blind, a dark room where each is
followed by a beam, two giants of light across the room with streetlamps sliding by, and a slow dance that
leaves outlines behind.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "What's Luv? (feat. Ja-Rule & Ashanti)", "artist": "Fat Joe/Ja Rule/Ashanti",
        "bpm": 187.9, "seconds": 267}
SWATCHES = {"plum": "#6a0a78", "him": "#ff1f58", "her": "#ffb48a", "street": "#ff8a12"}
KNOBS = {"blind": Knob(1.0, 0, 1.6), "street": Knob(1.0, 0, 1.4)}
PADS = {"car": Pad("fire", "street"), "kiss": Pad("hold", "him")}


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    # Once round the window: 0 to 4, with a post at each whole number
    u = np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 0.5 + z / 2, 2.5 - z / 2),
                 np.where(z > 0, 1.5 - x / 2, 3.5 + x / 2)) % 4
    return {"hero": Hero("voice", 280, 900), "score": Score(fade=False), "at": at, "u": u.astype(np.float32),
            # tilted, so the slats cut the rails as well as the posts
            "slat": (1.4 * at.y + 0.95 * x + 0.55 * z).astype(np.float32),
            "hips": np.cos(4.2 * at.y - 0.6).astype(np.float32), "y": at.y.astype(np.float32),
            "place": np.array([0.35, 2.35]), "lamp": np.zeros(2), "sway": np.zeros(2),
            "lean": np.zeros(2), "tilt": 0.0, "open": 0.15, "turn": 0.0, "cars": [], "who": 0,
            "kiss": 0.0, "inside": 0.0, "beats": 0.0, "beam": 0.0, "storm": 0.0, "hook": False, "tune": 0.0, "post": 2, "met": True, "held": 0.0,
            "frame": [np.clip((0.2 - np.abs(away(u, k))) * 40, 0, 1).astype(np.float32) for k in range(4)],
            "xyz": np.asarray(cube.xyz, np.float32), "high": at.y > 0.8}


def away(u, spot):
    """Signed distance round the window, in edges."""
    return (u - spot + 2) % 4 - 2


def window(u):
    """The point this far round the window, in metres."""
    k, part = int(u) % 4, u % 1 * 2 - 1
    x, z = ((1, part), (-part, 1), (-1, -part), (part, -1))[k]
    return np.array([x * 1.3, 0.0, z * 1.3])


def headlight(xyz, start, to, spread):
    """A cone of light from outside the window: hard-sided, 1 inside."""
    way = (to - start) / np.linalg.norm(to - start)
    q = xyz - start.astype(np.float32)
    along = q @ way.astype(np.float32)
    off = np.sqrt(np.maximum(np.einsum("ij,ij->i", q, q) - along * along, 0))
    return np.clip((spread * along - off) * 25 + 0.5, 0, 1)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, u = st["hero"], st["at"], st["u"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, dt / s.span          # the grid counts double time: 8 of these is a slow bar
    if f.discontinuity:
        st["cars"].clear()
        st["lamp"][:] = 0
        st.update(kiss=0.0, open=0.15, beam=0.0, met=True)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    st["beats"] += step * way
    ease = lambda now, to, beats: now + (to - now) * (1 - np.exp(-step / beats))

    # The rap thins the beat out inside a hook, so go by the deck, or by the last few bars without one
    phrase = getattr(f.track, "phrase", None) if f.track else None
    st["storm"] = ease(st["storm"], s.storm, 12)
    st["hook"] = phrase.kind == "chorus" if phrase else st["storm"] > (0.38 if st["hook"] else 0.6)
    hook = bool(s.drops and (st["hook"] or s.since < 20))
    act = (s.scene + s.drops - 1) % 4 if s.drops else 0
    kind = (s.drops - 1) % 5 if s.drops else 0      # how this hook lands
    landing = hook and s.since < 16
    if s.drop:
        st["post"] = (2, 1, 0, 1, 1)[kind]
        st["turn"] = float(st["post"])
        st["met"] = kind != 3
    meets = not st["met"] and s.since > 8            # the two who ran have run into each other
    if meets:
        st["met"] = True
    if (s.drop and kind != 1) or meets or f.pad["car"].pressed:
        st["cars"] = [[0.0, 1.0, 1.0], [0.0, -1.0, 1.0]]  # round both ways from behind them
    elif hook and act == 0 and ear.beat and s.since > 14 and int(s.since) % 16 < 2 and not st["cars"]:
        st["cars"].append([0.0, 1.0 if s.scene % 2 else -1.0, 0.8])
    # A hard burst of size on the first beats, and again when they meet
    hit = np.exp(-(s.since - 8 if kind == 3 and s.since > 8 else s.since) / 2.5) if landing else 0.0

    # --- where the two of them are -------------------------------------------------
    dance = hook and act in (1, 3)
    st["turn"] = (st["turn"] + way * step * (1 / 16 if dance else 1 / 32 if act == 2 and hook else 1 / 64)) % 4
    held = f.pad["kiss"].held
    st["held"] = ease(st["held"], float(held), 0.2)
    if landing or held:
        apart = 2.0 * float(np.clip(1 - s.since / 8, 0, 1)) if landing and kind == 3 and not held else 0.0
    elif not hook:
        apart = 2.0 - 1.1 * (st["beats"] / 64 % 1)               # edging closer over eight slow bars
    elif act == 2:
        apart = 1.6 + 0.4 * np.cos(np.pi * st["beats"] / 16)     # two giants facing each other across the room
    elif act == 0:
        apart = 0.30 + 0.30 * np.cos(np.pi * st["beats"] / 16)   # close, a breath away, close
    else:
        apart = 1.0 + 1.0 * np.cos(np.pi * st["beats"] / 32)     # they part and cross
    middle = st["post"] if landing else st["turn"]
    goal = np.array([middle - apart / 2, middle + apart / 2])
    st["place"] = (st["place"] + away(goal, st["place"]) * (1 - np.exp(-step / (0.12 if s.since < 4 or landing and kind == 3 else 0.4 if held else 2.5)))) % 4
    gap = abs(float(away(st["place"][0], st["place"][1])))
    st["kiss"] = ease(st["kiss"], float(np.clip(1 - gap / 0.28, 0, 1)) * (hook or f.pad["kiss"].held),
                      0.12 if s.since < 4 or landing and kind == 3 else 0.3 if held else 1.2)

    # --- the voice is a lamp behind one of them --------------------------------------
    if h.note:
        st["who"] = int(h.pitch > 0.5)
        st["sway"][st["who"]] = -np.sign(st["sway"][st["who"]] or 1) * 1.0
    st["tune"] = ease(st["tune"], 1.7 * float(np.clip(h.pitch, 0, 1)) - 0.85, 0.2)
    note = np.clip((0.42 - np.abs(st["y"] - st["tune"])) * 14, 0, 1)   # how high the lamp hangs
    for i in (0, 1):
        want = h.level * h.shine if i == st["who"] else 0.0
        st["lamp"][i] = ease(st["lamp"][i], want, 0.18 if want > st["lamp"][i] else 1.5)
        st["lean"][i] = ease(st["lean"][i], st["sway"][i], 0.6)

    # --- the blind --------------------------------------------------------------------
    shut = float(np.clip((s.togo - 1) / 3, 0, 1)) if s.togo < 8 and s.since > 16 else 1.0
    st["open"] = ease(st["open"], (0.18 + 0.12 * hook + 0.07 * ear.thump) * shut, 0.25 if shut < 1 else 0.7)
    st["tilt"] += way * step * (0.035 + 0.06 * hook)
    wave = np.abs((st["slat"] + st["tilt"]) % 1.0 - 0.5) * 2
    cut = lambda wide: np.clip((wide - wave) * 18 + 0.5, 0, 1) * min(1.0, wide * 20)
    slats, bright = cut(st["open"]), cut(0.56 + 0.18 * st["beam"])

    inside = st["inside"] = ease(st["inside"], float(hook and act in (2, 3) and (s.since > 8 or kind == 2)),
                                 0.1 if s.since < 2 else 1.5)
    beam = st["beam"] = ease(st["beam"], float(hook and (kind in (1, 4) if landing else act == 1)),
                             0.1 if s.since < 2 else 1.0)
    grown = inside * (0.20 if act == 2 else 0.05) + hit * (0.75 if kind == 2 else 0.38) \
        + 0.2 * st["held"]

    bodies, rims, halos = [], [], []
    for i in (0, 1):
        # Shoulders, waist and hips, leaning on each note
        half = 0.17 + 0.05 * st["hips"] - 0.02 * i + grown
        d = np.abs(away(u, float(st["place"][i]) + 0.13 * float(st["lean"][i]) * st["y"])) - half
        bodies.append(np.clip(0.5 - d * 30, 0, 1))
        rims.append(np.clip(1.6 - np.abs(d - 0.015) * 45, 0, 1))
        halos.append(np.clip((0.44 - d) * 18, 0, 1))
    shadow = np.maximum(*bodies)

    # A verse has only two sides of the window, and the other two once a hook has been
    wall = 1.0 if hook else np.clip((g.x + g.z) * (-8 if s.drops % 2 else 8) + 0.5, 0, 1)
    dim = 1 - 0.3 * h.shine
    # Four layers of light, one for each colour: the blind, the street, him and her
    paint = np.zeros((4, g.n), np.float32)
    paint[0] = slats * (1 - shadow) * wall * (0.62 + 0.05 * hook + 0.35 * ear.thump) * dim * (1 - 0.45 * inside) \
        * (1 - 0.75 * beam) * (1 - 0.8 * hit) \
        * alive * f.knob["blind"]

    # --- headlights: a hard block of street light, broken up by the slats --------------------
    start = st["place"].copy()
    for car in st["cars"]:
        car[0] += step
        far = away(u, start[0] + car[1] * (car[0] / 4 + 0.25))
        glare = np.clip((0.40 + 0.25 * np.exp(-car[0] / 2) - np.abs(far)) * 20, 0, 1)
        fade = np.clip((9 - car[0]) / 2, 0, 1)
        paint[1] += glare * bright * (1 - shadow) * fade * car[2] * 1.15 * alive * f.knob["street"]
    st["cars"] = [car for car in st["cars"] if car[0] < 9]

    # --- two beams from outside, one on each of them: rose, amber, and peach where they cross -----
    if beam > 0.01:
        lit = []
        for i in (0, 1):
            to = window(float(st["place"][i]))
            a = (0.95 if landing else 0.7) * (1 - 2 * i)
            from_ = np.array([to[0] * np.cos(a) - to[2] * np.sin(a), -0.35 + 0.7 * i,
                              to[0] * np.sin(a) + to[2] * np.cos(a)]) * -1.8
            lit.append(headlight(st["xyz"], from_, to, (0.21 if landing else 0.29) + 0.08 * hit)
                       * (0.8 + 0.5 * max(float(st["lamp"][i]), hit)))
        cross = np.minimum(*lit)
        room = bright * (1 - shadow) * beam * shut * alive * f.knob["street"]
        paint[2] += (lit[0] - cross) * room
        paint[1] += (lit[1] - cross) * room
        paint[3] += 1.1 * cross * room

    # --- streetlamps slide past the giants, and dancers leave outlines behind ---------------------
    if inside > 0.01 and act == 2:
        for k in range(3):
            lamp = np.abs(away(u, (k * 4 / 3 + st["beats"] / 6) % 4))
            paint[1] += st["high"] * np.clip((0.11 - lamp) * 60, 0, 1) * inside * shut * alive * f.knob["street"]
    elif inside > 0.01:
        for i in (0, 1):
            goes = np.sin(np.pi * st["beats"] / 32) * (1 if i else -1)
            for k in (1, 2, 3):
                line = np.abs(away(u, float(st["place"][i]) + 0.24 * k * goes + 0.05 * st["hips"]))
                paint[2 + i] += np.clip(1.6 - line * 45, 0, 1) * (0.95 - 0.22 * k) * inside * shut * alive

    # --- lamplight leaks down the window frame: one solid post beside each of them ----------------
    leak = max(0.0 if hook else 1.0, inside) * (1 - hit) * (1 - st["held"]) * shut * alive
    if leak > 0.01:
        his = int(round(float(st["place"][0]))) % 4
        hers = int(round(float(st["place"][1]))) % 4
        if hers == his:
            hers = (his + 1) % 4
        for i, k in ((0, his), (1, hers)):
            post = st["frame"][k]
            glow = (0.32 + 0.68 * float(st["lamp"][i])) * leak
            paint *= 1 - post * min(1.0, leak)
            paint[2 + i] += post * glow

    # --- the two of them, on top --------------------------------------------------------------
    for i in (0, 1):
        lamp = st["lamp"][i]
        back = halos[i] * (1 - shadow) * bright * lamp * shut * (0.35 + 0.9 * note) * (1 - 0.75 * inside) * (1 - 0.7 * beam)
        filled = bodies[i] * np.maximum(bright * inside * (0.6 + 0.6 * lamp) * shut, hit)
        paint *= 1 - 0.8 * np.maximum(halos[i] * lamp * (1 - inside), rims[i])
        paint[2 + i] += (back * 1.3 + filled + rims[i] * (0.35 + 0.2 * hook + 0.8 * lamp) * (0.3 + 0.7 * shut)) * alive
    # Together: one column, only where the two bodies overlap
    both = bodies[0] * bodies[1] * st["kiss"]
    glow = (0.65 + 0.35 * ear.thump) * alive
    paint *= 1 - both
    paint[2] += 0.55 * both * glow
    paint[3] += 0.6 * both * glow
    rgb += paint.T @ np.stack([c[k] for k in ("plum", "street", "him", "her")])
    f.light("car", c["street"], 1.0 if st["cars"] else 0.3)
    f.light("kiss", c["him"], 0.3 + 0.7 * st["kiss"])
