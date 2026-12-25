"""Two people behind a plum window blind, late, with the street outside. The cube is the window:
tilted slats of light, and two black figures cut out of them. The singing is the lamp behind the
figures. Low notes backlight him in rose, high notes backlight her in peach, and each one sways.

Verse: the slats are nearly shut and the figures keep to opposite sides, edging closer every bar.
Before the hook the blind snaps shut and only the two outlines are left. On the drop they step
together at one post and burn as one column, while a passing car throws amber stripes round the
room from behind them. Each new part of a hook moves the story on: they breathe close together,
then part and cross in a slow dance round the window, then the picture turns inside out. The room
goes dark and the bodies themselves carry the stripes.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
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
            "slat": (2.0 * at.y + 1.35 * x + 0.8 * z).astype(np.float32),
            "hips": np.cos(4.2 * at.y - 0.6).astype(np.float32), "y": at.y.astype(np.float32),
            "place": np.array([0.35, 2.35]), "lamp": np.zeros(2), "sway": np.zeros(2),
            "lean": np.zeros(2), "tilt": 0.0, "open": 0.15, "turn": 0.0, "cars": [], "who": 0,
            "kiss": 0.0, "inside": 0.0, "beats": 0.0}


def away(u, spot):
    """Signed distance round the window, in edges."""
    return (u - spot + 2) % 4 - 2


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, u = st["hero"], st["at"], st["u"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, dt / s.span          # the grid counts double time: 8 of these is a slow bar
    if f.discontinuity:
        st["cars"].clear()
        st["lamp"][:] = 0
        st.update(kiss=0.0, open=0.15)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    st["beats"] += step * way
    ease = lambda now, to, beats: now + (to - now) * (1 - np.exp(-step / beats))

    hook = s.storm > 0.7
    act = (s.scene + s.drops - 1) % 4 if s.drops else 0
    if s.drop or f.pad["car"].pressed:
        st["cars"] = [[0.0, 1.0, 1.0], [0.0, -1.0, 1.0]]  # round both ways from behind them
    elif hook and act != 2 and ear.beat and s.since > 14 and int(s.since) % 16 < 2 and not st["cars"]:
        st["cars"].append([0.0, 1.0 if s.scene % 2 else -1.0, 0.8])

    # --- where the two of them are -------------------------------------------------
    dance = hook and act in (1, 3)
    st["turn"] = (st["turn"] + way * step * (1 / 16 if dance else 1 / 64)) % 4
    if s.since < 16 or f.pad["kiss"].held:
        apart = 0.0
    elif not hook:
        apart = 2.0 - 1.1 * (st["beats"] / 64 % 1)               # edging closer over eight slow bars
    elif act in (0, 2):
        apart = 0.30 + 0.30 * np.cos(np.pi * st["beats"] / 16)   # close, a breath away, close
    else:
        apart = 1.0 + 1.0 * np.cos(np.pi * st["beats"] / 32)     # they part and cross
    middle = round(st["turn"]) if s.since < 16 else st["turn"]
    goal = np.array([middle - apart / 2, middle + apart / 2])
    st["place"] = (st["place"] + away(goal, st["place"]) * (1 - np.exp(-step / (0.12 if s.since < 4 else 2.5)))) % 4
    gap = abs(float(away(st["place"][0], st["place"][1])))
    st["kiss"] = ease(st["kiss"], float(np.clip(1 - gap / 0.28, 0, 1)) * hook, 0.12 if s.since < 4 else 1.2)

    # --- the voice is a lamp behind one of them --------------------------------------
    if h.note:
        st["who"] = int(h.pitch > 0.5)
        st["sway"][st["who"]] = -np.sign(st["sway"][st["who"]] or 1) * 1.0
    for i in (0, 1):
        want = h.level * h.shine if i == st["who"] else 0.0
        st["lamp"][i] = ease(st["lamp"][i], want, 0.18 if want > st["lamp"][i] else 1.5)
        st["lean"][i] = ease(st["lean"][i], st["sway"][i], 0.6)

    # --- the blind --------------------------------------------------------------------
    shut = float(np.clip((s.togo - 1) / 3, 0, 1)) if s.togo < 8 and s.since > 16 else 1.0
    st["open"] = ease(st["open"], (0.15 + 0.13 * hook + 0.07 * ear.thump) * shut, 0.25 if shut < 1 else 0.7)
    st["tilt"] += way * step * (0.035 + 0.06 * hook)
    wave = np.abs((st["slat"] + st["tilt"]) % 1.0 - 0.5) * 2
    cut = lambda wide: np.clip((wide - wave) * 14 + 0.5, 0, 1) * min(1.0, wide * 20)
    slats, bright = cut(st["open"]), cut(0.56)

    bodies, rims, halos = [], [], []
    for i in (0, 1):
        # Shoulders, waist and hips, leaning on each note
        half = 0.17 + 0.05 * st["hips"] - 0.02 * i
        d = np.abs(away(u, float(st["place"][i]) + 0.13 * float(st["lean"][i]) * st["y"])) - half
        bodies.append(np.clip(0.5 - d * 30, 0, 1))
        rims.append(np.clip(1.6 - np.abs(d - 0.015) * 45, 0, 1))
        halos.append(np.clip((0.40 - d) * 14, 0, 1))
    shadow = np.maximum(*bodies)
    inside = st["inside"] = ease(st["inside"], float(hook and act in (2, 3) and s.since > 8), 1.5)

    # Until the first hook only two sides of the window are ours
    wall = 1.0 if s.drops else np.clip((g.x + g.z) * 8 + 0.5, 0, 1)
    dim = 1 - 0.5 * h.shine
    # Four layers of light, one for each colour: the blind, the street, him and her
    paint = np.zeros((4, g.n), np.float32)
    paint[0] = slats * (1 - shadow) * wall * (0.42 + 0.35 * ear.thump) * dim * (1 - 0.8 * inside) \
        * alive * f.knob["blind"]

    # --- headlights: a hard block of street light, broken up by the slats --------------------
    start = st["place"].copy()
    for car in st["cars"]:
        car[0] += step
        far = away(u, start[0] + car[1] * (car[0] / 4 + 0.25))
        beam = np.clip((0.42 - np.abs(far)) * 16, 0, 1)
        fade = np.clip((9 - car[0]) / 2, 0, 1)
        paint[1] += beam * bright * (1 - shadow) * fade * car[2] * 1.15 * alive * f.knob["street"]
    st["cars"] = [car for car in st["cars"] if car[0] < 9]

    # --- the two of them, on top --------------------------------------------------------------
    for i in (0, 1):
        lamp = st["lamp"][i]
        back = halos[i] * (1 - shadow) * bright * lamp * shut * (1 - 0.75 * inside)
        filled = bodies[i] * bright * inside * (0.3 + 0.9 * lamp)
        paint *= 1 - 0.8 * np.maximum(halos[i] * lamp * (1 - inside), rims[i])
        paint[2 + i] += (back * 1.3 + filled + rims[i] * (0.35 + 0.8 * lamp)) * alive
    # Together: one column, only where the two bodies overlap
    both = bodies[0] * bodies[1] * st["kiss"]
    glow = (0.65 + 0.35 * ear.thump) * alive
    paint *= 1 - both
    paint[2] += 0.55 * both * glow
    paint[3] += 0.6 * both * glow
    rgb += paint.T @ np.stack([c[k] for k in ("plum", "street", "him", "her")])
    f.light("car", c["street"], 1.0 if st["cars"] else 0.3)
    f.light("kiss", c["him"], 0.3 + 0.7 * st["kiss"])
