"""Twelve edges, twelve hours. The cube is the works of a clock at night: a pendulum of indigo with a gold spine
swings through it on every beat and a gold second hand steps round the front. One edge at a time fills with
lamps, a lamp a tick, until its hour strikes; from then on it's a row of cold white teeth, turning a notch each
beat. The front top edge is the last one dark, and as it fills everything else holds back. Then midnight: twelve
strikes, one edge each, very fast, and the night blows out from the last of them in deep indigo with the bell
still ringing through it in white. Then it's one o'clock.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "One Minute To Midnight", "artist": "Jus†ice", "bpm": 121.98, "seconds": 220}
SWATCHES = {"cold": "#dcebff", "night": "#2a10e0", "gold": "#ffb02e"}
KNOBS = {"teeth": Knob(0.75, 0.2, 1.0), "night": Knob(1.0, 0.3, 1.3)}
PADS = {"midnight": Pad("fire", "cold"), "chime": Pad("fire", "gold")}
HOURS = (1, 8, 2, 6, 11, 0, 4, 3, 7, 9, 5, 10)  # floor of the front first, top of the front last
TICKS, DAY, NIGHT = 8, 96, 32                   # beats to an hour, to midnight, and until it's one


def setup(cube):
    at = Place(cube)
    where = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(where).argmin(axis=1)
    along = where[np.arange(cube.n), axis]
    hour = np.zeros(12, int)
    hour[list(HOURS)] = np.arange(12)
    cell = (np.floor((where + 1) * 4.5) @ np.array([121, 11, 1])).astype(int)
    chime = [np.flatnonzero(at.corner & (at.x * a > 0) & (at.y * b > 0) & (at.z > 0))
             for b in (-1, 1) for a in (-1, 1)]
    return {"hero": Hero("lead", 300, 1300), "score": Score(fade=False), "at": at, "hour": hour[at.edge],
            "along": along, "lamp": np.clip(np.floor((along / 0.8 + 1) * TICKS / 2), 0, TICKS - 1),
            "front": at.z > 0.7, "deep": np.where(at.z > 0.7, 1.0, 0.55),
            "bell": np.sqrt(at.x ** 2 + (at.y - 1) ** 2 + (at.z - 1) ** 2) / 2,
            "cell": cube.rng.random(cell.max() + 1)[cell], "chime": chime, "rung": np.zeros(4), "side": 0,
            "n": -1, "ph": 0.0, "pulse": 0.0, "tock": 0.0, "days": 0}


def put(rgb, much, tone):
    """Lay a colour over what's there, so shapes keep hard sides."""
    much = np.clip(much, 0, 1).astype(np.float32)[:, None]
    rgb *= 1 - much
    rgb += much * tone


def pendulum(rgb, st, c, swing, much, core=True):
    """Hung from the middle of the top: post, floor, post, once a beat."""
    at = st["at"]
    lean = 0.75 * swing
    dx, dy = at.x, at.y - 1.15
    off = np.abs(dx * np.cos(lean) + dy * np.sin(lean))
    hung = (dx * np.sin(lean) - dy * np.cos(lean) > 0.45) * st["deep"] * much
    put(rgb, hung * (off < 0.30), c["night"])
    if core:
        put(rgb, hung * (off < 0.13), c["gold"])


def by_day(rgb, st, c, k, n, ph, s, alive):
    at, hour = st["at"], st["hour"]
    now, tick = n // TICKS, n % TICKS
    late = np.clip((n + ph - (DAY - TICKS)) / TICKS, 0, 1)   # the last hour: everything else holds back
    up = 0.35 + 0.65 * s.drive
    # Hours still to come are night, and breathe with the kick
    rest = (hour > now) & ~at.corner
    put(rgb, rest * (alive * k["night"] * (0.05 + 0.50 * st["pulse"] ** 2 * up) * st["deep"]), c["night"])
    # Hours gone: teeth, turning a notch a beat. Every other hour turns the other way, as gears do.
    notch = n + 1 - (1 - min(1.0, ph / 0.35)) ** 2
    way = np.where(hour % 2, 1.0, -1.0) * (-1 if st["days"] % 2 else 1)
    tooth = (st["along"] * 6 + way * notch) % 3 < 1.35 - 0.6 * late
    level = k["teeth"] * (0.62 + 0.38 * st["pulse"] * up) * (1 - 0.72 * late) * st["deep"]
    put(rgb, (hour < now) * ~at.corner * tooth * (alive * level), c["cold"])
    # The one that just struck burns solid for a beat
    if tick == 0 and now > 0:
        put(rgb, (hour == now - 1) * (alive * np.exp(-ph / 0.5)), c["cold"])
    # The pendulum. On the second time round there are two, crossing in the middle.
    swing = np.cos(np.pi * (n + min(ph, 1.0)))
    pendulum(rgb, st, c, swing, alive * (1 - 0.8 * late))
    if st["days"] % 2:
        pendulum(rgb, st, c, -swing, alive * (1 - 0.8 * late))
    # The second hand, right round the front in sixteen
    turn = -2 * np.pi * (notch / 16)
    ax, ay = -np.sin(turn), np.cos(turn)
    ahead = at.x * ax + at.y * ay > 0
    hand = st["front"] & ahead & (np.abs(at.x * ay - at.y * ax) < 0.15)
    put(rgb, hand * (alive * (1 - 0.5 * late)), c["gold"])
    # The hour that's filling, one lamp a tick, the newest one gold
    filling = (hour == now) & ~at.corner
    put(rgb, (filling & (st["lamp"] < tick)) * (0.85 * alive), c["cold"])
    put(rgb, (filling & (st["lamp"] == tick)) * alive, c["gold"])
    # Tock: the snare clacks a gold catch on every post
    put(rgb, (at.post & st["front"] & (np.abs(at.y) < 0.26)) * (alive * st["tock"] * up * (1 - late) * st["deep"]), c["gold"])


def by_night(rgb, st, c, k, m, ph, alive):
    at = st["at"]
    order = st["hour"] if st["days"] % 2 == 0 else 11 - st["hour"]
    if m > 6:  # the night blows out from the last strike, and later comes apart
        reach = (m - 6) * 0.75
        whole = st["cell"] > np.clip((m - 12) / 22, 0, 0.85)
        put(rgb, ((st["bell"] < reach) & whole) * (alive * k["night"] * (0.42 + 0.38 * st["pulse"])), c["night"])
        put(rgb, (np.abs(st["bell"] - reach) < 0.09) * alive, c["cold"])
    # Twelve strikes, two a beat
    age = m - order * 0.5
    struck = (age >= 0) * np.exp(-np.maximum(age, 0) / 1.8)
    put(rgb, struck * (struck > 0.08) * alive, c["cold"])
    if m >= 8:  # and the bell goes on, a ring a beat through the dark
        for j in range(3):
            gone = ph + j
            ring = np.abs(st["bell"] - 0.55 * gone) < 0.085
            put(rgb, ring * (alive * (1 - gone / 3.2)), c["cold"])
        swing = np.cos(np.pi * m / 2)
        pendulum(rgb, st, c, swing, alive * min(1.0, (m - 8) / 2))


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(n=-1, ph=0.0, days=0)
        st["rung"][:] = 0
    alive = min(1.0, 5 * f.energy)
    st["ph"] += step
    if ear.beat:
        st["n"], st["ph"] = st["n"] + 1, 0.0
        if st["n"] >= DAY + NIGHT:
            st["n"], st["days"] = 0, st["days"] + 1
    if f.pad["midnight"].pressed:
        st["n"], st["ph"] = DAY, 0.0
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-step / 0.40)
    st["tock"] = 1.0 if ear.snap else st["tock"] * np.exp(-step / 0.30)
    n, ph = max(0, st["n"]), min(1.0, st["ph"])

    if n < DAY:
        by_day(rgb, st, c, k, n, ph, s, alive)
    else:
        by_night(rgb, st, c, k, n - DAY + ph, ph, alive)

    # --- The tune is the chime: a front corner for each note, high ones at the top
    st["rung"] *= np.exp(-step / 0.55)
    if h.note or f.pad["chime"].pressed:
        st["side"] ^= 1
        st["rung"][2 * (h.pitch > 0.45) + st["side"]] = 1.0
    if h.on:
        i = int(st["rung"].argmax())
        st["rung"][i] = max(st["rung"][i], 0.7)
    for bell, loud in zip(st["chime"], st["rung"]):
        if loud > 0.03:
            rgb[bell] = rgb[bell] * (1 - loud) + (c["gold"] * (1 - 0.5 * loud) + c["cold"] * 0.5 * loud) * (loud * alive)
    np.clip(rgb, 0, 1, out=rgb)
