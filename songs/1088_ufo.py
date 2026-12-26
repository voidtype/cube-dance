"""The revolving restaurant on top of the tower. A ring of tangerine windows creeps round the top of
the frame on one concrete stalk, the front left post, always at the same speed. The windows nod with the
kick and lime cocktails slide along the front rail with the singer.

On the drop the restaurant unscrews itself, tips its rim at the crowd and flies: a tilted disc cutting
through the frame, tablecloths streaming above it, and the waiter still pouring lime down the front posts
with every word. Every eight bars it finds a new way to fly: it swoops, flips on edge like a coin, or
hovers with its light on the ground. The second time a second restaurant has come loose too. In the
breakdown it hangs level over the sleeping city and the stalk stands there with nothing on it.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score, inside, turned

API = 1
SONG = {"title": "UFO", "artist": "Sneaky Sound System", "bpm": 131.98, "seconds": 269}
SWATCHES = {"window": "#ff7212", "lime": "#a6ff1e", "concrete": "#a9b8cc", "cloth": "#ffd9a8", "city": "#4a22c8"}
WINDOWS = 14


def setup(cube):
    at = Place(cube)
    front = at.z > 0.74
    return {
        "hero": Hero("voice", 280, 1300), "score": Score(), "at": at, "xyz": np.asarray(cube.xyz, np.float32),
        "front": front, "stalk": (at.x < -0.74) & front & (at.y < 0.78),
        "table": front & (at.y > 0.74),
        # the city: buildings of different heights round the bottom of the frame, with lit windows
        "city": ((at.y < -0.74 + 0.55 * at.lane * at.post) * (0.12 + 0.88 * (at.grain > 0.60))).astype(np.float32),
        "spin": 0.0, "fly": 0.0, "clock": 0.0, "nod": 0.0, "odd": 0, "snare": 0.0, "side": 1,
        "glass": -0.8, "pours": [], "pose": np.array([0.0, 0.0, 1.13]),
    }


def disc(st, pose, half, spin):
    """The restaurant seen from inside: which lights are in it, its windows, and height above it."""
    p = turned(st["xyz"], 0.0, pose[0], pose[1], (0.0, pose[2], 0.0))
    turn = np.arctan2(p[:, 0], p[:, 2]) / TAU * WINDOWS + spin
    return inside(np.abs(p[:, 1]) - half), turn, p[:, 1]


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["pours"].clear()
        st["fly"] = 0.0
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, up, down):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down)))

    loose = s.drops > 0 or s.opened > 200
    ease("fly", s.storm if loose else 0.0, 0.5, 5.0)
    fly = st["fly"]
    st["clock"] += beats
    st["nod"] = 1.0 if ear.beat else st["nod"] * np.exp(-beats / 0.40)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.35)
    st["odd"] += ear.beat
    # Always the same speed. Then it isn't.
    st["spin"] += beats * (0.125 + fly * (0.55 + 0.5 * ear.rumble))

    # --- how it's flying -------------------------------------------------------------------
    way = s.scene % 3
    w = TAU * st["clock"]
    if way == 0:    # swoops, dipping one wing and then the other
        goal = np.array([0.42 * np.sin(w / 16), 0.62 * np.sin(w / 8), 0.45 * np.sin(w / 16 + 1)])
    elif way == 1:  # hovers low over the city, wobbling like a plate
        goal = np.array([0.30 * np.sin(w / 4), 0.30 * np.cos(w / 4), 0.35 + 0.25 * np.sin(w / 16)])
    else:           # up on its edge, tumbling like a coin
        goal = np.array([0.35, 1.05 * np.sin(w / 12), 0.25 * np.cos(w / 8)])
    home = np.array([0.0, 0.0, 1.13 if not loose else 0.75])
    st["pose"] += (home + (goal - home) * min(1.0, 1.3 * fly) - st["pose"]) * (1 - np.exp(-beats / 0.9))
    pose = st["pose"]

    # --- the city far below, and the stalk --------------------------------------------------
    rgb += c["city"] * (st["city"] * alive * (0.42 + 0.30 * ear.rumble))[:, None]
    left = 0.30 if loose else 0.42 + 0.35 * st["nod"] * s.drive
    ribs = 0.55 + 0.45 * (np.floor((g.y + 1) * 7) % 2)
    rgb += c["concrete"] * (st["stalk"] * ribs * left * alive * (1 - 0.8 * fly))[:, None]

    # --- the restaurant -----------------------------------------------------------------------
    crowds = [(pose, st["spin"], 1.0)]
    if s.drops >= 2 and fly > 0.3:  # another one has come loose, and flies the mirror of it
        crowds.append((np.array([pose[0], -pose[1], -pose[2]]), -st["spin"], 0.75))
    for where, spin, much in crowds:
        rim, turn, above = disc(st, where, 0.20 + 0.15 * fly, spin)
        pane = turn % 1.0 < 0.70 + 0.12 * fly
        nods = np.floor(turn) % 2 == st["odd"] % 2  # every other table nods on each kick
        lit = pane * (0.42 + 0.20 * s.drive + 0.50 * st["nod"] * s.drive * nods)
        rgb += c["window"] * (rim * lit * alive * much * (1 + 0.8 * fly))[:, None]
        rgb += c["cloth"] * (rim * pane * nods * st["nod"] * s.drive * 0.35 * much)[:, None]
        if fly > 0.02:
            # tablecloths stream off the top, a few wide strips of them, longer with the bass
            strip = (np.floor(turn * 0.5) % 2 == 0) * (above > 0.18)
            long = 0.45 + 0.75 * ear.rumble + 0.9 * np.exp(-s.since / 3)
            cloth = strip * np.clip(1 - above / long, 0, 1) * (0.7 + 0.3 * np.sin(9 * above - 1.5 * w))
            rgb += c["cloth"] * (cloth * fly * much * (0.50 + 0.6 * st["snare"] + 0.4 * np.exp(-s.since / 4)))[:, None]
            # and the kitchen glows underneath, thumping
            under = (above < -0.2) * np.clip(1 + above / (0.5 + 0.7 * st["nod"] + 1.4 * np.exp(-s.since / 4)), 0, 1)
            rgb += c["window"] * (under * np.where(st["front"], 1.0, 0.4) * fly * much * (0.30 + 0.60 * st["nod"] + 0.3 * np.exp(-s.since / 5)))[:, None]
    rgb *= s.light * (1 - 0.30 * h.shine)

    # --- the singer: a cocktail sliding on the table, then the waiter pouring ----------------------
    if h.note:
        st["side"] = -st["side"]
        if fly > 0.35:
            st["pours"] = st["pours"][-3:] + [[0.0, st["side"]]]
    st["glass"] += (0.75 * st["side"] - st["glass"]) * (1 - np.exp(-beats / 0.5))
    show = h.shine * s.hero_light * alive
    if fly < 0.6:
        glass = np.clip((0.24 - np.abs(g.x - st["glass"])) * 14, 0, 1) * st["table"]
        rgb += c["lime"] * (glass * show * (1 - fly) * 1.3)[:, None]
        # the same drink catches the light on the ground below, in the breakdown too
        ghost = np.clip((0.24 - np.abs(g.x + st["glass"])) * 14, 0, 1) * st["front"] * (g.y < -0.74)
        rgb += c["lime"] * (ghost * show * (1 - fly) * 0.7)[:, None]
    for one in st["pours"]:
        one[0] += beats
        slope = pose[2] + np.tan(np.clip(pose[1], -0.9, 0.9)) * 1.15 * one[1]
        top = np.clip(slope, -0.4, 1.25) / 1.3
        fallen, dried = top - 3.4 * one[0], top - 3.4 * (one[0] - 0.55)
        pour = (g.y < top) * (g.y > fallen) * (g.y < dried + 0.02) * st["front"] * (g.x * one[1] > 0.74)
        splash = st["front"] * (g.y < -0.74) * (np.abs(g.x - one[1]) < 1.6 * (one[0] - 0.55)) * np.exp(-max(0, one[0] - 0.6) / 0.35)
        rgb += c["lime"] * ((pour + 0.8 * splash * (one[0] > 0.55)) * s.hero_light * 1.2)[:, None]
    st["pours"] = [one for one in st["pours"] if one[0] < 2]
