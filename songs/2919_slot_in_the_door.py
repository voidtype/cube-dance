"""The slot in a steel door. The crowd stands outside it: the front face is a shut slab, blue-black and
riveted, with a hum leaking under the bottom edge. The letterbox across the top scrapes open and two hard
white eyes slide left, slide right, and it slams. When the bass lands the bolts fire out sideways in fours
and the slab swings back into the cube on its hinge. The room behind is tight and red, and the same pair
of eyes, now huge, nods on the two front posts. When the bass goes the door shuts again; it opens on the
other hinge next time, and the room is arranged differently every eight bars.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02 Dimension - Techno", "artist": "", "bpm": 174.0, "seconds": 263}
SWATCHES = {"steel": "#1c4a9e", "rivet": "#7fb4ff", "red": "#ff0c14", "ember": "#ff4a10", "eye": "#f6f9ff"}


def setup(cube):
    g = Place(cube)
    front = g.z > 0.70
    post = g.post | (g.corner & (np.abs(g.x) > 0.8) & (np.abs(g.z) > 0.8))
    return {
        "hero": Hero("bass"), "score": Score(fade=False), "at": g, "front": front, "post": post,
        "top": front & (g.y > 0.70), "sill": front & (g.y < -0.70), "jamb": front & (np.abs(g.x) > 0.70),
        "side": np.abs(g.x) > 0.70, "depth": (1 - g.z) / 2, "flat": np.abs(g.y) > 0.70,
        "rivets": np.abs((g.y * 4.5) % 1.0 - 0.5) < 0.24,
        "far": 0.35 + 0.65 * (g.z + 1) / 2,
        "low": 0.0, "most": 0.12, "open": False, "swing": 0.0, "speed": 0.0, "hinge": -1.0, "ago": 99.0,
        "times": 0, "beats": 0, "lid": 0.0, "look": 0.0, "eye": 0.0, "nod": 0.0, "bolts": [], "tilt": 0.0, "shut": 0.0,
    }


def low_end(wave, fallback):
    """How loud the bass is, averaging everything else away."""
    if wave is None or len(wave) < 32:
        return 0.3 * fallback
    total = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
    n = max(2, len(total) // 16)
    return float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))


def block(v, middle, half, edge=0.03):
    return np.clip((half - np.abs(v - middle)) / edge + 0.5, 0, 1)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    step = dt / span
    if f.discontinuity:
        st["bolts"].clear()
        st.update(low=0.0, open=False, swing=0.0, speed=0.0, ago=99.0, lid=0.0)

    def ease(name, to, beats):
        st[name] += (to - st[name]) * (1 - np.exp(-step / beats))

    # --- is the bass there? That's what holds the door open ---------------------------
    now = low_end(f.audio.wave, f.audio.bass)
    ease("low", now, 0.35 if now > st["low"] else 1.6)
    st["most"] = max(st["most"] * np.exp(-dt / 300), st["low"], 0.05)
    weight = st["low"] / st["most"]
    alive = min(1.0, 3 * f.energy)
    st["ago"] += step
    if not st["open"] and weight > 0.60 and st["ago"] > 3 and (ear.kick or ear.beat or weight > 0.8):
        st["open"], st["ago"], st["beats"] = True, 0.0, 0
        st["times"] += 1
        st["hinge"] = -1.0 if st["times"] % 2 else 1.0
        st["bolts"] = [[0.0, 1.5]]
        st["speed"] = 1.5
    elif st["open"] and weight < 0.36 and st["ago"] > 4:
        st["open"], st["ago"], st["shut"] = False, 0.0, 1.0
    st["shut"] *= np.exp(-step / 0.5)
    if ear.beat:
        st["beats"] += 1
    # The slab on its hinge, heavy, with a bounce at the wall
    aim = np.pi / 2 if st["open"] else 0.0
    st["speed"] += (18.0 * (aim - st["swing"]) - 5.0 * st["speed"]) * min(step, 0.1)
    st["swing"] = float(np.clip(st["swing"] + st["speed"] * min(step, 0.1), 0.0, 1.75))
    ajar = min(1.0, st["swing"] / (np.pi / 2))
    turn = st["swing"] + (0.10 * ear.crack if st["open"] else 0.0)
    dx, dz = 1.0 - g.x * -st["hinge"], 1.0 - g.z
    off = np.abs(-dx * np.sin(turn) + dz * np.cos(turn))
    slab = np.clip((0.24 - off) / 0.05, 0, 1)

    # --- the steel: dark plate, brighter rivets that ring with every knock -----------------
    knock = max(ear.thump, st["shut"])
    plate = 0.13 + 0.10 * knock * (1 - ajar)
    rgb += c["steel"] * (slab * plate * alive * (1 + 1.6 * (0 < ajar < 0.97)))[:, None]
    rgb += c["rivet"] * (slab * st["rivets"] * (g.post | st["sill"]) * alive * (0.11 + 0.60 * knock) * (1 - 0.60 * ajar))[:, None]

    if ajar < 0.6:
        shut = (1 - ajar / 0.6) * alive
        # the hum under the door, in the room's red
        reach = 0.25 + 0.75 * min(1.0, h.level)
        rgb += c["red"] * (st["sill"] * (g.y < -0.90) * (np.abs(g.x) < reach) * (0.30 + 0.45 * h.level) * shut)[:, None]
        # the letterbox: open for twelve beats, slammed for four
        place = st["beats"] % 16
        ease("lid", 1.0 if place < 12 and f.energy > 0.08 else 0.0, 0.5 if place < 12 else 0.06)
        if ear.beat and place % 2 == 0:
            st["look"] = -0.48 if st["look"] > 0 else 0.48
        ease("eye", st["look"], 0.22)
        lid = st["lid"]
        slot = st["top"] * (np.abs(g.x) < 0.98 * lid)
        rgb += c["steel"] * (slot * 0.50 * shut)[:, None]
        eyes = np.maximum(block(g.x, st["eye"] - 0.25, 0.13), block(g.x, st["eye"] + 0.25, 0.13))
        blank = st["top"] * eyes * (lid > 0.4)
        rgb *= (1 - blank)[:, None]
        rgb += c["eye"] * (blank * shut)[:, None]

    # --- the room behind it ----------------------------------------------------------------
    if ajar > 0.25:
        room = np.clip((ajar - 0.25) / 0.4, 0, 1) * alive
        scene = st["beats"] // 32 % 4
        beat = ear.thump
        slam = np.exp(-st["ago"] / 5.0) if st["open"] else 0.0
        if scene == 0:  # the door frame itself, and the floor running back
            red = st["front"] * (0.34 + 0.40 * beat) + (~st["front"]) * (g.y < -0.70) * (0.04 + 0.45 * beat)
        elif scene == 1:  # square ribs marching out of the room at the crowd
            st["tilt"] += 0.25 * step * (0.6 + 0.9 * h.level)
            ribs = np.abs((st["depth"] * 1.5 + st["tilt"]) % 1.0 - 0.5) < 0.17
            red = ribs * (0.30 + 0.45 * beat) * st["far"] + st["jamb"] * (0.08 + 0.36 * beat)
        elif scene == 2:  # the lamp swings: a hard shadow line rocks over the front
            st["tilt"] += 0.25 * step
            lean = 0.95 * np.sin(np.pi * st["tilt"])
            half = (g.x * np.cos(lean) + g.y * np.sin(lean)) * np.sign(np.cos(np.pi * st["tilt"] / 4) + 1e-6) > 0
            red = half * (0.32 + 0.42 * beat) * st["far"] + st["front"] * 0.08
        else:  # floor and ceiling clap together up the posts
            shutters = np.abs(g.y) > 0.15 + 0.60 * (1 - h.level)
            red = (shutters & (g.z > -0.2)) * (0.28 + 0.44 * beat) + st["front"] * 0.08
        rgb += c["red"] * (red * room * (1 + 0.5 * slam))[:, None]
        rgb += c["ember"] * ((st["sill"] | st["top"] * (scene == 3)) * h.level * 0.30 * room)[:, None]

        # the same eyes, grown: a pair of blocks nodding on the front posts
        ease("nod", -0.32 if beat > 0.35 else 0.34, 0.16)
        glance = 0.10 * np.sign(st["eye"])
        if h.note:
            st["eye"] = -st["eye"] if abs(st["eye"]) > 0.01 else 0.3
        tall = 0.21 * (1 - 0.75 * ear.crack * (ear.beats % 8 == 7))  # a blink at the end of two bars
        where = st["nod"] + glance * np.sign(g.x)
        near = st["jamb"] & (np.abs(g.y) < 0.75)
        halo = near * (np.abs(g.y - where) < tall + 0.12)
        rgb *= (1 - 0.95 * halo * room)[:, None]
        rgb += c["eye"] * (near * (np.abs(g.y - where) < tall) * room)[:, None]

    # --- the bolts: four at a time, out sideways along the sill and lintel ----------------------
    if st["open"] and ear.snap and st["ago"] > 1:
        st["bolts"] = st["bolts"][-2:] + [[0.0, 1.0]]
    for bolt in st["bolts"]:
        bolt[0] += step
        head = 0.12 + 1.9 * bolt[0]
        out = np.where(st["front"], np.abs(g.x), 1.0 + 2 * st["depth"])  # to the corner, then on down the side
        shot = (st["front"] | st["side"]) & st["flat"]
        rod = shot * block(out, head, 0.17) * np.clip(2.2 - bolt[0], 0, 1)
        rgb += (0.45 * c["eye"] + 0.55 * c["ember"]) * (rod * bolt[1] * alive)[:, None]
    st["bolts"] = [b for b in st["bolts"] if b[0] < 2.0]
    rgb *= s.light
