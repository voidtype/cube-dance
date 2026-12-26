"""One pulse of light, filmed so slowly that you can watch it cross.

At rest a wafer-thin white sheet glides through the frame, and whatever it has struck goes on glowing
violet behind it. The bass is the clock: the harder it growls, the faster time runs. The drop gives light
its speed back. Pulse after pulse goes through with blue piled up in front of it and deep red smeared
out behind. First it bounces from side to side, then it comes at the crowd from the back and bursts on the front,
then two of them go through each other and flash where they meet, then it leaves one corner as a
shell. The snare freezes the frame: for a moment the front shows the light standing still in stripes.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lightspeed", "artist": "Kill The Noise & Datsik", "bpm": 128.0, "seconds": 217}
SWATCHES = {"white": "#f2f6ff", "blue": "#0a4dff", "ice": "#2fc4ff", "red": "#c4000c", "ember": "#ff2a08",
            "after": "#5a22e0"}


def setup(cube):
    g = Place(cube)
    p = (cube.xyz / 1.35).astype(np.float32)
    x, y, z = p.T

    def along(a, b, c):  # 0 where the pulse comes in and 1 where it leaves
        v = a * x + b * y + c * z
        return ((v - v.min()) / (v.max() - v.min())).astype(np.float32)

    def shell(a, b, c):
        v = np.sqrt((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2)
        return ((v - v.min()) / (v.max() - v.min())).astype(np.float32)

    ways = {"right": along(1, 0.22, 0.12), "left": along(-1, 0.22, 0.12), "out": along(0.0, -0.12, 1),
            "up": along(0.25, 1, 0.1), "down": along(-0.25, -1, 0.1), "lean": along(0.8, 0.8, 0.2), "back": along(-0.8, -0.8, 0.2),
            "shell a": shell(-1, -1, 1), "shell b": shell(1, 1, 1), "shell c": shell(1, -1, 1), "shell d": shell(-1, 1, 1)}
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": g, "ways": ways, "front": np.clip((z - 0.7) * 20, 0, 1),
            "pulses": [], "glow": np.zeros(cube.n, np.float32), 
            "count": 0, "freeze": 0.0, "hit": 0.0, "corner": g.corner.astype(np.float32), "wait": 9.0, "slow": 0}


SCENES = ((("right",), ("left",)),                                    # side to side
          (("out",), ("out",)),                                       # at the crowd
          (("right", "left"), ("up", "down")),                        # through each other
          (("shell a",), ("shell b",), ("shell c",), ("shell d",)),   # out of the corners
          (("lean",), ("back",)))                                     # between the drops


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    beats = dt / span
    ways, front = st["ways"], st["front"]
    if f.discontinuity:
        st["pulses"] = []
        st["glow"][:] = 0
    alive = min(1.0, 3 * f.energy)
    power = s.since < 20 or s.drive > 0.45 and s.opened > 0
    fast = power and s.drops > 0 and s.storm > 0.4
    if s.drop:
        st["pulses"], st["count"] = [], 0
    # --- let pulses go: one a beat in the drop, one every other beat before it, one at a time in the calm
    st["wait"] += beats
    scene = SCENES[(s.scene + 2 * (s.drops - 1)) % 4] if fast else SCENES[4]
    if s.drop or power and ear.beat:
        every = 1 if fast and len(scene[0]) == 1 else 2  # a crossing pair needs two beats to be seen
        if st["count"] % every == 0:
            for way in scene[(st["count"] // every) % len(scene)]:
                st["pulses"].append([way, 0.0, 0.95 / every, 1.3 / len(scene[0]) ** 0.7])
            st["wait"] = 0.0
        st["count"] += 1
    elif not power and (not st["pulses"] or st["wait"] > 8):
        st["slow"] += 1
        st["pulses"].append([("right", "shell a", "left", "shell c")[st["slow"] % 4], 0.0, 0.14, 1.0])
        st["wait"] = 0.0
    st["pulses"] = [q for q in st["pulses"] if q[1] < 1.25][-4:]
    if ear.snap and s.drive > 0.5 and st["freeze"] < 0.2:
        st["freeze"] = 1.0
    st["freeze"] *= np.exp(-beats / 0.40)
    st["hit"] = 1.0 if ear.beat and s.drive > 0.5 else st["hit"] * np.exp(-beats / 0.35)

    # --- the light itself -----------------------------------------------------------------------
    glow = st["glow"]
    glow *= np.exp(-beats / (3.5 if not power else 0.8))
    white, ahead, smear = (np.zeros(len(glow), np.float32) for _ in range(3))
    clock = 0.75 + 0.5 * h.level if power else 1.0
    for q in st["pulses"]:
        before = q[1]
        if not f.freeze:
            q[1] += beats * q[2] * clock
        gone = q[1] - ways[q[0]]                      # above 0 once the light has passed
        thin = 0.055 if fast else 0.030
        sheet = np.clip(1.5 - np.abs(gone) / thin, 0, 1)
        white += sheet
        passed = (gone > 0) & (gone < q[1] - before + 0.05)
        glow[passed] = 1.0
        if power:                                     # blue is squeezed up against the front of it
            room = (0.10 + 0.12 * h.level) * q[3]
            np.maximum(ahead, np.clip(1 + gone / room, 0, 1) * (gone < 0), out=ahead)
            tail = (0.20 + 0.18 * h.level) * q[3]     # and red is left behind, longer as the bass opens up
            np.maximum(smear, np.clip(1 - gone / tail, 0, 1) ** 0.7 * (gone > 0), out=smear)
    cross = np.clip(white - 1.05, 0, 1)
    white = np.minimum(white, 1)

    hot = np.clip(smear * 1.8 - 0.8, 0, 1)
    level = s.drive * (1.0 if fast else 0.70)
    ice = ahead ** 3
    # Before the drop comes back, the violet afterglow is all that's left, brightest in the corners
    after = glow * (1 - s.drive) * (0.26 + 0.60 * st["corner"]) + glow * s.drive * 0.10
    # The snare freezes the front: stripes of standing light, thrown out from the last way it went
    if st["freeze"] > 0.03 and st["pulses"]:
        lane = ways[st["pulses"][-1][0]]
        still = (np.abs((lane * 6) % 1.0 - 0.5) < 0.16) * front * st["freeze"] * s.drive * 0.5
    else:
        still = 0 * white
    # The kick is where the light lands: the front corners
    struck = st["corner"] * front * st["hit"] * s.drive * 0.22
    amounts = np.stack((smear * (1 - hot) * level, hot * level, ahead * level * 1.05, ice * level * 0.6 + still * 0.8 + struck,
                        after), 1).astype(np.float32)
    rgb += amounts @ np.stack((c["red"], c["ember"], c["blue"], c["ice"], c["after"])) * alive
    rgb *= s.light
    rgb += c["white"] * ((white * (1.0 if power else 0.85) + cross) * alive * s.hero_light)[:, None]
