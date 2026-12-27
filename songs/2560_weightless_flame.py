"""A candle dropped down a tower, to see what fire does without weight.

On the ground a small yellow flame burns low in the front face: its foot is the bottom rail, and it leans up one
front post and then the other. It flickers and stretches for the voice,
while rows of cold clamp lights on the posts click off one by one and lift floors pass on the beat.
Before the drop it pinches to a pilot light. The clamps fly open and it falls: for a moment the flame fills the
whole front, tears off upwards in white, and a blue ball with a white-hot skin snaps in. It drifts off centre at
once, swells on every kick and squashes flat then tall, while cold white streaks tear up the front posts. Later
the ball splits in two and "up" itself starts to turn; the second fall opens there, already split and tumbling. In a breakdown a small ball drifts, and the catch squashes it back to yellow.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Freefall VIP", "artist": "Metrik/Reija Lee", "bpm": 174.0, "seconds": 281}
SWATCHES = {"flame": "#ffc21a", "edge": "#ff5a00", "root": "#1846ff", "ball": "#0a3cff", "skin": "#9cf0ff",
            "clamp": "#b9d4ff", "streak": "#dcefff"}
CLAMPS = 8


def setup(cube):
    at = Place(cube)
    # Every strip of a truss edge counts as lying on the edge's middle line, so a ball marks them alike
    flat = np.abs(cube.xyz)
    frame = np.where(np.arange(3) == flat.argmin(1)[:, None], cube.xyz, np.sign(cube.xyz) * 1.3)
    side = np.abs(at.x) > np.abs(at.z)
    return {
        "hero": Hero("voice", 350, 1300), "score": Score(), "at": at,
        "u": np.where(side, at.z, at.x),               # across whichever face this light is in
        "v": at.up,
        "front": np.where(at.z > 0.7, 1.0, 0.55).astype(np.float32),
        "hearth": np.where(at.z > 0.7, 1.0, np.where(at.z > 0.3, 0.45, 0.0)).astype(np.float32),
        "bead": np.minimum((at.up * CLAMPS).astype(int), CLAMPS - 1),
        "beadmask": (np.abs(at.up * CLAMPS % 1.0 - 0.5) < 0.2) & (np.abs(at.x) > 0.85) & (np.abs(at.z) > 0.85),
        "xyz": frame.astype(np.float32),
        "pos": np.stack((at.x, at.y, at.z), 1).astype(np.float32),
        "m": {"fall": 0.0, "tall": 0.8, "sway": 0.0, "hit": 0.0, "snare": 0.0, "roll": 0.0, "orbit": 0.0, "two": 0.0,
              "tumble": 0.0, "clamps": float(CLAMPS), "rings": [], "open": 9.0, "squash": 0.0, "was": False, "way": 1.0},
    }


def render(f, rgb):
    h, g, m, c = f.state["hero"], f.state["at"], f.state["m"], f.colour
    s = f.state["score"].follow(f, h)
    ear = s.ear
    step = f.dt / s.span
    if f.discontinuity:
        m["rings"].clear()
        m.update(fall=0.0, two=0.0, tumble=0.0, roll=0.0, open=9.0, squash=0.0, clamps=float(CLAMPS), was=False)

    def ease(name, to, up, down=None):
        m[name] += (to - m[name]) * (1 - np.exp(-step / (up if to > m[name] else down or up)))

    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    if ear.beat and drive > 0.3 or s.drop:
        m["hit"], m["way"] = 1.0, -m["way"]             # flat on one kick, tall on the next
    else:
        m["hit"] *= np.exp(-step / 0.45)
    m["snare"] = 1.0 if ear.snap and m["snare"] < 0.3 else m["snare"] * np.exp(-step / 0.5)
    pinch = float(np.clip((16 - s.togo) / 13, 0, 1))
    falling = s.storm > 0.62 or s.since < 8
    if s.drop:
        m["open"], m["fall"] = 0.0, 1.0
        m["two"] = m["tumble"] = float(s.drops >= 2)
    if m["was"] and not falling:
        m["squash"] = 1.0                               # the catch at the bottom
    m["was"] = falling
    m["open"] += step
    m["squash"] *= np.exp(-step / 2.5)
    floating = s.drops > 0 and drive < 0.5 and s.calm > 6 and s.togo > 20
    ease("fall", 1.0 if falling else 0.0, 0.25, 1.5)
    fall = m["fall"]
    scene = (s.scene + 3 * (s.drops >= 2)) % 4           # the second fall starts split and tumbling
    ease("two", 1.0 if falling and scene in (1, 3) else 0.0, 0.7)
    ease("tumble", 1.0 if falling and scene in (2, 3) else 0.0, 1.0)
    m["sway"] += step * (0.35 + 0.35 * drive)
    m["orbit"] += step * (0.10 + 0.16 * drive)
    m["roll"] += step * 0.10 * m["tumble"]
    sway = m["sway"]
    u, v, front = f.state["u"], f.state["v"], f.state["front"]
    light = np.zeros((f.cube.n, 3), np.float32)

    def add(mask, colour, gain=1.0):
        light[:] += (mask * gain)[:, None].astype(np.float32) * colour

    # --- things going past: lift floors on the ground, long cold streaks in the fall --------------
    if ear.beat and drive > 0.35 and pinch < 0.5:
        m["rings"] = m["rings"][-4:] + [-1.15]
    speed = 0.75 + 0.75 * fall
    m["rings"] = [r + step * speed for r in m["rings"] if r < 2.6]
    if m["rings"]:
        a = m["roll"] * 2 * np.pi
        way = np.array([np.sin(a), np.cos(a), 0.0], np.float32)
        q = f.state["pos"] @ way
        tail = 0.16 + 0.75 * fall
        streak = np.zeros(f.cube.n, np.float32)
        for r in m["rings"]:
            back = (r - q) / tail
            np.maximum(streak, np.where((back > 0) & (back < 1), 1 - 0.85 * back, 0), out=streak)
        flat = np.where(g.post | g.corner, 1.0, 0.8 * m["tumble"])
        add(streak * flat * front ** 3, c["streak"], (0.45 + 0.55 * fall) * (1 - 0.5 * h.shine * (1 - fall)))

    # --- the clamps: rows of cold lights on the posts --------------------------------------------
    if fall < 0.95:
        want = CLAMPS * min(1.0, s.togo / 30) if s.togo < 30 else CLAMPS - (s.opened // 8) % CLAMPS
        m["clamps"] = float(np.ceil(want))
        held = f.state["bead"] >= CLAMPS - m["clamps"]
        edge = f.state["bead"] == CLAMPS - m["clamps"]   # the next one to go is the one that blinks
        add(f.state["beadmask"] * held * (0.30 + 0.7 * edge * m["snare"]) * front, c["clamp"], (1 - fall) * alive)
    if m["open"] < 2.0:                                  # and all of them flung open
        gone = m["open"] * 0.9
        add((np.abs(np.abs(g.y) - gone) < 0.16) * (g.post | g.corner), c["clamp"], 1.0 - m["open"] / 2.0)

    # --- the flame, while there is weight -------------------------------------------------------
    burn = (1 - fall) * (0.0 if floating else 1.0)
    if burn > 0.02:
        ease("tall", 0.40 + 0.12 * drive + 0.24 * h.level + 0.16 * m["hit"] * drive, 0.15, 0.6)
        tall = m["tall"] * (1 - 0.72 * pinch) * (1 - 0.6 * m["squash"])
        lick = 0.10 * np.sin(9 * v - 5.1 * sway) + 0.07 * np.sin(17 * v - 9.7 * sway + 2 * u)
        lean = (0.75 * np.sin(0.9 * sway) + 0.25 * np.sin(2.3 * sway)) * v
        # half its width at each height. The shoulders reach the posts, the tip the top rail.
        wide = (1.12 * (1 - 0.45 * pinch) + 0.5 * m["squash"]) * np.clip(1 - v / max(0.15, 1.25 * tall), 0, 1) ** 0.9
        room = wide + lick * (0.4 + v) - np.abs(u - lean)
        body = np.clip(room * 14, 0, 1) * (wide > 0.02)
        heat = np.clip(room * 2.2, 0, 1)[:, None]
        root = np.clip(1 - v / 0.07, 0, 1)[:, None] * (0.15 + 0.6 * pinch)
        tone = (c["edge"] + (c["flame"] - c["edge"]) * heat) * (1 - root) + c["root"] * root
        shine = (0.50 + 0.25 * h.level + 0.25 * m["hit"] * drive) * (1 - 0.35 * pinch)
        light += tone * (body * f.state["hearth"] * burn * shine * alive)[:, None]

    # --- the ball, when there is none ------------------------------------------------------------
    round_ = max(fall * float(np.clip((m["open"] - 0.30) * 12, 0, 1)), 0.75 * floating)
    if round_ > 0.02:
        o, two = m["orbit"] * 2 * np.pi, m["two"]
        beat = 0.5 * m["hit"] + 0.3 * ear.rumble + 0.35 * h.level
        way = np.array([0.72 * np.cos(o), 0.62 * np.sin(1.5 * o), 0.45 * np.sin(o)], np.float32) * two
        home = np.array([0.15 * np.sin(o), 0.05 * np.sin(1.5 * o) * (1 + 1.0 * fall + 2.0 * floating), 0.08], np.float32)
        # its bar on each edge grows by over a quarter of the edge on a kick, and it squashes flat or tall
        r = np.sqrt(3.38 + (0.28 + 0.12 * beat + 0.44 * m["hit"] * fall) ** 2) * (1 - two) + (1.36 + 0.06 * beat + 0.20 * m["hit"]) * two
        q = 0.07 * m["way"] * m["hit"] * fall
        home, way = home * (1, 1 + q, 1), way * (1, 1 + q, 1)
        p = f.state["xyz"] * np.array([1 - q, 1 + q, 1 - 0.5 * q], np.float32)
        d = np.sqrt(np.square(p - home - way).sum(1))
        if two > 0.02:
            d = np.minimum(d, np.sqrt(np.square(p - home + way).sum(1)))
        depth = r - d
        core = np.clip(depth * 40, 0, 1)
        rim = np.clip(1 - np.abs(depth - 0.018) / 0.034, 0, 1)
        dim = 1 - 0.70 * core * fall                    # the streaks pass behind it
        light *= dim[:, None]
        add(core * (0.6 + 0.4 * front), c["ball"], round_ * (0.80 + 0.20 * m["hit"]) * alive)
        add(core * front, c["skin"], round_ * fall * 0.40 * m["hit"] * alive)
        add(rim * (0.5 + 0.5 * front), c["skin"], round_ * (0.75 + 0.25 * h.level) * alive)
        if scene == 3 and fall > 0.5:                   # it remembers being yellow
            heart = np.clip((depth - 0.05) * 30, 0, 1) * m["snare"]
            light *= (1 - 0.9 * heart)[:, None]             # clean yellow, not yellow over blue
            add(heart * front, c["flame"], 0.9)

    # --- the drop itself: the flame fills the front, then tears off upwards in white ----------------
    if m["open"] < 0.6:
        torn = m["open"] / 0.45 * 1.35 - 0.25
        over = np.clip((v - torn) * 12, 0, 1) * (g.z > 0.7)
        white = np.clip(1 - (v - torn) / 0.30, 0, 1)[:, None]
        light *= (1 - over)[:, None]
        light += (c["flame"] * (1 - white) + c["streak"] * white) * over[:, None]

    rgb += light * max(s.light, 0.75 * s.hero_light * (pinch > 0))
