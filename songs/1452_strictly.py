"""Table football. Four straight rods run across the cube, two of burgundy men and two of navy, three
hard blocks to a rod. The men may only slide along their line and spin on it. A white ball goes from
row to row in short clipped passes, one for each hit of the break. At the drop the rods whirl round in
strict turn, their paddles sweeping the end frames, and every eight beats the ball is hammered into the
back wall and the net shakes. From the second drop two balls are in play and both teams whirl at once.
The crowd is on its feet as long as the drums play: the posts are scarves in the two teams' colours, burgundy left and
navy right, held higher the louder the bass and jumping on every kick, and each snare is a shot that ripples the front net."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Strictly", "artist": "Commix", "bpm": 174, "seconds": 390}
SWATCHES = {"burgundy": "#d0002c", "navy": "#0a2cff", "ball": "#ffffff", "net": "#cfe6ff", "steel": "#5a6a80"}
TAU = 2 * np.pi
# The rods along x, in the order the ball meets them: floor front, roof front, roof back, floor back
RODS = np.array([[-1.2, -1.2], [1.2, -1.2], [1.2, 1.2], [-1.2, 1.2]], np.float32)      # y, z
MEN = np.array([-0.78, 0.0, 0.78], np.float32)


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    at = Place(cube)
    side = np.abs(x) > 1.0                                  # the two end frames, where the ball crosses
    on, reach, angle = [], [], []
    rod = (np.abs(y) > 0.98) & (np.abs(z) > 0.98) & ~at.post
    for ry, rz in RODS:
        on.append((rod & (y * ry > 0) & (z * rz > 0)))
        reach.append(np.hypot(y - ry, z - rz))
        angle.append((np.arctan2(z - rz, y - ry) / TAU) % 1.0)
    fans = np.flatnonzero((np.abs(x) > 0.98) & (np.abs(z) > 0.98))
    front = np.flatnonzero(z > 0.98)
    return {
        "fans": fans, "home": x[fans] < 0, "tall": (y[fans] + 1.3) / 2.6, "place": np.where(z[fans] > 0, 0.0, 0.5) + at.lane[fans] * 0.12,
        "front": front, "weave": np.floor((x[front] + y[front]) / 0.11) % 2 == 0, "shots": [], "jump": 0, "since": 9.0, "bass": 0.0,
        "hero": Hero("drums"), "score": Score(), "x": x, "y": y, "z": z,
        "on": [np.flatnonzero(o) for o in on], "reach": np.array(reach, np.float32), "angle": np.array(angle, np.float32),
        "side": side, "ends": np.flatnonzero(side), "wall": z > 0.98, "wide": np.maximum(np.abs(x), np.abs(y)),
        "mesh": (np.floor((x + y) / 0.11) % 2 == 0),
        "slide": np.zeros(4), "aim": np.zeros(4), "spin": np.zeros(4), "turns": np.zeros(4),
        "row": np.array([0, 2]), "was": np.array([3, 1]), "end": np.array([1.0, -1.0]), "go": np.array([9.0, 9.0]),
        "goal": 9.0, "step": 1, "kicks": 0,
    }


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    if f.discontinuity:
        v.update(goal=9.0)
        v["shots"].clear()
        v["go"][:] = 9.0
        v["spin"][:] = 0.0
    way = 0.0 if f.freeze else -1.0 if f.reverse else 1.0
    beats = f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    storm = s.storm > 0.6 and s.drops > 0
    calm = s.drive < 0.4 and not storm
    both = s.drops > 1 and storm
    count = s.ear.beats - (s._began if storm else 0)

    # --- the ball: one pass for each hit -------------------------------------------
    v["go"] += beats
    v["goal"] += beats
    shot = s.drop or storm and s.ear.beat and count % 8 == 0
    if shot:
        v["goal"] = 0.0
    if h.note and v["go"][0] > 0.30 and v["goal"] > 0.9:
        v["kicks"] += 1
        if v["kicks"] % 7 == 0:
            v["step"] = -v["step"]                          # played back the other way
        for k in range(2 if both else 1):
            v["was"][k] = v["row"][k]
            v["row"][k] = (v["row"][k] + (v["step"] if k == 0 else -v["step"])) % 4
            v["go"][k] = 0.0
            if s.ear.snap:
                v["end"][k] = -v["end"][k]
            v["spin"][v["was"][k]] = 1.0                    # the man who kicked it flicks round
        v["aim"][:] = 0.30 * np.sin(np.arange(4) * 2.4 + v["kicks"] * 1.9)

    # --- the rods: they slide in jerks, and whirl in turn ---------------------------
    v["slide"] += (v["aim"] - v["slide"]) * (1 - np.exp(-beats / 0.18))
    v["spin"] *= np.exp(-beats / 0.35)
    turn = s.ear.beats % 4
    whirl = np.zeros(4)
    if storm or s.drive * alive > 0.5:
        whirl[turn] = 1.0
        if s.since < 4:                                     # the first bar: everybody at once
            whirl[:] = 1.0
        if both:
            whirl[(turn + 2) % 4] = 1.0
    v["turns"] = (v["turns"] + way * beats * (whirl * 1.0 + v["spin"] * 0.35)) % 1.0
    x = v["x"]
    for r in range(4):
        team = c["burgundy"] if r % 2 == 0 else c["navy"]
        on = v["on"][r]
        gap = np.abs(x[on][:, None] - (MEN + v["slide"][r]).astype(np.float32)).min(axis=1)
        busy = max(whirl[r], v["spin"][r])
        # Spinning on the rod, a man shows his front, his edge, his back
        face = 0.55 + 0.45 * np.cos(TAU * v["turns"][r] * 2)
        size = 0.17 * (0.45 + 0.55 * face) if busy > 0.15 else 0.17
        men = (gap < size) * 1.0
        rest = 0.34 if calm else 0.60 if not storm else 0.70
        rgb[on] += (men * (rest + (1.0 - rest) * busy) * alive)[:, None] * team
        if not calm:
            rgb[on] += ((gap >= size + 0.03) * (0.16 * alive))[:, None] * c["steel"]
        if whirl[r]:                                        # the paddle sweeps through both end frames
            e = v["ends"]
            reach, behind = v["reach"][r][e], (v["turns"][r] - v["angle"][r][e]) % 1.0
            # a hard bright edge with a shorter solid wedge of colour behind it
            blade = np.where(behind * TAU * reach < 0.32, 1.0, 0.6 * (behind < 0.21)) * (reach < 2.7)
            add(rgb, team, blade * alive, e)

    # --- the crowd: scarves on the posts, and a net that every snare hits --------------
    go = s.drive * alive * (0.7 + 0.3 * s.storm)
    v["bass"] += (s.ear.rumble - v["bass"]) * (1 - np.exp(-f.dt / (0.03 if s.ear.rumble > v["bass"] else 0.15)))
    v["since"] += beats
    if s.ear.kick:
        v["jump"], v["since"] = v["jump"] + 1, 0.0
    if s.ear.snap and go > 0.3:                             # into one corner of the net, then another
        cx, cy = ((0.9, 0.7), (-0.9, -0.5), (-0.8, 0.8), (0.7, -0.8))[v["kicks"] % 4]
        net = v["front"]
        v["shots"] = v["shots"][-1:] + [[0.0, np.hypot(v["x"][net] - cx, v["y"][net] - cy)]]
    if go > 0.05:
        up = 0.5 * (v["jump"] - np.exp(-v["since"] / 0.12))
        held = np.clip((0.30 + 0.80 * v["bass"] - v["tall"]) * 20, 0, 1)
        stripe = (v["tall"] * 4.5 - up + v["place"]) % 1.0 < 0.55
        for tone, who in (("burgundy", v["home"]), ("navy", ~v["home"])):
            add(rgb, c[tone], held * stripe * who * 0.85 * go, v["fans"])
        for one in v["shots"]:
            one[0] += beats
            behind = 0.15 + 2.2 * one[0] - one[1]
            ring = np.clip(behind * 14, 0, 1) * np.clip(1 - behind / 0.45, 0, 1) * v["weave"]
            add(rgb, c["net"], ring * np.clip(1.5 - one[0], 0, 1) * 0.8 * go, v["front"])
        v["shots"] = [one for one in v["shots"] if one[0] < 1.5]

    # --- the goal: the back wall takes it, and the net shakes outwards ---------------
    t = v["goal"]
    if t < 3.5:
        front = 0.75 + 0.75 * (1 - np.exp(-t / 0.25))
        net = v["wall"] * v["mesh"] * (v["wide"] < front)
        shake = np.exp(-t / 1.1) * (0.75 + 0.25 * np.cos(TAU * t * 1.0))
        add(rgb, c["net"], net * shake)
        hit = v["wall"] * (np.abs(v["wide"] - front) < 0.13) * np.exp(-t / 0.7)
        add(rgb, c["net"], hit)

    rgb *= s.light

    # --- the ball, always whitest -----------------------------------------------------
    for k in range(2 if both else 1):
        go = min(1.0, v["go"][k] / 0.28)                    # hard and short, then dead still
        a, b = RODS[v["was"][k]], RODS[v["row"][k]]
        by, bz = a + (b - a) * go
        near = np.maximum(np.abs(v["y"] - by), np.abs(v["z"] - bz)) < 0.17
        trail = np.zeros(len(x), bool)
        if go < 1:                                          # a clipped streak back to the boot
            lo, hi = np.minimum(a, (by, bz)) - 0.17, np.maximum(a, (by, bz)) + 0.17
            trail = (v["y"] > lo[0]) & (v["y"] < hi[0]) & (v["z"] > lo[1]) & (v["z"] < hi[1]) & v["side"]
        end = x * v["end"][k] > 0.98
        ball = np.maximum(near & end, 0.45 * (trail & end))
        ball = ball * alive * s.hero_light * (0.75 + 0.25 * np.exp(-v["go"][k] / 0.4))
        rgb *= (1 - ball)[:, None]
        rgb += ball[:, None] * c["ball"]
