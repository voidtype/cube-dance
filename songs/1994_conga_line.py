"""A conga line that takes over the building. Fat blocks of tomato, lime and plum shuffle along the frame,
one, two, three, and on four they all stop dead and kick: legs shoot out along every edge the line isn't using.
It starts as one dancer on each side and somebody grabs on behind every four bars. The voice puts a white-hot spotlight on one dancer
at a time. Before the drop the line falls away to a last pair, then the head catches the tail: a closed ring with nobody
leading, twice as quick, turning round every eight beats and moving to another part of the building every eight bars."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dance - The Young Punx Mix", "artist": "Medcab, The Young Punx", "bpm": 130.01, "seconds": 432}
SWATCHES = {"tomato": "#ff2a10", "lime": "#9cff08", "plum": "#b010c8", "spot": "#fff2d8"}
SLOTS = 6                 # places in a line four edges long
GAP = 4 / SLOTS
# Each floor plan is a set of closed walks round the corners, and which way each one goes
PLANS = (((1, 5, 7, 3), 1), ((0, 4, 6, 2), -1)), (((1, 5, 7, 3, 2, 6, 4, 0), 1),), \
        (((1, 5, 4, 0), 1), ((3, 7, 6, 2), -1))


def _along(cube, a, b):
    """How far each light is from the edge a-b, and how far along it."""
    p, q = cube.corner_xyz[a], cube.corner_xyz[b]
    t = np.clip((cube.xyz - p) @ (q - p) / float((q - p) @ (q - p)), 0, 1)
    return np.linalg.norm(cube.xyz - p - t[:, None] * (q - p), axis=1), t


def setup(cube):
    every = [(a, a | bit) for a in range(8) for bit in (1, 2, 4) if not a & bit]
    plans = []
    for plan in PLANS:
        walks = [(ring[k], ring[(k + 1) % len(ring)], k, way) for ring, way in plan for k in range(len(ring))]
        used = {tuple(sorted(w[:2])) for w in walks}
        legs = [e for e in every if e not in used]
        far, u, way = [], [], []
        for a, b, k, w in walks:
            d, t = _along(cube, a, b)
            far.append(d); u.append(k + t); way.append(np.full(cube.n, w))
        gaps = [_along(cube, a, b) for a, b in legs]
        far += [d + 0.02 for d, _ in gaps]
        best = np.argmin(far, axis=0)
        line = best < len(walks)
        pick = np.minimum(best, len(walks) - 1), np.arange(cube.n)
        arm = np.array([1 - np.abs(2 * t - 1) for _, t in gaps])[np.maximum(best - len(walks), 0), np.arange(cube.n)]
        plans.append({"line": line, "u": np.array(u)[pick].astype(np.float32), "way": np.array(way)[pick].astype(np.float32),
                      "arm": np.where(line, 9.0, arm).astype(np.float32)})
    return {"hero": Hero("voice", 300, 1500), "score": Score(), "at": Place(cube), "plans": plans,
            "pos": 0.0, "count": 0, "leg": 0.0, "spot": 0, "glow": 0.0, "size": 1.0, "hop": 0.0}


def render(f, rgb):
    st, h, a = f.state, f.state["hero"], f.audio
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["count"], st["leg"], st["glow"] = 0, 0.0, 0.0
    if s.drop:
        st["count"] = 0
    elif ear.beat:
        st["count"] += 1
    four = st["count"] % 4
    wild = s.since < 900 and s.drive > 0.5          # the ring has closed
    calm = s.drive < 0.4

    # one, two, three: a quick shove, then still. Four: nobody moves, everybody kicks
    if calm:
        st["pos"] += 0.09 * beats                   # arms round shoulders, swaying along
        kicking = False
    else:
        kicking = four == 3 or wild and four == 1 and st["count"] % 8 > 3
        if not (four == 3) and a.beat < 0.5:
            turn = -1 if wild and st["count"] // 8 % 2 else 1
            st["pos"] += turn * (0.5 if wild else 0.3) * 2 * beats
    goal = 1.05 if kicking and a.beat < 0.72 else 0.0
    st["leg"] += (goal - st["leg"]) * (1 - np.exp(-beats / (0.07 if goal else 0.14)))
    st["hop"] = 1.0 if ear.beat else st["hop"] * np.exp(-beats / 0.3)

    # how many have joined
    if wild:
        n = SLOTS
    elif calm:
        n = 4 if s.since < 900 else 3
    else:
        n = min(SLOTS, 2 + s.opened // 16)
    if s.togo < 16:
        n = min(n, max(1, int(np.ceil(n * s.togo / 16))))

    if h.note:
        st["spot"], st["glow"] = (st["spot"] + 1) % max(n, 1), 1.0
    st["glow"] = max(st["glow"] * np.exp(-beats / 0.9), 0.75 * h.level * h.on)

    plan = st["plans"][(s.scene + (1 if wild else 0)) % 3]
    rel = (plan["u"] * plan["way"] - st["pos"]) % 4.0
    slot = np.minimum((rel / GAP).astype(int), SLOTS - 1)
    off = np.abs(rel - (slot + 0.5) * GAP)
    width = np.full(SLOTS, 0.125 if calm else 0.135 + 0.055 * st["hop"], np.float32)
    # the line runs back from its head, so the ones who aren't here yet are the tail
    here = np.arange(SLOTS) >= SLOTS - n
    star = SLOTS - 1 - st["spot"] % max(n, 1)
    width[star] += 0.09 * st["glow"]
    if wild and s.since < 4:
        width += 0.10 * (1 - s.since / 4)           # the head grabs the tail
    look = np.stack([f.colour[("tomato", "lime", "plum")[k % 3]] for k in range(SLOTS)])
    look = look * (0.62 if calm else 0.68 + 0.32 * st["hop"])
    on = np.clip((width[slot] - off) / 0.015, 0, 1) * plan["line"] * here[slot]
    look[star] *= 1 - 0.9 * st["glow"]
    rgb += look[slot] * on[:, None]

    # the kick: legs out along every edge the line isn't on, one colour a bar
    if st["leg"] > 0.03:
        who = f.colour[("lime", "tomato", "plum")[st["count"] // 4 % 3]]
        leg = np.clip((st["leg"] - plan["arm"]) / 0.04, 0, 1) * (0.45 + 0.55 * (plan["arm"] > st["leg"] - 0.3))
        rgb += leg[:, None] * who
    rgb *= s.light
    mine = on * (slot == star) * st["glow"] * s.hero_light
    rgb += mine[:, None] * f.colour["spot"]
