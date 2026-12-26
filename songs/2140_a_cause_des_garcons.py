"""Paris teenagers doing the Tecktonik. Each upper corner is a boy's shoulder with a bent arm of two short hard sticks, one
fluoro yellow and one hot pink with a black wristband between. The sticks pivot in the corner: along the roof, over the
head, down the post behind the neck. One boy leads, and each sung syllable throws his arm into the next pose. The
others copy him a beat apart. When the beat goes they sulk, arms hanging down the posts. White trainers shuffle on the floor.
Before a drop only one boy is left, dimmer.
The drop loses the boys: white trainers stamp the whole floor, and long arms windmill at two opposite corners of the front
at once, yellow one way and pink the other, sweeping the roof and the floor. In the second drop all four front corners
windmill in canon, each throwing its arms out one beat after the last.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "A Cause Des Gar\u00e7ons (Riot In Belgium remix)", "artist": "Yelle", "bpm": 125.99, "seconds": 272}
SWATCHES = {"fluoro": "#e6ff00", "pink": "#ff0a8c", "trainer": "#dfe8ff", "sulk": "#5a0a78"}

BOYS = (7, 3, 2, 6)  # upper corners, in the order they copy
# poses of forearm and upper arm: 0 one way along the roof, 1 the other way, 2 down the post
POSES = ((0, 1), (1, 1), (2, 1), (1, 2), (0, 2), (2, 0), (1, 0), (0, 0))


def setup(cube):
    xyz = np.asarray(cube.xyz)
    boys = []
    for b in BOYS:
        arms = [cube.route(b, b ^ 4), cube.route(b, b ^ 1), cube.route(b, b ^ 2)]
        boys.append([(i, p.astype(np.float32)) for i, p in arms])
    knots = []
    for b in (7, 1, 3, 5):  # each knot: the frame seen down the diagonal from that front corner
        pole = np.asarray(cube.corner_xyz[b]) / (1.3 * np.sqrt(3))
        u = np.cross(pole, (0.0, 1.0, 0.0))
        u /= np.linalg.norm(u)
        v = np.cross(pole, u)
        away = np.linalg.norm(xyz - cube.corner_xyz[b], axis=1)
        near = np.flatnonzero(away < 3.6)
        knots.append((near, (xyz[near] @ u).astype(np.float32), (xyz[near] @ v).astype(np.float32), away[near].astype(np.float32)))
    floor = []
    for a, b in ((5, 1), (1, 0), (0, 4), (4, 5)):
        i, p = cube.route(a, b)
        floor.append((i, p.astype(np.float32)))
    return {
        "hero": Hero("voice"), "score": Score(), "boys": boys, "knots": knots, "floor": floor, "ground": np.flatnonzero(xyz[:, 1] < -1.0),
        "pose": np.zeros(4, int), "arms": np.tile(np.array([0.0, 0.0, 1.0]), (4, 2, 1)), "queue": [], "leader": 0, "moves": 0,
        "snap": np.zeros(4), "sulk": 0.0, "spin": 0.0, "kick": 0.0, "step": 0, "knot": 0.0, "since": 0.0, "slam": 0.0,
    }


def stick(rgb, arm, aim, start, end, tint, power):
    """One stick turning in the corner: it shortens on the edge it leaves and grows on the one it reaches."""
    for (i, p), share in zip(arm, aim):
        if share > 0.04:
            on = (p > start * share) & (p < end * share)
            rgb[i[on]] = np.maximum(rgb[i[on]], tint * power)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = dt / s.span
    awake = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["queue"].clear()
        st.update(knot=0.0, sulk=0.0)
    last = s.togo < 33 and not s.drop  # the eight bars before a drop
    storming = s.storm > 0.5 and s.drops > 0 and (not last or s.since < 8)
    sulking = s.calm > 3 and s.since > 8
    st["sulk"] += (float(sulking) - st["sulk"]) * (1 - np.exp(-beats / (1.5 if sulking else 0.3)))
    st["knot"] += (float(storming) - st["knot"]) * (1 - np.exp(-beats / (0.08 if storming else 0.8)))
    st["snap"] *= np.exp(-beats / 0.6)
    st["kick"] *= np.exp(-beats / 0.5)
    st["slam"] *= np.exp(-beats / 1.5)
    st["since"] += beats
    if s.drop:
        st["slam"] = 1.0
        st["queue"].clear()

    # --- floor: a pair of trainers, heel and toe, shuffling along one side ---
    if s.ear.beat:
        st["step"] += 1
        st["kick"] = 1.0
    n = st["step"]
    i, p = st["floor"][(n // 16) % 4]
    centre = 0.22 + 0.56 * abs((n % 16) / 8 - 1)
    apart = 0.05 + 0.07 * (n % 2)
    feet = (np.abs(p - centre - apart) < 0.028) | (np.abs(p - centre + apart) < 0.028)
    rgb[i[feet]] += c["trainer"] * (0.25 + 0.6 * st["kick"]) * awake * (1 - 0.8 * st["sulk"]) * (0.5 if last else 1)
    rgb *= s.light

    # --- the boys ---
    alone = 1 - st["knot"]
    if alone > 0.03:
        crowd = 1 if last or s.opened < 32 else 2 if s.opened < 64 else 4
        late = h.note or s.ear.beat and st["since"] > 2  # no words: keep dancing on the beat
        if late and st["since"] > 0.4 and not sulking:
            st["since"] = 0.0
            st["moves"] += 1
            if st["moves"] % 16 == 0:
                st["leader"] = (st["leader"] + 1) % 4
            if last:
                st["leader"] %= 2  # one of the two at the front
            for k in range(crowd):
                st["queue"].append([k * 1.0, (st["leader"] + k) % 4, st["moves"] % 8])
        for q in st["queue"]:
            q[0] -= beats
            if q[0] <= 0:
                st["pose"][q[1]] = q[2]
                st["snap"][q[1]] = 1.0
        st["queue"] = [q for q in st["queue"] if q[0] > 0]
        for k, arm in enumerate(st["boys"]):
            seen = max(st["sulk"] * 0.5, min(1.0, 0.08 + st["snap"][k] * 1.1) if st["snap"][k] > 0.02 else 0.0)
            if not last and not sulking and (k - st["leader"]) % 4 < crowd:
                seen = max(seen, 0.32)  # those who are dancing stay in sight between poses
            goal = (2, 2) if st["sulk"] > 0.5 else POSES[st["pose"][k]]
            for j in (0, 1):
                aim = st["arms"][k, j]
                to = np.zeros(3)
                to[goal[j]] = 1.0
                aim += (to - aim) * (1 - np.exp(-beats / (0.10 if j == 0 else 0.18) / (1 + 8 * st["sulk"])))
                aim /= np.linalg.norm(aim)
            if seen < 0.03:
                continue
            power = seen * alone * s.hero_light * awake * (0.6 if last else 1)
            yellow = c["fluoro"] + (c["sulk"] - c["fluoro"]) * st["sulk"]
            pink = c["pink"] + (c["sulk"] - c["pink"]) * st["sulk"]
            bent = st["pose"][k] in (1, 7) or st["sulk"] > 0.5  # straight arm: the forearm goes on where the other ends
            stick(rgb, arm, st["arms"][k, 1], 0.0, 0.34, pink, power)
            stick(rgb, arm, st["arms"][k, 0], 0.40 if bent else 0.0, 0.74 if bent else 0.42, yellow, power)

    # --- the knot: four pairs of arms windmilling about one corner ---
    if st["knot"] > 0.03:
        pushy = 1.0 + 0.8 * h.level
        st["spin"] += beats * np.pi / 8 * (0.55 + 1.5 * np.exp(-3 * (f.audio.beat % 1.0))) * pushy / 1.4
        canon = s.drops % 2 == 0
        first = (int(s.scene) % 2) * 2
        power = st["knot"] * s.hero_light * awake
        for n in range(4) if canon else (first, first + 1):
            near, u, v, away = st["knots"][n]
            if canon:  # one beat apart: the arms shoot out on this corner's beat and draw in again
                turn = (0, 2, 1, 3)[n]  # round the front face
                late = (s.since - turn) % 4 if s.since >= turn else 9.0
                throw = np.exp(-late / 1.1)
                reach, bright = 0.9 + 2.0 * throw + 0.3 * h.level, 0.45 + 0.55 * throw
                spin = st["spin"] - turn * np.pi / 8
            else:
                reach, bright = 3.2 + 0.4 * st["slam"], 0.82 + 0.18 * s.ear.thump
                spin = st["spin"] + n * np.pi / 4
            way = 1 if n % 2 == 0 else -1
            thick = 0.13 + 0.05 * away + 0.04 * s.ear.thump + 0.08 * st["slam"]  # the sticks widen towards the hand
            close = (away < reach) & (np.abs(away - 0.55 * reach) > 0.08)  # the black wristband
            for k in range(3):  # two arms of this corner's colour, and one of the other's going against them
                a = (way if k < 2 else -way) * spin + (0.0, np.pi / 2, np.pi / 4)[k]
                on = near[close & (np.abs(u * np.sin(a) - v * np.cos(a)) < thick)]
                rgb[on] = c["fluoro" if (k < 2) == (way > 0) else "pink"] * (power * bright)

    # --- all the trainers at once: the whole floor on the drop, softer on the first beat of each bar after it
    if storming:
        stamp = max(np.exp(-s.since / 0.8), 0.45 * np.exp(-(s.since % 4) / 0.5))
        if stamp > 0.05:
            rgb[st["ground"]] = np.maximum(rgb[st["ground"]], c["trainer"] * (stamp * s.hero_light * awake))
