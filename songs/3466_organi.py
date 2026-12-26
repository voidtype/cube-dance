"""An organic chemist drawing in chalk on black glass. A white zigzag chain walks along the edges one bond a beat,
hopping between the two sides of each truss, with a red dot of oxygen or a blue one of nitrogen sprouting where it
turns. The drop makes it bite its tail: six edges of the cube really do make a six-sided ring, and it slams shut,
its double bonds flipping on the beat and a circle of light spinning round it. Then more rings lock on."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "organi", "artist": "", "bpm": 120.0, "seconds": 392}
SWATCHES = {"chalk": "#fff4e0", "oxygen": "#ff2412", "nitrogen": "#1f46ff", "sulphur": "#ffc400"}
WALK = (3, 1, 5, 7, 6, 4, 5, 1, 0, 2, 3, 7)  # the way the chain goes, back to the front every few bonds
RINGS = (0b111, 0b011, 0b001, 0b101)  # each ring leaves out this corner and the one across from it
BONDS = 5  # to an edge


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    axis = np.abs(p).argmin(axis=1)
    bit = np.array([4, 2, 1])
    sign = ((p > 0) * bit).sum(axis=1)
    low = np.where(sign & bit[axis], sign - bit[axis], sign)
    high = low | bit[axis]
    signs = np.array([[1 if k & b else -1 for b in (4, 2, 1)] for k in range(8)], float)
    # which of a truss's two sides a light is on, seen from the front where it can be
    look = np.where(axis == 0, np.abs(g.y), np.abs(g.x))
    outer = look > 0.885
    rings = []
    for skip in RINGS:
        gone = (skip, 7 - skip)
        d = signs[skip] / np.sqrt(3)
        e1 = np.cross(d, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        turn = np.arctan2(p @ e2, p @ e1) / TAU % 1.0
        bond = ~np.isin(low, gone) & ~np.isin(high, gone) & ~g.corner
        atom = ~np.isin(g.near, gone) & g.corner
        mid = (signs[low] + signs[high]) / 2
        sixth = np.round(np.arctan2(mid @ e2, mid @ e1) / TAU * 6 - 0.25).astype(int) % 2
        rings.append({"turn": turn.astype(np.float32), "bond": bond, "atom": atom, "odd": sixth})
    legs = []
    for k, a in enumerate(WALK):
        b = WALK[(k + 1) % len(WALK)]
        idx, along = cube.route(a, b)
        # the same leg with left and right swapped, for the second chain
        jdx, jalong = cube.route(a ^ 4, b ^ 4)
        legs.append(((idx, along.astype(np.float32), outer[idx]), (jdx, jalong.astype(np.float32), outer[jdx])))
    return {
        "hero": Hero("stab"), "score": Score(fade=False), "rings": rings, "legs": legs, "outer": outer,
        "gap": g.gaps.min(axis=1).astype(np.float32), "near": g.near, "arm": g.arm.astype(np.float32),
        "chalk": (0.55 + 0.45 * (g.grain > 0.25)).astype(np.float32),
        "fore": np.where(g.z > 0, 1.0, 0.7).astype(np.float32),
        "head": 0.0, "goal": 0.0, "long": 0.6, "spin": 0.0, "flip": 0, "swell": 0.0, "clap": 0.0,
        "sprout": np.zeros(8), "kind": np.zeros(8, int), "count": 0, "ringing": 0.0, "at": 0,
        "loud": 0.0, "usual": 0.0, "most": 1e-3, "since": 999.0, "drops": 0, "began": 0, "low": 0.0,
    }


def paint(rgb, mask, tone):
    rgb += np.multiply.outer(mask.astype(np.float32), tone)


def chain(rgb, st, side, power, c):
    """Bonds behind the head, zig on one side of the truss and zag on the other."""
    n = len(WALK)
    head = st["head"] + side * n / 2  # half a walk apart, so one of them is always at the front
    for k, pair in enumerate(st["legs"]):
        idx, along, outer = pair[side]
        behind = (head - (k + along)) % n
        if behind.min() > st["long"]:
            continue
        zig = np.floor(along * BONDS).astype(int) % 2 == 0
        on = (behind < st["long"]) & (zig == outer)
        tip = behind < 0.10
        rgb[idx] += np.multiply.outer(on * st["chalk"][idx] * (1 - 0.6 * behind / st["long"]) + tip, c["chalk"]) * power


def ring(rgb, st, which, power, closed, c, tone):
    """One six-sided ring: single bonds outside, every other one doubled, and the circle spinning inside."""
    r = st["rings"][which]
    apart = 1 - 2 * np.abs((r["turn"] - 0.12) % 1.0 - 0.5)  # 0 where the ends meet
    shut = apart >= 0.75 * (1 - closed)
    double = r["odd"] == st["flip"] % 2
    body = r["bond"] & shut & (st["outer"] | double)
    paint(rgb, body * st["chalk"] * st["fore"] * np.where(double, 1.0, 0.45), tone * power)
    atom = r["atom"] & shut & (st["gap"] < 0.075 + 0.11 * st["swell"])
    paint(rgb, atom * st["fore"], tone * (power * (0.55 + 0.45 * st["swell"])))
    # the circle: three short arcs, running round
    arc = (r["bond"] | r["atom"]) & (((r["turn"] - st["spin"]) * 3) % 1.0 < 0.22) & shut
    return arc


def weigh(f, st, ear, beats):
    """This song steps up in weight without a proper breakdown, so listen for the step itself. True as it lands."""
    wave, dt = f.audio.wave, f.dt
    st["since"] = min(999.0, st["since"] + beats)
    if wave is None or len(wave) < 32 or dt <= 0:
        return ear.drop
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / (0.25 if now > st["loud"] else 0.5)))
    step = st["loud"] > 1.22 * st["usual"] and st["count"] > 40 and st["since"] > 24 and (ear.beat or ear.kick)
    st["usual"] += (st["loud"] - st["usual"]) * (1 - np.exp(-dt / 5.0))
    st["most"] = max(st["usual"], st["most"] * np.exp(-dt / 90), 1e-3)
    st["low"] = st["low"] + beats if st["loud"] < 0.72 * st["most"] else 0.0
    return bool(step and st["loud"] > 0.8 * st["most"])


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(0.25, f.dt / s.span)
    if f.discontinuity:
        st.update(head=0.0, goal=0.0, long=0.6, ringing=0.0, swell=0.0, clap=0.0, count=0,
                  loud=0.0, usual=0.0, since=999.0, drops=0, began=0, low=0.0)
        st["sprout"][:] = 0
    if weigh(f, st, ear, beats):
        st["since"], st["began"], st["low"] = 0.0, ear.beats, 0.0
        st["drops"] += 1
    since, quiet = st["since"], st["low"] > 3
    alive = min(1.0, 3 * f.energy)
    going = float(np.clip(1.5 * s.drive, 0, 1)) * (0.25 if quiet else 1.0)

    # --- the hand that draws
    if ear.beat:
        st["count"] += 1
        st["flip"] += 1
        st["goal"] += (2.0 if s.drive > 0.5 else 1.0) / BONDS
    if ear.kick or ear.beat and s.drive > 0.5:
        st["swell"] = 1.0
    if ear.snap:
        st["clap"] = 1.0
    if h.note or ear.snap and s.drive > 0.5:  # a side branch sprouts at the next corner
        st["at"] = (st["at"] + 3) % 8
        st["sprout"][st["at"]] = 1.0
        st["kind"][st["at"]] ^= 1
    st["swell"] *= np.exp(-beats / 0.40)
    st["clap"] *= np.exp(-beats / 0.30)
    st["sprout"] *= np.exp(-beats / 1.6)
    st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-beats * 7))
    st["spin"] += beats * (0.10 + 0.10 * going + 0.08 * h.level)
    want = 2.4 + min(2.6, st["count"] / 48) if going > 0.4 else 2.8
    st["long"] += (want - st["long"]) * (1 - np.exp(-beats / 3))
    bitten = st["drops"] > 0 and not quiet and s.drive > 0.2
    st["ringing"] += (float(bitten) - st["ringing"]) * (1 - np.exp(-beats / (0.15 if bitten else 1.0)))

    # --- the chain: and its fainter mirror image half a walk behind
    ringing = st["ringing"]
    scene = (ear.beats - st["began"]) // 32 % 6
    if st["drops"] >= 2:  # the second time there are two rings from the start
        scene = (1, 2, 4, 3, 5, 0)[scene]
    chasing = scene == 5 and since > 32
    drawn = max(1 - ringing, 0.9 if chasing else 0.0)
    if drawn > 0.03:
        level = drawn * alive * (0.42 + 0.15 * going + 0.30 * st["swell"] * going + 0.25 * chasing)
        chain(rgb, st, 0, level, c)
        chain(rgb, st, 1, level * (0.9 if chasing else 0.5), c)
        # each kick knocks on the carbon atoms nobody bothers to write down
        knock = st["gap"] < 0.05 + 0.10 * st["swell"]
        paint(rgb, knock * st["fore"], c["chalk"] * (0.6 * st["swell"] * going * drawn * alive))

    # --- the rings
    if ringing > 0.03 and not chasing:
        closed = float(np.clip(since / 1.0, 0, 1))
        power = ringing * alive * (0.60 + 0.40 * max(st["swell"], h.level))
        tones = (c["chalk"], c["sulphur"], c["nitrogen"], c["oxygen"])
        if scene == 0:
            show = [(0, 1.0, c["chalk"])]
        elif scene == 1:  # a second one locks on to its side
            show = [(0, 0.9, c["chalk"]), (1, 0.8, c["sulphur"])]
        elif scene == 2:  # a tile that rolls over every bar
            now = ear.beats // 4 % 4
            show = [(now, 1.0, tones[now]), ((now - 1) % 4, 0.25, c["chalk"])]
        elif scene == 3:  # two that take turns, beat about
            show = [(2, 1.0 if ear.beats % 2 else 0.2, c["oxygen"]), (1, 0.2 if ear.beats % 2 else 1.0, c["chalk"])]
        elif scene == 4:  # the floor is tiled
            show = [(3, 0.8, c["nitrogen"]), (1, 0.8, c["chalk"])]
        else:
            show = [(1, 1.0, c["chalk"])]
        arcs = np.zeros(len(rgb), bool)
        for which, much, tone in show:
            arc = ring(rgb, st, which, power * much, closed, c, tone)
            if much > 0.5:
                arcs |= arc
        spin = c["sulphur"] if scene in (0, 5) else c["chalk"]
        rgb[arcs] *= 0.2
        paint(rgb, arcs, spin * (1.1 * ringing * alive * (0.6 + 0.4 * h.level)))
        if since < 3:  # the bite, where the two ends meet
            r = st["rings"][0]["turn"]
            bite = np.abs((r - 0.12 + 0.5) % 1.0 - 0.5) < 0.07
            paint(rgb, bite, c["oxygen"] * (1.3 * np.exp(-max(0.0, since - 0.8) / 0.8) * (since > 0.7)))

    # --- oxygen and nitrogen on the ends of the side branches
    size = 0.16 * np.minimum(1, 1.5 * st["sprout"]) * (0.7 + 0.3 * going)
    dot = st["gap"] < size[st["near"]]
    glow = dot * np.sqrt(st["sprout"][st["near"]]).astype(np.float32)
    rgb *= (1 - 0.9 * glow)[:, None]
    kind = st["kind"][st["near"]] > 0
    paint(rgb, glow * kind, c["oxygen"] * (1.1 * alive))
    paint(rgb, glow * ~kind, c["nitrogen"] * (1.2 * alive))
    # the clap rubs a smear of chalk across the middles of the edges
    paint(rgb, (st["arm"] > 0.80) & st["outer"], c["chalk"] * (0.55 * st["clap"] * going * alive))
    rgb *= s.light
