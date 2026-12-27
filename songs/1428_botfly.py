"""A tin robot fly. Its body is a black block cut out of the light, with a honeycomb of red dots for eyes and
two smoky wings, flat sheets that show only where they slice the frame and blur wider as the hats get busy.
It darts in dead straight lines from corner to corner, leaving a cold streak, and stops dead. The drop lands
it full size: two whole posts and the roof between them turn into its striped white and orange body, with
big red eyes in the corners. After two bars that breaks up into dashes and it settles on one corner brace, where it screws itself in: a quarter turn a beat, the copper thread biting further
along the three edges each time, and every growl of the bass squirts sparks. Every eight bars it breaks
through and moves house. The quiet part is what it sees, a dark cube of red dots. From the second drop the
thread takes hold of the whole cube, one huge copper screw going down in quarter turns. The last time it
lands on the far side and beats both wings across whole faces.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Botfly", "artist": "Audio", "bpm": 174.0, "seconds": 402}
SWATCHES = {"eye": "#ff0418", "wing": "#8b93bd", "copper": "#ff6a1c", "hot": "#fff0c8", "steel": "#b8dcff"}
E = 1.15
HOUSES = (7, 4, 3, 5)  # the corners it screws into, in turn
SIDES = ((2, 1), (0, 1), (0, -1), (2, -1))  # the side of the cube its whole body lands on, drop by drop


def nth(f, s):
    """Which drop this is: the deck knows how many choruses went by, otherwise count what was heard."""
    song = f.track
    if song is None or not song.phrases or song.elapsed is None:
        return max(1, s.drops), False
    was, n, total = "", 0, 0
    for p in song.phrases:
        if p.kind == "chorus" and was != "chorus":
            total += 1
            n += p.time <= song.elapsed + 0.5
        was = p.kind
    return max(1, n), n == total and total > 1


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    corner = (np.sign(cube.corner_xyz) * E).astype(np.float32)
    comb = np.zeros(cube.n, bool)  # every third light, shifted from strip to strip: a honeycomb
    place = np.zeros(cube.n, np.float32)
    for i, run in enumerate(cube.runs):
        n = np.arange(run.stop - run.start)
        comb[run] = (n + 2 * (i % 2)) % 4 < 2
        place[run] = n
    drill = []
    for j in range(8):
        d = xyz - corner[j]
        axis = -np.sign(corner[j]) / np.sqrt(3)  # straight into the middle of the cube
        side = np.cross(axis, [0, 1, 0]); side /= np.linalg.norm(side)
        up = np.cross(axis, side)
        flat = np.abs(d) < 0.24
        arm = np.where(flat.sum(axis=1) >= 2, np.abs(d).max(axis=1), 9)  # metres along its own three edges
        drill.append(dict(angle=np.arctan2(d @ up, d @ side).astype(np.float32), arm=arm.astype(np.float32),
                          which=np.abs(d).argmax(axis=1), far=np.sqrt((d * d).sum(axis=1))))
    grain = cube.rng.random((40, 3, 64)).astype(np.float32)
    bodies = []
    for axis, sign in SIDES:
        deep, wide, y = sign * xyz[:, axis], xyz[:, 2 - axis], xyz[:, 1]
        body = np.flatnonzero((deep > 0.94) & ((np.abs(wide) > 0.94) | (y > 0.94)))
        down = (1.35 - y[body]) + np.maximum(0, 1.35 - np.abs(wide[body])) * (y[body] > 0.94)
        eyes = (y[body] > 0.72) & (np.abs(wide[body]) > 0.72)
        back = 1.35 - deep
        wing = np.flatnonzero((np.abs(wide) > 0.94) & (back > 0.45))
        bodies.append((body, down.astype(np.float32), eyes, place[body] % 14 / 14, wing,
                       np.arctan2(y[wing], back[wing] + 0.3).astype(np.float32)))
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": Place(cube), "xyz": xyz, "corner": corner,
            "comb": comb, "drill": drill, "grain": grain, "sit": 7, "was": 3, "go": 9.0, "rest": 0.0, "rng": cube.rng,
            "streak": 0.0, "turn": 0, "twist": 9.0, "sparks": [], "clock": 0.0, "bodies": bodies, "side": 0, "last": False, "blur": 0.0, "since": 0,
            "eyes": np.sin(xyz @ np.array([[1.7], [2.3], [1.3]], np.float32))[:, 0], "dots": comb & (place % 12 < 2)}


def add(rgb, colour, light):
    on = np.flatnonzero(light)
    rgb[on] += colour * np.asarray(light[on], np.float32)[:, None]


def dart(st, to):
    st["was"], st["sit"], st["go"], st["streak"], st["rest"] = st["sit"], int(to), 0.0, 1.0, 0.0


def fly(rgb, st, c, at, lean, bright, look, blur):
    """Wings first, then the black block cut out of them, then the eyes."""
    p = st["xyz"] - at
    flat = np.cos(lean) * p[:, 0] - np.sin(lean) * p[:, 2]
    for way in (-1, 1):
        for ghost, dim in ((0.0, 1.0), (1.0, 0.55), (-1.0, 0.55)):
            tip = way * (0.52 + 0.20 * blur * ghost)
            blade = inside(np.abs(np.cos(tip) * p[:, 1] - np.sin(tip) * flat) - 0.085, 0.012) * (flat * way < -0.2)
            add(rgb, c["wing"], blade * dim * bright)
    block = np.abs(p).max(axis=1) < 0.44
    rgb[block] = 0.0
    side = np.array([np.cos(lean), 0, np.sin(lean)], np.float32)
    across = p @ side
    eyes = block & st["comb"] & (np.abs(across) > 0.06)
    add(rgb, c["eye"], eyes * (0.45 + 0.8 * look))


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["sparks"].clear()
        st.update(go=9.0, streak=0.0, turn=0, twist=9.0)
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    st["go"] += beats
    st["rest"] += beats
    st["twist"] += beats
    st["streak"] *= np.exp(-beats / 0.6)
    st["blur"] += (0.35 + 0.9 * ear.air - st["blur"]) * (1 - np.exp(-beats / 0.5))
    look = h.level * h.on
    calm = s.drops > 0 and s.drive < 0.4 and s.calm > 4
    boring = s.storm > 0.42 and s.drive > 0.4 and (s.drops > 0 or s.storm > 0.9)
    giant = boring and s.drops >= 2 and s.scene % 2 == 0
    left = 32 - (ear.beats - st["since"]) % 32  # beats until it breaks through

    # --- where it is: off in a straight line, then dead still
    if s.drop:
        st["since"], st["turn"], st["twist"] = ear.beats, 0, 9.0
        n, last = nth(f, s)
        st["last"] = last or n % 4 == 0
        st["side"] = 3 if st["last"] else (n - 1) % 3
        dart(st, HOUSES[0])
        st["go"] = 0.5  # already landing
    elif ear.beat:
        if boring:
            if left == 32:
                st["turn"] = 0
                dart(st, HOUSES[((ear.beats - st["since"]) // 32) % 4])
            elif left <= 3:
                dart(st, st["sit"] ^ (4, 2, 1)[left % 3])
            else:
                st["turn"] += 1
                st["twist"] = 0.0
        elif st["rest"] > (7.5 if calm else 1.5) and (h.on or st["rest"] > 7.5):
            ways = [st["sit"] ^ b for b in (4, 2, 1) if st["sit"] ^ b != st["was"]]
            dart(st, ways[int(st["rng"].integers(len(ways)))])
    u = min(1.0, st["go"] / 0.5)
    a, b = st["corner"][st["was"]], st["corner"][st["sit"]]
    at = a + (b - a) * u
    if st["streak"] > 0.03:
        way = (b - a) / (np.linalg.norm(b - a) + 1e-6)
        d = xyz - a
        along = d @ way
        off = np.square(d).sum(axis=1) - along * along
        line = (off < 0.07) & (along > 0) & (along < u * 2 * E)
        add(rgb, c["steel"], line * st["streak"] * 1.1 * alive)

    # --- a kick knocks a rivet into the corner across from it, a snare glints on the brace above or below
    if s.drive > 0.4:
        across = st["drill"][st["sit"] ^ 7]
        add(rgb, c["copper"], (across["arm"] < 0.24) * ear.thump * 0.7 * alive)
        near = st["drill"][st["sit"] ^ 2]
        add(rgb, c["steel"], (np.abs(near["arm"] - 0.45) < 0.07) * ear.crack * 0.8 * alive)

    # --- what it sees: nothing but red dots, a slow ripple going through them
    if calm:
        ripple = np.sin(st["eyes"] * 4 + st["clock"] * np.pi / 8)
        add(rgb, c["eye"], st["dots"] * np.clip(0.25 + 0.75 * ripple, 0, 1) * (0.35 + 0.6 * h.level) * min(1.0, (s.calm - 4) / 8))

    # --- screwing in
    snap = 1 - (1 - min(1.0, st["twist"] / 0.4)) ** 3
    angle = (st["turn"] - 1 + snap) * np.pi / 2
    grind = np.exp(-st["twist"] / 0.5)
    house = st["drill"][st["sit"]]
    if giant:
        # one thread round the whole cube, down a notch with every quarter turn
        climb = (xyz[:, 1] / 1.35 * 1.15 + st["at"].around + angle / (2 * np.pi)) % 1
        thread = climb < 0.17
        lip = (climb >= 0.17) & (climb < 0.20 + 0.05 * grind)
        add(rgb, c["copper"], thread * (0.45 + 0.30 * grind + 0.45 * look))
        add(rgb, c["hot"], lip * (0.25 + 0.75 * grind))
    elif not boring and s.drive > 0.4 and s.opened > 32 and st["go"] > 0.5:
        # before the drop it only tries the metal: a short bite wherever it stops
        turns = (house["arm"] * 3.0 + house["which"] / 3 + ear.beats / 4) % 1
        add(rgb, c["copper"], (turns < 0.40) * (house["arm"] < 1.0) * (house["arm"] > 0.42) * (0.35 + 0.35 * ear.thump + 0.4 * look) * alive)
    elif boring and left > 3:
        depth = 0.75 + 1.65 * min(1.0, st["turn"] / 26)
        arm = house["arm"]
        turns = (arm * 3.0 + house["which"] / 3 + angle / (2 * np.pi)) % 1
        thread = (turns < 0.40) & (arm < depth) & (arm > 0.42)
        add(rgb, c["copper"], thread * (0.55 + 0.35 * grind + 0.4 * look))
        tip = (np.abs(arm - depth) < 0.05 + 0.06 * grind)
        add(rgb, c["hot"], tip * (0.4 + 0.6 * grind))
    if boring and left <= 3:  # through: the last of the metal flies off
        add(rgb, c["hot"], (np.abs(house["far"] - 0.6 - (1 - left % 1) - st["go"] * 1.5) < 0.12) * np.exp(-st["go"]) * 0.9)

    # --- the bass squirts sparks along the edges, and gravity has them
    if h.note and (boring or s.drive > 0.6) and len(st["sparks"]) < 6:
        st["sparks"].append([0.0, st["sit"], int(st["rng"].integers(64)), 1.0 if boring else 0.5])
    for spark in st["sparks"]:
        t, j, k, size = spark
        spark[0] = t + beats
        d = st["drill"][j]
        reach = 0.42 + 2.1 * size * (1 - np.exp(-t * 1.3))
        cell = np.clip((d["arm"] * 15).astype(int), 0, 39)
        lit = (st["grain"][cell, d["which"], k] > 0.52 + 0.11 * t) & (d["arm"] < reach) & (d["arm"] > reach - 0.95)
        add(rgb, c["copper"] * min(1.0, 0.35 + t / 2) + c["hot"] * max(0.0, 0.65 - t / 2), lit * np.exp(-t / 1.8) * size)
    st["sparks"] = [x for x in st["sparks"] if x[0] < 4]
    rgb *= s.light

    # --- landing: its whole body on one side of the cube, held, then broken into dashes
    hold = 16 if st["last"] else 9
    if s.drops and s.since < hold + 4:
        body, down, eyes, dash, wing, slope = st["bodies"][st["side"]]
        gone = np.clip((s.since - hold) / 4, 0, 1)
        rgb *= 0.15 + 0.85 * gone
        beat = 0.82 + 0.18 * ear.thump
        if st["last"]:
            tip = 0.85 * np.cos(np.pi * s.since)  # up and down again in two beats
            rgb[wing] = c["steel"] * ((np.abs(slope - tip) < 0.30) * 0.9 * (1 - gone))[:, None]
        whole = dash < 1 - gone if gone < 1 else dash < 0
        stripe = (down + 0.10 * np.sin(np.pi * s.since / 2)) % 0.9 < 0.5  # the bands of its belly
        tone = np.where(stripe[:, None], c["hot"], c["copper"])
        tone[eyes] = c["eye"]
        level = whole * np.where(eyes, 0.75 + 0.25 * look, beat) * alive
        rgb[body] = np.maximum(rgb[body], tone * level[:, None])
        if gone <= 0:
            return

    # --- the fly, on top of everything
    keep = max(s.hero_light, 0.15 * (s.hero_light > 0.01)) * alive
    lean = 0.6 + (np.pi / 2) * (st["sit"] % 4) + 0.15 * np.sin(st["clock"] * np.pi / 4)
    if boring and left > 3:
        lean = angle
    fly(rgb, st, c, at, lean, (0.5 if not boring else 0.6) * keep, look * keep, st["blur"])
    if boring and left > 3:  # the slot in its back shows each quarter turn
        d = (house["angle"] - angle + np.pi / 4) % np.pi
        slot = (house["far"] < 0.75) & (d < 0.42)
        rgb[slot] = c["hot"] * ((0.45 + 0.55 * grind) * keep)
