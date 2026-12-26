"""The king who couldn't stop touching things.

Every edge of the cube holds something alive: a pink grape, a blue cup, a green vine. They sway, and hop
on the kick. On the snare a fingertip taps the next one, front first, and it locks stiff in solid gold that
flashes to the corners with a clink. When nothing's left to move he shakes it all off and starts again. The
bass line sends a glint along everything that's gold. The drop is him scratching his nose: gold races from
the floor in front up his own arm, over the shoulder and down again, and flexes on the kick. After that he
stacks ingots up the posts, then touches things twice as fast.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Midas Touch - Starskee Radio Edit", "artist": "Midnight Star, Starskee", "bpm": 128.01, "seconds": 209}
SWATCHES = {"grape": "#ff2f9e", "cup": "#1f5cff", "vine": "#18e060", "gold": "#ff9d0a", "glint": "#fff2c0"}
# the twelve edges as pairs of corners, in the order he touches them: every other one is in front
EDGES = ((3, 7), (6, 7), (1, 3), (0, 1), (7, 5), (2, 3), (5, 1), (4, 5), (2, 6), (0, 2), (4, 6), (0, 4))
FRONT = (0, 2, 4, 6)
ARM = ((1, 5), (5, 7), (7, 3), (3, 1))  # along the floor, up, over the top and down, all in front


def setup(cube):
    at = Place(cube)
    # which edge each light is on, and how far along: a corner's three arms go to the nearest edge
    here = np.zeros(cube.n, int)
    along = np.zeros(cube.n, np.float32)
    far = np.full(cube.n, 9.0)
    for k, (a, b) in enumerate(EDGES):
        p, q = cube.corner_xyz[a], cube.corner_xyz[b]
        way = (q - p) / np.linalg.norm(q - p)
        t = (cube.xyz - p) @ way
        off = np.linalg.norm(cube.xyz - p - np.outer(t, way), axis=1)
        better = off < far - 1e-4 - 0.02 * (k not in FRONT)
        here[better], along[better], far[better] = k, (t / np.linalg.norm(q - p))[better], off[better]
    arm = np.full(cube.n, -1.0, np.float32)
    turn = {}
    for i, (a, b) in enumerate(ARM):
        k = next(j for j, e in enumerate(EDGES) if set(e) == {a, b})
        on = here == k
        arm[on] = i + (along[on] if EDGES[k] == (a, b) else 1 - along[on])
        turn[k] = i
    # behind the front, the same arm echoes straight back from each point
    x, y = at.x, at.y
    lap = np.select([(-y >= np.abs(x)), (x >= np.abs(y)), (y >= np.abs(x))],
                    [(x + 1) / 2, 1 + (y + 1) / 2, 2 + (1 - x) / 2], 3 + (1 - y) / 2)
    arm = np.where(arm < 0, lap, arm).astype(np.float32)
    kind = np.array([0, 2, 1, 1, 2, 1, 0, 0, 1, 0, 0, 2])
    return {"hero": Hero("bass", 60, 260), "voice": Hero("voice", 300, 1300), "score": Score(), "at": at,
            "here": here, "along": along, "arm": arm, "kind": kind, "gold": np.zeros(12), "clink": np.zeros(12),
            "next": 0, "rest": 0, "hop": np.zeros(12), "side": np.where(np.arange(12) % 2, 1.0, -1.0), "t": 0.0,
            "thump": 0.0, "crack": 0.0, "race": 9.0, "glint": [], "shake": 0.0, "pile": 0, "front": at.z > 0.8,
            "depth": (at.z + 1) / 2}


def touch(v):
    """One tap. When everything's gold he gets four beats of quiet, then it all wakes up again."""
    if v["next"] < 12:
        v["gold"][v["next"]], v["clink"][v["next"]] = 1.0, 1.0
        v["next"] += 1
        v["rest"] = 0


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    sing = v["voice"].hear(f.audio, ear, dt, s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        v["gold"][:], v["next"] = 0, 0
        v["glint"].clear()
    v["thump"] = 1.0 if ear.kick or ear.beat and s.drive > 0.5 else v["thump"] * np.exp(-beats / 0.38)
    v["crack"] = 1.0 if ear.snap else v["crack"] * np.exp(-beats / 0.35)
    v["t"] += beats
    v["race"] += beats
    storm = s.storm if s.drops else 0.0
    scene = (s.scene + (s.drops > 1)) % 4 if storm > 0.5 else -1
    build = s.togo < 8
    if s.drop:
        v["race"], v["pile"] = 0.0, 0
        v["gold"][:], v["next"] = 0, 0

    # --- taps
    if ear.beat:
        v["rest"] += 1
        v["side"] = -v["side"]
        v["hop"][:] = 1.0
        v["pile"] += 1
        tap = scene == 3 or ear.beats % 2 == 1 or s.drive < 0.4 and ear.beats % 4 == 0
        if tap and not build:
            touch(v)
        if v["next"] >= 12 and v["rest"] >= 4:  # shaken off
            v["gold"][:], v["next"], v["shake"], v["rest"] = 0, 0, 1.0, 0
    if ear.snap and scene == 3 and not build:
        touch(v)
    v["hop"] *= np.exp(-beats / 0.45)
    v["clink"] *= np.exp(-beats / 0.5)
    v["shake"] *= np.exp(-beats / 0.6)
    if h.note:
        v["glint"] = v["glint"][-2:] + [0.0]
    v["glint"] = [q + 1.6 * beats for q in v["glint"] if q < 2.4]

    along, here = v["along"], v["here"]
    solid = v["gold"][here]
    # --- living things: a soft-edged block swaying on each edge, kicked from side to side
    sway = 0.13 * np.sin(2 * np.pi * v["t"] / 4 + 1.7 * np.arange(12)) + 0.17 * v["side"] * v["hop"] * s.drive
    size = 0.17 + 0.05 * v["hop"] * s.drive + 0.06 * sing.level
    gap = np.abs(along - 0.5 - sway[here])
    thing = np.clip((size - 0.06 * build)[here] - gap, 0, 0.02) * 50 * (1 - solid)
    looks = np.stack((c["grape"], c["cup"], c["vine"]))[v["kind"]]
    # grapes are beads, a cup is hollow, a vine is twisted
    kind = v["kind"][here]
    skin = np.where(kind == 0, 0.35 + 0.65 * (np.sin(75 * along) > -0.3),
                    np.where(kind == 1, 0.28 + 0.72 * (gap > 0.09), 0.35 + 0.65 * (np.sin(40 * along + 5 * v["t"]) > 0)))
    quiet = 1.0 if scene in (-1, 3) else 0.75
    level = (0.55 + 0.35 * sing.level + 0.45 * v["thump"] * s.drive) * quiet * alive * (0.45 + 0.55 * (not build))
    rgb += looks[here] * (thing * skin * level)[:, None]

    # --- gold: hard and still, end to end, with a glint that slides through on the bass
    slide = (g.x + g.y + 2) / 2  # the same light falls across all of it
    shine = np.zeros(len(along), np.float32)
    for q in v["glint"]:
        shine += np.clip(1.5 - np.abs(slide - q) / 0.13, 0, 1)
    bar = solid * (np.abs(along - 0.5) < 0.23)
    dim = 0.22 if build else 0.50 + 0.22 * v["thump"] * s.drive
    if scene in (0, 1):
        dim *= 0.2
    rgb += c["gold"] * (bar * dim * alive)[:, None]
    rgb += c["glint"] * (bar * np.minimum(shine, 1) * 0.7 * alive * (0.4 if build else 1))[:, None]
    # the clink itself
    tick = v["clink"][here] * solid
    rgb += c["glint"] * (tick**2 * alive)[:, None]

    # --- his own arm
    if scene in (0, 2):
        lap = 8.0  # a beat an edge up, then it's gold all over till the bar's out, and off again
        t = v["race"] % 16 if scene == 0 else v["race"] % lap
        arm = v["arm"] if not (int(v["race"] // 16) + s.drops) % 2 else 4 - v["arm"]
        lag = 1.5 * (1 - v["depth"])  # the far side follows the front
        head = t * 1.6 - lag
        done = np.clip((head - arm) / 0.03, 0, 1)
        gone = np.clip(((t - (12 if scene == 0 else 5.5)) * 1.6 - lag - arm) / 0.03, 0, 1)
        flesh = done * (1 - gone) * storm
        # muscles: fat bands that move on up at each kick
        flex = np.clip(0.30 - np.abs((arm * 1.5 - 0.5 * v["t"]) % 1.0 - 0.5), 0, 0.04) * 25
        keep = np.where(v["front"], 1.0, 0.75 * v["depth"])
        rgb *= (1 - 0.92 * flesh)[:, None]
        rgb += c["gold"] * (flesh * keep * (0.11 * v["front"] + (0.95 + 0.35 * v["thump"]) * flex))[:, None]
        rgb += c["glint"] * (flesh * keep * np.minimum(shine, 1) * 0.55)[:, None]
        finger = np.clip(1.5 - np.abs(head - arm - 0.10) / 0.12, 0, 1) * (t < 6)
        rgb += c["glint"] * (finger * storm * 1.2)[:, None]
    elif scene == 1:  # ingots, one course a beat, up the posts and along the rails to the middle
        n = v["pile"] % 16
        high = min(n, 10) + 1 - max(0, n - 13) * 4
        stage = np.where(g.post | (np.abs(g.y) < 0.8), (g.y + 1) * 3.5, np.where(g.y < 0, 0.5, 7 + 3 * (1 - np.abs(g.x))))
        course = np.floor(stage)
        brick = (stage - course > 0.14) & (course < high)
        newest = (course == high - 1) * v["thump"]
        keep = np.where(v["front"], 1.0, 0.45)
        rgb *= (1 - 0.92 * (course < high) * storm)[:, None]
        rgb += c["gold"] * (brick * keep * storm * (0.55 + 0.25 * v["crack"] + 0.2 * (course % 2)))[:, None]
        rgb += c["glint"] * (brick * keep * storm * np.clip(newest + 0.6 * np.minimum(shine, 1), 0, 1))[:, None]
    # shaken off: gold dust leaves for one beat
    if v["shake"] > 0.03:
        rgb += c["gold"] * ((g.grain < 0.5 * v["shake"]) * v["shake"] * alive * 0.8)[:, None]
    rgb *= s.light
    # the fingertip waiting over the next thing
    if v["next"] < 12 and scene not in (0, 1, 2):
        tip = np.clip(1.5 - np.abs(along - 0.5 - 0.42 * np.cos(np.pi * v["t"] / 2)) / 0.035, 0, 1) * (here == v["next"])
        rgb += c["glint"] * (tip * alive * s.hero_light)[:, None]
