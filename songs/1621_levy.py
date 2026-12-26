"""The tax on every passing dot. Fat copper dots shuffle along the front floor, a kick at a time, towards an iron
blade that falls down both front posts on the snare and chops a slice off each: they go on thinner, and the blade
carries the slice up and stacks it under the roof. When the drums come in the blade jams open, red hot and shaking,
and the whole pile of stolen slices floods down the posts and back along the line. Then collection starts again on
every rail at once, the slices are marched round the front, and the blade turns on its side and saws from post to post.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "tech levys_old 2022", "artist": "", "bpm": 174, "seconds": 343}
SWATCHES = {"copper": "#e04410", "penny": "#ff8448", "thin": "#8c1c06", "iron": "#b4ccff", "hot": "#ff0c04",
            "spark": "#fff0b0"}
GAP = 0.5                                 # from one dot to the next, where the cube goes from -1 to 1


def setup(cube):
    at = Place(cube)
    side = np.abs(at.x)
    rail = (side < 0.86) & (np.abs(at.y) > 0.7)
    wall = ~rail
    # the way the pile falls: along the roof, down a post, back along the floor. The back comes a little later
    fall = np.where(rail, np.where(at.y > 0, side, 4 - side), 2 - at.y) + 0.35 * (1 - at.z)
    turn = np.where(rail, np.where(at.y > 0, 1 + at.x, 5 - at.x), np.where(at.x > 0, 3 - at.y, 7 + at.y)) / 8
    front = at.z > 0.7
    flat = np.abs(at.y) > 0.72                # every rail with its corners
    crosswise = np.abs(at.z) > 0.7            # the front and back faces, not the edges between
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": at, "fall": fall.astype(np.float32),
            "turn": (turn % 1.0).astype(np.float32), "front": front, "wall": wall & crosswise, "side": side,
            "far": np.where(front, 1.0, 0.55).astype(np.float32), "floor": front & (at.y < -0.72),
            "roof": front & (at.y > 0.72), "flat": flat & crosswise, "deep": ~crosswise,
            "line": 0.0, "push": 0.0, "chop": 9.0, "pile": 0.0, "flow": 0.0, "jam": 99.0, "calm": 0.0, "act": 0,
            "scene": 0, "beat": 0, "saw": 0.0, "sawway": 1.0}


def dots(x, line, way, thick, cut):
    """The queue: fat before the blade at x = 0, thin after it. Returns the lights in a dot, and which are past it."""
    near = np.abs(((x * way - line) / GAP) % 1.0 - 0.5) * GAP
    past = x * way > 0
    return near < np.where(past, thick * cut, thick), past


def height(chop):
    """Where the blade is, 1 at the top, this many beats after it was let go."""
    if chop < 0.25:
        return 1 - 2 * (chop / 0.25) ** 2
    if chop < 0.45:
        return -1.0
    return min(1.0, -1 + 2 * (chop - 0.45) / 1.15)


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["jam"], st["calm"], st["pile"], st["chop"] = 99.0, 0.0, 0.3, 9.0
    loud = s.drive > 0.6 and s.opened > 8
    # The deck only marks one chorus, but the drums come back in full before it: that jams the blade too
    if s.drop or (loud and st["calm"] > 12 and ear.beat):
        st["jam"], st["act"], st["beat"], st["flow"], st["calm"] = 0.0, 0, 0, 0.0, 0.0
    st["calm"] = st["calm"] + beats if s.drive < 0.5 else st["calm"] if not loud else max(0.0, st["calm"] - 0.5 * beats)
    st["jam"] = min(999.0, st["jam"] + beats)
    if ear.beat:
        st["beat"] += 1
        if loud and st["beat"] % 32 == 0:
            st["act"] = (st["act"] + 1) % 4
            if st["act"] == 0:
                st["jam"], st["flow"] = 0.0, 0.0
    hard = s.drive * (1.0 if loud else 0.6)
    act = st["act"] if loud else 1
    last = np.clip(s.togo / 6, 0.12, 1)              # before the drop the line comes to a stop in the dark

    # --- the drums work the machine -----------------------------------------------------------------
    st["push"] = 1.0 if ear.kick or (ear.beat and not loud) else st["push"] * np.exp(-beats / 0.22)
    st["line"] += beats * (0.05 + (0.9 if loud else 0.5) * st["push"]) * last * alive
    st["chop"] += beats
    fell = ear.snap or (not loud and ear.beat and ear.beats % 4 == 2)
    if fell and st["chop"] > 0.9:
        st["chop"], st["sawway"] = 0.0, -st["sawway"]
        st["pile"] = min(1.0, st["pile"] + 1 / 28)
    y = height(st["chop"])
    if loud and st["chop"] > 1.6:                    # waiting at the top, it twitches with every kick
        y -= 0.7 * st["push"]
    thick = 0.125 + 0.05 * h.level + 0.03 * st["push"]
    far = st["far"]

    if act in (0, 2):
        # --- jammed open: everything it ever took comes back ------------------------------------------
        st["flow"] += beats * (0.25 + 1.1 * st["push"]) * alive
        st["pile"] = 0.0
        if act == 0:
            reach = 0.5 + st["jam"] * 1.6            # the front of the flood, two beats to the floor
            wet = st["fall"] < reach
            slices = (st["fall"] * 2.0 - st["flow"]) % 1.0
            edge = np.abs(st["fall"] - reach) < 0.22
        else:
            wet = st["front"]                        # marched round the front, with a gap in the column
            slices = (st["turn"] * 12 - st["flow"]) % 1.0
            wet = wet & ((st["turn"] - st["flow"] / 24) % 1.0 < 0.72)
            edge = np.abs((st["turn"] - st["flow"] / 24) % 1.0 - 0.70) < 0.02
        body = slices < 0.30 + 0.12 * h.level + 0.20 * np.clip(2 - st["jam"] / 6, 0, 1) * (act == 0)
        lip = (slices < 0.09) & wet
        rgb += c["copper"] * (body * wet * (0.60 + 0.40 * ear.thump) * far * alive)[:, None]
        rgb += c["penny"] * (lip * 0.8 * far * alive)[:, None]
        rgb += c["spark"] * (edge * far * alive * 0.9)[:, None]
        # the blade kicks at the top of its posts and can't come down
        shake = 0.80 - 0.45 * ear.crack + 0.03 * np.sin(st["jam"] * 40)
        iron = st["wall"] & (np.abs(at.y - shake) < 0.13)
        rgb[iron] = (c["hot"] * (1 - ear.crack) + c["iron"] * ear.crack) * alive
    else:
        # --- collecting -------------------------------------------------------------------------------
        where = st["flat"] if loud else st["floor"]
        way = np.where(at.y > 0, -1.0, 1.0)          # the roof line runs the other way
        lit, past = dots(at.x, st["line"], way, thick, 0.5)
        level = (0.70 + 0.30 * st["push"]) * far * alive * last
        rgb += c["copper"] * (lit & where & ~past)[:, None] * level[:, None]
        rgb += (0.5 * c["copper"] + 0.5 * c["thin"]) * (lit & where & past)[:, None] * level[:, None]
        if not loud:                                 # the pile under the roof, from both ends to the middle
            heap = st["roof"] & (st["side"] > 1 - st["pile"])
            rgb += c["copper"] * (heap & ((st["side"] * 9) % 1.0 < 0.62))[:, None] * (0.55 * alive * last)
        else:                                        # the edges to the back are belts: slices ride away on them
            belt = st["deep"] & ((at.z * 2.5 + st["line"] * 2) % 1.0 < 0.42)
            rgb += c["thin"] * (belt * (0.55 + 0.45 * ear.thump) * alive)[:, None]
        faces = st["wall"] if loud else st["wall"] & st["front"]
        glow = alive * last * (0.45 + 0.55 * max(hard, 0.4))
        if act == 3:                                 # on its side: a saw between the posts, along floor and roof
            aim = st["sawway"] * 0.95
            st["saw"] += (aim - st["saw"]) * (1 - np.exp(-beats / 0.16))
            gap = at.x - st["saw"]
            rgb += c["iron"] * (((np.abs(gap) < 0.13) & ~st["deep"]) * glow * far)[:, None]
            trail = (gap * st["sawway"] < 0) & (gap * st["sawway"] > -1.2 * ear.crack) & st["flat"]
            rgb += c["hot"] * (trail * 0.8 * ear.crack * glow * far)[:, None]
            stack = faces & (at.y < -1 + 2 * ((st["beat"] % 32) + 1) / 32) & ((at.y * 5) % 1.0 < 0.6)
            rgb += c["copper"] * (stack * (0.5 + 0.4 * ear.thump) * far * alive)[:, None]
        else:
            blade = faces & (np.abs(at.y - y) < 0.14)
            rails = faces & (at.y > y)               # the runners shine above it as it falls
            rgb += c["iron"] * (rails * (0.13 + 0.30 * (st["chop"] < 0.45)) * glow * far)[:, None]
            if loud:                                 # every kick rings through the posts
                rgb += c["iron"] * (faces * (0.32 * st["push"]) * glow * far)[:, None]
            rgb[blade] = 0
            rgb += c["iron"] * (blade * glow * far)[:, None]
            if 0.45 < st["chop"] < 1.6 and y < 0.95:       # going up with what it took
                took = faces & (at.y > y + 0.16) & (at.y < y + 0.34)
                rgb[took] = c["penny"] * glow
        hit = st["chop"] - 0.22
        if 0 <= hit < 0.7 and act != 3:              # where it bites
            bite = where & (np.abs(st["side"] - hit * 1.3) < 0.09)
            rgb += c["spark"] * (bite * (1 - hit / 0.7) * far * alive * last)[:, None]
    rgb *= s.light
