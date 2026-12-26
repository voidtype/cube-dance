"""One yellow sticky note with something half-written on it. A single square clings to the left front post by its top edge,
and its loose end lifts and falls with the breath of the voice. Everything round it is dim office lilac. Just before the drop
the glue lets go: the lilac goes out, and the note flutters down the post, side to side along the floor, and into the black.

Then every surface turns out to have been covered in them. Canary squares take off like starlings, solid ones with
black between, the whole flock going one way, then wheeling round on the bar and going another. They hop on the kick and the
notes on the corners slap down on the snare. The second time it's two flocks, folding into each other and parting.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Just A Thought", "artist": "Fred V/Grafix/Reija Lee", "bpm": 174.0, "seconds": 346}
SWATCHES = {"canary": "#ffd800", "pale": "#fff08a", "lilac": "#8a6cf0"}
CELL = 0.56
# Which way they all go, bar by bar: along the front, up the posts, down the sides
WAYS = np.array([(1, 1, 1), (-1, 1, 1), (-1, -1, 1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (1, -1, 1), (-1, -1, -1)], float)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front, plain = z > 0.74, ~at.corner
    axis = np.where(at.post, 1, np.where((np.abs(x) > 0.70) & (np.abs(z) < 0.76) & (np.abs(y) > 0.70), 2, 0))
    along = np.choose(axis, (x, y, z))
    # The notes that are stuck up: which lights, where the top edge is, and how far each light is below it
    left, right, top = front & at.post & plain & (x < 0), front & at.post & plain & (x > 0), front & ~at.post & plain & (y > 0)
    stuck = [(left, 0.52 - y), (right, 0.15 - y), (top, x - 0.12), (top, -0.25 - x), (left, -0.22 - y)]
    return {
        "hero": Hero("voice", 260, 1500), "score": Score(fade=False), "at": at, "axis": axis, "along": along.astype(np.float32),
        "plain": plain, "wall": front & plain, "stuck": [(a, b.astype(np.float32)) for a, b in stuck], "left": left,
        "floor": front & ~at.post & plain & (y < 0), "salt": (at.edge * 37 % 101).astype(int), "chance": cube.rng.random(997),
        "near": np.where(front, 1.0, np.where(z < -0.74, 0.40, 0.60)).astype(np.float32), "ax": np.abs(x).astype(np.float32),
        "lift": np.zeros(5), "clock": 0.0, "gone": np.zeros(3), "way": np.ones(3), "to": np.ones(3), "turn": 0, "bar": 0.0,
        "fly": False, "age": 999.0, "was": False, "light": 0.0, "drops": 0, "kick": 0.0, "snare": 0.0, "voice": 0.0, "next": 0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(fly=False, age=999.0, was=False, light=0.0, drops=0)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["age"] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.45)
    st["voice"] += (h.level - st["voice"]) * (1 - np.exp(-beats / (0.25 if h.level > st["voice"] else 0.9)))
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus")
    soon = song and not chorus and song.next_phrase and song.next_phrase.kind == "chorus" and song.next_phrase_in is not None
    togo = song.next_phrase_in / s.span if soon else 99.0
    came = (chorus and not st["was"] and f.energy > 0.1) if song else s.drop
    st["was"] = chorus and (st["was"] or came)
    if came and not (st["fly"] and st["age"] < 32):
        st.update(fly=True, age=0.0, light=0.0, drops=st["drops"] + 1, bar=0.0, turn=0, kick=1.0)
        st["way"][:] = st["to"][:] = WAYS[0]
    st["light"] = 0.0 if chorus or s.drive > 0.5 and not song else st["light"] + beats
    if st["fly"] and st["light"] > 4:
        st["fly"] = False

    if not st["fly"]:
        # --- stuck up, and breathing ----------------------------------------------------------------------------------------------------
        loose = np.clip((8.5 - togo) / 7.0, 0, 1)
        rgb += c["lilac"] * (st["wall"] * (0.15 + 0.03 * np.sin(st["clock"] * np.pi / 8)) * alive * (1 - loose) ** 0.5)[:, None]
        many = 1 if st["drops"] == 0 else 5
        if ear.snap and many > 1:    # the drums get under the others one by one
            st["next"] = 1 + st["next"] % 4
            st["lift"][st["next"]] = 1.0
        st["lift"][1:] *= np.exp(-beats / 1.2)
        st["lift"][0] = st["voice"]
        for k in range(many):
            if loose > 0 and k == 0:
                continue
            where, below = st["stuck"][k]
            end = 0.50 * (1 - 0.52 * st["lift"][k])
            paper = where * (below > 0) * np.clip((end - below) * 40, 0, 1)
            hem = np.clip(1 - np.abs(below - end + 0.06) * 14, 0, 1) * st["lift"][k]
            rgb *= (1 - paper * alive)[:, None]
            hue = c["canary"] + (c["pale"] - c["canary"]) * hem[:, None]
            rgb += hue * (paper * alive * (0.88 if k == 0 else 0.5 + 0.4 * st["lift"][k]) * (1 - loose))[:, None]
        if 0 < loose < 1:
            # it lets go, rocks its way down the post, and slides off along the floor
            fall = loose * 2.0
            if fall < 1.1:
                y = 0.27 - 1.05 * fall + 0.16 * np.sin(fall * 13)
                paper = st["left"] * np.clip((0.25 * (0.6 + 0.4 * abs(np.cos(fall * 13))) - np.abs(g.y - y)) * 40, 0, 1)
            else:
                x = -0.62 + 0.9 * (fall - 1.1) + 0.14 * np.sin(fall * 13)
                paper = st["floor"] * np.clip((0.22 - np.abs(g.x - x)) * 40, 0, 1)
            rgb *= (1 - paper)[:, None]
            rgb += c["canary"] * (paper * alive * np.clip((1 - loose) * 3, 0, 1) * 0.9)[:, None]
        return

    # --- starlings -------------------------------------------------------------------------------------------------------------------------------
    st["bar"] += beats
    if st["bar"] >= 4:
        st["bar"] -= 4
        st["turn"] = (st["turn"] + 1) % len(WAYS)
        st["to"] = WAYS[st["turn"]].copy()
    st["way"] += (st["to"] - st["way"]) * (1 - np.exp(-beats / 0.25))
    st["gone"] += st["way"] * beats * (0.42 + 0.5 * st["kick"])
    two = st["drops"] % 2 == 0
    along = np.where((st["axis"] == 0) & two, st["ax"], st["along"])
    cell = (along - st["gone"][st["axis"]] * (1 if not two else 0.9)) / CELL
    which = np.floor(cell)
    place = np.abs(cell - which - 0.5) * 2    # 0 in the middle of a square, 1 half way to the next
    here = st["chance"][(which.astype(int) * 131 + st["salt"]) % 997]
    size = 0.56 + 0.12 * st["kick"]
    square = st["plain"] * np.clip((size - place) * 16, 0, 1) * (here < 0.78)
    # the flock itself is a cloud that swings about, never far from the front
    w = st["clock"] * np.pi / 16
    heart = np.array([0.8 * np.sin(1.5 * w), 0.7 * np.sin(2.2 * w + 1), 0.55 + 0.35 * np.cos(w)])
    x = st["ax"] if two else g.x
    far = np.sqrt(np.square(x - (abs(heart[0]) if two else heart[0])) + np.square(g.y - heart[1]) + 0.7 * np.square(g.z - heart[2]))
    out = 1.7 + 0.25 * st["voice"] + max(0.0, 1.6 - 0.25 * st["age"])
    flock = np.clip((out - far - 0.5 * (here - 0.4)) * 6, 0, 1)
    glow = 0.72 + 0.28 * st["voice"] + 0.1 * st["kick"]
    hue = np.where((here < 0.16)[:, None], c["pale"], c["canary"])
    rgb += hue * (square * flock * st["near"] * glow * alive)[:, None]
    # the corners are notes already: they slap down on the snare, the ones the flock is passing
    slap = g.corner * np.clip((1.35 - far) * 5, 0, 1) * np.exp(-3 * (1 - st["snare"]))
    rgb += c["canary"] * (slap * st["near"] * 0.9 * alive)[:, None]
