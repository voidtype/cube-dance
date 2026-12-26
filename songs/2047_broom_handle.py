"""The flat upstairs is too loud. The top square is their floor: a lime ceiling that jumps with every kick. Down
here, somebody very cross has a broom: one straight brown bar up a post, thumping, and each thump dents the lime
where it hits and knocks a crumb of plaster loose. It only makes them turn it up: the ceiling gets thicker, hotter
and jumpier with every round of thumping.

At the drop the broom goes right through. The lime cracks open and falls to the floor in pieces, and the broom is
stuck up there, dancing: the bar hops from post to post, tips over along the ceiling and twirls. At later drops the
party comes down to it, ceiling and floor bouncing against each other, with a broom in each corner.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "DJ Turn It Up (Dimension House Remix)", "artist": "Dimension", "bpm": 130.0, "seconds": 332}
SWATCHES = {"lime": "#a6ff00", "hot": "#f2ff8a", "broom": "#c4520a", "bristle": "#ffb145", "plaster": "#e8e0d0"}
KNOBS = {"party": Knob(1.0, 0.2, 1.5), "broom": Knob(1.0, 0.2, 1.5)}
PADS = {"thump": Pad("fire", "broom")}
POSTS = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], np.float32)  # x, z going round from the front
HITS = (0, 1, 1.5, 4, 5, 5.5, 6, 6.5)  # knock knock-knock, and then again but angrier
CRUMBS = 10


def setup(cube):
    p = cube.xyz.astype(np.float32)
    to = np.stack([np.maximum(np.abs(p[:, 0] - 1.3 * x), np.abs(p[:, 2] - 1.3 * z)) for x, z in POSTS], 1)
    # Along the top or bottom square from each post, in edges, going round
    side = np.abs(p[:, 0]) + np.abs(p[:, 2])
    ang = np.where(np.abs(p[:, 2] - 1.3) < 0.36, 0.5 - p[:, 0] / 2.6,
                   np.where(np.abs(p[:, 0] + 1.3) < 0.36, 1.5 - p[:, 2] / 2.6,
                            np.where(np.abs(p[:, 2] + 1.3) < 0.36, 2.5 + p[:, 0] / 2.6, 3.5 + p[:, 2] / 2.6)))
    return {
        "hero": Hero("voice", 350, 1100), "score": Score(), "at": Place(cube), "to": to, "round": ang % 4, "side": side,
        "crack": cube.rng.random(12)[(ang * 3).astype(int) % 12].astype(np.float32),
        "beats": 0.0, "hit": -1, "dent": 0.0, "loud": 0.25, "jump": 0.0, "poke": -1.3, "post": 0, "spin": 0.0, "say": 0.0,
        "crumbs": np.tile(np.array([0, -9, 0], np.float32), (CRUMBS, 1)), "next": 0,
    }


def arc(a, b):
    """How far apart two places on the square are, in edges."""
    return np.abs((a - b + 2) % 4 - 2)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step, y = s.ear, f.dt / s.span, f.cube.xyz[:, 1]
    if f.discontinuity:
        st.update(loud=0.25, hit=-1, dent=0.0, jump=0.0)
        st["crumbs"][:, 1] = -9
    if s.drop:
        st["beats"], st["hit"], st["loud"] = 0.0, -1, 1.0
    st["beats"] += step
    if ear.beat:
        st["beats"] += (round(st["beats"]) - st["beats"]) * 0.5
    t = max(0.0, st["beats"])
    way = -1 if f.reverse else 0 if f.freeze else 1
    alive = min(1.0, 0.15 + 3 * f.energy)
    # The kick throws the ceiling, and it springs back
    st["jump"] = 1.0 if ear.beat and ear.rumble > 0.25 else st["jump"] * np.exp(-step / 0.28)
    st["say"] = 1.0 if h.note else st["say"] * np.exp(-step / 0.35)
    jump, inside = st["jump"], s.drops > 0 and s.calm < 5
    st["dent"] *= np.exp(-step / 0.6)
    lap, bar = t % 8, int(t // 8)

    if not inside:
        # --- downstairs: thumping. It moves along to another post every two bars
        post = (0, 1, 3, 0)[bar % 4]
        ahead = min((lap - x) % 8 for x in HITS)     # beats since the last hit
        ahead2 = min((x - lap) % 8 for x in HITS)    # and to the next
        n = max((k for k, x in enumerate(HITS) if x <= lap), default=0) + 8 * bar
        rest = 0.15 + 0.35 * np.clip(1 - s.drive, 0, 1)
        up = max(np.clip(1 - ahead / 0.45, 0, 1), np.clip(1 - ahead2 / 0.16, 0, 1) ** 0.5)
        tip = -0.35 - rest + up * (1.42 + rest)
        if n != st["hit"]:
            st["hit"], st["dent"], st["post"] = n, 1.0, post
            st["loud"] = min(1.0, st["loud"] + 0.022)
            st["crumbs"][st["next"]] = [post, 1.15, 0.0]
            st["next"] = (st["next"] + 1) % CRUMBS
        if s.drive < 0.35:  # it goes quiet upstairs, down to a sulk, then they build it up again
            st["loud"] += (0.25 + 0.6 * ear.lift - st["loud"]) * (1 - np.exp(-step / 8))
        if f.pad["thump"].pressed:
            st["dent"] = 1.0
        # Lime, as thick as it's loud, with a dent pushed up into it over the broom
        thick = (0.07 + 0.34 * st["loud"] ** 1.5) * (0.55 + 0.75 * jump)
        push = st["dent"] * np.exp(-np.square(arc(st["round"], st["post"]) / 0.22))
        bottom = 1.36 - thick
        lime = (y > bottom) * (push < 0.45)
        bright = (0.20 + 0.18 * st["loud"]) + (0.25 + 0.25 * st["loud"]) * jump
        rgb += c["lime"] * (lime * bright * f.knob["party"] * alive)[:, None]
        lip = np.abs(push - 0.42) < 0.17
        rgb += c["hot"] * (lip * (y > 1.0) * st["dent"] * 1.2)[:, None]
        # The voice upstairs: feet stamping along the ceiling
        foot = (st["round"] * 4).astype(int) % 16 == (ear.beats * 5) % 16
        rgb += c["hot"] * (foot * (y > 1.2) * st["say"] * 0.9)[:, None]
        on = (st["to"][:, st["post"]] < 0.30) * (y < tip) * (y > tip - 1.75)
        head = on * (y > tip - 0.2)
        rgb *= s.light
        rgb *= (1 - on)[:, None]
        wood = 0.62 + 0.45 * up
        rgb += (c["broom"] * (on * wood)[:, None] + c["bristle"] * (head * (0.35 + 0.7 * up))[:, None]) * f.knob["broom"] * alive * s.hero_light
    else:
        # --- it's through. The lime is in pieces, and they fall to the floor and bounce there
        fall = s.since
        late = s.drops % 3
        land = np.clip(fall / 1.6 - 0.8 * st["crack"], 0, 1) ** 2
        flat = st["side"] > 1.1
        piece = (np.floor(st["round"] * 3).astype(int) + ear.beats) % 3 != 0
        height = 1.3 - 2.6 * land
        if s.since < 6:
            shard = np.abs(y - height) < 0.13
            rgb += c["lime"] * (shard * 1.0)[:, None]
        settled = np.clip(s.since / 2 - 1, 0, 1)
        # The floor bounces on the beat and the ceiling answers between the beats
        floor = (y < -1.36 + 0.20 + 0.45 * jump) * (piece | (s.since < 32)) * flat
        off = np.exp(-((t + 0.5) % 1) / 0.28)
        roof = (y > 1.36 - 0.18 - 0.30 * off) * ~piece * flat * (0.4 if late == 1 else 1.0)
        rgb += c["lime"] * ((floor * (0.55 + 0.6 * jump) + roof * (0.25 + 0.75 * off)) * settled * f.knob["party"])[:, None]
        # Feet again: the vocal stamps a bright pair on the floor
        foot = (st["round"] * 4).astype(int) % 8 == (ear.beats * 3) % 8
        rgb += c["hot"] * (foot * (y < -1.2) * st["say"] * 0.8 * settled)[:, None]
        rgb *= s.light

        # The broom dances. Eight bars hopping, eight tipped along the ceiling, eight twirling
        move = (s.scene + s.drops - 1) % 3
        beat, part = int(t), t % 1
        kick = 1 - (1 - min(1.0, part * 2.2)) ** 3
        bar_, brush = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
        both = 2 if s.drops >= 2 else 1
        if move == 0:  # hops: out of one post and up through the next, head bobbing over the top
            for k in range(both):
                a = (beat + 2 * k) % 4
                hop = np.sin(np.pi * min(1.0, part * 1.15))
                low = -1.36 + 0.75 * hop
                on = (st["to"][:, a] < 0.37) * (y > low) * (y < low + 2.0)
                bar_ = np.maximum(bar_, on)
                brush = np.maximum(brush, (arc(st["round"], a) < 0.10 + 0.20 * hop) * (y > 1.15) + on * (y > low + 1.75))
        elif move == 1:  # tipped over: it swings between standing in a post and lying along the top
            for k in range(both):
                a = (beat // 2 + 2 * k) % 4
                lie = kick if beat % 2 else 1 - kick
                stand = (st["to"][:, a] < 0.37) * (y > 1.3 - 2.4 * (1 - lie))
                over = (y > 1.15) * (((st["round"] - a) % 4) < 0.95 * lie + 0.05)
                bar_ = np.maximum(bar_, np.maximum(stand, over))
                far = 0.95 * lie
                brush = np.maximum(brush, over * (((st["round"] - a) % 4) > far - 0.14))
        else:  # twirled like a baton: a straight bar turning on the front face, or on two
            st["spin"] += step * way * (0.22 + 0.10 * ear.rumble)
            turn = np.pi * (st["spin"] + 0.10 * kick)
            for k in range(both):
                u, w = (g.x, g.z > 0.9) if k == 0 else (g.z, g.x < -0.9)
                off_line = np.abs(u * np.sin(turn) - g.y * np.cos(turn))
                along = u * np.cos(turn) + g.y * np.sin(turn)
                on = w * (off_line < 0.30)
                bar_ = np.maximum(bar_, on)
                brush = np.maximum(brush, on * (along > 0))
        rgb *= (1 - np.clip(bar_ + brush, 0, 1))[:, None]
        rgb += (c["broom"] * (bar_ * (0.95 + 0.35 * jump))[:, None]
                + c["bristle"] * (np.clip(brush, 0, 1) * (0.55 + 0.55 * jump))[:, None]) * f.knob["broom"] * s.hero_light
        if s.since < 1.6:  # straight through the ceiling
            blow = np.exp(-s.since / 0.7)
            hole = np.abs(arc(st["round"], st["post"]) - 1.5 * s.since) < 0.16
            rgb += c["hot"] * (hole * (y > 1.1) * blow * 1.3)[:, None]

    # Crumbs of plaster drop out of every dent
    cr = st["crumbs"]
    cr[:, 2] += step * 1.1
    cr[:, 1] -= step * cr[:, 2] * 1.5
    for post_, high, _ in cr:
        if high > -1.5:
            rgb += c["plaster"] * ((st["to"][:, int(post_)] < 0.16) * (np.abs(y - high) < 0.06) * 0.7 * s.light)[:, None]
