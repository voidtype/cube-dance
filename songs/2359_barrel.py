"""A barrel of plastic monkeys. The first hangs by an arm from the top front corner. Every shouted
word hooks on another, red, yellow, blue, green, down the post, along the floor and up the far side,
the chain swinging harder as it gets heavier, while the heap left in the barrel at the back shrinks.

Each one is a fat solid body with two thin arms, one along the outside of the truss and one along the
inside, so neighbours really do hook past each other. A full chain is dropped in a clatter and begun
again. When the song surges they all link up in a ring and go round the front hand over hand, a
swing a beat, with another ring going the other way behind, and nobody is left in the barrel.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "We Are Your Friends (Original)", "artist": "Justice vs. Simian", "bpm": 122.99, "seconds": 258}
SWATCHES = {"red": "#ff1408", "yellow": "#ffc800", "blue": "#0a3cff", "green": "#00c83c", "white": "#fff4e0"}
TOYS = ("red", "yellow", "blue", "green")
LONG = 0.5  # a monkey, in edges
MOST = 6  # in a hanging chain


def setup(cube):
    g = Place(cube)
    # Round a face in edges: 0 top left, 1 bottom left, 2 bottom right, 3 top right
    x, y = g.x, g.y
    path = np.select([x <= -np.abs(y), y <= -np.abs(x), x >= np.abs(y)],
                     [(1 - y) / 2, 1 + (x + 1) / 2, 2 + (y + 1) / 2], 3 + (1 - x) / 2)
    front, back = np.flatnonzero(g.z > 0.70), np.flatnonzero(g.z < -0.70)
    outer = np.maximum(np.abs(x), np.abs(y)) > 0.88
    # The barrel: the floor at the back and down both sides, in monkey-sized lumps
    floor = np.flatnonzero((y < -0.72) & (g.z < 0.70))
    round_ = np.select([x[floor] < -0.72, x[floor] > 0.72], [(0.70 - g.z[floor]) / 1.7, 2 + (g.z[floor] + 1) / 1.7],
                       1 + (x[floor] + 1) / 2)
    lump = np.clip(round_ * 2, 0, 5.99)
    return {"hero": Hero("voice", 300, 1500), "score": Score(), "at": g,
            "sides": [(i, path[i].astype(np.float32), outer[i], y[i]) for i in (front, back)],
            "floor": floor, "lump": lump.astype(int), "gap": np.abs(lump % 1 - 0.5) < 0.36,
            "links": np.zeros(8), "count": 2, "wait": 0.0, "full": 0.0, "fall": 9.0, "ring": False, "for": 0.0,
            "turned": 0.0, "goal": 0.0, "lean": 0.0, "push": 0.0, "side": 1, "loud": 0.0, "slow": 0.0, "top": 1e-3,
            "mix": 0.0, "face": 0, "grin": 0.0, "clap": 0.0, "kick": 0.0, "bang": 0.0}


def render(f, rgb):
    st, c, g, a = f.state, f.colour, f.state["at"], f.audio
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["links"][:] = 0
        st.update(count=2, full=0.0, fall=9.0, ring=False, turned=0.0, goal=0.0, loud=0.0, slow=0.0, top=1e-3, mix=0.0)
    st["for"] += beats
    st["wait"] += beats
    way = 0 if f.freeze else -1 if f.reverse else 1

    # --- how hard the song is going, against itself ---------------------------------
    loud = 0.3 * a.level if a.wave is None else float(np.sqrt(np.mean(np.square(np.asarray(a.wave)))))
    st["loud"] += (loud - st["loud"]) * (1 - np.exp(-beats / 1.2))
    st["slow"] += (st["loud"] - st["slow"]) * (1 - np.exp(-beats / 12))
    st["top"] = max(st["slow"], st["top"] * np.exp(-beats / 600), 1e-3)
    force = float(np.clip((st["loud"] / st["top"] - 0.50) / 0.42, 0, 1))
    surge = st["loud"] / max(st["slow"], 1e-3)
    on_beat = ear.beat
    if not st["ring"]:
        if on_beat and st["for"] > 7 and force > 0.45 and (surge > 1.16 or s.drop or st["for"] > 31):
            st.update({"ring": True, "for": 0.0, "bang": 1.0})
            st["links"][:] = 1
    elif on_beat and st["for"] > 7 and (surge < 0.86 or force < 0.25 or st["for"] > 47):
        st.update({"ring": False, "for": 0.0, "fall": 0.0, "count": 1, "full": 0.0})
    ring = st["ring"]
    st["mix"] += (ring - st["mix"]) * (1 - np.exp(-beats / 0.25))
    alive = min(1.0, 3 * f.energy)
    power = (0.42 + 0.58 * force) * alive

    # --- one more on the chain -------------------------------------------------------------
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.45)
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.35)
    st["bang"] *= np.exp(-beats / 1.5)
    st["grin"] *= np.exp(-beats / 0.8)
    if h.note:
        st["grin"] = 1.0
        st["face"] += 1
    st["fall"] += beats
    if not ring and st["fall"] > 1:
        if (h.note and st["wait"] > 1.8 or st["wait"] > 5 and on_beat) and st["count"] < MOST:
            st["count"] += 1
            st["wait"] = 0.0
        if st["count"] >= MOST:
            st["full"] += beats
            if st["full"] > 6 and on_beat:  # too heavy: down they go
                st.update(fall=0.0, count=1, full=0.0, wait=0.0)
        there = np.arange(8) < st["count"]
        st["links"] += (there - st["links"]) * (1 - np.exp(-beats / 0.12))
    if ring:
        st["links"][:] = 1

    # --- swinging --------------------------------------------------------------------------
    if on_beat:
        st["side"] = -st["side"]
        st["goal"] += 0.25 * way  # hand over hand, half a monkey a beat
    st["turned"] += (st["goal"] - st["turned"]) * (1 - np.exp(-beats / 0.16))
    if st["goal"] > 64:
        st["goal"] -= 4
        st["turned"] -= 4
    heavy = 0.03 + 0.022 * st["count"]
    st["push"] += (14 * (st["side"] * heavy - st["lean"]) - 3.0 * st["push"]) * min(beats, 0.3)
    st["lean"] += st["push"] * min(beats, 0.3)

    falling = st["fall"] < 1.0 and not ring
    paint = np.array([c[t] for t in TOYS], np.float32)
    grin = st["face"] % 4
    for which, (idx, path, outer, y) in enumerate(st["sides"]):
        if ring:
            u = (path - (st["turned"] if which == 0 else -st["turned"])) / LONG
        else:
            u = (path - st["lean"] * (0.3 + 0.7 * path)) / LONG
        n = np.floor(u).astype(int)
        m = u - n
        fat = 0.21 - 0.05 * st["mix"] + 0.06 * st["kick"] * (0.4 + 0.6 * force)
        body = np.abs(m - 0.5) < fat
        links = st["links"]

        def there(k):
            if ring:
                return np.ones(len(k), np.float32) if which == 0 else (k % 2 == 0).astype(np.float32)
            return np.where((k >= 0) & (k < 8), links[np.clip(k, 0, 7)], 0).astype(np.float32)

        mine = there(n)
        # Arms: forward along the outside, back along the inside, each reaching past the neighbour's
        reach = 0.16 - 0.10 * st["mix"]  # in the ring they hold by the fingertips
        arm = np.where(outer, m > 0.5, m < 0.5) & ~body & (np.abs(m - 0.5) < 0.5 - 0.07 * st["mix"])
        light = mine * (body * 1.0 + arm * 0.42)
        tone = paint[n % 4] * light[:, None]
        next_ = np.where(outer, m < reach, m > 1 - reach) & ~body  # the neighbour's hand coming past
        k = n + np.where(outer, -1, 1)
        hand = next_ * there(k) * (0.5 + 0.9 * st["clap"])
        tone += paint[k % 4] * hand[:, None]
        if st["grin"] > 0.03:  # the word lights up one of each four from the inside
            hot = (np.abs(m - 0.5) < 0.09) * mine * ((n % 4 == grin) | (not ring and n == st["count"] - 1))
            tone += c["white"] * (hot * st["grin"] * 0.9 * s.hero_light)[:, None]
        if falling:
            tone = np.where((y < 1 - 2.2 * st["fall"] ** 2)[:, None], paint[(n + (outer * 1)) % 4] * (body | arm)[:, None] * 0.9, 0)
        level = power * (1.0 if which == 0 else 0.62) * (1 + 0.35 * st["bang"])
        rgb[idx] += (tone * (level * s.light)).astype(np.float32)

    # --- the barrel --------------------------------------------------------------------------
    if not ring:
        left = MOST - st["count"]
        rattle = 0.45 + 0.35 * st["kick"] + (0.8 * np.exp(-st["fall"] / 1.2))
        heap = (st["lump"] < left) & st["gap"]
        rgb[st["floor"]] += paint[(st["lump"] + st["count"]) % 4] * (heap * rattle * power * s.light)[:, None].astype(np.float32)
