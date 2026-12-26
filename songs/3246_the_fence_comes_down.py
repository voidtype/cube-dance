"""A detention camp fence in the desert at night, and the people behind it.

Steel pales stand in a row on all four sides, cut out hard along the rails, and one cold searchlight
walks along them. In the gaps behind are rust-red figures: a few at first, more every phrase, with
their heads coming up the corner posts. On each shout the whole fence jolts sideways and springs back.

Breakdown: the searchlight is almost still and only the red breathes. Drop: one side goes over, pale by
pale. Its top rail goes dark from one end to the other, bars of light swing down the posts and slam on
the ground, and huge red shadows march in through the hole and across the floor. Every eight bars
another side falls. In the second half all four go at once, and the crowd runs round the cube in red
carrying the broken pales over their heads.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "My People", "artist": "The Presets", "bpm": 126.98, "seconds": 270}
SWATCHES = {"steel": "#d9e6cf", "sodium": "#ffc04a", "rust": "#9c1a06", "red": "#ff2608"}
PALES = 7  # on each side


def setup(cube):
    g = Place(cube)
    turn = (g.around * 4 + 0.5) % 4
    side = turn.astype(int) % 4  # +x, +z, -x, -z
    along = np.choose(side, (g.z, -g.x, -g.z, g.x)).astype(np.float32)
    inward = [(-g.x).astype(np.float32), (-g.z).astype(np.float32), g.x.astype(np.float32), g.z.astype(np.float32)]
    column = g.post | (np.minimum(np.abs(g.x), np.abs(g.z)) > 0.86)
    place = ((along * 0.5 + 0.5) * PALES).astype(np.float32)
    cell = np.floor(place).astype(int).clip(0, PALES - 1) + side * PALES
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": g, "side": side, "round": g.around.astype(np.float32), "along": along,
            "inward": inward, "column": column, "low": g.y < 0, "cell": cell, "place": place, "slot": place % 1.0,
            "give": np.where(g.y < 0, 0.25, 1.0).astype(np.float32), "along3": (along * 1.0 + 1.0).astype(np.float32),
            "who": cube.rng.permutation(4 * PALES) / (4 * PALES), "lean": 0.0, "push": 0.0, "gap": 9.0, "beam": 0.0, "fall": np.full(4, -1.0), "seen": -1,
            "march": 0.0, "crowd": 0.1, "hop": 0.0, "shout": 0.0, "all": False}


def add(rgb, tone, amount):
    """Add a colour only where there's something to add."""
    on = np.flatnonzero(amount)
    rgb[on] += np.multiply.outer(amount[on].astype(np.float32), np.asarray(tone, np.float32))


def render(f, rgb):
    st, c, h, g, dt = f.state, f.colour, f.state["hero"], f.state["at"], f.dt
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["fall"][:] = -1
        st.update(lean=0.0, push=0.0, seen=-1, shout=0.0, all=False)
    alive = min(1.0, 4 * f.energy)
    calm = s.drive < 0.5
    side, along, low, col = st["side"], st["along"], st["low"], st["column"]
    rail = ~col

    # A shout: the fence is shoved and springs back
    st["gap"] += beats
    if h.note and st["gap"] > 1.75:
        st["gap"], st["push"], st["shout"] = 0.0, 7.0, 1.0
    st["shout"] *= float(np.exp(-beats / 0.5))
    step = min(beats, 0.1)
    st["push"] += (-60 * st["lean"] - 6 * st["push"]) * step
    st["lean"] += st["push"] * step
    lean, shout = float(np.clip(st["lean"], -0.6, 0.6)), st["shout"]

    # Which sides are down
    if s.drop:
        deck = f.track
        late = s.drops >= 2 or bool(deck and deck.elapsed and deck.duration and deck.elapsed > 0.5 * deck.duration)
        st["all"], st["seen"] = late, 0
        st["fall"][:] = 0.0 if late else -1.0
        st["fall"][1] = 0.0
    elif s.storm > 0.5 and s.drops and s.scene > st["seen"] >= 0:
        st["seen"] = s.scene
        up = [q for q in (0, 3, 2) if st["fall"][q] < 0]
        if len(up) > 1:  # one always stays standing
            st["fall"][up[0]] = 0.0
    if calm and s.calm > 8:  # put up again overnight
        st["fall"][:] = -1
        st.update(seen=-1, all=False)
    st["fall"][st["fall"] >= 0] += beats
    down = st["fall"] >= 0
    st["march"] = (st["march"] + beats / 4) % 840.0
    st["beam"] = (st["beam"] + beats * (0.012 if calm else 0.0625)) % 1.0
    if ear.beat:
        st["hop"] = 1.0
    st["hop"] *= float(np.exp(-beats / 0.35))

    # --- the fence ---
    pale = (st["place"] + lean * st["give"]) % 1.0 < 0.32
    off = np.abs((st["round"] - st["beam"] + 0.5) % 1.0 - 0.5)
    burst = float(np.exp(-s.since / 1.5)) if s.since < 9 else 0.0
    lamp = np.clip((0.115 - off) * 40, 0, 1)
    bright = 0.06 + (0.45 if calm else 0.75) * lamp + (0.0 if calm else 0.55) * shout + burst
    since = st["fall"].astype(np.float32)[side] - st["along3"]  # beats since this pale went over
    fallen = down[side] & (since > 0)
    stands = rail & pale & ~fallen
    lies = rail & low & fallen & (since > 0.7)
    add(rgb, c["steel"], stands * bright * alive)
    if down.any():
        slam = np.clip(1 - (since - 0.7) / 2, 0, 1) ** 2
        add(rgb, c["steel"], lies * slam * 1.1)
        swing = np.clip(1 - 2 * np.clip(since / 0.7, 0, 1) ** 2, -1, 1)
        add(rgb, c["sodium"], col & fallen & (since < 0.9) & (np.abs(g.y - swing) < 0.20))
    # Lamps on the corner posts
    add(rgb, c["sodium"], (col & (g.y > 0.80) & ~fallen) * ((0.08 + 0.6 * lamp) * alive))

    # --- the people ---
    act = 1.0 if s.drops else min(1.0, 0.18 + 0.2 * (s.opened // 32))
    st["crowd"] += ((0.45 if calm else act) - st["crowd"]) * (1 - float(np.exp(-beats / 4)))
    crowd = st["crowd"]
    glow = 0.5 + 0.35 * h.level if calm else 0.55 + 0.30 * st["hop"]
    sway = (0.68 - 0.06 * np.sin(3.1416 * st["march"] + 2.4 * np.arange(4 * PALES))).astype(np.float32)
    here = (st["who"] < crowd)[st["cell"]] & (np.abs(st["slot"] - sway[st["cell"]]) < 0.15)
    add(rgb, c["rust"], (here & rail & low & ~down[side]) * (glow * alive * 1.3))
    heads = -0.85 + 0.75 * crowd + 0.22 * st["hop"] * (not calm) + 0.12 * np.sin(1.7 * np.arange(4) + 1.5708 * st["march"])
    add(rgb, c["rust"], (col & (g.y < heads.astype(np.float32)[g.quarter]) & ~fallen) * (glow * alive))

    # --- the crowd coming through ---
    if down.any():
        reach = 0.05 + 0.30 * st["hop"] + 1.1 * max(shout, burst)  # arms go up with a shout
        hot = c["rust"] + (c["red"] - c["rust"]) * (0.55 + 0.45 * st["hop"])
        if st["all"]:  # round and round, the pales held high
            wave = (st["round"] * 5 - st["march"]) % 1.0
            body = (wave < 0.52) & (g.y < reach - 0.1 * (g.quarter % 2))
            add(rgb, hot, body * s.storm)
            held = (st["round"] * 9 + 2 * st["march"] + lean) % 1.0 < 0.26
            add(rgb, c["steel"], (held & rail & ~low) * (s.storm * (0.45 + 0.55 * st["hop"]) * float(min(1.0, st["fall"].max() / 4))))
        else:
            shade = np.zeros(g.n, bool)
            for q in np.flatnonzero(down)[:2] if s.scene < 2 else np.flatnonzero(down)[-2:]:
                deep = st["inward"][q]  # -1 at the hole, 1 at the far side
                front = -0.9 + 0.8 * float(st["fall"][q])
                walk = (deep * 0.75 - st["march"]) % 1.0
                shade |= (walk < 0.46) & (deep < front) & (g.y < reach)
            add(rgb, hot, shade * max(0.35, s.storm))
    if s.light < 0.999:
        rgb *= s.light
    # The shout itself: a hard sodium line along the top of whatever still stands
    if shout > 0.3 and not calm:
        line = rail & ~low & ~fallen & (np.abs(along) < 0.15 + 0.85 * (1 - shout) * 1.4) & (not st["all"])
        add(rgb, c["sodium"], line * ((shout - 0.3) * alive * s.hero_light))
